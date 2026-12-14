"""Provision the Nim compiler and HIP SDK without modifying the host.

This module is also imported by setup.py inside an isolated PEP 517 build.
Only the standard library is available there.
"""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

GNU = "x86-64--glibc--stable-2024.05-1"
GNU_SHA256 = "932823ca9a3e067e7e2a29810a666d20c9cc5bb550de947f6879e38ace1aa955"
NIM = "2.2.12"
NIM_SHA256 = "7df1611449a6842af69322aa2c1206942982650a5f6bc0d37bc8ec109932f638"
ROCM = "10.0.0-4"
AMD_REPO = "https://stable.repo.amd.com/rocm/core/packages/ubuntu2204/pool/main"
LINUX_X64 = sys.platform == "linux" and platform.machine() == "x86_64"


def toolchain_mode():
    mode = os.getenv("GFRG_TOOLCHAIN", "auto")
    if mode not in ("auto", "system", "bootstrap"):
        raise ValueError("GFRG_TOOLCHAIN must be auto, system or bootstrap")
    return mode


def gpu_targets():
    override = os.getenv("GFRG_HIP_ARCH")
    if override:
        targets = override.split(",")
        if not all(re.fullmatch(r"gfx[0-9a-f]+", t) for t in targets):
            raise ValueError("GFRG_HIP_ARCH requires comma-separated AMD gfx targets")
        return sorted(set(targets))
    if not os.access("/dev/kfd", os.R_OK | os.W_OK):
        return []
    targets = set()
    for node in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/properties"):
        for line in node.read_text().splitlines():
            key, _, value = line.partition(" ")
            if key == "gfx_target_version" and int(value):
                major, rest = divmod(int(value), 10000)
                minor, stepping = divmod(rest, 100)
                targets.add(f"gfx{major}{minor:x}{stepping:x}")
    return sorted(targets)


def cache_dir():
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("GFRG_TOOLCHAIN_DIR", base / "gfrg-build")).resolve()


@contextmanager
def _install(name):
    """Serialize builds sharing a user installation and publish only on success."""
    if not LINUX_X64:
        raise RuntimeError("Automatic toolchain installation requires Linux x86_64")
    import fcntl

    root = cache_dir()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / name
    with (root / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.is_dir():
            yield dest, False
        else:
            with tempfile.TemporaryDirectory(dir=root) as stage:
                tree = Path(stage) / "install"
                tree.mkdir()
                yield tree, True
                tree.rename(dest)


def _download(url, digest, dest):
    sha = hashlib.sha256()
    print(f"Fetching {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "betafn._analysis_engine-build/0.1"})
    with urllib.request.urlopen(request, timeout=120) as src, dest.open("wb") as out:
        while block := src.read(1 << 20):
            sha.update(block)
            out.write(block)
    if sha.hexdigest() != digest:
        raise RuntimeError(f"SHA-256 mismatch for {url}")


def _extract_tar(source, dest):
    # Both upstream downloads and Debian members are verified against the
    # shipped pins before extraction. Also constrain paths on older Python.
    def members():
        for member in source:
            path = dest / member.name
            if not path.resolve().is_relative_to(dest):
                raise ValueError(f"Archive path outside installation: {member.name}")
            if member.issym() or member.islnk():
                base = path.parent if member.issym() else dest
                if not (base / member.linkname).resolve().is_relative_to(dest):
                    raise ValueError(f"External archive link: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive member: {member.name}")
            yield member

    if hasattr(tarfile, "data_filter"):
        source.extractall(dest, filter="data")
    else:
        source.extractall(dest, members=members())


def _extract_deb(archive, tree):
    # Only extract the authenticated data archive. Debian package control
    # scripts and host package-manager state play no part in the local SDK.
    with archive.open("rb") as stream:
        if stream.read(8) != b"!<arch>\n":
            raise ValueError(f"Invalid Debian package: {archive}")
        while header := stream.read(60):
            if len(header) != 60 or header[58:] != b"`\n":
                raise ValueError(f"Invalid ar header: {archive}")
            size = int(header[48:58])
            if header[:16].rstrip() == b"data.tar.xz":
                with tarfile.open(fileobj=stream, mode="r:xz") as payload:
                    _extract_tar(payload, tree)
                return
            stream.seek(size + size % 2, os.SEEK_CUR)
    raise ValueError(f"Missing data.tar.xz in {archive}")


def _tar_install(name, url, digest):
    with _install(name) as (tree, new):
        if new:
            archive = tree.parent / "release.tar.xz"
            _download(url, digest, archive)
            with tarfile.open(archive) as source:
                _extract_tar(source, tree)
    return cache_dir() / name / name


def host_cxx():
    """Return the GNU SDK root when a working host compiler is unavailable."""
    mode = toolchain_mode()
    if mode != "bootstrap" and shutil.which("g++"):
        probe = subprocess.run(
            ["g++", "-std=c++17", "-x", "c++", "-", "-o", os.devnull],
            input="#include <array>\n#include <cmath>\nint main() {}\n",
            text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if probe.returncode == 0:
            return None
    if mode == "system" or not LINUX_X64:
        raise RuntimeError("A working C++ compiler and standard headers are required")
    url = "https://toolchains.bootlin.com/downloads/releases/toolchains/x86-64/tarballs"
    return _tar_install(GNU, f"{url}/{GNU}.tar.xz", GNU_SHA256)


def nim_compiler():
    mode = toolchain_mode()
    nim = shutil.which("nim")
    if mode != "bootstrap" and nim:
        result = subprocess.run([nim, "--version"], capture_output=True, text=True)
        if result.returncode == 0 and (f"Version {NIM} " in result.stdout or not LINUX_X64):
            return nim
    if mode == "system":
        raise RuntimeError(f"Install Nim {NIM} on PATH or use GFRG_TOOLCHAIN=auto")
    name = f"nim-{NIM}"
    url = f"https://nim-lang.org/download/{name}-linux_x64.tar.xz"
    return str(_tar_install(name, url, NIM_SHA256) / "bin/nim")


def rocm_root(targets, *, runtime_only=False):
    mode = toolchain_mode()
    system = Path(os.getenv("ROCM_PATH", "/opt/rocm")).resolve()
    required = ["lib/libamdhip64.so", "lib/libhipfft.so"]
    if not runtime_only:
        required += ["bin/hipcc", "include/hipfft/hipfft.h", "include/hip/hip_runtime.h"]
    if mode != "bootstrap" and all((system / path).is_file() for path in required):
        return system
    if mode == "system":
        raise RuntimeError(f"Incomplete ROCm SDK in {system}. Set ROCM_PATH or use GFRG_TOOLCHAIN=auto")
    name = f"rocm-{ROCM}-{'-'.join(targets)}"
    sdk = Path("opt/rocm/core-10.0")
    if runtime_only:
        full = cache_dir() / name / sdk
        if full.is_dir():
            return full
        name += "-runtime"
    with _install(name) as (tree, new):
        if new:
            lock = json.loads(Path(__file__).with_name("rocm-10.0.0.json").read_text())
            packages = ["sysdeps", "llvm", "base", "runtime", "fft-host"]
            if not runtime_only:
                packages += ["runtime-dev", "fft-dev"]
            names = [f"amdrocm-{p}10.0" for p in packages]
            names += [f"amdrocm-fft10.0-{target}" for target in targets]
            missing = set(names) - lock.keys()
            if missing:
                raise RuntimeError(f"No pinned AMD packages for {sorted(missing)}. Supply ROCM_PATH.")
            for package in names:
                filename = f"{package}_{ROCM}_amd64.deb"
                archive = tree.parent / filename
                _download(f"{AMD_REPO}/{filename}", lock[package], archive)
                _extract_deb(archive, tree)
                archive.unlink()
    return cache_dir() / name / sdk


def hip_compiler(sdk, targets, gnu):
    """Use hipcc for Nim's generated C++ and for the final DSO link."""
    hipcc = sdk / "bin/hipcc"
    flags = [f"--offload-arch={target}" for target in targets]
    if gnu is not None:
        flags += [f"--gcc-install-dir={gnu}/lib/gcc/x86_64-buildroot-linux-gnu/13.3.0",
                  f"--sysroot={gnu}/x86_64-buildroot-linux-gnu/sysroot"]
    link = [*flags, f"-L{sdk / 'lib'}", f"-Wl,-rpath-link,{sdk / 'lib'}", "-lhipfft", "-lamdhip64"]
    # hipcc is clang. Nim's clang configuration provides the atomic operations
    # that --mm:atomicArc needs. Its own hipcc configuration does not.
    args = ["-d:gfrgHip", "--cc:clang", f"--clang.cpp.exe:{hipcc}",
            f"--clang.cpp.linkerexe:{hipcc}", "--passC:" + shlex.join(["-x", "hip", *flags]),
            "--passL:" + shlex.join(link)]
    env = dict(os.environ, ROCM_PATH=str(sdk), HIP_PATH=str(sdk), HIP_PLATFORM="amd",
               HIP_CLANG_PATH=str(sdk / "llvm/bin"))
    return args, env
