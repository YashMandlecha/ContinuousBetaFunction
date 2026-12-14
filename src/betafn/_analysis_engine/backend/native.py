"""Load Nim shared libraries and bind their C signatures with Python’s standard-library ctypes.

See BRIDGE-NOTICE.txt for the original toolkit module and upstream credits.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys

from ..core.errors import ConfigurationError

def _load(path):
    try:
        return ct.CDLL(str(path))
    except OSError as exc:
        # PEP 427 wheel installation does not execute build hooks. On an AMD
        # host, resolve missing ROCm DSOs the first time this library is used.
        from . import _toolchain

        if not _toolchain.LINUX_X64 or not any(
            name in str(exc) for name in ("libamdhip64.so", "libhipfft.so")
        ):
            raise
        targets = _toolchain.gpu_targets()
        if not targets:
            raise
        sdk = _toolchain.rocm_root(targets, runtime_only=True)
        ct.CDLL(str(sdk / "lib/libamdhip64.so"))
        ct.CDLL(str(sdk / "lib/libhipfft.so"))
        return ct.CDLL(str(path))


@lru_cache(maxsize=None)
def _open_library(path):
    # Editable builds atomically replace the DSO. Attach the digest when
    # loading it so an existing notebook identifies its actual mapped build.
    with path.open("rb") as binary:
        identity = os.fstat(binary.fileno())
        digest = hashlib.sha256(binary.read()).hexdigest()
        library = _load(path)
        if not os.path.samestat(identity, path.stat()):
            raise ConfigurationError(f"{path} changed during loading. Restart the interpreter.")
    library._gfrg_sha256 = digest
    return library


@dataclass(frozen=True)
class NativeBackend:
    """Resolve a stage's CPU/HIP library and verify its C ABI before use."""

    directory: Path
    stem: str
    env_prefix: str
    abi: int
    version_symbol: str
    devices_symbol: str
    label: str

    def resolve(self):
        mode_var = self.env_prefix + "_BACKEND"
        mode = os.getenv(mode_var, "auto").lower()
        if mode not in ("auto", "python", "cpu", "gpu"):
            raise ConfigurationError(f"{mode_var} must be auto, python, cpu or gpu")
        return self._resolve(mode, os.getenv(self.env_prefix + "_LIBRARY"))

    def identity(self):
        library, gpu = self.resolve()
        if library is None:
            return {"backend": "python"}
        return {"backend": "nim-hip" if gpu else "nim-cpu", "abi": self.abi,
                "library_sha256": library._gfrg_sha256}

    @lru_cache(maxsize=8)
    def _resolve(self, mode, override):
        if mode == "python":
            return None, False
        folder = self.directory
        suffix = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
        primary = folder / (self.stem + suffix)
        cpu = folder / (self.stem + "_cpu" + suffix)
        if override:
            paths = [Path(override).resolve()]
        elif mode == "gpu":
            paths = [primary]
        elif mode == "cpu" or (sys.platform == "linux" and not os.access("/dev/kfd", os.R_OK | os.W_OK)):
            paths = [cpu, primary]
        else:
            paths = [primary, cpu]
        errors = []
        for path in paths:
            if not path.is_file():
                continue
            try:
                library = _open_library(path)
            except (OSError, RuntimeError) as exc:
                errors.append(str(exc))
                continue
            try:
                version = getattr(library, self.version_symbol)()
            except AttributeError as exc:
                raise ConfigurationError(f"missing {self.label} Nim ABI identifier in {path}") from exc
            if version != self.abi:
                raise ConfigurationError(f"{self.label} Nim ABI {version} in {path}, expected {self.abi}. Rebuild the library.")
            use_gpu = mode != "cpu" and getattr(library, self.devices_symbol)() > 0
            if mode == "gpu" and not use_gpu:
                raise ConfigurationError(f"{self.label} GPU requested but {path} has no available HIP device")
            if mode == "auto" and not override and not use_gpu and path == primary and paths[-1] == cpu and cpu.is_file():
                continue
            return library, use_gpu
        if mode != "auto" or override or errors:
            detail = "; ".join(errors) or ", ".join(map(str, paths))
            raise ConfigurationError(f"could not load the {self.label} Nim library: {detail}")
        return None, False


@lru_cache(maxsize=32)
def bind(library, name, arguments, result):
    """Declare a C signature once per loaded library."""
    function = getattr(library, name)
    function.argtypes = arguments
    function.restype = result
    return function
