"""Versioned provenance for persistent toolkit artifacts, using SHA-256."""
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


def json_sha256(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _stream_sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def file_sha256(path):
    """Hash a path or a seekable binary stream, preserving the caller's position."""
    if hasattr(path, "read"):
        position = path.tell()
        try:
            path.seek(0)
            return _stream_sha256(path)
        finally:
            path.seek(position)
    with Path(path).open("rb") as stream:
        return _stream_sha256(stream)


@lru_cache(maxsize=1)
def _versions():
    versions = {"python": platform.python_version()}
    for package in ("betafn._analysis_engine", "numpy", "scipy", "gvar"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "uninstalled source checkout"
    return versions


def make_manifest(kind, sha256, *, details=None):
    members = dict(sha256)
    record = {"schema": 1, "kind": kind, "created_utc": datetime.now(timezone.utc).isoformat(),
              "artifact_id": json_sha256([kind, members]), "versions": dict(_versions()),
              "sha256": members, "details": {} if details is None else details}
    record["manifest_sha256"] = json_sha256(record)
    return record


def verify_manifest(manifest, kind, sha256):
    if not isinstance(manifest, dict):
        raise ValueError("invalid artifact metadata")
    record = dict(manifest)
    checksum = record.pop("manifest_sha256", None)
    if checksum != json_sha256(record):
        raise ValueError("artifact metadata checksum mismatch")
    if (record.get("schema") != 1 or record.get("kind") != kind or
        record.get("sha256") != sha256 or record.get("artifact_id") != json_sha256([kind, sha256])):
        raise ValueError("artifact identity or payload checksum mismatch")
    try:
        created = datetime.fromisoformat(record["created_utc"])
        if created.utcoffset() != timezone.utc.utcoffset(None) or not record["versions"]:
            raise ValueError("missing UTC timestamp or software provenance")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid artifact provenance") from exc


def save_npz(path_or_stream, kind, *, compressed=False, details=None, **arrays):
    """Publish an NPZ with a checksummed manifest. Paths are replaced atomically."""
    if "artifact_metadata" in arrays:
        raise ValueError("artifact_metadata is reserved")
    def write(destination):
        compression = ZIP_DEFLATED if compressed else ZIP_STORED
        checksums = {}
        with ZipFile(destination, "w", compression=compression) as archive:
            for name, values in arrays.items():
                with archive.open(name + ".npy", "w", force_zip64=True) as member:
                    stream = _HashedWriter(member)
                    np.lib.format.write_array(stream, np.asarray(values), allow_pickle=False)
                    checksums[name] = stream.digest.hexdigest()
            manifest = make_manifest(kind, checksums, details=details)
            encoded = np.asarray(json.dumps(manifest, sort_keys=True, allow_nan=False))
            with archive.open("artifact_metadata.npy", "w") as member:
                np.lib.format.write_array(member, encoded, allow_pickle=False)

    if hasattr(path_or_stream, "write"):
        write(path_or_stream)
        return
    path = Path(path_or_stream)
    if not str(path).endswith(".npz"):
        path = Path(str(path) + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / "artifact.npz"
        write(tmp)
        tmp.replace(path)


class _HashedWriter:
    """Hash the actual NPY header and data as NumPy streams them into the ZIP."""
    def __init__(self, member):
        self.member = member
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return self.member.write(data)


@contextmanager
def load_npz(path, kind, *, require_manifest=False, **kwargs):
    """Verify newly written artifacts and expose their original array inventory."""
    if kwargs.pop("allow_pickle", False):
        raise ValueError("verified numeric archives do not support pickle")
    try:
        with np.load(path, allow_pickle=False, **kwargs) as archive:
            if len(set(archive.files)) != len(archive.files):
                raise ValueError("duplicate archive member")
            if "artifact_metadata" in archive.files:
                manifest = json.loads(archive["artifact_metadata"].item())
                members = [name for name in archive.files if name != "artifact_metadata"]
                checksums = {}
                for name in members:
                    with archive.zip.open(name + ".npy") as member:
                        checksums[name] = _stream_sha256(member)
                verify_manifest(manifest, kind, checksums)
                archive.files = members
            elif require_manifest:
                raise ValueError("missing artifact metadata")
            yield archive
    except BadZipFile as exc:
        raise ValueError("archive checksum or ZIP structure is invalid") from exc
