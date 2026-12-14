"""Trusted local stage checkpoints with sparse GVar ancestry.

Toolkit persistence policy: pickle stores the Python result graph; GVars are
replaced by sparse derivatives and independent primary covariance blocks,
streamed to raw arrays so saving holds one value's arrays at a time.
No covariance matrix across derived results is formed. GVar.internaldata and
smat.blockid/masked_mat are gvar's storage interfaces (gvar 13); this adapter
is version checked. Unlike compact curve exports, upstream sources are kept.
Only load files from trusted sources: pickle can execute Python code.
"""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone
from functools import wraps
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import platform
import re
import shutil
import sys
import tempfile
import time
from types import MappingProxyType
from typing import Any, Callable, TypeVar
import zipfile

import gvar as gv
from gvar._svec_smat import smask, svec
import numpy as np

from ..core.artifact_metadata import file_sha256 as _sha, json_sha256, make_manifest, verify_manifest

T = TypeVar("T")


class CheckpointError(ValueError):
    """Invalid, incompatible, or incomplete local checkpoint."""


def _software_versions():
    """Record the vendored source identity without inventing installed metadata."""
    manifest = Path(__file__).resolve().parents[1] / 'SOURCE_MANIFEST.json'
    record = json.loads(manifest.read_text())
    versions = {name: importlib.metadata.version(name) for name in ('gvar', 'numpy', 'scipy')}
    versions['betafn._analysis_engine'] = 'vendored:' + record['source_revision']
    versions['engine_manifest_sha256'] = _sha(manifest)
    return versions


def _mapping_proxy(value: dict) -> MappingProxyType:
    return MappingProxyType(value)


class _Pickler(pickle.Pickler):
    def __init__(self, stream: Any, root: Path) -> None:
        super().__init__(stream, protocol=5)
        self.root = root
        self.responses: dict[int, str] = {}
        from ..stages.joint_average import _StoredResponse, _ResponseStore
        self.response_types = (_StoredResponse, _ResponseStore)
        self.values: list[gv.GVar] = []
        self.ids: dict[int, int] = {}

    def persistent_id(self, obj: object) -> tuple[str, int | str] | None:
        _StoredResponse, _ResponseStore = self.response_types
        if isinstance(obj, _ResponseStore):
            return ("response_store", 0)
        if isinstance(obj, _StoredResponse):
            if id(obj) not in self.responses:
                name = f"response-{len(self.responses)}.npy"
                if isinstance(obj.value, Path):
                    shutil.copyfile(obj.value, self.root / name)
                else:
                    np.save(self.root / name, obj.value, allow_pickle=False)
                self.responses[id(obj)] = name
            return ("response", self.responses[id(obj)])
        if not isinstance(obj, gv.GVar):
            return None
        key = id(obj)
        if key not in self.ids:
            self.ids[key] = len(self.values)
            self.values.append(obj)
        return ("gvar", self.ids[key])

    def reducer_override(self, obj: object) -> Any:
        if isinstance(obj, MappingProxyType):
            return _mapping_proxy, (dict(obj),)
        return NotImplemented


class _Unpickler(pickle.Unpickler):
    def __init__(self, stream: Any, values: list[gv.GVar], root: Path) -> None:
        super().__init__(stream)
        self.values = values
        self.root = root
        from ..stages.joint_average import _ResponseStore
        self.response_store = _ResponseStore()
        self.responses: dict[str, Any] = {}

    def find_class(self, module: str, name: str) -> Any:
        retired = {"OneLoopEvidence", "OneLoopCoefficients", "PhysicalCoefficients",
                   "AngularEvidence", "CollisionControlEvidence", "CompactEvidence",
                   "GlobalCompactEvidence", "LatticeSumEvidence"}
        if module.startswith(("betafn._analysis_engine.stages.one_loop.", "betafn._analysis_engine.stages.oln")) and name in retired:
            raise CheckpointError("obsolete one-loop checkpoint; reprocess with exact constant modes")
        for prefix in ("betafn._analysis_engine.stages.one_loop.legacy.", "betafn._analysis_engine.stages.one_loop."):
            if module == prefix + "_inputs" and name in ("HISQSea", "OneLoopRequest"):
                from ..stages.one_loop import oln

                return getattr(oln, name)
        return super().find_class(module, name)

    def persistent_load(self, pid: tuple[str, int | str]) -> Any:
        from ..stages.joint_average import _StoredResponse
        if isinstance(pid, tuple) and len(pid) == 2:
            if pid[0] == "response_store":
                return self.response_store
            if pid[0] == "response":
                name = pid[1]
                if name not in self.responses:
                    destination = Path(self.response_store._directory.name) / name
                    (self.root / name).replace(destination)
                    self.responses[name] = _StoredResponse(destination)
                return self.responses[name]
        if not isinstance(pid, tuple) or len(pid) != 2 or pid[0] != "gvar":
            raise CheckpointError("invalid checkpoint GVar reference")
        return self.values[pid[1]]


def _pack(values: list[gv.GVar]) -> dict[str, Any]:
    stores: dict[int, tuple[Any, set[int]]] = {}
    rows = []
    for value in values:
        mean, derivative, store = value.internaldata
        indices = np.asarray(derivative.indices(), dtype=np.int64)
        weights = np.asarray(derivative.values(), dtype=float)
        sid = id(store)
        stores.setdefault(sid, (store, set()))[1].update(indices.tolist())
        rows.append((float(mean), sid, indices, weights))
    blocks = []
    for sid, (store, used) in stores.items():
        groups: dict[int, list[int]] = {}
        for index in sorted(used):
            groups.setdefault(store.blockid(index), []).append(index)
        mask = np.zeros(len(store), dtype=np.int8)
        for indices in groups.values():
            mask[indices] = 1
            covariance = np.asarray(store.masked_mat(smask(mask)), dtype=float)
            blocks.append((sid, np.asarray(indices, dtype=np.int64), covariance))
            mask[indices] = 0
    return {"rows": rows, "blocks": blocks}


_ANCESTRY = ("ancestry-means.npy", "ancestry-rows.npy", "ancestry-pattern-ptr.npy", "ancestry-patterns.npy",
             "ancestry-data.f8", "ancestry-block-sizes.npy", "ancestry-block-primaries.npy",
             "ancestry-block-covariance.f8")


def _write_ancestry(values: list[gv.GVar], root: Path) -> dict[str, Any]:
    """Stream sparse ancestry to disk (schema 2); exact, with bounded memory.

    One pass over the values writes each derivative's weights straight to a raw
    float64 file, so only one value's arrays are held at a time. Sparsity
    patterns are stored once per distinct index set (all flow times of a channel
    usually share one) and remapped to compact int32 primary positions. Primary
    covariance blocks are evaluated and written one at a time, restricted to the
    referenced primaries exactly as in schema 1. Nothing is rounded, cut or
    compressed: every mean, derivative weight and covariance entry is stored as
    the original float64.
    """
    n = len(values)
    means = np.empty(n)
    rows = np.empty(n, dtype=np.int64)
    stores: dict[int, tuple[int, Any]] = {}
    patterns: dict[bytes, int] = {}
    pattern_store: list[int] = []
    pattern_lengths: list[int] = []
    nnz = 0
    old_path = root / "ancestry-patterns-old.i8"
    with (root / "ancestry-data.f8").open("wb") as data, old_path.open("wb") as old:
        for i, value in enumerate(values):
            mean, derivative, store = value.internaldata
            s = stores.setdefault(id(store), (len(stores), store))[0]
            indices = np.ascontiguousarray(derivative.indices(), dtype=np.int64)
            weights = np.ascontiguousarray(derivative.values(), dtype="<f8")
            key = hashlib.sha256(indices.tobytes()).digest() + s.to_bytes(4, "little")
            p = patterns.get(key)
            if p is None:
                p = patterns[key] = len(pattern_lengths)
                pattern_store.append(s)
                pattern_lengths.append(len(indices))
                old.write(indices.tobytes())
            means[i] = float(mean)
            rows[i] = p
            data.write(weights.tobytes())
            nnz += len(indices)
    del patterns
    lengths = np.asarray(pattern_lengths, dtype=np.int64)
    pattern_ptr = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=pattern_ptr[1:])
    old_indices = (np.fromfile(old_path, dtype=np.int64) if pattern_ptr[-1]
                   else np.zeros(0, dtype=np.int64))
    owner = np.repeat(np.asarray(pattern_store, dtype=np.int64), lengths)
    # Compact primary positions: stores in first-use order, each store's referenced primaries sorted.
    referenced = [np.unique(old_indices[owner == s]) for s in range(len(stores))]
    offsets = np.zeros(len(stores) + 1, dtype=np.int64)
    np.cumsum([len(r) for r in referenced], out=offsets[1:])
    if offsets[-1] >= 2**31:
        raise CheckpointError("more than 2**31 referenced primaries; not supported by schema 2")
    local = np.empty(len(old_indices), dtype=np.int32)
    for s, primaries in enumerate(referenced):
        mask = owner == s
        local[mask] = offsets[s] + np.searchsorted(primaries, old_indices[mask])
    del old_indices, owner
    old_path.unlink()
    sizes: list[int] = []
    block_primaries: list[np.ndarray] = []
    with (root / "ancestry-block-covariance.f8").open("wb") as covariance_file:
        for (s, store), primaries in zip(sorted(stores.values(), key=lambda item: item[0]), referenced):
            groups: dict[int, list[int]] = {}
            for position, index in enumerate(primaries.tolist()):
                groups.setdefault(store.blockid(index), []).append(position)
            mask = np.zeros(len(store), dtype=np.int8)
            for positions in groups.values():
                indices = primaries[positions]
                mask[indices] = 1
                covariance = np.ascontiguousarray(store.masked_mat(smask(mask)), dtype="<f8")
                mask[indices] = 0
                covariance_file.write(covariance.tobytes())
                sizes.append(len(positions))
                block_primaries.append(offsets[s] + np.asarray(positions, dtype=np.int64))
    np.save(root / "ancestry-means.npy", means, allow_pickle=False)
    np.save(root / "ancestry-rows.npy", rows, allow_pickle=False)
    np.save(root / "ancestry-pattern-ptr.npy", pattern_ptr, allow_pickle=False)
    np.save(root / "ancestry-patterns.npy", local, allow_pickle=False)
    np.save(root / "ancestry-block-sizes.npy", np.asarray(sizes, dtype=np.int64), allow_pickle=False)
    np.save(root / "ancestry-block-primaries.npy",
            np.concatenate(block_primaries) if block_primaries else np.zeros(0, dtype=np.int64), allow_pickle=False)
    return {"gvars": n, "nonzeros": nnz, "patterns": len(lengths), "primaries": int(offsets[-1]),
            "primary_blocks": len(sizes)}


def _read_ancestry(root: Path, info: dict[str, Any]) -> list[gv.GVar]:
    """Restore sparse ancestry into one fresh store; inputs are memory-mapped."""
    means = np.load(root / "ancestry-means.npy", allow_pickle=False)
    rows = np.load(root / "ancestry-rows.npy", allow_pickle=False)
    pattern_ptr = np.load(root / "ancestry-pattern-ptr.npy", allow_pickle=False)
    patterns = np.load(root / "ancestry-patterns.npy", mmap_mode="r", allow_pickle=False)
    sizes = np.load(root / "ancestry-block-sizes.npy", allow_pickle=False)
    block_primaries = np.load(root / "ancestry-block-primaries.npy", allow_pickle=False)
    if (len(means), int(np.sum(np.diff(pattern_ptr)[rows])) if len(rows) else 0) != (info["gvars"], info["nonzeros"]):
        raise CheckpointError("ancestry arrays disagree with metadata")
    data = (np.memmap(root / "ancestry-data.f8", dtype="<f8", mode="r", shape=(info["nonzeros"],))
            if info["nonzeros"] else np.zeros(0))
    total = int(np.sum(sizes.astype(np.int64)**2))
    covariance = (np.memmap(root / "ancestry-block-covariance.f8", dtype="<f8", mode="r", shape=(total,))
                  if total else np.zeros(0))
    factory = gv.gvar_factory()
    store = None
    new_index = np.empty(info["primaries"], dtype=np.intp)
    position = cursor = 0
    for size in sizes.tolist():
        block = np.array(covariance[cursor:cursor + size*size]).reshape(size, size)
        primaries = factory(np.zeros(size), block)
        new_index[block_primaries[position:position + size]] = [p.internaldata[1].indices()[0] for p in primaries]
        store = primaries[0].cov
        position += size
        cursor += size*size
    if store is None:
        store = factory(0., 0.).cov
    mapped: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    result = []
    offset = 0
    for mean, p in zip(means.tolist(), rows.tolist()):
        entry = mapped.get(p)
        if entry is None:
            targets = new_index[patterns[pattern_ptr[p]:pattern_ptr[p + 1]]]
            order = np.argsort(targets, kind="stable")
            entry = mapped[p] = (np.ascontiguousarray(targets[order]), order)
        targets, order = entry
        k = len(targets)
        derivative = svec(k)
        derivative.assign(np.ascontiguousarray(np.asarray(data[offset:offset + k])[order], dtype=float), targets)
        offset += k
        result.append(gv.GVar(mean, derivative, store))
    return result


def _unpack(payload: dict[str, Any]) -> list[gv.GVar]:
    locations: dict[tuple[int, int], int] = {}
    # All restored variables use one fresh store, independent of live values.
    factory = gv.gvar_factory()
    store = None
    for sid, indices, covariance in payload["blocks"]:
        primaries = factory(np.zeros(len(indices)), covariance)
        for old, primary in zip(indices, primaries):
            locations[sid, int(old)] = int(primary.internaldata[1].indices()[0])
            store = primary.cov
    if store is None:
        store = factory(0., 0.).cov
    result = []
    for mean, sid, indices, weights in payload["rows"]:
        derivative = svec(len(indices))
        mapped = np.asarray([locations[sid, int(i)] for i in indices], dtype=np.intp)
        order = np.argsort(mapped)
        derivative.assign(np.asarray(weights, dtype=float)[order], mapped[order])
        result.append(gv.GVar(mean, derivative, store))
    return result


_CHECKPOINT_SCHEMA = 3
_METADATA = "metadata.json"
_MANIFEST = "manifest.json"


def _archive_metadata(archive: zipfile.ZipFile) -> dict[str, Any]:
    """Validate metadata and inventory before extracting any payload."""
    names = archive.namelist()
    members = set(names)
    if len(members) != len(names):
        raise CheckpointError("duplicate checkpoint member")
    try:
        metadata = json.loads(archive.read(_METADATA))
        if not isinstance(metadata, dict):
            raise CheckpointError("invalid checkpoint metadata")
        schema, stage, checksums = (metadata[key] for key in ("schema", "stage", "sha256"))
        if type(schema) is not int or schema not in (1, 2, _CHECKPOINT_SCHEMA) or not isinstance(stage, str):
            raise CheckpointError("checkpoint schema or stage mismatch")
        versions = metadata.get("versions")
        if not isinstance(versions, dict) or not isinstance(versions.get("gvar"), str):
            raise CheckpointError("missing checkpoint gvar version")
        ancestry = ("ancestry.pkl",) if schema == 1 else _ANCESTRY
        required = {"objects.pkl", *ancestry}
        if (not isinstance(checksums, dict) or not required.issubset(checksums)
                or any(name not in required and not re.fullmatch(r"response-[0-9]+\.npy", name)
                       for name in checksums)
                or any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                       for digest in checksums.values())):
            raise CheckpointError("invalid checkpoint payload inventory or checksum")
        expected = {_METADATA, *checksums}
        if schema == _CHECKPOINT_SCHEMA:
            expected.add(_MANIFEST)
        if members != expected:
            raise CheckpointError("checkpoint member inventory mismatch")
        if schema == _CHECKPOINT_SCHEMA:
            manifest = json.loads(archive.read(_MANIFEST))
            verify_manifest(manifest, f"stage-checkpoint/{stage}", checksums)
            description = {key: value for key, value in metadata.items() if key != "artifact_id"}
            if (metadata.get("artifact_id") != manifest["artifact_id"]
                    or manifest["details"] != {"metadata_sha256": json_sha256(description)}):
                raise CheckpointError("checkpoint metadata checksum mismatch")
        return metadata
    except CheckpointError:
        raise
    except (KeyError, ValueError, TypeError, zipfile.BadZipFile) as error:
        raise CheckpointError(f"invalid checkpoint metadata: {error}") from error


class StageCheckpoint:
    """Versioned, checksummed, atomic local checkpoint of a complete stage graph."""

    @staticmethod
    def metadata(path: str | Path) -> dict[str, Any]:
        """Read verified descriptive metadata without loading payloads."""
        with zipfile.ZipFile(path) as archive:
            return _archive_metadata(archive)

    @staticmethod
    def save(path: str | Path, result: T, *, stage: str) -> dict[str, Any]:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(dir=target.parent) as directory:
            root = Path(directory)
            with (root / "objects.pkl").open("wb") as stream:
                pickler = _Pickler(stream, root)
                pickler.dump(result)
            ancestry = _write_ancestry(pickler.values, root)
            payload_names = ("objects.pkl", *_ANCESTRY, *pickler.responses.values())
            metadata = {
                "schema": _CHECKPOINT_SCHEMA, "stage": stage, "ancestry": ancestry,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "python": platform.python_version(),
                "versions": _software_versions(),
                "software_source_sha256": {
                    name: _sha(Path(module.__file__))
                    for name, module in tuple(sys.modules.items())
                    if name.startswith("betafn._analysis_engine") and getattr(module, "__file__", None)
                    and str(module.__file__).endswith(".py")
                },
                "result_type": f"{type(result).__module__}.{type(result).__qualname__}",
                "configuration": repr(getattr(result, "configuration", None)),
                "gvars": ancestry["gvars"],
                "primary_blocks": ancestry["primary_blocks"],
                "sha256": {name: _sha(root / name) for name in payload_names},
                "preparation_seconds": time.monotonic() - started,
                "trusted_pickle": True,
            }
            if stage == "processing" and getattr(result, "inventory", None) is not None:
                metadata["input_files"] = [
                    {"path": str(entry.path.resolve()), "sha256": _sha(entry.path)}
                    for entry in result.inventory.entries
                ]
                metadata["theory"] = repr(getattr(result, "theory", None))
            manifest = make_manifest(f"stage-checkpoint/{stage}", metadata["sha256"],
                                     details={"metadata_sha256": json_sha256(metadata)})
            metadata["artifact_id"] = manifest["artifact_id"]
            (root / _METADATA).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            (root / _MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            archive = root / "checkpoint"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as output:
                for name in (_METADATA, _MANIFEST, *payload_names):
                    output.write(root / name, name)
            archive.replace(target)
        return metadata

    @staticmethod
    def load(path: str | Path, *, stage: str) -> Any:
        with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory() as directory:
            metadata = _archive_metadata(archive)
            if metadata["stage"] != stage:
                raise CheckpointError("checkpoint schema or stage mismatch")
            if metadata["versions"]["gvar"] != importlib.metadata.version("gvar"):
                raise CheckpointError("checkpoint requires the recorded gvar version")
            root = Path(directory)
            for name, checksum in metadata["sha256"].items():
                try:
                    with archive.open(name) as source, (root / name).open("wb") as destination:
                        shutil.copyfileobj(source, destination)
                except zipfile.BadZipFile as error:
                    raise CheckpointError(f"checkpoint checksum mismatch: {name}") from error
                if _sha(root / name) != checksum:
                    raise CheckpointError(f"checkpoint checksum mismatch: {name}")
            if metadata["schema"] != 1:
                values = _read_ancestry(root, metadata["ancestry"])
            else:   # schema 1: one pickled payload (written before 2026-10-29)
                with (root / "ancestry.pkl").open("rb") as stream:
                    values = _unpack(pickle.load(stream))
            with (root / "objects.pkl").open("rb") as stream:
                result = _Unpickler(stream, values, root).load()
            _check_one_loop_method(result)
            return result


def _check_one_loop_method(result):
    """Reject a processed stage graph carrying the retired divisor."""
    from ..stages.one_loop.oln import ConstantModeEvidence
    from ..stages.process import ProcessingResult

    ancestor = result
    while ancestor is not None and not isinstance(ancestor, ProcessingResult):
        ancestor = getattr(ancestor, "source", None)
    if ancestor is None:
        return
    for ensemble in ancestor.ensembles:
        for channel in ensemble.channels:
            evidence = channel.correction
            if (evidence is not None and evidence.method == "finite-volume-one-loop-normalization"
                    and not isinstance(evidence, ConstantModeEvidence)):
                raise CheckpointError("obsolete one-loop checkpoint; reprocess with exact constant modes")


def _scientific_configuration(configuration: Any) -> str:
    ignored = {"checkpoint_path", "load_checkpoint", "save_checkpoint", "workers", "verbosity", "display"}  # display: plots only
    return repr(tuple((f.name, getattr(configuration, f.name))
                      for f in fields(configuration) if f.name not in ignored))


def _source_fingerprint(source):
    """Compare archived state, including sparse GVar ancestry, without running a stage."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with (root / "objects.pkl").open("wb") as stream:
            pickler = _Pickler(stream, root)
            pickler.dump(source)
        _write_ancestry(pickler.values, root)
        return tuple((p.name, _sha(p)) for p in sorted(root.iterdir()))


def _check_active_source(result, active):
    if active is None:
        return
    saved = getattr(result, "source", None)
    while saved is not None and type(saved) is not type(active):
        saved = getattr(saved, "source", None)
    if saved is None or _source_fingerprint(saved) != _source_fingerprint(active):
        raise CheckpointError("checkpoint has a different upstream source from the active result")


def checkpointed(stage: str) -> Callable:
    """Apply stage IO to direct configuration.run and facade execution."""
    def decorate(run: Callable) -> Callable:
        @wraps(run)
        def execute(self: Any, source: Any = None, **kwargs: Any) -> Any:
            if getattr(self, "production", False):
                from ..stages.process import ProcessingResult
                from ..stages.production import resolve_production
                ancestor = source
                while ancestor is not None and not isinstance(ancestor, ProcessingResult):
                    ancestor = getattr(ancestor, "source", None)
                theory = getattr(ancestor, "theory", None)
                if theory is None:
                    raise CheckpointError("production stage needs a source with a recorded theory; use RunningCoupling for checkpoint-only loading")
                return resolve_production(theory, self, source=source).run(source, **kwargs)
            for name in ("load_checkpoint", "save_checkpoint"):
                if not isinstance(getattr(self, name), bool):
                    raise CheckpointError(f"{name} must be bool")
            path = self.checkpoint_path
            if (self.load_checkpoint or self.save_checkpoint) and path is None:
                raise CheckpointError("checkpoint_path is required when loading or saving")
            started = time.monotonic()
            if self.load_checkpoint:
                result = StageCheckpoint.load(path, stage=stage)
                if _scientific_configuration(result.configuration) != _scientific_configuration(self):
                    raise CheckpointError("saved scientific configuration differs from requested configuration")
                _check_active_source(result, source if source is not None else kwargs.get("_active_source"))
                theory = kwargs.get("theory")
                saved_theory = getattr(result, "theory", None)
                if theory is not None and saved_theory is not None and theory != saved_theory:
                    raise CheckpointError("checkpoint theory differs from requested theory")
            else:
                result = run(self, source, **kwargs)
                started = time.monotonic()
            if self.save_checkpoint:
                StageCheckpoint.save(path, result, stage=stage)
            if (self.load_checkpoint or self.save_checkpoint) and self.verbosity:
                print(f"[Checkpoint] {stage}: {'loaded' if self.load_checkpoint else 'computed'}"
                      f"{' and saved' if self.save_checkpoint else ''}; {time.monotonic()-started:.2f}s")
            return result
        return execute
    return decorate
