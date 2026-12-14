"""Safe adapter for the version-1 audited flow archive (NPZ plus JSON).

This format was introduced by the nf2p1p1 ingestion workflow. No pickle is read.
Exact-grid cohorts are reassembled by stream and configuration label; common
measured times are selected explicitly, with every omitted tail/gap recorded.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from betafn._analysis_engine.core.errors import ConfigurationError
from betafn._analysis_engine.data.measurements import FlowHistory
from betafn._analysis_engine.setup import EnsembleKey
from betafn._analysis_engine.stages.statistics.replicas import Replica, ReplicaLayout


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


class FlowArchive:
    """Catalog adapter with verified NPZ digests and explicit quarantine exclusion."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self._manifest = json.loads((self.path / "manifest.json").read_text())
        if self._manifest.get("schema_version") != 1:
            raise ConfigurationError("unsupported audited flow archive version")
        self._partitions = tuple(p for a in self._manifest["numeric_archives"] for p in a["partitions"])
        self.manifest_digest = _digest(self.path / "manifest.json")

    @property
    def ensembles(self):
        return tuple(sorted({p["ensemble"] for p in self._partitions}))

    def _path(self, relative):
        path = (self.path / relative).resolve()
        if not path.is_relative_to(self.path):
            raise ConfigurationError("archive entry escapes the archive directory")
        return path

    def load(self, ensemble, *, cadence, variants=("wil40", "sym40"), observables=("p", "s", "c"), discard_fraction=0.):
        """Select common configurations and common measured times for each channel.

        Discard the requested fraction from the beginning of EACH independent
        stream, after joining its cohorts and aligning variants. Cadence is
        explicit, in configuration-label units. All three sea masses are retained.
        """
        if ensemble not in self.ensembles:
            raise ConfigurationError("ensemble is absent from the audited archive")
        variants, observables = tuple(variants), tuple(observables)
        if not variants or len(set(variants)) != len(variants) or any(v not in ("wil20", "wil40", "sym20", "sym40") for v in variants):
            raise ConfigurationError("select unique Wilson/Symanzik flow variants")
        if not observables or len(set(observables)) != len(observables) or any(o not in ("p", "s", "c") for o in observables):
            raise ConfigurationError("select unique p/s/c operators")
        if not np.isfinite(discard_fraction) or not 0 <= discard_fraction < 1:
            raise ConfigurationError("discard_fraction must be in [0,1)")
        groups, provenance, exclusions, metadata = defaultdict(list), [], [], []
        for part in self._partitions:
            if part["ensemble"] != ensemble or part["variant"] not in variants:
                continue
            if part["disposition"] != "selected":
                exclusions.append((part["path"], f"quarantined gauge checksum: {part['configuration_count']} histories"))
                continue
            path = self._path(part["portable_path"])
            if _digest(path) != part["portable_sha256"]:
                raise ConfigurationError(f"archive data checksum mismatch: {path.name}")
            meta_path = path.with_suffix(".json")
            meta = json.loads(meta_path.read_text())
            if meta["ensemble"] != ensemble or meta["stream"] != part["stream"] or meta["disposition"] != "selected":
                raise ConfigurationError("partition metadata disagrees with archive selection")
            expected_flow = "wilson" if part["variant"].startswith("wil") else "symanzik"
            expected_step = .025 if part["variant"].endswith("40") else .05
            if meta["flow"] != expected_flow or meta["dt"] != expected_step or not meta["Es_is_already_symanzik"]:
                raise ConfigurationError("flow, step size, or energy convention disagrees with archive contract")
            with np.load(path, allow_pickle=False) as data:
                ids = np.asarray(data["configuration_ids"])
                if ids.ndim != 1 or ids.dtype.kind not in "iu":
                    raise ConfigurationError("configuration labels must be a one-dimensional integer array")
                times = np.asarray(data["flow_times"], dtype=float)
                values = {o: data["E"+o].T.copy() for o in observables}
            if len(set(ids.tolist())) != len(ids) or np.any(np.diff(ids) <= 0):
                raise ConfigurationError("configuration labels are not uniquely ordered")
            if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                raise ConfigurationError("archive times are not finite and strictly increasing")
            if any(v.shape != (len(ids),len(times)) or not np.isfinite(v).all() for v in values.values()):
                raise ConfigurationError("archive energy array violates the declared axes")
            groups[(part["variant"], part["stream"])].append((ids,times,values))
            metadata.append(meta)
            provenance.extend((f"{part['portable_path']} sha256={part['portable_sha256']}",
                               f"{meta_path.relative_to(self.path)} sha256={_digest(meta_path)}"))
        if not metadata:
            raise ConfigurationError("no nonquarantined measurements match the selection")
        first = metadata[0]
        if any(m["geometry"] != first["geometry"] or m["beta"] != first["beta"] or m["bare_masses"] != first["bare_masses"] for m in metadata):
            raise ConfigurationError("archive partitions disagree on ensemble identity")
        ns, ny, nz, nt = first["geometry"]
        masses = tuple(first["bare_masses"][m] for m in ("light","strange","charm"))
        key = EnsembleKey(str(first["beta"]), f"l{ns}l{ny}l{nz}t{nt}", str(masses[0]))
        streams = sorted({stream for _,stream in groups})
        replicas, retained = [], {}
        for stream in streams:
            sets = []
            for variant in variants:
                chunks = groups.get((variant,stream), ())
                ids = [int(i) for chunk in chunks for i in chunk[0]]
                if len(set(ids)) != len(ids):
                    raise ConfigurationError("grid cohorts duplicate a stream/configuration identity")
                sets.append(set(ids))
            common = sorted(set.intersection(*sets))
            for dropped in sorted(set.union(*sets) - set(common)):
                exclusions.append((f"{stream}/{dropped}", "configuration unavailable in every selected variant"))
            cut = int(np.floor(len(common)*discard_fraction))
            exclusions.extend((f"{stream}/{i}", f"declared initial-stream cut fraction={discard_fraction:g}") for i in common[:cut])
            ids = tuple(common[cut:])
            if len(ids) < 2:
                raise ConfigurationError(f"stream {stream} has fewer than two aligned retained configurations")
            retained[stream] = ids
            replicas.append(Replica(stream,ids,cadence))
        layout = ReplicaLayout(tuple(replicas))
        assembled = []
        for variant in variants:
            chunks = [(s,c) for s in streams for c in groups[(variant,s)] if set(c[0].tolist()) & set(retained[s])]
            common_times = sorted(set.intersection(*(set(c[1].tolist()) for _,c in chunks)))
            if len(common_times) < 5:
                raise ConfigurationError("fewer than five common measured flow times")
            for stream,(_,times,_) in chunks:
                removed = sorted(set(times.tolist()) - set(common_times))
                if removed:
                    exclusions.append((f"{variant}/{stream}/flow-times", f"common measured-grid selection omits {removed}"))
            lookup = {}
            for stream,(ids,times,values) in chunks:
                indices = np.searchsorted(times,common_times)
                for row,cfg in enumerate(ids):
                    if cfg in retained[stream]:
                        lookup[(stream,int(cfg))] = {o:values[o][row,indices] for o in observables}
            for observable in observables:
                array = np.stack([lookup[(r.name,cfg)][observable] for r in replicas for cfg in r.coordinates])
                assembled.append((variant,observable,common_times,array))
        provenance.append("manifest.json sha256="+self.manifest_digest)
        provenance.append(f"selection: variants={variants}, operators={observables}, cadence={cadence}, discard_fraction={discard_fraction:g}, common-measured-grid")
        return tuple(FlowHistory(key, "wilson" if v.startswith("wil") else "symanzik", o,
                     .025 if v.endswith("40") else .05, layout, tuple(t), x, masses,
                     tuple(sorted(provenance)), tuple(sorted(set(exclusions)))) for v,o,t,x in assembled)
