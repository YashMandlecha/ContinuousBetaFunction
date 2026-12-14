"""Apply the finite-lattice bare-coupling normalization before differentiating.

The independent local engine supplies the exact constant-mode divisor and its
shared numerical error sources. This adapter does not refit or approximate it.
Cache-only execution is the default: choosing a new correction must not start
an unannounced lattice momentum-sum calculation.
"""
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
import os

import numpy as np


ONE_LOOP_CORRECTIONS = ('one-loop-normalization', 'finite-volume-one-loop-normalization')


@dataclass
class OneLoopProcessor:
    nc: int
    nf: int
    gauge_action: str
    combine: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        from .toolkit_support import load_analysis_engine

        opts = dict(self.options)
        self.allow_compute = opts.pop('allow_compute', False)
        self.workers = opts.pop('workers', 1)
        if not isinstance(self.allow_compute, bool):
            raise ValueError('one-loop allow_compute must be bool')
        if type(self.workers) is not int or self.workers < 1:
            raise ValueError('one-loop workers must be a positive integer')
        allocation = os.environ.get('SLURM_CPUS_PER_TASK')
        if allocation is not None and self.workers > int(allocation):
            raise ValueError('one-loop workers exceed the SLURM CPU allocation')
        dependencies = opts.pop('qcdevol_directory', None)
        load_analysis_engine(qcdevol_directory=dependencies)
        from ._analysis_engine.stages.one_loop import oln

        self.module = oln
        modes = opts.pop('constant_modes', None)
        if modes is not None:
            opts['constant_modes'] = oln.ConstantModeOptions(**modes)
        self.method = oln.FiniteVolumeOneLoopNormalization(**opts)
        # Domain validation and library availability involve no momentum sums.
        self.method.gauge_coefficient(self.gauge_action)
        self.method.sea_for_theory(self.nc, self.nf)
        if oln.native_library() is None:
            raise RuntimeError(
                'One-loop normalization needs the compiled ABI-3 native backend. '
                'No normalization was calculated. Install a compatible backend '
                'before selecting this correction; TLN remains a separate choice.'
            )
        if not self.allow_compute:
            if self.method.recompute:
                raise ValueError('recompute=True requires one-loop allow_compute=True')
            directory = self.method.cache_dir
            if directory is None:
                directory = Path(oln.__file__).resolve().parent / '.cache'
            if not Path(directory).expanduser().exists() or not any(
                Path(directory).expanduser().rglob('*.npz')
            ):
                raise RuntimeError(
                    'Cache-only one-loop normalization: no saved divisor blocks. '
                    'Supply audited compatible caches, or explicitly permit the '
                    'potentially expensive calculation with allow_compute=True.'
                )

    @staticmethod
    def entry(coupling, volume, mass, flow):
        key = SimpleNamespace(
            volume=volume,
            identity=(Decimal(str(coupling).replace('p', '.')), volume,
                      Decimal(str(mass).replace('p', '.'))),
        )
        return SimpleNamespace(key=key, flow=flow)

    def _requests(self, entry, operators, times):
        combine = tuple((target, tuple(weights.items()))
                        for target, weights in (self.combine or {}).items())
        return tuple(self.method.request(
            entry, op, times, nc=self.nc, nf=self.nf,
            gauge_action=self.gauge_action, combine=combine,
        ) for op in operators)

    def validate_entries(self, data, operators):
        """Check ensemble/action/operator contracts before reading raw data."""
        for coupling, volumes in data.items():
            for volume, masses in volumes.items():
                for mass, flows in masses.items():
                    for flow in flows:
                        self._requests(self.entry(coupling, volume, mass, flow), operators, (1.,))

    def _require_cached_coverage(self, requests):
        """Populate the pinned engine's validated node cache without computing.

        Uses the same schema-4 metadata, implementation/backend hashes and file
        validation as the engine. No metadata are rewritten to accept foreign
        caches. Interior-time spline evaluation follows the engine contract.
        """
        oln, method = self.module, self.method
        metadata = oln.request_metadata(
            requests, method.coefficient_atol, method.stratified_cubics,
            method.constant_modes,
        )
        directory = oln._coverage_directory(method.cache_dir, metadata)
        key = ('constant mode nodes', directory, method.recompute)
        if key not in self.cache:
            nodes = {}
            for path in sorted(directory.glob('*.npz'),
                               key=lambda p: (p.stat().st_mtime_ns, p.name)):
                rows = oln._load_constant_modes(path, requests, metadata, any_grid=True)
                if rows is not None:
                    nodes.update((time, (rows, i))
                                 for i, time in enumerate(rows[0].flow_times))
            self.cache[key] = nodes
        nodes = self.cache[key]
        wanted = requests[0].flow_times
        if not nodes or min(wanted) < min(nodes) or max(wanted) > max(nodes):
            raise RuntimeError(
                'Cache-only one-loop normalization: compatible divisor coverage '
                f'is missing for {requests[0].extents}, beta={requests[0].beta}, '
                f't/a^2=[{min(wanted):g},{max(wanted):g}]. No calculation started.'
            )

    def apply(self, energies, times, *, coupling, volume, mass, flow, operators):
        times = np.asarray(times, dtype=float)
        entry = self.entry(coupling, volume, mass, flow)
        requests = self._requests(entry, operators, times)
        if not self.allow_compute:
            self._require_cached_coverage(requests)
        combine = tuple((target, tuple(weights.items()))
                        for target, weights in (self.combine or {}).items())
        with self.module.lattice_threads(self.workers):
            channels = self.method.normalize_channels(
                energies, times, entry, operators,
                nc=self.nc, nf=self.nf, gauge_action=self.gauge_action,
                combine=combine, cache=self.cache,
            )
        return tuple(channels)
