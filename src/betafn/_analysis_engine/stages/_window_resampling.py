"""Conditional Gaussian selection refits sharing all original input correlations.

Selection-criterion uncertainty motivation: Cawley & Talbot, JMLR 11 (2010),
https://www.jmlr.org/papers/v11/cawley10a.html . This is a toolkit diagnostic,
not a proposed replacement for a Monte Carlo history/block bootstrap.
"""
from __future__ import annotations

from collections.abc import Sequence
import gvar as gv
import numpy as np
from scipy import linalg, sparse
from ..fitting.model_average import IndependentFluctuations
from ..execution.progress import Progress
from .windows import (ScalingWindowScan, WindowSelection, SelectionFrequency, VolumeWindowEvidence,
                      Window, _Task, _curves, _assess)


class _SourceDraws:
    """QR compression of primary blocks; all covariance modes are retained."""
    def __init__(self, values: Sequence[gv.GVar]) -> None:
        self.values = tuple(values)
        basis = IndependentFluctuations(self.values)._basis()
        columns: list[int] = []
        data: list[float] = []
        pointers = [0]
        for value in self.values:
            derivative = gv.disassemble([value])[0][1]
            columns.extend(basis.positions[int(i)] for i in derivative.indices())
            data.extend(derivative.values())
            pointers.append(len(data))
        design = sparse.csr_matrix((data, columns, pointers), shape=(len(values), basis.size))
        self.blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for indices, root in basis.blocks:
            block = design[:, indices]
            rows = np.flatnonzero(np.diff(block.indptr))
            if not len(rows):
                continue
            derivatives = block[rows].toarray()
            factor = derivatives*root if root.ndim == 1 else derivatives@root
            # Rectangular QR preserves FF' without a rank/eigenvalue cut.
            compressed = linalg.qr(factor.T, mode='r')[0][:min(factor.shape), :].T
            self.blocks.append((rows, compressed))

    def draw(self, rng: np.random.Generator) -> dict[int, float]:
        noise = np.zeros(len(self.values))
        for rows, factor in self.blocks:
            noise[rows] += factor@rng.normal(size=factor.shape[1])
        return {id(v): float(n) for v, n in zip(self.values, noise)}


def resample(config: ScalingWindowScan, tasks: Sequence[_Task],
             volumes: dict[tuple[Window, str, str], VolumeWindowEvidence],
             baseline: tuple[WindowSelection, ...]) -> tuple[SelectionFrequency, ...]:
    values: dict[int, gv.GVar] = {}
    for task in tasks:
        inputs = (*task.meta[4], *task.meta[5]) if config.fit.fit.coupling_errors else task.meta[5]
        values.update((id(v), v) for v in inputs)
    sampler = _SourceDraws(tuple(values.values()))
    rng = np.random.default_rng(config.resampling.seed)
    counts = {(s.region, s.flow): {w: 0 for w in config.windows} for s in baseline}
    absent = {key: 0 for key in counts}
    failures = {key: 0 for key in counts}
    progress = Progress(config.fit.verbosity, 'Window selection refits', config.resampling.replicates, 'replicates')
    for _ in range(config.resampling.replicates):
        curves, errors = _curves(tasks, config, sampler.draw(rng))
        selections = _assess(config, tasks, curves, volumes)
        for s in selections:
            key = (s.region, s.flow)
            for w in s.selected_windows:
                counts[key][w] += 1
            absent[key] += int(not s.selected_windows)
            expected = sum(t.meta[0][:2] == key for t in tasks)
            failures[key] += int(sum(k[2:4] == key for k in curves) < expected)
        progress.advance(rejected=bool(errors))
    return tuple(SelectionFrequency(*key, tuple(row.items()), absent[key], failures[key]) for key, row in counts.items())
