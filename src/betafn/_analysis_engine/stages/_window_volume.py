"""Existing-volume evidence only; no fit, correction, or volume removal.

Largest-volume comparison follows the validation role of finite-volume studies
in Hasenfratz et al., DOI 10.1103/PhysRevD.108.014502, Secs. III B,C,G.
A nonzero difference estimates a volume effect, not extrapolation bias.
"""
from __future__ import annotations

from collections.abc import Sequence
from .windows import ScalingWindowScan, VolumeWindowEvidence, Window, _Task
from .iv import InfiniteVolumeResult
from .tree_level import LatticeGeometry


def volume_evidence(source: InfiniteVolumeResult, config: ScalingWindowScan,
                    tasks: Sequence[_Task]) -> dict[tuple[Window, str, str], VolumeWindowEvidence]:
    channels = {(float(t.key.identity[0]), ch.flow, ch.observable): ch
                for t in source.trajectories for ch in t.channels}
    measured = {(e.key.identity, ch.flow, ch.observable): ch
                for e in source.source.ensembles for ch in e.channels}
    result = {}
    keys = sorted({(t.window, *t.meta[0][:2]) for t in tasks})
    for window, region, flow in keys:
        selected = [t for t in tasks if t.order == 1 and (t.window, *t.meta[0][:2]) == (window, region, flow)]
        qualities: list[float] = []
        unassessed = 0
        comparisons = []
        failures: list[str] = []
        for task in selected:
            obs, times = task.meta[0][2], task.meta[2]
            probes = tuple(sorted({times[0], times[len(times)//2], times[-1]}))
            for bare in task.meta[1]:
                channel = channels[bare, flow, obs]
                fits = {p.flow_time: p.fit for p in channel.fits}
                for t in times:
                    fit = fits.get(t)
                    if fit is None or fit.q_value is None:
                        unassessed += 1
                    else:
                        qualities.append(fit.q_value)
                if not channel.sources:
                    failures.append(f'{bare}/{obs}: no volume provenance')
                    continue
                key = max(channel.sources, key=lambda k: LatticeGeometry.parse(k.volume).extents[0])
                largest = measured.get((key.identity, flow, obs))
                if largest is None:
                    failures.append(f'{bare}/{obs}: largest-volume channel unavailable')
                    continue
                values = dict(zip(largest.flow_times, largest.coupling))
                beta = source.configuration.derivative.apply(largest.flow_times, largest.coupling, flow_times=probes)
                if beta.exclusions:
                    failures.append(f'{bare}/{obs}: largest-volume derivative unavailable: {beta.exclusions}')
                    continue
                lb = {p.flow_time: p.value for p in beta.points}
                iu = dict(zip(channel.flow_times, channel.coupling))
                ib = dict(zip(channel.beta_flow_times, channel.beta))
                for t in probes:
                    if t not in values or t not in iu or t not in ib or t not in lb:
                        failures.append(f'{bare}/{obs}/{t}: volume comparison unavailable')
                        continue
                    comparisons.append((bare, obs, t, LatticeGeometry.parse(key.volume).extents[0], iu[t]-values[t], ib[t]-lb[t]))
        result[window, region, flow] = VolumeWindowEvidence(min(qualities) if qualities else None,
                                                          unassessed, tuple(comparisons), tuple(failures))
    return result
