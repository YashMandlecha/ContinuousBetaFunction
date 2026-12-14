"""Support-aware joint prediction range; an explicit toolkit diagnostic policy.

Coverage comes from the fitted (operator,time) slices. Outside their common
coupling interval, correlated data-minus-surface residuals test whether the
joint continuation remains consistent with those data. No extra fit is made.
Residual propagation follows Bruno--Sommer, DOI 10.1016/j.cpc.2022.108643;
these range thresholds are a toolkit heuristic, not a calibrated confidence test.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING
import gvar as gv
import numpy as np
from ..fitting.source_covariance import source_covariance
from .chiral import _bounds


if TYPE_CHECKING:
    from .joint import JointCurve, JointInterpolationContinuum
    from .joint_average import JointAveragedCurve
    from .iv import InfiniteVolumeResult


@dataclass(frozen=True)
class JointRangeEvidence:
    full: tuple[float, float]
    common: tuple[float, float]
    selected: tuple[float, float]
    reason: str
    # bin lower/upper, largest operator-mean pull and relative deviation, failure
    bins: tuple[tuple[float, float, float, float, bool], ...] = ()

    def report(self) -> str:
        return f'automatic coupling range={self.selected}; full={self.full}; common={self.common}; {self.reason}'


@dataclass(frozen=True)
class JointRange:
    """Extend beyond common coverage while the existing fit stays consistent.

    Require at least two flow times to reach the outer endpoint. In each of
    eight coupling bins beyond common support, test operator-wise mean residuals
    using their full source covariance. Stop at the first of two successive
    bins with BOTH >3-sigma and >10% mean deviations for an operator. All choices
    are configurable; this is a diagnostic output cut, never a data-fit mask.
    """
    minimum_flow_times: int = 2
    maximum_pull: float = 3.
    maximum_fractional_deviation: float = .1
    bins: int = 8
    consecutive_failures: int = 2

    def __post_init__(self) -> None:
        if (type(self.minimum_flow_times) is not int or self.minimum_flow_times < 2
                or type(self.bins) is not int or self.bins < 2
                or type(self.consecutive_failures) is not int or not 1 <= self.consecutive_failures <= self.bins
                or not np.isfinite([self.maximum_pull,self.maximum_fractional_deviation]).all()
                or min(self.maximum_pull,self.maximum_fractional_deviation) <= 0):
            raise ValueError('invalid automatic joint-range thresholds')

    def run(self, curve: JointCurve | JointAveragedCurve, source: InfiniteVolumeResult,
            configuration: JointInterpolationContinuum) -> JointRangeEvidence:
        # Select precisely the time/operator coordinates supplied to this fit.
        if hasattr(curve,'members'):
            windows = tuple(m.window for m in curve.members)
            members = tuple((m.bound, m.evidence.means, m.sources, m.response,
                             m.prior_covariance, m.window, w)
                            for m,w in zip(curve.members,curve.weights))
        else:
            windows = ((min(curve.flow_times),max(curve.flow_times)),)
            values = (*curve.coordinates,*curve.values) if configuration.fit.coupling_errors else curve.values
            members = ((curve.bound,curve.evidence.means,values,curve.evidence.response,
                        curve.evidence.prior_covariance,windows[0],1.),)
        channels=[c for trajectory in source.trajectories
                  if float(trajectory.key.identity[0]) in curve.bare_couplings
                  for c in trajectory.channels
                  if c.flow == curve.flow and c.observable in curve.observables]
        available=set.intersection(*(set(c.flow_times)&set(c.beta_flow_times) for c in channels))
        rows=[]
        for c in channels:
            beta=dict(zip(c.beta_flow_times,c.beta))
            for t,x in zip(c.flow_times,c.coupling):
                if t not in available or not any(a <= t <= b for a,b in windows):continue
                if configuration.flow_times is not None and t not in configuration.flow_times:continue
                rows.append((c.observable,t,x,beta[t]))
        x = np.array([float(gv.mean(r[2])) for r in rows])
        full = float(min(x)),float(max(x))
        slices = {(o,t):(min(x[i] for i,r in enumerate(rows) if r[:2]==(o,t)),
                         max(x[i] for i,r in enumerate(rows) if r[:2]==(o,t))) for o,t,*_ in rows}
        common = float(max(v[0] for v in slices.values())),float(min(v[1] for v in slices.values()))
        times = sorted({t for _,t in slices})
        upper_by_time = sorted((max(hi for (o,tt),(lo,hi) in slices.items() if tt==t) for t in times),reverse=True)
        upper = (upper_by_time[self.minimum_flow_times-1] if len(times)>=self.minimum_flow_times else common[1])
        if common[0] >= common[1]:
            raise ValueError('automatic joint range needs a nonempty common-coverage anchor')
        upper = max(common[1],upper)
        if upper <= common[1]:
            return JointRangeEvidence(full,common,(full[0],upper),'insufficient outer flow-time coverage')
        edges = np.linspace(common[1],upper,self.bins+1)
        evidence = []; streak = 0
        from ..fitting.joint_average import FlowTimeMeasure
        outer = min(a for a,b in windows),max(b for a,b in windows)
        measure = FlowTimeMeasure(outer)
        time_weights = dict(zip(times,measure.weights(np.asarray(times))))
        # Parameter GVars retain correlations with observed data. Prior covariance
        # is added analytically at bin level, without independent variables per point.
        prepared=[]
        for bound,means,sources,response,prior,window,weight in members:
            p=np.array([gv.gvar_function(sources,float(m),r) for m,r in zip(means,response)])
            prepared.append((bound,p,prior,window,weight))
        for j,(lo,hi) in enumerate(zip(edges,edges[1:])):
            worst_pull = worst_fraction = 0.; bad = False
            for op in sorted({r[0] for r in rows}):
                predictions=[]
                for bound,p,prior,window,weight in prepared:
                    keep=[r for r,u in zip(rows,x) if r[0]==op and lo < u <= hi and window[0] <= r[1] <= window[1]]
                    if not keep:continue
                    u=np.array([r[2] for r in keep],dtype=object)
                    if not configuration.fit.coupling_errors:
                        u=np.asarray(gv.mean(u))
                    inv=1/np.array([r[1] for r in keep])
                    y=np.array([r[3] for r in keep],dtype=object)
                    w=np.array([time_weights[r[1]] for r in keep]);w/=w.sum()
                    ops=tuple(op for _ in keep) if bound.observables else None
                    residual=w@(y-bound.evaluate(u,inv,p,ops))
                    variance=float(source_covariance([residual])[0,0])
                    if prior is not None:
                        local=gv.gvar_factory()(gv.mean(p),np.ones(len(p)))
                        pred=w@bound.evaluate(np.asarray(gv.mean(u)),inv,local,ops)
                        grad=np.asarray(gv.deriv(pred,local))
                        variance+=float(grad@prior@grad)
                    predictions.append((weight,float(gv.mean(residual)),max(variance,0.),float(w@gv.mean(y))))
                if not predictions:continue
                w=np.array([p[0] for p in predictions]);w/=w.sum()
                means=np.array([p[1] for p in predictions]);mean=float(w@means)
                variance=float(w@np.array([p[2] for p in predictions])+w@((means-mean)**2))
                sd=np.sqrt(variance)
                pull=abs(mean)/sd if sd else (np.inf if mean else 0.)
                fraction=abs(mean)/max(abs(float(w@np.array([p[3] for p in predictions]))),1e-300)
                worst_pull=max(worst_pull,pull);worst_fraction=max(worst_fraction,fraction)
                bad |= pull>self.maximum_pull and fraction>self.maximum_fractional_deviation
            evidence.append((float(lo),float(hi),float(worst_pull),float(worst_fraction),bool(bad)))
            streak=streak+1 if bad else 0
            if streak >= self.consecutive_failures:
                upper=float(edges[j-self.consecutive_failures+1])
                return JointRangeEvidence(full,common,(full[0],upper),'persistent outer data/model deviation',tuple(evidence))
        reason=('outer data/model deviations within thresholds; minimum flow-time coverage sets endpoint'
                if upper < full[1] else 'outer data/model deviations within thresholds; full fitted endpoint retained')
        return JointRangeEvidence(full,common,(full[0],float(upper)),reason,tuple(evidence))
