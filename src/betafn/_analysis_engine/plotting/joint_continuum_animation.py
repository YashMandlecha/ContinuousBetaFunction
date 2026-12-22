"""Slow, uncertainty-preserving animations of joint cutoff surfaces.

Presentation requested by Curtis Taylor Peterson. At fixed renormalized u,
the fitted coordinate a²/t moves to zero; this is a cutoff extrapolation,
not evolution of u along an RG trajectory. Model-average weights stay fixed.
Bands retain each member's full prediction covariance and mixture spread.

Rendering/export uses Matplotlib FuncAnimation, Animation.to_jshtml and
PillowWriter (https://matplotlib.org/stable/api/animation_api.html).
HTML frames are embedded SVG; GIF is an explicitly requested raster export.
Dense drawing grids never carry the original GVar ancestry.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Mapping
import uuid
import re

import gvar as gv
import numpy as np

from ..core.errors import PlottingError
from ..fitting.source_covariance import source_covariance
from ..stages.joint import JointResult
from ..stages.joint_average import JointAverageResult
from .plots import Plot
from .style import PlotStyle
from ._colors import distinct_colors
from .joint_members import _member_moments
from ..core.uncertainty import paired_moments
from ._sampling import display_indices, validate_thinning

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.animation import FuncAnimation
    from ..coupling import RunningCoupling
    from ..stages.joint import JointCurve
    from ..stages.joint_average import JointAveragedCurve

MeasuredRows = dict[float, list[tuple[gv.GVar, gv.GVar]]]
DataSlice = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@dataclass
class AnimatedFigure:
    """One animation, with reusable compact frames and a fixed-axis figure."""
    figure: Figure
    animation: FuncAnimation
    inverse_times: np.ndarray
    fitted_interval: tuple[float, float]
    export_gif: bool = False
    dpi: int = 100
    fps: float = 6.
    frame_count: int = 0
    autoplay: bool = True
    _html: str | None = field(default=None, init=False, repr=False)

    def to_html(self) -> str:
        """Self-contained SVG playback with pause/scrub and viewport zoom/pan."""
        import matplotlib as mpl
        if self._html is not None:
            return self._html
        with mpl.rc_context({"animation.frame_format":"svg", "animation.embed_limit":256.}):
            body = self.animation.to_jshtml(fps=self.fps, embed_frames=True, default_mode="loop")
        # Replace Matplotlib's optional remote icon stylesheet with local
        # Unicode controls so the exported animation works fully offline.
        icons = """<style>
.fa:before{font-style:normal}
.fa-play:before{content:"▶"}.fa-pause:before{content:"Ⅱ"}
.fa-step-backward:before{content:"◀|"}
.fa-step-forward:before{content:"|▶"}
.fa-fast-backward:before{content:"|◀"}.fa-fast-forward:before{content:"▶|"}
.fa-plus:before{content:"+"}.fa-minus:before{content:"−"}
.fa-flip-horizontal{display:inline-block;transform:scaleX(-1)}
</style>"""
        body = re.sub(r'<link\b[^>]*href="https://maxcdn\.bootstrapcdn\.com/[^>]*>', icons, body)
        identifier = "gfrg_" + uuid.uuid4().hex
        # Only the rendered viewport is transformed; playback controls stay fixed.
        # SVG remains crisp, and a user-selected view persists across frames.
        controls = (
            f'<div id="{identifier}">{body}<div style="text-align:center">'
            '<button type="button" data-zoom="1.3">Zoom +</button> '
            '<button type="button" data-zoom="0.769230769">Zoom −</button> '
            '<button type="button" data-reset="1">Reset view</button>'
            '<small> Shift+wheel to zoom; drag to pan. Playback controls above.</small></div></div>'
        )
        script = """
<script>
(function(){
const host=document.getElementById('IDENTIFIER'), image=host.querySelector('img');
if(!image)return;
const viewport=image.parentElement;
viewport.style.overflow='hidden'; viewport.style.touchAction='none';
image.style.transformOrigin='0 0'; image.style.userSelect='none'; image.draggable=false;
let scale=1, x=0, y=0, drag=null;
function draw(){image.style.transform='translate('+x+'px,'+y+'px) scale('+scale+')';}
function zoom(factor,cx,cy){
 const next=Math.min(12,Math.max(1,scale*factor)), ratio=next/scale;
 x=cx-(cx-x)*ratio; y=cy-(cy-y)*ratio; scale=next;
 if(scale===1){x=0;y=0;} draw();
}
host.querySelectorAll('[data-zoom]').forEach(b=>b.onclick=()=>{
 const r=viewport.getBoundingClientRect();zoom(Number(b.dataset.zoom),r.width/2,r.height/2);
});
host.querySelector('[data-reset]').onclick=()=>{scale=1;x=0;y=0;draw();};
viewport.addEventListener('wheel',e=>{
 if(!e.shiftKey)return;e.preventDefault();
 const r=viewport.getBoundingClientRect();zoom(Math.exp(-e.deltaY*.002),e.clientX-r.left,e.clientY-r.top);
},{passive:false});
viewport.addEventListener('pointerdown',e=>{drag=[e.clientX-x,e.clientY-y];viewport.setPointerCapture(e.pointerId);});
viewport.addEventListener('pointermove',e=>{if(drag&&scale>1){x=e.clientX-drag[0];y=e.clientY-drag[1];draw();}});
viewport.addEventListener('pointerup',()=>{drag=null;});
if(AUTOPLAY)setTimeout(()=>{const play=host.querySelector('button[title="Play"]');if(play)play.click();},500);
})();
</script>"""
        self._html = controls + script.replace("IDENTIFIER",identifier).replace("AUTOPLAY","true" if self.autoplay else "false")
        return self._html

    def save(self, path: str | Path) -> None:
        """Export self-contained HTML or a Pillow GIF, without ffmpeg."""
        from matplotlib.animation import PillowWriter
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".html":
            path.write_text("<!doctype html><meta charset='utf-8'><title>Joint continuum animation</title>"
                            + self.to_html(), encoding="utf-8")
        elif path.suffix == ".gif":
            width,height=self.figure.get_size_inches()*self.dpi
            if width*height*4*self.frame_count > 512*1024**2:
                raise PlottingError("GIF would buffer more than 512 MiB; reduce dpi or frames")
            self.animation.save(path, writer=PillowWriter(fps=self.fps), dpi=self.dpi)
        else:
            raise PlottingError("animation export must be .html or .gif")


@dataclass(frozen=True)
class AnimationCollection:
    """One synchronized operator animation per bare-coupling region/flow action."""
    animations: Mapping[str, AnimatedFigure]

    def __post_init__(self) -> None:
        object.__setattr__(self, "animations", MappingProxyType(dict(self.animations)))

    def _ipython_display_(self) -> None:
        """The universal plot executor controls display."""


def _single_moments(curve: JointCurve, x: np.ndarray, inverse: float, observable: str,
                    covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    local = gv.gvar_factory()(gv.mean(curve.parameters),np.ones(len(curve.parameters)))
    prediction = curve.bound.evaluate(x,np.asarray(inverse),local,observable)
    gradient = np.asarray(gv.deriv(prediction,local))
    variance = np.sum((gradient@covariance)*gradient,axis=1)
    return np.asarray(gv.mean(prediction),float),np.sqrt(np.maximum(variance,0.))


def _average_moments(curve: JointAveragedCurve, x: np.ndarray, inverse: float,
                     observable: str) -> tuple[np.ndarray, np.ndarray]:
    # Explicit cutoff continuation: unlike interpolation-only moments(), this
    # evaluates every member down to zero with the original fixed BMA weights.
    mean = np.zeros(len(x)); variance = np.zeros(len(x)); mass = 0.
    for member,weight in zip(curve.members,curve.weights):
        if not weight:
            continue
        value,error = _member_moments(member,x,inverse,observable)
        total=mass+weight
        delta=value-mean
        variance += weight*error**2+mass*weight/total*delta**2
        mean += weight/total*delta
        mass=total
    return mean,np.sqrt(np.maximum(variance,0.))


def _fit_data(result: JointResult, curve: JointCurve | JointAveragedCurve,
              observable: str) -> MeasuredRows:
    """Actual measured (x,y) pairs that entered this fitted surface."""
    rows=defaultdict(list)
    if isinstance(result,JointAverageResult):
        ids={id(value) for value in curve._sources}
        for trajectory in result.source.trajectories:
            if float(trajectory.key.identity[0]) not in curve.bare_couplings:
                continue
            for channel in trajectory.channels:
                if (channel.flow,channel.observable)!=(curve.flow,observable):
                    continue
                x=dict(zip(channel.flow_times,channel.coupling))
                y=dict(zip(channel.beta_flow_times,channel.beta))
                for time in sorted(x.keys() & y.keys()):
                    if id(y[time]) in ids:
                        rows[time].append((x[time],y[time]))
    else:
        ops=curve.point_observables or (curve.observable,)*len(curve.point_times)
        for time,x,y,op in zip(curve.point_times,curve.coordinates,curve.values,ops):
            if op==observable:
                rows[time].append((x,y))
    return rows


def _data_arrays(records: MeasuredRows, selected_times: list[float | None],
                 domain: tuple[float, float], normalized: bool,
                 thin: bool, max_points: int) -> dict[float, DataSlice]:
    """Batch uncertainty extraction for displayed measurements only."""
    prepared={}
    xs=[];ys=[]
    for time in sorted({t for t in selected_times if t is not None}):
        points=[(x,y) for x,y in records.get(time,[]) if domain[0]<=float(gv.mean(x))<=domain[1]]
        if not points:
            continue
        x=np.asarray([float(gv.mean(p[0])) for p in points])
        shown=display_indices(x,thin=thin,max_points=max_points)
        start=len(xs)
        for i in shown:
            gx,gy=points[i]
            xs.append(gx)
            ys.append(gy)
        prepared[time]=(start,len(xs))
    if not xs:
        return {}
    mx,my=np.asarray(gv.mean(xs)),np.asarray(gv.mean(ys))
    vx,vy,cxy=np.zeros((3,len(xs)))
    # Sparse derivative extraction itself needs bounded batches when pooling
    # makes every measured value depend on tens of thousands of primaries.
    # Transform numeric pair moments, never lineage-heavy measured GVars.
    for start in range(0,len(xs),32):
        stop=start+32
        vx[start:stop],vy[start:stop],cxy[start:stop]=paired_moments(xs[start:stop],ys[start:stop])
    if normalized:
        vy=vy/mx**4+4*my**2*vx/mx**6-4*my*cxy/mx**5
        my=my/mx**2
    dx,dy=np.sqrt(np.maximum(vx,0.)),np.sqrt(np.maximum(vy,0.))
    return {time:(mx[a:b],my[a:b],dx[a:b],dy[a:b]) for time,(a,b) in prepared.items()}


@dataclass(frozen=True, kw_only=True)
class JointContinuumAnimation(Plot):
    """Animate finite-cutoff beta bands to the continuum, for every joint family.

    The horizontal coordinate is renormalized g² throughout. The initial time
    must lie in the displayed fit-window envelope. Frames decrease a²/t to zero.
    Text explicitly identifies the continuation beyond fitted times.
    """
    source: JointResult | None = None
    regions: tuple[str,...] | None = None
    flows: tuple[str,...] | None = None
    observables: tuple[str,...] | None = None
    normalized: bool = False
    extend_to_zero: bool = True
    perturbative_loops: tuple[int,...] = (1,2,3,4)
    perturbative_range: tuple[float,float] | None = None
    show_data: bool = True
    thin: bool = True
    max_points: int = 12
    coupling_range: tuple[float,float] | None = None
    start_time: float | None = None
    frames: int = 72
    duration: float = 12.
    endpoint_pause: float = 2.
    points: int = 600
    export_gif: bool = False
    autoplay: bool = True
    dpi: int = 144
    default_xlabel: ClassVar[str] = r"$g_{\mathrm{GF}}^2$"

    @property
    def default_ylabel(self) -> str:
        return r"$\beta_{\mathrm{GF}}/g_{\mathrm{GF}}^4$" if self.normalized else r"$\beta_{\mathrm{GF}}$"

    def __post_init__(self) -> None:
        validate_thinning(self.thin,self.max_points)
        if not isinstance(self.show_data,bool):
            raise PlottingError("show_data must be bool")
        for name,minimum in (("frames",3),("points",3),("dpi",40)):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<minimum:
                raise PlottingError(f"{name} must be an integer >= {minimum}")
        if not np.isfinite(self.duration) or self.duration<=0 or not np.isfinite(self.endpoint_pause) or self.endpoint_pause<0:
            raise PlottingError("duration must be positive and endpoint_pause nonnegative")
        if not all(isinstance(value,bool) for value in (self.normalized,self.export_gif,self.autoplay,self.extend_to_zero)):
            raise PlottingError("normalized, export_gif, autoplay and extend_to_zero must be bool")
        if any(isinstance(loop,bool) or loop not in (1,2,3) for loop in self.perturbative_loops):
            raise PlottingError("perturbative loop orders must be 1,2,3")
        if self.perturbative_range is not None:
            low,high=self.perturbative_range
            if not np.isfinite(low+high) or not 0<=low<high:
                raise PlottingError("perturbative_range needs finite 0 <= lower < upper")
        if self.start_time is not None and (not np.isfinite(self.start_time) or self.start_time<=0):
            raise PlottingError("start_time must be positive and finite")
        if self.coupling_range is not None:
            low,high=self.coupling_range
            if not np.isfinite(low+high) or not 0<=low<high:
                raise PlottingError("coupling_range must be nonnegative finite increasing endpoints")

    def _ultraviolet_track(self, result, curve, observable, inverse):
        """(mean, error, inside, x-offset fraction) per frame for the LPT point at g^2 = 0, or None.

        Normalized plots always show it when the members' cutoff model carries an UltravioletConstraint: the
        lattice-PT value -b0 + Delta(t/a^2) +- error at the displayed flow time, filled inside the constrained
        times, hollow outside, absent beyond the tabulated flow times."""
        if not self.normalized:
            return None
        members=curve.members if isinstance(result,JointAverageResult) else (curve,)
        constraint=next((uv for m in members
                         if (uv:=getattr(getattr(m.bound.model,'artifacts',None),'ultraviolet',None)) is not None),None)
        if constraint is None or observable not in constraint.operators:
            return None
        times=np.asarray(constraint.flow_times); order=np.argsort(times); times=times[order]
        delta=np.asarray(dict(constraint.values)[observable])[order]
        error=np.asarray(dict(constraint.errors)[observable])[order]
        b0=float(result.theory.coefficients[0])
        mean=np.full(len(inverse),np.nan); err=np.full(len(inverse),np.nan); inside=np.zeros(len(inverse),bool)
        for i,v in enumerate(inverse):
            if v>0 and times[0]-1e-10<=1/v<=times[-1]+1e-10:
                mean[i]=-b0+np.interp(1/v,times,delta); err[i]=np.interp(1/v,times,error)
                inside[i]=constraint.times is None or constraint.times[0]-1e-10<=1/v<=constraint.times[1]+1e-10
        rank=sorted(constraint.operators).index(observable)
        return mean,err,inside,.006*(rank-(len(constraint.operators)-1)/2)

    def render(self, coupling: RunningCoupling | None, *, style: PlotStyle,
               legend: bool) -> AnimationCollection:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from ._display import PlotFigure
        from .processing import _escape
        result=self.source or getattr(coupling,"joint_result",None)
        if not isinstance(result,JointResult):
            raise PlottingError("pass a completed joint result or fit one first")
        operators=sorted({op for curve in result.curves for op in curve.observables})
        operator_colors=dict(zip(operators,distinct_colors(len(operators))))
        groups=defaultdict(list)
        for curve in result.curves:
            if ((self.regions is None or curve.region in self.regions)
                    and (self.flows is None or curve.flow in self.flows)):
                for observable in curve.observables:
                    if self.observables is None or observable in self.observables:
                        groups[curve.region,curve.flow].append((curve,observable))
        if not groups:
            raise PlottingError("no joint curves match the animation selection")
        outputs={}
        with mpl.rc_context({"text.usetex":style.usetex}),plt.ioff():
            for (region,flow),entries in sorted(groups.items()):
                windows=[member.window for curve,_ in entries for member in curve.members] if isinstance(result,JointAverageResult) else [
                    (min(curve.flow_times),max(curve.flow_times)) for curve,_ in entries]
                low=min(window[0] for window in windows)
                high=max(window[1] for window in windows)
                initial=low if self.start_time is None else self.start_time
                if not low<=initial<=high:
                    raise PlottingError(f"start_time must lie in the fitted time envelope [{low:g}, {high:g}]")
                # Cosine easing slows both ends without changing the fitted model.
                inverse=(1+np.cos(np.linspace(0,np.pi,self.frames)))/(2*initial)
                inverse[-1]=0.
                records=[_fit_data(result,curve,observable) if self.show_data else {}
                         for curve,observable in entries]
                measured=sorted({time for rows in records for time in rows if initial<=time<=high})
                data_times=[]
                for i,v in enumerate(inverse):
                    if v and 1/v<=high+1e-10 and measured:
                        time=min(measured,key=lambda t:abs(t-1/v))
                        inverse[i]=1/time
                        data_times.append(time)
                    else:
                        data_times.append(None)
                fps=(self.frames-1)/self.duration
                schedule=np.r_[np.arange(self.frames),np.full(round(self.endpoint_pause*fps),self.frames-1)]
                if len(entries)*self.frames*self.points*16 > 128*1024**2:
                    raise PlottingError("animation frames exceed 128 MiB; reduce points or frames")
                profiles=[]
                visible_bounds=[]
                covariance_cache={}
                for (curve,observable),record in zip(entries,records):
                    lower,upper=curve.domain
                    measured_lower=lower
                    if self.extend_to_zero:
                        pole_domain=curve.pole_free_domain
                        if pole_domain is not None and pole_domain[0]>0:
                            raise PlottingError("UV extension needs a pole-free interval covering zero")
                        lower=0.
                    if self.coupling_range is not None:
                        lower=max(lower,self.coupling_range[0]); upper=min(upper,self.coupling_range[1])
                    if not lower<upper:
                        continue
                    x=(upper*np.linspace(0.,1.,self.points)**1.5 if lower==0
                       else np.linspace(lower,upper,self.points))
                    # Evaluate normalized curves at positive u. An exact zero
                    # endpoint is added only where the model fixes its limit;
                    # ordinary cutoff constants must not be forced to vanish.
                    if self.normalized and lower==0:
                        x[0]=min(1.e-5,upper/(self.points*1000))
                    scale=x*x if self.normalized else np.ones_like(x)
                    if isinstance(result,JointAverageResult):
                        values=[_average_moments(curve,x,float(v),observable) for v in inverse]
                    else:
                        if id(curve) not in covariance_cache:
                            covariance_cache[id(curve)]=source_covariance(curve.parameters)
                        values=[_single_moments(curve,x,float(v),observable,covariance_cache[id(curve)]) for v in inverse]
                    means=np.asarray([row[0] for row in values])/scale
                    errors=np.asarray([row[1] for row in values])/scale
                    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(errors)):
                        raise PlottingError("joint animation encountered a non-finite prediction")
                    supported=x>=min(measured_lower,upper)
                    if not np.any(supported):
                        supported=np.ones_like(x,dtype=bool)
                    visible_bounds.append((float(np.min((means-errors)[:,supported])),
                                           float(np.max((means+errors)[:,supported]))))
                    if self.normalized and lower==0:
                        members=curve.members if isinstance(result,JointAverageResult) else (curve,)
                        models=[m.bound.model.continuum for m in members]
                        matched=all(getattr(model,'matching_loops',getattr(model,'loops',0))>=1
                                    for model in models)
                        zero_mean=np.full(len(inverse),np.nan)
                        zero_error=np.full(len(inverse),np.nan)
                        if matched:
                            zero_mean[-1]=-result.theory.coefficients[0]
                            zero_error[-1]=0.
                        x=np.r_[0.,x]
                        means=np.column_stack((zero_mean,means))
                        errors=np.column_stack((zero_error,errors))
                    data=_data_arrays(record,data_times,(max(lower,measured_lower),upper),self.normalized,self.thin,self.max_points)
                    profiles.append((curve,observable,x,means,errors,data,
                                     self._ultraviolet_track(result,curve,observable,inverse)))
                if not profiles:
                    raise PlottingError("coupling_range does not intersect this joint region")
                figure=plt.figure(FigureClass=PlotFigure,figsize=style.panel_size,layout="constrained")
                axis=figure.add_subplot()
                axis.set_xlabel(self.default_xlabel,fontsize=style.label_size)
                axis.set_ylabel(self.default_ylabel,fontsize=style.label_size)
                style.decorate(axis)
                artists=[]; seen=set()
                for curve,observable,x,means,errors,data,track in profiles:
                    color=operator_colors[observable]
                    # Shared continuum is drawn once; separate-operator fits
                    # retain distinct continuum bands and labels.
                    if id(curve) not in seen:
                        common=len(curve.observables)>1
                        continuum_color=".2" if common else color
                        label="Continuum" if common else f"{observable}: continuum"
                        axis.fill_between(x,means[-1]-errors[-1],means[-1]+errors[-1],
                                          color=continuum_color,alpha=style.band_alpha,linewidth=0)
                        axis.plot(x,means[-1],color=continuum_color,linestyle="--",
                                  linewidth=style.line_width,label=label)
                        seen.add(id(curve))
                    line,=axis.plot(x,means[0],color=color,label=observable,linewidth=style.line_width)
                    band=axis.fill_between(x,means[0]-errors[0],means[0]+errors[0],
                                           color=color,alpha=style.band_alpha,linewidth=0)
                    artists.append([line,band,color,x,means,errors,data,None,track,None])
                if any(row[6] is not None for row in profiles):
                    axis.errorbar([],[],yerr=[],fmt='D',color='.25',mfc='.25',markersize=style.marker_size,
                                  label=r'LPT $-b_0+\Delta(t/a^2)$')
                ymin=min(row[0] for row in visible_bounds)
                ymax=max(row[1] for row in visible_bounds)
                padding=.08*max(ymax-ymin,abs(ymax)*.01,1e-12)
                axis.set_ylim(ymin-padding,ymax+padding)
                axis.set_xlim(min(row[2][0] for row in profiles),max(row[2][-1] for row in profiles))
                limits=axis.get_xlim(),axis.get_ylim()
                from ._perturbative import known_loops, loop_label, loop_linestyle
                for loop in known_loops(result.theory, self.perturbative_loops):
                    xx=np.linspace(*(self.perturbative_range or limits[0]),200)
                    yy=result.theory.over_g4(xx,loops=loop) if self.normalized else result.theory(xx,loops=loop)
                    axis.plot(xx,yy,color='.4',linestyle=loop_linestyle(loop, alternate=True),
                              linewidth=style.line_width,label=loop_label(loop))
                axis.set_xlim(limits[0]);axis.set_ylim(limits[1])
                if legend:
                    axis.legend(frameon=False,fontsize=style.legend_size*.55,
                                loc='lower center',bbox_to_anchor=(.5,1.01),
                                ncol=len(axis.get_legend_handles_labels()[0]),
                                handlelength=1.6,columnspacing=.9)
                status=figure.suptitle("",fontsize=style.tick_size*.7)
                def update(index: int, *, artists=artists, axis=axis, status=status,
                           inverse=inverse, windows=tuple(windows), data_times=tuple(data_times),
                           marker_size=style.marker_size, heading=_escape(f'{region} / {flow}',usetex=style.usetex)) -> tuple:
                    v=float(inverse[index])
                    support=[a-1e-10<=1/v<=b+1e-10 for a,b in windows] if v else []
                    state=("Continuum" if v==0 else "Fitted window" if all(support) else
                           "Mixed fit-window support" if any(support) else "Cutoff extrapolation")
                    time=r"\infty" if v==0 else f"{1/v:.2f}"
                    status.set_text(heading+rf"   $t/a^2={time},\quad a^2/t={v:.4f}$   "+state)
                    for artist in artists:
                        line,band,color,x,means,errors,data,points=artist[:8]
                        if points is not None:
                            points.remove()
                            artist[7]=None
                        if artist[9] is not None:
                            artist[9].remove()
                            artist[9]=None
                        track=artist[8]
                        if track is not None and np.isfinite(track[0][index]):
                            offset=track[3]*(axis.get_xlim()[1]-axis.get_xlim()[0])
                            filled=bool(track[2][index])
                            artist[9]=axis.errorbar([offset],[track[0][index]],yerr=[track[1][index]],fmt='D',color=color,
                                                    mfc=color if filled else 'none',markersize=marker_size,capsize=2,
                                                    elinewidth=.9,zorder=5,clip_on=False)
                        time_key=data_times[index]
                        if time_key in data:
                            mx,my,dx,dy=data[time_key]
                            artist[7]=axis.errorbar(mx,my,xerr=dx,yerr=dy,fmt="o",mfc=color,
                                                   color=color,markersize=marker_size,capsize=2,
                                                   elinewidth=.8,zorder=4)
                        line.set_ydata(means[index])
                        band.remove()
                        artist[1]=axis.fill_between(x,means[index]-errors[index],means[index]+errors[index],
                                                   color=color,alpha=style.band_alpha,linewidth=0)
                    return (status,*[a[0] for a in artists],*[a[1] for a in artists])
                update(0)
                animation=FuncAnimation(figure,update,frames=schedule,interval=1000/fps,
                                        blit=False,repeat=True,cache_frame_data=False)
                outputs[f"{region}-{flow}"]=AnimatedFigure(figure,animation,inverse,(low,high),
                                                            self.export_gif,self.dpi,fps,len(schedule),self.autoplay)
        return AnimationCollection(outputs)
