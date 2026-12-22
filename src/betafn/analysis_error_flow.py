"""Signed, source-resolved Lambda/alpha variance flow through analysis stages.

Stage nodes trace existing statistical uncertainty; deterministic processing
steps are not assigned independent variances. Assessed variation envelopes are
separate inputs. All exported variances are relative and all values stay blinded.
"""
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import gvar as gv


def alpha_budget_id(alpha):
    """Identify the input covariance and the assessed budget without publishing the inputs."""
    from ._analysis_engine.core.artifact_metadata import json_sha256

    budget = alpha.budget.to_record()
    return json_sha256(dict(inputs=alpha.prediction.inputs.to_record(),
        jacobian=budget['jacobian'], mean=budget['mean'],
        input_variance=budget['input_variance'], systematics=budget['systematic_estimates']))


def check_alpha_flow(flow, alpha):
    if getattr(flow, 'alpha_result_id', '') != alpha_budget_id(alpha):
        raise ValueError('This alpha uncertainty flow belongs to an earlier result. Rerun the alpha covariance-flow cell.')
    return flow.check()


@dataclass(frozen=True)
class VarianceFlow:
    quantity: str
    target: str
    nodes: dict
    paths: tuple
    propagated_variance: float
    total_variance: float
    unassessed: tuple
    blind_id: str = ''
    alpha_result_id: str = ''

    def check(self):
        if not np.isfinite(self.total_variance) or self.total_variance<=0:
            raise ValueError('Variance-flow diagram requires positive finite variance')
        if not np.isfinite(self.propagated_variance) or self.propagated_variance < 0:
            raise ValueError('Propagated variance must be finite and nonnegative')
        source_totals = defaultdict(float)
        for keys,amount in self.paths:
            if keys[-1]!=self.target or not np.isfinite(amount):raise ValueError('Invalid variance path')
            columns=[self.nodes[k]['column'] for k in keys]
            if any(b<=a for a,b in zip(columns,columns[1:])):raise ValueError('Variance path is not a DAG')
            source_totals[keys[0]] += amount
        if not np.isclose(sum(a for _,a in self.paths),self.total_variance,rtol=2e-5,atol=1e-24):
            raise ValueError('Source paths do not reconstruct final variance')
        if any(variance < -2e-5*self.total_variance for variance in source_totals.values()):
            raise ValueError('A source has negative variance after summing its signed paths')
        assessed = sum(variance for key, variance in source_totals.items()
                       if self.nodes[key]['category'] == 'assessed systematic')
        if not np.isclose(self.propagated_variance + assessed,self.total_variance,rtol=2e-5,atol=1e-24):
            raise ValueError('Propagated and assessed contributions do not reconstruct final variance')
        return self

    def allocations(self):
        values=defaultdict(float)
        for keys,a in self.paths:
            for k in keys:values[k]+=a
        return dict(values)

    def to_record(self):
        return dict(quantity=self.quantity,blinded=True,blind_id=self.blind_id,variance_units='squared relative error',
            propagated_relative_error_percent=100*np.sqrt(self.propagated_variance),
            working_relative_error_percent=100*np.sqrt(self.total_variance),
            relative_variance=self.total_variance,unassessed=list(self.unassessed),
            **({'alpha_result_id':self.alpha_result_id} if self.alpha_result_id else {}),
            nodes=self.nodes,allocations=self.allocations(),
            paths=[dict(nodes=list(k),relative_covariance_allocation=float(a)) for k,a in self.paths],
            policy='Stage nodes trace shared propagated uncertainty; do not add node totals. '
                   'Joint interpolation/continuum is one fit. Signed covariance allocations include cancellations. '
                   'Only declared assessed variations are added as systematic envelopes.')


def _node(nodes,key,label,column,category='stage'):
    record=dict(label=label,column=column,category=category)
    if key in nodes and nodes[key]!=record:raise ValueError('Conflicting variance-flow node')
    nodes[key]=record
    return key


def _source(nodes,key,label,kind,attributes=()):
    attrs=dict(attributes)
    if kind=='ensemble':
        bare=attrs.get('bare coupling',key.split('/')[1] if '/' in key else key)
        source=f'bare/{bare}'
        _node(nodes,source,rf'$\beta_b={bare.replace("p", ".")}$',0,'statistical')
        # Retained massless/finite-mass ensemble ancestry is not new noise at
        # the chiral or volume stages; the same allocation traverses them.
        mass=attrs.get('mass','0p00').replace('p','.')
        finite=bare.replace('p','.') in ('7.0','7.00','7.125','7.25','7.50','7.5') and float(mass)>0
        chain=[]
        if finite:chain.append(_node(nodes,'mass','Mass extrapolation',1))
        chain.extend((_node(nodes,'volume','Infinite volume',2),
                      _node(nodes,'joint','Joint interpolation\n+ continuum',3)))
        return source,tuple(chain)
    category={'model-prior':'coefficient prior','model-spread':'model spread',
              'normalization':'normalization numerics',
              'model-mixture':'scale model','systematic':'assessed systematic'}.get(kind,'physical / external')
    source=_node(nodes,key,label,0,category)
    chain=(_node(nodes,'joint','Joint interpolation\n+ continuum',3),) if kind in ('model-prior','model-spread','normalization') else ()
    return source,chain


def lambda_variance_flow(normalization,partition,*,scheme='MSbar',systematics=()):
    from .lambda_source_budget import lambda_source_breakdown,_systematic_rows
    breakdown=lambda_source_breakdown(normalization,partition)
    covariance=np.asarray(breakdown['source_region_covariance'])
    allocations=covariance.sum(axis=2)
    nodes={};paths=[]
    scheme_label=r'\overline{\rm MS}' if scheme=='MSbar' else r'\rm GF'
    if scheme not in ('MSbar','GF'):raise ValueError('Choose GF or MSbar for the Lambda diagram')
    target=_node(nodes,'lambda-result',rf'$\sqrt{{8t_0}}\,\Lambda_{{{scheme_label}}}$',6,'result')
    for group,amounts in zip(partition.groups,allocations):
        source,chain=_source(nodes,group.key,group.label,group.kind,group.attributes)
        for i,(region,amount) in enumerate(zip(normalization.regions,amounts)):
            key=_node(nodes,f'region/{i}',f'{region.name}\n'+rf'$g^2\in[{region.lower:.3g},{region.upper:.3g}]$',4,'integration')
            paths.append(((source,*chain,key,target),float(amount)))
    systematic_rows,studies=_systematic_rows(systematics)
    for i,row in enumerate(systematic_rows):
        key=_node(nodes,f'assessed/{i}',row['name'],0,'assessed systematic')
        step=_node(nodes,'variations','Assessed analysis\nvariations',5,'systematic')
        paths.append(((key,step,target),row['relative_variance']))
    total=breakdown['propagated_relative_variance']+sum(r['relative_variance'] for r in systematic_rows)
    return VarianceFlow('Lambda',target,nodes,tuple(paths),breakdown['propagated_relative_variance'],total,
        tuple(r['name'] for r in studies if r['status']=='not assessed'),normalization.gradient_flow.blind_id).check()


def alpha_variance_flow(alpha,normalization,scale,partition):
    if alpha.budget.to_record().get('source_covariances'):
        return _audited_alpha_variance_flow(alpha,normalization,scale,partition)
    from ._analysis_engine.strong_coupling.graph import AlphaErrorGraph
    graph=AlphaErrorGraph.build(alpha,normalization,scale,sources=partition)
    factor=float(gv.mean(alpha.alpha_s_mz.value))**2
    nodes={};paths=[]
    target=_node(nodes,'alpha-result',r'$\alpha_s^{(5)}(m_Z)$',7,'result')
    for path in graph.paths:
        original=graph.node(path.keys[0])
        source,chain=_source(nodes,original.key,original.label,original.kind,original.attributes)
        later=[]
        if original.key.startswith('radius/'):
            later.append(_node(nodes,'physical-matching','Chiral scale\n(non-beta inputs)',4,'integration / matching'))
        for key in path.keys[1:]:
            item=graph.node(key)
            if key=='alpha':continue
            if key=='propagated':
                later.append(_node(nodes,'running','RunDec running\n+ bottom matching',6))
            elif key.startswith('input/'):
                later.append(_node(nodes,key,item.label,5,'physical input'))
            else:
                # Region integrals and physical-scale contributions each enter
                # one live input; shared beta contributions remain correlated.
                label=item.label
                if key.startswith('radius/'):
                    label='Chiral-scale matching\n'+label
                later.append(_node(nodes,key,label,4,'integration / matching'))
        paths.append(((source,*chain,*later,target),float(path.allocation/factor)))
    return VarianceFlow('alpha_s',target,nodes,tuple(paths),graph.input_variance/factor,
        graph.total_variance/factor,('Unprovided upstream mass/volume/model variations',
         'Unmeasured physical calibration/history covariance and omitted physical corrections'),
         graph.blind_id,alpha_budget_id(alpha)).check()


def _audited_alpha_variance_flow(alpha,normalization,scale,partition):
    """Use the complete conditional mixture partition, including statistical copies.

    J_i (C_g J)_i gives the signed input allocation of source g; summing i
    returns its nonnegative J C_g J. No copied within-model noise is relabeled
    as a between-model contribution.
    """
    from .compact_source_budget import budget_workspace
    budget_workspace(partition, normalization.functions)
    if normalization.functions is not scale.continuum:
        raise ValueError('The uncertainty flow needs the same continuum and scale')
    budget=alpha.budget.to_record();J=np.asarray(budget['jacobian'])
    factor=float(gv.mean(alpha.alpha_s_mz.value))**2
    nodes={};paths=[];lookup={g.label:g for g in partition.groups}
    target=_node(nodes,'alpha-result',r'$\alpha_s^{(5)}(M_Z)$',7,'result')
    running=_node(nodes,'running','RunDec running\n+ bottom matching',6)
    labels=(r'$\sqrt{8t_{0,\chi}}\Lambda_{\overline{\rm MS}}$',
            r'$\sqrt{8t_{0,\chi}}$ [fm]',r'$m_b(m_b)$',r'$M_Z$',r'$\Gamma_Z$')
    for index,item in enumerate(budget['source_covariances']):
        if item['name'] in lookup:
            group=lookup[item['name']]
            source,chain=_source(nodes,group.key,group.label,group.kind,group.attributes)
        else:
            source=_node(nodes,f'audited-source/{index}',item['name'],0,item['category'])
            chain=()
        C=np.asarray(item['covariance']);allocation=J*(C@J)/factor
        for i,amount in enumerate(allocation):
            if amount==0:continue
            stage=[]
            if i==0:stage.append(_node(nodes,'lambda-normalization','Lambda normalization',4))
            elif i==1:stage.append(_node(nodes,'physical-matching','Chiral-scale matching',4))
            input_=_node(nodes,f'input/{i}',labels[i],5,'physical input')
            paths.append(((source,*chain,*stage,input_,running,target),float(amount)))
    for i,item in enumerate(budget['systematic_estimates']):
        source=_node(nodes,f'assessed/{i}',item['name'],0,'assessed systematic')
        paths.append(((source,target),float(item['magnitude']**2/factor)))
    return VarianceFlow('alpha_s',target,nodes,tuple(paths),budget['input_variance']/factor,
        budget['working_combined_sd']**2/factor,
        (*budget.get('source_partition_limitations',
             ('Unmeasured physical calibration/history covariance and unresolved physical autocorrelation',)),
         'Unprovided physical finite-volume, sea-tuning and other systematic variations'),
        alpha.prediction.inputs.normalization.blind_id,alpha_budget_id(alpha)).check()


def write_variance_flow(flow,output_root,*,name,details='',show=True,figure_size=(25,12)):
    """One figure: full propagation DAG plus a signed final-source budget."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle
    from IPython.display import display
    from ._analysis_engine.plotting.error_graph import _ribbon,_spread_labels
    flow.check();root=Path(output_root);root.mkdir(parents=True,exist_ok=True)
    allocations=flow.allocations();nodes=flow.nodes;total=flow.total_variance
    # Fold only equal rendered paths, retaining every covariance contribution
    # in the JSON. No numerical variance is dropped from the diagram.
    folded=defaultdict(float)
    for keys,a in flow.paths:folded[keys]+=a
    active={k:v for k,v in folded.items() if v!=0}
    through=defaultdict(float)
    for keys,a in active.items():
        for key in keys:through[key]+=abs(a)
    columns=defaultdict(list)
    for key in through:columns[nodes[key]['column']].append(key)
    for keys in columns.values():keys.sort(key=lambda k:(nodes[k]['category'],nodes[k]['label']))
    used=sorted(columns);x={c:i for i,c in enumerate(used)}
    span=max(sum(through[k]/total for k in keys) for keys in columns.values())
    scale=.8/span;top={};height={}
    for col,keys in columns.items():
        gap=.16/max(len(keys)-1,1);y=0.
        for key in keys:
            top[key]=y;height[key]=through[key]/total*scale;y+=height[key]+gap
    sources=sorted({keys[0] for keys in active})
    palette=plt.get_cmap('tab20')
    categories={'coefficient prior':'#777777','model spread':'#9467bd','normalization numerics':'#c77c11',
                'physical / external':'#a47732','assessed systematic':'#228b22','scale model':'#b28b35'}
    colors={key:to_rgb(categories.get(nodes[key]['category'],palette(i%20))) for i,key in enumerate(sources)}
    fig=plt.figure(figsize=figure_size)
    grid=fig.add_gridspec(1,2,width_ratios=(3.3,1),left=.085,right=.98,top=.86,bottom=.18,wspace=.14)
    ax=fig.add_subplot(grid[0]);bars=fig.add_subplot(grid[1])
    slots={};right=defaultdict(list);left=defaultdict(list)
    for keys,a in active.items():
        for src,dst in zip(keys,keys[1:]):
            right[src].append((top[dst],keys,a));left[dst].append((top[src],keys,a))
    for side,groups in (('r',right),('l',left)):
        for key,items in groups.items():
            y=top[key]
            for _,keys,a in sorted(items):
                h=abs(a)/total*scale;slots[side,key,keys]=(y,y+h);y+=h
    for keys,a in active.items():
        for src,dst in zip(keys,keys[1:]):
            t0,b0=slots['r',src,keys];t1,b1=slots['l',dst,keys]
            _ribbon(ax,x[nodes[src]['column']]+.025,t0,b0,x[nodes[dst]['column']]-.025,t1,b1,colors[keys[0]],a<0)
    for col,keys in columns.items():
        ordered=sorted(keys,key=lambda k:top[k]+height[k]/2)
        ys=_spread_labels([top[k]+height[k]/2 for k in ordered],.055,0,1.05)
        for key,y in zip(ordered,ys):
            center=top[key]+height[key]/2;xx=x[col]
            ax.add_patch(Rectangle((xx-.025,top[key]),.05,max(height[key],1e-5),color=colors.get(key,'#343434')))
            share=100*allocations[key]/total
            import textwrap
            label=nodes[key]['label']
            if '$' not in label:
                label='\n'.join(textwrap.fill(line,24) for line in label.splitlines())
            label+=f'\n{share:.2f}%'
            flip=col==0
            ax.annotate(label,(xx,center),xytext=(xx+(-.045 if flip else .045),y),
                       ha='right' if flip else 'left',va='center',fontsize=8,
                       bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=.3),
                       arrowprops=dict(arrowstyle='-',lw=.4,color='0.5') if abs(y-center)>.02 else None)
    headings={0:'Sources',1:'Mass limit',2:'Volume limit',3:'Joint fit',4:'Integration / matching',5:'Physical inputs / variations',6:'Lambda / running',7:'Final coupling'}
    for col in used:ax.text(x[col],-.07,headings[col],ha='center',fontsize=9,color='0.3')
    ax.set(xlim=(-.45,max(x.values())+.55),ylim=(1.12,-.13));ax.axis('off')
    source_totals=defaultdict(float)
    for keys,a in flow.paths:source_totals[keys[0]]+=a
    # Category totals form the only additive final budget in this panel.
    budget=defaultdict(float)
    for key,a in source_totals.items():budget[nodes[key]['category']]+=a
    names=list(budget);shares=np.array([100*budget[k]/total for k in names])
    bars.barh(range(len(names)),shares,color=[categories.get(k,'#003366') for k in names])
    for i,(label,share) in enumerate(zip(names,shares)):
        relative=100*np.sqrt(max(budget[label],0.))
        bars.text(max(share,0)+1,i,f'{share:.2f}%\npartial error {relative:.3g}%',va='center',fontsize=9)
    bars.set_yticks(range(len(names)),[n.replace(' / ',' /\n') for n in names],fontsize=9)
    bars.invert_yaxis();bars.set_xlabel('Signed share of final variance (%)',fontsize=10)
    bars.set_xlim(min(-1,float(min(shares))-3),max(110,float(max(shares))+30));bars.grid(axis='x',alpha=.2)
    fig.text(.5,.5,'BLINDED',ha='center',va='center',rotation=25,fontsize=68,color='0.8',alpha=.18)
    fig.text(.98,.98,'Preliminary',ha='right',va='top',fontsize=14,color='0.45')
    import textwrap
    fig.text(.085,.97,flow.quantity+' uncertainty flow; total propagated error '
        +f'{100*np.sqrt(flow.propagated_variance):.4g}%; working total {100*np.sqrt(total):.4g}%',fontsize=13,va='top')
    fig.text(.085,.935,textwrap.fill(details,160),fontsize=9,color='0.35',va='top')
    note='Stage values trace the same source uncertainty: do not add successive stages. Hatched paths are negative covariance allocations. '
    note+='Statistical = massless Monte Carlo sources; physical data/calibration, coefficient priors and assessed systematic envelopes are separate. '
    if flow.unassessed:note+='Unassessed: '+', '.join(flow.unassessed)+'.'
    fig.text(.085,.085,textwrap.fill(note,190),fontsize=9,color='0.3',va='top')
    for ext in ('pdf','png'):fig.savefig(root/f'{name}.{ext}',bbox_inches='tight',dpi=180)
    (root/f'{name}.json').write_text(json.dumps(flow.to_record(),indent=2)+'\n')
    if show:display(fig)
    plt.close(fig)
    return flow
