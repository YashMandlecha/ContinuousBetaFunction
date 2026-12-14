"""Separate flow/operator results with shared upstream source ancestry."""
from types import SimpleNamespace

FLOW_LABELS={'wilson':'Wilson flow','Zflow':'Zeuthen flow'}
OP_LABELS={'p':'Wilson operator','c':'clover operator','s':'Symanzik operator','common':'common operator continuum'}


def label(flow,operator):
    return f'{FLOW_LABELS.get(flow,flow)} / {OP_LABELS.get(operator,operator)}'


def combine_results(results):
    if not results:raise ValueError('No flow results')
    first=next(iter(results.values()))
    if any(tuple(r.configuration.flow_times)!=tuple(first.configuration.flow_times) for r in results.values()):
        raise ValueError('Combined displays require identical selected times across flows')
    return SimpleNamespace(curves=tuple(c for r in results.values() for c in r.curves),
        configuration=first.configuration,
        report=lambda:'\n\n'.join(FLOW_LABELS.get(f,f)+'\n'+r.report() for f,r in results.items()))


def lambda_results_by_flow(results,*,reference_g2,tolerance):
    from .nf0_lambda import zero_toolkit_lambda_results
    functions={};normalizations={}
    for flow,result in results.items():
        source,values=zero_toolkit_lambda_results(result,reference_g2=reference_g2,tolerance=tolerance)
        functions[flow]=source
        normalizations.update({(flow,op):value for op,value in values.items()})
    return functions,normalizations
