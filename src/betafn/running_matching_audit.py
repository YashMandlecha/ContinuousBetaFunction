"""Re-evaluate saved BLINDED joint final inputs; never refit or unblind.

The five-input covariance is the original joint snapshot. Marginal physical
scenario radii are used only for declared CENTRAL systematic shifts, never to
reconstruct the missing Lambda--scale covariance. RunDec 3 Sec. 3.1.3,
arXiv:1703.03751, distinguishes conversion and decoupling scales.
"""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import numpy as np
import gvar as gv


def audit_saved_running(strong_directory, scale_record, output_directory):
    from ._analysis_engine.strong_coupling import StrongCouplingInputs,InputCovarianceComponent,SystematicEstimate,SmearingRadius
    from .full_strong_coupling import RunDecStrongCouplingCalculation
    from .run_records import atomic
    root=Path(strong_directory);scale_path=Path(scale_record);out=Path(output_directory)
    inputs=StrongCouplingInputs.load(root/'joint-inputs-blinded.json')
    previous=json.loads((root/'error-budget-blinded.json').read_text())
    previous_prediction=json.loads((root/'alpha-s-blinded.json').read_text())
    scale=json.loads(scale_path.read_text())
    radius=float(scale['central']['smearing_radius_fm']['mean'][0])
    if not np.isclose(radius,gv.mean(inputs.radius.fm),rtol=1e-12,atol=1e-14):
        raise ValueError('Scale scenario record and saved joint inputs belong to different runs')
    if not np.isclose(previous['mean'],previous_prediction['mean'][previous_prediction['names'].index('alpha_s_mz')],rtol=1e-12):
        raise ValueError('Saved alpha prediction and budget belong to different runs')
    components=tuple(InputCovarianceComponent(**item) for item in previous.get('source_covariances',()))
    plan=previous_prediction['plan']
    results={}
    for method in ('asymptotic','canonical'):
        # Keep the saved alpha_s blinding convention; its blinds must be open.
        calculation=RunDecStrongCouplingCalculation(loops=plan['loops'],bottom_scale_ratio=plan['bottom_scale_ratio'],
            rtol=plan['rtol'],lambda_conversion=method,include_lambda_representation=True,
            alpha_blinding=None if plan.get('alpha_blinding') is None else tuple(plan['alpha_blinding']))
        prediction=calculation.run(inputs)
        central=float(gv.mean(prediction.alpha_s_mz.value))
        shifts=[]
        for scenario in scale['scale_variations']:
            varied_radius=float(scenario['result']['smearing_radius_fm']['mean'][0])
            changed=replace(inputs,radius=SmearingRadius(varied_radius,inputs.radius.definition))
            shift=float(gv.mean(calculation.run(changed).alpha_s_mz.value))-central
            shifts.append(dict(xi=scenario['xi'],shift=shift))
        excluded={'SFTX scale variation','running and bottom matching','QCD conversion, running and matching'}
        systematics=[SystematicEstimate(**item) for item in previous['systematic_estimates'] if item['name'] not in excluded]
        if shifts:
            systematics.append(SystematicEstimate('SFTX scale variation',max(abs(s['shift']) for s in shifts),
                'Re-evaluated central shifts from the saved physical scenarios; original joint input covariance retained.'))
        budget=prediction.error_budget(components=components,additional_systematics=tuple(systematics)).to_record()
        budget['source_covariances']=[dict(name=c.name,category=c.category,covariance=c.covariance) for c in components]
        for key in ('physical_input_limitations', 'source_partition_limitations', 'statistical_partition'):
            if key in previous:
                budget[key] = previous[key]
        budget['saved_input_audit_only']=True
        results[method]=dict(plan=prediction.to_record()['plan'],budget=budget,scale_shifts=shifts)
        atomic(out/method/'error-budget-blinded.json',budget)
        atomic(out/method/'alpha-s-blinded.json',prediction.to_record())
    comparison=dict(blinded=True,blind_id=inputs.normalization.blind_id,
        upstream_statistics_recomputed=False,physical_fit_recomputed=False,
        previous_mean=previous['mean'],previous_working_sd=previous['working_combined_sd'],
        results=results,
        inputs_sha256=hashlib.sha256((root/'joint-inputs-blinded.json').read_bytes()).hexdigest(),
        scale_scenarios_sha256=hashlib.sha256(scale_path.read_bytes()).hexdigest(),
        policy='Re-evaluation of the same saved blinded inputs. Upstream statistical/systematic limitations remain; no production output replaced.')
    atomic(out/'comparison-blinded.json',comparison)
    return comparison


def main():
    import argparse
    from .toolkit_support import load_analysis_engine,load_rundec
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strong-directory',required=True)
    parser.add_argument('--scale-record',required=True)
    parser.add_argument('--output-directory',required=True)
    parser.add_argument('--rundec-directory',default=None)
    args=parser.parse_args()
    options = {}
    if args.rundec_directory is not None:
        candidate = Path(args.rundec_directory) / 'qcdevol'
        if candidate.is_dir():
            options['qcdevol_directory'] = candidate
    load_analysis_engine(**options)
    load_rundec(args.rundec_directory)
    result=audit_saved_running(args.strong_directory,args.scale_record,args.output_directory)
    for name,row in result['results'].items():
        b=row['budget']
        print(name,'BLINDED alpha_s =',b['mean'],'; propagated SD =',b['input_sd'],
              '; working SD =',b['working_combined_sd'],flush=True)


if __name__=='__main__':main()
