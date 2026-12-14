"""Blinded alpha_s running and decoupling with the installed CRunDec library.

The physical-mass scale proxy is deliberately NOT passed off as a calibrated
chiral SmearingRadius. Outputs retain that distinction in every record/plot.
"""
from pathlib import Path
import json
import numpy as np
import gvar as gv


def provisional_alpha_s(blinded_lambda_msbar, radius_result, *, bottom_mass_gev,
                        loops=5, bottom_scale_ratio=1., z_mass_gev=91.1876,
                        normalization_blinded=False):
    if normalization_blinded is not True:
        raise ValueError('Pass an already-blinded sqrt(8t0)*Lambda_MSbar normalization')
    if radius_result.get('scale_convention') != 'physical_2p1p1_t0_proxy':
        raise ValueError('This entry point is only for the explicitly provisional physical-mass proxy')
    if not .5 <= bottom_scale_ratio <= 2:
        raise ValueError('Bottom threshold scale ratio must lie in [0.5,2]')
    import rundec
    if type(loops) is not int or not 1 <= loops <= 5:
        raise ValueError('RunDec running order must be an integer from 1 to 5')
    radius = radius_result['radius_fm']
    inputs = np.array([blinded_lambda_msbar, radius, bottom_mass_gev, z_mass_gev], dtype=object)
    means = np.asarray(gv.mean(inputs), dtype=float)
    if not np.isfinite(means).all() or np.any(means <= 0) or means[3] <= 2*means[2]:
        raise ValueError('Invalid normalization, radius, mass or target scale')

    def calculate(values):
        norm, r, mb, mz = map(float, values)
        lam4 = .1973269804*norm/r  # hbar*c in GeV fm
        mu = bottom_scale_ratio*mb
        if min(mu,mz)/lam4 <= 1.5:
            raise ValueError('Blinded input is outside the RunDec perturbative domain')
        runner = rundec.CRunDec()
        a4 = runner.AlphasLam(lam4, mu, 4, loops)
        if not np.isfinite(a4) or not 0<a4<.8:
            raise ValueError('Nonperturbative or invalid threshold coupling')
        # SI means the input heavy mass is mb(mb), also when mu != mb.
        # RunDec nloops=5 uses four-loop decoupling (the zeroth term is counted).
        a5 = runner.DecAsUpSI(a4, mb, mu, 4, loops)
        alpha = runner.AlphasExact(a5, mu, mz, 5, loops)
        lam5 = runner.DecLambdaUp(lam4, mb, 4, loops)
        direct = runner.AlphasLam(lam5, mz, 5, loops)
        out = np.array([alpha,direct,lam4])
        if not np.isfinite(out).all() or np.any(out<=0):
            raise ValueError('RunDec returned an invalid result')
        return out

    central=calculate(means)
    jacobian=np.empty((3,4))
    for i in range(4):
        h=1e-3*means[i]
        def derivative(step):
            delta=np.eye(4)[i]*step
            return (-calculate(means+2*delta)+8*calculate(means+delta)
                    -8*calculate(means-delta)+calculate(means-2*delta))/(12*step)
        coarse,fine=derivative(h),derivative(h/2)
        if not np.allclose(coarse,fine,rtol=3e-4,atol=1e-9):
            raise RuntimeError('RunDec sensitivity step-size check failed')
        jacobian[:,i]=fine
    # A linear response on the original gvars retains all supplied cross-covariances.
    alpha,direct,lam4 = central+jacobian@(inputs-means)
    return dict(alpha_s_mz=alpha, alpha_s_mz_direct=direct, route_difference=alpha-direct,
                lambda4_gev=lam4, blinded=True, provisional=True,
                running_backend='RunDec', lambda_conversion='RunDec AlphasLam finite-order expansion',
                scale_convention=radius_result['scale_convention'],
                chiral_correction_applied=False, scale_method=radius_result['method'],
                loops=loops, matching_loops=loops-1, bottom_scale_ratio=bottom_scale_ratio,
                uncertainty_scope='Conditional propagated error; omitted physical-to-chiral correction and other undeclared systematics are not included')


def write_provisional_alpha_outputs(normalizations, radius_result, output_root, *,
                                    bottom_mass_gev, loops=5, bottom_scale_ratio=1.,
                                    z_mass_gev=91.1876, variations=True, show=True):
    """normalizations: label -> already blinded MSbar gvar (never CSV means)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from .blinding import add_blinded_watermark
    root=Path(output_root); root.mkdir(parents=True,exist_ok=True)
    rows, results=[],{}
    for label,value in normalizations.items():
        result=provisional_alpha_s(value,radius_result,bottom_mass_gev=bottom_mass_gev,
               loops=loops,bottom_scale_ratio=bottom_scale_ratio,z_mass_gev=z_mass_gev,
               normalization_blinded=True)
        results[label]=result
        rows.append(dict(label=str(label),scenario='central',mean=float(gv.mean(result['alpha_s_mz'])),
                         sdev=float(gv.sdev(result['alpha_s_mz'])),blinded=True,provisional=True,
                         chiral_correction_applied=False,scale_method=radius_result['method'],
                         loops=loops,bottom_scale_ratio=bottom_scale_ratio,
                         running_backend='RunDec',route_difference=float(gv.mean(result['route_difference']))))
        if variations:
            cases=[(loops,s) for s in (.5,1.,2.) if s!=bottom_scale_ratio]
            if loops>1: cases.append((loops-1,bottom_scale_ratio))
            for n,s in cases:
                alt=provisional_alpha_s(value,radius_result,bottom_mass_gev=bottom_mass_gev,
                    loops=n,bottom_scale_ratio=s,z_mass_gev=z_mass_gev,normalization_blinded=True)
                rows.append(dict(label=str(label),scenario=f'loops{n}_threshold{s:g}',
                    mean=float(gv.mean(alt['alpha_s_mz'])),sdev=float(gv.sdev(alt['alpha_s_mz'])),
                    blinded=True,provisional=True,chiral_correction_applied=False,
                    scale_method=radius_result['method'],loops=n,bottom_scale_ratio=s,
                    running_backend='RunDec',
                    route_difference=float(gv.mean(alt['route_difference']))))
    frame=pd.DataFrame(rows)
    if frame.empty: raise ValueError('No blinded normalizations supplied')
    frame.to_csv(root/'alpha_s_provisional_blinded.csv',index=False)
    central=frame[frame.scenario=='central']
    fig,ax=plt.subplots(figsize=(9,max(4,.35*len(central))))
    ax.errorbar(central['mean'],np.arange(len(central)),xerr=central['sdev'],fmt='o')
    ax.set_yticks(np.arange(len(central)),central['label'])
    ax.set_xlabel(r'$\alpha_s^{(5)}(M_Z)$ (blinded)')
    ax.set_title('Provisional physical-mass scale; chiral correction omitted',fontsize=11)
    add_blinded_watermark(fig);fig.tight_layout()
    for ext in ('pdf','png'): fig.savefig(root/f'alpha_s_provisional_blinded.{ext}',bbox_inches='tight')
    if show: plt.show()
    plt.close(fig)
    (root/'alpha_s_provisional_assumptions.json').write_text(json.dumps(dict(
        scale_convention=radius_result['scale_convention'],method=radius_result['method'],
        ensembles=radius_result['ensembles'],chiral_correction_applied=False,
        caveat=radius_result['caveat'],calibration_policy=radius_result['calibration_policy'],
        variations='Sensitivity checks only, not independent Gaussian errors or BMA weights',
        statistical_covariance='Live gvars retained; no reconstruction from marginal CSV errors'),indent=2)+'\n')
    return frame,results
