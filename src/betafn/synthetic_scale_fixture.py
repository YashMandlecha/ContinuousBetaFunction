# Adapted from Curtis Taylor Peterson, MIT; see _analysis_engine/LICENSE.
"""Synthetic finite-running recovery and source-preserving stage handoffs."""
from dataclasses import replace
import hashlib
import json

import gvar as gv
import numpy as np
import pytest

import betafn._analysis_engine as gf
from betafn._analysis_engine import chiral_scale as cs, lambda_parameter as lp, strong_coupling as sc
from betafn._analysis_engine.chiral_scale._trajectory import Trajectory
from betafn._analysis_engine.fitting.interpolation_models import BoundInterpolationModel
from betafn._analysis_engine.lambda_parameter.beta import _Member


def example(tmp_path):
    theory = gf.PerturbativeBetaFunction(nf=4, nc=3)
    bound = BoundInterpolationModel(gf.AdditivePerturbativeModel(2, 1), theory.coefficients, 1.)
    coefficient = gv.gvar(-.00001, .000001)
    member = _Member(bound, (float(gv.mean(coefficient)),), 1.,
                     (coefficient-gv.mean(coefficient),), coefficient*0)
    weak = lp.ContinuumBeta(('weak', 'wilson', 'common'), (.7, 7.), (member,), True)
    full = replace(weak, key=('all', 'wilson', 'common'), ultraviolet=False, measured_domain=(.7, 16.))
    functions = lp.ContinuumBetaFunctions(4, 3, (weak, full), provenance=('Synthetic coupled regions.',))
    beta = cs.MasslessBeta.from_continuum(functions)
    tr = Trajectory(beta, None, order=1)
    times = np.array([.008, .010, .012, .014, .016, .018, .020])
    a = np.array([.04, .05, .07, .08]); truth = .030
    chi, mass, _ = tr.parts(np.log(truth), times)
    continuum = chi+mass['delta']+1.1*(times/.016)**2-.25*(times/.016)**3
    log = np.log(times/.016); x = a[:, None]**2/times
    y = continuum[None, :]+(-.7+.1*log)*x+(.12-.03*log)*x*x
    mean = np.r_[a, y.ravel()]
    sd = np.r_[np.full(4, .00015), np.full(y.size, .015)]
    common = np.r_[a*.001, np.tile(.02*continuum, 4)]
    covariance = np.diag(sd*sd)+np.outer(common, common)
    names = ('fine', 'medium', 'coarse', 'coarsest')
    labels = [n+'/a_fm' for n in names]
    labels += [n+f'/symanzik/s/0.025/u/{t:g}' for n in names for t in times]
    np.savez(tmp_path/'physical.npz', labels=labels, mean=mean, covariance=covariance)
    (tmp_path/'physical.json').write_text(json.dumps(dict(
        spacing_convention=dict(flow='symanzik', observable='s', tree_level_correction=True),
        tree_level_normalization=True, ensembles=[dict(ensemble=n) for n in names], times_fm2=list(times))))
    plan = cs.ChiralScalePlan(cutoff='log1', cutoff_degree=2, mass_order=1,
                             allow_exploratory=True, quality_trials=128)
    configuration = cs.ChiralScaleAnalysis(
        data=cs.PhysicalFlowProjection(tmp_path/'physical.npz', tmp_path/'physical.json'),
        model=cs.ChiralScaleModelAverage((plan,), (1.,), plan), verbosity=1)
    return functions, configuration, truth

