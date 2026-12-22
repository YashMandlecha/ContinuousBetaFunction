"""One process pool for all chiral-scale scenarios is scheduling only.

ChiralScaleAnalysis.run with workers>1 and scale scenarios now sends every
scenario's candidates to averaging.run_pooled. Each average must equal the one
the per-scenario parallel route (model.run(..., workers=2)) gives: the same
candidate tasks, the same assembly, the same live ancestry.
"""
from dataclasses import replace

import gvar as gv
import numpy as np


def test_pooled_scenarios_equal_per_scenario_parallel_runs(tmp_path):
    from betafn.toolkit_support import load_analysis_engine
    load_analysis_engine()
    from betafn.synthetic_scale_fixture import example
    from betafn._analysis_engine.chiral_scale import MasslessBeta, MassInputs
    f, c, _ = example(tmp_path)
    plan = c.model.reference_plan
    model = replace(c.model, plans=(plan, replace(plan, low_fm2=.010)), prior_probabilities=(1., 1.))
    xi0 = plan.xi
    c = replace(c, verbosity=0, workers=2, model=model,
                scale_variations=(xi0/np.sqrt(2), xi0*np.sqrt(2)))
    pooled = c.run(f)

    beta = MasslessBeta.from_continuum(f, region=c.region, flow=c.flow, observable=c.observable,
                                       extension=c.beta_extension)
    data = pooled.physical
    masses = pooled.masses
    metric = model.weighting_metric(data, beta, masses=masses, coefficients=c.coefficients)
    expected = [replace(model.run(data, beta, masses=masses, coefficients=c.coefficients,
                                  weighting_covariance=metric, workers=2), weighting=model.weighting)]
    for xi in c.scale_variations:
        varied = replace(model, plans=tuple(replace(p, xi=xi) for p in model.plans),
                         reference_plan=replace(model.reference_plan, xi=xi))
        expected.append(replace(varied.run(data, beta, masses=masses, coefficients=c.coefficients,
                                           weighting_covariance=metric, workers=2), weighting=model.weighting))
    got = [pooled.central, *(r for _, r in pooled.scale_variations)]
    assert [xi for xi, _ in pooled.scale_variations] == list(c.scale_variations)
    for a, b in zip(got, expected):
        assert a.weighting == b.weighting and a.common_covariance_sha256 == b.common_covariance_sha256
        np.testing.assert_array_equal(a.weights, b.weights)
        for x, y in zip(a.members, b.members):
            assert x.plan == y.plan
            np.testing.assert_array_equal(gv.mean([x.t0_fm2, *x.parameters]), gv.mean([y.t0_fm2, *y.parameters]))
        # Inputs are rebuilt per call (the live basis differs only by object identity),
        # so compare propagated covariances, not GVar objects.
        live = [a.t0_fm2, b.t0_fm2, *(m.t0_fm2 for m in a.members), *(m.t0_fm2 for m in b.members)]
        C = gv.evalcov(live)
        n = len(a.members)
        # The average adds fresh BAIC mixture-noise primaries in each call, so only
        # its mean, variance and within/between parts can coincide.
        assert gv.mean(a.t0_fm2) == gv.mean(b.t0_fm2)
        np.testing.assert_allclose(C[0, 0], C[1, 1], rtol=1e-12)
        assert (a.within_model_sd_fm2, a.between_model_sd_fm2) == (b.within_model_sd_fm2, b.between_model_sd_fm2)
        np.testing.assert_allclose(C[2:2+n, 2:2+n], C[2+n:, 2+n:], rtol=1e-12, atol=0)
