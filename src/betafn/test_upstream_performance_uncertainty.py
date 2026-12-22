# Adapted from Curtis Taylor Peterson, GradientFlowRGToolkit 5d07b1d; MIT, see _analysis_engine/LICENSE.
"""Batched standard deviations agree exactly with gvar's own per-value sdev."""
import gvar as gv
import numpy as np

from betafn._analysis_engine.core.uncertainty import standard_deviations


def test_batched_sdev_matches_gvar_on_mixed_covariance_structure():
    rng = np.random.default_rng(7)
    root = rng.normal(size=(4, 4))
    correlated = gv.gvar(rng.normal(size=4), root @ root.T + np.eye(4))
    independent = gv.gvar(rng.normal(size=6), rng.uniform(.1, 2., size=6))
    # A second store: values from separate factories never share primaries.
    other = gv.gvar_factory()(rng.normal(size=3), rng.uniform(.1, 1., size=3))
    weights = rng.normal(size=(5, 10))
    combined = [w[:4] @ correlated + w[4:] @ independent for w in weights]
    # Uses only one member of the correlated block, plus an unrelated primary.
    partial = [2.*correlated[1] - independent[3], correlated[2]**2]
    curves = [combined, partial, list(other) + [other[0]*other[2]], [1.5, 0.], []]
    for batched, curve in zip(standard_deviations(curves), curves):
        np.testing.assert_allclose(batched, gv.sdev(curve) if curve else [], rtol=1e-13, atol=0)
