"""Declared beta-fit scans: joint compactified fit + blinded Lambda only.

A scan processes the data ONCE with the frozen notebook (processing, chiral and
infinite-volume stages, exactly as in a full study run) and then runs the joint
compactified fit and the blinded Lambda integral for every declared
configuration. A configuration is a dictionary of COMPACTIFIED_OPTIONS
overrides (plus optionally 'windows', the COMPACTIFIED_FLOW_WINDOWS). Nothing is
approximated: the fit and Lambda calls are the notebook's own
(``run_joint_analysis`` with the notebook's Birge second pass,
``ContinuumBetaFunctions.from_joint``, ``toolkit_lambda_results`` with the
shared production blind). The t0 fit and alpha_s are NOT computed: use
run_study.py for those once a prior/degree choice is made.

Purpose: choose a robust coefficient prior and check truncation (degree) and
compactification-scale (c) stability quickly (~5-8 min per configuration
instead of ~60 min for a full run).
"""

# |b3^GF| for nf=4 in the coupling normalization of the fit (theory/four_loop_gf.py,
# CompactifiedPolynomialModel.four_loop_coefficient): the natural size of the next
# (five-loop) Taylor coefficient, used as a DATA-INDEPENDENT Taylor-block width.
B3_GF_NF4 = 0.00026875386099113727

DEGREES = (6, 7, 8, 9, 10)
POLES = (4.0, 6.0, 8.0, 12.0, 16.0)


ROBUST = {'empirical_bayes_taylor': False, 'taylor_width': B3_GF_NF4, 'empirical_bayes_decay': False,
          'hyperparameter_penalty': 'gamma2'}


def _grid(base, degrees=DEGREES, poles=(8.0,)):
    out = {}
    for n in degrees:
        for c in poles:
            label = f'N{n}_c{c:g}'
            out[label] = {**base, 'degrees': [n], 'pole_scales': [c]}
    return out


SCANS = {
    # The notebook's EB prior (taylor_width, taylor_decay, prior_width,
    # prior_decay all estimated) with the corrected, strict solver: shows for
    # which degrees the moment equations have a solution at all.
    'eb_notebook': _grid({}),
    # Robust EB (candidate production prior): the one-coefficient Taylor block
    # (five-loop term) is held at the data-independent |b3^GF| (an EB width from
    # one number has one dof, and the Gamma(2) penalty is improper for it); the
    # coefficient-block width and the cutoff width are EB-estimated with the
    # boundary-avoiding Gamma(2) hyperprior (Chung et al. 2013); decays fixed.
    'eb_robust': {**_grid(ROBUST), **_grid(ROBUST, degrees=(8,), poles=(4.0, 6.0, 12.0, 16.0)),
                  **{f'N8_c8_t{f:g}': {**ROBUST, 'taylor_width': f*B3_GF_NF4, 'degrees': [8], 'pole_scales': [8.0]}
                     for f in (0.5, 2.0)},
                  **{f'N8_c8_d{d:g}': {**ROBUST, 'prior_decay': d, 'degrees': [8], 'pole_scales': [8.0]}
                     for d in (0.7, 1.4)}},
    # The same without the penalty: shows whether plain EB switches the free
    # coefficients off (boundary solution) once the Taylor width is fixed.
    'eb_fixed_taylor': _grid({k: v for k, v in ROBUST.items() if k != 'hyperparameter_penalty'}),
    # Function-space (c- and basis-independent) fixed prior: curvature of
    # beta/u^2 in ln u, plus the next Taylor coefficient ~ N(0, |b3|^2).
    'smooth': {**{f'N{n}_c8_s{s:g}': {'prior_mode': 'fixed', 'prior_basis': 'smooth',
                                      'smooth_scale': s, 'taylor_orders': 1, 'taylor_width': B3_GF_NF4,
                                      'degrees': [n], 'pole_scales': [8.0]}
                  for n in DEGREES for s in (0.1,)},
               **{f'N8_c{c:g}_s0.1': {'prior_mode': 'fixed', 'prior_basis': 'smooth', 'smooth_scale': 0.1,
                                      'taylor_orders': 1, 'taylor_width': B3_GF_NF4,
                                      'degrees': [8], 'pole_scales': [c]}
                  for c in (4.0, 6.0, 12.0, 16.0)},
               **{f'N8_c8_s{s:g}': {'prior_mode': 'fixed', 'prior_basis': 'smooth', 'smooth_scale': s,
                                    'taylor_orders': 1, 'taylor_width': B3_GF_NF4,
                                    'degrees': [8], 'pole_scales': [8.0]}
                  for s in (0.05, 0.2)}},
}


# Model average over the truncation (N) and compactification (c) grid with the
# engine's information-criterion weights (weighting='correlated_risk'): neither
# N nor c has a physical value, the robust-prior scan shows real N and c
# dependence, and the data discriminate (poor fits get small weights). The
# average includes the between-model spread in its error.
SCANS['eb_robust_average'] = {
    'N7-10_c4-16': {**ROBUST, 'model_averaging': True, 'degrees': [7, 8, 9, 10],
                    'pole_scales': [4.0, 6.0, 8.0, 12.0, 16.0]},
    'N7-10_c6-12': {**ROBUST, 'model_averaging': True, 'degrees': [7, 8, 9, 10],
                    'pole_scales': [6.0, 8.0, 12.0]},
}

# Flow-time windows (t/a^2) inside the prepared support (PREPARATION_FIT_WINDOW = [2, 6]):
# the lower edge controls cutoff effects (a^2/t <= 1/lo), the upper edge finite-volume
# effects (sqrt(8t)/L); both also move the covered coupling range. Windows beyond [2, 6]
# need new processing (PREPARATION_FIT_WINDOW) and are declared as run_study groups.
WINDOW_CHOICES = ((2.5, 6.0), (3.0, 6.0), (2.0, 5.0), (2.0, 5.5), (2.5, 5.5))
# With the robust prior (the notebook's degree and c); compare with eb_robust at that degree.
SCANS['window'] = {f'w{lo:g}-{hi:g}': {**ROBUST, 'windows': [[lo, hi]]} for lo, hi in WINDOW_CHOICES}

# Preparation-level variants: the data are REPROCESSED with these notebook
# overrides (covariance-estimator layers, IV error scaling); then the chosen
# scans run on that preparation. 'production' is the notebook as saved.
import studies  # noqa: E402  (same folder)

PREPARATIONS = {'production': {}, **studies.COVARIANCE_VARIANTS}
