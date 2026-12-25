"""Declared variation studies of the production Nf=4 analysis.

Every variation is a COMPLETE production run of the maintained notebook pipeline
(processing -> infinite volume -> joint compactified beta fit -> blinded Lambda
-> t0 chiral-scale refit -> RunDec blinded alpha_s^(5)(M_Z)), executed by
``betafn.run_configurable_analysis`` from a frozen snapshot of
``nf4_notebook.ipynb``. Nothing is approximated or re-implemented here: a
variation is only a dictionary of notebook control overrides.

Rule: a variation changes exactly the setting it studies. Everything else is the
notebook's own value, except the normalization-dependent baseline adjustments
listed in ``NORMALIZATIONS`` (documented below and in README.md).
"""

from pathlib import Path

_SCENARIOS = Path(__file__).resolve().parents[1] / 'physical_point_projection' / 'scenarios'

# -------------------------------------------------------------------------
# Normalization baselines.
#
# 'tln': tree-level normalization. The notebook itself states that TLN data need
#   delta beta = O(g^4), i.e. cutoff_coupling_powers=(2,3,4) on x=g^2 (control
#   panel comment, baseline since 19 Dec 2026). The notebook's current
#   (3,4,5) was chosen for one-loop-normalized data, where artifacts start one
#   order higher, so the TLN baseline uses (2,3,4). Nothing else changes.
# 'one-loop': the notebook exactly as saved (one-loop normalization, its own
#   cutoff powers). The normalization cache is read only (allow_compute=False):
#   a variation can never start the hours-long one-loop lattice sums.
# -------------------------------------------------------------------------
NORMALIZATIONS = {
    'tln': {
        'CORRECTION': 'tln',
        'COMPACTIFIED_OPTIONS': {'cutoff_coupling_powers': [2, 3, 4]},
    },
    'one-loop': {
        'CORRECTION': 'one-loop-normalization',
        'ONE_LOOP_PROCESSING_OPTIONS': {'allow_compute': False, 'recompute': False},
    },
}

# Settings every study run shares; none changes a number.
#  - RUN_CHIRAL_SCALE_REFIT: each variation has its own beta function, so its t0
#    fit must be computed once (a matching checkpoint is loaded on resume).
#  - RUN_ALL_VOLUME_STATISTICS: a diagnostic figure of UNUSED ensembles only.
#  - RECORD_NOTEBOOK_RUNS stays as in the notebook; records go to the study folder.
COMMON = {
    'RUN_CHIRAL_SCALE_REFIT': True,
    'RUN_ALL_VOLUME_STATISTICS': False,
}

# Covariance-estimator variants (shared with beta_scans.PREPARATIONS).
COVARIANCE_VARIANTS = {
    'no_pooling': {'AUTOCORRELATION_OPTIONS': {'autocorrelation_pooling': 'none'}},
    'no_fixed_b': {'AUTOCORRELATION_OPTIONS': {'autocorrelation_pooling': 'none', 'covariance_uncertainty': 'none'}},
    'no_lugsail': {'AUTOCORRELATION_OPTIONS': {'marginal_lugsail': None}},
    'plain_bartlett': {'AUTOCORRELATION_OPTIONS': {'marginal_lugsail': None, 'covariance_uncertainty': 'none',
                                                   'autocorrelation_pooling': 'none'}},
    'wolff_floor_4tau': {'AUTOCORRELATION_OPTIONS': {'minimum_lag_tau_multiple': 4}},
    'politis_bandwidth': {'BARTLETT_BANDWIDTH_METHOD': 'politis'},
    'iv_unscaled': {'IV_ERROR_SCALING': None},
}

# -------------------------------------------------------------------------
# Variation groups. 'baseline' is shared by every group (c=8, spacing 0.05).
# Values are what the varied setting becomes; the label names the run folder.
# -------------------------------------------------------------------------
GROUPS = {
    # Compactification scale c in w = x/(x+c), x = g_GF^2 (pole_scales).
    'pole_scale': {
        'setting': "COMPACTIFIED_OPTIONS['pole_scales']",
        'baseline_value': 8.0,
        'variations': {
            'pole_scale_4': {'COMPACTIFIED_OPTIONS': {'pole_scales': [4.0]}},
            'pole_scale_6': {'COMPACTIFIED_OPTIONS': {'pole_scales': [6.0]}},
            'pole_scale_12': {'COMPACTIFIED_OPTIONS': {'pole_scales': [12.0]}},
            'pole_scale_16': {'COMPACTIFIED_OPTIONS': {'pole_scales': [16.0]}},
        },
        'values': {'pole_scale_4': 4.0, 'pole_scale_6': 6.0,
                   'pole_scale_12': 12.0, 'pole_scale_16': 16.0},
    },
    # Flow-time spacing of the joint-fit points (raw measured grid is 0.01).
    # 0.02 gives 201 times x 15 couplings x 2 (g^2 and beta) = 6030 source
    # coordinates per operator, above the notebook's 5250 memory guard; that
    # guard is not a statistical choice, so only this run raises it to 6100.
    'time_spacing': {
        'setting': "COMPACTIFIED_OPTIONS['time_spacing']",
        'baseline_value': 0.05,
        'variations': {
            'time_spacing_0p02': {'COMPACTIFIED_OPTIONS': {
                'time_spacing': 0.02, 'maximum_covariance_points': 6100}},
            'time_spacing_0p1': {'COMPACTIFIED_OPTIONS': {'time_spacing': 0.1}},
        },
        'values': {'time_spacing_0p02': 0.02, 'time_spacing_0p1': 0.1},
    },
    # Scale-setting discretization: w0/a from the CLOVER observable (A. Bazavov's
    # default) instead of the Symanzik observable; couplings, w0_phys and every
    # covariance construction unchanged. Built and validated by
    # physical_point_projection/build_projection.py (build_report.json).
    'w0_scale': {
        'setting': 'physical projection (w0/a observable)',
        'baseline_value': 'symanzik (s)',
        'variations': {
            'w0_clover': {
                'PHYSICAL_FLOW_PROJECTION_NPZ': str(_SCENARIOS / 'clover_w0' / 'physical-channels.npz'),
                'PHYSICAL_FLOW_PROJECTION_JSON': str(_SCENARIOS / 'clover_w0' / 'physical-channels.json'),
                'PHYSICAL_FLOW_PROJECTION_DIGESTS': {
                    'npz': '355b59149448856bd2b66c0188639a9d29576fde9833f45769fa2418ab2c8020',
                    'json': '057e9f674a01f985985dff2c5332a94877f09c8436ddffac7d7839b4bda59a3c'},
            },
        },
        'values': {'w0_clover': 'clover (c)'},
    },
    # Truncation: number of compactified coefficients. Choose the prior first
    # (beta_scan.py); the label equal to the notebook's degree duplicates the
    # baseline, so pass the others with --only.
    'degree': {
        'setting': "COMPACTIFIED_OPTIONS['degrees']",
        'baseline_value': 'notebook',
        'variations': {f'degree_{n}': {'COMPACTIFIED_OPTIONS': {'degrees': [n]}} for n in (6, 7, 8, 9, 10)},
        'values': {f'degree_{n}': n for n in (6, 7, 8, 9, 10)},
    },
    # Covariance estimator: each robustness layer switched off in turn, two
    # additions, and the IV fits without the pooled Birge widening
    # (documentation/STATISTICS_AND_UNCERTAINTY_GUIDE.md sections 2-3).
    'covariance_estimator': {
        'setting': 'AUTOCORRELATION_OPTIONS / BARTLETT_BANDWIDTH_METHOD / IV_ERROR_SCALING',
        'baseline_value': 'marginal Lugsail (2,1/2) + fixed-b + hierarchical pooling, plug-in lag, IV Birge pooled',
        'variations': COVARIANCE_VARIANTS,
        'values': {k: k for k in COVARIANCE_VARIANTS},
    },
}


def merge(*layers):
    """Merge override layers; COMPACTIFIED/ONE_LOOP option dicts merge key-wise."""
    merged = {}
    for layer in layers:
        for key, value in layer.items():
            if key in ('COMPACTIFIED_OPTIONS', 'ONE_LOOP_PROCESSING_OPTIONS', 'AUTOCORRELATION_OPTIONS'):
                merged[key] = {**merged.get(key, {}), **value}
            else:
                merged[key] = value
    return merged


def overrides(normalization, label):
    """Complete override dictionary for one run (label 'baseline' or a variation)."""
    if normalization not in NORMALIZATIONS:
        raise ValueError(f'unknown normalization {normalization!r}; choose {sorted(NORMALIZATIONS)}')
    layers = [NORMALIZATIONS[normalization], COMMON]
    if label != 'baseline':
        owners = [g for g, spec in GROUPS.items() if label in spec['variations']]
        if len(owners) != 1:
            raise ValueError(f'unknown variation {label!r}')
        layers.append(GROUPS[owners[0]]['variations'][label])
    return merge(*layers)


def labels(groups):
    """Run labels for the requested groups, baseline first, no duplicates."""
    out = ['baseline']
    for group in groups:
        if group not in GROUPS:
            raise ValueError(f'unknown group {group!r}; choose {sorted(GROUPS)}')
        out += [label for label in GROUPS[group]['variations'] if label not in out]
    return out
