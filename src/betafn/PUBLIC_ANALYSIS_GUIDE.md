# Continuous beta-function analysis: public methods and code guide

This guide describes the reusable analysis code. Personal working notebooks,
research notes, run configurations, numerical results and blinding credentials
are not part of the public source distribution.

## Scope and conventions

The renormalized gradient-flow coupling is x = g_GF², with the convention
beta_GF(x) = -t dx/dt and renormalization scale mu = 1/sqrt(8t).
The reusable stages are measurement processing, mass and volume extrapolation,
interpolation, the continuum limit, ultraviolet continuation, dimensionless
Lambda extraction and optional physical-scale calibration and QCD evolution.
Input theory, normalization and scheme conventions must agree at every stage.

The reference flow scale t0 is defined by its specified coupling condition.
A dimensionless Lambda result does not by itself determine a dimensionful
Lambda or alpha_s(M_Z); those require an independently calibrated physical
scale with the relevant correlations retained.

## Code map

| Purpose | Modules |
| --- | --- |
| Data inventory and stage configuration | `base/catalog.py`, `base/specs.py`, `setup.py` |
| Autocorrelation and covariance | `processing/gamma.py`, `processing/bartlett.py` |
| Mass and volume limits | `stages/chiral.py`, `stages/iv.py` |
| Native interpolation and continuum fits | `fitting/`, `stages/interpolation.py`, `stages/continuum.py` |
| Joint compactified interpolation/continuum | `toolkit_analysis.py`, `_analysis_engine/fitting/`, `_analysis_engine/stages/` |
| Lambda integration and scheme conversion | `_analysis_engine/lambda_parameter/` |
| Physical-scale matching and BAIC average | `toolkit_chiral_bridge.py`, `_analysis_engine/chiral_scale/` |
| RunDec running and bottom matching | `full_strong_coupling.py` |
| Statistical/source covariance accounting | `statistical_budget.py`, `lambda_source_budget.py`, `final_error_budgets.py` |
| Correlated scale reuse | `chiral_scale_cache.py` |
| Run provenance | `run_records.py` |

The `toolkit_*` filenames are compatibility names. The numerical engine is
included under `_analysis_engine`; a separate external checkout is not required.
Preserve its `LICENSE`, notices, attribution and required perturbative tables.

## Data and configuration contract

Users provide their own authorized ensemble measurements and choose the theory,
flows, operators, normalization, masses, volumes, fit windows and covariance
policy. Data layout, units, operator combinations and tree normalization must be
audited before fitting. Chiral extrapolation is unnecessary for already
massless input; it must not be applied implicitly to a different physical target.

The package-level API and repository README describe stage-based execution
through `BetaFunction` and `AnalysisConfig`. Use explicit input/output paths
rather than a developer's home directory. Do not treat a cached result as valid
for changed inputs or model choices.

**Current sharing limitation:** `run_configurable_analysis.py` executes a
personal working notebook. That notebook is intentionally excluded from Git.
Consequently, this runner is not yet a standalone public entry point. A reviewed
output-free example or configuration-driven entry point must be supplied before
claiming that a clean public checkout reproduces that complete workflow. The
stage-based API can be documented independently of the private notebook.

## Statistical treatment and diagnostics

Correlated measurements need a covariance estimate that accounts for their
Monte Carlo history. Available processing choices include Gamma-method,
Bartlett and lugsail estimators. They are not interchangeable with arbitrary
independent point errors. Their bandwidth/window choices and effective sample
sizes must be recorded and examined.

The Bruno–Sommer approach permits diagonal working fit weights while propagating
the full measurement covariance into parameter errors and a general-weight
fit-quality calculation. A small nominal chi-square divided by nominal degrees
of freedom alone does not establish good fit quality.

Report Monte Carlo statistical uncertainty separately from coefficient-prior
contributions, between-model spread, external calibration/input errors and
assessed variation envelopes. Joint source matrices must reconstruct the full
covariance, including the Lambda–scale cross term. Deterministic analysis stages
do not each generate an independent statistical error.

For BAIC averaging, within-model covariance and between-model spread are distinct.
The covariance of the weighted estimator alone generally omits part of the
mixture variance. Fixed estimated covariance and model weights make these local
Gaussian uncertainties conditional; coverage and covariance-estimator uncertainty
require additional validation. Unprovided physical correlations or systematic
studies must be identified explicitly rather than assigned zero error.

## Physical scale, running and blinding

Physical-scale matching additionally requires a jointly correlated physical-flow
projection with units, channel/normalization evidence, covariance provenance and
any necessary perturbative coefficient tables. Private projections are not
bundled with the public guide. Use synthetic fixtures for public regression tests.

The inferred chiral scale generally depends on the fitted beta function.
A cache must validate the full mathematical inputs and preserve their joint
covariance. A marginal central value and error is not an equivalent replacement.
Changing only later running/threshold settings can reuse a compatible scale.

RunDec evolves the four-flavor result, applies bottom-threshold matching, and
evolves the five-flavor coupling to M_Z. Perturbative scale/order comparisons
must remain separate assessed contributions rather than invented independent
Monte Carlo samples.

Blinding secrets belong outside the repository. Public source may define the
protocol and accept external credentials; it must not include a production seed,
factor, private comparison bundle or sensitive numerical intermediate that
bypasses the intended blind. Public tests must use synthetic blinds only.

## Reproducibility and release preparation

Before distributing a release:

1. Provide a portable environment specification with tested dependency versions,
   including optional RunDec/qcdevol and platform-specific native-build guidance.
2. Supply a small synthetic, output-free example and configuration template.
   Verify it in a clean checkout without personal files or private data.
3. Separate ordinary regression tests from private-data integration tests.
4. Record units, beta/scheme conventions, covariance assumptions and the distinction
   between statistical, model, external and assessed systematic uncertainties.
5. Preserve third-party licensing/attribution and clarify the project's own license.
6. Review the exact staged file list and any release archive. Git ignore rules do
   not affect files already tracked, old commits, or a Finder/ordinary ZIP of a
   working directory.

A history-free, reviewed source release is preferable when previous commits
contain private notebooks or notes. Do not distribute the complete working
folder or its `.git` directory as a source-only release.

## References

- Continuous gradient-flow beta function and Lambda:
  https://doi.org/10.1103/PhysRevD.108.014502
- General-weight parameter covariance and fit quality, Bruno–Sommer:
  https://doi.org/10.1016/j.cpc.2022.108643
- Model averaging and information criteria, Neil–Sitison:
  https://doi.org/10.1103/PhysRevD.109.014510
- GVar covariance propagation and source budgets:
  https://gvar.readthedocs.io/en/latest/
