# Analysis variation studies (separate from the notebook)

These scripts run the **complete production analysis** several times. Each run
changes one declared setting, and the scripts compare the blinded results:
α_s⁽⁵⁾(M_Z), √(8t₀)Λ, Λ⁽⁴⁾ and the fit quality.

Nothing is re-implemented or approximated. Each run is one full execution of the
notebook's code cells by `betafn.run_configurable_analysis`. It goes through
processing, infinite volume, the joint compactified β fit, the blinded Λ, the t₀
chiral-scale refit and the RunDec α_s. The only difference between runs is a
dictionary of notebook control overrides declared in `studies.py`.

## Running

From the repository root, with the notebook's interpreter:

```bash
PY=~/jupyter-env/bin/python
$PY src/betafn/analysis_scripts/run_study.py --list            # show the declared runs
$PY src/betafn/analysis_scripts/run_study.py --validate-only   # compile and check every configuration (seconds)
$PY src/betafn/analysis_scripts/run_study.py --keep-going      # run baseline + all groups (TLN)
$PY src/betafn/analysis_scripts/collect_study.py               # table + figures
```

Useful options of `run_study.py`:

- `--groups pole_scale`: run only one group. The baseline always runs first.
- `--only baseline pole_scale_4`: run only these runs.
- `--normalization one-loop`: the same study on one-loop-normalized data. It
  reads the one-loop normalization cache only and never starts a new lattice-sum
  calculation.
- `--workers 8 --threads 1`: process-pool workers per stage and BLAS threads per
  process. Worker counts do not change results.

**How runs behave:**
- **One at a time:** runs are sequential, so only one full analysis is in memory.
- **Resuming:** a finished run with the same settings is skipped, so an interrupted
  study continues where it stopped. Each study keeps its own t₀ checkpoint
  folder, so a resumed run also reuses its completed t₀ fit.
- **Frozen code:** the notebook is copied once per study to
  `results/<normalization>/pipeline_notebook.ipynb`, and every run executes that
  copy. Editing or running `nf4_notebook.ipynb` meanwhile doesn't affect a study.
  To pick up notebook changes, use `--refresh-notebook`; every run is then redone.
  `collect_study.py` warns if runs used different code.

**Isolation:** all files go to `results/<normalization>/<run>/`: prepared data,
fit outputs, run records and logs. Nothing is written to the notebook's
`nf4_prepared_data`, `nf4_compactified_joint`, `chiral_scale_checkpoints` or
`notebook_run_records`. The `results/` folder is git-ignored.

**Blinding:** each run uses the same production Λ and α_s blinds as the notebook.
All numbers are blinded, but differences between runs are meaningful.

## Baselines

| normalization | differs from the saved notebook in |
|---|---|
| `tln` (run first) | `CORRECTION='tln'` and `cutoff_coupling_powers=(2,3,4)` |
| `one-loop` | nothing (the cache is read only) |

Why (2,3,4) for TLN: tree-level-normalized data have δβ = O(g⁴), so the cutoff
terms start at x² with x = g². The notebook's own control-panel comment says this
is the TLN baseline since 19 Dec 2026. The notebook's current (3,4,5) was chosen
for one-loop-normalized data, where the artifacts start one order higher.

Every other setting is the notebook's own:
- degree N = 7, matching loops L = 4, strong power p = 1;
- empirical-Bayes hybrid priors, Bruno–Sommer weights, coupling errors propagated;
- window [2, 6], ξ scenarios, the 81 t₀ candidates, RunDec.

## What is varied, and why

### 1. Compactification scale c (`pole_scales`, baseline 8)

The joint fit describes the continuum β function with one function over the whole
coupling range, weak and strong coupling alike:

$$\beta(u)/u^2 = -(1-w)^{2-p}\,B_N(w),\qquad B_N(w)=\sum_{k=0}^{N} b_k w^k,\qquad w=\frac{u}{u+c},\quad u=g_{GF}^2 .$$

The map w = u/(u+c) sends u ∈ [0, ∞) to w ∈ [0, 1), and c is the coupling where
w = ½. Equivalently, β is the rational function −u² P_N(u)/(1+u/c)^{N+2−p}, whose
only pole is at u = −c. c matters in these ways:

- **Weak coupling:** b_0 … b_{L−1} are fixed by matching to the perturbative
  coefficients through four loops (b₃^GF), and their values depend on c. The
  free b_L … b_N enter at relative order w^L ≈ (u/c)^L. A larger c pushes the
  first fitted correction to larger couplings; a smaller c brings it closer to
  the perturbative region.
- **Strong coupling:** β → −c^{2−p} B_N(1) u^p. The amplitude is free, and c sets
  where the curve turns over to its linear asymptote (p = 1). This is the region
  that sets t₀, because the reference coupling g²(t₀) = 8π²/5 ≈ 15.8.
- **Fixed degree:** polynomials in w with different c are different function
  spaces. Only as N → ∞ does the result stop depending on c. Changing c at fixed
  N = 7 therefore tests whether degree 7 is flexible enough.
- **Priors:** the hybrid prior acts on the next Taylor coefficient plus the
  remaining w coefficients, so its meaning changes with c. Empirical Bayes
  re-learns the widths for each c.
- **Placement of the data:** c distributes the measured couplings over [0, 1) in
  w. With c ≈ the middle of the data range, they spread evenly.

The engine's own documentation calls c "a declared scale to vary in a model
average, not a fitted pole". The scan brackets 8 by a factor 2: c = 4, 6, 8, 12, 16.

### 2. Flow-time spacing of the fit points (`time_spacing`, baseline 0.05)

The joint fit uses the infinite-volume g² and β at flow times on a grid of this
spacing inside the window [2, 6]. The raw measured grid is 0.01, so no data are
interpolated. Neighbouring flow times come from the same configurations and are
almost completely correlated.

The weights are Bruno–Sommer: only the diagonal errors weight the fit, but the
full covariance is propagated. A denser grid changes which points enter the
fit, not the information in the data, so the propagated error should not shrink
much as the grid gets denser. The scan tests that, and whether the central
values and the fit quality are stable:

| spacing | grid times | coordinates per operator | note |
|---|---|---|---|
| 0.1 | 41 | 1230 | |
| 0.05 | 81 | 2430 | baseline |
| 0.02 | 201 | 6030 | above the notebook's 5250 memory guard, so this run raises the guard to 6100. The guard is not a statistical choice. |

## Fast beta-fit scans (`beta_scan.py`)

A full study run takes about an hour, mostly the t0 refit. To choose the
beta-fit prior, degree, c and window first, `beta_scan.py` processes the data
once (the frozen notebook up to the joint fit) and then runs only the joint
compactified fit (with the notebook's Birge second pass) and the blinded Lambda
integral for each declared configuration, about 5-8 min each. Same code as the
notebook; t0 and alpha_s are not computed.

```bash
cd src/betafn/analysis_scripts
PY=~/jupyter-env/bin/python
$PY beta_scan.py --list                                  # declared scans (beta_scans.py)
$PY beta_scan.py --scan eb_robust                        # robust EB prior: degrees 6-10, c scan, sensitivities
$PY beta_scan.py --scan eb_robust --only N7_c8 N8_c8     # a subset
$PY beta_scan.py --scan window                           # flow windows inside [2, 6]
$PY beta_scan.py --scan eb_robust --preparation no_pooling   # reprocess with a covariance variant first
$PY beta_scan.py --scan eb_robust --summarize            # rewrite summary.md/csv only
```

Results: `results/<normalization>/beta_scan/[prep_<variant>/]<scan>/<label>.json`
plus `summary.md`. A configuration reruns when its overrides, the notebook
snapshot or the engine code change; a script or environment failure is
retried, a failure of the analysis itself (no admissible fit/prior) is kept.

Scans (see `beta_scans.py` for the exact overrides):
- `eb_notebook`: the notebook's EB prior (all four hyperparameters) with the
  strict 24 Dec solver, which refuses non-solutions.
- `eb_robust` (candidate production prior): five-loop Taylor width fixed at
  |b3^GF|, coefficient width by EB with the boundary-avoiding Gamma(2)
  hyperprior, decays fixed. Degrees 6-10 at c=8; c = 4, 6, 12, 16 at N=8;
  Taylor width x0.5/x2; decay 0.7/1.4.
- `eb_fixed_taylor`: the same without the penalty.
- `smooth`: fixed function-space prior (c-independent by construction).
- `window`: [2.5,6], [3,6], [2,5], [2,5.5], [2.5,5.5].

## Full-run groups added on 24 Dec

- `degree` (degree_6 ... degree_10): the label equal to the notebook's degree
  duplicates the baseline; pick the others with `--only`.
- `covariance_estimator`: each robustness layer of the covariance estimator off
  in turn (no_pooling, no_fixed_b, no_lugsail, plain_bartlett), a Wolff lag
  floor, the Politis bandwidth, and IV fits without the Birge widening.
- `w0_scale` (w0_clover): w0/a from the clover observable, built and validated
  by `../physical_point_projection/build_projection.py`.

Run the full groups only after the notebook's prior is settled
(`../notebook_robust_prior_20261224.py`), so the baseline uses it.

## Reading the results

`results/<normalization>/comparison.md` and `comparison.csv` contain, per run:
- α_s(M_Z) with its statistical and total SD, plus the split into statistical,
  model, external and other parts;
- √(8t₀)Λ_MSbar as fed to α_s, and per operator in the GF and MSbar schemes;
- Λ⁽⁴⁾ in GeV and √(8t₀) in fm;
- the joint-fit loss/E[loss] (first pass), the Birge factors, the final Q, and
  the run time.

`comparison_<group>.png/pdf` plot these against the varied setting, with the
baseline ± total SD as a band.

The shift column is (run − baseline) / baseline total SD. All runs use the same
data, so they are strongly correlated and this ratio is a guide, not a
significance. A shift well inside the statistical SD says the choice is
immaterial. A systematic shift says the spread belongs in the systematic budget
(strategy document, Part B).

## Adding another study

Add a group to `GROUPS` in `studies.py`: a label, the setting, and an override
dictionary per variation. Notebook control names are checked by the runner, and
unknown names are rejected. Then run `run_study.py --groups <name>`. Candidates
not yet declared (see the summary in the conversation of 24 Dec 2026 and
`documentation/SYSTEMATIC_UNCERTAINTY_STRATEGY.md`, Part B):
- the degree N (6, 7, 8);
- the cutoff powers and the a⁴ term (`cutoff_time_powers=(1,2)`);
- the flow window;
- matching loops 3 vs 4;
- the strong power p;
- `taylor_orders`;
- the IV volume set;
- the Birge second pass;
- the covariance estimator.
