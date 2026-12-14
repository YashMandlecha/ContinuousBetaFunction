# Configurable NF4 analysis on HPCC

These launchers execute the maintained notebook through
`python -m betafn.run_configurable_analysis`, including its local compactified options.
The older `scripts/slurm/nf4_hybrid_bma.sbatch` still runs the legacy native
hybrid implementation. Use this directory for the configurable pipeline.

Export the actual HPCC paths; do not use workstation `/Users/...` paths:

```bash
export BETAFN_REPO_DIR=/mnt/ufs18/rs/LatticeQCD/ContinuousBetaFunction
export BETAFN_DATA_DIR=/path/to/verified/dataset
export BETAFN_OUTPUT_DIR=/mnt/ufs18/rs/LatticeQCD/ContinuousBetaFunction/hpcc_outputs/configurable/run_name
export BETAFN_VENV=/path/to/hpcc/venv
export BETAFN_LAMBDA_BLINDING_FILE=/path/to/existing/external/blind
# Optional: absolute path to a JSON object of notebook control overrides.
export BETAFN_ANALYSIS_CONFIG=/path/to/reviewed_choices.json
bash "$BETAFN_REPO_DIR/src/betafn/hpcc/submit_configurable.sh"
```

Do not create a new blind merely to start a batch run. The virtual environment
must have the active NumPy/SciPy/gvar/lsqfit stack, IPython, matplotlib, pandas,
and the selected running dependencies. RunDec is needed only when alpha_s is enabled.
No packages are installed by these scripts. The local analysis engine and its
numerical assets must be present in this repository on shared storage.

Default request: **one node, one task, 4 CPUs, 64 GB, 48 hours**. You can pass
`--cpus-per-task=8`, `--mem=...`, `--partition=...`, and `--account=...` to the
submit wrapper. Worker defaults follow `SLURM_CPUS_PER_TASK`; optional explicit
counts in the JSON must not exceed that allocation. BLAS/OpenMP/Numba threads
are fixed to one before Python starts. No MPI or multi-node scaling is implied.
More workers increase concurrent model memory; 64 GB is a starting request,
not a measured guarantee for arbitrarily large model grids or dense covariance.

Task parallelism is supplied by the local engine's bounded spawn queues for joint
operator/model/window solves and chiral candidates. Original GVar ancestry is
reconstructed in the parent. The native hybrid retains its own bounded process
pools. Native single-fit processing/interpolation/continuum, raw data processing,
and Lambda quadrature are not made parallel by increasing this worker count.
A small model set may have fewer tasks than allocated CPUs: a single joint
model/window with separate p/c/s operators offers only three joint tasks.
One common operator continuum offers one task. The four-CPU default allows these three tasks plus parent overhead. Do not allocate 12 CPUs expecting
12-fold speedup from those configurations. Model/window averaging adds tasks
but must be a scientific choice, never a device to occupy CPUs.

The default notebook method and model choices remain the saved choices.
Physical-scale, alpha_s, and Lambda systematic-scan stages are disabled unless
explicitly enabled in JSON, even if an interactive notebook saved a scan as on.
For physical inputs supply HPCC archive/projection/table paths in that JSON.
All other notebook selections, including windows, priors, model averaging,
cutoff models and thinning, remain explicit. Worker changes do not alter them.

A run validates configuration, dependency access, dataset-directory existence,
and the external blind before starting processing. This is not a complete
ensemble inventory audit. The main analysis still performs its dataset checks.
Output is locked against concurrent configurable writers. Options, worker counts,
job ID and notebook hash are saved in `configurable_run_options.json`.
The completion marker is written atomically only after all selected stages finish.
Logs contain timed cell start/done messages and compactified task-level progress.

Checkpoints are opt-in via `COMPACTIFIED_OPTIONS.checkpoint_path`, `load_checkpoint`,
and `save_checkpoint`; use a persistent HPCC path, not node-local scratch.
Keep the exact data and selection provenance when reusing them. The runner does
not automatically resume every notebook stage or infer checkpoint validity from
filenames. Failed jobs need inspection before restart. It does not auto-resubmit.

Verification before a real submission: `bash -n` both shell files; invoke the
runner with the same options and `--validate-only` in the target environment;
compare a bounded serial/parallel synthetic case; inspect workers, peak RSS and
elapsed time on a pilot. No cluster execution or efficiency measurement is claimed
by local syntax/configuration tests.
