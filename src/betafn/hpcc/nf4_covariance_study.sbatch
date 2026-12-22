#!/bin/bash
#SBATCH --job-name=nf4-covariance
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --time=48:00:00
#SBATCH --mem=64G
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err
# Submit only explicitly, with --array supplied after validating the JSON.
# Start with indices 0-5 (three paired refits), inspect memory/time/failures
# (sacct -j JOB --format=JobID,Elapsed,MaxRSS), then size the remaining array.
# Do not run the entire array as a timing pilot.
#
# Sizing notes (local measurements, 18-19 Dec 2026, Apple M-series, 1 thread):
#   processing ~1 s/ensemble (all 2204 channels, fixed-b + marginal Lugsail),
#   chiral ~10 s, infinite volume ~65 s for the full dataset, ~1.4 GB peak RSS
#   before the joint fit. The joint fit and Lambda dominate; they use
#   --workers (one per operator, so >3 CPUs per task gives no speed-up).
#   Default study = 100 replicas x block lengths (16, 32) x 2 modes = 400 tasks.
#   Suggested: --array=0-399%40 after the 0-5 pilot; lower --mem once MaxRSS is known
#   (a 3-CPU task rarely needs 64G; 16G is a reasonable first reduction).
# The fixed-b fold already supplies the analytic covariance-estimation
# uncertainty; this study is an independent validation, not a required input.
set -euo pipefail
: "${BETAFN_REPO_DIR:?Set repository root}"
: "${BETAFN_DATA_DIR:?Set Nf4 data directory}"
: "${BETAFN_OUTPUT_DIR:?Set dedicated study output directory}"
: "${BETAFN_COVARIANCE_CONFIG:?Set exported covariance study JSON}"
: "${BETAFN_VENV:?Set Python environment}"
: "${SLURM_ARRAY_TASK_ID:?Submit with an explicit array range}"
source "${BETAFN_VENV}/bin/activate"
cd "${BETAFN_REPO_DIR}"
export PYTHONPATH="${BETAFN_REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_THREADING_LAYER=workqueue MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/cov-mpl-${SLURM_JOB_ID}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/cov-numba-${SLURM_JOB_ID}"
mkdir -p "${MPLCONFIGDIR}" "${NUMBA_CACHE_DIR}" "${BETAFN_OUTPUT_DIR}"
# Shared production blinding files must already exist. Never create a replacement.
python -c 'from betafn.blinding import open_shared_lambda_blind; open_shared_lambda_blind()'
python -m betafn.run_covariance_study --config "${BETAFN_COVARIANCE_CONFIG}" \
    --output "${BETAFN_OUTPUT_DIR}" --validate-only
# One task per replica/branch, at most three operator workers within each task.
# The array concurrency cap controls aggregate shared-filesystem and RAM demand.
srun --ntasks=1 python -m betafn.run_covariance_study \
    --config "${BETAFN_COVARIANCE_CONFIG}" --output "${BETAFN_OUTPUT_DIR}" \
    --data-dir "${BETAFN_DATA_DIR}" --task "${SLURM_ARRAY_TASK_ID}" \
    --workers "${BETAFN_WORKERS:-${SLURM_CPUS_PER_TASK}}"
