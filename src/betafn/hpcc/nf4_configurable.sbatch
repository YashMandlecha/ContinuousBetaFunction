#!/bin/bash
#SBATCH --job-name=nf4-configurable
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --mem=64G
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
: "${BETAFN_REPO_DIR:?Set BETAFN_REPO_DIR}"
: "${BETAFN_DATA_DIR:?Set BETAFN_DATA_DIR}"
: "${BETAFN_OUTPUT_DIR:?Set a dedicated BETAFN_OUTPUT_DIR for this run}"
: "${BETAFN_VENV:?Set BETAFN_VENV}"
: "${SLURM_CPUS_PER_TASK:?Run this script through sbatch}"
cd "${BETAFN_REPO_DIR}"
source "${BETAFN_VENV}/bin/activate"
# Process pools own the parallelism. These must precede EVERY Python import.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="${BETAFN_REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/betafn-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/betafn-xdg-${SLURM_JOB_ID}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/betafn-numba-${SLURM_JOB_ID}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${NUMBA_CACHE_DIR}"
# Stage a reproducible config; retain output and checkpoints on shared storage.
# User choices win, except machine-specific package lookup paths.
run_config="${SLURM_TMPDIR:-/tmp}/betafn-options-${SLURM_JOB_ID}.json"
export BETAFN_RUN_CONFIG="${run_config}"
python - <<'PY'
import json, os, sysconfig
from pathlib import Path
original=os.environ.get('BETAFN_ANALYSIS_CONFIG')
options=json.loads(Path(original).read_text()) if original else {}
if not isinstance(options,dict): raise ValueError('Analysis config must be a JSON object')
site=sysconfig.get_paths()['purelib']
options.update(EXISTING_QCD_SITE=site, RUNDEC_MODULE_DIR=site,
               QCDEVOL_PACKAGE_DIR=str(Path(site)/'qcdevol'))
# Both optional physical stages stay deferred unless explicitly requested.
options.setdefault('RUN_PHYSICAL_SCALE',False)
options.setdefault('RUN_ALPHA_S',False)
options.setdefault('RUN_LAMBDA_SYSTEMATICS',False)
options.setdefault('RUN_PRESENTATION_PLOTS',False)  # optional slide exports, not standard diagnostics
Path(os.environ['BETAFN_RUN_CONFIG']).write_text(json.dumps(options,indent=2)+'\n')
PY
args=(--config "${run_config}" --data-dir "${BETAFN_DATA_DIR}"
      --output-dir "${BETAFN_OUTPUT_DIR}"
      --workers "${BETAFN_WORKERS:-${SLURM_CPUS_PER_TASK}}")
python -m betafn.run_configurable_analysis "${args[@]}" --validate-only
# Read the existing external blind only to verify availability; never print it.
python -c 'from betafn.blinding import load_lambda_blinding_factor; load_lambda_blinding_factor()'
printf 'Job %s: one node/task, %s allocated CPUs, %s default workers\n' \
  "${SLURM_JOB_ID}" "${SLURM_CPUS_PER_TASK}" "${BETAFN_WORKERS:-${SLURM_CPUS_PER_TASK}}"
srun --ntasks=1 python -m betafn.run_configurable_analysis "${args[@]}"
