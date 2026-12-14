#!/bin/bash
# One invocation submits exactly one reviewed configurable analysis.
set -euo pipefail
: "${BETAFN_REPO_DIR:?Set BETAFN_REPO_DIR}"
: "${BETAFN_DATA_DIR:?Set BETAFN_DATA_DIR}"
: "${BETAFN_OUTPUT_DIR:?Set a dedicated output directory}"
: "${BETAFN_VENV:?Set BETAFN_VENV}"
test -d "${BETAFN_DATA_DIR}"
test -x "${BETAFN_VENV}/bin/python"
test -f "${BETAFN_REPO_DIR}/src/betafn/_analysis_engine/SOURCE_MANIFEST.json"
if [[ -n "${BETAFN_ANALYSIS_CONFIG:-}" ]]; then test -f "${BETAFN_ANALYSIS_CONFIG}"; fi
cd "${BETAFN_REPO_DIR}"
mkdir -p slurm_logs
# Account, partition, memory, and CPU overrides may be supplied as sbatch args.
# Export ALL without interpolating comma-containing paths into --export strings.
export BETAFN_REPO_DIR BETAFN_DATA_DIR BETAFN_OUTPUT_DIR BETAFN_VENV
sbatch --export=ALL "$@" "${BETAFN_REPO_DIR}/src/betafn/hpcc/nf4_configurable.sbatch"
