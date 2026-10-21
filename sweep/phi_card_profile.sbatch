#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 02:00:00
set -euo pipefail
cd "${SWEEP_ROOT:-${SLURM_SUBMIT_DIR}}"
deadline=()
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]]; then
  deadline=(--deadline-epoch "$SLURM_JOB_END_TIME")
fi
exec python3 -m sweep.phi_card_profile --ctr-path "${ADDITIONAL_CTR_PATH:-./ctr}" "${deadline[@]}" "$@"
