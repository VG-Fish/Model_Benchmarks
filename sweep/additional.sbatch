#!/bin/bash
#SBATCH -A mithuna
#SBATCH -p gb10
#SBATCH --gres=gpu:1
#SBATCH -c 20
#SBATCH -t 03:00:00
#SBATCH -J ev-additional
#SBATCH -o /home/gopal21/AI_ECE_Tutor/Model_Benchmarks/sweep/logs/%x-%j.out
# The orchestrator owns submission, four-job concurrency and checkpoint downloading.
# Example: sbatch sweep/additional.sbatch --manifest sweep/additional_models.json \
#   --key gptoss20b-mxfp4-base --checkpoint-root /scratch/.../checkpoints \
#   --results-root /scratch/.../results/additional-ece2k7-20261019
set -euo pipefail
cd "${SWEEP_ROOT:-${SLURM_SUBMIT_DIR:-/home/gopal21/AI_ECE_Tutor/Model_Benchmarks}}"
deadline=()
if [[ ${SLURM_JOB_END_TIME:-} =~ ^[0-9]+$ ]]; then
  deadline=(--deadline-epoch "$SLURM_JOB_END_TIME")
fi
exec python3 -m sweep.additional_sweep --ctr-path "${ADDITIONAL_CTR_PATH:-./ctr}" "${deadline[@]}" "$@"
