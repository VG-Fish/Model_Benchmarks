#!/bin/bash
#SBATCH -A mithuna -p gb10 --gres=gpu:1 -c 20 -t 00:15:00
#SBATCH -J qlora_smoke
#SBATCH -o quant_qlora/qlora/logs/%x_%j.log
# Submit from ~/AI_ECE_Tutor/Model_Benchmarks:  sbatch quant_qlora/qlora/jobs/smoke.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1
nvidia-smi || true
cd quant_qlora/qlora
../../ctr python smoke_bnb.py
