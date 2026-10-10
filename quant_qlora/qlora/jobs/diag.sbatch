#!/bin/bash
#SBATCH -A mithuna -p gb10 --gres=gpu:1 -c 20 -t 00:20:00
#SBATCH -J qlora_diag
#SBATCH -o quant_qlora/qlora/logs/%x_%j.log
# Reproduces the two GB10 issues worked around in common.py:
#   sbatch quant_qlora/qlora/jobs/diag.sbatch                                  (>=4 GiB cudaMalloc blocks, diag_alloc.py)
#   sbatch --export=ALL,DIAG_SCRIPT=diag_copy.py quant_qlora/qlora/jobs/diag.sbatch   (H2D copy from NFS mmap hangs)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/quant_qlora/qlora"
export HF_HUB_OFFLINE=1 ${DIAG_ENV:-}
../../ctr python ${DIAG_SCRIPT:-diag_alloc.py} ${DIAG_ARGS:-}
