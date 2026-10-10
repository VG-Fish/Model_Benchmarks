#!/bin/bash
#SBATCH -A mithuna -p gb10 --gres=gpu:1 -c 20 -t 01:30:00
#SBATCH -J qlora_eval
#SBATCH -o quant_qlora/qlora/logs/%x_%j.log
# Separate job from training: loads the 4-bit base fresh and attaches the saved adapter.
#   sbatch --dependency=afterok:<train_job> --export=ALL,MODEL=google/gemma-4-E2B-it,TAG=e2b quant_qlora/qlora/jobs/eval.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/quant_qlora/qlora"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "job $SLURM_JOB_ID on $(hostname) model=$MODEL tag=$TAG args=${EVAL_ARGS:-}"
date
/usr/bin/time -v ../../ctr python eval_adapter.py --model "$MODEL" --adapter "outputs/$TAG/adapter" \
    --out "outputs/$TAG/eval" ${EVAL_ARGS:-} 2>&1
../../ctr python report.py --tag "$TAG"
date
