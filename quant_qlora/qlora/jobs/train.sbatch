#!/bin/bash
#SBATCH -A mithuna -p gb10 --gres=gpu:1 -c 20 -t 01:30:00
#SBATCH -J qlora_train
#SBATCH -o quant_qlora/qlora/logs/%x_%j.log
# Submit from ~/AI_ECE_Tutor/Model_Benchmarks, e.g.
#   sbatch --export=ALL,MODEL=google/gemma-4-E2B-it,TAG=e2b quant_qlora/qlora/jobs/train.sbatch
# Extra train_qlora.py flags go in TRAIN_ARGS.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/quant_qlora/qlora"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "job $SLURM_JOB_ID on $(hostname) model=$MODEL tag=$TAG args=${TRAIN_ARGS:-}"
date
/usr/bin/time -v ../../ctr python train_qlora.py --model "$MODEL" --out "outputs/$TAG" ${TRAIN_ARGS:-} 2>&1
date
