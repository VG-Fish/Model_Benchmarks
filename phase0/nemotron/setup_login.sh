#!/bin/bash
# Nemotron feasibility, step 1 (rowdy LOGIN node, needs internet):
#   pull the vLLM nightly image Nemotron-3.5-Bolt needs into an Apptainer SIF, and download the model
#   plus its DFlash drafter into the shared HF cache.
#   nohup phase0/nemotron/setup_login.sh [pull|download|kernels|all] > phase0/nemotron/logs/setup.log 2>&1 &
# The image is the arm64 build of vllm/vllm-openai at the commit the model card names; the serving
# venv (.venv, vllm 0.30.0) is not touched. ./ctr-nightly runs commands inside the SIF.
set -uo pipefail
cd ~/AI_ECE_Tutor/Model_Benchmarks || exit 1
WHAT=${1:-all}
COMMIT=77154ca6116ae34cbfe314beef1016bde9b63989
CDIR=/scratch/rowdy/gopal21/gb10_sweep/containers
SIF=$CDIR/vllm-nightly-${COMMIT:0:9}.sif
MODEL=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB
DRAFT=nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr
mkdir -p "$CDIR/tmp" "$CDIR/cache"

if [[ $WHAT == pull || $WHAT == all ]]; then
  if [[ -f $SIF ]]; then echo "== $SIF exists"; else
    echo "== $(date -Is) pull vllm/vllm-openai:nightly-$COMMIT -> $SIF"
    export APPTAINER_CACHEDIR=$CDIR/cache APPTAINER_TMPDIR=$CDIR/tmp
    apptainer pull --arch arm64 "$SIF" "docker://vllm/vllm-openai:nightly-$COMMIT" \
      && echo "== $(date -Is) pull ok $(du -h "$SIF" | cut -f1)" || echo "== $(date -Is) pull FAILED"
    ln -sfn "$(basename "$SIF")" "$CDIR/vllm-nightly.sif"
  fi
fi

if [[ $WHAT == download || $WHAT == all ]]; then
  export HF_HUB_OFFLINE=0
  for m in "$DRAFT" "$MODEL"; do
    echo "== $(date -Is) start $m"
    ./ctr hf download "$m" > /dev/null 2> >(tail -c 2000 >&2) \
      && echo "== $(date -Is) ok $m" || echo "== $(date -Is) FAIL $m"
  done
fi

if [[ $WHAT == kernels ]]; then
  # `vllm download-kernels` (model card step): fetch prebuilt kernels while we have internet.
  HF_HUB_OFFLINE=0 ./ctr-nightly vllm download-kernels "${@:2}"
fi
echo "== $(date -Is) done ($WHAT)"
