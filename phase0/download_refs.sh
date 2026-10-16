#!/bin/bash
# Phase 0, check 1: download the two reference NVFP4 builds into the shared HF cache.
# Run on the rowdy LOGIN node (needs internet):  nohup phase0/download_refs.sh > phase0/logs/download_refs.log 2>&1 &
cd ~/AI_ECE_Tutor/Model_Benchmarks || exit 1
export HF_HUB_OFFLINE=0
for m in ukisai/Swift-1.5-Qwen3.8-27b-NVFP4 nvidia/Qwen3.6-35B-A3B-NVFP4; do
  echo "== $(date -Is) start $m"
  ./ctr hf download "$m" --exclude "*.mp4" --exclude "*.gguf" > /dev/null 2> >(tail -c 2000 >&2) \
    && echo "== $(date -Is) ok $m" || echo "== $(date -Is) FAIL $m"
done
echo "== $(date -Is) all done"
