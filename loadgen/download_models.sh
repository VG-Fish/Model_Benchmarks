#!/bin/bash
# Fetch the benchmark models into the shared HF cache (login node; no GPU needed).
cd ~/AI_ECE_Tutor/Model_Benchmarks || exit 1
for m in Qwen/Qwen3.5-9B google/gemma-4-26B-A4B-it ukisai/Swift-1.5-Qwen3.8-27b Qwen/Qwen3.8-27B-FP8 Qwen/Qwen3.6-35B-A3B-FP8; do
  echo "== $(date -Is) start $m"
  ./ctr hf download "$m" --exclude "*.mp4" --exclude "*.gguf" > /dev/null 2> >(tail -c 2000 >&2) && echo "== $(date -Is) ok $m" || echo "== $(date -Is) FAIL $m"
done
echo "== $(date -Is) all done"
