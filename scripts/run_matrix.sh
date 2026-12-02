#!/usr/bin/env bash
# Each output file represents one homogeneous workload; do not combine them for selection.
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B}"
DEVICE="${DEVICE:-cuda:0}"
for batch in 1 4; do
  for prompt in 128 512; do
    base="results/b${batch}_p${prompt}"
    inferopt bench --model "$MODEL" --device "$DEVICE" --batch "$batch" --prompt-tokens "$prompt" \
      --new-tokens 32 --warmup 3 --repeats 10 --variants fp16 no-cache static compiled int8 int4 triton-norm \
      --out "$base.json"
    inferopt report --input "$base.json" --out "$base"
  done
done
