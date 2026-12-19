#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir "$1"
CUDA_VISIBLE_DEVICES=5 python -u train.py --method fresco --seed 0 --steps "$2" --out "$1" >"$1/fresco.log" 2>&1 &
a=$!
CUDA_VISIBLE_DEVICES=7 python -u train.py --method compass --seed 0 --steps "$2" --out "$1" >"$1/compass.log" 2>&1 &
b=$!
echo "$a $b" > "$1/pids"
wait "$a" && echo "fresco complete" || echo "fresco failed"
wait "$b" && echo "compass complete" || echo "compass failed"
