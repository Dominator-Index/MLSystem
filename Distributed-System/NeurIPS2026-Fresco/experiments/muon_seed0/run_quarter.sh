#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES=6 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
test "$(git -C ../../compass rev-parse HEAD)" = "$(cat code_version.txt)"
mkdir quarter
echo $$ >quarter/pid
exec python -u quarter.py >quarter/train.log 2>&1
