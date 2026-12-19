#!/bin/bash
set -eu
cd "$(dirname "$0")"
until [ -s results/fresco/train.csv ] && [ -s results/compass/train.csv ] && [ "$(wc -l < results/fresco/train.csv)" -gt 3 ] && [ "$(wc -l < results/compass/train.csv)" -gt 3 ]; do sleep 3; done
cmp results/{fresco,compass}/hashes.json
cmp smoke/fresco/hashes.json results/fresco/hashes.json
exec python -u plot.py --watch
