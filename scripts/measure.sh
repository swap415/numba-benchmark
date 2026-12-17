#!/bin/sh
# Run from the repo root. Pass the usual bench.py run flags after the directory.
set -eu
out=$1
shift
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for round in 0 1 2 3 4 5; do
    for side in 0 1; do
        python src/bench.py run "$@" --out "$out/native-$round-$side.json"
    done
done
