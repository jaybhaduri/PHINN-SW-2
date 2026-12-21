#!/usr/bin/env bash
# Train A1-A7 for seeds 0, 1, 2 one after another (about 11 min per model per seed on 6 CPU threads).
set -e
mkdir -p outputs
for s in 0 1 2; do
  PYTHONPATH=. python -u scripts/train_arms.py $s 3000 6 > outputs/train_seed$s.log 2>&1
done
