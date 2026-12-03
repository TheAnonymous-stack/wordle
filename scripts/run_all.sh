#!/usr/bin/env bash
# Run all 22 training runs locally (Apple M-series GPU via MPS, or CUDA/CPU).
# Finished runs are skipped and interrupted ones resume, so it is safe to rerun.
#   bash scripts/run_all.sh            # seed 0
#   SEED=1 bash scripts/run_all.sh     # extra seeds later
#   STEPS=15000 bash scripts/run_all.sh  # shorter runs if time is tight
set -u
cd "$(dirname "$0")/.."
# Let any operation the Apple GPU (MPS) does not support fall back to the CPU.
export PYTORCH_ENABLE_MPS_FALLBACK=1
SEED="${SEED:-0}"
STEPS="${STEPS:-30000}"
run() {
  echo ">>> $*  (seed $SEED, $STEPS steps)  $(date '+%H:%M')"
  python scripts/train.py "$@" --seed "$SEED" --steps "$STEPS" 2>&1 | tail -n 4
}
for setting in closed heldout; do
  for arch in gru_turn gru_letter transformer; do
    for size in small medium large; do
      run --setting "$setting" --arch "$arch" --size "$size"
    done
  done
  for layers in 2 6; do
    run --setting "$setting" --arch transformer --size medium --layers "$layers"
  done
done
echo "all runs finished $(date '+%H:%M')"
