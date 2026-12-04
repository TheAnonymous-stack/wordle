#!/usr/bin/env bash
# Run all 22 training runs locally (Apple M-series GPU via MPS, or CUDA/CPU).
# Finished runs are skipped and interrupted ones resume, so it is safe to rerun.
#   bash scripts/run_all.sh               # seed 0, project .venv if present
#   SEED=1 bash scripts/run_all.sh         # extra seeds later
#   STEPS=15000 bash scripts/run_all.sh    # shorter runs if time is tight
#   DEVICE=cpu bash scripts/run_all.sh    # bypass the GPU
set -euo pipefail
cd "$(dirname "$0")/.."
# Fallback handles missing MPS operations, not native crashes or OS incompatibility.
export PYTORCH_ENABLE_MPS_FALLBACK=1
SEED="${SEED:-0}"
STEPS="${STEPS:-30000}"
DEVICE="${DEVICE:-auto}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then
    PYTHON=.venv/bin/python
  else
    PYTHON=python
  fi
fi
LOG_FILE="${LOG_FILE:-runs/logs/training_s${SEED}_$(date '+%Y%m%d_%H%M%S')_$$.log}"
mkdir -p "$(dirname "$LOG_FILE")"
echo "Full training log: $LOG_FILE"

run() {
  echo ">>> $*  (seed $SEED, $STEPS steps, device $DEVICE)  $(date '+%H:%M')" | tee -a "$LOG_FILE"
  if "$PYTHON" -u scripts/train.py "$@" --seed "$SEED" --steps "$STEPS" --device "$DEVICE" 2>&1 | tee -a "$LOG_FILE"; then
    return 0
  else
    status=$?
    echo "Training failed (exit $status); stopping. Full log: $LOG_FILE" >&2
    exit "$status"
  fi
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
echo "all runs finished $(date '+%H:%M')" | tee -a "$LOG_FILE"
