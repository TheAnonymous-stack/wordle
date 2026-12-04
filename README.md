# How Close to Optimal? Code for the CSC413 Wordle project

Distilling a provably optimal Wordle solver into recurrent and Transformer policies.

## Layout

```
wordle/          simulator (core.py), teacher (teacher.py), data generation (datagen.py),
                 models (models.py), game playing + baselines (play.py), human data (human.py)
scripts/         build_solver.sh, make_splits.py, generate_data.py, train.py,
                 run_baselines.py, score_games.py, summarize_results.py, eda.py
tests/           simulator tests (python -m pytest tests -q)
data/wordlists/  original Wordle lists: 2,315 answers, 12,972 accepted guesses; Selby's optimal tree
data/raw/        2023 MCM Problem C human data (see data/raw/SOURCE.md)
data/splits.json openings and held-out answer split (seed 413)
data/train_*.npz training states for each setting (made from data/generated/)
colab_train.ipynb  trains all 22 runs on Colab
runs/            one folder per training run (checkpoints, logs, test games)
results/         baselines, scored games, summary tables, figures
```

## Pipeline

| Step | Command | Where | Needs the solver? |
|---|---|---|---|
| 1. Build Selby's solver (MIT) with a batch query mode | `bash scripts/build_solver.sh` | any Linux/macOS with g++ | - |
| 2. Fix openings and held-out split | `python scripts/make_splits.py` | anywhere | no |
| 3. Generate labelled states | `python scripts/generate_data.py --workers N` | CPU (hours on 2 cores) | yes |
| 4. Pack training tensors | `python -c "from wordle.dataset import save_npz; save_npz('closed','data/train_closed.npz'); save_npz('heldout','data/train_heldout.npz')"` | anywhere | no |
| 5. Train the 22 runs | `colab_train.ipynb` (or `python scripts/train.py ...`) | GPU (Colab) | no |
| 6. Baselines | `python scripts/run_baselines.py` | CPU | entropy/optimal use the lists only |
| 7. Score every decision exactly | `python scripts/score_games.py runs/*/games_test.json results/baselines/*_test.json` | CPU | yes |
| 8. Tables | `python scripts/summarize_results.py` | anywhere | no |
| 9. Exploratory figures | `python scripts/eda.py` | anywhere | no |

## Local training on macOS

Use the project environment for local training. On macOS 14, install the compatible
PyTorch version before running the sweep:

```bash
.venv/bin/python -m pip install -r requirements-macos14.txt
bash scripts/run_all.sh
```

PyTorch 2.15 MPS requires macOS 15 or newer. On macOS 14 it can abort with
`MPSNDArray arrayViewWithShape:strides: unrecognized selector`; CPU fallback for
unsupported operations cannot recover from this native crash. The macOS 14
requirements select PyTorch 2.14.1.

The launcher uses `.venv/bin/python` when available, streams output, saves a full
log under `runs/logs/`, and stops immediately if a run fails. Existing completed
runs are skipped and checkpoints resume as before. Override the interpreter with
`PYTHON=/path/to/python` or bypass the GPU with `DEVICE=cpu bash scripts/run_all.sh`.
`SEED`, `STEPS`, and `LOG_FILE` can also be set in the environment.

## Key definitions (match the proposal)

* **Teacher**: Selby's exact solver. For a state *s*, V(s) is the total number of guesses
  still needed under optimal play, summed over the answers still possible; Q(s, g) is the same
  if *g* is played next. Expected remaining guesses = V(s) / #possible answers.
* **Optimal set O_s**: the solver's guess plus every one of the 5 highest-entropy guesses with
  Q(s, g) = V(s). Exact shortcuts: one answer left -> {it}; two left -> {both};
  empty history -> {SALET} (closed world) / {SLATE} (held-out training pool).
* **Training states**: the teacher's game for every answer from SALET and from each of the 50
  highest-entropy openings, plus one game per answer in which a uniformly random accepted word
  replaces the teacher's guess at turn 2 or 3 (noise injection). The random word only ever
  appears in the input history, never as a target.
* **Closed world**: train on all 2,315 answers; test on every answer from 5 unseen openings
  (entropy ranks 56-60); validate on ranks 51-55.
* **Held out**: 1,852 / 231 / 232 answers, stratified by optimal guess count. The teacher sees
  only the 1,852 training answers when generating training games; its best opening for that pool
  is SLATE (best of the 30 highest-entropy words plus SALET).
* **Training distribution**: each distinct state is sampled in proportion to the number of
  game decisions made in it across all training games (ordinary imitation of whole games:
  509,222 decisions over 340,111 closed-world states; 393,616 over 265,465 held-out). Without
  this, the opening decision would be a single example among 340k. `--weighting uniform`
  samples distinct states equally instead.
* **Transformer turn slots**: shuffled randomly in training; at evaluation they are numbered in
  alphabetical order of the guessed words, so the model is exactly invariant to the order of
  past guesses.
* **Decision categories** (wordle/metrics.py): *optimal* if Q(s, g) = V(s); otherwise a
  *rule error* if the guess wastes the turn (it cannot be the answer and its feedback is the
  same for every answer still possible, or it repeats an earlier guess), else a *strategy
  error* (subtype *candidate* if it could still be the answer, *probe* if not).
  *Excess* = (Q - V) / #possible answers, the expected extra guesses the choice costs.

## Notes

* Selby's search cache can trip an assertion when one process mixes states from many
  openings; we use one solver process per opening and restart on failure (`teacher.Solver`).
  Values were checked against Selby's published proven totals (SALET 7,920; SOARE 7,997;
  EARST 7,974; TRADE 7,975).
* Requirements: Python 3.10+, numpy, torch, pandas, openpyxl, matplotlib, pytest.
