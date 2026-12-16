# How Close to Optimal? Code for the CSC413 Wordle project

Distilling a provably optimal Wordle solver into recurrent and Transformer policies.

<!-- ## Layout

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
* Requirements: Python 3.10+, numpy, torch, pandas, openpyxl, matplotlib, pytest. -->

## Introduction

Can a neural network learn to play Wordle by watching an optimal solver? We trained a Transformer and two recurrent networks built with gated recurrent units (GRUs) to identify a five-letter word in six guesses. Each network chooses its next guess from previous guesses and their colour feedback. An exact solver lets us measure how much each decision costs, even in games the network wins.

Our best network, the **large Transformer**, won **99.6%** of games with familiar answers and new openings. When we withheld answers during training, its win rate fell to **53.9%**.

## Model

![The game history passes through tile embeddings and one of three encoders. The resulting query scores all accepted guesses using a shared word encoder.](readme_figures/architecture.png)

*Figure 1. Each model uses one of the three paths through the middle of the diagram. The paths share the same input format, word scoring method and training objective.*

### Forward pass

1. **Encode the board.** Each tile combines learned embeddings for its letter, colour and position. Five previous guesses give at most 25 tiles. The model sees no list of remaining answers.
2. **Read the history.** The per-turn GRU combines each row into one vector. The per-letter GRU reads individual tiles. The Transformer adds a turn embedding to group tiles from the same guess, prepends learned query and start tokens, and masks padding. Its four layers use eight attention heads each in the large model.
3. **Score the guesses.** We project the final GRU state or the Transformer’s query token to a 256-dimensional vector. A shared word encoder maps each accepted guess to a vector of the same size. We take their dot product, divide by √256 and play the highest-scoring word. All 12,972 guesses remain available, including words already played.

### Trainable parameters

The large Transformer has **3,385,792 trainable parameters**. We counted the weights and biases in the saved PyTorch model.

| Component | Where the parameters come from | Count |
|---|---|---:|
| Input embeddings | 26 letters, 3 colours, 5 positions, 5 turn slots and 2 special tokens, each of width 256 | 10,496 |
| Four encoder layers | Each layer has 263,168 attention parameters, 525,568 feed-forward parameters and 1,024 layer normalization parameters | 3,159,040 |
| Query output | Final layer normalization and a 256-to-256 linear projection | 66,304 |
| Word encoder | Letter and position embeddings of width 64, then linear layers from 320 to 256 and 256 to 256 with a ReLU between them | 149,952 |
| **Total** | **All trainable components** | **3,385,792** |

The same word encoder scores every word, so adding a word requires no new output weights. The large per-letter and per-turn GRUs have 3,469,120 and 3,601,216 trainable parameters respectively, including the word encoder.

### Two games from the test set

Both games come from `runs/closed_transformer_large_s0/games_test.json`. We replayed them with the selected checkpoint. The test protocol supplied **SLIER** as the opening.

| Answer | Guesses in order | Result |
|---|---|---|
| **ADOBE** | SLIER → KENTE → BADGE → ADOBE | Solved in 4 |
| **ABODE** | SLIER → KENTE → BADGE → ADOBE → ADOBE → ADOBE | Lost in 6 |

The first three guesses produced identical feedback, leaving only **ADOBE** and **ABODE**. Choosing ADOBE was optimal in both games. In the second game, the yellow D and B showed that those letters had to swap places. The model repeated ADOBE twice even though ABODE was the only answer left.

## Data

We used the original Wordle lists distributed with [Alex Selby’s solver](https://github.com/alex1770/wordle), which contain **2,315 answers** and **12,972 accepted guesses**. Of the answers, 749 (32.4%) repeat a letter and 1,743 (75.3%) differ from another answer in just one position. Nine answers end in `IGHT`. In such groups, a guess that tests several possible first letters can save turns.

We generated training games with Selby’s exact solver. At each decision, we kept its best guess and any of the five most informative guesses that tied for the same expected number of remaining turns. With one or two answers left, all remaining answers were optimal targets.

### Splits and augmentation

| Setting | Training | Validation | Test |
|---|---|---|---|
| Closed world | All 2,315 answers, starting from SALET and the 50 highest-entropy alternatives | Opening ranks 51–55 reserved, with 51–52 used for checkpoint selection | All answers from each opening ranked 56–60, giving 11,575 games |
| Held-out answers | 1,852 answers, with the teacher restricted to those words as possible solutions | 231 other answers | 232 unseen answers, with the model choosing its own opening |

We ranked openings by the entropy of their feedback, a measure of how much they reveal on average. For the answer split, we grouped words by the number of guesses the optimal solver needed from SALET, then sampled within each group using seed 413. This kept the difficulty distribution similar across splits.

To teach recovery, we replaced a guess on turn two or three with a random accepted word in a copy of each eligible game, then let the teacher finish. The random guess appeared only in the history. We merged identical histories and sampled them in proportion to how often they occurred. We also shuffled the Transformer’s turn slots during training and assigned them alphabetically by guess at evaluation.

| Training data | Distinct histories | Decisions |
|---|---:|---:|
| Closed world | 340,111 | 509,222 |
| Held-out answers | 265,465 | 393,616 |

For the human comparison, we used daily results from [COMAP’s 2023 MCM Problem C](https://mathmodels.org/Problems/2023/MCM-C/index.html). We corrected two misspellings and dropped one day whose percentages summed to 126%, leaving 358 days. Human results played no role in training.

## Training

We minimized the negative log of the total softmax probability assigned to the labelled optimal guesses. This gives the model credit for choosing any equally good move in the target set.

We trained **11 configurations per setting**. We varied GRU hidden size (128, 256, 512) and Transformer width (64, 128, 256), then compared two, four and six layers at width 128. The best closed-world validation means at those depths were 3.745, 3.638 and 3.613 guesses. The four-layer model at width 256 achieved the lowest validation mean in both settings.

We held the optimizer settings fixed across runs. We used AdamW for 30,000 steps with batches of 256, weight decay of 0.01 and a gradient norm limit of 1.0. The learning rate rose to 0.0003 over 1,000 steps, then followed a cosine schedule down to 0.00003. Transformer dropout was 0.1.

![Training loss falls in both settings. The best validation scores are 3.593 guesses at step 27,500 in the closed world and 5.589 at step 30,000 on held-out answers.](readme_figures/training.png)

*Figure 2. Each point shows the mean training loss over 2,500 steps or the mean guesses in complete validation games. Circles mark the checkpoints with the fewest validation guesses. Training loss fell in both runs, but the gap in validation performance persisted.*

## Results

A **win** means solving the puzzle within six guesses. We count a loss as seven when calculating **mean guesses**. The **gap** is the player’s mean minus the exact solver’s mean on the same games. Lower is better. A small gap tells us more than win rate alone because even a random choice among consistent answers wins most games.

| Player | Closed win | Closed mean | Closed gap | Held-out win | Held-out mean |
|---|---:|---:|---:|---:|---:|
| Optimal solver | 100.0% | 3.461 | 0.000 | 100.0% | 3.418 |
| Entropy heuristic | 100.0% | 3.472 | 0.011 | 100.0% | 3.487 |
| Letter frequency | 99.4% | 3.646 | 0.185 | 99.6% | 3.634 |
| Random consistent | 98.7% | 3.867 | 0.406 | 98.7% | 4.047 |
| Large per-turn GRU | 90.7% | 4.077 | 0.616 | 25.9% | 6.371 |
| Large per-letter GRU | 96.9% | 3.780 | 0.320 | 37.5% | 6.086 |
| **Large Transformer** | **99.6%** | **3.574** | **0.113** | **53.9%** | **5.720** |

![The Transformer has the smallest gap among networks at all sizes. Late rule errors become much more common on unseen answers.](readme_figures/results.png)

*Figure 3. (a) The Transformer came closest to optimal play among the networks at every size. (b) In the closed world, optimal decisions rose from 50% on turn two to 97% on turn four. (c) On unseen answers, rule errors exceeded 70% on turns five and six.*

We counted a **rule error** when a guess repeated an earlier word or could neither win nor distinguish any remaining answers. We classified other suboptimal moves as **strategy errors**. A guess that cannot win can still be optimal if its feedback separates several possible answers.

**Why the Transformer did well.** The network had to infer which answers remained from the tiles alone. It still beat the letter-frequency and random baselines, both of which explicitly tracked the remaining answers. It chose an optimal move on 74.7% of closed-world decisions and averaged only 0.113 extra guesses. Many of its strategy errors therefore cost little. Attention may help it compare letters across turns, though our experiments did not isolate that effect from how we encoded turn order.

**Where it failed.** On the same 232 words, with both models choosing their own openings, the Transformer trained on all answers won 232 games and the one trained without those answers won 125. When at most two answers remained, the latter chose a possible answer only 37.5% of the time. The teacher had treated those test words as impossible solutions during training. The model often ranked them highly but still preferred a familiar word.

**Other comparisons.** Across the 358 MCM days, reported human games averaged 4.19 guesses and the large closed-world Transformer averaged 3.54. Six language models averaged 3.65–3.84 guesses on the 232 held-out words. Their prior exposure to these answers is unknown.

## Ethical considerations and limitations

Using the model to flag suspected cheating could unfairly penalize players. A human and the model can independently choose the same move, especially when only one answer remains. The MCM data contain voluntarily reported daily totals, so they cannot establish how an individual played or how often unreported games were lost.

The test openings were close in rank to the training openings, and we used one training seed. We would test weaker openings and repeat runs before drawing conclusions from small differences. Training on changing answer lists and asking the solver to label states reached after the model’s own mistakes could improve recovery on unfamiliar puzzles.

## Authors

- **Felix Tran** worked on the Wordle simulator and tests, validated Selby’s solver, generated optimal guess sets and augmented datasets, and conducted the exploratory analysis. He also ran the held-out training experiments and Gemini baselines.
- **Thanh Nguyen** implemented the embeddings, word encoder, GRUs, Transformer, loss and training loop, and designed the size and depth experiments. He also worked on decision scoring and ran the Claude baselines.
- **Shengdi (Andy) Zhu** coordinated evaluation, error analysis and the report, and worked on the random, letter-frequency, entropy, language model and human comparisons. He also ran the closed-world training experiments and the GPT and DeepSeek baselines.

## Reproducing the experiments

From the repository root, use Python 3.10 or later. The prepared training arrays are in `data/`. The following commands train fresh models in a separate directory so the saved runs stay available for comparison.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python scripts/train.py --setting closed --arch transformer --size large --runs-dir runs/reproduction
python scripts/train.py --setting heldout --arch transformer --size large --runs-dir runs/reproduction
```

Each run saves its configuration, training log, best checkpoint and test games. The original runs are in `runs/closed_transformer_large_s0/` and `runs/heldout_transformer_large_s0/`. See `results/summary.md` for the full model comparison and `results/errors_by_turn.csv` for the turn breakdown.

<details>
<summary>Rebuild the training data and score decisions</summary>

The exact solver requires Git and a C++17 compiler. Generating new labels can take several hours. Run these steps in a fresh checkout before training if you want to regenerate the supplied arrays.

```bash
bash scripts/build_solver.sh
python scripts/make_splits.py
python scripts/generate_data.py --workers 2
python -c "from wordle.dataset import save_npz; save_npz('closed', 'data/train_closed.npz'); save_npz('heldout', 'data/train_heldout.npz')"
```

To reproduce the original experiment grid, run `colab_train.ipynb`. With the generated game records and original run directories in place, use the following commands to evaluate the models and baselines.

```bash
python scripts/run_baselines.py
python scripts/score_games.py runs/*/games_test.json results/baselines/*_test.json
python scripts/summarize_results.py
python scripts/eda.py
```

</details>

