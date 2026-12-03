"""Write colab_train.ipynb (run: python scripts/make_notebook.py)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(True)}


cells = [
    md("""
# Wordle distillation: training on Colab

Trains all 22 runs from the proposal (3 models x 3 sizes x 2 settings, plus the
2- and 6-layer Transformers in both settings) and records their test games.

**Before running:** upload the project's `code/` folder to your Google Drive (e.g. to
`My Drive/CSC413/code`) and set `PROJECT` below. Use *Runtime > Change runtime type > GPU*.

Every run saves checkpoints to Drive, so if Colab disconnects, just run the cells again:
finished runs are skipped and unfinished ones resume from their last checkpoint.
"""),
    code("""
from google.colab import drive
drive.mount('/content/drive')
PROJECT = '/content/drive/MyDrive/CSC413/code'   # <- change if you put it elsewhere
import os, sys
os.chdir(PROJECT); sys.path.insert(0, PROJECT)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!ls data/*.npz
"""),
    md("Sanity check: the simulator tests (about 10 s)."),
    code("""
!pip -q install pytest
!python -m pytest tests -q
"""),
    md("""
## The 22 runs
Each run trains for 30,000 steps (batch 256) and keeps the checkpoint with the best
validation result in complete games; it then plays the test games. Expect roughly
5-15 minutes per run on a T4.
"""),
    code("""
RUNS = []
for setting in ['closed', 'heldout']:
    for arch in ['gru_turn', 'gru_letter', 'transformer']:
        for size in ['small', 'medium', 'large']:
            RUNS.append(dict(setting=setting, arch=arch, size=size, layers=4))
    for layers in [2, 6]:
        RUNS.append(dict(setting=setting, arch='transformer', size='medium', layers=layers))
print(len(RUNS), 'runs')
SEED = 0          # set to 1 and 2 afterwards for extra seeds, if time allows
"""),
    code("""
for r in RUNS:
    if not os.path.exists(f"data/train_{r['setting']}.npz"):
        print('skipping (no data yet):', r); continue
    cmd = (f"python scripts/train.py --setting {r['setting']} --arch {r['arch']} "
           f"--size {r['size']} --layers {r['layers']} --seed {SEED}")
    print('>>>', cmd, flush=True)
    !{cmd} 2>&1 | tail -n 4
"""),
    md("## Summary of finished runs"),
    code("""
import json, glob
import pandas as pd
rows = []
for d in sorted(glob.glob('runs/*')):
    if not os.path.exists(f'{d}/DONE'):
        continue
    log = [json.loads(l) for l in open(f'{d}/log.jsonl')]
    best = min(log, key=lambda x: x['val_mean_guesses'])
    rows.append(dict(run=os.path.basename(d), best_step=best['step'],
                     val_win_rate=best['val_win_rate'], val_mean_guesses=best['val_mean_guesses']))
pd.DataFrame(rows)
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                    "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(os.path.join(ROOT, "colab_train.ipynb"), "w"), indent=1)
print("wrote colab_train.ipynb")
