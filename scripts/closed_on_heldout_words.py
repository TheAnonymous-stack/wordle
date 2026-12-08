"""Closed-world models on the 232 held-out test words (answers they DID see in training).

  (1) subset of the existing closed-world test games (5 forced test openings x 232 words)
  (2) new games from the empty board, so the model picks its own opening, as the
      held-out models and the LLMs do; written to runs/<run>/games_heldout_words.json
Writes results/closed_on_heldout_words.csv and .md. Mean guesses count a loss as 7.
"""
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from wordle import core, models, play  # noqa: E402
from train import ModelPolicy  # noqa: E402


def load(run):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    a = ck["args"]
    W = torch.tensor(core.words_to_array(core.guesses()).astype(np.int64))
    m = models.build_model(a["arch"], a["size"], W, layers=a["layers"])
    m.load_state_dict(ck["model"])
    m.eval()
    return ModelPolicy(m, torch.device("cpu"))


def stats(games):
    g = list(games)
    won = [x for x in g if x["won"]]
    return {"games": len(g), "win_rate": len(won) / len(g),
            "mean_guesses": sum(len(x["guesses"]) if x["won"] else 7 for x in g) / len(g)}


def main():
    words = json.load(open(os.path.join(ROOT, "data", "splits.json")))["heldout"]["test"]
    wset = set(words)
    rows = []
    for run in sorted(glob.glob(os.path.join(ROOT, "runs", "closed_*_s0"))):
        name = os.path.basename(run)
        forced = [g for g in json.load(open(os.path.join(run, "games_test.json"))).values()
                  if g["answer"] in wset]
        out = os.path.join(run, "games_heldout_words.json")
        if os.path.exists(out):
            own = json.load(open(out))
        else:
            own = play.play_games(load(run), words)
            json.dump(own, open(out, "w"))
        opening = max(set(g["guesses"][0] for g in own.values()),
                      key=lambda w: sum(g["guesses"][0] == w for g in own.values()))
        f, o = stats(forced), stats(own.values())
        rows.append({"run": name, "forced_games": f["games"], "forced_win_rate": f["win_rate"],
                     "forced_mean_guesses": f["mean_guesses"], "own_opening": opening,
                     "own_games": o["games"], "own_win_rate": o["win_rate"],
                     "own_mean_guesses": o["mean_guesses"]})
        print(json.dumps(rows[-1]), flush=True)
    path = os.path.join(ROOT, "results", "closed_on_heldout_words")
    with open(path + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(path + ".md", "w") as fh:
        fh.write("| run | forced openings: win | mean | own opening | own: win | mean |\n|---|---|---|---|---|---|\n")
        for r in rows:
            fh.write(f"| {r['run']} | {r['forced_win_rate']:.1%} | {r['forced_mean_guesses']:.3f} | "
                     f"{r['own_opening']} | {r['own_win_rate']:.1%} | {r['own_mean_guesses']:.3f} |\n")
    print(open(path + ".md").read())


if __name__ == "__main__":
    main()
