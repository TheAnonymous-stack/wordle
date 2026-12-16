"""
Held-out diagnostics: seen vs unseen answers, and the behaviour when only 1 or 2 possible answers remain.
For every held-out run (best checkpoint):
  - plays 232 answers it was trained on (fixed random sample) and the 232 test
    answers it was not (from games_test.json), and compares win rates
  - at every test decision where at most two answers are still possible, records
    whether the model guessed one of them and the rank of the true answer among
    the 12,972 scored words.
Writes results/heldout_diagnostics.csv.
"""
import csv
import glob
import json
import os
import random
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


def endgame(policy, games):
    A, gi = core.answers(), core.guess_index()
    n, cand_hits, ranks = 0, 0, []
    for g in games.values():
        ans, h = g["answer"], []
        for w in g["guesses"]:
            cand = core.consistent_answers(h)
            if len(cand) <= 2:
                n += 1
                cand_hits += w in {A[i] for i in cand}
                s = policy.scores([h])[0]
                ranks.append(int((s > s[gi[ans]]).sum().item()) + 1)
            h.append((w, core.feedback(w, ans)))
    return n, cand_hits, ranks


def main():
    splits = json.load(open(os.path.join(ROOT, "data", "splits.json")))
    seen = random.Random(0).sample(splits["heldout"]["train"], 232)
    rows = []
    for run in sorted(glob.glob(os.path.join(ROOT, "runs", "heldout_*_s0"))):
        name = os.path.basename(run)
        pol = load(run)
        test = json.load(open(os.path.join(run, "games_test.json")))
        seen_games = play.play_games(pol, seen)
        s_seen, s_test = play.summarize(seen_games), play.summarize(test)
        n, hits, ranks = endgame(pol, {k: dict(v) for k, v in test.items()})
        n2, hits2, ranks2 = endgame(pol, {k: dict(v) for k, v in seen_games.items()})
        rows.append({
            "run": name,
            "win_rate_seen_answers": s_seen["win_rate"], "mean_guesses_seen": s_seen["mean_guesses_fail7"],
            "win_rate_unseen_answers": s_test["win_rate"], "mean_guesses_unseen": s_test["mean_guesses_fail7"],
            "endgame_decisions_unseen": n, "endgame_guessed_candidate_unseen": hits / max(n, 1),
            "endgame_median_answer_rank_unseen": float(np.median(ranks)) if ranks else None,
            "endgame_decisions_seen": n2, "endgame_guessed_candidate_seen": hits2 / max(n2, 1),
            "endgame_median_answer_rank_seen": float(np.median(ranks2)) if ranks2 else None,
        })
        print(json.dumps(rows[-1]), flush=True)
    out = os.path.join(ROOT, "results", "heldout_diagnostics.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
