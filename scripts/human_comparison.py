"""Humans (MCM 2023 Problem C, Twitter-reported results) vs the solvers, on the same answer words.

Closed world: every MCM day whose answer is in the 2,315-word list; a player's score
for a word is its mean over the 5 test openings (the opening is forced, which the
humans' free choice is not). Held out: only MCM days whose answer is one of the 232
held-out test words; the models pick their own opening there.
Writes results/human_comparison.csv and .md. Mean guesses count a loss as 7.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from wordle import human  # noqa: E402


def per_word(path):
    out = defaultdict(list)
    for g in json.load(open(path)).values():
        out[g["answer"]].append(len(g["guesses"]) if g["won"] else 7)
    return {w: sum(v) / len(v) for w, v in out.items()}


def main():
    df, _ = human.load_mcm()
    splits = json.load(open(os.path.join(ROOT, "data", "splits.json")))
    test_heldout = set(splits["heldout"]["test"])
    players = {}
    for name in ("optimal", "entropy", "letter_frequency"):
        for s in ("closed", "heldout"):
            players[(name, s)] = os.path.join(ROOT, "results", "baselines", f"{name}_{s}_test.json")
    for f in glob.glob(os.path.join(ROOT, "runs", "*_large_s0", "games_test.json")):
        run = os.path.basename(os.path.dirname(f))
        players[(run.split("_", 1)[1].replace("_s0", ""), run.split("_")[0])] = f

    rows = []
    for setting in ("closed", "heldout"):
        d = df[df.in_answer_list] if setting == "closed" else df[df.word.isin(test_heldout)]
        words = list(d.word)
        dist, hmean, n = human.human_distribution(d)
        rows.append({"setting": setting, "player": "humans (MCM)", "days": n,
                     "mean_guesses": hmean, "loss_rate": dist[6]})
        for (name, s), path in sorted(players.items()):
            if s != setting or not os.path.exists(path):
                continue
            pw = per_word(path)
            vals = [pw[w] for w in words if w in pw]
            games = [g for g in json.load(open(path)).values() if g["answer"] in set(words)]
            rows.append({"setting": setting, "player": name, "days": len(vals),
                         "mean_guesses": sum(vals) / len(vals),
                         "loss_rate": sum(not g["won"] for g in games) / len(games)})
    out = os.path.join(ROOT, "results", "human_comparison")
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out + ".md", "w") as f:
        f.write("| setting | player | days | mean guesses (loss = 7) | loss rate |\n|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['setting']} | {r['player']} | {r['days']} | {r['mean_guesses']:.3f} | "
                    f"{r['loss_rate']:.1%} |\n")
    print(open(out + ".md").read())


if __name__ == "__main__":
    main()
