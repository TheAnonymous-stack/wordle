"""Aggregate scored games into results tables.

Reads every *_test.scored.json under runs/ and results/baselines/, together with
the matching games file, and writes:
  results/summary.csv          one row per player and setting
  results/errors_by_turn.csv   decision categories by turn
  results/summary.md           the same tables as markdown
Game-level gap to optimal is computed on exactly the same games as the
optimal solver (same answers and, in the closed world, the same openings).
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, play  # noqa: E402
from wordle.metrics import categorize  # noqa: E402

RES = os.path.join(core.ROOT, "results")


def player_files():
    out = []
    for f in sorted(glob.glob(os.path.join(core.ROOT, "runs", "*_s[0-9]*", "games_test.json"))):
        run = os.path.basename(os.path.dirname(f))
        setting = run.split("_")[0]
        out.append((run, setting, f))
    for f in sorted(glob.glob(os.path.join(RES, "baselines", "*_test.json"))):
        if f.endswith(".scored.json"):
            continue
        name = os.path.basename(f)[:-len("_test.json")]
        setting = name.rsplit("_", 1)[1]
        out.append((name.rsplit("_", 1)[0], setting, f))
    return out


def guess_count(g):
    return len(g["guesses"]) if g["won"] else 7


def main():
    rows, turn_rows = [], []
    optimal = {}
    for setting in ("closed", "heldout"):
        p = os.path.join(RES, "baselines", f"optimal_{setting}_test.json")
        if os.path.exists(p):
            optimal[setting] = json.load(open(p))
    for name, setting, f in player_files():
        games = json.load(open(f))
        summ = play.summarize(games)
        row = {"player": name, "setting": setting, "games": summ["games"],
               "win_rate": summ["win_rate"], "mean_guesses": summ["mean_guesses_fail7"],
               "mean_guesses_wins": summ["mean_guesses_wins"]}
        if setting in optimal:
            ref = optimal[setting]
            common = [k for k in games if k in ref]
            row["optimal_mean_same_games"] = float(np.mean([guess_count(ref[k]) for k in common]))
            row["gap_to_optimal"] = row["mean_guesses"] - row["optimal_mean_same_games"]
        for i in range(1, 7):
            row[f"dist_{i}"] = summ["distribution"][i]
        row["dist_X"] = summ["distribution"]["X"]
        sf = f.replace(".json", ".scored.json")
        if os.path.exists(sf):
            dec = [d for d in json.load(open(sf)) if d["scored"]]
            for d in dec:
                d["category"], d["subtype"] = categorize(d)
            n = len(dec)
            cat = defaultdict(int)
            for d in dec:
                cat[d["category"]] += 1
            row.update({
                "decisions": n,
                "frac_optimal": cat["optimal"] / n,
                "frac_rule_error": cat["rule_error"] / n,
                "frac_strategy_error": cat["strategy_error"] / n,
                "frac_strategy_candidate": sum(d["subtype"] == "candidate" for d in dec) / n,
                "frac_strategy_probe": sum(d["subtype"] == "probe" for d in dec) / n,
                "frac_consistent": float(np.mean([d["consistent"] for d in dec])),
                "frac_uninformative": float(np.mean([d["uninformative"] for d in dec])),
                "mean_excess": float(np.mean([d["excess"] for d in dec if d["excess"] is not None])),
                "excess_from_rule_errors": float(sum(d["excess"] or 0 for d in dec if d["category"] == "rule_error") / n),
                "excess_from_strategy_errors": float(sum(d["excess"] or 0 for d in dec if d["category"] == "strategy_error") / n),
            })
            by_turn = defaultdict(lambda: defaultdict(int))
            for d in dec:
                by_turn[d["turn"]][d["category"]] += 1
            for t, c in sorted(by_turn.items()):
                tot = sum(c.values())
                turn_rows.append({"player": name, "setting": setting, "turn": t, "decisions": tot,
                                  **{k: c[k] / tot for k in ("optimal", "rule_error", "strategy_error")}})
        rows.append(row)
    os.makedirs(RES, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    for path, data in ((os.path.join(RES, "summary.csv"), rows),
                       (os.path.join(RES, "errors_by_turn.csv"), turn_rows)):
        if not data:
            continue
        ks = list(dict.fromkeys(k for r in data for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ks)
            w.writeheader()
            w.writerows(data)
    cols = ["player", "setting", "games", "win_rate", "mean_guesses", "gap_to_optimal",
            "frac_optimal", "frac_rule_error", "frac_strategy_candidate", "frac_strategy_probe",
            "mean_excess"]
    with open(os.path.join(RES, "summary.md"), "w") as fh:
        fh.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in sorted(rows, key=lambda r: (r["setting"], r.get("mean_guesses", 9))):
            vals = []
            for c in cols:
                v = r.get(c, "")
                vals.append(f"{v:.4f}" if isinstance(v, float) else str(v))
            fh.write("| " + " | ".join(vals) + " |\n")
    print(open(os.path.join(RES, "summary.md")).read())


if __name__ == "__main__":
    main()
