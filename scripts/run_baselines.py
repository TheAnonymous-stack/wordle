"""
Play the test games with the non-neural baselines and the optimal solver.
Writes results/baselines/<baseline>_<setting>_test.json, in the same format as
the models' games files (closed-world keys are "opening|answer").
  random_consistent:  random answer still consistent with the feedback (seed 0)
  letter_frequency:   most common letters among the answers still possible
  entropy:            Equation 1, ties to possible answers (opens with SOARE)
  optimal:            Selby's exact solver (closed: from the forced openings,
                      held out: its optimal SALET strategy on the full answer list)
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, play  # noqa: E402

OUT = os.path.join(core.ROOT, "results", "baselines")
GEN = os.path.join(core.ROOT, "data", "generated")


def optimal_games(setting, splits):
    if setting == "closed":
        games = {}
        for o in splits["openings"]["test"]:
            g = json.load(open(os.path.join(GEN, "closed", f"games_eval_{o}.json")))
            for a, seq in g.items():
                games[f"{o}|{a}"] = {"answer": a, "guesses": seq, "won": seq is not None and len(seq) <= 6}
        return games
    paths, prev = {}, ""
    for line in open(core.OPTIMAL_TREE_FILE):
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip(" "))
        full = prev[:ind] + line[ind:].rstrip("\n") if ind else line.rstrip("\n")
        prev = full
        ws = full.split()[0::2]
        paths[ws[-1]] = ws
    return {a: {"answer": a, "guesses": paths[a], "won": True} for a in splits["heldout"]["test"]}


def main():
    core.full_feedback_matrix()
    splits = json.load(open(os.path.join(core.ROOT, "data", "splits.json")))
    os.makedirs(OUT, exist_ok=True)
    settings = {
        "closed": ([((o, a), a) for o in splits["openings"]["test"] for a in core.answers()],
                   lambda key: [key[0]]),
        "heldout": (list(splits["heldout"]["test"]), None),
    }
    policies = {
        "random_consistent": lambda: play.RandomConsistent(seed=0),
        "letter_frequency": lambda: play.LetterFrequency(),
        "entropy": lambda: play.EntropyHeuristic(opening="soare"),
    }
    for setting, (items, prefix) in settings.items():
        for name, make in policies.items():
            path = os.path.join(OUT, f"{name}_{setting}_test.json")
            if os.path.exists(path):
                continue
            games = play.play_games(make(), items, prefix)
            rec = {(f"{k[0]}|{k[1]}" if isinstance(k, tuple) else k): v for k, v in games.items()}
            json.dump(rec, open(path, "w"))
            print(name, setting, json.dumps(play.summarize(rec)), flush=True)
        path = os.path.join(OUT, f"optimal_{setting}_test.json")
        if not os.path.exists(path):
            rec = optimal_games(setting, splits)
            json.dump(rec, open(path, "w"))
            print("optimal", setting, json.dumps(play.summarize(rec)), flush=True)


if __name__ == "__main__":
    main()
