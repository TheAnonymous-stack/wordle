"""Fix the openings and the held-out answer split (seeded) -> data/splits.json.

Openings are ranked by first-turn entropy (Equation 1) over the 2,315 answers,
excluding SALET (the teacher's own optimal opening, whose games are always used):
  train openings      = ranks 1-50
  validation openings = ranks 51-55
  test openings       = ranks 56-60
Held-out split: 1,852 / 231 / 232 answers, stratified by the number of guesses
the optimal solver (SALET tree) needs for each answer.
"""
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, datagen  # noqa: E402


def optimal_guess_counts():
    """answer -> number of guesses under the optimal SALET strategy (Selby's tree)."""
    counts, prev = {}, ""
    for line in open(core.OPTIMAL_TREE_FILE):
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip(" "))
        full = prev[:ind] + line[ind:].rstrip("\n") if ind else line.rstrip("\n")
        prev = full
        words = full.split()[0::2]
        counts[words[-1]] = len(words)
    assert len(counts) == 2315 and sum(counts.values()) == 7920
    return counts


def main(seed=413):
    rank = [w for w, _ in datagen.opening_ranking() if w != "salet"]
    openings = {"teacher": "salet", "train": rank[:50], "val": rank[50:55], "test": rank[55:60]}

    counts = optimal_guess_counts()
    rng = random.Random(seed)
    by_count = defaultdict(list)
    for w in sorted(counts):
        by_count[counts[w]].append(w)
    train, val, test = [], [], []
    # Allocate val/test per stratum proportionally (largest remainder), rest -> train.
    n_val, n_test, n = 231, 232, 2315
    strata = sorted(by_count)
    def alloc(total):
        raw = {c: total * len(by_count[c]) / n for c in strata}
        base = {c: int(raw[c]) for c in strata}
        for c in sorted(strata, key=lambda c: raw[c] - base[c], reverse=True)[: total - sum(base.values())]:
            base[c] += 1
        return base
    av, at = alloc(n_val), alloc(n_test)
    for c in strata:
        ws = by_count[c][:]
        rng.shuffle(ws)
        test += ws[: at[c]]
        val += ws[at[c]: at[c] + av[c]]
        train += ws[at[c] + av[c]:]
    assert (len(train), len(val), len(test)) == (1852, 231, 232)

    out = {
        "seed": seed,
        "openings": openings,
        "heldout": {"train": sorted(train), "val": sorted(val), "test": sorted(test)},
        "optimal_guess_counts_salet": counts,
    }
    os.makedirs(os.path.join(core.ROOT, "data"), exist_ok=True)
    path = os.path.join(core.ROOT, "data", "splits.json")
    json.dump(out, open(path, "w"), indent=1)
    for k in ("train", "val", "test"):
        ws = out["heldout"][k]
        print(k, len(ws), "mean optimal guesses %.4f" % (sum(counts[w] for w in ws) / len(ws)))
    print("openings", {k: v if isinstance(v, str) else v[:5] + ["..."] for k, v in openings.items()})
    print("wrote", path)


if __name__ == "__main__":
    main()
