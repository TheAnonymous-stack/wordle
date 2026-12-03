"""Cross-check stored labels against fresh solver processes.

For a random sample of states from each chosen shard, recompute V(s), the
solver's guess and Q(s, g) for the stored optimal set in a *new* solver process,
with the queries in random order, and report any disagreement.
Usage: python scripts/check_labels.py closed 40 [shard names ...]
"""
import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, teacher  # noqa: E402
from wordle.dataset import read_shard  # noqa: E402


def main():
    setting, n = sys.argv[1], int(sys.argv[2])
    names = sys.argv[3:]
    d = os.path.join(core.ROOT, "data", "generated", setting)
    files = [os.path.join(d, f"train_{x}.jsonl.gz") for x in names] if names else \
        sorted(glob.glob(os.path.join(d, "train_*.jsonl.gz")))
    pool = None
    if setting == "heldout":
        pool = json.load(open(os.path.join(core.ROOT, "data", "splits.json")))["heldout"]["train"]
    rng = random.Random(7)
    report = {"checked": 0, "value_mismatch": 0, "optimal_set_mismatch": 0, "examples": []}
    for f in files:
        recs = [r for r in read_shard(f) if r["h"] and r["n"] > 2 and r["v"] > 0]
        sample = rng.sample(recs, min(n, len(recs)))
        s = teacher.Solver(answer_pool=pool)
        queries = []
        for r in sample:
            queries.append(core.history_to_query(r["h"]))
            queries += [core.history_to_query(r["h"], g) for g in r["q"]]
        rng.shuffle(queries)
        res = dict(zip(queries, s.query_many(queries)))
        for r in sample:
            v = res[core.history_to_query(r["h"])][0]
            q = {g: res[core.history_to_query(r["h"], g)][0] for g in r["q"]}
            o = sorted(g for g, x in q.items() if x == v)
            report["checked"] += 1
            if v != r["v"]:
                report["value_mismatch"] += 1
                report["examples"].append({"h": r["h"], "stored": r["v"], "fresh": v})
            elif o != sorted(r["O"]):
                report["optimal_set_mismatch"] += 1
                report["examples"].append({"h": r["h"], "stored_O": r["O"], "fresh_O": o})
        s.close()
        print(os.path.basename(f), json.dumps({k: v for k, v in report.items() if k != "examples"}), flush=True)
    print(json.dumps(report["examples"][:5]))


if __name__ == "__main__":
    main()
