"""Generate the labelled datasets for both settings (resumable, parallel).

Usage:  python scripts/generate_data.py --workers 2 [--settings closed heldout]

Output (data/generated/<setting>/):
  train_<opening>.jsonl.gz   training states from teacher games that open with
                             <opening>, plus one perturbed game per answer
  eval_<opening>.jsonl.gz    (closed world only) teacher games from validation
                             and test openings: reference scores and val labels
  games_<kind>_<opening>.json  the teacher's game for every answer
Each JSONL line is one state:
  {"h": [[guess, pattern], ...], "O": [optimal guesses], "n": #answers left,
   "v": V(s) summed over those answers (-1 for the empty history),
   "best": solver's guess, "q": {guess: Q(s, guess)}, "src": "teacher"|"perturbed"}
A shard is written atomically, so rerunning skips finished shards.
"""
import argparse
import gzip
import json
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, datagen, teacher  # noqa: E402

OUT = os.path.join(core.ROOT, "data", "generated")
K = 5   # highest-entropy guesses evaluated per state (proposal, Section 3)
CACHE_GB = 1.0


def label_to_record(lab, src):
    return {"h": [list(x) for x in lab.history], "O": lab.optimal, "n": lab.n_candidates,
            "v": lab.value, "best": lab.best, "q": lab.q_values, "src": src}


def write_shard(path, records):
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, path)


def run_job(job):
    setting, kind, opening, answers, pool, empty_optimal, seed, part = job
    d = os.path.join(OUT, setting)
    tag = opening if part is None else f"{opening}_p{part}"
    shard = os.path.join(d, f"{kind}_{tag}.jsonl.gz")
    if os.path.exists(shard):
        return f"skip {setting}/{kind}_{opening}"
    t0 = time.time()
    pool_idx = None if pool is None else [core.answers().index(w) for w in pool]
    solver = teacher.Solver(answer_pool=pool, cache_gb=CACHE_GB)
    labels, games = datagen.play_teacher_games(
        solver, answers, lambda a: [opening], k=K, answer_pool_idx=pool_idx)
    records = []
    if kind == "train":
        # Empty history: target is the teacher's own optimal opening.
        records.append({"h": [], "O": empty_optimal, "n": len(pool or core.answers()),
                        "v": -1, "best": empty_optimal[0], "q": {}, "src": "teacher"})
    teacher_states = set(labels)
    records += [label_to_record(l, "teacher") for l in labels.values() if teacher.is_usable(l)]
    n_pert = 0
    if kind == "train":
        rng = random.Random(seed)
        pre = datagen.perturbed_prefixes(games, rng, turns=(2, 3), n_per_game=1)
        plabels, pgames = datagen.play_teacher_games(
            solver, list(pre), lambda a: pre[a][0], k=K, answer_pool_idx=pool_idx)
        new = [l for h, l in plabels.items() if h not in teacher_states and teacher.is_usable(l)]
        records += [label_to_record(l, "perturbed") for l in new]
        n_pert = len(new)
        json.dump({a: pre[a][0] for a in pre}, open(os.path.join(d, f"perturb_prefixes_{tag}.json"), "w"))
    json.dump(games, open(os.path.join(d, f"games_{kind}_{tag}.json"), "w"))
    write_shard(shard, records)
    solver.close()
    return (f"done {setting}/{kind}_{tag}: {len(records)} states "
            f"({n_pert} perturbed), {time.time() - t0:.0f}s, restarts {solver.restarts}, "
            f"failed {len(solver.failed)}")


def best_opening_for_pool(pool, n_candidates=30):
    """Teacher opening for a restricted answer pool: the best of the 30 highest-entropy
    openings plus SALET, evaluated exactly (an upper bound on the true optimum;
    the same restricted search finds SALET for the full list)."""
    pool_idx = [core.answers().index(w) for w in pool]
    cands = [w for w, _ in datagen.opening_ranking(pool_idx)[:n_candidates]]
    if "salet" not in cands:
        cands.append("salet")
    solver = teacher.Solver(answer_pool=pool)
    res = solver.query_many(cands)
    solver.close()
    scores = {w: r[0] for w, r in zip(cands, res) if r[0] > 0}
    best = min(scores.values())
    return sorted(w for w, v in scores.items() if v == best), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--settings", nargs="+", default=["closed", "heldout"])
    ap.add_argument("--parts", type=int, default=1,
                    help="split each opening's answers into this many shards (shorter jobs)")
    ap.add_argument("--cache-gb", type=float, default=1.0)
    ap.add_argument("--max-jobs", type=int, default=None, help="stop after this many unfinished jobs")
    args = ap.parse_args()
    global CACHE_GB
    CACHE_GB = args.cache_gb

    def split(answers, i):
        return answers if args.parts == 1 else answers[i::args.parts]
    parts = [None] if args.parts == 1 else list(range(args.parts))
    core.full_feedback_matrix()
    splits = json.load(open(os.path.join(core.ROOT, "data", "splits.json")))
    op = splits["openings"]
    A = list(core.answers())
    jobs = []
    if "closed" in args.settings:
        os.makedirs(os.path.join(OUT, "closed"), exist_ok=True)
        for i, o in enumerate(["salet"] + op["train"]):
            for pt in parts:
                jobs.append(("closed", "train", o, split(A, pt or 0), None, ["salet"], 1000 + i + 100000 * (pt or 0), pt))
        for o in op["val"] + op["test"]:
            for pt in parts:
                jobs.append(("closed", "eval", o, split(A, pt or 0), None, None, 0, pt))
    if "heldout" in args.settings:
        d = os.path.join(OUT, "heldout")
        os.makedirs(d, exist_ok=True)
        train = splits["heldout"]["train"]
        meta_path = os.path.join(d, "teacher_opening.json")
        if os.path.exists(meta_path):
            meta = json.load(open(meta_path))
        else:
            best, scores = best_opening_for_pool(train)
            meta = {"optimal_openings": best, "scores": scores, "n_answers": len(train)}
            json.dump(meta, open(meta_path, "w"), indent=1)
        print("held-out teacher opening:", meta["optimal_openings"],
              "avg %.4f" % (meta["scores"][meta["optimal_openings"][0]] / len(train)), flush=True)
        ops = list(dict.fromkeys([meta["optimal_openings"][0], "salet"] + op["train"]))
        for i, o in enumerate(ops):
            for pt in parts:
                jobs.append(("heldout", "train", o, split(train, pt or 0), train, meta["optimal_openings"],
                             2000 + i + 100000 * (pt or 0), pt))
    # Longest jobs first; drop finished shards.
    jobs.sort(key=lambda j: (j[1] != "train", -len(j[3])))
    def done(j):
        tag = j[2] if j[7] is None else f"{j[2]}_p{j[7]}"
        return os.path.exists(os.path.join(OUT, j[0], f"{j[1]}_{tag}.jsonl.gz"))
    jobs = [j for j in jobs if not done(j)]
    if args.max_jobs:
        jobs = jobs[: args.max_jobs]
    print(f"{len(jobs)} jobs to run", flush=True)
    with mp.Pool(args.workers) as p:
        for msg in p.imap_unordered(run_job, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
