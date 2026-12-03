"""Score recorded games with the exact solver (run where the solver is built).

For every decision a player made after any forced opening, with s the state
before the guess and C the answers still possible (full 2,315-word list):
  optimal        Q(s, g) == V(s)
  consistent     g is in C (it could still be the answer)
  excess         (Q(s, g) - V(s)) / |C|: extra expected guesses this choice costs
  rule error     not optimal and not consistent
  strategy error not optimal but consistent
  uninformative  not consistent and its feedback is identical for every word in C
First-turn decisions (choosing an opening) use Selby's proven first-word values,
or his n=100 upper bounds for words without a proof (flagged approx_open).

Usage:
  python scripts/score_games.py runs/<run>/games_test.json [more files ...]
Writes <file>.scored.json next to each input (skips files already scored).
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, teacher  # noqa: E402

V_EMPTY = 7920


def load_first_word_values():
    vals, approx = {}, {}
    for fn, is_approx in (("normal.n100", True), ("normal.some3593.proven", False)):
        for line in open(os.path.join(core.SELBY_DIR, fn)):
            w, v = line.split()[:2]
            vals[w], approx[w] = int(v), is_approx
    return vals, approx


def decisions(game, forced: int):
    """Yield (turn, history_before, guess) for the player's own guesses."""
    ans, gs = game["answer"], game["guesses"]
    hist = []
    for t, g in enumerate(gs):
        if t >= forced:
            yield t + 1, tuple(hist), g
        hist.append((g, core.feedback(g, ans)))


def score_file(path, solvers):
    out_path = path.replace(".json", ".scored.json")
    if os.path.exists(out_path):
        print("skip", out_path)
        return out_path
    games = json.load(open(path))
    first_vals, first_approx = load_first_word_values()
    M = core.full_feedback_matrix()
    gi = core.guess_index()
    # Collect decisions, grouped by opening (first guess) for solver locality.
    rows, groups = [], defaultdict(list)
    for key, game in games.items():
        forced = 1 if "|" in key else 0          # closed-world keys are "opening|answer"
        for turn, hist, g in decisions(game, forced):
            r = {"key": key, "answer": game["answer"], "turn": turn, "guess": g, "history": hist}
            rows.append(r)
            if hist:
                groups[hist[0][0]].append(r)
    # Solver values.
    import time
    t0 = time.time()
    for gi_, (opening, rs) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
        if opening not in solvers:
            if len(solvers) >= 8:                # keep memory bounded
                for k in list(solvers)[:-4]:
                    solvers.pop(k).close()
            solvers[opening] = teacher.Solver()
        s = solvers[opening]
        if gi_ % 20 == 0:
            print(f"  group {gi_}/{len(groups)} ({opening}, {len(rs)} decisions) t={time.time() - t0:.0f}s", flush=True)
        qv = [core.history_to_query(r["history"]) for r in rs]
        qq = [core.history_to_query(r["history"], r["guess"]) for r in rs]
        vals = s.query_many(qv + qq)
        for i, r in enumerate(rs):
            r["V"], r["Q"] = vals[i][0], vals[len(rs) + i][0]
            r["n"] = vals[i][2]
    for r in rows:
        cand = core.consistent_answers(r["history"])
        r["n"] = len(cand)
        if not r["history"]:
            r["V"] = V_EMPTY
            r["Q"] = first_vals.get(r["guess"], -1)
            r["approx_open"] = first_approx.get(r["guess"], True)
        ok = r["V"] >= 0 and r["Q"] >= 0
        r["scored"] = ok
        cand_words = {core.answers()[i] for i in cand}
        r["consistent"] = r["guess"] in cand_words
        pats = M[gi[r["guess"]], cand]
        r["uninformative"] = (not r["consistent"]) and len(set(pats.tolist())) == 1
        if ok:
            r["optimal"] = r["Q"] == r["V"]
            r["excess"] = (r["Q"] - r["V"]) / r["n"] if r["Q"] < teacher.INFINITY // 2 else None
            from wordle.metrics import categorize
            r["category"], r["subtype"] = categorize(r)
        r["history"] = [list(x) for x in r["history"]]
    json.dump(rows, open(out_path, "w"))
    n_ok = sum(r["scored"] for r in rows)
    print(f"scored {path}: {len(rows)} decisions ({len(rows) - n_ok} unscored)", flush=True)
    return out_path


def main():
    core.full_feedback_matrix()
    solvers = {}
    for p in sys.argv[1:]:
        score_file(p, solvers)
    for s in solvers.values():
        s.close()


if __name__ == "__main__":
    main()
