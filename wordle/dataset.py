"""Load generated shards into tensors for training."""
from __future__ import annotations

import glob
import gzip
import json
import os

import numpy as np

from wordle import core

GEN = os.path.join(core.ROOT, "data", "generated")
MAX_O = 6   # solver's guess + 5 shortlisted guesses


def encode_history(hist):
    """history -> (letters (5,5), colors (5,5), n_turns); unused turns are zero."""
    L = np.zeros((5, 5), dtype=np.int8)
    C = np.zeros((5, 5), dtype=np.int8)
    for t, (g, p) in enumerate(hist):
        L[t] = [ord(ch) - 97 for ch in g]
        C[t] = ["BYG".index(ch) for ch in p]
    return L, C, len(hist)


def read_shard(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def load_states(setting: str, kind: str = "train", openings=None, keep_keys=False):
    """Return dict of numpy arrays for all states in matching shards."""
    gi = core.guess_index()
    files = sorted(glob.glob(os.path.join(GEN, setting, f"{kind}_*.jsonl.gz")))
    if openings is not None:
        files = [f for f in files
                 if os.path.basename(f)[len(kind) + 1:-9].split("_p")[0] in set(openings)]
    letters, colors, nt, targets, src, shard, keys = [], [], [], [], [], [], []
    seen = set()   # shards split by answer can repeat early states: keep each once
    for f in files:
        name = os.path.basename(f)[len(kind) + 1:-9]
        for r in read_shard(f):
            if len(r["h"]) > 5 or not r["O"]:
                continue
            key = tuple(tuple(x) for x in r["h"])
            if key in seen:
                continue
            seen.add(key)
            keys.append(key)
            L, C, n = encode_history(r["h"])
            letters.append(L); colors.append(C); nt.append(n)
            o = [gi[w] for w in r["O"]][:MAX_O]
            targets.append(o + [-1] * (MAX_O - len(o)))
            src.append(r["src"] == "perturbed")
            shard.append(name)
    return {
        "letters": np.stack(letters), "colors": np.stack(colors),
        "n_turns": np.array(nt, dtype=np.int64), "targets": np.array(targets, dtype=np.int64),
        "perturbed": np.array(src), "shard": np.array(shard),
        **({"keys": keys} if keep_keys else {}),
    }


TEACHER_OPENING = {"closed": "salet", "heldout": "slate"}


def visit_counts(setting: str) -> dict:
    """How many game decisions are made in each state across all training games.

    Teacher games count every state after their (forced) opening, plus the empty
    history for games that start with the teacher's own optimal opening. Perturbed
    games count every state after the random guess (the teacher's continuation is
    rebuilt from the stored labels, which is deterministic). Training on states in
    proportion to these counts is ordinary imitation of whole games; uniform
    sampling over distinct states would give the opening decision a single example.
    """
    import collections
    d = os.path.join(GEN, setting)
    best = {}
    for f in glob.glob(os.path.join(d, "train_*.jsonl.gz")):
        for r in read_shard(f):
            best[tuple(tuple(x) for x in r["h"])] = r["best"]
    visits = collections.Counter()
    for f in glob.glob(os.path.join(d, "games_train_*.json")):
        op = os.path.basename(f)[len("games_train_"):-len(".json")]
        for a, seq in json.load(open(f)).items():
            if not seq:
                continue
            h = []
            for t, w in enumerate(seq):
                if t > 0 or op == TEACHER_OPENING[setting]:
                    visits[tuple(h)] += 1
                h = h + [(w, core.feedback(w, a))]
    for f in glob.glob(os.path.join(d, "perturb_prefixes_*.json")):
        for a, p in json.load(open(f)).items():
            h = [(w, core.feedback(w, a)) for w in p]
            while h[-1][1] != "GGGGG" and len(h) < 6 and tuple(h) in best:
                visits[tuple(h)] += 1
                w = best[tuple(h)]
                h = h + [(w, core.feedback(w, a))]
    return visits


def save_npz(setting: str, out_path: str):
    d = load_states(setting, "train", keep_keys=True)
    visits = visit_counts(setting)
    d["visits"] = np.array([max(1, visits.get(k, 0)) for k in d.pop("keys")], dtype=np.int32)
    np.savez_compressed(out_path, **{k: v for k, v in d.items() if k != "shard"})
    return {k: v.shape for k, v in d.items()}
