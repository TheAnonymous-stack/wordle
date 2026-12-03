"""Play complete games with any policy, in batches.

A policy is a function: list of histories -> list of guesses (one per history).
Games are recorded as lists of guesses; a game is lost if the answer is not
found within six guesses.
"""
from __future__ import annotations

import random

import numpy as np

from wordle import core


def play_games(policy, answers: list[str], prefix_fn=None, max_turns: int = 6,
               batch_size: int = 4096):
    """Returns {answer_or_key: {"guesses": [...], "won": bool}} for (key, answer) pairs.

    answers may be a list of answers, or a list of (key, answer) pairs when the
    same answer is played several times (e.g. once per forced opening).
    prefix_fn(key) -> forced first guesses (default none).
    """
    items = [(a, a) if isinstance(a, str) else a for a in answers]
    hist = {}
    done = {}
    for key, ans in items:
        h = []
        for g in (prefix_fn(key) if prefix_fn else []):
            h.append((g, core.feedback(g, ans)))
        hist[key] = (ans, h)
        if h and h[-1][1] == "GGGGG":
            done[key] = {"answer": ans, "guesses": [g for g, _ in h], "won": True}
    active = [k for k in hist if k not in done]
    while active:
        nxt = []
        for s in range(0, len(active), batch_size):
            keys = active[s:s + batch_size]
            gs = policy([hist[k][1] for k in keys])
            for k, g in zip(keys, gs):
                ans, h = hist[k]
                h = h + [(g, core.feedback(g, ans))]
                hist[k] = (ans, h)
                if h[-1][1] == "GGGGG":
                    done[k] = {"answer": ans, "guesses": [x for x, _ in h], "won": True}
                elif len(h) >= max_turns:
                    done[k] = {"answer": ans, "guesses": [x for x, _ in h], "won": False}
                else:
                    nxt.append(k)
        active = nxt
    return done


def summarize(games: dict, fail_value: int = 7) -> dict:
    n = len(games)
    wins = [g for g in games.values() if g["won"]]
    counts = [len(g["guesses"]) if g["won"] else fail_value for g in games.values()]
    dist = {i: 0 for i in range(1, 7)}
    dist["X"] = 0
    for g in games.values():
        dist[len(g["guesses"]) if g["won"] else "X"] += 1
    return {
        "games": n,
        "win_rate": len(wins) / n,
        "mean_guesses_wins": float(np.mean([len(g["guesses"]) for g in wins])) if wins else float("nan"),
        "mean_guesses_fail7": float(np.mean(counts)),
        "distribution": dist,
    }


# ------------------------------------------------------------- baselines --
class RandomConsistent:
    """Uniformly random word among the answers still consistent with the feedback."""

    def __init__(self, seed=0, answer_pool_idx=None):
        self.rng = random.Random(seed)
        self.pool = answer_pool_idx

    def __call__(self, histories):
        out = []
        for h in histories:
            cand = core.consistent_answers(h, self.pool)
            out.append(core.answers()[self.rng.choice(list(cand))])
        return out


class LetterFrequency:
    """Among the answers still consistent with the feedback, guess the one whose
    letters are most common in those answers: score = sum over positions of the
    positional letter frequency + sum over distinct letters of the overall letter
    frequency (ties broken alphabetically)."""

    def __init__(self, answer_pool_idx=None):
        self.pool = answer_pool_idx

    def __call__(self, histories):
        A = core.answers()
        out = []
        for h in histories:
            cand = core.consistent_answers(h, self.pool)
            words = [A[i] for i in cand]
            arr = core.words_to_array(words).astype(np.int64)
            pos = np.zeros((5, 26))
            for j in range(5):
                pos[j] = np.bincount(arr[:, j], minlength=26)
            anyl = np.zeros(26)
            for w in words:
                for c in set(w):
                    anyl[ord(c) - 97] += 1
            best, bw = -1, None
            for w, row in zip(words, arr):
                s = sum(pos[j, row[j]] for j in range(5)) + sum(anyl[ord(c) - 97] for c in set(w))
                if s > best:
                    best, bw = s, w
            out.append(bw)
        return out


class EntropyHeuristic:
    """Equation 1: the accepted guess with maximal entropy over the answers still
    possible; ties broken in favour of guesses that could still be the answer,
    then alphabetically. With one candidate left, guess it."""

    def __init__(self, answer_pool_idx=None, opening="soare"):
        self.pool = answer_pool_idx
        self.opening = opening
        self.cache = {}

    def __call__(self, histories):
        from wordle.teacher import shortlist
        out = []
        for h in histories:
            key = tuple(h)
            if key not in self.cache:
                if not h and self.opening:
                    self.cache[key] = self.opening
                else:
                    cand = core.consistent_answers(h, self.pool)
                    if len(cand) <= 2:
                        self.cache[key] = core.answers()[cand[0]]
                    else:
                        self.cache[key] = shortlist(cand, 1)[0]
            out.append(self.cache[key])
        return out


class TeacherPolicy:
    """The optimal solver: plays the solver's own best guess."""

    def __init__(self, solver, opening="salet", answer_pool_idx=None):
        from wordle.teacher import label_states
        self.solver, self.opening, self.pool = solver, opening, answer_pool_idx
        self._label = label_states
        self.cache = {}

    def __call__(self, histories):
        need = [tuple(h) for h in dict.fromkeys(tuple(h) for h in histories)
                if tuple(h) not in self.cache and h]
        if need:
            for lab in self._label(self.solver, need, k=0, answer_pool_idx=self.pool):
                self.cache[lab.history] = lab.best
        return [self.opening if not h else self.cache[tuple(h)] for h in histories]
