"""
Generate teacher games and labelled training states.

A game is played by the teacher for one answer: start from a forced prefix
(e.g. an opening word), then repeatedly play the solver's own best guess until
the answer is found. Every state reached after the prefix becomes a training
example, labelled with its optimal set O_s.

Perturbed games replace the teacher's guess at one later turn with a uniformly
random accepted word, then let the teacher continue (noise injection, DART).
The state before the random guess keeps its correct label. The random guess
only ever appears in the input history, never as a target.
"""
from __future__ import annotations

import random
from collections import defaultdict

from wordle import core
from wordle.teacher import INFINITY, Label, Solver, label_states


def opening_ranking(answer_pool_idx=None) -> list[tuple[str, float]]:
    """
    All accepted guesses ranked by first-turn entropy
    """
    import numpy as np
    idx = np.arange(len(core.answers())) if answer_pool_idx is None else np.asarray(answer_pool_idx)
    h = core.entropies(idx)
    order = np.argsort(-h, kind="stable")
    G = core.guesses()
    return [(G[i], float(h[i])) for i in order]


def play_teacher_games(solver: Solver, answers: list[str], prefix_fn, k: int = 5,
                       answer_pool_idx=None, max_turns: int = 6):
    """
    Play one teacher game per answer.
    prefix_fn(answer) -> list of forced guesses (e.g. [opening]).
    The teacher plays every later turn. 
    Returns (labels_by_state, games) where games maps answer -> list of guesses. 
    States are labelled once, in batches per turn.
    """
    labels: dict[tuple, Label] = {}
    games = {}
    active = {}
    for a in answers:
        hist = []
        for g in prefix_fn(a):
            hist.append((g, core.feedback(g, a)))
        if hist and hist[-1][1] == "GGGGG":
            games[a] = [g for g, _ in hist]
            continue
        active[a] = hist
    while active:
        need = sorted({tuple(h) for h in active.values()} - labels.keys(), key=len)
        if need:
            for lab in label_states(solver, need, k=k, answer_pool_idx=answer_pool_idx):
                labels[lab.history] = lab
        nxt = {}
        for a, hist in active.items():
            lab = labels[tuple(hist)]
            if not lab.optimal or lab.value >= INFINITY // 2 or len(hist) >= max_turns:
                games[a] = None                      # cannot finish within the limit
                continue
            g = lab.best
            hist = hist + [(g, core.feedback(g, a))]
            if hist[-1][1] == "GGGGG":
                games[a] = [x for x, _ in hist]
            else:
                nxt[a] = hist
        active = nxt
    return labels, games


def perturbed_prefixes(games: dict, rng: random.Random, turns=(2, 3), n_per_game: int = 1):
    """
    For teacher games, build prefixes that copy the teacher's first t-1 guesses
    and then play one random accepted word at turn t.
    """
    G = core.guesses()
    out = defaultdict(list)
    for a, seq in games.items():
        if seq is None:
            continue
        options = [t for t in turns if t <= len(seq) - 1]   # game still running at turn t
        for _ in range(n_per_game if options else 0):
            t = rng.choice(options)
            out[a].append(seq[: t - 1] + [rng.choice(G)])
    return out
