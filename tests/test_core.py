"""Tests for the Wordle simulator. Run: python -m pytest tests -q"""
import os
import random

import numpy as np

from wordle import core

ROOT = core.ROOT


def test_word_lists():
    A, G = core.answers(), core.guesses()
    assert len(A) == 2315 and len(G) == 12972
    assert set(A) <= set(G)
    assert len(set(G)) == len(G)


def test_feedback_hand_cases():
    # Examples discussed in the proposal and in planning.
    assert core.feedback("event", "chest") == "BBGBG"   # second E green, first E gray
    assert core.feedback("keeps", "abbey") == "BYBBB"   # only one E can be colored
    assert core.feedback("keeps", "ebbey") == "BYYBB"   # two E's in answer: both yellow
    assert core.feedback("salet", "salet") == "GGGGG"
    assert core.feedback("speed", "abide") == "BBYBY"
    assert core.feedback("geese", "eerie") == "BGYBG"
    assert core.feedback("llama", "hello") == "YYBBB"


def test_pattern_codes_roundtrip():
    for code in range(243):
        assert core.pattern_to_code(core.code_to_pattern(code)) == code
    assert core.pattern_to_code("GGGGG") == core.ALL_GREEN


def test_vectorised_matches_reference():
    rng = random.Random(0)
    G, A = core.guesses(), core.answers()
    gs = rng.sample(G, 300) + ["event", "keeps", "geese", "llama", "salet"]
    As = rng.sample(A, 300) + ["chest", "abbey", "eerie", "hello"]
    M = core.feedback_matrix(gs, As)
    for i, g in enumerate(gs):
        for j, a in enumerate(As):
            assert core.code_to_pattern(int(M[i, j])) == core.feedback(g, a), (g, a)


def test_impossible_patterns():
    # Four greens and one yellow can never occur (5 patterns): 238 reachable.
    M = core.full_feedback_matrix()
    seen = np.unique(M)
    four_g_one_y = [c for c in range(243)
                    if sorted(core.code_to_pattern(c)) == ["G", "G", "G", "G", "Y"]]
    assert len(four_g_one_y) == 5
    assert not set(four_g_one_y) & set(seen.tolist())


def test_feedback_matches_selby_optimal_tree():
    """Every (guess, pattern) on every path of Selby's published optimal tree must
    equal our feedback against that path's final answer."""
    path = core.OPTIMAL_TREE_FILE
    prev, n_games, total = "", 0, 0
    for line in open(path):
        if not line.strip():
            continue
        ind = len(line) - len(line.lstrip(" "))
        full = prev[:ind] + line[ind:].rstrip("\n") if ind else line.rstrip("\n")
        prev = full
        t = full.split()
        words, pats = t[0::2], [x[:5] for x in t[1::2]]
        answer = words[-1]
        assert pats[-1] == "GGGGG"
        for w, p in zip(words, pats):
            assert core.feedback(w, answer) == p, (w, answer, p)
        n_games += 1
        total += len(words)
    assert n_games == 2315 and total == 7920
