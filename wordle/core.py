"""Core Wordle logic: word lists, feedback, consistency, entropy.

Feedback patterns are represented two ways:
  * as a string over {B, Y, G} (gray, yellow, green), e.g. "BYBBG", which is
    also the syntax used by Selby's solver;
  * as an integer code in [0, 243): sum(c_i * 3**i), with B=0, Y=1, G=2 and
    i the letter position (0-based). ALL_GREEN = 242.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELBY_DIR = os.path.join(ROOT, "third_party", "selby")
WORDLIST_DIR = os.path.join(ROOT, "data", "wordlists")          # copies of Selby's original lists
ANSWERS_FILE = os.path.join(WORDLIST_DIR, "answers_2315.txt")      # 2,315 answers
GUESSES_FILE = os.path.join(WORDLIST_DIR, "guesses_12972.txt")     # 12,972 accepted guesses
OPTIMAL_TREE_FILE = os.path.join(WORDLIST_DIR, "salet_optimal_tree.txt")  # Selby's optimal SALET tree

COLORS = "BYG"
ALL_GREEN = 242
POW3 = np.array([1, 3, 9, 27, 81], dtype=np.int64)


def load_words(path: str) -> list[str]:
    with open(path) as f:
        words = [w.strip().lower() for w in f if w.strip()]
    assert all(len(w) == 5 and w.isalpha() for w in words), path
    return words


@lru_cache(maxsize=None)
def answers() -> tuple[str, ...]:
    return tuple(load_words(ANSWERS_FILE))


@lru_cache(maxsize=None)
def guesses() -> tuple[str, ...]:
    return tuple(load_words(GUESSES_FILE))


@lru_cache(maxsize=None)
def guess_index() -> dict[str, int]:
    return {w: i for i, w in enumerate(guesses())}


# ---------------------------------------------------------------- feedback --
def feedback(guess: str, answer: str) -> str:
    """Reference implementation of Wordle's coloring rule (one pair at a time).

    Greens are assigned first; remaining copies of a letter are then colored
    yellow from left to right while the answer still has unused copies of that
    letter; any further copies are gray.
    """
    out = ["B"] * 5
    unused: dict[str, int] = {}
    for i in range(5):
        if guess[i] == answer[i]:
            out[i] = "G"
        else:
            unused[answer[i]] = unused.get(answer[i], 0) + 1
    for i in range(5):
        if out[i] == "G":
            continue
        c = guess[i]
        if unused.get(c, 0) > 0:
            out[i] = "Y"
            unused[c] -= 1
    return "".join(out)


def pattern_to_code(p: str) -> int:
    return sum(COLORS.index(ch) * 3**i for i, ch in enumerate(p))


def code_to_pattern(code: int) -> str:
    out = []
    for _ in range(5):
        out.append(COLORS[code % 3])
        code //= 3
    return "".join(out)


def words_to_array(words) -> np.ndarray:
    return np.array([[ord(ch) - 97 for ch in w] for w in words], dtype=np.int8)


def feedback_matrix(guess_words, answer_words, chunk: int = 512) -> np.ndarray:
    """Vectorised feedback codes: result[i, j] = code(feedback(guess_i, answer_j))."""
    G = words_to_array(guess_words)          # (nG, 5)
    A = words_to_array(answer_words)         # (nA, 5)
    nG, nA = len(G), len(A)
    out = np.empty((nG, nA), dtype=np.uint8)
    for s in range(0, nG, chunk):
        g = G[s:s + chunk][:, None, :]       # (c, 1, 5)
        a = A[None, :, :]                    # (1, nA, 5)
        green = g == a                       # (c, nA, 5)
        code = np.where(green, 2, 0).astype(np.int64)
        # For each guess position i: copies of letter g_i in non-green answer
        # positions, minus non-green earlier guess positions with the same letter.
        a_nongreen = np.where(green, -1, a)                                  # mask greens
        avail = (a_nongreen[:, :, None, :] == g[:, :, :, None]).sum(-1)       # (c, nA, 5)
        same = g[:, 0, :, None] == g[:, 0, None, :]                           # (c, 5, 5) [i, k]
        earlier = np.tril(np.ones((5, 5), dtype=bool), k=-1)                  # k < i
        prior = (same & earlier)[:, None, :, :] & ~green[:, :, None, :]       # (c, nA, 5, 5)
        prior = prior.sum(-1)                                                 # (c, nA, 5)
        yellow = (~green) & (avail > prior)
        code = np.where(yellow, 1, code)
        out[s:s + chunk] = (code * POW3).sum(-1).astype(np.uint8)
    return out


@lru_cache(maxsize=None)
def full_feedback_matrix() -> np.ndarray:
    """(12,972 x 2,315) feedback codes for every accepted guess against every answer.
    Cached on disk because it takes ~20 s to compute."""
    cache = os.path.join(ROOT, "data", "cache", "feedback_guess_x_answer.npy")
    if os.path.exists(cache):
        return np.load(cache)
    M = feedback_matrix(guesses(), answers())
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, M)
    return M


# ------------------------------------------------------------- game state --
def consistent_answers(history, answer_pool_idx=None) -> np.ndarray:
    """Indices (into answers()) of answers consistent with a history of
    (guess, pattern) pairs, optionally restricted to a pool of answer indices."""
    M = full_feedback_matrix()
    gi = guess_index()
    idx = np.arange(len(answers())) if answer_pool_idx is None else np.asarray(answer_pool_idx)
    for g, p in history:
        code = pattern_to_code(p) if isinstance(p, str) else p
        idx = idx[M[gi[g], idx] == code]
    return idx


def entropies(cand_idx) -> np.ndarray:
    """Entropy H(g) (bits) of the feedback distribution, for every accepted guess,
    when the answer is uniform over the candidate answers cand_idx."""
    M = full_feedback_matrix()[:, cand_idx]                    # (nG, nC)
    n = M.shape[1]
    flat = (np.arange(M.shape[0], dtype=np.int64)[:, None] * 243 + M).ravel()
    counts = np.bincount(flat, minlength=M.shape[0] * 243).reshape(M.shape[0], 243)
    p = counts / n
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(np.where(p > 0, p * np.log2(p), 0.0)).sum(1)
    return h


def history_to_query(history, next_guess: str | None = None) -> str:
    """Selby-solver query string, e.g. 'salet.BBYBG.courd'."""
    parts = []
    for g, p in history:
        parts += [g, p if isinstance(p, str) else code_to_pattern(p)]
    if next_guess is not None:
        parts.append(next_guess)
    return ".".join(parts)
