"""Teacher: exact optimal values from Selby's solver, plus optimal-guess sets.

A state is a game history: a tuple of (guess, pattern) pairs. For a state s and
a guess g, the solver gives
    V(s)    = sum over the answers still possible of the number of guesses still
              needed under optimal play (counting the next guess),
    Q(s, g) = the same sum if g is played next and play is optimal afterwards.
Expected remaining guesses = V(s) / n, with n the number of answers still possible.

The optimal set O_s (the training target) is the solver's own best guess plus
every one of the K highest-entropy guesses with Q(s, g) == V(s).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field

import numpy as np

from wordle import core

INFINITY = 1_000_000_000
SOLVER_BIN = os.path.join(core.SELBY_DIR, "wordle_query")


class Solver:
    """A long-running wordle_query process. Answers are cached per query string."""

    """
    Known issue: when one process answers states from many unrelated parts of the
    game (e.g. different openings), Selby's search cache can trip an internal
    assertion. We therefore use one process per opening group, and if the
    process dies we restart it and resend the unanswered queries. A query that
    crashes a fresh process twice is recorded as failed (score -1).
    """

    def __init__(self, answer_pool: list[str] | None = None, max_guesses: int = 6,
                 cache_gb: float = 1.0):
        self.answer_pool = sorted(answer_pool) if answer_pool is not None else list(core.answers())
        self._tmpdir = tempfile.mkdtemp(prefix="wordle_solver_")
        self.hidden_file = os.path.join(self._tmpdir, "hidden")
        with open(self.hidden_file, "w") as f:
            f.write("\n".join(self.answer_pool) + "\n")
        self.cmd = [SOLVER_BIN, "-Q", "-a", core.GUESSES_FILE, "-h", self.hidden_file,
                    "-g", str(max_guesses), "-c", str(cache_gb)]
        self.cache: dict[str, tuple[int, str, int]] = {}
        self.restarts = 0
        self.failed: list[str] = []
        self.lock = threading.Lock()
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                     cwd=self._tmpdir)

    def restart(self):
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass
        self.restarts += 1
        self._start()

    def _run(self, todo: list[str]) -> list[str]:
        """Send queries; return the ones left unanswered if the process died."""
        def writer():
            try:
                for q in todo:
                    self.proc.stdin.write(q + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        t = threading.Thread(target=writer, daemon=True)
        t.start()
        answered = set()
        while len(answered) < len(todo):
            line = self.proc.stdout.readline()
            if not line:
                break
            if not line.startswith("RESULT\t"):
                continue
            _, q, score, best, nh = line.rstrip("\n").split("\t")
            self.cache[q] = (int(score), best, int(nh))
            answered.add(q)
        t.join(timeout=5)
        return [q for q in todo if q not in answered]

    def query_many(self, queries: list[str]) -> list[tuple[int, str, int]]:
        """Return (score, best_word, n_hidden) for each query (solver -w syntax)."""
        todo = [q for q in dict.fromkeys(queries) if q not in self.cache]
        with self.lock:
            strikes: dict[str, int] = {}
            while todo:
                left = self._run(todo)
                if not left:
                    break
                self.restart()
                first = left[0]
                strikes[first] = strikes.get(first, 0) + 1
                if strikes[first] >= 2:          # crashes even in a fresh process
                    self.cache[first] = (-1, "-", -1)
                    self.failed.append(first)
                    left = left[1:]
                todo = left
        return [self.cache[q] for q in queries]

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


@dataclass
class Label:
    history: tuple                      # ((guess, pattern), ...)
    n_candidates: int                   # answers still possible
    value: int                          # V(s), summed over candidates
    optimal: list[str] = field(default_factory=list)   # O_s
    best: str = ""                      # the solver's own choice
    q_values: dict = field(default_factory=dict)       # Q(s, g) for evaluated guesses

    @property
    def expected_remaining(self) -> float:
        return self.value / self.n_candidates


def shortlist(cand_idx, k: int) -> list[str]:
    """K highest-entropy accepted guesses for this candidate set; ties broken in
    favour of guesses that could still be the answer, then alphabetically."""
    G = core.guesses()
    h = core.entropies(cand_idx)
    is_cand = np.zeros(len(G), dtype=bool)
    cand_words = {core.answers()[i] for i in cand_idx}
    for i, w in enumerate(G):
        if w in cand_words:
            is_cand[i] = True
    # Sort by (-entropy rounded, not candidate, word index)
    order = np.lexsort((np.arange(len(G)), ~is_cand, -np.round(h, 9)))
    return [G[i] for i in order[:k]]


def label_states(solver: Solver, histories: list[tuple], k: int = 5,
                 opening_optimal: tuple[str, ...] = ("salet",),
                 answer_pool_idx=None) -> list[Label]:
    """Compute O_s for a batch of states with one solver.

    Shortcuts that need no solver call (exact by construction):
      * empty history: O = opening_optimal (SALET is the unique optimal opening
        for the original lists; Cunanan & Thielscher 2023);
      * 1 candidate: O = {that answer}, V = 1;
      * 2 candidates: O = both, V = 3 (guess one: 1 or 2 guesses).
    """
    labels, pending = [], []
    for hist in histories:
        cand = core.consistent_answers(hist, answer_pool_idx)
        n = len(cand)
        cand_words = [core.answers()[i] for i in cand]
        if n == 0:
            raise ValueError(f"impossible history {hist}")
        if len(hist) == 0:
            labels.append(Label(hist, n, -1, list(opening_optimal), opening_optimal[0]))
        elif n == 1:
            labels.append(Label(hist, 1, 1, cand_words, cand_words[0]))
        elif n == 2:
            labels.append(Label(hist, 2, 3, sorted(cand_words), sorted(cand_words)[0]))
        else:
            lab = Label(hist, n, -1)
            labels.append(lab)
            pending.append((lab, cand))
    # Round 1: best guess and V(s) for every pending state.
    qs = [core.history_to_query(lab.history) for lab, _ in pending]
    for (lab, _), (score, best, nh) in zip(pending, solver.query_many(qs)):
        if score < 0:                       # solver failure: leave unlabelled
            continue
        assert nh == lab.n_candidates, (lab.history, nh, lab.n_candidates)
        lab.value, lab.best = score, best
        lab.q_values[best] = score
    # Round 2: Q(s, g) for the K highest-entropy guesses.
    ok = [(lab, cand) for lab, cand in pending if 0 <= lab.value < INFINITY // 2]
    q_jobs = []
    for lab, cand in ok:
        for g in shortlist(cand, k):
            if g not in lab.q_values:
                q_jobs.append((lab, g, core.history_to_query(lab.history, g)))
    for (lab, g, _), (score, _, _) in zip(q_jobs, solver.query_many([q for *_, q in q_jobs])):
        if score >= 0:
            lab.q_values[g] = score
    for lab, _ in ok:
        lab.optimal = sorted(g for g, v in lab.q_values.items() if v == lab.value)
        assert lab.best in lab.optimal
    return labels


def is_usable(lab: Label) -> bool:
    """A label can be trained on if the solver answered and the game can still be
    won within six guesses under optimal play."""
    return bool(lab.optimal) and (lab.value == -1 or lab.value < INFINITY // 2)
