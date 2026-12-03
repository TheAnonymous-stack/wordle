"""Load and clean the 2023 MCM Problem C human data (COMAP)."""
import os

import numpy as np
import pandas as pd

from wordle import core

RAW = os.path.join(core.ROOT, "data", "raw", "2023_Problem_C_Data_Wordle.xlsx")
COLS = ["date", "contest", "word", "n_reported", "n_hard", "p1", "p2", "p3", "p4", "p5", "p6", "pX"]
FIXES = {"naïve": "naive", "clen": "clean"}


def load_mcm(path=RAW):
    """Return (clean dataframe, list of cleaning notes).

    Cleaning: strip and lower-case words; fix two misspelt answers; drop days whose
    seven percentages do not sum to 100 +/- 5 (rounding); flag (but keep) a
    reported-results count that is ~10x smaller than its neighbours, since only
    the percentages are used."""
    df = pd.read_excel(path, header=None, skiprows=2).iloc[:, 1:13]
    df.columns = COLS
    notes = []
    df["word"] = df["word"].astype(str).str.strip().str.lower()
    for bad, good in FIXES.items():
        if (df.word == bad).any():
            notes.append(f"fixed word {bad!r} -> {good!r}")
            df.loc[df.word == bad, "word"] = good
    pct = df[["p1", "p2", "p3", "p4", "p5", "p6", "pX"]].sum(axis=1)
    bad = df[(pct < 95) | (pct > 105)]
    for _, r in bad.iterrows():
        notes.append(f"dropped contest {r.contest} ({r.word}): percentages sum to {pct[_]}")
    df = df.drop(bad.index)
    med = df["n_reported"].rolling(7, center=True, min_periods=1).median()
    odd = df[df["n_reported"] < 0.3 * med]
    for _, r in odd.iterrows():
        notes.append(f"flagged contest {r.contest} ({r.word}): {r.n_reported} reported results "
                     f"(neighbours ~{int(med[_])}); kept, since only percentages are used")
    answers = set(core.answers())
    missing = df[~df.word.isin(answers)]
    for _, r in missing.iterrows():
        notes.append(f"contest {r.contest} ({r.word}) not in the original answer list")
    df["in_answer_list"] = df.word.isin(answers)
    df["hard_share"] = df["n_hard"] / df["n_reported"]
    return df.sort_values("contest").reset_index(drop=True), notes


def human_distribution(df, words=None):
    """Mean of daily percentages over the given words (all days by default).
    Returns (distribution over 1..6, X as fractions, mean guesses counting X as 7)."""
    d = df if words is None else df[df.word.isin(set(words))]
    p = d[["p1", "p2", "p3", "p4", "p5", "p6", "pX"]].to_numpy(float)
    p = p / p.sum(1, keepdims=True)
    dist = p.mean(0)
    mean = float((p @ np.arange(1, 8)).mean())
    return dist, mean, len(d)
