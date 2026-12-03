"""Exploratory analysis (proposal, Section 3, 'Planned exploratory analysis').

Writes results/figures/eda_*.pdf/.png and results/eda_stats.json:
  (a) letter frequency by position over the 2,315 answers
  (b) neighbourhood sizes: for each answer, the largest group of answers that
      differ from it in a single position (e.g. _ATCH -> batch, catch, ...)
  (c) share of answers with a repeated letter
  (d) guess-count distributions: optimal solver, entropy heuristic, humans (MCM)
"""
import json
import os
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wordle import core, human, play  # noqa: E402

FIG = os.path.join(core.ROOT, "results", "figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]        # categorical slots 1-3 (validated all-pairs)
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def neighbourhoods(words):
    groups = defaultdict(list)
    for w in words:
        for j in range(5):
            groups[w[:j] + "_" + w[j + 1:]].append(w)
    best = {w: max(len(groups[w[:j] + "_" + w[j + 1:]]) for j in range(5)) for w in words}
    biggest = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:8]
    return best, biggest


def main():
    A = list(core.answers())
    stats = {}

    # (a) letter frequency by position
    arr = core.words_to_array(A)
    F = np.zeros((26, 5), dtype=int)
    for j in range(5):
        F[:, j] = np.bincount(arr[:, j], minlength=26)
    order = np.argsort(-F.sum(1))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    fig, ax = plt.subplots(figsize=(3.2, 5.2))
    im = ax.imshow(F[order], cmap=cmap, aspect="auto")
    ax.set_yticks(range(26), [chr(97 + i).upper() for i in order])
    ax.set_xticks(range(5), [f"{j + 1}" for j in range(5)])
    ax.set_xlabel("Position in word")
    ax.set_title("Answers with each letter at each position", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    save(fig, "eda_letter_position")
    stats["top_letter_position"] = sorted(
        [(chr(97 + i).upper(), j + 1, int(F[i, j])) for i in range(26) for j in range(5)],
        key=lambda x: -x[2])[:8]

    # (b) neighbourhood sizes
    best, biggest = neighbourhoods(A)
    sizes = Counter(best.values())
    stats["neighbourhood_size_counts"] = dict(sorted(sizes.items()))
    stats["share_neighbourhood_ge4"] = sum(v for k, v in sizes.items() if k >= 4) / len(A)
    stats["share_neighbourhood_1"] = sizes[1] / len(A)
    stats["largest_neighbourhoods"] = [(p, ws) for p, ws in biggest]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    xs = sorted(sizes)
    ax.bar(xs, [sizes[x] for x in xs], color=SERIES[0], width=0.7, zorder=2)
    ax.set_xticks(xs)
    ax.set_xlabel("Size of the largest one-letter neighbourhood")
    ax.set_ylabel("Answers")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_title("Most answers share four letters with at least one other answer", loc="left")
    save(fig, "eda_neighbourhoods")

    # (c) repeated letters
    rep = [w for w in A if len(set(w)) < 5]
    stats["share_repeated_letter"] = len(rep) / len(A)
    stats["n_repeated_letter"] = len(rep)

    # (d) guess-count distributions
    opt_counts = json.load(open(os.path.join(core.ROOT, "data", "splits.json")))["optimal_guess_counts_salet"]
    opt = np.array([sum(1 for v in opt_counts.values() if v == k) for k in range(1, 8)]) / len(A)
    ent_games = play.play_games(play.EntropyHeuristic(opening="soare"), A)
    ent_summ = play.summarize(ent_games)
    ent = np.array([ent_summ["distribution"][k] for k in range(1, 7)] + [ent_summ["distribution"]["X"]]) / len(A)
    df, notes = human.load_mcm()
    hum, hum_mean, hum_days = human.human_distribution(df)
    stats.update({
        "optimal_mean": float(np.dot(opt, np.arange(1, 8))),
        "entropy_mean": ent_summ["mean_guesses_fail7"], "entropy_win_rate": ent_summ["win_rate"],
        "human_mean_fail7": hum_mean, "human_days": hum_days,
        "human_fail_rate": float(hum[6]), "mcm_cleaning_notes": notes,
        "distributions": {"optimal": opt.tolist(), "entropy": ent.tolist(), "human": hum.tolist()},
    })
    labels = ["1", "2", "3", "4", "5", "6", "X"]
    x = np.arange(7)
    w = 0.26
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for i, (name, d) in enumerate([("Optimal solver", opt), ("Entropy heuristic", ent),
                                    ("Humans (MCM, reported)", hum)]):
        ax.bar(x + (i - 1) * (w + 0.02), d * 100, width=w, color=SERIES[i], label=name, zorder=2)
    ax.set_xticks(x, labels)
    ax.set_xlabel("Guesses needed (X = not solved in six)")
    ax.set_ylabel("Games (%)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("The solver finishes in 3-4 guesses; humans spread over 3-5", loc="left")
    save(fig, "eda_guess_distributions")

    os.makedirs(os.path.join(core.ROOT, "results"), exist_ok=True)
    json.dump(stats, open(os.path.join(core.ROOT, "results", "eda_stats.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("largest_neighbourhoods",)}, indent=1))


if __name__ == "__main__":
    main()
