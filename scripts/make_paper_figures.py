"""Figures for the final report, drawn at their printed size (NeurIPS text width 5.5 in)
so that the text in them is about the size of the caption text.

  paper_data.pdf     (a) one-letter neighbourhoods of the answers, (b) guess-count
                     distributions of the optimal solver, the entropy heuristic and humans
  paper_gap.pdf      gap to the optimal solver vs core size, both settings
  paper_turns.pdf    decision categories by turn, large Transformer, both settings
Inputs: results/eda_stats.json, results/summary.csv, results/errors_by_turn.csv.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
INK, INK2, GRID, AXIS, REF = "#191919", "#555555", "#e7e7e7", "#b0b0b0", "#8a8a8a"
SLOT = ["#257de0", "#f47230", "#00b894"]
ARCH = [("transformer", "Transformer", SLOT[0], "o"),
        ("gru_letter", "GRU, per letter", SLOT[1], "s"),
        ("gru_turn", "GRU, per turn", SLOT[2], "^")]
CORE_M = {("gru_turn", "small"): 0.275, ("gru_turn", "medium"): 0.940, ("gru_turn", "large"): 3.451,
          ("gru_letter", "small"): 0.242, ("gru_letter", "medium"): 0.874, ("gru_letter", "large"): 3.319,
          ("transformer", "small"): 0.219, ("transformer", "medium"): 0.832, ("transformer", "large"): 3.236}
W = 5.5

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "pdf.fonttype": 42, "axes.titlelocation": "left",
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02, dpi=250)
    plt.close(fig)

def combined(summ, turns):
    fig = plt.figure(figsize=(W, 1.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1], wspace=0.42)
    a = fig.add_subplot(gs[0])
    for arch, lab, c, m in ARCH:
        xs, ys = [], []
        for size in ("small", "medium", "large"):
            r = summ.get((f"closed_{arch}_{size}_s0", "closed"))
            xs.append(CORE_M[(arch, size)])
            ys.append(float(r["gap_to_optimal"]))
        a.plot(xs, ys, color=c, lw=1.5, marker=m, ms=4.5, label=lab, zorder=3,
               markeredgecolor="white", markeredgewidth=0.7)
    # baselines: gray, one dash style each, named in the legend
    for name, lab, ls in (("random_consistent", "Random baseline", (0, (4, 2))),
                          ("letter_frequency", "Letter frequency", (0, (1, 1.2))),
                          ("entropy", "Entropy heuristic", (0, (5, 1.5, 1, 1.5)))):
        y = float(summ[(name, "closed")]["gap_to_optimal"])
        a.axhline(y, color=INK2, lw=0.9, ls=ls, zorder=1, label=lab)
    a.set_xscale("log")
    a.set_xticks([0.25, 0.85, 3.3], ["S", "M", "L"])
    a.minorticks_off()
    a.set_xlim(0.19, 4.4)
    a.set_ylim(0, 2.05)
    a.set_yticks([0, 0.5, 1.0, 1.5])
    a.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    a.set_xlabel("Core size")
    a.set_ylabel("Gap (extra guesses)")
    a.set_title("(a) Closed world, by size", pad=4)
    a.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.2, handlelength=1.8,
             columnspacing=0.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.1)
    cats = [("optimal", "Optimal", SLOT[0]), ("strategy_error", "Strategy error", SLOT[2]),
            ("rule_error", "Rule error", SLOT[1])]
    titles = {"closed": "(b) Closed world, by turn", "heldout": "(c) Unseen answers, by turn"}
    first = None
    for k, setting in enumerate(("closed", "heldout")):
        ax = fig.add_subplot(gs[k + 1], sharey=first)
        first = first or ax
        rows = sorted([t for t in turns if t["player"] == f"{setting}_transformer_large_s0"],
                      key=lambda t: int(t["turn"]))
        if setting == "closed":
            rows = [t for t in rows if int(t["turn"]) > 1]
        x = [int(t["turn"]) for t in rows]
        bottom = [0.0] * len(rows)
        for key, lab, c in cats:
            v = [float(t[key]) for t in rows]
            ax.bar(x, v, 0.72, bottom=bottom, color=c, label=lab, edgecolor="white", linewidth=0.6, zorder=2)
            bottom = [p + q for p, q in zip(bottom, v)]
        ax.set_xticks(x)
        ax.set_xlim(min(x) - 0.6, 6.6)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.5, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Turn")
        ax.set_title(titles[setting], pad=4)
        if k == 1:
            ax.tick_params(labelleft=False)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.68, -0.11),
               fontsize=7, handlelength=1.0, columnspacing=1.2)
    save(fig, "paper_results")


def main():
    eda = json.load(open(os.path.join(RES, "eda_stats.json")))
    summ = {(r["player"], r["setting"]): r for r in csv.DictReader(open(os.path.join(RES, "summary.csv")))}
    turns = list(csv.DictReader(open(os.path.join(RES, "errors_by_turn.csv"))))

    # ---- data figure -----------------------------------------------------
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 1.32), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.32})
    nb = eda["neighbourhood_size_counts"]
    ks = sorted(int(k) for k in nb)
    a.bar(ks, [nb[str(k)] for k in ks], color=SLOT[0], width=0.72, zorder=2)
    a.set_xticks(ks)
    a.set_xlabel("Size of the largest one-letter neighbourhood")
    a.set_ylabel("Answers")
    a.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    a.set_title("(a) Answers that differ in one letter", pad=15)
    d = eda["distributions"]
    labels = ["1", "2", "3", "4", "5", "6", "X"]
    series = [("optimal", "Optimal (SALET)", SLOT[0]), ("entropy", "Entropy", SLOT[1]),
              ("human", "Humans (MCM)", SLOT[2])]
    for i, (k, lab, c) in enumerate(series):
        b.bar([j + (i - 1) * 0.27 for j in range(7)], [100 * v for v in d[k]], 0.25, color=c, label=lab, zorder=2)
    b.set_xticks(range(7), labels)
    b.set_xlabel("Guesses needed (X = not solved in six)")
    b.set_ylabel("Games (%)")
    b.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    b.set_ylim(0, 60)
    b.set_yticks([0, 20, 40, 60])
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, handlelength=0.8,
             columnspacing=0.9, handletextpad=0.4, fontsize=7.5, borderaxespad=0.0)
    b.set_title("(b) Guesses needed per game", pad=15)
    save(fig, "paper_data")

    # ---- gap vs size -------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.95), gridspec_kw={"wspace": 0.42})
    titles = {"closed": "(a) Closed world: 11,575 test games", "heldout": "(b) Held out: 232 unseen answers"}
    for ax, setting in zip(axes, ("closed", "heldout")):
        for arch, lab, c, m in ARCH:
            xs, ys = [], []
            for size in ("small", "medium", "large"):
                r = summ.get((f"{setting}_{arch}_{size}_s0", setting))
                if r:
                    xs.append(CORE_M[(arch, size)])
                    ys.append(float(r["gap_to_optimal"]))
            ax.plot(xs, ys, color=c, lw=1.6, marker=m, ms=5, label=lab, zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)
        refs = [("entropy", "Entropy"), ("letter_frequency", "Letter freq."), ("random_consistent", "Random")]
        for name, lab in refs:
            y = float(summ[(name, setting)]["gap_to_optimal"])
            ax.axhline(y, color=REF, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.85, 3.3], ["S (0.25M)", "M (0.85M)", "L (3.3M)"])
        ax.minorticks_off()
        ax.set_xlim(0.17, 4.8)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_title(titles[setting])
        ax.set_xlabel("Core size (parameters)")
    # label the reference lines in the closed-world panel, where they are spread out
    for name, lab in (("entropy", "Entropy"), ("letter_frequency", "Letter frequency"), ("random_consistent", "Random consistent")):
        y = float(summ[(name, "closed")]["gap_to_optimal"])
        axes[0].text(4.75, y + 0.02, lab, ha="right", va="bottom", fontsize=7, color=INK2)
    yr = float(summ[("random_consistent", "heldout")]["gap_to_optimal"])
    axes[1].text(4.75, yr + 0.05, "Random consistent", ha="right", va="bottom", fontsize=7, color=INK2)
    axes[1].text(4.75, 0.25, "Letter freq. / entropy", ha="right", va="bottom", fontsize=7, color=INK2)
    axes[0].set_ylabel("Extra guesses per game")
    axes[0].legend(frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(1.12, 1.33), handlelength=1.6)
    save(fig, "paper_gap")

    # ---- decision categories by turn --------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.7), sharey=True, gridspec_kw={"wspace": 0.12})
    cats = [("optimal", "Optimal", SLOT[0]), ("strategy_error", "Strategy error", SLOT[2]),
            ("rule_error", "Rule error", SLOT[1])]
    titles = {"closed": "(a) Closed world", "heldout": "(b) Held out (unseen answers)"}
    for ax, setting in zip(axes, ("closed", "heldout")):
        rows = [t for t in turns if t["player"] == f"{setting}_transformer_large_s0"]
        rows.sort(key=lambda t: int(t["turn"]))
        if setting == "closed":   # turn 1 is the forced opening, not a model decision
            rows = [t for t in rows if int(t["turn"]) > 1]
        x = [int(t["turn"]) for t in rows]
        bottom = [0.0] * len(rows)
        for key, lab, c in cats:
            v = [float(t[key]) for t in rows]
            ax.bar(x, v, 0.7, bottom=bottom, color=c, label=lab, edgecolor="white", linewidth=0.8, zorder=2)
            bottom = [p + q for p, q in zip(bottom, v)]
        for xi, t in zip(x, rows):
            n = int(t["decisions"])
            ax.text(xi, 1.03, f"{n / 1000:.1f}k" if n >= 1000 else f"{n}", ha="center", va="bottom",
                    fontsize=7, color=INK2)
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.4, 6.6)
        ax.set_ylim(0, 1.13)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("Turn")
        ax.set_title(titles[setting], pad=9)
    axes[0].text(1, 0.5, "forced\nopening", ha="center", va="center", fontsize=7, color=INK2)
    axes[0].set_ylabel("Share of decisions")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), handlelength=1.0)
    save(fig, "paper_turns")
    combined(summ, turns)
    print("paper figures written")


if __name__ == "__main__":
    main()
