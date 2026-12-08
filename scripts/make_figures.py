"""Results figures (results/figures/res_*.pdf/.png) from results/summary.csv,
results/errors_by_turn.csv and results/heldout_diagnostics.csv.

  res_gap_vs_size      RQ1/RQ4: gap to optimal vs core size, per architecture, both settings
  res_decisions        RQ2: share of optimal guesses, strategy errors and rule errors
  res_rule_by_turn     RQ2: rule-error rate by turn (closed world, large models)
  res_seen_unseen      RQ3: held-out models on answers they trained on vs unseen answers
  res_depth            RQ4: Transformer depth (2/4/6 layers, medium width)
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"
SLOT = ["#257de0", "#f47230", "#00b894"]            # categorical slots 1-3
ARCH = {"transformer": ("Transformer", SLOT[0], "o"),
        "gru_letter": ("GRU, per letter (control)", SLOT[1], "s"),
        "gru_turn": ("GRU, per turn", SLOT[2], "^")}
CORE_M = {  # core parameters (millions), from models.count_params
    ("gru_turn", "small"): 0.275, ("gru_turn", "medium"): 0.940, ("gru_turn", "large"): 3.451,
    ("gru_letter", "small"): 0.242, ("gru_letter", "medium"): 0.873, ("gru_letter", "large"): 3.318,
    ("transformer", "small"): 0.219, ("transformer", "medium"): 0.833, ("transformer", "large"): 3.238,
}
SETTING = {"closed": "Closed world (11,575 test games)", "heldout": "Held out (232 unseen answers)"}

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


def read(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def num(r, k):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def parse(run):
    parts = run.split("_")          # heldout_gru_turn_small_s0, closed_transformer_medium_L2_s0
    setting = parts[0]
    arch = "transformer" if parts[1] == "transformer" else "_".join(parts[1:3])
    rest = parts[2:] if arch == "transformer" else parts[3:]
    size = rest[0]
    layers = int(rest[1][1:]) if rest[1].startswith("L") else 4
    return setting, arch, size, layers


def main():
    summ = read(os.path.join(RES, "summary.csv"))
    runs = {r["player"]: r for r in summ if r["player"].endswith("_s0")}
    base = {(r["player"], r["setting"]): r for r in summ if not r["player"].endswith("_s0")}

    # ---- RQ1/RQ4: gap to optimal vs size ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"wspace": 0.45})
    for ax, setting in zip(axes, ("closed", "heldout")):
        for arch, (label, color, marker) in ARCH.items():
            pts = []
            for size in ("small", "medium", "large"):
                r = runs.get(f"{setting}_{arch}_{size}_s0")
                if r:
                    pts.append((CORE_M[(arch, size)], num(r, "gap_to_optimal")))
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=color, lw=2, marker=marker, ms=7, label=label, zorder=3,
                        markeredgecolor="white", markeredgewidth=1.2)
        bl = [(n, l, base.get((n, setting))) for n, l in
              (("entropy", "Entropy heuristic"), ("letter_frequency", "Letter frequency"))]
        bl = [(n, l, num(b, "gap_to_optimal")) for n, l, b in bl if b]
        for n, lab, y in bl:
            ax.axhline(y, color=REF, lw=1, ls="--", zorder=1)
        if setting == "closed":
            for n, lab, y in bl:
                ax.text(4.25, y, lab, va="center", ha="left", color=INK2, fontsize=8.5)
        else:
            ax.text(4.25, max(y for *_, y in bl), "Letter frequency /\nentropy heuristic",
                    va="bottom", ha="left", color=INK2, fontsize=8.5)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.85, 3.3], ["small\n~0.25M", "medium\n~0.85M", "large\n~3.3M"])
        ax.minorticks_off()
        ax.set_xlim(0.17, 4.2)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_title(SETTING[setting], loc="left")
        ax.set_xlabel("Core size (parameters)")
    axes[0].set_ylabel("Extra guesses vs optimal solver")
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("Transformers get closest to optimal play, and all models lose ground on unseen answers",
                 x=0.06, ha="left", fontsize=10.5, y=1.03)
    save(fig, "res_gap_vs_size")

    # ---- RQ2: decision categories (large models + heuristics) -----------------
    order = [(f"{{s}}_{a}_large_s0", ARCH[a][0].replace(" (control)", "") + ", large") for a in ("transformer", "gru_letter", "gru_turn")] + \
            [("entropy", "Entropy heuristic"), ("letter_frequency", "Letter frequency")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), sharey=True)
    cats = [("frac_optimal", "Optimal", SLOT[0]),
            ("frac_strategy_error", "Strategy error", SLOT[2]),
            ("frac_rule_error", "Rule error (wasted guess)", SLOT[1])]
    for ax, setting in zip(axes, ("closed", "heldout")):
        labels = []
        for i, (key, lab) in enumerate(order):
            r = base.get((key, setting)) if "{s}" not in key else runs.get(key.format(s=setting))
            labels.append(lab)
            if not r:
                continue
            left = 0.0
            for c, clab, color in cats:
                v = num(r, c)
                ax.barh(i, v, left=left, color=color, height=0.62, edgecolor="white", linewidth=2,
                        label=clab if (i == len(order) - 1 and setting == "closed") else None)
                if v >= 0.08:
                    ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontsize=8.5)
                left += v
        ax.set_yticks(range(len(order)), labels)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_title(SETTING[setting], loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Share of decisions")
    axes[1].set_xlabel("Share of decisions")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=3,
               bbox_to_anchor=(0.55, -0.1))
    fig.suptitle("The heuristics never waste a guess; the networks do, far more often on unseen answers",
                 x=0.01, ha="left", fontsize=10.5, y=1.03)
    fig.tight_layout()
    save(fig, "res_decisions")

    # ---- RQ2: rule errors by turn ------------------------------------------
    turns = read(os.path.join(RES, "errors_by_turn.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.0))
    for ax, setting in zip(axes, ("closed", "heldout")):
        for arch, (label, color, marker) in ARCH.items():
            rs = [t for t in turns if t["player"] == f"{setting}_{arch}_large_s0" and int(t["decisions"]) >= 30]
            if rs:
                ax.plot([int(t["turn"]) for t in rs], [num(t, "rule_error") for t in rs], color=color,
                        lw=2, marker=marker, ms=7, label=label, markeredgecolor="white", markeredgewidth=1.2)
        ax.set_xticks(range(1, 7))
        ax.set_xlabel("Turn of the decision")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(bottom=0)
        ax.set_title(SETTING[setting], loc="left")
    axes[0].set_ylabel("Rule errors (share of decisions)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Wasted guesses pile up late in the game, when the answer is nearly determined (large models)",
                 x=0.01, ha="left", fontsize=10.5, y=1.03)
    fig.tight_layout()
    save(fig, "res_rule_by_turn")

    # ---- RQ3: seen vs unseen ---------------------------------------------
    diag = {r["run"]: r for r in read(os.path.join(RES, "heldout_diagnostics.csv"))}
    if diag:
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        rows = [(a, s) for a in ("transformer", "gru_letter", "gru_turn") for s in ("small", "medium", "large")]
        x = np.arange(len(rows))
        seen = [num(diag.get(f"heldout_{a}_{s}_s0", {}), "win_rate_seen_answers") for a, s in rows]
        unseen = [num(diag.get(f"heldout_{a}_{s}_s0", {}), "win_rate_unseen_answers") for a, s in rows]
        ax.bar(x - 0.2, seen, 0.38, color=SLOT[0], label="Answers seen in training", zorder=2)
        ax.bar(x + 0.2, unseen, 0.38, color=SLOT[1], label="Unseen (test) answers", zorder=2)
        ax.set_xticks(x, [s for _, s in rows], fontsize=8.5)
        for k, a in enumerate(("transformer", "gru_letter", "gru_turn")):
            ax.text(3 * k + 1, -0.17, ARCH[a][0].replace(" (control)", ""), ha="center", va="top",
                    transform=ax.get_xaxis_transform(), fontsize=9, color=INK)
            if k:
                ax.axvline(3 * k - 0.5, color=GRID, lw=1, zorder=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Win rate")
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.13))
        ax.set_title("Held-out models win on answers they trained on, not on new ones", loc="left", pad=22)
        save(fig, "res_seen_unseen")

    # ---- RQ4: depth ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, setting in zip(axes, ("closed", "heldout")):
        ys = []
        for L in (2, 4, 6):
            key = f"{setting}_transformer_medium{'' if L == 4 else f'_L{L}'}_s0"
            ys.append(num(runs.get(key, {}), "gap_to_optimal"))
        ax.plot([2, 4, 6], ys, color=SLOT[0], lw=2, marker="o", ms=7, markeredgecolor="white",
                markeredgewidth=1.2)
        for L, y in zip((2, 4, 6), ys):
            ax.annotate(f"{y:.2f}", (L, y), textcoords="offset points", xytext=(0, 7), ha="center",
                        fontsize=8.5, color=INK2)
        ax.set_xticks([2, 4, 6])
        ax.set_xlabel("Transformer layers (medium width)")
        ax.set_ylim(0, max(ys) * 1.25)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(SETTING[setting].split(" (")[0], loc="left")
    axes[0].set_ylabel("Extra guesses vs optimal")
    fig.suptitle("Two layers are too few; going from four to six helps less", x=0.01, ha="left",
                 fontsize=10.5, y=1.04)
    fig.tight_layout()
    save(fig, "res_depth")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
