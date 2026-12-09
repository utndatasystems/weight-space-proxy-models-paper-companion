# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.8"]
# ///
"""Cost vs. F1 figure from results/per_run.csv, one panel per weight-space programming variant.

    uv run plot.py [per_run.csv] [cost_f1.pdf]
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

STYLE = {"gpt-6.2-sol": ("Sol", "#257de0", "o"), "gpt-6.2-astra": ("Astra", "#f47230", "s")}
SIZE, LR_COLOR, INK = {"low": 3.8, "xhigh": 7.0}, "#00b894", "#333333"  # marker size: effort
# (experiment, title, reference, reference label); a reference without a label is drawn as the
# WSP models before the classical fixup
PANELS = [("all_negative_wsp", "(a) All-negative WSP", None, None),
          ("balanced_wsp", "(b) Balanced WSP", "lr_20", "LR-20"),
          ("lr_plus_wsp_fixup", "(c) LR + WSP fixup", "lr_5_5_start", "LR-10 (start)"),
          ("wsp_plus_lr_fixup", "(d) WSP + LR fixup", "wsp_5_5_start", None)]


def trace(ax, rows, model, dashed=False):
    """One writer model: a line from low to xhigh reasoning effort."""
    _, color, marker = STYLE[model]
    rows = sorted(rows, key=lambda r: list(SIZE).index(r["effort"]))
    ax.plot([r["total_usd"] for r in rows], [r["f1"] for r in rows], color=color, zorder=3,
            ls="--" if dashed else "-", lw=1.2 if dashed else 1.6)
    for r in reversed(rows):
        ax.plot(r["total_usd"], r["f1"], marker=marker, ms=SIZE[r["effort"]], mew=1.2, mec=color,
                mfc="white" if dashed else color, zorder=4)


def dot(ax, r, label, filled, below=False):
    """A classical LR."""
    ax.plot(r["total_usd"], r["f1"], marker="D", ms=5.5, mec=LR_COLOR, mew=1.2,
            mfc=LR_COLOR if filled else "white", zorder=4)
    ax.annotate(label, (r["total_usd"], r["f1"]), textcoords="offset points",
                xytext=(-5, -7) if below else (0, 6), ha="left" if below else "center",
                va="top" if below else "bottom", fontsize=6.5, color=INK)


def plot(csv_path, pdf_path):
    with open(csv_path, newline="") as f:
        results = [r | {"f1": float(r["f1"]), "total_usd": float(r["total_usd"])}
                   for r in csv.DictReader(f) if r["f1"]]  # failed runs have no F1

    def pick(experiment, model=None):
        return [r for r in results if r["experiment"] == experiment and model in (None, r["model"])]

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": "#888888",
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.35), sharex=True, sharey=True)
    for ax, (experiment, title, ref, ref_label) in zip(axes, PANELS, strict=True):
        before = ref is not None and ref_label is None
        if ref_label:
            dot(ax, pick(ref)[0], ref_label, filled=False, below=ref == "lr_5_5_start")
        elif before:
            for model in STYLE:
                trace(ax, pick(ref, model), model, dashed=True)
            ax.legend(handles=[Line2D([], [], color=c, marker=m, ms=4.5, lw=1.2, ls="--",
                                      mfc="white", label=f"{n} before LR fixup")
                               for n, c, m in STYLE.values()],
                      loc="upper left", frameon=False, fontsize=6, handlelength=2.0,
                      handletextpad=0.4, borderaxespad=0.2, labelspacing=0.3)
        dot(ax, pick("lr_1000")[0], "LR-1000", filled=True, below=before)
        for model in STYLE:
            trace(ax, pick(experiment, model), model)
        ax.set_title(title, fontsize=8, color=INK, pad=4)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.5)

    costs = [r["total_usd"] for r in results]
    lo, hi = min(costs) / 1.6, max(costs) * 1.6
    axes[0].set(ylim=(0, 1), ylabel="F1 Score", xscale="log", xlim=(lo, hi))
    axes[0].set_xticks([t for t in (0.02, 0.05, 0.2, 1, 5) if lo <= t <= hi])
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    axes[0].xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    fig.supxlabel("Total cost (USD, log scale)", fontsize=8, y=0.135)
    handles = [Line2D([], [], color=c, marker=m, ms=5, lw=1.6, label=n)
               for n, c, m in STYLE.values()]
    handles += [Line2D([], [], ls="none", marker="o", ms=SIZE[e], color="#777777",
                       label=f"{e} reasoning") for e in SIZE]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=7, handlelength=2.0, columnspacing=1.1,
               handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    results_dir = Path(__file__).resolve().parent / "results"
    paths = sys.argv[1:] or [results_dir / "per_run.csv", results_dir / "cost_f1.pdf"]
    plot(*paths)
    print(f"wrote {paths[1]}")
