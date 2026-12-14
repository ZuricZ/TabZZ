"""Figure for paper/martingale-gap/martingale-gap.tex.

Reads the local, gitignored probe results ``runs/martingale2/`` (default settings) and
``runs/martingale_ampoff/`` (mixed precision disabled, 1,024 rows) and writes
``martingale_gap.pdf`` next to this script.

Usage:
    conda run -n tabzz python paper/martingale-gap/figs/make_figs.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#8a8985"
INK = "#0b0b0b"
INK2 = "#52514e"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def load_tv(run: str) -> pd.DataFrame:
    """Total variation per rule, context size, step and task, averaged over contexts.

    Args:
        run: Directory name under ``runs/``.

    Returns:
        Frame with columns rule, n, step, task, tv.
    """
    rows = [
        json.loads(line)
        for path in sorted((ROOT / "runs" / run).glob("shard*.jsonl"))
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return pd.DataFrame(rows).groupby(["rule", "n", "step", "task"], as_index=False)["tv"].mean()


def main() -> None:
    """Draw the gap over resampling steps (left) and per task at 64 rows (right)."""
    default, full = load_tv("martingale2"), load_tv("martingale_ampoff")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.6, 3.1), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1]}
    )

    series = (
        (default, 64, BLUE, "o", "64 rows"),
        (default, 256, AQUA, "s", "256 rows"),
        (full, 1024, ORANGE, "^", "1,024 rows"),
    )
    for df, n, color, marker, name in series:
        for rule, style in (("tabicl", "-"), ("blr", ":")):
            med = df[(df["n"] == n) & (df["rule"] == rule)].groupby("step")["tv"].median()
            left.plot(
                med.index,
                med,
                style,
                color=color,
                lw=2 if rule == "tabicl" else 1.5,
                marker=marker if rule == "tabicl" else None,
                ms=4,
                label=name if rule == "tabicl" else None,
            )
    amp = default[(default["n"] == 1024) & (default["rule"] == "tabicl")]
    amp = amp.groupby("step")["tv"].median()
    left.plot(amp.index, amp, "--", color=ORANGE, lw=1.5, label="1,024 rows, mixed precision")
    left.plot([], [], ":", color=GRAY, lw=1.5, label="control (same colors)")
    left.set_yscale("log")
    left.set_ylim(8e-5, 0.15)
    left.set_xticks([1, 2, 4, 6, 8, 10])
    left.set_xlabel("resampling step $j$")
    left.set_ylabel("total variation (median over tasks)")
    left.legend(
        loc="lower left", bbox_to_anchor=(-0.05, 1.0), fontsize=6.5, ncol=2, columnspacing=1.0
    )

    at = default[(default["n"] == 64) & (default["step"] == 10)]
    wide = at.pivot(index="task", columns="rule", values="tv").sort_values("tabicl")
    ys = range(len(wide))
    right.hlines(ys, wide["blr"], wide["tabicl"], color="#d5d4cf", lw=1.5, zorder=1)
    right.plot(wide["blr"], ys, "o", color=GRAY, ms=5, label="control")
    right.plot(wide["tabicl"], ys, "o", color=BLUE, ms=5, label="TabICL-v2")
    right.set_yticks(ys, wide.index, fontsize=6.5)
    right.set_xscale("log")
    right.set_xlabel("total variation at step 10, 64 rows")
    right.grid(axis="y", visible=False)
    right.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5, ncol=2)

    fig.savefig(OUT / "martingale_gap.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
