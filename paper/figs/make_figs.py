"""Figures for paper/adversarial-post-training.tex.

Reads the local, gitignored training logs under ``runs/wrapup/<run>/logs/`` for the
normalizer trace (oracle dataset weights) and the cell-mass trace (cell weights), and
hard-codes the paired CRPS differences of the forest plot from
``docs/reports/2026-10-05-wrapup-results.md`` (16 tasks, task 31 excluded). Writes PDFs next
to this script, plus a PNG of the forest plot for the README.

Usage:
    conda run -n tabzz python paper/figs/make_figs.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "wrapup"
OUT = Path(__file__).resolve().parent

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
GRAY = "#8a8985"
INK = "#0b0b0b"
INK2 = "#52514e"

_STEP = re.compile(r"^\s+step=\s*(\d+)\s+loss=")
_KV = re.compile(r"(\w+)=(-?[0-9.eE+-]+|nan)")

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


def parse_log(path: Path, start_line: int = 0) -> dict[int, dict[str, float]]:
    """Per-step metrics from a train log; a resumed step keeps its last record.

    Args:
        path: Train log written by ``experiments/paper1/run_experiment.py``.
        start_line: Ignore lines before this 0-based index.

    Returns:
        Mapping step -> {metric: value}.
    """
    rows: dict[int, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[start_line:]:
        m = _STEP.match(line)
        if not m:
            continue
        rows[int(m.group(1))] = {k: float(v) for k, v in _KV.findall(line) if k != "step"}
    return rows


def fig_normalizer_trace() -> None:
    """log Ẑ and w_max over steps: truncated normalizer (seed 0) vs the untruncated attempt."""
    logs = RUNS / "synth_oracle_tilt_rn" / "logs"
    fixed = parse_log(logs / "lr1e-06_g0.003_s0_train.log")
    raw_path = logs / "s0_train_untruncated_z.log"
    lines = raw_path.read_text(encoding="utf-8", errors="replace").splitlines()
    # The file holds two attempts; the second "Running experiment" header starts attempt 2.
    starts = [i for i, ln in enumerate(lines) if ln.startswith("Running experiment")]
    raw = parse_log(raw_path, start_line=starts[-1])

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), constrained_layout=True)
    for ax, key, label in (
        (axes[0], "log_z", r"$\log\hat Z$"),
        (axes[1], "w_max", r"$w_{\max}$ (× uniform)"),
    ):
        for data, color, name, z in (
            (fixed, BLUE, "truncated before the update", 3),
            (raw, ORANGE, "untruncated, first attempt", 2),
        ):
            steps = sorted(s for s in data if key in data[s] and s <= 200)
            ax.plot(
                steps,
                [data[s][key] for s in steps],
                color=color,
                lw=2,
                marker="o",
                ms=3,
                label=name,
                zorder=z,
            )
        ax.set_xlabel("training step")
        ax.set_ylabel(label)
    axes[1].axhline(20, color=GRAY, lw=1, ls="--")
    axes[1].text(200, 20.6, "cap 20", ha="right", va="bottom", color=INK2, fontsize=7)
    axes[1].set_yscale("log")
    axes[0].legend(loc="upper right", fontsize=7)
    fig.savefig(OUT / "normalizer_trace.pdf")
    plt.close(fig)


def _cell_groups(rec: dict[str, float]) -> dict[str, float] | None:
    pis = {k[3:]: v for k, v in rec.items() if k.startswith("pi_")}
    if len(pis) != 12:
        return None
    low = sum(v for k, v in pis.items() if k.startswith("mlp_n0"))
    tree = pis["tree_n2"]
    return {"low": low, "tree": tree, "rest": 1.0 - low - tree}


def fig_cell_mass() -> None:
    """Mean over seeds of π mass on the low-noise MLP cells, the high-noise tree cell, the rest."""
    runs = (("synth_rtfm_oracle", "oracle regret"), ("synth_rtfm_gbdt", "GBDT regret"))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True, constrained_layout=True)
    series = (
        ("low", BLUE, "3 lowest-noise MLP cells", 3 / 12),
        ("tree", ORANGE, "highest-noise tree cell", 1 / 12),
        ("rest", GRAY, "other 8 cells", 8 / 12),
    )
    for ax, (run, title) in zip(axes, runs, strict=True):
        per_step: dict[int, list[dict[str, float]]] = {}
        for log in sorted((RUNS / run / "logs").glob("*_s[0-9]_train.log")):
            for step, rec in parse_log(log).items():
                g = _cell_groups(rec)
                if g is not None:
                    per_step.setdefault(step, []).append(g)
        steps = sorted(s for s, v in per_step.items() if len(v) >= 3)
        for key, color, name, uni in series:
            mean = [sum(r[key] for r in per_step[s]) / len(per_step[s]) for s in steps]
            ax.plot(steps, mean, color=color, lw=2, label=name)
            ax.axhline(uni, color=color, lw=0.8, ls=":")
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("training step")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(r"cell mass $\pi$ (mean over seeds)")
    axes[1].legend(loc="upper right", fontsize=7)
    fig.savefig(OUT / "cell_mass.pdf")
    plt.close(fig)


# Source: docs/reports/2026-10-05-wrapup-results.md, tables "E1", "E2", "E3" (diff, 95% CI;
# 16 tasks, task 31 excluded). Values are CRPS differences, run minus reference.
VS_RELEASED = (
    ("real data, uniform", -0.00153, -0.00283, -0.00023),
    ("real data, GBDT regret weights", -0.00062, -0.00119, -0.00005),
    ("synthetic prior, uniform", -0.00164, -0.00321, -0.00008),
    ("oracle dataset weights, running $\\hat Z$", -0.00160, -0.00299, -0.00022),
    ("oracle dataset weights, per batch (3 seeds)", -0.00159, -0.00294, -0.00025),
    ("uniform over cells", -0.00156, -0.00300, -0.00013),
    ("oracle cell weights", -0.00158, -0.00293, -0.00024),
    ("GBDT cell weights", -0.00159, -0.00310, -0.00007),
)
VS_CONTROL = (
    ("real data, GBDT regret weights", 0.00091, 0.00017, 0.00165),
    ("oracle dataset weights, running $\\hat Z$", 0.00004, -0.00029, 0.00037),
    ("oracle dataset weights, per batch (3 seeds)", 0.00001, -0.00030, 0.00032),
    ("oracle cell weights", -0.00002, -0.00021, 0.00017),
    ("GBDT cell weights", -0.00002, -0.00017, 0.00012),
)


def fig_forest() -> None:
    """Dot-and-CI plot: every run vs the released model, and every reweighting vs its control."""
    fig, axes = plt.subplots(
        2, 1, figsize=(6.0, 4.3), constrained_layout=True, gridspec_kw={"height_ratios": [8, 5]}
    )
    # Equivalence margin on the right panel: a quarter of the synthetic uniform gain (0.00164).
    margin = 0.25 * 0.00164 * 1e3
    axes[1].axvspan(-margin, margin, color="#efeeea", zorder=0)
    for ax, rows, title in (
        (axes[0], VS_RELEASED, "difference to the released model"),
        (axes[1], VS_CONTROL, "difference to the matched uniform control"),
    ):
        ys = list(range(len(rows)))[::-1]
        for y, (_name, d, lo, hi) in zip(ys, rows, strict=True):
            color = BLUE if hi < 0 else (ORANGE if lo > 0 else GRAY)
            ax.plot([lo * 1e3, hi * 1e3], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(d * 1e3, y, "o", color=color, ms=5, mec="white", mew=1)
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=7)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel(r"$\Delta$ CRPS ($\times10^{-3}$), 95% CI")
        ax.grid(axis="y", visible=False)
    fig.savefig(OUT / "crps_differences.pdf")
    fig.savefig(OUT / "crps_differences.png", dpi=200, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Write all three figures; the two log-based ones only if the run logs are present."""
    if RUNS.is_dir():
        fig_normalizer_trace()
        fig_cell_mass()
    else:
        print(f"{RUNS} not found: skipping the normalizer and cell-mass figures")
    fig_forest()
    print("wrote", sorted(p.name for p in OUT.glob("*.p[dn][fg]")))


if __name__ == "__main__":
    main()
