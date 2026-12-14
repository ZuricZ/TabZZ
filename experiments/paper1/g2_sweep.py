"""Gate G2 sweep driver: train → eval → paired stats vs G1, safe to rerun after preemption.

Every artifact is skipped when it already exists, and training resumes from its
``<ckpt>.state`` mid-run checkpoint, so after a spot preemption the same command
picks up where it stopped. ``--sync`` runs a shell command (e.g. an rclone/gsutil
copy of ``--root`` to a bucket) after every finished artifact.

Order: G1 reference (lr=0 checkpoint + eval; this also runs the F19 overlap
check, so a contaminated eval set fails before any real training), then one
train+eval per (lr, γ, seed), then ``summary.csv``.

Pass (spec §3 G2): some setting has mean(G2 − G1) CRPS ≤ 1 task-level SE.

Examples:
    # Time 20 steps of each config first (sizes the sweep and the Phase-3 matrix):
    python -m experiments.paper1.g2_sweep --timing g2_uniform_full,stage0_smoke

    # Seed-0 sweep, syncing results to a bucket after every artifact:
    python -m experiments.paper1.g2_sweep --seeds 0 --sync "rclone copy runs/g2 r2:tabzz/g2"

    # Confirm the best setting over 3 seeds:
    python -m experiments.paper1.g2_sweep --lrs 1e-6 --gammas 0.003 --seeds 0,1,2
"""

import argparse
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

PY = sys.executable
G1_CONFIG = "g1_released_lr0"
EVAL_ARGS = (
    "--benchmark",
    "beyondarena",
    "--allow-held-out",
    "--mode",
    "in_context",
    "--splits-per-task",
    "3",
    "--n-estimators",
    "1",
)


@dataclass(frozen=True)
class Setting:
    """One G2 sweep cell."""

    lr: float
    gamma: float
    seed: int

    @property
    def tag(self) -> str:
        """File stem, e.g. ``lr1e-06_g0.003_s0``."""
        return f"lr{self.lr:g}_g{self.gamma:g}_s{self.seed}"


def train_cmd(config: str, out: Path, device: str, ckpt_every: int, extra: list[str]) -> list[str]:
    """Command that trains ``config`` into ``out`` (resuming from ``out.state`` if present)."""
    return [
        PY,
        "-m",
        "experiments.paper1.run_experiment",
        config,
        "--device",
        device,
        "--out",
        str(out),
        "--ckpt-every",
        str(ckpt_every),
        *extra,
    ]


def eval_cmd(
    config: str,
    ckpt: Path,
    csv: Path,
    device: str,
    seed: int,
    skip_overlap: bool,
    pool: str = "all",
    train_corpus: str | None = None,
):
    """Command that scores ``ckpt`` on a BeyondArena test pool into ``csv``.

    ``pool="all"`` (every BeyondArena task minus EVAL_EXCLUDE) is the test set for new
    runs; the 2026-09-25 G2 numbers used "held_out". ``train_corpus`` adds the training
    corpus to the overlap guard.
    """
    corpus = ["--train-corpus", train_corpus] if train_corpus else []
    cmd = [
        PY,
        "-m",
        "experiments.tabarena.run",
        *EVAL_ARGS,
        "--pool",
        pool,
        *corpus,
        "--loaded-checkpoint",
        str(ckpt),
        "--loaded-config",
        config,
        "--device",
        device,
        "--seed",
        str(seed),
        "--out",
        str(csv),
    ]
    return [*cmd, "--skip-overlap-check"] if skip_overlap else cmd


def _default_runner(cmd: list[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"$ {shlex.join(cmd)}  > {log}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode


class Sweep:
    """Runs each step once; existing outputs are skipped.

    Args:
        root: Output directory (checkpoints, CSVs, logs, summary).
        device: Torch device for training and eval.
        ckpt_every: Mid-run checkpoint cadence passed to training.
        sync: Shell command run after each finished artifact (None = no sync).
        runner: ``(cmd, log_path) -> returncode``; injectable for tests.
        prune_ckpt: Delete a setting's ``<tag>.pt`` (and any ``<tag>.pt.state``)
            once its eval CSV exists, and key the training skip off the CSV
            rather than the checkpoint so a pruned checkpoint is never
            retrained. The G1 reference checkpoint is never pruned.
    """

    def __init__(
        self,
        root: Path,
        device: str = "cuda",
        ckpt_every: int = 200,
        sync: str | None = None,
        runner: Callable[[list[str], Path], int] = _default_runner,
        test_pool: str = "all",
        train_corpus: str | None = None,
        prune_ckpt: bool = False,
    ) -> None:
        self.root = root
        self.device = device
        self.ckpt_every = ckpt_every
        self.sync = sync
        self.runner = runner
        self.test_pool = test_pool
        self.train_corpus = train_corpus
        self.prune_ckpt = prune_ckpt

    def _step(self, out: Path, cmd: list[str], log: Path) -> None:
        if out.exists():
            print(f"skip (exists): {out}")
            return
        rc = self.runner(cmd, log)
        if rc == 143:
            raise SystemExit(f"preempted during {out.name}; rerun the same command to resume")
        if rc != 0 or not out.exists():
            raise SystemExit(f"step failed (rc={rc}) for {out}; see {log}")
        if self.sync:
            subprocess.run(self.sync, shell=True, check=False)

    def reference(self, skip_overlap: bool = False) -> Path:
        """Train the lr=0 checkpoint and score it (the paired G1 reference)."""
        ckpt, csv = self.root / "g1.pt", self.root / "g1.csv"
        self._step(
            ckpt, train_cmd(G1_CONFIG, ckpt, self.device, 0, []), self.root / "logs/g1_train.log"
        )
        self._step(
            csv,
            eval_cmd(
                G1_CONFIG,
                ckpt,
                csv,
                self.device,
                0,
                skip_overlap,
                self.test_pool,
                self.train_corpus,
            ),
            self.root / "logs/g1_eval.log",
        )
        return csv

    def setting(self, config: str, s: Setting, skip_overlap: bool = True) -> Path:
        """Train and score one sweep cell; returns its CSV.

        With ``prune_ckpt`` set, the training step is skipped whenever the CSV
        already exists, the checkpoint may have been pruned by an earlier
        run, and the checkpoint is deleted once the CSV is written.
        """
        ckpt, csv = self.root / f"{s.tag}.pt", self.root / f"{s.tag}.csv"
        if self.prune_ckpt and csv.exists():
            print(f"skip (exists): {csv}")
            return csv
        extra = ["--lr", f"{s.lr:g}", "--gamma", f"{s.gamma:g}", "--seed", str(s.seed)]
        self._step(
            ckpt,
            train_cmd(config, ckpt, self.device, self.ckpt_every, extra),
            self.root / f"logs/{s.tag}_train.log",
        )
        self._step(
            csv,
            eval_cmd(
                config,
                ckpt,
                csv,
                self.device,
                s.seed,
                skip_overlap,
                self.test_pool,
                self.train_corpus,
            ),
            self.root / f"logs/{s.tag}_eval.log",
        )
        if self.prune_ckpt:
            ckpt.unlink(missing_ok=True)
            Path(f"{ckpt}.state").unlink(missing_ok=True)
        return csv


def summarize(settings: list[Setting], root: Path, reference_csv: Path) -> pd.DataFrame:
    """Paired G2 − G1 stats per (lr, γ), seeds averaged; writes ``summary.csv``.

    Args:
        settings: Sweep cells whose CSVs exist under ``root``.
        root: Sweep directory.
        reference_csv: G1 records.

    Returns:
        One row per (lr, γ): mean diff, task SE, CI, p, n_seeds, ``passed``, the mean
        best validation loss and its step (NaN without validation), and ``selected``:
        the lowest validation loss. Choose settings by ``selected``, never by test
        CRPS: the test columns are reported once for the chosen setting.
    """
    from tabzz.eval.stats import paired_task_level

    ref = pd.read_csv(reference_csv)
    rows = []
    for (lr, gamma), cells in _group(settings).items():
        g2 = pd.concat([pd.read_csv(root / f"{c.tag}.csv") for c in cells], ignore_index=True)
        r = paired_task_level(g2, ref)
        rows.append(
            dict(
                lr=lr,
                gamma=gamma,
                n_seeds=len(cells),
                g2_crps=g2["crps"].mean(),
                g1_crps=ref["crps"].mean(),
                diff=r.mean,
                se_task=r.se_task,
                ci_lo=r.ci95[0],
                ci_hi=r.ci95[1],
                p=r.p_value,
                frac_tasks_better=r.frac_tasks_favoring_a,
                passed=r.mean <= r.se_task,
                **_best_val(root, cells),
            )
        )
    out = pd.DataFrame(rows)
    has_val = out["val_loss"].notna()
    out["selected"] = has_val & (out["val_loss"] == out.loc[has_val, "val_loss"].min())
    out = out.sort_values(["val_loss", "diff"])
    out.to_csv(root / "summary.csv", index=False)
    return out


_BEST = re.compile(r"restored best weights from step (\d+) \(val_loss=([0-9.eE+-]+)\)")


def _best_val(root: Path, cells: list[Setting]) -> dict[str, float]:
    """Mean best validation loss / step over seeds, parsed from the training logs."""
    vals, steps = [], []
    for c in cells:
        log = root / f"logs/{c.tag}_train.log"
        hits = _BEST.findall(log.read_text(encoding="utf-8")) if log.exists() else []
        if hits:
            steps.append(int(hits[-1][0]))
            vals.append(float(hits[-1][1]))
    if len(vals) != len(cells):
        return {"val_loss": float("nan"), "best_step": float("nan")}
    return {"val_loss": sum(vals) / len(vals), "best_step": sum(steps) / len(steps)}


def _group(settings: list[Setting]) -> dict[tuple[float, float], list[Setting]]:
    groups: dict[tuple[float, float], list[Setting]] = {}
    for s in settings:
        groups.setdefault((s.lr, s.gamma), []).append(s)
    return groups


def timing(configs: list[str], steps: int, device: str, root: Path) -> None:
    """Wall-clock ``steps`` training steps of each config (model load included)."""
    for cfg in configs:
        out = root / f"timing_{cfg}.pt"
        cmd = train_cmd(cfg, out, device, 0, ["--max-steps", str(steps)])
        t0 = time.perf_counter()
        rc = _default_runner(cmd, root / f"logs/timing_{cfg}.log")
        dt = time.perf_counter() - t0
        out.unlink(missing_ok=True)
        print(f"{cfg}: rc={rc}  {steps} steps in {dt:.0f}s  ->  <= {dt / steps:.2f} s/step")


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def main() -> None:
    """Parse CLI args and run the sweep (or the timing probe)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", default="g2_uniform_full")
    p.add_argument("--lrs", default="3e-7,1e-6,3e-6")
    p.add_argument("--gammas", default="0,0.003")
    p.add_argument("--seeds", default="0")
    p.add_argument("--root", default="runs/g2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--ckpt-every", type=int, default=200)
    p.add_argument("--sync", default=None, help="Shell command run after each artifact.")
    p.add_argument(
        "--prune-ckpt",
        action="store_true",
        help="Delete each setting's checkpoint once its eval CSV exists (disk is limited).",
    )
    p.add_argument("--test-pool", default="all", choices=["all", "held_out"])
    p.add_argument("--train-corpus", default=None, help="train_corpus.csv for the guard.")
    p.add_argument(
        "--skip-overlap-check",
        action="store_true",
        help="Also skip the F19 guard on the G1 reference eval (not recommended).",
    )
    p.add_argument("--timing", default=None, help="Comma list of configs to time instead.")
    p.add_argument("--timing-steps", type=int, default=20)
    args = p.parse_args()

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    if args.timing:
        timing(args.timing.split(","), args.timing_steps, args.device, root)
        return

    settings = [
        Setting(lr, g, int(seed))
        for lr in _floats(args.lrs)
        for g in _floats(args.gammas)
        for seed in args.seeds.split(",")
    ]
    sweep = Sweep(
        root,
        args.device,
        args.ckpt_every,
        args.sync,
        test_pool=args.test_pool,
        train_corpus=args.train_corpus,
        prune_ckpt=args.prune_ckpt,
    )
    ref = sweep.reference(skip_overlap=args.skip_overlap_check)
    for s in settings:
        sweep.setting(args.config, s)
    print(summarize(settings, root, ref).to_string(index=False))


if __name__ == "__main__":
    main()
