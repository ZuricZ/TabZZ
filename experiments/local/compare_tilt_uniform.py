"""Read the held-out eval CSVs and print the tilt-vs-uniform verdict.

Criterion A: paired mean held-out CRPS, real_tilt vs real_uniform (and the
synthetic pair as the null control). Criterion B: the same restricted to the
tilted-region rows (ref_score < crps of the uniform model, i.e. TabPFN beat the
model there). Expects CSVs written by ``experiments.tabarena.run`` at
``kaggle/output/heldout_<tag>.csv`` with columns task_id, repeat, fold, crps,
ref_score.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _load(tag: str) -> pd.DataFrame:
    return pd.read_csv(Path("kaggle/output") / f"heldout_{tag}.csv")


def _paired(tilt: pd.DataFrame, unif: pd.DataFrame, mask=None) -> tuple[float, float, int]:
    key = ["task_id", "repeat", "fold"]
    m = tilt.merge(unif, on=key, suffixes=("_tilt", "_unif"))
    if mask is not None:
        m = m[mask(m)]
    diff = m["crps_tilt"].to_numpy() - m["crps_unif"].to_numpy()
    n = len(diff)
    se = float(np.std(diff, ddof=1) / max(n, 1) ** 0.5) if n > 1 else float("nan")
    return float(diff.mean()) if n else float("nan"), se, n


def main() -> None:
    for pair in (
        ("tabpfn_real_tilt", "tabpfn_real_uniform"),
        ("tabpfn_synth_tilt", "tabpfn_synth_uniform"),
    ):
        t, u = _load(pair[0]), _load(pair[1])
        mean, se, n = _paired(t, u)
        print(f"[A] {pair[0]} - {pair[1]}: mean CRPS diff = {mean:+.4f} +/- {se:.4f} (n={n})")
        tr_mean, tr_se, tr_n = _paired(t, u, mask=lambda m: m["ref_score_tilt"] < m["crps_unif"])
        print(f"[B] tilted-region slice: {tr_mean:+.4f} +/- {tr_se:.4f} (n={tr_n})")
    print("Negative [A] on the real pair (beyond ~2*SE) = tilting helped.")


if __name__ == "__main__":
    main()
