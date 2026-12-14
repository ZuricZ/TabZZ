"""Build the training corpus from the screen and the BeyondArena leakage audit.

Keep rule: >= 1024 rows (one full 1024-row training context); parses; >= 20 distinct
target values (else classification/ordinal in disguise); not near-deterministic (linear
R^2 < 0.999); not a within-corpus duplicate; no leak into any BeyondArena dataset; not a
manual drop. Zero-inflated, low-R^2 and linear-ish datasets are kept: CRPS rewards a
correct predictive distribution even when the mean is hard to predict. Writes
``train_corpus.csv`` (every candidate with ``keep`` and ``reason``).

Example:
    python -m experiments.corpus.finalize_corpus
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
MIN_ROWS = 1024
MANUAL_DROP = {
    "2dplanes": "synthetic generator",
    "fried": "synthetic generator (Friedman)",
    "mv": "synthetic generator",
    "california_housing": "same data as california",
}


def main() -> None:
    """Combine screen stats, leakage audit and manual drops into the final list."""
    scr = pd.read_csv(HERE / "regression_corpus_screen.csv")
    audit = pd.read_csv(HERE / "leakage_audit.csv")
    same_cols = audit.col_jaccard >= 0.5
    same_target = (audit.y_overlap >= 0.95) & (audit.ba_unique_y >= 200)
    strong = audit[same_cols | same_target]
    leak = strong.groupby("pool_tid")["beyondarena"].apply(lambda s: ",".join(sorted(set(s))))

    reasons = []
    for r in scr.itertuples():
        why = []
        if isinstance(r.error, str) and r.error:
            why.append("unparseable")
        else:
            if r.n_rows < MIN_ROWS:
                why.append("small")
            if r.n_unique_y < 20:
                why.append("few_unique_y")
            if r.lin_r2 >= 0.999:
                why.append("deterministic")
        if isinstance(r.dup_of, str):
            why.append(f"dup_of:{r.dup_of}")
        if r.tid in leak.index:
            why.append(f"leaks:{leak[r.tid]}")
        if r.name in MANUAL_DROP:
            why.append(MANUAL_DROP[r.name])
        reasons.append("; ".join(why))
    scr["reason"] = reasons
    scr["keep"] = scr["reason"] == ""
    cols = [
        "tid",
        "did",
        "name",
        "n_rows",
        "n_features",
        "n_unique_y",
        "lin_r2",
        "gbdt_r2",
        "keep",
        "reason",
    ]
    scr[cols].to_csv(HERE / "train_corpus.csv", index=False)

    k = scr[scr.keep]
    print(
        f"keep: {len(k)} (>=1024 rows: {int((k.n_rows >= 1024).sum())}, "
        f">=10k rows: {int((k.n_rows >= 10_000).sum())})"
    )
    print("leaking datasets dropped:")
    print(scr[scr.tid.isin(leak.index)][["name", "reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
