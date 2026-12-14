"""Quality-screen the verified corpus (Grinsztajn / Real-TabPFN style curation).

Reads ``regression_corpus.csv`` (status == "ok" rows), computes per-dataset quality stats
from the OpenML cache, flags drop reasons and within-corpus duplicates, and writes
``regression_corpus_screen.csv``. Keep = no flags and not a duplicate.

Example:
    python -m experiments.corpus.screen_corpus
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent


def main() -> None:
    """Screen every verified candidate and print the survivors by reason."""
    from tabzz.eval.tabarena.corpus import (
        OpenMLTaskListSource,
        find_duplicates,
        screen_flags,
        screen_stats,
    )

    man = pd.read_csv(HERE / "regression_corpus.csv")
    man = man[man["status"] == "ok"].sort_values("did")
    src = OpenMLTaskListSource(man["tid"].tolist())
    rows, loaded = [], {}
    for i, r in enumerate(man.itertuples()):
        data = src.load_task(int(r.tid))
        try:
            s = screen_stats(data)
        except Exception as e:  # e.g. text columns OpenML marks numeric: training would fail too
            rows.append({"tid": r.tid, "did": r.did, "name": r.name, "error": str(e)[:120]})
            print(f"[{i + 1}/{len(man)}] {r.name}: unparseable ({e})", flush=True)
            continue
        loaded[r.name] = data
        rows.append({"tid": r.tid, "did": r.did, "name": r.name, **s, "error": ""})
        print(
            f"[{i + 1}/{len(man)}] {r.name}: n={int(s['n_rows'])} lin={s['lin_r2']:.2f} "
            f"gbdt={s['gbdt_r2']:.2f} {screen_flags(s)}",
            flush=True,
        )
    out = pd.DataFrame(rows)
    dups = find_duplicates(loaded)
    out["dup_of"] = out["name"].map(dups)
    recs = out.to_dict("records")
    out["flags"] = ["unparseable" if r["error"] else ",".join(screen_flags(r)) for r in recs]
    out["flags_1k"] = [
        "unparseable" if r["error"] else ",".join(screen_flags(r, min_rows=1024)) for r in recs
    ]
    out["keep"] = (out["flags"] == "") & out["dup_of"].isna()
    out["keep_1k"] = (out["flags_1k"] == "") & out["dup_of"].isna()
    out.to_csv(HERE / "regression_corpus_screen.csv", index=False)

    reasons = out["flags"].str.split(",").explode().replace("", pd.NA).dropna()
    print("\ndrop reasons (>=10k rows cut):", reasons.value_counts().to_dict())
    print("within-corpus duplicates:", len(dups))
    print(
        f"keep (>=10k rows): {int(out['keep'].sum())}   "
        f"keep (>=1024 rows): {int(out['keep_1k'].sum())}"
    )


if __name__ == "__main__":
    main()
