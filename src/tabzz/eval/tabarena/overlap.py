"""Guard against dev-pool / eval-set dataset overlap (audit F19).

The dev pool (OpenML suite 335) and BeyondArena use different id spaces, so
overlap is detected two ways:

* **Content fingerprint** (:func:`fingerprint`) — a z-scored quantile
  signature of the target, invariant to row order, additive shifts,
  multiplicative rescaling (e.g. unit conversions), and subsampling. It is
  intentionally suppressed (returns ``None``) for low-cardinality or
  zero-variance targets, since those collide across unrelated datasets (e.g.
  two random binary vectors) rather than indicating a real duplicate. A
  **monotone-nonlinear** duplicate — most commonly a log-transformed target —
  is NOT caught by this fingerprint, because z-scoring is only affine
  invariant; such cases rely entirely on the name match below.
* **Normalized name** (:func:`normalize_name`) — lower-cased, punctuation
  stripped, common source prefixes (``openml``, ``uci``) and version/trailing
  numeric suffixes (``v2``, a trailing ``_2``) removed.

:func:`assert_disjoint` raises on any exact match (content or name) and
returns fuzzy-name "possible overlap" warnings for a human to review, since a
fuzzy match alone is not reliable enough to hard-fail an eval run on.
"""

import difflib
import re

import numpy as np

from tabzz.eval.tabarena.loader import TaskData, build_partition, default_source

_QS = (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)
_MIN_DISTINCT = 5
_SOURCE_PREFIXES = {"openml", "uci"}
_FUZZY_RATIO = 0.85
_FUZZY_MIN_LEN = 5


def fingerprint(data: TaskData) -> str | None:
    """Affine- and subsample-robust signature of a dataset's target.

    Z-scores the finite targets (population sd, ddof=0) and reports 9
    quantiles rounded to 1 decimal. Shifting, rescaling (e.g. unit
    conversion), or subsampling the target all leave this signature
    unchanged (up to quantile-estimation noise — see below), so it catches
    duplicates that a raw-value fingerprint misses.

    Rounded to 1 decimal, not 2: at 2 decimals the sample-quantile estimation
    noise from a 10%-row subsample (order 0.03-0.3 in z-units at n~2000,
    dominated by the tail quantiles) routinely exceeds the 0.005 rounding
    tolerance, so two fingerprints of the literal same dataset essentially
    never match after subsampling (verified empirically: 0/300 seeded trials
    across normal- and lognormal-shaped targets). 1 decimal keeps enough
    resolution to separate genuinely different distributions — e.g. normal
    vs. exponential differ by ~1.4 in max per-quantile z-distance, an order
    of magnitude more than same-dataset subsample noise — while making
    subsample invariance achievable for the common case.

    Args:
        data: Task data.

    Returns:
        A "q0,q1,..." string, or None when there are fewer than 5 distinct
        finite target values or the target has zero variance. Content
        matching is unreliable in that regime — e.g. two unrelated random
        binary targets fingerprint identically — so callers should fall back
        to name matching instead.
    """
    y = np.asarray(data.y, dtype=float)
    y = y[np.isfinite(y)]
    if len(np.unique(y)) < _MIN_DISTINCT:
        return None
    sd = y.std(ddof=0)
    if sd == 0:
        return None
    z = (y - y.mean()) / sd
    qs = np.quantile(z, _QS)
    return ",".join(f"{v:.1f}" for v in qs)


def normalize_name(name: str) -> str:
    """Normalize a dataset name for exact and fuzzy overlap matching.

    Lower-cases and splits on non-alphanumeric separators, drops a leading
    source-prefix token (``openml``, ``uci``) and a trailing version/numeric
    token (``v2``, or a bare trailing digit run that is its own token), then
    rejoins the remaining tokens. This catches naming variants such as
    ``"openml-concrete"`` / ``"concrete"`` and ``"Concrete_Compressive_v2"`` /
    ``"concrete_compressive"`` that a plain strip-and-lowercase would miss,
    while leaving a bare numeric id (e.g. ``"421"``) untouched.

    Args:
        name: Raw dataset name.

    Returns:
        Normalized alphanumeric string.
    """
    tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
    if len(tokens) > 1 and tokens[0] in _SOURCE_PREFIXES:
        tokens = tokens[1:]
    if len(tokens) > 1 and re.fullmatch(r"v\d+|\d+", tokens[-1]):
        tokens = tokens[:-1]
    return "".join(tokens)


def assert_disjoint(dev: list[tuple[str, TaskData]], eval_: list[tuple[str, TaskData]]) -> list[str]:
    """Check the dev pool and an eval set for shared datasets.

    An eval dataset that exactly matches a dev dataset by content fingerprint
    or by normalized name is treated as a confirmed duplicate and raises. A
    weaker fuzzy name match (high string similarity, or one normalized name
    contained in the other) is not reliable enough to hard-fail on — it is
    returned as a "possible overlap" warning for a human to review instead.

    Args:
        dev: (name, data) pairs of the development pool.
        eval_: (name, data) pairs of the evaluation set.

    Returns:
        "possible overlap" warning strings for fuzzy name matches that were
        not raised as hard errors.

    Raises:
        ValueError: Listing every exact content or exact normalized-name
            overlap.
    """
    by_fp: dict[str, str] = {}
    by_name: dict[str, str] = {}
    dev_names: list[tuple[str, str]] = []
    for n, d in dev:
        fp = fingerprint(d)
        if fp is not None:
            by_fp.setdefault(fp, n)
        norm = normalize_name(n)
        if norm and not norm.isdigit():
            by_name.setdefault(norm, n)
            dev_names.append((norm, n))

    errors: list[str] = []
    warnings: list[str] = []
    for n, d in eval_:
        fp = fingerprint(d)
        norm = normalize_name(n)
        exact_hit = False
        if fp is not None and fp in by_fp:
            errors.append(f"{n} ~ {by_fp[fp]} (content)")
            exact_hit = True
        if norm and not norm.isdigit() and norm in by_name:
            errors.append(f"{n} ~ {by_name[norm]} (name)")
            exact_hit = True
        if exact_hit or not norm or norm.isdigit():
            continue
        for dn, dorig in dev_names:
            if dn == norm:
                continue  # already handled as an exact match above
            ratio = difflib.SequenceMatcher(None, norm, dn).ratio()
            contained = (norm in dn or dn in norm) and min(len(norm), len(dn)) >= _FUZZY_MIN_LEN
            if ratio >= _FUZZY_RATIO or contained:
                warnings.append(f"possible overlap: {n} ~ {dorig} (name similarity {ratio:.2f})")
    if errors:
        raise ValueError("dev/eval overlap: " + "; ".join(errors))
    return warnings


def load_dev_pool(suite_id: int = 335) -> list[tuple[str, TaskData]]:
    """Load the OpenML dev-pool tasks used for method development.

    Shared by ``experiments/tabarena/check_overlap.py`` and
    ``experiments/tabarena/run.py`` so both check the same pool the same way.
    Requires network access (or a warm OpenML cache) and the optional
    ``openml``/``tabarena`` dependency, since it materializes each dev task's
    data in order to fingerprint it.

    Args:
        suite_id: OpenML benchmark-suite id.

    Returns:
        (name, data) pairs for the dev-pool tasks; name is the task id (str).
    """
    dev_src = default_source(suite_id=suite_id)
    specs = dev_src.list_regression_tasks()
    dev_ids = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)["dev"]
    return [(str(t), dev_src.load_task(t)) for t in dev_ids]
