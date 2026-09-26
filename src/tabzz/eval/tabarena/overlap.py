"""Guard against dev-pool / eval-set dataset overlap (audit F19).

The dev pool (OpenML suite 335) and BeyondArena use different id spaces, so
overlap is detected two ways, each with a strict (hard error) and a soft
(warning) signal:

* **Content.** :func:`fingerprint` is a strict, high-resolution signature (a
  101-point quantile grid of the z-scored target, at 3 decimals, plus n) that
  only matches an exact duplicate or an affine-rescaled/shifted duplicate of
  the SAME row count — it is deliberately precise enough to almost never
  collide between unrelated datasets, so a match raises.
  :func:`coarse_fingerprint` is a soft, 7-quantile, 1-decimal summary of the
  same z-scored target, without n and without the extremes. Two datasets
  whose *raw, unrounded* coarse quantiles are close (see
  :func:`assert_disjoint`) only warn, because at this resolution unrelated
  datasets of a similar shape (e.g. two roughly normal targets) collide often
  enough that treating a match as a hard error would produce frequent false
  positives across a real suite. Both are suppressed (return ``None``) for
  low-cardinality or zero-variance targets, since those collide across
  unrelated datasets almost by construction (e.g. two random binary vectors)
  rather than indicating a real duplicate.
* **Name.** :func:`normalize_name` — lower-cased, punctuation stripped,
  common source prefixes (``openml``, ``uci``) and version/trailing numeric
  suffixes (``v2``, a trailing ``_2``) removed. An exact match raises; a
  fuzzy match (high string similarity, or one name contained in the other)
  only warns.

Net effect for the cases the review found:

* An exact or affine-rescaled/shifted duplicate — same row count, same
  content up to a unit change or shift — is caught by the strict fingerprint
  and raises, regardless of naming.
* A **subsampled** duplicate (e.g. 2000 -> 1800 rows) has a different row
  count, so it is never a strict-fingerprint match. It is caught as a hard
  error only if it kept (or normalizes to) the same name; otherwise it
  surfaces only as a coarse-content warning for a human to review.
* A **log-transformed** (or otherwise monotone-nonlinear) duplicate is not
  reliably caught by either fingerprint, since z-scoring is only affine
  invariant and a nonlinear transform can shift the quantile shape enough to
  clear even the coarse tolerance. Such cases rely entirely on the name
  match/warning.
"""

import difflib
import re

import numpy as np

from tabzz.eval.tabarena.loader import TaskData, build_partition, default_source

_STRICT_QS = np.linspace(0.0, 1.0, 101)
_COARSE_QS = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
_COARSE_TOL = 0.08
_MIN_DISTINCT = 5
_SOURCE_PREFIXES = {"openml", "uci"}
_FUZZY_RATIO = 0.85
_FUZZY_MIN_LEN = 5
# Column-name overlap (Jaccard of normalized names): catches re-uploads whose target was
# rescaled or rounded, which the target fingerprint misses (e.g. medical_cost vs
# healthcare_insurance_expenses: identical columns and rows, different target encoding).
_COL_HARD = 0.8
_COL_WARN = 0.5
_COL_MIN = 3
_GENERIC_COL = re.compile(r"(x|v|f|a|c|col|column|feature|feat|attr|att|var|input|in)\d+")


def _finite_target(data: TaskData) -> np.ndarray:
    y = np.asarray(data.y, dtype=float)
    return y[np.isfinite(y)]


def _zscore(y: np.ndarray) -> np.ndarray | None:
    """Z-score `y`, or None if content matching would be unreliable.

    Args:
        y: Finite target values.

    Returns:
        The z-scored array, or None when there are fewer than 5 distinct
        values or the values have zero variance (e.g. binary/low-cardinality
        targets, which would otherwise collide across unrelated datasets).
    """
    if len(np.unique(y)) < _MIN_DISTINCT:
        return None
    sd = y.std(ddof=0)
    if sd == 0:
        return None
    return (y - y.mean()) / sd


def fingerprint(data: TaskData) -> str | None:
    """Strict signature: catches exact and affine-rescaled/shifted duplicates.

    Z-scores the finite targets (population sd, ddof=0) and reports a
    101-point quantile grid (0, .01, ..., 1) at 3 decimals, plus the target's
    size. Shifting or rescaling (e.g. a unit conversion) the target leaves
    this signature unchanged, since z-scoring is affine invariant and the
    transform is exact (no resampling noise involved).

    It is deliberately NOT robust to subsampling: a subsampled duplicate has
    a different n, so it can never match here by construction, and even
    at equal n, quantile-estimation noise from resampling would usually
    break a match at this resolution anyway. That is intentional — this
    tier is meant to raise, and 3-decimal/101-point/plus-n precision is
    chosen to make an unrelated-dataset collision practically impossible, at
    the cost of being narrow rather than broad. Subsampled duplicates are
    instead caught by :func:`assert_disjoint` via name matching (error) or
    :func:`coarse_fingerprint` (warning).

    Args:
        data: Task data.

    Returns:
        An "n|q0,q1,..." string, or None when there are fewer than 5 distinct
        finite target values or the target has zero variance.
    """
    y = _finite_target(data)
    z = _zscore(y)
    if z is None:
        return None
    qs = np.quantile(z, _STRICT_QS)
    return f"{y.size}|" + ",".join(f"{v:.3f}" for v in qs)


def _coarse_quantiles(data: TaskData) -> np.ndarray | None:
    y = _finite_target(data)
    z = _zscore(y)
    if z is None:
        return None
    return np.quantile(z, _COARSE_QS)


def coarse_fingerprint(data: TaskData) -> str | None:
    """Soft signature for a "possible overlap" warning, not a hard match.

    Reports 7 inner quantiles (.05, .1, .25, .5, .75, .9, .95 — no extremes,
    no n) of the z-scored target, at 1 decimal. This is intentionally coarser
    and narrower than :func:`fingerprint`, to give subsampled duplicates a
    much better chance of a "close enough" match despite resampling noise.

    The tradeoff: at this resolution, two unrelated datasets of a similar
    shape (e.g. two independent roughly-normal targets) also collide often
    enough that :func:`assert_disjoint` does not treat a coarse match as a
    hard error, only a warning — see its docstring for why the comparison it
    actually performs is a numeric tolerance on the underlying quantiles
    rather than exact equality of this rounded string.

    Args:
        data: Task data.

    Returns:
        A "q0,q1,..." string, or None under the same low-cardinality/
        zero-variance rule as :func:`fingerprint`.
    """
    qs = _coarse_quantiles(data)
    if qs is None:
        return None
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


def _column_set(data: TaskData) -> set[str] | None:
    """Normalized informative feature names, or None when too few to be evidence."""
    if not data.feature_names:
        return None
    names = {re.sub(r"[^a-z0-9]", "", n.lower()) for n in data.feature_names}
    names = {n for n in names if n and not _GENERIC_COL.fullmatch(n)}
    return names if len(names) >= _COL_MIN else None


def assert_disjoint(
    dev: list[tuple[str, TaskData]], eval_: list[tuple[str, TaskData]]
) -> list[str]:
    """Check the dev pool and an eval set for shared datasets.

    Three hard-error signals, checked first — any match raises:

    * an exact :func:`fingerprint` match (same content, up to an affine
      rescale/shift, at the same row count);
    * an exact :func:`normalize_name` match;
    * a **column-name** match: Jaccard >= 0.8 between the normalized,
      non-generic feature-name sets (at least 3 names each; names like
      ``x3``/``V12`` are ignored). This catches re-uploads whose target was
      rounded or re-encoded, which evade the target fingerprint.

    Three soft, review-only signals, returned as warnings when no hard
    signal fired:

    * a **columns** match: feature-name Jaccard >= 0.5;

    * a **coarse-content** match: the eval dataset's raw (unrounded)
      7-quantile z-scored vector is within ``_COARSE_TOL`` (max per-quantile
      distance) of a dev dataset's. This is a numeric-tolerance comparison on
      the same statistic :func:`coarse_fingerprint` reports, not string
      equality of its rounded output. Exact-string equality at 1 decimal
      only reproduces on ~60% of genuine 90%-row subsamples of a 2000-row
      continuous target regardless of distribution shape or rounding scheme
      (verified empirically over hundreds of seeded trials — the
      quantile-estimation noise from resampling routinely straddles a 0.1
      rounding boundary), while a rounding coarse enough to close that gap
      (roughly 0.5-1.0 z-units) makes unrelated, differently-shaped datasets
      collide 40-95% of the time. A numeric tolerance of 0.08 keeps ~95%
      recall on a genuine subsample (verified: 19/20 on a 20-seed
      lognormal/90%-subsample check) while keeping the unrelated-pair
      collision rate near ~10% — high enough that this must stay a
      human-reviewed warning, not a hard error, but far better separated
      than any fixed-rounding string match achieves;
    * a **fuzzy-name** match: `difflib.SequenceMatcher` ratio >= 0.85, or one
      normalized name contained in the other with the shorter >= 5 chars.

    Args:
        dev: (name, data) pairs of the development pool.
        eval_: (name, data) pairs of the evaluation set.

    Returns:
        "possible overlap [<kind>]: ..." strings for columns, coarse-content
        and fuzzy-name matches that were not raised as hard errors, where
        ``<kind>`` is ``columns``, ``coarse-content`` or ``fuzzy-name``.

    Raises:
        ValueError: Listing every exact content or exact normalized-name
            overlap.
    """
    by_strict: dict[str, str] = {}
    by_name: dict[str, str] = {}
    dev_names: list[tuple[str, str]] = []
    dev_coarse: list[tuple[np.ndarray, str]] = []
    dev_cols: list[tuple[set[str], str]] = []
    for n, d in dev:
        cs = _column_set(d)
        if cs is not None:
            dev_cols.append((cs, n))
        sfp = fingerprint(d)
        if sfp is not None:
            by_strict.setdefault(sfp, n)
        cq = _coarse_quantiles(d)
        if cq is not None:
            dev_coarse.append((cq, n))
        norm = normalize_name(n)
        if norm and not norm.isdigit():
            by_name.setdefault(norm, n)
            dev_names.append((norm, n))

    errors: list[str] = []
    warnings: list[str] = []
    for n, d in eval_:
        sfp = fingerprint(d)
        norm = normalize_name(n)
        exact_hit = False
        if sfp is not None and sfp in by_strict:
            errors.append(f"{n} ~ {by_strict[sfp]} (content)")
            exact_hit = True
        if norm and not norm.isdigit() and norm in by_name:
            errors.append(f"{n} ~ {by_name[norm]} (name)")
            exact_hit = True
        cols = _column_set(d)
        col_warn = None
        if cols is not None:
            best, best_name = 0.0, ""
            for dcs, dorig in dev_cols:
                jac = len(cols & dcs) / len(cols | dcs)
                if jac > best:
                    best, best_name = jac, dorig
            if best >= _COL_HARD:
                errors.append(f"{n} ~ {best_name} (columns, jaccard {best:.2f})")
                exact_hit = True
            elif best >= _COL_WARN:
                col_warn = f"possible overlap [columns]: {n} ~ {best_name} (jaccard {best:.2f})"
        if exact_hit:
            continue
        if col_warn:
            warnings.append(col_warn)

        cq = _coarse_quantiles(d)
        if cq is not None:
            for dcq, dorig in dev_coarse:
                if np.max(np.abs(cq - dcq)) < _COARSE_TOL:
                    warnings.append(f"possible overlap [coarse-content]: {n} ~ {dorig}")
                    break

        if norm and not norm.isdigit():
            for dn, dorig in dev_names:
                if dn == norm:
                    continue  # already handled as an exact match above
                ratio = difflib.SequenceMatcher(None, norm, dn).ratio()
                contained = (norm in dn or dn in norm) and min(len(norm), len(dn)) >= _FUZZY_MIN_LEN
                if ratio >= _FUZZY_RATIO or contained:
                    warnings.append(
                        f"possible overlap [fuzzy-name]: {n} ~ {dorig} (similarity {ratio:.2f})"
                    )
    if errors:
        raise ValueError("dev/eval overlap: " + "; ".join(errors))
    return warnings


def group_warnings(warnings: list[str]) -> dict[str, list[str]]:
    """Group :func:`assert_disjoint` warnings by their bracketed kind tag.

    Args:
        warnings: Warning strings of the form ``"possible overlap [kind]: ..."``.

    Returns:
        ``{kind: [warning, ...]}``, preserving input order within each kind.
        A warning with no recognizable ``[kind]`` tag is grouped under
        ``"other"``.
    """
    groups: dict[str, list[str]] = {}
    for w in warnings:
        m = re.search(r"\[(.*?)\]", w)
        kind = m.group(1) if m else "other"
        groups.setdefault(kind, []).append(w)
    return groups


def load_dev_pool(
    suite_id: int = 335, extra_task_ids: list[int] | None = None
) -> list[tuple[str, TaskData]]:
    """Load every OpenML task that training or validation touches.

    Training draws from the suite's "dev" partition (and, for corpus runs, from
    ``extra_task_ids``) and validation from its "held_out" partition, so all of them
    must be disjoint from the eval set. Shared by ``experiments/tabarena/check_overlap.py``
    and ``experiments/tabarena/run.py``. Requires network access (or a warm OpenML
    cache) and the optional ``openml``/``tabarena`` dependency, since it materializes
    each task's data in order to fingerprint it.

    Args:
        suite_id: OpenML benchmark-suite id.
        extra_task_ids: Further OpenML task ids to include (a training corpus).

    Returns:
        (name, data) pairs for all train and validation tasks; name is the task id (str).
    """
    from tabzz.eval.tabarena.corpus import OpenMLTaskListSource

    dev_src = default_source(suite_id=suite_id)
    specs = dev_src.list_regression_tasks()
    part = build_partition([s.task_id for s in specs], held_out_frac=0.4, seed=0)
    pool = [(str(t), dev_src.load_task(t)) for t in [*part["dev"], *part["held_out"]]]
    if extra_task_ids:
        extra = OpenMLTaskListSource(list(extra_task_ids))
        pool += [(str(t), extra.load_task(t)) for t in extra.task_ids]
    return pool
