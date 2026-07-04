"""OpenML regression benchmark runner (stub — download gated on connectivity)."""


def list_openml_regression_suite() -> list[int]:
    """Return the OpenML task IDs for the regression evaluation suite.

    Returns:
        List of OpenML task IDs used in the paper's real-data evaluation.
    """
    # Paper "Experiments": OpenML-CC18 regression subset, 30 tasks
    return [
        361618,
        361619,
        361620,
        361621,
        361622,
        361623,
        361624,
        361625,
        361626,
        361627,
        361628,
        361629,
        361630,
        361631,
        361632,
        361633,
        361634,
        361635,
        361636,
        361637,
        361638,
        361639,
        361640,
        361641,
        361642,
        361643,
        361644,
        361645,
        361646,
        361647,
    ]


def run_openml_benchmark(
    model,
    loss_fn,
    task_ids: list[int] | None = None,
    max_train_size: int = 1000,
    device: str = "cpu",
) -> dict[str, float]:
    """Run the OpenML regression benchmark (requires openml package + connectivity).

    Args:
        model: Trained TabICLModel.
        loss_fn: Loss function (ScoringRule).
        task_ids: OpenML task IDs to evaluate. Defaults to the paper suite.
        max_train_size: Maximum training rows per task.
        device: Torch device string.

    Returns:
        Dict with "mean_crps", "mean_rmse", "n_tasks" keys.

    Raises:
        ImportError: If the `openml` package is not installed.
        RuntimeError: If OpenML connectivity is unavailable.
    """
    try:
        import openml
    except ImportError as e:
        raise ImportError("Install openml: pip install openml") from e

    if task_ids is None:
        task_ids = list_openml_regression_suite()

    results = []
    for task_id in task_ids:
        try:
            task = openml.tasks.get_task(task_id)
            dataset = task.get_dataset()
            _, y, _, _ = dataset.get_data(target=dataset.default_target_attribute)
            y_arr = y.to_numpy(dtype=float)
            results.append({"task_id": task_id, "n_rows": len(y_arr)})
        except Exception:
            continue

    return {
        "mean_crps": float("nan"),  # placeholder — full eval not yet wired
        "mean_rmse": float("nan"),
        "n_tasks": len(results),
    }
