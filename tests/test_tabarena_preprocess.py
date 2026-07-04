import numpy as np

from tabzz.eval.tabarena import preprocess_split


def _toy():
    # 3 numeric cols + 1 categorical col, with a missing numeric entry.
    X = np.array(
        [
            [1.0, 10.0, 100.0, "a"],
            [2.0, 20.0, 200.0, "b"],
            [3.0, np.nan, 300.0, "a"],
            [4.0, 40.0, 400.0, "c"],
            [5.0, 50.0, 500.0, "b"],
            [6.0, 60.0, 600.0, "a"],
        ],
        dtype=object,
    )
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    cat_mask = np.array([False, False, False, True])
    return X, y, cat_mask


def test_shapes_and_dtypes():
    X, y, cat_mask = _toy()
    train_idx = np.array([0, 1, 2, 3])
    X_num, y_std, stats = preprocess_split(X, y, cat_mask, train_idx)
    assert X_num.shape == X.shape
    assert X_num.dtype == np.float32
    assert y_std.shape == y.shape
    assert np.isfinite(X_num).all()


def test_target_standardized_on_train():
    X, y, cat_mask = _toy()
    train_idx = np.array([0, 1, 2, 3])
    _, y_std, stats = preprocess_split(X, y, cat_mask, train_idx)
    assert abs(y_std[train_idx].mean()) < 1e-5
    assert abs(y_std[train_idx].std() - 1.0) < 1e-5
    # invert recovers the original target.
    assert np.allclose(stats.invert(y_std), y, atol=1e-4)


def test_no_leakage_numeric_uses_train_stats():
    X, y, cat_mask = _toy()
    train_idx = np.array([0, 1, 2])  # first numeric col train mean = 2.0, std = ~0.816
    X_num, _, _ = preprocess_split(X, y, cat_mask, train_idx)
    col0 = X[:, 0].astype(float)
    expected = (col0 - col0[train_idx].mean()) / col0[train_idx].std()
    assert np.allclose(X_num[:, 0], expected, atol=1e-4)


def test_categorical_encoded_and_missing_imputed():
    X, y, cat_mask = _toy()
    X_num, _, _ = preprocess_split(X, y, cat_mask, np.array([0, 1, 2, 3, 4, 5]))
    # categorical column maps to small non-negative integer codes.
    codes = X_num[:, 3]
    assert set(np.unique(codes)).issubset({0.0, 1.0, 2.0})
    # imputed nan is finite.
    assert np.isfinite(X_num[2, 1])
