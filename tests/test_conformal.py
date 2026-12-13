import numpy as np

from cracktrust import conformal


def synthetic(n, rng):
    labels = rng.integers(0, 2, n)
    margin = rng.normal(1.0, 1.5, n) * np.where(labels == 1, 1, -1)
    p1 = 1 / (1 + np.exp(-margin))
    return np.stack([1 - p1, p1], axis=1), labels


def test_marginal_coverage_close_to_target():
    rng = np.random.default_rng(0)
    p_cal, y_cal = synthetic(4000, rng)
    p_test, y_test = synthetic(20000, rng)
    q = conformal.calibrate(p_cal, y_cal, alpha=0.1)
    s = conformal.summarize(conformal.predict_sets(p_test, q), y_test)
    assert 0.88 <= s["coverage"] <= 0.93


def test_class_conditional_coverage_for_cracks():
    rng = np.random.default_rng(1)
    p_cal, y_cal = synthetic(4000, rng)
    p_test, y_test = synthetic(20000, rng)
    q = conformal.calibrate(p_cal, y_cal, alpha=0.05, by_class=True)
    s = conformal.summarize(conformal.predict_sets(p_test, q), y_test)
    assert s["crack_coverage"] >= 0.93
