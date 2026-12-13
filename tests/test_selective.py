import numpy as np

from cracktrust import selective


def test_softmax_rows_sum_to_one():
    p = selective.softmax(np.array([[2.0, 0.0], [-1.0, 3.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)


def test_auroc_perfect_and_random():
    labels = np.array([0, 0, 1, 1])
    assert selective.auroc(np.array([0.1, 0.2, 0.8, 0.9]), labels) == 1.0
    assert selective.auroc(np.array([0.5, 0.5, 0.5, 0.5]), labels) == 0.5


def test_aurc_prefers_confidence_that_ranks_errors_last():
    correct = np.array([1, 1, 1, 0], bool)
    good = np.array([0.9, 0.8, 0.7, 0.1])
    bad = np.array([0.1, 0.8, 0.7, 0.9])
    assert selective.aurc(good, correct) < selective.aurc(bad, correct)


def test_review_rate_zero_when_model_misses_nothing():
    labels = np.array([1, 1, 0, 0])
    probs = np.array([[0.1, 0.9], [0.2, 0.8], [0.9, 0.1], [0.8, 0.2]])
    rate, miss = selective.review_rate_for_miss_rate(probs, labels, probs.max(axis=1), 0.0)
    assert rate == 0.0 and miss == 0.0


def test_review_rate_sends_the_missed_crack_to_a_person():
    labels = np.array([1, 1, 0, 0])
    probs = np.array([[0.1, 0.9], [0.6, 0.4], [0.9, 0.1], [0.8, 0.2]])  # second crack is missed
    conf = probs.max(axis=1)  # the miss is the least confident photo
    rate, miss = selective.review_rate_for_miss_rate(probs, labels, conf, 0.0)
    assert rate == 0.25 and miss == 0.0


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    clean = np.where(labels[:, None] == np.arange(2), 1.0, -1.0)
    flip = rng.random(2000) < 0.2  # 20% label noise makes large logits overconfident
    logits = np.where(flip[:, None], -clean, clean) * 6.0
    T = selective.fit_temperature(logits, labels)
    assert T > 1.0
    assert selective.ece(selective.softmax(logits, T), labels) < selective.ece(selective.softmax(logits), labels)


def test_photometric_jitter_keeps_shape():
    from cracktrust.data import photometric_jitter
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    out = photometric_jitter(img, np.random.default_rng(1))
    assert out.shape == img.shape and out.dtype == np.uint8
