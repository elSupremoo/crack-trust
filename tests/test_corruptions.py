import numpy as np
import pytest

from cracktrust import corruptions


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    base = rng.integers(60, 200, size=(64, 64, 3), dtype=np.uint8)
    base[30:34, :, :] = 20  # a dark "crack" line
    return base


@pytest.mark.parametrize("name", corruptions.NAMES)
@pytest.mark.parametrize("severity", corruptions.SEVERITIES)
def test_shape_dtype_preserved(img, name, severity):
    out = corruptions.apply(img, name, severity, seed=3)
    assert out.shape == img.shape and out.dtype == np.uint8


@pytest.mark.parametrize("name", corruptions.NAMES)
def test_deterministic_for_a_seed(img, name):
    a = corruptions.apply(img, name, 3, seed=7)
    b = corruptions.apply(img, name, 3, seed=7)
    assert np.array_equal(a, b)


def test_severity_zero_is_identity(img):
    assert corruptions.apply(img, "jpeg", 0) is img


@pytest.mark.parametrize("name", corruptions.NAMES)
def test_damage_grows_with_severity(img, name):
    diffs = [np.abs(corruptions.apply(img, name, s, seed=1).astype(float) - img).mean()
             for s in corruptions.SEVERITIES]
    assert diffs[-1] > diffs[0]


def test_unknown_name_rejected(img):
    with pytest.raises(KeyError):
        corruptions.apply(img, "snow", 1)


@pytest.mark.parametrize("name", corruptions.DIAGNOSTIC)
@pytest.mark.parametrize("severity", corruptions.SEVERITIES)
def test_diagnostic_shape_dtype(img, name, severity):
    out = corruptions.apply(img, name, severity)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_contrast_only_keeps_mean_and_shrinks_spread(img):
    out = corruptions.apply(img, "contrast_haze", 4)
    assert abs(out.mean() - img.mean()) < 1.0
    assert corruptions.rms_contrast(out) < 0.5 * corruptions.rms_contrast(img)


def test_shift_only_keeps_spread(img):
    out = corruptions.apply(img, "shift_haze", 3)
    assert abs(corruptions.rms_contrast(out) - corruptions.rms_contrast(img)) < 2.0
    assert out.mean() > img.mean()


def test_haze_is_contrast_plus_shift(img):
    haze = corruptions.apply(img, "haze", 3).astype(float)
    both = corruptions.apply(corruptions.apply(img, "contrast_haze", 3), "shift_haze", 3).astype(float)
    assert np.abs(haze - both).mean() < 3.0


def test_autocontrast_restores_hazed_spread(img):
    hazed = corruptions.apply(img, "haze", 4)
    assert corruptions.rms_contrast(corruptions.autocontrast(hazed)) > 2 * corruptions.rms_contrast(hazed)
