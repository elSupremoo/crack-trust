"""Image degradations that inspection photos meet in the field.

Each corruption takes an RGB uint8 array (H, W, 3), a severity from 1 (mild) to 5 (severe) and a
seed, and returns an array of the same shape and dtype. Severity 0 returns the input unchanged.
The parameter tables are fixed so that every run sees exactly the same degraded images.
"""
import io

import cv2
import numpy as np
from PIL import Image

SEVERITIES = (1, 2, 3, 4, 5)

PARAMS = {
    "gaussian_blur": (0.6, 1.0, 1.6, 2.4, 3.5),       # sigma in pixels (camera out of focus)
    "motion_blur": (3, 5, 9, 13, 19),                 # kernel length in pixels (drone or vehicle motion)
    "jpeg": (70, 50, 30, 18, 10),                     # JPEG quality (compression on upload or transfer)
    "low_light": (0.75, 0.55, 0.40, 0.30, 0.20),      # brightness factor, with shot noise added
    "gaussian_noise": (4, 8, 14, 22, 32),             # noise std on the 0-255 scale (sensor noise)
    "downscale": (1.5, 2.0, 3.0, 4.0, 6.0),           # downsample factor, then back up (distance, zoom)
    "haze": (0.15, 0.30, 0.45, 0.60, 0.72),           # blend toward a bright gray (fog, glare, dust)
}
NAMES = tuple(PARAMS)


def _rng(seed):
    return np.random.default_rng(seed)


def gaussian_blur(img, p, seed=0):
    return cv2.GaussianBlur(img, (0, 0), sigmaX=p, sigmaY=p, borderType=cv2.BORDER_REFLECT)


def motion_blur(img, p, seed=0):
    k = int(p)
    angle = _rng(seed).uniform(0, 180)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-8)
    return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)


def jpeg(img, p, seed=0):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(p))
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def low_light(img, p, seed=0):
    x = img.astype(np.float32) * p
    noise = _rng(seed).normal(0.0, 3.0 + 6.0 * (1 - p), size=img.shape)
    return np.clip(x + noise, 0, 255).astype(np.uint8)


def gaussian_noise(img, p, seed=0):
    noise = _rng(seed).normal(0.0, p, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def downscale(img, p, seed=0):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w / p)), max(1, round(h / p))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def haze(img, p, seed=0):
    x = img.astype(np.float32) * (1 - p) + 200.0 * p
    return np.clip(x, 0, 255).astype(np.uint8)


_FUNCS = {
    "gaussian_blur": gaussian_blur,
    "motion_blur": motion_blur,
    "jpeg": jpeg,
    "low_light": low_light,
    "gaussian_noise": gaussian_noise,
    "downscale": downscale,
    "haze": haze,
}


# Diagnostic decompositions of haze and low light (not part of the field set). Haze is
# x' = (1 - p) x + 200 p: it shrinks every pixel's deviation from the image mean by (1 - p) and moves
# the mean toward 200. Low light is x' = p x + noise: it shrinks deviations by p, moves the mean
# toward 0 and adds noise. Each piece below applies one of those effects alone, at the same strength
# as the matching severity of haze or low light.

def _channel_mean(img):
    return img.reshape(-1, 3).astype(np.float32).mean(axis=0)


def _contrast(img, factor):
    m = _channel_mean(img)
    return np.clip(m + factor * (img.astype(np.float32) - m), 0, 255).astype(np.uint8)


def _shift(img, delta):
    return np.clip(img.astype(np.float32) + delta, 0, 255).astype(np.uint8)


def contrast_haze(img, p, seed=0):
    return _contrast(img, 1 - p)


def shift_haze(img, p, seed=0):
    return _shift(img, p * (200.0 - _channel_mean(img)))


def darken(img, p, seed=0):
    return np.clip(img.astype(np.float32) * p, 0, 255).astype(np.uint8)


def contrast_dark(img, p, seed=0):
    return _contrast(img, p)


def shift_dark(img, p, seed=0):
    return _shift(img, (p - 1) * _channel_mean(img))


_DIAG = {
    "contrast_haze": (contrast_haze, PARAMS["haze"]),
    "shift_haze": (shift_haze, PARAMS["haze"]),
    "darken": (darken, PARAMS["low_light"]),
    "contrast_dark": (contrast_dark, PARAMS["low_light"]),
    "shift_dark": (shift_dark, PARAMS["low_light"]),
}
DIAGNOSTIC = tuple(_DIAG)


def apply(img, name, severity, seed=0):
    """Apply corruption `name` at `severity` (0 = none) to an RGB uint8 array."""
    if severity == 0 or name in (None, "clean"):
        return img
    if name not in _FUNCS and name not in _DIAG:
        raise KeyError(f"unknown corruption {name!r}; choose from {NAMES + DIAGNOSTIC}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be 0-5, got {severity}")
    if name in _FUNCS:
        out = _FUNCS[name](img, PARAMS[name][severity - 1], seed=seed)
    else:
        fn, table = _DIAG[name]
        out = fn(img, table[severity - 1], seed=seed)
    assert out.shape == img.shape and out.dtype == np.uint8
    return out


def autocontrast(img, lo_pct=1.0, hi_pct=99.0):
    """Stretch the image so its 1st-99th luminance percentiles span 0-255 (common camera-app step)."""
    gray = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    if hi - lo < 1.0:
        return img
    return np.clip((img.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def rms_contrast(img):
    """Standard deviation of luminance on the 0-255 scale."""
    gray = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return float(gray.std())
