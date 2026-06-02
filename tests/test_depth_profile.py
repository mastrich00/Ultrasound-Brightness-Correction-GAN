from __future__ import annotations

import cv2
import numpy as np

from tgc_metrics import depth_profile_metrics


def test_flat_image_has_near_zero_log_slope() -> None:
    frame = np.full((64, 64), 0.5, dtype=np.float32)
    metrics = depth_profile_metrics(frame)
    assert abs(metrics["log_slope"]) < 1e-3


def test_positive_ramp_has_positive_log_slope() -> None:
    ramp = np.linspace(0.2, 0.8, 64, dtype=np.float32)[:, None]
    frame = np.repeat(ramp, 64, axis=1)
    metrics = depth_profile_metrics(frame)
    assert metrics["log_slope"] > 1e-3


def test_dark_mask_reduces_depth_profile_bias() -> None:
    ramp = np.linspace(0.2, 0.8, 96, dtype=np.float32)[:, None]
    base = np.repeat(ramp, 96, axis=1)
    corrupted = base.copy()

    mask = np.zeros_like(corrupted, dtype=np.uint8)
    cv2.rectangle(mask, (8, 18), (88, 34), 1, -1)
    corrupted[mask.astype(bool)] = 0.02

    base_slope = depth_profile_metrics(base)["log_slope"]
    unmasked_slope = depth_profile_metrics(corrupted)["log_slope"]
    masked_slope = depth_profile_metrics(corrupted, dark_mask=mask.astype(bool))["log_slope"]

    assert abs(masked_slope - base_slope) < abs(unmasked_slope - base_slope)
