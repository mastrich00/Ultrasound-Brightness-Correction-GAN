from __future__ import annotations

import cv2
import numpy as np

from tgc_metrics import detect_dark_regions


def test_dark_mask_covers_central_ellipse_and_removes_tiny_speckles() -> None:
    frame = np.full((128, 128), 0.75, dtype=np.float32)
    expected = np.zeros_like(frame, dtype=np.uint8)
    cv2.ellipse(expected, (64, 34), (20, 12), 0, 0, 360, 1, -1)
    frame[expected.astype(bool)] = 0.03

    speckles = [(5, 5), (8, 12), (20, 100), (118, 7)]
    for y, x in speckles:
        frame[y, x] = 0.01

    detected = detect_dark_regions(frame, method="otsu", min_area_px=80)

    expected_mask = expected.astype(bool)
    coverage = float(detected[expected_mask].mean())
    assert coverage > 0.7

    for y, x in speckles:
        assert not detected[y, x]
