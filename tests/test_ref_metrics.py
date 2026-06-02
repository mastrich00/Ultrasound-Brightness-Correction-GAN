from __future__ import annotations

import cv2
import numpy as np

from tgc_metrics import evaluate_frame_with_options


def _make_base_frame(size: int = 128) -> np.ndarray:
    yy = np.linspace(0.2, 0.85, size, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    frame = (0.7 * yy + 0.3 * xx).astype(np.float32)
    frame = np.clip(frame, 0.0, 1.0)
    cv2.circle(frame, (size // 2, size // 3), size // 8, 0.05, -1)
    return frame


def test_reference_nmi_and_cwssim_rank_identical_above_perturbed() -> None:
    base = _make_base_frame()
    perturbed = cv2.GaussianBlur(base, (0, 0), sigmaX=3.0, sigmaY=3.0)

    same = evaluate_frame_with_options(
        base,
        ref_frame=base,
        compute_niqe=False,
        compute_brisque=False,
    )
    diff = evaluate_frame_with_options(
        base,
        ref_frame=perturbed,
        compute_niqe=False,
        compute_brisque=False,
    )

    assert same["ref_nmi"] >= diff["ref_nmi"]
    assert same["ref_cwssim"] >= diff["ref_cwssim"]


def test_depth_binned_wasserstein_is_lower_for_closer_reference() -> None:
    rng = np.random.default_rng(5)
    base = _make_base_frame()
    close = np.clip(base + 0.01 * rng.standard_normal(base.shape), 0.0, 1.0).astype(np.float32)
    far = np.clip(1.0 - base, 0.0, 1.0).astype(np.float32)

    close_m = evaluate_frame_with_options(
        base,
        ref_frame=close,
        hist_bins=64,
        depth_bins=8,
        compute_niqe=False,
        compute_brisque=False,
    )
    far_m = evaluate_frame_with_options(
        base,
        ref_frame=far,
        hist_bins=64,
        depth_bins=8,
        compute_niqe=False,
        compute_brisque=False,
    )

    assert close_m["ref_hist_wasserstein_depth_mean"] < far_m["ref_hist_wasserstein_depth_mean"]
