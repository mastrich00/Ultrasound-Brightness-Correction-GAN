from __future__ import annotations

import torch

from train import _gain_profile_shape_metrics


def test_gain_profile_shape_metrics_detect_curvature_mismatch() -> None:
    h, w = 96, 96
    yy = torch.linspace(0.0, 1.0, steps=h).view(1, 1, h, 1).expand(1, 1, h, w)
    gt = 0.8 + 0.5 * (yy - 0.5).pow(2)
    pred_same = gt.clone()
    pred_flat = torch.full_like(gt, float(gt.mean().item()))
    mask = torch.ones_like(gt)

    cfg = {"train": {"tgc_geometry": "linear"}}
    same = _gain_profile_shape_metrics(cfg, pred_same, gt, mask, depth_map=None, n_bins=48)
    flat = _gain_profile_shape_metrics(cfg, pred_flat, gt, mask, depth_map=None, n_bins=48)

    assert same["profile_err"] < 1e-6
    assert same["profile_slope_err"] < 1e-6
    assert same["profile_curv_err"] < 1e-6
    assert flat["profile_err"] > same["profile_err"]
    assert flat["profile_slope_err"] > same["profile_slope_err"]
    assert flat["profile_curv_err"] > same["profile_curv_err"]
