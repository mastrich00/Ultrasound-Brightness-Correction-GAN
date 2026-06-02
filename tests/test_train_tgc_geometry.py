from __future__ import annotations

import torch

from train import _build_gain_supervision_target, _compute_reconstruction_and_gain_losses


def _base_cfg(tgc_geometry: str) -> dict:
    return {
        "train": {
            "tgc_geometry": tgc_geometry,
            "l1_weight": 0.0,
            "ssim_weight": 0.0,
            "intensity_only": True,
            "gain_weight": 1.0,
            "gain_tv_weight": 0.0,
            "gain_tv_lateral_weight": 1.0,
            "gain_tv_depth_weight": 1.0,
            "gain_masked": True,
            "gain_target_depth_blend": 0.7,
            "gain_target_lowpass_kernel": 1,
            "gain_min": 0.0,
            "gain_max": 10.0,
            "curved_mask_quantile": 0.08,
            "curved_mask_smooth_kernel": 5,
            "curved_mask_dilate_kernel": 5,
            "curved_mask_erode_kernel": 3,
        },
        "loss": {"patch_size": 16},
    }


def test_linear_gain_target_matches_existing_vertical_blend() -> None:
    torch.manual_seed(4)
    cfg = _base_cfg("linear")
    bad = torch.rand(2, 1, 24, 32) * 0.9 + 0.05
    good = torch.rand(2, 1, 24, 32) * 0.9 + 0.05

    out = _build_gain_supervision_target(cfg, bad, good, eps=1e-6)

    raw = (good / (bad + 1e-6)).clamp(min=cfg["train"]["gain_min"], max=cfg["train"]["gain_max"])
    depth = raw.mean(dim=-1, keepdim=True)
    blend = cfg["train"]["gain_target_depth_blend"]
    expected = blend * depth.expand_as(raw) + (1.0 - blend) * raw
    expected = expected.clamp(min=cfg["train"]["gain_min"], max=cfg["train"]["gain_max"])
    assert torch.allclose(out, expected, atol=1e-5, rtol=1e-5)


def test_curved_gain_supervision_ignores_black_corners() -> None:
    H, W = 64, 64
    yy = torch.arange(H).view(H, 1).expand(H, W).float()
    xx = torch.arange(W).view(1, W).expand(H, W).float()
    apex_x = 0.5 * (W - 1)
    apex_y = -0.20 * H
    cone = torch.abs(xx - apex_x) <= 0.85 * (yy - apex_y)

    bad = torch.zeros(1, 1, H, W)
    good = torch.zeros(1, 1, H, W)
    bad[0, 0, cone] = 0.5
    good[0, 0, cone] = 0.5
    enh = bad.clone()

    gain_pred = torch.ones(1, 1, H, W)
    gain_pred[0, 0, ~cone] = 1.4  # error only in black corners
    aux = {"gain": gain_pred}
    mask_norm = torch.ones_like(bad)

    cfg_curved = _base_cfg("curved")
    cfg_curved["train"]["curved_mask_dilate_kernel"] = 1
    cfg_curved["train"]["curved_mask_erode_kernel"] = 1
    cfg_curved["train"]["curved_mask_quantile"] = 0.20
    cfg_linear = _base_cfg("linear")

    _, _, g_gain_curved, _ = _compute_reconstruction_and_gain_losses(
        cfg_curved, enh, bad, good, aux, mask_norm
    )
    _, _, g_gain_linear, _ = _compute_reconstruction_and_gain_losses(
        cfg_linear, enh, bad, good, aux, mask_norm
    )

    assert float(g_gain_curved.item()) < 5e-3
    assert float(g_gain_linear.item()) > 0.05
