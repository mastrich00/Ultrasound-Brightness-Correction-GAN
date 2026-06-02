from __future__ import annotations

import torch

from models.geogain import GeoGainNet


def _make_sector_mask(h: int, w: int) -> torch.Tensor:
    yy = torch.arange(h).view(h, 1).expand(h, w).float()
    xx = torch.arange(w).view(1, w).expand(h, w).float()
    apex_x = 0.5 * (w - 1)
    apex_y = -0.20 * h
    cone = (torch.abs(xx - apex_x) <= 0.85 * (yy - apex_y)).float()
    return cone.view(1, 1, h, w)


def test_geogain_forward_shapes_and_strict_path() -> None:
    torch.manual_seed(0)
    model = GeoGainNet(
        in_ch=2,
        win=5,
        base_ch=16,
        width_mult=0.75,
        tgc_geometry="linear",
        strict_gain_path=True,
        profile_bins=32,
    ).eval()
    frames = torch.rand(2, 5, 2, 48, 64)

    pred, aux = model(frames)
    assert tuple(pred.shape) == (2, 1, 48, 64)
    assert "gain" in aux
    assert tuple(aux["gain"].shape) == (2, 1, 48, 64)
    assert tuple(aux["gain_log_profile_1d"].shape) == (2, 1, 32)

    expected = (frames[:, frames.shape[1] // 2, :1] * aux["gain"]).clamp(0.0, 1.0)
    assert torch.allclose(pred, expected, atol=1e-6, rtol=1e-6)


def test_geogain_curved_geometry_metadata_and_fallback() -> None:
    torch.manual_seed(1)
    h, w = 64, 64
    model = GeoGainNet(
        in_ch=1,
        win=5,
        base_ch=16,
        width_mult=0.75,
        tgc_geometry="curved",
        strict_gain_path=True,
        profile_bins=40,
    ).eval()
    frames = torch.rand(1, 5, 1, h, w)
    mask = _make_sector_mask(h, w)
    depth = torch.linspace(0.0, 1.0, steps=h).view(1, 1, h, 1).expand(1, 1, h, w)

    pred_m, aux_m = model(frames, geometry={"cone_mask": mask, "depth_map": depth})
    assert tuple(pred_m.shape) == (1, 1, h, w)
    assert "gain_cone_mask" in aux_m
    assert "gain_depth_map" in aux_m
    assert torch.allclose(aux_m["gain_cone_mask"], mask, atol=1e-6, rtol=1e-6)
    assert torch.allclose(aux_m["gain_depth_map"], depth, atol=1e-6, rtol=1e-6)

    outside = mask < 0.5
    if outside.any():
        outside_gain = aux_m["gain"][outside]
        assert float(torch.max(torch.abs(outside_gain - 1.0)).item()) < 1e-6

    _, aux_fallback = model(frames)
    assert "gain_cone_mask" in aux_fallback
    assert "gain_depth_map" in aux_fallback
