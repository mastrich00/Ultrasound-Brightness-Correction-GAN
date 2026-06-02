from __future__ import annotations

import torch

from utils.gain_geometry import render_linear_profile_map, render_profile_from_depth_map


def test_linear_profile_render_is_row_based() -> None:
    profile = torch.tensor([[0.5, 1.0, 1.5]], dtype=torch.float32)  # [B,N]
    rendered = render_linear_profile_map(profile, height=9, width=7)
    assert tuple(rendered.shape) == (1, 1, 9, 7)

    # Row-based rendering: each row should be constant over columns.
    col0 = rendered[0, 0, :, 0]
    col5 = rendered[0, 0, :, 5]
    assert torch.allclose(col0, col5, atol=1e-6, rtol=1e-6)
    assert float(col0[-1].item()) > float(col0[0].item())


def test_radial_profile_render_uses_depth_map_bins() -> None:
    profile = torch.tensor([[0.8, 1.6]], dtype=torch.float32)  # 2 bins
    depth = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    depth[:, :, 2:, :] = 1.0

    rendered = render_profile_from_depth_map(profile, depth)
    assert tuple(rendered.shape) == (1, 1, 4, 4)
    assert torch.allclose(rendered[:, :, :2, :], torch.full((1, 1, 2, 4), 0.8), atol=1e-6, rtol=1e-6)
    assert torch.allclose(rendered[:, :, 2:, :], torch.full((1, 1, 2, 4), 1.6), atol=1e-6, rtol=1e-6)
