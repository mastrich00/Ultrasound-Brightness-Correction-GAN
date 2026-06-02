"""Geometry helpers for gain/TGC modeling.

This module centralizes linear and curved probe geometry logic so model,
training, and evaluation can share consistent rendering behavior.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def resolve_odd_kernel(requested: Optional[int], fallback: int) -> int:
    k = int(fallback if requested is None else requested)
    if k < 1:
        return 1
    if k % 2 == 0:
        k += 1
    return k


def linear_depth_map(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    depth = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype).view(
        1, 1, height, 1
    )
    return depth.expand(batch_size, 1, height, width)


def _ensure_map_4d(
    tensor: torch.Tensor,
    *,
    target_hw: Optional[Tuple[int, int]] = None,
    mode: str = "bilinear",
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    x = tensor
    if x.dim() == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.dim() == 3:
        x = x.unsqueeze(1)
    elif x.dim() == 5 and x.shape[1] == 1:
        x = x[:, 0]
    if x.dim() != 4:
        raise RuntimeError(
            f"Expected map tensor with 2/3/4 dims, got {tuple(tensor.shape)}"
        )
    if device is not None or dtype is not None:
        x = x.to(
            device=device if device is not None else x.device,
            dtype=dtype if dtype is not None else x.dtype,
        )
    if target_hw is not None and x.shape[-2:] != target_hw:
        x = F.interpolate(
            x,
            size=target_hw,
            mode=mode,
            align_corners=False if mode != "nearest" else None,
        )
    return x


def _ensure_apex_xy(
    apex_xy: Optional[torch.Tensor],
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if apex_xy is None:
        return None
    x = apex_xy
    if x.dim() == 1:
        if x.numel() < 2:
            return None
        x = x[:2].view(1, 2)
    elif x.dim() == 2:
        if x.shape[-1] < 2:
            return None
        x = x[:, :2]
    else:
        x = x.reshape(x.shape[0], -1)
        if x.shape[-1] < 2:
            return None
        x = x[:, :2]
    x = x.to(device=device, dtype=dtype)
    if x.shape[0] == 1 and batch_size > 1:
        x = x.expand(batch_size, -1).contiguous()
    if x.shape[0] != batch_size:
        return None
    return x


def build_curved_content_mask(
    bad_center: torch.Tensor,
    good_center: Optional[torch.Tensor] = None,
    *,
    quantile: float = 0.08,
    smooth_kernel: int = 7,
    min_threshold: float = 1.0 / 255.0,
    dilate_kernel: int = 5,
    erode_kernel: int = 3,
) -> torch.Tensor:
    """Robustly estimate sector/cone content mask from image intensity."""
    bad = _ensure_map_4d(bad_center)
    if good_center is None:
        ref = bad
    else:
        good = _ensure_map_4d(
            good_center,
            target_hw=bad.shape[-2:],
            mode="bilinear",
            device=bad.device,
            dtype=bad.dtype,
        )
        ref = torch.maximum(bad, good)

    k_smooth = resolve_odd_kernel(smooth_kernel, 7)
    if k_smooth > 1:
        ref = F.avg_pool2d(ref, kernel_size=k_smooth, stride=1, padding=k_smooth // 2)

    q = float(min(0.5, max(0.01, quantile)))
    k_dilate = resolve_odd_kernel(dilate_kernel, 5)
    k_erode = resolve_odd_kernel(erode_kernel, 3)

    bsz, _, _, _ = ref.shape
    out = torch.zeros_like(ref)
    for bi in range(bsz):
        img = ref[bi, 0]
        pos = img[img > 0]
        if pos.numel() >= 32:
            thr = max(float(min_threshold), float(torch.quantile(pos, q).item()))
        else:
            thr = float(min_threshold)
        m = (img >= thr).float().unsqueeze(0).unsqueeze(0)
        if k_dilate > 1:
            m = F.max_pool2d(m, kernel_size=k_dilate, stride=1, padding=k_dilate // 2)
        if k_erode > 1:
            m = 1.0 - F.max_pool2d(
                1.0 - m, kernel_size=k_erode, stride=1, padding=k_erode // 2
            )
        if float(m.mean().item()) < 0.02:
            m = torch.ones_like(m)
        out[bi : bi + 1] = m
    return out.clamp(0.0, 1.0)


def estimate_apex_from_mask(cone_mask: torch.Tensor) -> torch.Tensor:
    """Estimate apex XY in pixel coordinates from a sector mask."""
    mask = _ensure_map_4d(cone_mask).clamp(0.0, 1.0)
    bsz, _, h, w = mask.shape
    m = mask > 0.5
    out = torch.zeros((bsz, 2), device=mask.device, dtype=mask.dtype)
    out[:, 0] = 0.5 * float(w - 1)
    out[:, 1] = -0.20 * float(h)

    for bi in range(bsz):
        valid = m[bi, 0]
        if int(valid.sum().item()) < 8:
            continue
        row_counts = valid.sum(dim=1)
        rows = torch.where(row_counts > 0)[0]
        if rows.numel() == 0:
            continue
        top = int(rows[0].item())
        mids = []
        top_stop = min(h - 1, top + 6)
        for r in range(top, top_stop + 1):
            cols = torch.where(valid[r])[0]
            if cols.numel() > 0:
                mids.append(cols.float().mean())
        if mids:
            x0 = torch.stack(mids).mean()
        else:
            x0 = torch.tensor(0.5 * float(w - 1), device=mask.device, dtype=mask.dtype)
        y0 = torch.tensor(
            float(top) - 0.20 * float(h), device=mask.device, dtype=mask.dtype
        )
        out[bi, 0] = x0
        out[bi, 1] = y0
    return out


def build_curved_depth_map(
    cone_mask: torch.Tensor,
    *,
    apex_xy: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build normalized radial-depth map in [0,1] using optional/provided apex."""
    mask = _ensure_map_4d(cone_mask).clamp(0.0, 1.0)
    bsz, _, h, w = mask.shape
    device = mask.device
    dtype = mask.dtype
    valid = mask > 0.5

    apex = _ensure_apex_xy(apex_xy, batch_size=bsz, device=device, dtype=dtype)
    if apex is None:
        apex = estimate_apex_from_mask(mask)

    yy = torch.arange(h, device=device, dtype=dtype).view(1, h, 1).expand(bsz, h, w)
    xx = torch.arange(w, device=device, dtype=dtype).view(1, 1, w).expand(bsz, h, w)
    fallback = (yy / max(1.0, float(h - 1))).clone()
    depth = fallback.clone()

    for bi in range(bsz):
        vb = valid[bi, 0]
        if int(vb.sum().item()) < 8:
            continue
        x0 = apex[bi, 0]
        y0 = apex[bi, 1]
        rr = torch.sqrt((xx[bi] - x0) ** 2 + (yy[bi] - y0) ** 2)
        vals = rr[vb]
        if vals.numel() < 8:
            continue
        r_min = vals.min()
        r_max = vals.max()
        if float((r_max - r_min).abs().item()) < 1e-6:
            continue
        depth[bi] = ((rr - r_min) / (r_max - r_min + 1e-6)).clamp(0.0, 1.0)
    return depth.unsqueeze(1), apex


def compute_curved_geometry(
    bad_center: torch.Tensor,
    good_center: Optional[torch.Tensor] = None,
    *,
    cone_mask: Optional[torch.Tensor] = None,
    depth_map: Optional[torch.Tensor] = None,
    apex_xy: Optional[torch.Tensor] = None,
    quantile: float = 0.08,
    smooth_kernel: int = 7,
    min_threshold: float = 1.0 / 255.0,
    dilate_kernel: int = 5,
    erode_kernel: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bad = _ensure_map_4d(bad_center)
    target_hw = bad.shape[-2:]
    device = bad.device
    dtype = bad.dtype

    if cone_mask is not None:
        c_mask = _ensure_map_4d(
            cone_mask, target_hw=target_hw, mode="nearest", device=device, dtype=dtype
        ).clamp(0.0, 1.0)
    else:
        c_mask = build_curved_content_mask(
            bad,
            good_center,
            quantile=quantile,
            smooth_kernel=smooth_kernel,
            min_threshold=min_threshold,
            dilate_kernel=dilate_kernel,
            erode_kernel=erode_kernel,
        )

    if depth_map is not None:
        d_map = _ensure_map_4d(
            depth_map, target_hw=target_hw, mode="bilinear", device=device, dtype=dtype
        ).clamp(0.0, 1.0)
        apex = _ensure_apex_xy(
            apex_xy, batch_size=bad.shape[0], device=device, dtype=dtype
        )
        if apex is None:
            apex = estimate_apex_from_mask(c_mask)
    else:
        d_map, apex = build_curved_depth_map(c_mask, apex_xy=apex_xy)

    return c_mask, d_map, apex


def radial_profile_from_map(
    map_2d: torch.Tensor,
    depth_2d: torch.Tensor,
    mask_2d: torch.Tensor,
    *,
    n_bins: int,
) -> torch.Tensor:
    n_bins = max(8, int(n_bins))
    valid = mask_2d > 0.5
    vals = map_2d[valid]
    if vals.numel() < 8:
        fill = float(map_2d.mean().item())
        return torch.full((n_bins,), fill, device=map_2d.device, dtype=map_2d.dtype)

    idx = (depth_2d[valid] * float(n_bins - 1)).round().long().clamp(0, n_bins - 1)
    sums = torch.zeros(n_bins, device=map_2d.device, dtype=map_2d.dtype)
    cnts = torch.zeros(n_bins, device=map_2d.device, dtype=map_2d.dtype)
    sums.scatter_add_(0, idx, vals)
    cnts.scatter_add_(0, idx, torch.ones_like(vals))
    profile = sums / cnts.clamp_min(1.0)

    valid_bins = cnts > 0
    if valid_bins.any():
        idx_valid = torch.where(valid_bins)[0]
        first = int(idx_valid[0].item())
        last = int(idx_valid[-1].item())
        profile[:first] = profile[first]
        for i in range(first + 1, last + 1):
            if float(cnts[i].item()) <= 0.0:
                profile[i] = profile[i - 1]
        profile[last + 1 :] = profile[last]
    else:
        profile.fill_(float(vals.mean().item()))

    k = max(3, n_bins // 10)
    if k % 2 == 0:
        k += 1
    if k > 1:
        profile = F.avg_pool1d(
            profile.view(1, 1, -1), kernel_size=k, stride=1, padding=k // 2
        ).view(-1)
    return profile


def reproject_radial_profile(
    profile: torch.Tensor, depth_2d: torch.Tensor
) -> torch.Tensor:
    n_bins = int(profile.numel())
    idx = (depth_2d * float(n_bins - 1)).round().long().clamp(0, n_bins - 1)
    return profile[idx]


def render_linear_profile_map(
    profile_1d: torch.Tensor, height: int, width: int
) -> torch.Tensor:
    """Render per-sample 1D profile into full map using image rows."""
    if profile_1d.dim() == 3 and profile_1d.shape[1] == 1:
        p = profile_1d
    elif profile_1d.dim() == 2:
        p = profile_1d.unsqueeze(1)
    else:
        raise RuntimeError(
            f"Expected profile shape [B,N] or [B,1,N], got {tuple(profile_1d.shape)}"
        )

    p = F.interpolate(p, size=height, mode="linear", align_corners=False)
    return p.unsqueeze(-1).expand(-1, 1, height, width)


def render_profile_from_depth_map(
    profile_1d: torch.Tensor, depth_map: torch.Tensor
) -> torch.Tensor:
    """Render 1D profile into map using normalized depth coordinates."""
    dmap = _ensure_map_4d(depth_map).clamp(0.0, 1.0)
    if profile_1d.dim() == 3 and profile_1d.shape[1] == 1:
        p = profile_1d
    elif profile_1d.dim() == 2:
        p = profile_1d.unsqueeze(1)
    else:
        raise RuntimeError(
            f"Expected profile shape [B,N] or [B,1,N], got {tuple(profile_1d.shape)}"
        )

    bsz, _, h, w = dmap.shape
    if p.shape[0] != bsz:
        raise RuntimeError(
            f"Batch mismatch between profile and depth map: {p.shape[0]} vs {bsz}"
        )

    bins = p.shape[-1]
    idxf = dmap[:, 0] * float(bins - 1)
    idx0 = torch.floor(idxf).long().clamp(0, bins - 1)
    idx1 = (idx0 + 1).clamp(0, bins - 1)
    w1 = (idxf - idx0.float()).clamp(0.0, 1.0)
    w0 = 1.0 - w1

    flat0 = idx0.view(bsz, -1)
    flat1 = idx1.view(bsz, -1)
    p_vals = p[:, 0]
    v0 = torch.gather(p_vals, dim=1, index=flat0)
    v1 = torch.gather(p_vals, dim=1, index=flat1)
    out = (w0.view(bsz, -1) * v0 + w1.view(bsz, -1) * v1).view(bsz, 1, h, w)
    return out


__all__ = [
    "build_curved_content_mask",
    "build_curved_depth_map",
    "compute_curved_geometry",
    "linear_depth_map",
    "radial_profile_from_map",
    "render_linear_profile_map",
    "render_profile_from_depth_map",
    "reproject_radial_profile",
    "resolve_odd_kernel",
]
