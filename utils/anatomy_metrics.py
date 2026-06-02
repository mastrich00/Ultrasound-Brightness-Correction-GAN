"""Reusable anatomy-preservation metrics for paired ultrasound evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.ops import sobel_xy


def _as_bchw(x: torch.Tensor, *, name: str) -> torch.Tensor:
    """Normalize grayscale tensor input to [B, 1, H, W]."""
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x)!r}")
    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        x = x.unsqueeze(1)
    elif x.ndim == 4:
        pass
    else:
        raise ValueError(
            f"{name} must have 2, 3, or 4 dims, got shape={tuple(x.shape)}"
        )

    if x.shape[1] != 1:
        # Keep grayscale semantics even if a multi-channel tensor is provided.
        x = x.mean(dim=1, keepdim=True)

    if not torch.is_floating_point(x):
        x = x.float()
    return x


def _prepare_mask(mask: torch.Tensor | None, ref: torch.Tensor) -> torch.Tensor:
    """Prepare a float mask broadcastable to ref [B,1,H,W]."""
    if mask is None:
        return torch.ones_like(ref)

    m = _as_bchw(mask, name="mask").to(device=ref.device, dtype=ref.dtype)

    if m.shape[0] == 1 and ref.shape[0] > 1:
        m = m.expand(ref.shape[0], -1, -1, -1)
    if m.shape[0] != ref.shape[0]:
        raise ValueError(
            f"mask batch size {m.shape[0]} does not match ref batch size {ref.shape[0]}"
        )
    if m.shape[-2:] != ref.shape[-2:]:
        raise ValueError(
            f"mask spatial shape {tuple(m.shape[-2:])} does not match ref {tuple(ref.shape[-2:])}"
        )

    return m.clamp(0.0, 1.0)


def _resolve_odd_kernel(requested: int, fallback: int) -> int:
    k = int(fallback if requested is None else requested)
    if k < 1:
        return 1
    if k % 2 == 0:
        k += 1
    return k


def _gradient_magnitude(x: torch.Tensor, *, eps: float) -> torch.Tensor:
    gx, gy = sobel_xy(x)
    return torch.sqrt(gx.square() + gy.square() + eps)


def anatomy_focus_mask(
    primary_ref: torch.Tensor,
    secondary_ref: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    *,
    mode: str = "gradient_union",
    edge_quantile: float = 0.75,
    dilate_kernel: int = 5,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Build a tighter anatomy-focused ROI from paired ultrasound images.

    The default ``gradient_union`` mode keeps a dilated union of strong edges
    from both references inside the provided base mask. This concentrates
    anatomy metrics on structural regions instead of the full cone/background.
    """
    eps = max(float(eps), 1e-12)
    mode_l = str(mode).strip().lower()

    ref_a = _as_bchw(primary_ref, name="primary_ref")
    ref_b = (
        ref_a
        if secondary_ref is None
        else _as_bchw(secondary_ref, name="secondary_ref")
    )
    if ref_a.shape != ref_b.shape:
        raise ValueError(
            f"primary_ref shape {tuple(ref_a.shape)} must match secondary_ref shape {tuple(ref_b.shape)}"
        )

    base_mask = _prepare_mask(mask, ref_a)
    if mode_l in ("base", "eval", "mask_only", "none"):
        return base_mask
    if mode_l != "gradient_union":
        raise ValueError(
            f"Unsupported anatomy_focus_mask mode '{mode}'. Use 'gradient_union' or 'eval'."
        )

    q = float(min(0.98, max(0.50, edge_quantile)))
    k_dilate = _resolve_odd_kernel(dilate_kernel, 5)
    score = torch.maximum(
        _gradient_magnitude(ref_a, eps=eps),
        _gradient_magnitude(ref_b, eps=eps),
    )

    out = torch.zeros_like(base_mask)
    for bi in range(ref_a.shape[0]):
        base = base_mask[bi : bi + 1]
        valid = base[0, 0] > 0.5
        valid_count = int(valid.sum().item())
        if valid_count < 32:
            out[bi : bi + 1] = base
            continue

        vals = score[bi, 0][valid]
        if vals.numel() < 32:
            out[bi : bi + 1] = base
            continue

        thr = float(torch.quantile(vals, q).item())
        if thr <= eps:
            out[bi : bi + 1] = base
            continue

        focus = (score[bi : bi + 1] >= thr).to(dtype=base.dtype) * base
        if k_dilate > 1:
            focus = F.max_pool2d(
                focus, kernel_size=k_dilate, stride=1, padding=k_dilate // 2
            )
        focus = focus * base

        min_pixels = max(32.0, 0.01 * float(valid_count))
        if float(focus.sum().item()) < min_pixels:
            focus = base
        out[bi : bi + 1] = focus

    return out.clamp(0.0, 1.0)


def anatomy_gradcorr(
    pred: torch.Tensor,
    ref: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    weight_edges: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Sobel-gradient anatomy preservation score (higher is better).

    Computes per-pixel cosine similarity between normalized gradient vectors,
    then averages within the valid mask. Optionally weights by reference
    gradient magnitude so stronger anatomical edges contribute more.
    """
    eps = max(float(eps), 1e-12)
    pred4 = _as_bchw(pred, name="pred")
    ref4 = _as_bchw(ref, name="ref")
    if pred4.shape != ref4.shape:
        raise ValueError(
            f"pred shape {tuple(pred4.shape)} must match ref shape {tuple(ref4.shape)}"
        )

    mask4 = _prepare_mask(mask, ref4)

    gx_pred, gy_pred = sobel_xy(pred4)
    gx_ref, gy_ref = sobel_xy(ref4)

    ref_mag = torch.sqrt(gx_ref.square() + gy_ref.square())
    pred_norm = torch.sqrt(gx_pred.square() + gy_pred.square() + eps)
    ref_norm = torch.sqrt(gx_ref.square() + gy_ref.square() + eps)
    ux_pred = gx_pred / pred_norm
    uy_pred = gy_pred / pred_norm
    ux_ref = gx_ref / ref_norm
    uy_ref = gy_ref / ref_norm

    cosine = (ux_pred * ux_ref + uy_pred * uy_ref).clamp(min=-1.0, max=1.0)
    if weight_edges:
        weights = ref_mag * mask4
    else:
        weights = mask4

    b = cosine.shape[0]
    cosine_flat = cosine.reshape(b, -1)
    weights_flat = weights.reshape(b, -1)

    den = weights_flat.sum(dim=1)
    num = (cosine_flat * weights_flat).sum(dim=1)
    fallback = torch.ones_like(den)
    per_sample = torch.where(den > eps, num / (den + eps), fallback)
    return per_sample.mean()


def _nmi_from_vectors(
    a: torch.Tensor, b: torch.Tensor, bins: int, eps: float
) -> torch.Tensor:
    """Compute normalized mutual information from two 1D vectors."""
    if a.numel() < 8 or b.numel() < 8:
        return a.new_tensor(1.0)

    bins = max(8, int(bins))
    a = a.clamp(0.0, 1.0)
    b = b.clamp(0.0, 1.0)

    idx_a = torch.clamp((a * (bins - 1)).long(), 0, bins - 1)
    idx_b = torch.clamp((b * (bins - 1)).long(), 0, bins - 1)
    joint_idx = idx_a * bins + idx_b

    counts = (
        torch.bincount(joint_idx, minlength=bins * bins)
        .reshape(bins, bins)
        .to(dtype=a.dtype)
    )
    pxy = counts / (counts.sum() + eps)
    px = pxy.sum(dim=1, keepdim=True)
    py = pxy.sum(dim=0, keepdim=True)
    pxpy = px @ py

    nz = pxy > 0
    mi = (pxy[nz] * torch.log((pxy[nz] + eps) / (pxpy[nz] + eps))).sum()
    hx = -(px[px > 0] * torch.log(px[px > 0] + eps)).sum()
    hy = -(py[py > 0] * torch.log(py[py > 0] + eps)).sum()
    den = hx + hy
    if float(den.item()) <= eps:
        return a.new_tensor(1.0)
    nmi = (2.0 * mi) / den
    return nmi.clamp(min=0.0, max=1.0)


def anatomy_nmi(
    pred: torch.Tensor,
    ref: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    bins: int = 64,
    mode: str = "intensity",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Anatomy-aware normalized mutual information (higher is better).

    mode='intensity': NMI on masked raw intensities.
    mode='gradient' : NMI on masked Sobel gradient magnitudes.
    """
    eps = max(float(eps), 1e-12)
    mode_l = str(mode).strip().lower()
    if mode_l not in ("intensity", "gradient"):
        raise ValueError(
            f"Unsupported anatomy_nmi mode '{mode}'. Use 'intensity' or 'gradient'."
        )

    pred4 = _as_bchw(pred, name="pred")
    ref4 = _as_bchw(ref, name="ref")
    if pred4.shape != ref4.shape:
        raise ValueError(
            f"pred shape {tuple(pred4.shape)} must match ref shape {tuple(ref4.shape)}"
        )

    mask4 = _prepare_mask(mask, ref4)
    valid = mask4 > 0.5

    if mode_l == "gradient":
        gx_pred, gy_pred = sobel_xy(pred4)
        gx_ref, gy_ref = sobel_xy(ref4)
        pred_vals = torch.sqrt(gx_pred.square() + gy_pred.square() + eps)
        ref_vals = torch.sqrt(gx_ref.square() + gy_ref.square() + eps)
        scale = torch.maximum(
            pred_vals.amax(dim=(-2, -1), keepdim=True),
            ref_vals.amax(dim=(-2, -1), keepdim=True),
        )
        pred_vals = pred_vals / (scale + eps)
        ref_vals = ref_vals / (scale + eps)
    else:
        pred_vals = pred4.clamp(0.0, 1.0)
        ref_vals = ref4.clamp(0.0, 1.0)

    sample_scores = []
    for bi in range(pred4.shape[0]):
        v = valid[bi, 0]
        if int(v.sum().item()) < 8:
            sample_scores.append(pred4.new_tensor(1.0))
            continue
        pa = pred_vals[bi, 0][v]
        rb = ref_vals[bi, 0][v]
        sample_scores.append(_nmi_from_vectors(pa, rb, bins=int(bins), eps=eps))

    if not sample_scores:
        return pred4.new_tensor(1.0)
    return torch.stack(sample_scores).mean()
