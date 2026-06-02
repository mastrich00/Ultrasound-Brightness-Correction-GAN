from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.anatomy_metrics import anatomy_focus_mask, anatomy_gradcorr, anatomy_nmi


def _make_structured_image(size: int = 64) -> torch.Tensor:
    img = torch.zeros(1, 1, size, size, dtype=torch.float32)
    img[:, :, size // 4 : (3 * size) // 4, size // 3 : (2 * size) // 3] = 1.0
    img[:, :, size // 2 - 2 : size // 2 + 2, :] = 0.5
    return img


def test_anatomy_gradcorr_is_high_for_identical_images() -> None:
    img = _make_structured_image()
    score = anatomy_gradcorr(img, img)
    assert float(score.item()) > 0.99


def test_anatomy_gradcorr_supports_2d_inputs() -> None:
    img = _make_structured_image()[0, 0]
    score = anatomy_gradcorr(img, img)
    assert float(score.item()) > 0.99


def test_anatomy_gradcorr_drops_for_shifted_structure() -> None:
    ref = _make_structured_image()
    shifted = torch.roll(ref, shifts=3, dims=-1)
    score_same = anatomy_gradcorr(ref, ref)
    score_shift = anatomy_gradcorr(shifted, ref)
    assert float(score_shift.item()) < float(score_same.item())


def test_anatomy_gradcorr_drops_for_blurred_structure() -> None:
    ref = _make_structured_image()
    blurred = F.avg_pool2d(ref, kernel_size=5, stride=1, padding=2)
    score_same = anatomy_gradcorr(ref, ref)
    score_blur = anatomy_gradcorr(blurred, ref)
    assert float(score_blur.item()) < float(score_same.item())


def test_anatomy_gradcorr_drops_for_edge_direction_change() -> None:
    ramp = torch.linspace(0.0, 1.0, steps=64, dtype=torch.float32).view(1, 1, 1, 64).expand(1, 1, 64, 64)
    inverted = 1.0 - ramp
    score = anatomy_gradcorr(inverted, ramp, weight_edges=True)
    assert float(score.item()) < 0.2


def test_anatomy_gradcorr_masking_works() -> None:
    ref = _make_structured_image()
    pred = ref.clone()
    w = ref.shape[-1]
    pred[:, :, :, w // 2 :] = 1.0 - pred[:, :, :, w // 2 :]

    mask_left = torch.zeros_like(ref)
    mask_left[:, :, :, : w // 2] = 1.0

    score_full = anatomy_gradcorr(pred, ref)
    score_masked = anatomy_gradcorr(pred, ref, mask=mask_left)
    assert float(score_masked.item()) > float(score_full.item())


def test_anatomy_gradcorr_flat_images_are_finite_and_weighted_fallback_is_one() -> None:
    flat = torch.zeros(1, 1, 48, 48, dtype=torch.float32)
    score_weighted = anatomy_gradcorr(flat, flat, weight_edges=True)
    score_unweighted = anatomy_gradcorr(flat, flat, weight_edges=False)
    assert torch.isfinite(score_weighted)
    assert torch.isfinite(score_unweighted)
    assert abs(float(score_weighted.item()) - 1.0) < 1e-6


def test_anatomy_gradcorr_batched_matches_mean_of_samples() -> None:
    ref = _make_structured_image()
    shifted = torch.roll(ref, shifts=2, dims=-2)
    batch_pred = torch.cat([ref, shifted], dim=0)
    batch_ref = torch.cat([ref, ref], dim=0)

    batch_score = anatomy_gradcorr(batch_pred, batch_ref)
    s0 = anatomy_gradcorr(ref, ref)
    s1 = anatomy_gradcorr(shifted, ref)
    expected = 0.5 * (s0 + s1)
    assert abs(float(batch_score.item()) - float(expected.item())) < 1e-6


def test_anatomy_nmi_intensity_identical_above_perturbed() -> None:
    gen = torch.Generator().manual_seed(0)
    ref = torch.rand(1, 1, 64, 64, generator=gen)
    perturbed = F.avg_pool2d(ref, kernel_size=7, stride=1, padding=3)

    same = anatomy_nmi(ref, ref, mode="intensity")
    diff = anatomy_nmi(perturbed, ref, mode="intensity")
    assert float(same.item()) > float(diff.item())


def test_anatomy_nmi_gradient_identical_above_perturbed() -> None:
    ref = _make_structured_image()
    perturbed = F.avg_pool2d(ref, kernel_size=7, stride=1, padding=3)

    same = anatomy_nmi(ref, ref, mode="gradient")
    diff = anatomy_nmi(perturbed, ref, mode="gradient")
    assert float(same.item()) > float(diff.item())


def test_anatomy_nmi_masking_works() -> None:
    gen = torch.Generator().manual_seed(1)
    ref = torch.rand(1, 1, 64, 64, generator=gen)
    pred = ref.clone()
    w = ref.shape[-1]
    pred[:, :, :, w // 2 :] = torch.rand(1, 1, 64, w - (w // 2), generator=gen)

    mask_left = torch.zeros_like(ref)
    mask_left[:, :, :, : w // 2] = 1.0

    full = anatomy_nmi(pred, ref, mode="intensity")
    masked = anatomy_nmi(pred, ref, mask=mask_left, mode="intensity")
    assert float(masked.item()) > float(full.item())


def test_anatomy_nmi_flat_images_are_finite() -> None:
    flat = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    score_intensity = anatomy_nmi(flat, flat, mode="intensity")
    score_gradient = anatomy_nmi(flat, flat, mode="gradient")
    assert torch.isfinite(score_intensity)
    assert torch.isfinite(score_gradient)
    assert abs(float(score_intensity.item()) - 1.0) < 1e-6
    assert abs(float(score_gradient.item()) - 1.0) < 1e-6


def test_anatomy_focus_mask_can_return_base_mask() -> None:
    ref = _make_structured_image()
    base = torch.ones_like(ref)
    focus = anatomy_focus_mask(ref, ref, mask=base, mode="eval")
    assert torch.allclose(focus, base)


def test_anatomy_focus_mask_prefers_structural_regions() -> None:
    ref = _make_structured_image()
    base = torch.ones_like(ref)
    focus = anatomy_focus_mask(
        ref,
        ref,
        mask=base,
        mode="gradient_union",
        edge_quantile=0.90,
        dilate_kernel=1,
    )

    assert float(focus.sum().item()) <= float(base.sum().item())
    assert float((focus * ref).sum().item()) > 0.0


def test_anatomy_focus_mask_falls_back_to_base_on_flat_images() -> None:
    flat = torch.zeros(1, 1, 64, 64, dtype=torch.float32)
    base = torch.ones_like(flat)
    focus = anatomy_focus_mask(flat, flat, mask=base, mode="gradient_union")
    assert torch.allclose(focus, base)
