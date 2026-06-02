"""Fast geometry-aware gain-first generator for ultrasound correction."""

from __future__ import annotations

import math
from typing import Dict, Optional, TypeAlias

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.gain_geometry import (
    compute_curved_geometry,
    render_linear_profile_map,
    render_profile_from_depth_map,
)

TensorDict: TypeAlias = Dict[str, torch.Tensor]
ProfileRenderResult: TypeAlias = tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]


def _make_divisible(v: float, divisor: int = 8) -> int:
    vv = int(v + divisor / 2) // divisor * divisor
    return max(divisor, vv)


class _ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size,
                stride=stride,
                padding=pad,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DSBlock(nn.Module):
    """Depthwise-separable mobile block with residual when shapes match."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        stride: int = 1,
        expand_ratio: float = 2.0,
    ):
        super().__init__()
        mid_ch = _make_divisible(in_ch * expand_ratio, 8)
        self.use_res = stride == 1 and in_ch == out_ch
        self.expand = _ConvBNAct(in_ch, mid_ch, kernel_size=1, stride=1)
        self.dw = _ConvBNAct(mid_ch, mid_ch, kernel_size=3, stride=stride, groups=mid_ch)
        self.pw = nn.Sequential(
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.expand(x)
        y = self.dw(y)
        y = self.pw(y)
        if self.use_res:
            y = y + x
        return self.act(y)


class GeoGainNet(nn.Module):
    """Fast gain-first architecture with geometry-aware profile rendering."""

    def __init__(
        self,
        *,
        in_ch: int = 1,
        win: int = 5,
        base_ch: int = 24,
        width_mult: float = 1.0,
        gain_min: float = 0.6,
        gain_max: float = 1.6,
        tgc_geometry: str = "linear",
        strict_gain_path: bool = True,
        profile_bins: int = 8,
        residual_downsample: int = 8,
        log_gain_min: float = -0.6,
        log_gain_max: float = 0.6,
        residual_log_gain_max: float = 0.20,
        non_strict_refine: bool = False,
        refine_scale: float = 0.02,
        curved_mask_quantile: float = 0.08,
        curved_mask_smooth_kernel: int = 7,
        curved_mask_min_threshold: float = 1.0 / 255.0,
        curved_mask_dilate_kernel: int = 5,
        curved_mask_erode_kernel: int = 3,
    ):
        super().__init__()
        self.in_ch = int(max(1, in_ch))
        self.win = int(max(1, win))
        self.input_ch = int(self.in_ch * self.win)
        self.gain_min = float(min(gain_min, gain_max))
        self.gain_max = float(max(gain_min, gain_max))
        self.tgc_geometry = (
            "curved"
            if str(tgc_geometry).strip().lower() == "curved"
            else "linear"
        )
        self.strict_gain_path = bool(strict_gain_path)
        self.profile_bins = int(max(8, profile_bins))
        self.residual_downsample = int(max(1, residual_downsample))

        self.log_gain_min = float(min(log_gain_min, log_gain_max))
        self.log_gain_max = float(max(log_gain_min, log_gain_max))
        self.residual_log_gain_max = float(max(0.0, residual_log_gain_max))
        self.non_strict_refine = bool(non_strict_refine)
        self.refine_scale = float(max(0.0, refine_scale))

        self.curved_mask_quantile = float(curved_mask_quantile)
        self.curved_mask_smooth_kernel = int(curved_mask_smooth_kernel)
        self.curved_mask_min_threshold = float(curved_mask_min_threshold)
        self.curved_mask_dilate_kernel = int(curved_mask_dilate_kernel)
        self.curved_mask_erode_kernel = int(curved_mask_erode_kernel)

        c1 = _make_divisible(base_ch * width_mult, 8)
        c2 = _make_divisible(c1 * 1.5, 8)
        c3 = _make_divisible(c2 * 1.5, 8)
        c4 = _make_divisible(c3 * 1.25, 8)
        head_ch = _make_divisible(max(16.0, c4 / 2.0), 8)

        self.stem = _ConvBNAct(self.input_ch, c1, kernel_size=3, stride=2)
        self.enc1 = _DSBlock(c1, c2, stride=1, expand_ratio=2.0)
        self.enc2 = _DSBlock(c2, c3, stride=2, expand_ratio=2.0)
        self.enc3 = _DSBlock(c3, c4, stride=2, expand_ratio=2.0)
        self.enc4 = _DSBlock(c4, c4, stride=1, expand_ratio=2.0)

        self.global_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c4, head_ch, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_ch, 1, kernel_size=1, bias=True),
        )
        self.profile_reduce = nn.Conv2d(c4, head_ch, kernel_size=1, bias=True)
        self.profile_head = nn.Conv1d(head_ch, 1, kernel_size=1, bias=True)
        self.residual_head = nn.Sequential(
            nn.Conv2d(c4, head_ch, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(head_ch, 1, kernel_size=3, padding=1, bias=True),
        )

        self.refine_head: Optional[nn.Module] = None
        if self.non_strict_refine:
            self.refine_head = nn.Sequential(
                nn.Conv2d(c4, head_ch, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(head_ch, 1, kernel_size=3, padding=1, bias=True),
            )

    def _select_window(self, frames: torch.Tensor) -> torch.Tensor:
        bsz, t, c, h, w = frames.shape
        if t == self.win:
            return frames
        if t > self.win:
            start = max(0, (t - self.win) // 2)
            return frames[:, start : start + self.win]

        # Pad temporally with edge frames if input window is shorter than training win.
        pad_left = (self.win - t) // 2
        pad_right = self.win - t - pad_left
        left = frames[:, :1].expand(bsz, pad_left, c, h, w) if pad_left > 0 else frames[:, :0]
        right = frames[:, -1:].expand(bsz, pad_right, c, h, w) if pad_right > 0 else frames[:, :0]
        return torch.cat([left, frames, right], dim=1)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)
        return x

    def _predict_profile_logits(self, feat: torch.Tensor) -> torch.Tensor:
        # [B,C,Hf,Wf] -> [B,1,bins]
        prof = self.profile_reduce(feat).mean(dim=-1)
        prof = F.adaptive_avg_pool1d(prof, self.profile_bins)
        prof = self.profile_head(prof)
        return prof

    def _render_profile(
        self,
        profile_logits: torch.Tensor,
        *,
        center: torch.Tensor,
        geometry: Optional[TensorDict],
    ) -> ProfileRenderResult:
        _, _, h, w = center.shape
        profile_1d = profile_logits.squeeze(1)
        cone_mask = None
        depth_map = None
        apex_xy = None

        if self.tgc_geometry == "curved":
            cone_in = None if geometry is None else geometry.get("cone_mask")
            depth_in = None if geometry is None else geometry.get("depth_map")
            apex_in = None if geometry is None else geometry.get("apex_xy")
            cone_mask, depth_map, apex_xy = compute_curved_geometry(
                center,
                center,
                cone_mask=cone_in,
                depth_map=depth_in,
                apex_xy=apex_in,
                quantile=self.curved_mask_quantile,
                smooth_kernel=self.curved_mask_smooth_kernel,
                min_threshold=self.curved_mask_min_threshold,
                dilate_kernel=self.curved_mask_dilate_kernel,
                erode_kernel=self.curved_mask_erode_kernel,
            )
            profile_map = render_profile_from_depth_map(profile_1d, depth_map)
            return profile_map, cone_mask, depth_map, apex_xy

        profile_map = render_linear_profile_map(profile_1d, h, w)
        return profile_map, cone_mask, depth_map, apex_xy

    def _residual_lowres_size(self, h: int, w: int) -> tuple[int, int]:
        target_h = max(1, int(math.ceil(float(h) / float(self.residual_downsample))))
        target_w = max(1, int(math.ceil(float(w) / float(self.residual_downsample))))
        return target_h, target_w

    def _predict_log_residual(
        self,
        feat: torch.Tensor,
        *,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = size
        target_h, target_w = self._residual_lowres_size(h, w)

        log_residual_low = self.residual_head(feat)
        log_residual_low = F.adaptive_avg_pool2d(
            log_residual_low,
            output_size=(target_h, target_w),
        )
        log_residual_low = log_residual_low.clamp(
            min=-self.residual_log_gain_max,
            max=self.residual_log_gain_max,
        )
        log_residual = F.interpolate(
            log_residual_low,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        return log_residual, log_residual_low

    def _apply_refinement(
        self,
        feat: torch.Tensor,
        corrected_gain: torch.Tensor,
        *,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.strict_gain_path or self.refine_head is None:
            corrected = corrected_gain
            residual_refine = torch.zeros_like(corrected_gain)
            return corrected, residual_refine

        h, w = size
        refine = self.refine_head(feat)
        refine = F.interpolate(
            refine,
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        residual_refine = torch.tanh(refine) * self.refine_scale
        corrected = (corrected_gain + residual_refine).clamp(0.0, 1.0)
        return corrected, residual_refine

    def _build_aux(
        self,
        *,
        gain_map: torch.Tensor,
        log_gain: torch.Tensor,
        log_global: torch.Tensor,
        log_profile_map: torch.Tensor,
        log_profile_1d: torch.Tensor,
        log_residual: torch.Tensor,
        log_residual_low: torch.Tensor,
        residual_refine: torch.Tensor,
        cone_mask: Optional[torch.Tensor],
        depth_map: Optional[torch.Tensor],
        apex_xy: Optional[torch.Tensor],
    ) -> TensorDict:
        aux: TensorDict = {
            "gain": gain_map,
            "gain_log": log_gain,
            "gain_log_global": log_global,
            "gain_log_profile": log_profile_map,
            "gain_log_profile_1d": log_profile_1d,
            "gain_log_residual": log_residual,
            "gain_log_residual_lowres": log_residual_low,
            "residual": residual_refine,
        }
        if cone_mask is not None:
            aux["gain_cone_mask"] = cone_mask
        if depth_map is not None:
            aux["gain_depth_map"] = depth_map
        if apex_xy is not None:
            aux["gain_apex_xy"] = apex_xy
        return aux

    def forward(
        self,
        frames: torch.Tensor,
        geometry: Optional[TensorDict] = None,
    ) -> tuple[torch.Tensor, TensorDict]:
        if frames.dim() != 5:
            raise RuntimeError(f"GeoGainNet expects [B,T,C,H,W], got {tuple(frames.shape)}")
        bsz, t, c, h, w = frames.shape
        if c < 1:
            raise RuntimeError("GeoGainNet expects at least one input channel.")

        clip = self._select_window(frames)
        center = frames[:, t // 2, :1]
        stacked = clip.reshape(bsz, -1, h, w)
        feat = self._encode(stacked)

        log_global = self.global_head(feat)  # [B,1,1,1]
        log_profile_1d = self._predict_profile_logits(feat)  # [B,1,bins]
        log_profile_map, cone_mask, depth_map, apex_xy = self._render_profile(
            log_profile_1d,
            center=center,
            geometry=geometry,
        )

        log_residual, log_residual_low = self._predict_log_residual(feat, size=(h, w))
        log_gain = log_global + log_profile_map + log_residual
        log_gain = log_gain.clamp(min=self.log_gain_min, max=self.log_gain_max)
        if cone_mask is not None:
            log_gain = log_gain * cone_mask

        gain_map = torch.exp(log_gain).clamp(min=self.gain_min, max=self.gain_max)
        corrected_gain = (center * gain_map).clamp(0.0, 1.0)

        corrected, residual_refine = self._apply_refinement(feat, corrected_gain, size=(h, w))
        aux = self._build_aux(
            gain_map=gain_map,
            log_gain=log_gain,
            log_global=log_global,
            log_profile_map=log_profile_map,
            log_profile_1d=log_profile_1d,
            log_residual=log_residual,
            log_residual_low=log_residual_low,
            residual_refine=residual_refine,
            cone_mask=cone_mask,
            depth_map=depth_map,
            apex_xy=apex_xy,
        )
        return corrected, aux
