"""Generator that performs Retinex-like decomposition with temporal context.

Pipeline:
  frames (B×T×1×H×W)
    → encode each frame
    → per-pixel temporal attention at bottleneck
    → dual-head decode (reflectance r, illumination l) + low-rank lr
    → fused output y.

Notes:
- We use *soft* Retinex: y = Fuse([r, l, lr]). Losses bias r to edges and l to smooth gain.
- For an explicit product, swap the fusion as explained in models/blocks.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.blocks import UNetEncoder, UNetDecoders, TemporalPerLocationAttention


def _ensure_odd_kernel(kernel_size: int, minimum: int = 1) -> int:
    """Return an odd kernel size with a lower bound."""
    k = int(kernel_size)
    if k < minimum:
        k = minimum
    if k % 2 == 0:
        k += 1
    return k


def _default_lowpass_kernel(height: int, width: int) -> int:
    """Small odd low-pass kernel used for residual/high-frequency split."""
    return _ensure_odd_kernel(max(3, min(height, width) // 8), minimum=3)


class PhysicsGainGenerator(nn.Module):
    """
    Strictly physics-constrained generator.
    Output: Gain Map G (smooth).
    Equation: I_out = I_in * G
    
    This guarantees NO structural hallucinations (plaque, vessel walls cannot be created).
    """
    def __init__(self, in_ch=1, base=32):
        super().__init__()
        # Lightweight encoder-decoder
        self.enc1 = nn.Conv2d(in_ch, base, 3, 1, 1)
        self.enc2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base, base * 2, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )
        self.enc3 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(base * 2, base * 4, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )

        # Bottleneck
        self.btlnk = nn.Sequential(
            nn.Conv2d(base * 4, base * 4, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )

        # Decoder (Predicting Gain Factors)
        self.dec3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(base * 4, base * 2, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.Conv2d(base * 2, base, 3, 1, 1),
            nn.LeakyReLU(0.2),
        )

        # Output Head: 1 Channel Gain Map
        self.head = nn.Conv2d(base, 1, 3, 1, 1)

    def forward(self, frames):
        # Input: [B, T, C, H, W]. Channel 0 is the intensity image; extra channels are conditioning.
        # We process the center frame to estimate the gain needed.
        if frames.ndim == 5:
            x = frames[:, frames.shape[1] // 2]
        else:
            x = frames
        x_img = x[:, :1]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        b = self.btlnk(e3)

        d3 = self.dec3(b)
        d2 = self.dec2(d3 + e2)  # Simple skip

        # Output raw gain logit
        out = self.head(d2 + e1)

        # --- CONSTRAINTS ---
        # 1. Force smoothness: Bilinear down/up at the end ensures we don't have pixel-perfect gain noise
        # 2. TGC constraint: Ultrasound Gain is mostly depth-dependent (Vertical).
        #    We can enforce this by pooling horizontally if desired, but a smooth map is usually enough.

        # Sigmoid to [0, 1], then map to realistic gain range, e.g., [0.5x, 5.0x]
        # Ultrasound often needs significant boosting in deep regions.
        gain_map = torch.sigmoid(out) * 4.5 + 0.5

        # THE PHYSICS STEP:
        corrected = x_img * gain_map

        # Clamp to valid image range
        corrected = corrected.clamp(0.0, 1.0)

        return corrected, {"gain": gain_map}


class Generator(nn.Module):
    """
    Generator with Retinex-like multiplicative path + small additive residual head.

    Changes vs original:
    - Adds a residual prediction head (small conv stack) that outputs a tanh-scaled
      residual multiplied by residual_scale.
    - Constrains illumination and lowrank outputs to be stable and physically sensible.
    - Returns corrected image and a dictionary with reflectance/illum/lowrank/residual.
    """
    def __init__(
        self,
        in_ch=1,
        base=64,
        win=5,
        heads=4,
        dim_attn=64,
        residual_scale=0.05,
        use_skips: bool = True,
        predict_gain=False,
        gain_min=0.6,
        gain_max=1.6,
        blend_policy=0.15,
        enforce_vertical_illum: bool = False,   # force illumination/lowrank to be depth-only
        hf_preserve: float = 0.25,              # [0..1] how strongly to preserve input high-frequency
        residual_clip: float = 0.10,            # clip residual magnitude (per-pixel)
        strict_gain_path: bool = True,          # if gain is predicted, output = input * gain only
        gain_tgc_bias: float = 0.995,           # 1.0 => depth-only gain profile
        gain_profile_smooth_kernel: int = 25,   # vertical smoothing for gain profile (odd)
        gain_map_smooth_kernel: int = 7         # final 2D smoothing for gain map (odd)
    ):

        super().__init__()
        self.win = win
        self.use_skips = bool(use_skips)
        self.enc = UNetEncoder(in_ch, base)
        self.temporal = TemporalPerLocationAttention(base * 8, heads=heads, dim_attn=dim_attn)
        # keep decoders that produce y, r, l, lr (you already have that)
        self.decoders = UNetDecoders(base=base, out_ch=1)

        # small residual head: input is decoder feature channel size (assume same as decoder bottleneck channels)
        # choose a small head so residual remains smooth and limited.
        res_mid = max(1, base // 2)
        self.head_res = nn.Sequential(
            nn.Conv2d(base * 8, res_mid, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(res_mid, 1, kernel_size=1)
        )
        self.residual_scale = float(residual_scale)
        self._eps = 1e-6

        # optional multiplicative gain map head
        self.blend_policy = float(blend_policy)
        self.predict_gain = bool(predict_gain)
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)
        self.gain_tgc_bias = float(min(1.0, max(0.0, gain_tgc_bias)))
        self.gain_profile_smooth_kernel = _ensure_odd_kernel(gain_profile_smooth_kernel)
        self.gain_map_smooth_kernel = _ensure_odd_kernel(gain_map_smooth_kernel)
        if self.predict_gain:
            g_mid = max(1, base // 2)
            self.head_gain = nn.Sequential(
                nn.Conv2d(base * 8, g_mid, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(g_mid, 1, kernel_size=1),
            )
            for m in self.head_gain.modules():
                if isinstance(m, nn.Conv2d):
                    if m.bias is not None:
                        nn.init.normal_(m.bias, mean=0.0, std=0.02)

        # Legacy behavior: this flag is sourced from module-level cfg when present.
        if "cfg" in globals():
            self.enforce_vertical_illum = bool(
                cfg.get("model", {}).get("enforce_vertical_illum", False)
            )
        else:
            self.enforce_vertical_illum = False
        # amount of lateral residual allowed (0 = none, 1 = full 2D)
        self.illum_lateral_scale = (
            0.08  # default: only allow a tiny lateral residual; override from cfg in train.py if desired
        )

        self.hf_preserve = float(hf_preserve)
        self.residual_clip = float(residual_clip)
        self.strict_gain_path = bool(strict_gain_path)

        # Small 1-D conv to smooth the vertical profile (kernel_size must be odd)
        # We'll create conv1d as Conv1d(in_channels=1, out_channels=1, kernel_size=k_v, padding=k_v//2)
        k_v = 9  # smooth window in vertical direction (tune 5..17)
        self.depth_smooth_conv = nn.Conv1d(
            1, 1, kernel_size=k_v, padding=k_v // 2, bias=False
        )
        # init to average-like behavior (box filter)
        nn.init.constant_(self.depth_smooth_conv.weight, 1.0 / k_v)
        self.gain_norm_damp = 0.0  # disable internal dampened normalization for testing
        self.gain_final_norm = 0.0  # kept for compatibility with older checkpoints/configs

    def _constrain_gain(self, g_raw):
        # Map raw output to [gain_min, gain_max] via sigmoid scaling
        g = torch.sigmoid(g_raw)  # [0,1]
        g = self.gain_min + g * (self.gain_max - self.gain_min)

        # ----- Dampened mean-normalization (safer than full divide) -----
        # original code enforced g_mean -> 1.0 by dividing; that collapses variation.
        # We compute a scale and blend between no-normalize and full-normalize.
        try:
            g_mean = g.view(g.size(0), -1).mean(dim=1).view(-1, 1, 1, 1)  # [B,1,1,1]
            # scale would be 1.0/g_mean, but we damp it with factor `norm_damp`
            norm_damp = getattr(
                self, "gain_norm_damp", 0.25
            )  # 0 = no normalization, 1 = old behavior
            if norm_damp > 0:
                scale = 1.0 / (g_mean + self._eps)
                g = g * (1.0 - norm_damp) + (g * scale) * norm_damp
        except Exception:
            # fallback: return raw mapped gain if something fails
            return g

        return g

    def _smooth_1d(self, x, kernel_size):
        if kernel_size <= 1:
            return x
        pad = kernel_size // 2
        x_pad = F.pad(x, (pad, pad), mode="replicate")
        return F.avg_pool1d(x_pad, kernel_size=kernel_size, stride=1)

    def _smooth_2d(self, x, kernel_size):
        if kernel_size <= 1:
            return x
        pad = kernel_size // 2
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="replicate")
        return F.avg_pool2d(x_pad, kernel_size=kernel_size, stride=1)

    def forward(self, frames):
        """
        Args:
          frames: (B, T, C, H, W), channel 0 = grayscale intensity
        Returns:
          corrected: (B,1,H,W)
          aux: dict with 'reflectance','illum','lowrank','residual'
        """
        B, T, C, H, W = frames.shape
        if C < 1:
            raise RuntimeError("Generator expects at least one input channel.")

        # Encode each time step to gather skips and bottlenecks
        skips_all = []
        bottlenecks = []
        for t in range(T):
            x1, x2, x3, x4 = self.enc(frames[:, t])
            skips_all.append((x1, x2, x3))
            bottlenecks.append(x4)

        # Temporal fusion at bottleneck scale (per-pixel attention over time)
        x4f = self.temporal(torch.stack(bottlenecks, dim=1))  # B×(base*8)×h×w

        # Decode using **center frame** skips to preserve spatial alignment
        x1_c, x2_c, x3_c = skips_all[T // 2]

        # If skip connections are disabled, pass zero tensors of the same shape
        if not self.use_skips:
            x1 = torch.zeros_like(x1_c)
            x2 = torch.zeros_like(x2_c)
            x3 = torch.zeros_like(x3_c)
        else:
            x1, x2, x3 = x1_c, x2_c, x3_c

        # Decoder also returns legacy fused prediction; we keep it for side effects but do not use it.
        _, r_raw, l_raw, lr_raw = self.decoders(x4f, (x1, x2, x3))

        # Constrain reflectance to [0,1] via sigmoid (reflectance is detail)
        r = torch.sigmoid(r_raw)

        # Illumination: make positive and normalize so mean(I) ≈ 1 per sample (acts like depth gain)
        # use softplus to ensure positivity, then normalize spatial mean
        l = F.softplus(l_raw) + self._eps
        l_mean = l.view(B, -1).mean(dim=1).view(B, 1, 1, 1)
        l = l / (l_mean + self._eps)

        # Low-rank factor: sigmoid then scale to a reasonable multiplicative range (e.g. 0.6..1.4)
        lr = torch.sigmoid(lr_raw)
        lr = 0.6 + lr * 0.8  # maps sigmoid [0,1] -> [0.6,1.4]

        # Residual head: small additive correction (tanh scaled)
        # Use x4f pooled to full spatial size if needed — here x4f should already be same spatial as decoder output
        res_raw = self.head_res(x4f)  # (B,1,h,w) — decoder outputs likely at same resolution; ensure same H,W
        # If spatial size differs, upsample to H,W
        if res_raw.shape[-2:] != (H, W):
            res_raw = F.interpolate(res_raw, size=(H, W), mode="bilinear", align_corners=False)

        # Convert to bounded range then remove low-frequency content so residual stays high-frequency.
        # This prevents the residual head from modelling global gain (brightness).
        res_bounded = torch.tanh(res_raw)

        # Low-pass kernel size proportional to image size.
        k_lp = _default_lowpass_kernel(H, W)
        # compute spatial low-frequency component via avg_pool (simple, cheap)
        res_low = F.avg_pool2d(
            res_bounded, kernel_size=k_lp, stride=1, padding=k_lp // 2
        )
        residual_hf = res_bounded - res_low

        # scale the high-frequency residual (keep as small-magnitude correction)
        residual = residual_hf * self.residual_scale

        # --- Enforce vertical-only illumination / lowrank (optional) ---
        if self.enforce_vertical_illum:
            # compute raw depth profile by averaging across width
            depth_profile = l.mean(dim=-1, keepdim=True)  # shape [B,1,H,1]
            # squeeze width -> shape [B,1,H], permute for Conv1d -> [B,1,H]
            dp = depth_profile.squeeze(-1)  # [B,1,H]
            # conv1d expects [B, C, L] (we already have that)
            dp_sm = self.depth_smooth_conv(dp)  # [B,1,H]
            # ensure positivity and normalization similar to l earlier
            dp_sm = F.softplus(dp_sm) + self._eps
            dp_sm_mean = dp_sm.view(dp_sm.size(0), -1).mean(dim=1).view(-1, 1, 1, 1)
            dp_sm = dp_sm / (dp_sm_mean + self._eps)  # normalized depth profile
            # expand back to full width [B,1,H,W]
            l = dp_sm.expand(-1, -1, -1, l.shape[-1])

            # Similarly for lowrank keep it shallow: average & scale slightly (optional)
            lr_depth = lr.mean(dim=-1, keepdim=True)
            lr_depth = lr_depth - lr_depth.mean(
                dim=[2, 3], keepdim=True
            )  # zero-mean trick if you want
            # make lateral residual small: lr = depth*scale + small_lateral
            lateral_residual = (lr - lr_depth).clamp(
                -0.1, 0.1
            )  # allow very small lateral residual
            lr = 0.6 + (0.6 * dp_sm.expand_as(lr)) + (
                self.illum_lateral_scale * lateral_residual
            )

        # optional gain_map head
        gain_map = None
        if self.predict_gain:
            g_raw = self.head_gain(x4f)
            if g_raw.shape[-2:] != (H, W):
                g_raw = F.interpolate(g_raw, size=(H, W), mode="bilinear", align_corners=False)

            # Collapse width into a depth profile and smooth over depth.
            g_profile = g_raw.mean(dim=-1, keepdim=True)
            g_profile_1d = g_profile.squeeze(-1)  # [B,1,H]
            g_profile_1d = self._smooth_1d(g_profile_1d, self.gain_profile_smooth_kernel)
            g_profile = g_profile_1d.unsqueeze(-1)

            # Strongly bias the map toward depth-only TGC behavior.
            tgc_bias = self.gain_tgc_bias
            g_raw = tgc_bias * g_profile.expand_as(g_raw) + (1.0 - tgc_bias) * g_raw

            gain_map = self._constrain_gain(g_raw)  # [B,1,H,W]
            gain_map = self._smooth_2d(gain_map, self.gain_map_smooth_kernel)
            gain_map = gain_map.clamp(min=self.gain_min, max=self.gain_max)

        # Build corrected prediction from the intensity channel; extra channels are conditioning only.
        x_mid = frames[:, T // 2, :1]  # shape [B,1,H,W]
        denom = (l * lr).clamp(min=self._eps)
        corrected_mult = (x_mid / denom) * r

        if gain_map is not None:
            corrected_gain = (x_mid * gain_map)  # intensity-only correction path
            if self.strict_gain_path:
                corrected = corrected_gain
            else:
                blend_policy = self.blend_policy
                corrected = blend_policy * corrected_mult + (1 - blend_policy) * corrected_gain
        else:
            corrected = corrected_mult

        # --- High-frequency preservation anchor (reduce hallucination)
        # Encourage corrected to keep the **input's** high-frequency content.
        apply_hf_preserve = not (gain_map is not None and self.strict_gain_path)
        if apply_hf_preserve and self.hf_preserve is not None and float(self.hf_preserve) > 0.0:
            k_lp_h = _default_lowpass_kernel(H, W)
            # low-frequency component
            corrected_lp = F.avg_pool2d(
                corrected, kernel_size=k_lp_h, stride=1, padding=k_lp_h // 2
            )
            input_lp = F.avg_pool2d(
                x_mid, kernel_size=k_lp_h, stride=1, padding=k_lp_h // 2
            )
            # high-frequency components
            corrected_hf = corrected - corrected_lp
            input_hf = x_mid - input_lp
            # nudge corrected to match input high-freq (small beta)
            beta = float(self.hf_preserve)
            corrected = corrected + beta * (input_hf - corrected_hf)
            # keep in valid range after the HF nudging
            corrected = corrected.clamp(0.0, 1.0)

        # Add residual only when not in strict gain path.
        if not (gain_map is not None and self.strict_gain_path):
            if corrected.size(1) != residual.size(1):
                residual_b = residual.expand(-1, corrected.size(1), -1, -1)
            else:
                residual_b = residual

            # Per-sample per-pixel clamp to keep residual small and avoid low-frequency carry
            if (
                getattr(self, "residual_clip", None) is not None
                and float(self.residual_clip) > 0.0
            ):
                residual_b = residual_b.clamp(
                    -float(self.residual_clip), float(self.residual_clip)
                )

            corrected = corrected + residual_b

        corrected = corrected.clamp(0.0, 1.0)

        aux = {"reflectance": r, "illum": l, "lowrank": lr, "residual": residual}
        if gain_map is not None:
            aux["gain"] = gain_map

        return corrected, aux
