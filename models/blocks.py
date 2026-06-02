"""Model building blocks for ultrasound enhancement.

Implements:
- A shallow U-Net encoder.
- A dual-head decoder that yields Retinex-like **reflectance** and **illumination** maps,
  plus a **low-rank** separable field. These are fused to produce the final enhanced image.
- A per-location **temporal attention** module that fuses information across time for each pixel.

Important: There is **no hard Retinex product** y = r * l here. We instead bias the network so that:
  - the Reflectance head carries **edges / high-frequency** structure,
  - the Illumination head carries **smooth / low-frequency** gain-like trends,
  - the Low-rank head carries **very smooth separable** shading.
The fusion block learns how to mix these into the output image.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two convs with InstanceNorm + LeakyReLU.
    Purpose: generic feature extraction with minimal params.
    """

    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.c = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, k, 1, p),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.c(x)


class Down(nn.Module):
    """Average-pool downsample + ConvBlock."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.d = nn.Sequential(nn.AvgPool2d(2), ConvBlock(in_ch, out_ch))

    def forward(self, x):
        return self.d(x)


class Up(nn.Module):
    """Bilinear upsample + ConvBlock."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.u = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(in_ch, out_ch),
        )

    def forward(self, x):
        return self.u(x)


class UNetEncoder(nn.Module):
    """Four-level encoder that returns skip connections and a bottleneck."""

    def __init__(self, in_ch=1, base=64):
        super().__init__()
        self.e1 = ConvBlock(in_ch, base)  # H×W
        self.e2 = Down(base, base * 2)  # H/2×W/2
        self.e3 = Down(base * 2, base * 4)  # H/4×W/4
        self.e4 = Down(base * 4, base * 8)  # H/8×W/8

    def forward(self, x):
        # x1 keeps high-freq details used by reflectance head
        x1 = self.e1(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        # x4 is the bottleneck used by temporal attention
        x4 = self.e4(x3)
        return x1, x2, x3, x4


class UNetDecoders(nn.Module):
    """Dual-head decoder + low-rank branch + fusion.

    Heads:
      - Reflectance (r): encouraged to carry **edges / high-freq** via the edge-consistency loss.
      - Illumination (l): encouraged to carry **smooth / low-freq** via anisotropic TV.
      - Low-rank (lr): a separable rank-1 field capturing very smooth global shading.

    Fusion:
      Concatenate [r, l, lr] → Conv → LeakyReLU → Conv → Sigmoid to get y ∈ [0,1].
      This is a *soft Retinex*. If you want an explicit product, replace fusion with:
          r_hat = torch.sigmoid(r)
          l_hat = torch.sigmoid(l + lr)
          y = r_hat * l_hat
      and apply TV on log(l_hat) if desired.
    """

    def __init__(self, base=64, out_ch=1):
        super().__init__()
        # Reflectance decoder path
        self.r_u3 = Up(base * 8, base * 4)
        self.r_u2 = Up(base * 4 + base * 4, base * 2)
        self.r_u1 = Up(base * 2 + base * 2, base)
        self.r_out = nn.Conv2d(base + base, out_ch, 3, 1, 1)

        # Illumination decoder path
        self.l_u3 = Up(base * 8, base * 4)
        self.l_u2 = Up(base * 4 + base * 4, base * 2)
        self.l_u1 = Up(base * 2 + base * 2, base)
        self.l_out = nn.Conv2d(base + base, out_ch, 3, 1, 1)

        # Low-rank branch: predict U_map and V_map, then outer product
        self.lr_u = nn.Conv2d(base * 8, base * 2, 1, 1, 0)
        self.lr_u_out = nn.Conv2d(base * 2, 2, 1, 1, 0)  # channels: U_map, V_map

        # Final fusion of [r, l, lr] into y
        self.fuse = nn.Sequential(
            nn.Conv2d(3, base, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base, out_ch, 3, 1, 1),
            nn.Sigmoid(),
        )

    def _decode_head(self, bottleneck, skips, up3, up2, up1, out_head):
        """Run one decoder head with shared U-Net skip wiring."""
        x1, x2, x3 = skips
        y3 = up3(bottleneck)
        y2 = up2(torch.cat([y3, x3], dim=1))
        y1 = up1(torch.cat([y2, x2], dim=1))
        return out_head(torch.cat([y1, x1], dim=1))

    def forward(self, bottleneck, skips):
        # -------- Reflectance head (high-freq, edges) --------
        r = self._decode_head(
            bottleneck, skips, self.r_u3, self.r_u2, self.r_u1, self.r_out
        )

        # -------- Illumination head (low-freq, smooth gain) --------
        l = self._decode_head(
            bottleneck, skips, self.l_u3, self.l_u2, self.l_u1, self.l_out
        )

        # Use center-frame skips to keep spatial alignment for low-rank branch size.
        x1, _, _ = skips

        # -------- Low-rank outer-product field (very smooth) --------
        lr_feat = self.lr_u(bottleneck)
        lr_uv = self.lr_u_out(lr_feat)  # B×2×h×w
        u_map = lr_uv[:, 0:1]
        v_map = lr_uv[:, 1:2]
        # Interpolate to full spatial size, then outer product → rank-1 field
        u_full = F.interpolate(
            u_map, size=(x1.shape[2], 1), mode="bilinear", align_corners=False
        )
        v_full = F.interpolate(
            v_map, size=(1, x1.shape[3]), mode="bilinear", align_corners=False
        )
        lr = torch.matmul(u_full, v_full)  # B×1×H×W

        # -------- Soft Retinex fusion --------
        comp = torch.cat(
            [r, l, lr], dim=1
        )  # channels: [reflectance, illumination, lowrank]
        y = self.fuse(comp)  # final enhanced image ∈ [0,1]
        return y, r, l, lr


class TemporalPerLocationAttention(nn.Module):
    """Per-pixel temporal fusion via multi-head attention.

    For each spatial location (h,w), attend over the T time tokens and output the
    **center** token after attention. This fuses temporal context without mixing
    spatial neighborhoods.
    """

    def __init__(self, C, heads=4, dim_attn=64):
        super().__init__()
        # Project channels C → d for attention efficiency
        self.proj = nn.Conv2d(C, dim_attn, 1, 1, 0)
        self.mha = nn.MultiheadAttention(
            embed_dim=dim_attn, num_heads=heads, batch_first=True
        )
        # Map d → C after attention
        self.back = nn.Conv2d(dim_attn, C, 1, 1, 0)

    def forward(self, feats):
        # feats: list of T tensors [B,C,h,w] or a tensor B×T×C×h×w
        if isinstance(feats, list):
            x = torch.stack(feats, dim=1)  # B×T×C×h×w
        else:
            x = feats
        B, T, C, h, w = x.shape
        # 1) project channels at each time
        x = self.proj(x.reshape(B * T, C, h, w))  # (B*T)×d×h×w
        d = x.shape[1]
        # 2) reformat to sequences per pixel: (B*h*w)×T×d
        x = x.reshape(B, T, d, h, w).permute(0, 3, 4, 1, 2).reshape(-1, T, d)
        # 3) self-attention over time for each pixel
        out, _ = self.mha(x, x, x)  # (B*h*w)×T×d
        # 4) take the **center** token and map back to channels
        center = out[:, T // 2 : T // 2 + 1, :]  # (B*h*w)×1×d
        center = (
            center.reshape(-1, center.shape[-1])
            .reshape(B, h, w, -1)
            .permute(0, 3, 1, 2)
        )  # B×d×h×w
        center = self.back(center)  # B×C×h×w
        return center
