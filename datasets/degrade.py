"""
Synthetic "bad settings" generator for ultrasound frames.

Transforms mimic gain, TGC, dynamic range, clipping, speckle, vignette,
and quantization. All ops assume input float in [0,1].
"""

import random
from collections import OrderedDict

import torch


def apply_gain(img, gain: float):
    """Global amplification."""
    return img * gain


def apply_gamma(img, gamma: float):
    """Nonlinear contrast change. Keep inputs non-negative, no upper clamp."""
    return img.clamp_min(0).pow(gamma)


def apply_tgc(img, strength: float):
    """Depth gain; clamp the curve to a safe range then multiply."""
    _, _, height, _ = img.shape
    y = torch.linspace(0, 1, height, device=img.device, dtype=img.dtype).view(
        1, 1, height, 1
    )
    curve = 1.0 + strength * (y - 0.5) * 2.0 + 0.2 * strength * (y - 0.5) ** 2
    curve = curve.clamp(0.6, 1.6)  # keep it tame
    return img * curve


def apply_speckle(img, k_shape: float):
    """
    Multiplicative speckle via Gamma(k, theta=1/k) so E[noise]=1.
    Smaller k => stronger speckle variance.
    """
    batch_size, _, height, width = img.shape
    theta = 1.0 / k_shape
    noise = (
        torch.distributions.Gamma(k_shape, theta)
        .sample((batch_size, 1, height, width))
        .to(img.device, img.dtype)
    )
    return img * noise


def apply_clip_saturation(img, prob=0.5):
    """
    Random clipping to simulate saturation or crushed blacks.
    With probability=prob, clamp to [lower, upper] then rescale to [0,1].
    """
    import random as _r

    if _r.random() > prob:
        return img
    upper = _r.uniform(0.6, 0.95)
    lower = _r.uniform(0.0, 0.1)
    img = img.clamp(lower, upper)
    img = (img - lower) / max(upper - lower, 1e-6)
    return img.clamp(0, 1)


def apply_vignette(img, strength=0.5):
    """Radial darkening. Models probe/beam profile falloff."""
    _, _, height, width = img.shape
    yy = torch.linspace(-1, 1, height, device=img.device, dtype=img.dtype).view(
        1, 1, height, 1
    )
    xx = torch.linspace(-1, 1, width, device=img.device, dtype=img.dtype).view(
        1, 1, 1, width
    )
    rr = (xx**2 + yy**2).sqrt()
    mask = 1.0 - strength * (rr / rr.max())
    return img * mask


def apply_quantize(img, bits=6):
    """Bit-depth reduction to emulate coarse acquisition/processing."""
    q = 2**bits - 1
    return torch.round(img * q) / q


def apply_speckle_tamed(
    img, sigma: float, cap: float = 1.25, bright_protect_power: float = 2.0
):
    """
    Speckle that:
      - has mean 1 (lognormal with correction),
      - is capped to avoid tails,
      - affects dark pixels more than bright ones.

    img: [B,1,H,W] in [0,1] (not strictly enforced mid-pipeline)
    sigma: noise std in log domain (~0.10..0.30 is mild→moderate)
    cap: clip multiplicative factor to [1/cap, cap]
    bright_protect_power: higher -> less effect on bright pixels
    """
    # lognormal, E[noise]=1
    eps = torch.randn_like(img) * sigma
    noise = torch.exp(eps - 0.5 * sigma * sigma)

    # bound tails
    if cap and cap > 1.0:
        noise = noise.clamp(1.0 / cap, cap)

    # protect bright areas: scale (noise-1) by weight w ∈ [0,1]
    # w small for bright pixels, large for dark pixels
    w = (1.0 - img).clamp(0, 1).pow(bright_protect_power)
    noise = 1.0 + w * (noise - 1.0)

    return img * noise


def apply_speckle_limited(img, k_shape: float, strength: float = 0.5, cap: float = 1.4):
    """
    Multiplicative speckle with bounded amplification.
    - strength in [0,1]: scales (noise-1) so mean stays 1.
    - cap limits extreme tails: noise ∈ [1/cap, cap].
    """
    batch_size, _, height, width = img.shape
    theta = 1.0 / k_shape
    noise = (
        torch.distributions.Gamma(k_shape, theta)
        .sample((batch_size, 1, height, width))
        .to(img.device, img.dtype)
    )
    noise = 1.0 + strength * (noise - 1.0)  # shrink toward 1
    if cap and cap > 1.0:
        noise = noise.clamp(1.0 / cap, cap)  # bound tails
    return img * noise


class BadSettingsSynth:
    """
    Random pipeline for creating a degraded 'bad' version of a clean frame.

    Config keys (see config/default.yaml -> degrade):
      gain_min/max, tgc_strength_min/max, gamma_min/max, clip_prob,
      speckle_k_min/max, vignette_prob, quantize_prob, quantize_bits_min/max.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def __call__(self, img_01: torch.Tensor) -> torch.Tensor:
        """
        img_01: Tensor shaped [1,H,W] or [B,1,H,W], float in [0,1].
        Returns tensor with same shape and range.
        """
        # Normalize shape to [B,1,H,W]
        batched = img_01.ndim == 4
        x = img_01 if batched else img_01.unsqueeze(0)

        # 1) global gain
        gain = random.uniform(self.cfg["gain_min"], self.cfg["gain_max"])
        x = apply_gain(x, gain)

        # 2) depth gain (TGC)
        tgc_s = random.uniform(
            self.cfg["tgc_strength_min"], self.cfg["tgc_strength_max"]
        )
        x = apply_tgc(x, tgc_s)

        # 3) gamma / dynamic range
        gamma = random.uniform(self.cfg["gamma_min"], self.cfg["gamma_max"])
        x = apply_gamma(x, gamma)

        # 4) optional clipping
        if random.random() < self.cfg["clip_prob"]:
            x = apply_clip_saturation(x, prob=1.0)

        # 5) speckle (multiplicative)
        sigma = random.uniform(
            self.cfg.get("speckle_sigma_min", 0.12),
            self.cfg.get("speckle_sigma_max", 0.25),
        )
        cap = self.cfg.get("speckle_cap", 1.25)
        bpp = self.cfg.get("speckle_bright_protect_power", 2.0)
        x = apply_speckle_tamed(x, sigma=sigma, cap=cap, bright_protect_power=bpp)

        # 6) optional vignette
        if random.random() < self.cfg["vignette_prob"]:
            x = apply_vignette(x, strength=random.uniform(0.2, 0.6))

        # 7) optional quantization
        if random.random() < self.cfg["quantize_prob"]:
            bits = random.randint(
                self.cfg["quantize_bits_min"], self.cfg["quantize_bits_max"]
            )
            x = apply_quantize(x, bits)

        batch_size = x.shape[0]
        flat = x.view(batch_size, -1)
        hi = torch.quantile(flat, 0.995, dim=1).view(
            batch_size, 1, 1, 1
        )  # per-image
        scale = hi.clamp_min(1.0)  # if hi <= 1, do nothing; if >1, scale down
        x = x / scale
        x = x.clamp(0.0, 1.0)
        return x if batched else x.squeeze(0)


def sample_degrade_params(cfg, rng=None):
    rnd = random.Random(rng)
    return {
        "gain": rnd.uniform(cfg["gain_min"], cfg["gain_max"]),
        "tgc_strength": rnd.uniform(cfg["tgc_strength_min"], cfg["tgc_strength_max"]),
        "gamma": rnd.uniform(cfg["gamma_min"], cfg["gamma_max"]),
        "do_clip": rnd.random() < cfg["clip_prob"],
        "clip_l": rnd.uniform(0.0, 0.1),
        "clip_u": rnd.uniform(0.6, 0.95),
        # old k stays for compatibility
        "speckle_k": rnd.uniform(cfg["speckle_k_min"], cfg["speckle_k_max"]),
        # new tamed speckle params
        "speckle_sigma": rnd.uniform(
            cfg.get("speckle_sigma_min", 0.12), cfg.get("speckle_sigma_max", 0.25)
        ),
        "speckle_cap": cfg.get("speckle_cap", 1.25),
        "speckle_bright_protect_power": cfg.get("speckle_bright_protect_power", 2.0),
        "do_vignette": rnd.random() < cfg["vignette_prob"],
        "vignette_strength": rnd.uniform(0.2, 0.6),
        "do_quant": rnd.random() < cfg["quantize_prob"],
        "quant_bits": rnd.randint(cfg["quantize_bits_min"], cfg["quantize_bits_max"]),
    }


def apply_clip_saturation_params(img, l, u):  # noqa: E741
    """Deterministic clipping with explicit [lower, upper]."""
    lower = l
    upper = u
    img = img.clamp(lower, upper)
    img = (img - lower) / max(upper - lower, 1e-6)
    return img.clamp(0, 1)


def degrade_steps(img_01, params):
    """
    Run the pipeline step-by-step and return all intermediate images.
    Returns OrderedDict with keys:
      'orig','gain','tgc','gamma','clip','speckle','vignette','quant','final'
    img_01: [1,H,W] or [B,1,H,W] in [0,1] (B>1 allowed but preview expects single)
    """
    batched = img_01.ndim == 4
    x = img_01 if batched else img_01.unsqueeze(0)
    out = OrderedDict()
    out["orig"] = x.clone()

    x = apply_gain(x, params["gain"])
    out["gain"] = x.clone()
    x = apply_tgc(x, params["tgc_strength"])
    out["tgc"] = x.clone()
    x = apply_gamma(x, params["gamma"])
    out["gamma"] = x.clone()

    if params["do_clip"]:
        x = apply_clip_saturation_params(x, params["clip_l"], params["clip_u"])
    out["clip"] = x.clone()

    x = apply_speckle_tamed(
        x,
        sigma=params.get("speckle_sigma", 0.15),
        cap=params.get("speckle_cap", 1.25),
        bright_protect_power=params.get("speckle_bright_protect_power", 2.0),
    )
    out["speckle"] = x.clone()

    if params["do_vignette"]:
        x = apply_vignette(x, params["vignette_strength"])
    out["vignette"] = x.clone()

    if params["do_quant"]:
        x = apply_quantize(x, params["quant_bits"])
    out["quant"] = x.clone()

    out["final"] = x.clone()
    # squeeze back
    for k in out:
        out[k] = out[k] if batched else out[k].squeeze(0)
    return out
