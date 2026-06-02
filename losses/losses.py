"""Loss functions that bias the decomposition into Retinex-like roles.

Decomposition intent:
  - Reflectance r: should carry **edges / high-frequency** content.
  - Illumination l: should carry **smooth / low-frequency** field (depth-like gain).
  - Low-rank lr: very smooth separable shading.
The final image is produced by a learned fusion of [r, l, lr].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.ssim import ssim
from utils.ops import sobel_xy, tv_loss_anisotropic, charbonnier
import torchvision.models as models


def _build_grouped_sobel_kernels(num_channels, device, dtype):
    """Create depthwise Sobel kernels expanded for all channels."""
    sobel_x = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device,
            dtype=dtype,
        )
        .view(1, 1, 3, 3)
    )
    sobel_y = sobel_x.transpose(-1, -2)
    return sobel_x.expand(num_channels, -1, -1, -1), sobel_y.expand(
        num_channels, -1, -1, -1
    )


def _depthwise_sobel_gradients(x, kx, ky):
    """Apply Sobel filters channel-wise."""
    channels = x.size(1)
    gx = F.conv2d(x, kx, padding=1, groups=channels)
    gy = F.conv2d(x, ky, padding=1, groups=channels)
    return gx, gy


def _ensure_three_channels(x):
    """Repeat grayscale channels so VGG perceptual loss can consume the tensor."""
    if x.shape[1] == 1:
        return x.repeat(1, 3, 1, 1)
    return x


def _default_perceptual_weights(num_layers):
    """Legacy weighting: stronger emphasis on earlier VGG layers."""
    if num_layers == 1:
        return [1.0]
    return [1.0 / (i + 1) for i in range(num_layers)]


def _mse_to_constant(logits, label):
    """Least-squares GAN target helper."""
    return F.mse_loss(logits, torch.full_like(logits, label))


def _extract_patch(x, hs, ws, patch_size):
    """Crop a patch using top-left coordinates."""
    return x[:, :, hs : hs + patch_size, ws : ws + patch_size]


def _deterministic_patch_positions(height, width, patch_size, num_patches):
    """Stable corner + center positions used for deterministic validation."""
    max_h = height - patch_size
    max_w = width - patch_size
    candidates = [
        (0, 0),
        (0, max_w),
        (max_h, 0),
        (max_h, max_w),
        (max_h // 2, max_w // 2),
    ]

    # Preserve candidate order while removing duplicates (can happen on tiny maps).
    positions = []
    seen = set()
    for pos in candidates:
        if pos not in seen:
            seen.add(pos)
            positions.append(pos)

    return positions[: max(1, int(num_patches))]


class GANLoss(nn.Module):
    """Standard BCE-with-logits GAN loss for PatchGAN."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def d_real(self, pred):
        return self.bce(pred, torch.ones_like(pred))

    def d_fake(self, pred):
        return self.bce(pred, torch.zeros_like(pred))

    def g(self, pred):
        return self.bce(pred, torch.ones_like(pred))


def edge_consistency(pred_reflectance, input_img):
    """Encourage reflectance to carry edges by matching Sobel gradients."""
    gx1, gy1 = sobel_xy(pred_reflectance)
    gx2, gy2 = sobel_xy(input_img)
    return (gx1 - gx2).abs().mean() + (gy1 - gy2).abs().mean()

def edge_loss(pred, target):
    # Depthwise Sobel keeps each channel independent while sharing kernels.
    channels = pred.size(1)
    kx, ky = _build_grouped_sobel_kernels(
        num_channels=channels, device=pred.device, dtype=pred.dtype
    )
    gx_pred, gy_pred = _depthwise_sobel_gradients(pred, kx, ky)
    gx_t, gy_t = _depthwise_sobel_gradients(target, kx, ky)
    return F.l1_loss(gx_pred, gx_t) + F.l1_loss(gy_pred, gy_t)

def illumination_smoothness(illum, lateral_weight=0.5):
    """Anisotropic TV. Penalize lateral variation more to mimic TGC behavior."""
    return tv_loss_anisotropic(illum, lateral_weight=lateral_weight)


def lowrank_reg(lr_map):
    """Keep the low-rank outer-product field bounded."""
    return lr_map.pow(2).mean()


def ssim_loss(x, y):
    """Photometric SSIM loss; complements L1 and GAN."""
    return 1.0 - ssim(x, y)


def temporal_smooth(enh_seq):
    """Simple temporal smoothness around the center frame.

    Penalizes deviations from the center prediction. Replace with flow-warped
    consistency for stronger constraints if optical flow is available.
    """
    T = len(enh_seq)
    center_idx = T // 2
    center = enh_seq[center_idx]
    loss = 0.0
    for t, f in enumerate(enh_seq):
        if t == center_idx:
            continue
        loss += charbonnier(f - center)
    return loss / max(T - 1, 1)

def lsgan_d_loss(real_logits, fake_logits, real_label=1.0, fake_label=0.0):
    # real_logits/fake_logits can be [B] or [B,...]; compute MSE to labels
    r_loss = _mse_to_constant(real_logits, real_label)
    f_loss = _mse_to_constant(fake_logits, fake_label)
    return 0.5 * (r_loss + f_loss)


def lsgan_g_loss(fake_logits, real_label=1.0):
    return 0.5 * _mse_to_constant(fake_logits, real_label)

def gradients(x):
    # dy: [B, C, H-1, W]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    # dx: [B, C, H, W-1]
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    
    # Trim to align shapes to [B, C, H-1, W-1]
    dy = dy[:, :, :, :-1]
    dx = dx[:, :, :-1, :]
    return dx, dy
    
def gradient_correlation_loss(prediction, target):
    """
    Penalizes if the prediction's gradients point in different directions than the target.
    Robust to intensity scaling (Gain).
    """
    pred_dx, pred_dy = gradients(prediction)
    target_dx, target_dy = gradients(target)
    
    # Cosine similarity of gradients
    # We want similarity -> 1.0, so loss is 1 - mean(cos)
    eps = 1e-8
    pred_norm = torch.sqrt(pred_dx**2 + pred_dy**2 + eps)
    target_norm = torch.sqrt(target_dx**2 + target_dy**2 + eps)
    
    # Dot product
    dot = pred_dx * target_dx + pred_dy * target_dy
    cosine_sim = dot / (pred_norm * target_norm)
    
    return 1.0 - cosine_sim.mean()


class PerceptualLoss(nn.Module):
    _VGG_LAYER_TO_INDEX = {
        "conv1_1": 0, "relu1_1": 1, "conv1_2": 2, "relu1_2": 3,
        "pool1": 4, "conv2_1": 5, "relu2_1": 6, "conv2_2": 7, "relu2_2": 8,
        "pool2": 9, "conv3_1": 10, "relu3_1": 11, "conv3_2": 12, "relu3_2": 13,
        "conv3_3": 14, "relu3_3": 15, "pool3": 16, "conv4_1": 17, "relu4_1": 18,
        "conv4_2": 19, "relu4_2": 20, "conv4_3": 21, "relu4_3": 22, "pool4": 23,
        "conv5_1": 24, "relu5_1": 25, "conv5_2": 26, "relu5_2": 27, "conv5_3": 28,
        "relu5_3": 29, "pool5": 30,
    }

    def __init__(self, device='cuda', layer_names=None, layer_weights=None):
        """
        Perceptual loss using VGG features.

        Args:
          device: device for VGG
          layer_names: list of layer names to use (e.g., ['relu1_2']).
                       If None -> default to ['relu1_2', 'relu2_2', 'relu3_3'] (legacy)
          layer_weights: weights for each chosen layer. If None -> reasonable defaults.
        """
        super().__init__()
        try:
            weights = models.VGG16_Weights.IMAGENET1K_V1
            vgg = models.vgg16(weights=weights).features.eval()
        except Exception:
            # Backward compatibility with older torchvision.
            vgg = models.vgg16(pretrained=True).features.eval()
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.to(device)

        self.layer_names = (
            ['relu1_2', 'relu2_2', 'relu3_3']
            if layer_names is None
            else list(layer_names)
        )
        self.layer_weights = (
            _default_perceptual_weights(len(self.layer_names))
            if layer_weights is None
            else list(layer_weights)
        )

        if len(self.layer_names) != len(self.layer_weights):
            raise ValueError("layer_names and layer_weights must have the same length.")

        self.layer_indices = []
        for name in self.layer_names:
            if name not in self._VGG_LAYER_TO_INDEX:
                valid = ", ".join(sorted(self._VGG_LAYER_TO_INDEX.keys()))
                raise ValueError(f"Unknown perceptual layer '{name}'. Valid: {valid}")
            self.layer_indices.append(self._VGG_LAYER_TO_INDEX[name])

        self.index_to_weight = {
            idx: float(w) for idx, w in zip(self.layer_indices, self.layer_weights)
        }

        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        # VGG is trained on RGB tensors, so grayscale predictions are replicated.
        pred = _ensure_three_channels(pred)
        target = _ensure_three_channels(target)
        
        # Normalize to ImageNet stats
        mean = self.imagenet_mean.to(pred.device, dtype=pred.dtype)
        std = self.imagenet_std.to(pred.device, dtype=pred.dtype)
        pred_norm = (pred - mean) / std
        target_norm = (target - mean) / std

        loss = pred_norm.new_tensor(0.0)
        x, y = pred_norm, target_norm

        for idx, module in enumerate(self.vgg):
            x = module(x)
            y = module(y)
            if idx in self.index_to_weight:
                loss = loss + self.index_to_weight[idx] * F.l1_loss(x, y)

        return loss

def gram_matrix(x):
    """Compute Gram matrix for style loss"""
    b, c, h, w = x.size()
    features = x.view(b, c, h * w)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram / (c * h * w)

def style_loss(pred, target):
    """Style/content loss from style transfer"""
    pred_gram = gram_matrix(pred)
    target_gram = gram_matrix(target)
    return F.l1_loss(pred_gram, target_gram)

def _soft_histogram(x, bins=64, min_val=0.0, max_val=1.0, sigma=None, eps=1e-6):
    """
    Differentiable histogram approximation using Gaussian kernels.
    x: [B,C,H,W] in [0,1]
    returns: [B,C,bins] normalized histogram
    """
    B, C, _, _ = x.shape
    x = x.clamp(min_val, max_val).view(B, C, -1)  # [B,C,N]
    centers = torch.linspace(min_val, max_val, bins, device=x.device, dtype=x.dtype)
    if sigma is None:
        sigma = (max_val - min_val) / bins
    sigma = max(float(sigma), eps)

    diff = x.unsqueeze(-1) - centers.view(1, 1, 1, bins)  # [B,C,N,bins]
    weights = torch.exp(-0.5 * (diff / sigma) ** 2)
    hist = weights.mean(dim=2)  # [B,C,bins]
    hist = hist / (hist.sum(dim=-1, keepdim=True) + eps)
    return hist


def histogram_loss(pred, target, bins=64, sigma=None, use_cdf=True):
    """
    Differentiable distribution matching robust to small misalignment.
    Uses soft histogram and optional CDF matching (Wasserstein-like behavior).
    """
    pred_hist = _soft_histogram(pred, bins=bins, sigma=sigma)
    target_hist = _soft_histogram(target, bins=bins, sigma=sigma)

    if use_cdf:
        pred_cdf = pred_hist.cumsum(dim=-1)
        target_cdf = target_hist.cumsum(dim=-1)
        return F.l1_loss(pred_cdf, target_cdf)
    return F.l1_loss(pred_hist, target_hist)


def patch_reconstruction_loss(pred, target, patch_size=32, deterministic=False, num_patches=5):
    """
    Compare local patches.
    - deterministic=False: random patch per sample (legacy training behavior)
    - deterministic=True : fixed positions (stable validation metric)
    """
    B, _, H, W = pred.shape
    if H < patch_size or W < patch_size:
        return F.l1_loss(pred, target)

    if not deterministic:
        # Random patch locations (same for pred and target) per sample.
        h_start = torch.randint(0, H - patch_size + 1, (B,), device=pred.device)
        w_start = torch.randint(0, W - patch_size + 1, (B,), device=pred.device)

        patches_pred = []
        patches_target = []
        for b in range(B):
            hs = int(h_start[b].item())
            ws = int(w_start[b].item())
            patches_pred.append(_extract_patch(pred[b : b + 1], hs, ws, patch_size))
            patches_target.append(_extract_patch(target[b : b + 1], hs, ws, patch_size))

        patches_pred = torch.cat(patches_pred, dim=0)
        patches_target = torch.cat(patches_target, dim=0)
        return F.l1_loss(patches_pred, patches_target)

    # Deterministic validation mode: fixed positions (corners + center by default)
    positions = _deterministic_patch_positions(H, W, patch_size, num_patches)

    losses = []
    for hs, ws in positions:
        p = _extract_patch(pred, hs, ws, patch_size)
        t = _extract_patch(target, hs, ws, patch_size)
        losses.append(F.l1_loss(p, t))

    return torch.stack(losses).mean()

def robust_edge_consistency(reflectance, input_img, target_img):
    """
    Match reflectance edges to BOTH input and target,
    whichever gives better alignment
    """
    # Compute edge similarity with both
    edge_to_input = edge_consistency(reflectance, input_img)
    edge_to_target = edge_consistency(reflectance, target_img)
    
    # Use the minimum (best match)
    return torch.min(edge_to_input, edge_to_target)
