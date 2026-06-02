import torch
import torch.nn.functional as F


def to_float01(x):
    if x.dtype == torch.uint8:
        x = x.float() / 255.0
    return x.clamp(0, 1)


def tv_loss(img):
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]
    return dx.abs().mean() + dy.abs().mean()


def tv_loss_anisotropic(img, lateral_weight=0.5):
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]
    return lateral_weight * dx.abs().mean() + dy.abs().mean()


def sobel_xy(gray):
    device = gray.device
    kx = (
        torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=gray.dtype, device=device
        ).view(1, 1, 3, 3)
        / 4.0
    )
    ky = (
        torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=gray.dtype, device=device
        ).view(1, 1, 3, 3)
        / 4.0
    )
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    return gx, gy


def charbonnier(x, eps=1e-6):
    return torch.mean(torch.sqrt(x * x + eps))


def patchify(x, patch=16):
    B, C, H, W = x.shape
    ph = (H // patch) * patch
    pw = (W // patch) * patch
    return x[..., :ph, :pw]
