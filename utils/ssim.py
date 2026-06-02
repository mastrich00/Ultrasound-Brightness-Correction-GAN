import torch
import torch.nn.functional as F


def gaussian_window(window_size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma * sigma))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w / w.sum()


def ssim(x, y, window=None, C1=0.01**2, C2=0.03**2):
    B, C, H, W = x.shape
    assert C == 1
    if window is None:
        window = gaussian_window(device=x.device, dtype=x.dtype).view(1, 1, 11, 11)
    mu_x = F.conv2d(x, window, padding=5, groups=1)
    mu_y = F.conv2d(y, window, padding=5, groups=1)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=5, groups=1) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=5, groups=1) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=5, groups=1) - mu_xy
    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_map = num / (den + 1e-8)
    return ssim_map.mean()
