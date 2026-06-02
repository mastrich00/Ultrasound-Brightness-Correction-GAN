from __future__ import annotations

from copy import deepcopy

import torch

from models.geogain import GeoGainNet
from train import _update_ema_model


def test_update_ema_model_syncs_batchnorm_buffers() -> None:
    torch.manual_seed(0)
    model = GeoGainNet(in_ch=1, win=5, base_ch=16, width_mult=0.75).train()
    ema_model = deepcopy(model).eval()

    with torch.no_grad():
        first_param = next(model.parameters())
        first_param.add_(0.05)
        for idx, module in enumerate(model.modules()):
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.fill_(0.20 + 0.01 * idx)
                module.running_var.fill_(0.40 + 0.01 * idx)

    _update_ema_model(model, ema_model, decay=0.9)

    bn_pairs = [
        (m, m_ema)
        for m, m_ema in zip(model.modules(), ema_model.modules())
        if isinstance(m, torch.nn.BatchNorm2d)
    ]
    assert bn_pairs
    for module, module_ema in bn_pairs:
        assert torch.allclose(module_ema.running_mean, module.running_mean, atol=0.0, rtol=0.0)
        assert torch.allclose(module_ema.running_var, module.running_var, atol=0.0, rtol=0.0)
