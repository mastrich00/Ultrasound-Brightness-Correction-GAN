"""
PatchGAN discriminator.

Purpose:
- Classify each N×N patch of an image as real/fake.
- Outputs a logits map (not probabilities). Use BCE-with-logits in the loss.

Why PatchGAN:
- Local realism pressure preserves texture without forcing global alignment.
- Lower parameter count than full-image discriminators.
"""

import torch.nn as nn
import torch.nn.utils as nn_utils


def _conv_sn(in_ch, out_ch, k=3, s=2, p=1, activation=True):
    """
    Conv + spectral norm + optional LeakyReLU
    """
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p)
    conv = nn_utils.spectral_norm(conv)
    if activation:
        return nn.Sequential(conv, nn.LeakyReLU(0.2, inplace=True))
    else:
        return nn.Sequential(conv)


class PatchDiscriminator(nn.Module):
    """
    Improved PatchGAN:
    - No normalization (good for D)
    - All layers with spectral norm
    - 3-layer multi-scale feature extractor
    - Final 1×1 conv → logits map
    """

    def __init__(self, in_ch=1, base=32):
        super().__init__()

        # A bit lighter but more stable than your old 64-heavy version
        self.block1 = _conv_sn(in_ch, base, k=3, s=2, p=1)       # 1/2 res
        self.block2 = _conv_sn(base, base * 2, k=3, s=2, p=1)    # 1/4 res
        self.block3 = _conv_sn(base * 2, base * 4, k=3, s=2, p=1) # 1/8 res

        # Receptive field ~ 70×70 depending on res, matching original PatchGAN
        self.final = nn.Conv2d(base * 4, 1, kernel_size=1)
        self.final = nn_utils.spectral_norm(self.final)

    def _extract_blocks(self, x):
        """Run feature extractor blocks once and return all intermediate maps."""
        feats = []
        for block in (self.block1, self.block2, self.block3):
            x = block(x)
            feats.append(x)
        return feats

    def forward(self, x):
        return self.final(self._extract_blocks(x)[-1])

    def features(self, x):
        """
        Return intermediate feature maps for feature matching.
        """
        return self._extract_blocks(x)
