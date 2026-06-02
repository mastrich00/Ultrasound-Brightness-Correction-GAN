from __future__ import annotations

import numpy as np

from tgc_metrics import enl_per_band, glcm_band_metrics


def test_enl_is_higher_for_lower_variance_speckle() -> None:
    rng = np.random.default_rng(7)
    low_var = np.clip(0.5 + 0.02 * rng.standard_normal((128, 128)), 0.0, 1.0).astype(np.float32)
    high_var = np.clip(0.5 + 0.12 * rng.standard_normal((128, 128)), 0.0, 1.0).astype(np.float32)

    low_metrics = enl_per_band(low_var, band_height=32)
    high_metrics = enl_per_band(high_var, band_height=32)

    assert low_metrics["enl_mean"] > high_metrics["enl_mean"]


def test_glcm_metrics_return_finite_values_for_valid_texture() -> None:
    rng = np.random.default_rng(11)
    texture = np.clip(0.45 + 0.05 * rng.standard_normal((128, 128)), 0.0, 1.0).astype(np.float32)
    metrics = glcm_band_metrics(texture, n_bands=8, levels=32)

    assert np.isfinite(metrics["glcm_homogeneity_mean"])
    assert np.isfinite(metrics["glcm_entropy_mean"])
