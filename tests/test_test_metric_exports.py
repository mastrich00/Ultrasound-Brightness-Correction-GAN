from pathlib import Path

import pandas as pd

from train import _extract_tgc_clip_summary_metrics
from utils.plots import (
    _plot_tgc_frame_distributions,
    _split_test_metric_groups,
    plot_test_evaluation_summary,
    plot_training_curves,
)


def test_extract_tgc_clip_summary_metrics_keeps_extended_scalars() -> None:
    summary = {
        "aggregate_mean": {
            "U_cov": 12.5,
            "U_skew": 0.15,
            "glcm_contrast_mean": 1.2,
            "glcm_homogeneity_mean": 0.82,
            "glcm_energy_mean": 0.41,
            "glcm_entropy_mean": 2.7,
            "niqe": 4.2,
            "brisque": 18.5,
            "tenengrad_mean": 0.33,
            "gradient_energy_mean": 0.21,
            "global_contrast_std": 0.09,
            "ref_l1": 0.08,
            "ref_cwssim": 0.91,
        },
        "distribution_metrics": {
            "fid": 0.45,
            "kid": 0.07,
        },
        "temporal_stability": {
            "temporal_mad_mean": 0.03,
        },
        "clip": {
            "frame_count": 12,
        },
    }

    out = _extract_tgc_clip_summary_metrics(summary, fallback_frame_count=0)

    assert out["TGCClip_U_cov"] == 12.5
    assert out["TGCClip_U_skew"] == 0.15
    assert out["TGCClip_glcm_contrast_mean"] == 1.2
    assert out["TGCClip_glcm_homogeneity_mean"] == 0.82
    assert out["TGCClip_glcm_energy_mean"] == 0.41
    assert out["TGCClip_glcm_entropy_mean"] == 2.7
    assert out["TGCClip_niqe"] == 4.2
    assert out["TGCClip_brisque"] == 18.5
    assert out["TGCClip_tenengrad_mean"] == 0.33
    assert out["TGCClip_gradient_energy_mean"] == 0.21
    assert out["TGCClip_global_contrast_std"] == 0.09
    assert out["TGCClip_ref_l1"] == 0.08
    assert out["TGCClip_ref_cwssim"] == 0.91
    assert out["TGCClip_fid"] == 0.45
    assert out["TGCClip_kid"] == 0.07
    assert out["TGCClip_temporal_mad_mean"] == 0.03
    assert out["TGCClip_frame_count"] == 12.0


def test_split_test_metric_groups_treats_delta_metrics_as_higher_is_better() -> None:
    low, high, other = _split_test_metric_groups(
        {
            "Delta_L1": 0.02,
            "Delta_TGCClip_ref_l1": 0.03,
            "Bad_L1": 0.20,
            "Bad_SSIM": 0.55,
        }
    )

    assert "Delta_L1" in high
    assert "Delta_TGCClip_ref_l1" in high
    assert "Bad_L1" in low
    assert "Bad_SSIM" in high
    assert not other


def test_plot_tgc_frame_distributions_writes_pages_for_all_numeric_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "tgc_eval.csv"
    data = {
        "frame_index": [0, 1, 2, 3],
        "U_cov": [1.0, 1.1, 1.2, 1.3],
        "U_skew": [0.1, 0.2, 0.2, 0.3],
        "log_slope": [-0.2, -0.1, -0.1, -0.05],
        "U_low": [5.0, 4.5, 4.0, 3.5],
        "enl_mean": [2.0, 2.1, 2.2, 2.3],
        "glcm_contrast_mean": [0.5, 0.6, 0.7, 0.8],
        "glcm_homogeneity_mean": [0.7, 0.72, 0.74, 0.76],
        "glcm_energy_mean": [0.4, 0.42, 0.44, 0.46],
        "glcm_entropy_mean": [1.2, 1.25, 1.3, 1.35],
        "niqe": [4.0, 4.1, 4.2, 4.3],
        "tenengrad_mean": [0.2, 0.25, 0.3, 0.35],
    }
    pd.DataFrame(data).to_csv(csv_path, index=False)

    out_paths = _plot_tgc_frame_distributions(
        tgc_eval_csv=str(csv_path),
        out_path=str(tmp_path / "frame_distributions.png"),
    )

    assert len(out_paths) >= 2
    assert all(Path(p).is_file() for p in out_paths)


def test_plot_training_curves_saves_other_metrics_group(tmp_path: Path) -> None:
    history = {
        "train_G": [1.0, 0.9, 0.8, 0.75, 0.7],
        "train_D": [0.6, 0.55, 0.52, 0.5, 0.48],
        "TGCImprove": [0.02, 0.05, 0.08, 0.1, 0.12],
        "TGCProfileCorr": [0.4, 0.5, 0.6, 0.7, 0.75],
    }
    cfg = {
        "visualization": {
            "save_individual_plots": True,
            "plot_comparisons": [],
            "create_html_report": False,
        }
    }

    plot_training_curves(history, str(tmp_path), cfg)

    assert (tmp_path / "other_metrics.png").is_file()
    assert (tmp_path / "other_TGCImprove.png").is_file()
    assert (tmp_path / "other_TGCProfileCorr.png").is_file()


def test_plot_test_evaluation_summary_writes_improvement_plots(tmp_path: Path) -> None:
    metrics = {
        "L1": 0.10,
        "Bad_L1": 0.20,
        "Delta_L1": 0.10,
        "SSIM": 0.82,
        "Bad_SSIM": 0.70,
        "Delta_SSIM": 0.12,
        "TGCImprove": 0.08,
        "HistWDImprove": 0.03,
    }

    out_paths = plot_test_evaluation_summary(metrics, str(tmp_path), tgc_eval_csv=None)

    assert (tmp_path / "test_metrics_improvement_scalars.png").is_file()
    assert (tmp_path / "test_metrics_improvement_vs_bad.png").is_file()
    assert str(tmp_path / "test_metrics_improvement_scalars.png") in out_paths
    assert str(tmp_path / "test_metrics_improvement_vs_bad.png") in out_paths


def test_plot_test_evaluation_summary_writes_inference_time_boxplot(tmp_path: Path) -> None:
    inference_csv = tmp_path / "inference_times_test.csv"
    pd.DataFrame(
        {
            "sample_index": [0, 1, 2, 3, 4, 5],
            "inference_time_ms": [10.0, 12.0, 11.5, 8.0, 9.0, 8.8],
            "model_type": ["default", "default", "default", "geogain", "geogain", "geogain"],
        }
    ).to_csv(inference_csv, index=False)

    out_paths = plot_test_evaluation_summary(
        test_metrics={},
        out_dir=str(tmp_path),
        tgc_eval_csv=None,
        inference_time_csv=str(inference_csv),
    )

    assert (tmp_path / "test_inference_time_boxplot.png").is_file()
    assert str(tmp_path / "test_inference_time_boxplot.png") in out_paths
