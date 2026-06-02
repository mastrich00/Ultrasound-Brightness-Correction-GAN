from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from utils.paired_run_consistency import (
    benjamini_hochberg_fdr,
    build_across_run_results,
    compute_run_level_summary,
    format_results_entry,
    plot_run_consistency_forest,
    plot_run_metric_heatmap,
    run_level_zero_test,
    signed_delta_from_values,
    signed_relative_symmetric,
)


def test_signed_relative_symmetric_respects_direction_and_near_zero_stability() -> None:
    assert signed_delta_from_values(10.0, 12.0, "higher") == 2.0
    assert signed_delta_from_values(10.0, 8.0, "lower") == 2.0

    rel_higher = signed_relative_symmetric(10.0, 12.0, "higher", eps=1e-6)
    rel_lower = signed_relative_symmetric(10.0, 8.0, "lower", eps=1e-6)
    assert rel_higher > 0.0
    assert rel_lower > 0.0

    near_zero = signed_relative_symmetric(0.0, 0.0, "higher", eps=1e-6)
    assert np.isfinite(near_zero)
    assert near_zero == 0.0


def test_compute_run_level_summary_computes_expected_statistics() -> None:
    df = pd.DataFrame(
        [
            {"run_id": "r1", "run_dir": "x/r1", "split": "test", "metric": "PSNR", "signed_rel_improvement": 0.1},
            {"run_id": "r1", "run_dir": "x/r1", "split": "test", "metric": "PSNR", "signed_rel_improvement": 0.3},
            {"run_id": "r1", "run_dir": "x/r1", "split": "test", "metric": "PSNR", "signed_rel_improvement": -0.2},
            {"run_id": "r2", "run_dir": "x/r2", "split": "test", "metric": "PSNR", "signed_rel_improvement": 0.4},
            {"run_id": "r2", "run_dir": "x/r2", "split": "test", "metric": "PSNR", "signed_rel_improvement": 0.6},
        ]
    )
    out = compute_run_level_summary(df)
    assert not out.empty

    r1 = out[(out["run_id"] == "r1") & (out["metric"] == "PSNR")].iloc[0]
    assert np.isclose(r1["effect_median"], 0.1)
    assert np.isclose(r1["effect_mean"], (0.1 + 0.3 - 0.2) / 3.0)
    assert int(r1["n_samples"]) == 3
    assert int(r1["n_positive"]) == 2
    assert np.isclose(r1["fraction_positive"], 2.0 / 3.0)


def test_run_level_zero_test_falls_back_to_sign_test_when_wilcoxon_not_applicable() -> None:
    single = run_level_zero_test([0.2])
    assert single["test"] == "sign_test"
    assert single["n_runs"] == 1
    assert "requires_at_least_2" in single["note"] or "wilcoxon" in single["note"]

    all_zero = run_level_zero_test([0.0, 0.0, 0.0])
    assert all_zero["test"] == "sign_test"
    assert all_zero["n_nonzero"] == 0
    assert np.isclose(all_zero["p_value"], 1.0)


def test_bh_fdr_handles_nan_and_expected_order() -> None:
    q = benjamini_hochberg_fdr([0.01, 0.02, 0.5, np.nan])
    assert np.isclose(q[0], 0.03, atol=1e-10)
    assert np.isclose(q[1], 0.03, atol=1e-10)
    assert np.isclose(q[2], 0.5, atol=1e-10)
    assert np.isnan(q[3])


def test_across_run_results_and_formatting() -> None:
    run_summary_df = pd.DataFrame(
        [
            {"run_id": "r1", "run_dir": "d1", "split": "test", "metric": "PSNR", "effect_median": 0.1, "effect_mean": 0.2, "effect_std": 0.1, "effect_iqr": 0.1, "n_samples": 10, "n_positive": 7, "fraction_positive": 0.7},
            {"run_id": "r2", "run_dir": "d2", "split": "test", "metric": "PSNR", "effect_median": 0.2, "effect_mean": 0.25, "effect_std": 0.1, "effect_iqr": 0.1, "n_samples": 10, "n_positive": 8, "fraction_positive": 0.8},
            {"run_id": "r3", "run_dir": "d3", "split": "test", "metric": "PSNR", "effect_median": -0.1, "effect_mean": -0.05, "effect_std": 0.1, "effect_iqr": 0.1, "n_samples": 10, "n_positive": 3, "fraction_positive": 0.3},
        ]
    )
    res = build_across_run_results(
        run_summary_df=run_summary_df,
        run_effect="median",
        center="median",
        n_boot=200,
        random_seed=123,
    )
    assert not res.empty
    row = res.iloc[0]
    assert int(row["total_runs"]) == 3
    assert row["test"] in {"wilcoxon", "sign_test"}
    compact = format_results_entry(row, center="median", precision=3)
    assert "q=" in compact
    assert "/" in compact


def test_forest_and_heatmap_plots_write_files(tmp_path: Path) -> None:
    runs = ["r1", "r2", "r3", "r4"]
    metrics = ["PSNR", "L1", "SSIM"]
    rows = []
    rng = np.random.default_rng(2026)
    for split in ("val", "test"):
        for run_id in runs:
            for metric in metrics:
                vals = rng.normal(loc=0.1 if metric != "L1" else -0.05, scale=0.08, size=20)
                rows.append(
                    {
                        "run_id": run_id,
                        "run_dir": f"/tmp/{run_id}",
                        "split": split,
                        "metric": metric,
                        "effect_median": float(np.median(vals)),
                        "effect_mean": float(np.mean(vals)),
                        "effect_std": float(np.std(vals)),
                        "effect_iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                        "n_samples": int(vals.size),
                        "n_positive": int(np.sum(vals > 0.0)),
                        "fraction_positive": float(np.mean(vals > 0.0)),
                    }
                )
    run_summary_df = pd.DataFrame(rows)

    forest_path = tmp_path / "forest.png"
    out_forest = plot_run_consistency_forest(
        run_summary_df=run_summary_df,
        out_path=forest_path,
        run_effect="median",
        center="median",
        interval="bootstrap_ci",
        splits=("val", "test"),
        n_boot=200,
        random_seed=123,
        dpi=120,
    )
    assert out_forest.exists()

    for split in ("val", "test"):
        heatmap_path = tmp_path / f"heatmap_{split}.png"
        out_heatmap = plot_run_metric_heatmap(
            run_summary_df=run_summary_df,
            split=split,
            out_path=heatmap_path,
            run_effect="median",
            annotate_max_cells=100,
            dpi=120,
        )
        assert out_heatmap.exists()
