"""
Combine paired-quality run-consistency outputs into model-comparison plots.

This script keeps all legacy outputs and adds an RQ2-focused figure suite:
  - grouped forest plot of model deltas (per dataset, test split)
  - paired split-level slope plots for key metrics (per dataset)
  - quality-efficiency Pareto plot (cross-dataset)
  - average FPS-by-dataset/model bar plot
  - optional qualitative panel from manifest
  - optional gain-profile overlays from manifest

Examples
--------
Single-dataset (legacy-compatible output paths):
  python scripts/combine_paired_quality_run_consistency_plots.py ^
    --left_dir runs/real_multisplit_compare/consistency_default ^
    --right_dir runs/real_multisplit_compare/consistency_geogain ^
    --left_label default ^
    --right_label geogain ^
    --out_dir runs/real_multisplit_compare/consistency_default_vs_geogain

Dual-dataset:
  python scripts/combine_paired_quality_run_consistency_plots.py ^
    --dataset_name real ^
    --left_dir runs/real_multisplit_compare/consistency_default ^
    --right_dir runs/real_multisplit_compare/consistency_geogain ^
    --extra_dataset echonet runs/echonet_multisplit_compare/consistency_default runs/echonet_multisplit_compare/consistency_geogain ^
    --left_label default ^
    --right_label geogain ^
    --out_dir runs/rq2_tradeoff_suite

Automatic real+echonet dual-dataset preset:
  python scripts/combine_paired_quality_run_consistency_plots.py ^
    --auto_multisplit_compare ^
    --left_label default ^
    --right_label geogain ^
    --out_dir runs/rq2_tradeoff_suite
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.paired_run_consistency import plot_run_consistency_forest

try:
    from scipy.stats import binomtest, wilcoxon
except Exception:  # pragma: no cover - SciPy may be unavailable in minimal envs.
    binomtest = None
    wilcoxon = None


RUN_LEVEL_REQUIRED_COLUMNS = {
    "run_id",
    "run_dir",
    "split",
    "metric",
    "effect_median",
    "effect_mean",
}

ACROSS_REQUIRED_COLUMNS = {
    "split",
    "metric",
    "across_run_center",
}

HISTORY_REQUIRED_COLUMNS = {
    "metric",
    "epoch",
    "mean_value",
    "ci_low",
    "ci_high",
}

LEGEND_LABEL_ALIASES = {
    "default": "RetinexNet",
    "geogain": "GeoGainNet",
}

AUTO_MULTISPLIT_DATASET_DIRS_DEFAULT = (
    "real_multisplit_compare",
    "echonet_multisplit_compare",
)
AUTO_MULTISPLIT_LEFT_SUBDIR_DEFAULT = "consistency_default"
AUTO_MULTISPLIT_RIGHT_SUBDIR_DEFAULT = "consistency_geogain"
AUTO_MULTISPLIT_OUT_DIR_DEFAULT = "runs/rq2_tradeoff_suite"

CPU_GPU_BENCHMARK_REQUIRED_COLUMNS = (
    "dataset",
    "split_tag",
    "model",
    "cpu_inference_fps",
    "cpu_inference_time_ms",
    "gpu_inference_fps",
    "gpu_inference_time_ms",
)
CPU_GPU_BENCHMARK_DEFAULT_DATASET_ORDER = ("echonet", "real")
CPU_GPU_BENCHMARK_DEFAULT_MODEL_ORDER = ("default", "geogain")

RQ2_SIGN_CAVEAT_TEXT = (
    "Exact paired run-level tests and BH-FDR correction use the non-zero "
    "paired repeats reported in the CSV summaries."
)

RQ2_QUALITY_FAMILY = "Image quality"
RQ2_TGC_FAMILY = "TGC profile"
RQ2_GAIN_FAMILY = "Gain fidelity"
RQ2_ANATOMY_FAMILY = "Anatomy"
RQ2_TEMPORAL_FAMILY = "Temporal"
RQ2_EFFICIENCY_FAMILY = "Efficiency"
RQ2_FAMILY_ORDER = [
    RQ2_QUALITY_FAMILY,
    RQ2_TGC_FAMILY,
    RQ2_GAIN_FAMILY,
    RQ2_ANATOMY_FAMILY,
    RQ2_TEMPORAL_FAMILY,
    RQ2_EFFICIENCY_FAMILY,
]
RQ2_FAMILY_COLOR = {
    RQ2_QUALITY_FAMILY: "#4C78A8",
    RQ2_TGC_FAMILY: "#F58518",
    RQ2_GAIN_FAMILY: "#54A24B",
    RQ2_ANATOMY_FAMILY: "#E45756",
    RQ2_TEMPORAL_FAMILY: "#72B7B2",
    RQ2_EFFICIENCY_FAMILY: "#9D755D",
}
GROUPED_RUN_CONSISTENCY_EXCLUDE_METRICS_DEFAULT = ("FID", "KID")

# Readability-oriented font profile for thesis figures.
THESIS_SUPTITLE_FONTSIZE = 15
THESIS_TITLE_FONTSIZE = 13
THESIS_PANEL_TITLE_FONTSIZE = 11
THESIS_AXIS_LABEL_FONTSIZE = 12
THESIS_TICK_FONTSIZE = 10
THESIS_PANEL_LABEL_FONTSIZE = 10
THESIS_LEGEND_FONTSIZE = 10
CPU_GPU_BENCHMARK_TITLE_FONTSIZE = 18
CPU_GPU_BENCHMARK_AXIS_LABEL_FONTSIZE = 16
CPU_GPU_BENCHMARK_TICK_FONTSIZE = 14
CPU_GPU_BENCHMARK_LEGEND_FONTSIZE = 14
CPU_GPU_BENCHMARK_LEGEND_MARKER_SIZE = 10
RQ2_CROSS_DELTA_TITLE_FONTSIZE = 18
RQ2_CROSS_DELTA_AXIS_LABEL_FONTSIZE = 16
RQ2_CROSS_DELTA_XTICK_FONTSIZE = 13
RQ2_CROSS_DELTA_YTICK_FONTSIZE = 14
RQ2_CROSS_DELTA_LEGEND_FONTSIZE = 14
RQ2_CROSS_DELTA_FIG_WIDTH = 12.8
RQ2_CROSS_DELTA_ROW_HEIGHT = 0.58
RQ2_ANATOMY_BOXPLOT_TITLE_FONTSIZE = 22
RQ2_ANATOMY_BOXPLOT_AXIS_LABEL_FONTSIZE = 17
RQ2_ANATOMY_BOXPLOT_TICK_FONTSIZE = 15
RQ2_ANATOMY_BOXPLOT_LEGEND_FONTSIZE = 14
RQ2_ANATOMY_BOXPLOT_LEGEND_MARKER_SIZE = 10
RQ2_ANATOMY_BOXPLOT_FIG_WIDTH = 10.2
RQ2_ANATOMY_BOXPLOT_ROW_HEIGHT = 0.82
RQ2_ANATOMY_BOXPLOT_BASE_HEIGHT = 3.1
FACETED_COMPREHENSIVE_PANEL_TITLE_FONTSIZE = 7.5
FACETED_COMPREHENSIVE_AXIS_LABEL_FONTSIZE = 8
FACETED_COMPREHENSIVE_TICK_FONTSIZE = 7
FACETED_COMPREHENSIVE_PANEL_LABEL_FONTSIZE = 7
FACETED_COMPREHENSIVE_LEGEND_FONTSIZE = 6.6
FACETED_COMPREHENSIVE_LINEWIDTH = 1.35
FACETED_COMPREHENSIVE_GRID_LINEWIDTH = 0.45
FACETED_COMPREHENSIVE_FIGSIZE = (3.65, 2.9)
SELECTED_TGCCLIP_OVERLAY_SUPTITLE_FONTSIZE = 20
SELECTED_TGCCLIP_OVERLAY_PANEL_TITLE_FONTSIZE = 17
SELECTED_TGCCLIP_OVERLAY_AXIS_LABEL_FONTSIZE = 16
SELECTED_TGCCLIP_OVERLAY_TICK_FONTSIZE = 14
SELECTED_TGCCLIP_OVERLAY_EMPTY_FONTSIZE = 15
SELECTED_TGCCLIP_OVERLAY_LEGEND_FONTSIZE = 14
SELECTED_TGCCLIP_OVERLAY_LINEWIDTH = 2.8
SELECTED_TGCCLIP_OVERLAY_GRID_LINEWIDTH = 0.95
GROUPED_CONSISTENCY_FONT_SCALE = 1.50
GROUPED_CONSISTENCY_ROW_HEIGHT = 0.70
GROUPED_CONSISTENCY_FIG_WIDTH = 14.8
GROUPED_CONSISTENCY_CLUSTER_SPAN = 0.72
GROUPED_CONSISTENCY_BOX_WIDTH = 0.16
GROUPED_CONSISTENCY_POINT_SIZE = 19
GROUPED_CONSISTENCY_METRIC_YLABEL_X = 0.025

RQ2_QUAL_REQUIRED_COLUMNS = [
    "dataset",
    "case_id",
    "bad_path",
    "reference_path",
    "retinex_path",
    "geo_path",
    "retinex_gain_map_path",
    "geo_gain_map_path",
    "target_gain_map_path",
]

RQ2_GAIN_PROFILE_REQUIRED_COLUMNS = [
    "dataset",
    "case_id",
    "target_profile_path",
    "retinex_profile_path",
    "geo_profile_path",
]

SUPPLEMENTAL_METRIC_ALIASES = {
    "InferenceFPS": ("InferenceFPS", "fps", "FPS", "inference_fps"),
    "InferenceTimeMs": (
        "InferenceTimeMs",
        "inference_time_ms",
        "inference_time",
        "latency_ms",
        "latency",
    ),
    "TemporalSeqProfileL1": (
        "TemporalSeqProfileL1",
        "TGCClip_temporal_profile_l1_mean",
        "temporal_seq_profile_l1",
    ),
    "AnatomyGradCorr_Input": ("AnatomyGradCorr_Input",),
}

RQ2_SUPPLEMENTAL_EFFICIENCY_METRICS = (
    "InferenceFPS",
    "InferenceTimeMs",
)

EXPLICIT_METRIC_DIRECTION = {
    "L1": "lower",
    "PatchL1": "lower",
    "MaskedL1": "lower",
    "SSIM": "higher",
    "MaskedSSIM": "higher",
    "PSNR": "higher",
    "GradCorr": "higher",
    "Histogram": "higher",
    "HistWD": "lower",
    "HistWDDepth": "lower",
    "FID": "lower",
    "KID": "lower",
    "TGCProfileErr": "lower",
    "TGCProfileCorr": "higher",
    "TGCImprove": "higher",
    "GainGT_MAE": "lower",
    "GainGT_RMSE": "lower",
    "GainGT_ProfileErr": "lower",
    "GainGT_ProfileSlopeErr": "lower",
    "GainGT_ProfileCorr": "higher",
    "AnatomyGradCorr_Input": "higher",
    "AnatomyGradCorr_Target": "higher",
    "AnatomyNMI_Input": "higher",
    "AnatomyNMI_Target": "higher",
    "TemporalSeqProfileL1": "lower",
    "TemporalSeqMAD": "lower",
    "InferenceFPS": "higher",
    "InferenceTimeMs": "lower",
    "fps": "higher",
    "inference_time_ms": "lower",
}

METHOD_CORRECTION_QUALITY_METRICS = (
    "L1",
    "PatchL1",
    "SSIM",
    "PSNR",
    "HistWD",
    "HistWDDepth",
    "FID",
    "KID",
    "TGCClip_ref_l1",
    "TGCClip_ref_cwssim",
)
METHOD_DEPTH_BEHAVIOR_METRICS = (
    "TGCProfileErr",
    "TGCProfileCorr",
    "TGCImprove",
)
METHOD_GAIN_FIDELITY_METRICS = (
    "GainGT_MAE",
    "GainGT_RMSE",
    "GainGT_ProfileCorr",
    "GainDelta_MAE",
)
METHOD_ANATOMY_PRESERVATION_METRICS = (
    "AnatomyGradCorr_Input",
    "AnatomyNMI_Input",
    "AnatomyGradCorr_Target",
    "AnatomyNMI_Target",
)
RQ2_ANATOMY_BOXPLOT_METRICS = (
    "AnatomyGradCorr_Input",
    "AnatomyGradCorr_Target",
    "AnatomyNMI_Input",
    "AnatomyNMI_Target",
)
METHOD_TEMPORAL_EFFICIENCY_METRICS = (
    "TemporalSeqMAD",
    "TemporalSeqProfileL1",
    "TGCClip_temporal_mad_mean",
    "TGCClip_temporal_profile_l1_mean",
    "inference_time_ms",
    "fps",
    "InferenceTimeMs",
    "InferenceFPS",
)

_METHOD_EXPLICIT_METRIC_ORDER = (
    list(METHOD_CORRECTION_QUALITY_METRICS)
    + list(METHOD_DEPTH_BEHAVIOR_METRICS)
    + list(METHOD_GAIN_FIDELITY_METRICS)
    + list(METHOD_ANATOMY_PRESERVATION_METRICS)
    + list(METHOD_TEMPORAL_EFFICIENCY_METRICS)
)
_METHOD_EXPLICIT_METRIC_RANK = {
    str(metric).strip().lower(): idx for idx, metric in enumerate(_METHOD_EXPLICIT_METRIC_ORDER)
}
_METHOD_CORRECTION_QUALITY_SET = {str(metric).strip().lower() for metric in METHOD_CORRECTION_QUALITY_METRICS}
_METHOD_DEPTH_BEHAVIOR_SET = {str(metric).strip().lower() for metric in METHOD_DEPTH_BEHAVIOR_METRICS}
_METHOD_GAIN_FIDELITY_SET = {str(metric).strip().lower() for metric in METHOD_GAIN_FIDELITY_METRICS}
_METHOD_ANATOMY_PRESERVATION_SET = {str(metric).strip().lower() for metric in METHOD_ANATOMY_PRESERVATION_METRICS}
_METHOD_TEMPORAL_EFFICIENCY_SET = {str(metric).strip().lower() for metric in METHOD_TEMPORAL_EFFICIENCY_METRICS}

METRIC_SYMBOL_LABELS = {
    "L1": r"$L_1$",
    "PatchL1": r"$L_1^{\mathrm{patch}}$",
    "MaskedL1": r"$L_1^{\mathrm{mask}}$",
    "Perceptual": r"$L_{\mathrm{perc}}$",
    "SSIM": r"$\mathrm{SSIM}$",
    "MaskedSSIM": r"$\mathrm{SSIM}^{\mathrm{mask}}$",
    "PSNR": r"$\mathrm{PSNR}$",
    "GradCorr": r"$\rho_{\nabla}$",
    "Histogram": r"$S_{\mathrm{hist}}$",
    "HistWD": r"$\mathrm{WD}_{H}$",
    "HistWDDepth": r"$\mathrm{WD}_{H,d}$",
    "FID": r"$\mathrm{FID}$",
    "KID": r"$\mathrm{KID}$",
    "TGCProfileErr": r"$E_{\mathrm{TGC}}$",
    "TGCProfileCorr": r"$\rho_{\mathrm{TGC}}$",
    "TGCImprove": r"$\Delta_{\mathrm{TGC}}$",
    "GainGT_MAE": r"$\mathrm{MAE}_{G}$",
    "GainGT_RMSE": r"$\mathrm{RMSE}_{G}$",
    "GainGT_LogMAE": r"$\mathrm{MAE}_{\log G}$",
    "GainGT_LogRMSE": r"$\mathrm{RMSE}_{\log G}$",
    "GainGT_ProfileErr": r"$E_G^{\mathrm{prof}}$",
    "GainGT_ProfileCorr": r"$\rho_G^{\mathrm{prof}}$",
    "GainGT_ProfileSlopeErr": r"$E_{G'}^{\mathrm{prof}}$",
    "GainGT_ProfileCurvErr": r"$E_{G''}^{\mathrm{prof}}$",
    "GainDelta_MAE": r"$\mathrm{MAE}_{\Delta I}$",
    "AnatomyGradCorr_Input": r"$\rho_{\nabla,A}^{\mathrm{in}}$",
    "AnatomyGradCorr_Target": r"$\rho_{\nabla,A}^{\mathrm{tar}}$",
    "AnatomyNMI_Input": r"$\mathrm{NMI}_{A}^{\mathrm{in}}$",
    "AnatomyNMI_Target": r"$\mathrm{NMI}_{A}^{\mathrm{tar}}$",
    "TemporalSeqMAD": r"$\mathrm{MAD}_{t}$",
    "TemporalSeqProfileL1": r"$L_{1,t}^{\mathrm{prof}}$",
    "TGCClip_temporal_mad_mean": r"$\mathrm{MAD}_{t}^{\mathrm{clip}}$",
    "TGCClip_temporal_profile_l1_mean": r"$L_{1,t}^{\mathrm{clip},\mathrm{prof}}$",
    "TGCClip_ref_l1": r"$L_1^{\mathrm{clip},\mathrm{ref}}$",
    "TGCClip_ref_cwssim": r"$\mathrm{CWSSIM}^{\mathrm{clip},\mathrm{ref}}$",
    "TGCClip_ref_hist_wasserstein": r"$\mathrm{WD}_{H}^{\mathrm{clip}}$",
    "TGCClip_ref_hist_wasserstein_depth": r"$\mathrm{WD}_{H,d}^{\mathrm{clip}}$",
    "TGCClip_ref_hist_wasserstein_depth_mean": r"$\overline{\mathrm{WD}}_{H,d}^{\mathrm{clip}}$",
    "TGCClip_ref_hist_wasserstein_depth_std": r"$\sigma(\mathrm{WD}_{H,d}^{\mathrm{clip}})$",
    "TGCClip_U_low": r"$U_{\mathrm{low}}^{\mathrm{clip}}$",
    "TGCClip_log_slope": r"$s_{\log}^{\mathrm{clip}}$",
    "TGCClip_fid": r"$\mathrm{FID}^{\mathrm{clip}}$",
    "train_G": r"$\mathcal{L}_{G}^{\mathrm{train}}$",
    "train_D": r"$\mathcal{L}_{D}^{\mathrm{train}}$",
    "InferenceFPS": r"$\mathrm{FPS}_{\mathrm{inf}}$",
    "InferenceTimeMs": r"$t_{\mathrm{inf}}$",
    "fps": r"$\mathrm{FPS}_{\mathrm{inf}}$",
    "inference_fps": r"$\mathrm{FPS}_{\mathrm{inf}}$",
    "inference_time_ms": r"$t_{\mathrm{inf}}$",
}
_METRIC_SYMBOL_LABELS_LOWER = {
    str(key).strip().lower(): value for key, value in METRIC_SYMBOL_LABELS.items()
}


def _normalize_split(split_value):
    return str(split_value).strip().lower()


def _normalize_label_token(value):
    txt = str(value).strip()
    if not txt:
        return "model"
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in txt)
    while "__" in safe:
        safe = safe.replace("__", "_")
    safe = safe.strip("_")
    return safe or "model"


def _canonical_display_label(value):
    txt = str(value).strip()
    if not txt:
        return txt
    return LEGEND_LABEL_ALIASES.get(txt.lower(), txt)


def _display_dataset_name(dataset_key):
    dk = str(dataset_key).strip().lower()
    if dk == "real":
        return "Real"
    if dk == "echonet":
        return "EchoNet"
    raw = str(dataset_key).strip()
    return raw or "Dataset"


def _metric_symbol_label(metric_name):
    txt = str(metric_name).strip()
    if not txt:
        return txt

    direct = METRIC_SYMBOL_LABELS.get(txt)
    if direct is not None:
        return direct
    key = txt.lower()
    direct = _METRIC_SYMBOL_LABELS_LOWER.get(key)
    if direct is not None:
        return direct

    for prefix in ("train_", "val_", "test_"):
        if key.startswith(prefix):
            rest = txt[len(prefix) :]
            rest_label = _metric_symbol_label(rest)
            if rest_label != rest:
                return f"{prefix[:-1]} {rest_label}"
            break
    return txt


def _metric_symbol_title(raw_title, metric_names=None):
    metrics = [str(m).strip() for m in (metric_names or []) if str(m).strip()]
    if metrics:
        labels = [_metric_symbol_label(metric) for metric in metrics]
        if len(labels) == 1:
            return labels[0]
        return " / ".join(labels)

    txt = str(raw_title).strip()
    if not txt:
        return txt
    mapped = _metric_symbol_label(txt)
    if mapped != txt:
        return mapped
    txt_low = txt.lower()
    if "tgcclip_ref_hist_wasserstein_depth" in txt_low and "mean/std" in txt_low:
        return (
            r"$\overline{\mathrm{WD}}_{H,d}^{\mathrm{clip}}$"
            " / "
            r"$\sigma(\mathrm{WD}_{H,d}^{\mathrm{clip}})$"
        )
    return txt


def _dataset_name_from_compare_dir(dir_name):
    leaf = Path(str(dir_name).strip()).name.strip()
    if not leaf:
        return "dataset"
    suffix = "_multisplit_compare"
    if leaf.lower().endswith(suffix) and len(leaf) > len(suffix):
        leaf = leaf[: -len(suffix)]
    return leaf or "dataset"


def _label_from_consistency_subdir(subdir_name, fallback):
    label = Path(str(subdir_name).strip()).name.strip()
    if not label:
        return str(fallback).strip() or "model"
    prefix = "consistency_"
    if label.lower().startswith(prefix) and len(label) > len(prefix):
        label = label[len(prefix) :]
    return label or (str(fallback).strip() or "model")


def _build_auto_multisplit_dataset_specs(runs_root, dataset_dirs, left_subdir, right_subdir):
    root = Path(str(runs_root).strip() or "runs").expanduser().resolve()
    left_name = str(left_subdir).strip()
    right_name = str(right_subdir).strip()
    if not left_name or not right_name:
        raise ValueError("--auto_left_subdir and --auto_right_subdir must be non-empty.")

    specs = []
    missing_dirs = []
    for raw in (dataset_dirs or []):
        dataset_dir_name = str(raw).strip()
        if not dataset_dir_name:
            continue
        dataset_root = root / dataset_dir_name
        left_dir = dataset_root / left_name
        right_dir = dataset_root / right_name
        if not left_dir.is_dir():
            missing_dirs.append(left_dir)
        if not right_dir.is_dir():
            missing_dirs.append(right_dir)
        specs.append(
            {
                "name": _dataset_name_from_compare_dir(dataset_dir_name),
                "left_dir": str(left_dir),
                "right_dir": str(right_dir),
            }
        )

    if not specs:
        raise ValueError("--auto_dataset_dirs resolved to an empty dataset list.")
    if missing_dirs:
        missing_unique = sorted({str(p) for p in missing_dirs})
        raise FileNotFoundError(
            "Auto multisplit mode expected consistency folders that were not found:\n  "
            + "\n  ".join(missing_unique)
        )
    return specs


def _method_metric_group_rank(metric_name):
    key = str(metric_name).strip().lower()
    if not key:
        return 99

    if key in _METHOD_CORRECTION_QUALITY_SET or key.startswith("tgcclip_ref_"):
        return 0
    if key in _METHOD_DEPTH_BEHAVIOR_SET or key.startswith("tgcprofile") or key == "tgcimprove":
        return 1
    if key in _METHOD_GAIN_FIDELITY_SET or key.startswith("gaingt_") or key.startswith("gaindelta_") or key.startswith(
        "gain"
    ):
        return 2
    if key in _METHOD_ANATOMY_PRESERVATION_SET or key.startswith("anatomy"):
        return 3
    if (
        key in _METHOD_TEMPORAL_EFFICIENCY_SET
        or key.startswith("temporalseq")
        or key.startswith("tgcclip_temporal_")
    ):
        return 4
    if key == "fps" or key.endswith("_fps") or "inference" in key:
        return 4
    if key.startswith("tgcclip_"):
        return 5
    return 6


def _method_metric_sort_key(metric_name):
    key = str(metric_name).strip().lower()
    return (
        _method_metric_group_rank(key),
        _METHOD_EXPLICIT_METRIC_RANK.get(key, 10_000),
        key,
    )


def _order_metrics_like_method(metric_names):
    seen = set()
    unique = []
    for raw in (metric_names or []):
        metric = str(raw).strip()
        if not metric or metric in seen:
            continue
        seen.add(metric)
        unique.append(metric)
    return sorted(unique, key=_method_metric_sort_key)


def _apply_method_metric_order(df, split_col="split", metric_col="metric"):
    if df is None or df.empty or metric_col not in df.columns:
        return df

    metric_order = _order_metrics_like_method(df[metric_col].astype(str).tolist())
    metric_rank = {metric: idx for idx, metric in enumerate(metric_order)}

    out = df.copy()
    out["_metric_rank"] = out[metric_col].astype(str).map(lambda m: metric_rank.get(str(m), len(metric_rank)))

    sort_cols = []
    if split_col in out.columns:
        sort_cols.append(split_col)
    sort_cols.extend(["_metric_rank", metric_col])

    out = out.sort_values(sort_cols, kind="mergesort").drop(columns=["_metric_rank"]).reset_index(drop=True)
    return out


def _metric_direction(metric_name):
    key = str(metric_name).strip()
    if not key:
        return "higher"

    for raw_key, raw_dir in EXPLICIT_METRIC_DIRECTION.items():
        if raw_key.lower() == key.lower():
            return raw_dir

    low_tokens = ("loss", "err", "error", "mae", "rmse", "l1", "wd", "fid", "kid", "distance", "latency", "time")
    high_tokens = ("ssim", "psnr", "corr", "nmi", "improve", "fps", "accuracy", "dice")
    key_low = key.lower()

    if any(tok in key_low for tok in low_tokens):
        return "lower"
    if any(tok in key_low for tok in high_tokens):
        return "higher"
    return "higher"


def _direction_sign(metric_name):
    return 1.0 if _metric_direction(metric_name) == "higher" else -1.0


def _rq2_metric_family(metric_name):
    key = str(metric_name).strip().lower()
    if not key:
        return RQ2_QUALITY_FAMILY

    if "inference" in key or key == "fps" or key.endswith("_fps") or "latency" in key:
        return RQ2_EFFICIENCY_FAMILY
    if key.startswith("temporalseq") or key.startswith("tgcclip_temporal_"):
        return RQ2_TEMPORAL_FAMILY
    if key.startswith("anatomy"):
        return RQ2_ANATOMY_FAMILY
    if key.startswith("gaingt_") or key.startswith("gaindelta_") or key.startswith("gain"):
        return RQ2_GAIN_FAMILY
    if key.startswith("tgcprofile") or key == "tgcimprove" or key.startswith("tgcclip_ref_"):
        return RQ2_TGC_FAMILY
    return RQ2_QUALITY_FAMILY


def _rq2_metric_sort_key(metric_name):
    family = _rq2_metric_family(metric_name)
    family_rank = RQ2_FAMILY_ORDER.index(family) if family in RQ2_FAMILY_ORDER else 99
    return (family_rank, _method_metric_sort_key(metric_name))


def _build_rq2_grouped_metric_label_map(metric_names, include_family_prefix=True):
    unique_metrics = []
    seen = set()
    for raw in metric_names or []:
        metric = str(raw).strip()
        if not metric or metric in seen:
            continue
        seen.add(metric)
        unique_metrics.append(metric)

    ordered_metrics = sorted(unique_metrics, key=_rq2_metric_sort_key)
    label_map = {}
    used_labels = set()
    for metric in ordered_metrics:
        family = _rq2_metric_family(metric)
        metric_label = _metric_symbol_label(metric)
        if bool(include_family_prefix):
            base_label = f"{family} | {metric_label}"
        else:
            base_label = str(metric_label)
        label = base_label
        suffix = 2
        while label in used_labels:
            label = f"{base_label} [{suffix}]"
            suffix += 1
        used_labels.add(label)
        label_map[metric] = label

    ordered_labels = [label_map[m] for m in ordered_metrics if m in label_map]
    return ordered_metrics, label_map, ordered_labels


def _strip_grouped_metric_family_prefix(metric_label):
    txt = str(metric_label).strip()
    if " | " not in txt:
        return txt
    family, metric = txt.split(" | ", 1)
    if family.strip() in RQ2_FAMILY_ORDER and metric.strip():
        return metric.strip()
    return txt


def _coerce_grouped_metric_order_to_raw(metric_order):
    out = []
    seen = set()
    if metric_order is None:
        return out

    for raw in metric_order:
        metric = _strip_grouped_metric_family_prefix(raw)
        if not metric:
            continue
        key = metric.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(metric)
    return out


def _resolve_grouped_reference_metric_order(dataset_results, preferred_dataset="real"):
    if not dataset_results:
        return []

    preferred_key = str(preferred_dataset).strip().lower()
    preferred = []
    fallback = []
    for res in dataset_results:
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip().lower()
        if preferred_key and dataset_name == preferred_key:
            preferred.append(res)
        else:
            fallback.append(res)

    for res in preferred + fallback:
        raw_order = res.get("grouped_forest_raw_metric_order")
        if raw_order is not None:
            order = _coerce_grouped_metric_order_to_raw(raw_order)
            if order:
                return order

        label_order = res.get("grouped_forest_metric_order")
        if label_order is not None:
            order = _coerce_grouped_metric_order_to_raw(label_order)
            if order:
                return order

    return []


def _order_metrics_like_grouped_reference(metric_names, reference_metric_order=None):
    available = []
    available_by_key = {}
    if metric_names is None:
        metric_names = []
    if reference_metric_order is None:
        reference_metric_order = []

    for raw in metric_names:
        metric = str(raw).strip()
        if not metric:
            continue
        key = metric.lower()
        if key in available_by_key:
            continue
        available_by_key[key] = metric
        available.append(metric)

    if not available:
        return []

    ordered = []
    used = set()
    for raw in reference_metric_order:
        metric = _strip_grouped_metric_family_prefix(raw)
        key = metric.lower()
        matched = available_by_key.get(key)
        if matched is None or key in used:
            continue
        ordered.append(matched)
        used.add(key)

    remaining = [metric for metric in available if metric.lower() not in used]
    ordered.extend(sorted(remaining, key=_rq2_metric_sort_key))
    return ordered


def _load_csv(path, required_columns):
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = sorted(set(required_columns) - set(df.columns))
    if missing:
        raise ValueError(f"CSV missing required columns {missing}: {csv_path}")
    return df


def _load_consistency_bundle(base_dir, strict=False):
    base = Path(base_dir).expanduser().resolve()
    if not base.is_dir():
        raise NotADirectoryError(f"Consistency directory not found: {base}")

    run_level_path = base / "run_level_summary.csv"
    across_path = base / "across_run_results.csv"
    history_path = base / "comprehensive_metrics_across_runs_summary.csv"

    run_level_df = _load_csv(run_level_path, RUN_LEVEL_REQUIRED_COLUMNS)
    across_df = _load_csv(across_path, ACROSS_REQUIRED_COLUMNS)

    history_df = None
    if history_path.is_file():
        history_df = _load_csv(history_path, HISTORY_REQUIRED_COLUMNS)
    else:
        msg = f"Optional history summary not found: {history_path}"
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning)

    return {
        "base_dir": base,
        "run_level_df": run_level_df,
        "across_df": across_df,
        "history_df": history_df,
    }


def _pair_key_from_row(row):
    run_dir_raw = str(row.get("run_dir", "")).strip()
    if run_dir_raw:
        run_dir_path = Path(run_dir_raw)
        parent_name = str(run_dir_path.parent.name).strip()
        if parent_name:
            return parent_name

    run_id = str(row.get("run_id", "")).strip()
    if "__" in run_id:
        parts = [p for p in run_id.split("__") if p]
        if len(parts) >= 2:
            return "__".join(parts[:-1])
    return run_id


def _prepare_run_level_df(df, label):
    out = df.copy()
    out["split"] = out["split"].map(_normalize_split)
    out["metric"] = out["metric"].astype(str)
    out["pair_key"] = out.apply(_pair_key_from_row, axis=1).astype(str)
    out["pair_key"] = out["pair_key"].str.strip()
    out = out[out["pair_key"] != ""].copy()

    out[f"effect_median_{label}"] = pd.to_numeric(out["effect_median"], errors="coerce")
    out[f"effect_mean_{label}"] = pd.to_numeric(out["effect_mean"], errors="coerce")
    keep_cols = [
        "split",
        "metric",
        "pair_key",
        "run_id",
        "run_dir",
        f"effect_median_{label}",
        f"effect_mean_{label}",
    ]
    return out[keep_cols].copy()


def _prepare_across_df(df, label):
    out = df.copy()
    out["split"] = out["split"].map(_normalize_split)
    out["metric"] = out["metric"].astype(str)
    out[f"across_run_center_{label}"] = pd.to_numeric(out["across_run_center"], errors="coerce")

    ci_low_col = None
    ci_high_col = None
    if "bootstrap_ci_low" in out.columns and "bootstrap_ci_high" in out.columns:
        ci_low_col = "bootstrap_ci_low"
        ci_high_col = "bootstrap_ci_high"
    elif "mean_ci_low" in out.columns and "mean_ci_high" in out.columns:
        ci_low_col = "mean_ci_low"
        ci_high_col = "mean_ci_high"

    if ci_low_col is not None and ci_high_col is not None:
        out[f"ci_low_{label}"] = pd.to_numeric(out[ci_low_col], errors="coerce")
        out[f"ci_high_{label}"] = pd.to_numeric(out[ci_high_col], errors="coerce")
    else:
        out[f"ci_low_{label}"] = np.nan
        out[f"ci_high_{label}"] = np.nan

    keep_cols = [
        "split",
        "metric",
        f"across_run_center_{label}",
        f"ci_low_{label}",
        f"ci_high_{label}",
    ]
    return out[keep_cols].copy().drop_duplicates(subset=["split", "metric"], keep="first")


def _merge_run_level(left_df, right_df, left_tag, right_tag, run_effect="median"):
    left = _prepare_run_level_df(left_df, label=left_tag)
    right = _prepare_run_level_df(right_df, label=right_tag)
    merged = left.merge(
        right,
        on=["split", "metric", "pair_key"],
        how="inner",
        suffixes=(f"_{left_tag}", f"_{right_tag}"),
    )

    effect_key = "effect_median" if str(run_effect).strip().lower() == "median" else "effect_mean"
    left_col = f"{effect_key}_{left_tag}"
    right_col = f"{effect_key}_{right_tag}"
    merged["delta_effect"] = pd.to_numeric(merged[right_col], errors="coerce") - pd.to_numeric(
        merged[left_col], errors="coerce"
    )
    return merged


def _merge_across(left_df, right_df, left_tag, right_tag):
    left = _prepare_across_df(left_df, label=left_tag)
    right = _prepare_across_df(right_df, label=right_tag)
    merged = left.merge(right, on=["split", "metric"], how="inner")
    merged["delta_across_run_center"] = pd.to_numeric(
        merged[f"across_run_center_{right_tag}"], errors="coerce"
    ) - pd.to_numeric(merged[f"across_run_center_{left_tag}"], errors="coerce")
    return merged


def _benjamini_hochberg_qvalues(p_values):
    vals = pd.to_numeric(pd.Series(p_values), errors="coerce").to_numpy(dtype=np.float64)
    qvals = np.full(vals.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(vals)
    if not np.any(finite_mask):
        return qvals

    finite_vals = vals[finite_mask]
    n = finite_vals.size
    order = np.argsort(finite_vals)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    ordered = finite_vals[order]
    adjusted = ordered * (n / ranks)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    restored = np.full(n, np.nan, dtype=np.float64)
    restored[order] = adjusted
    qvals[finite_mask] = restored
    return qvals


def _manual_sign_test_two_sided(n_positive, n_total):
    if n_total <= 0:
        return float("nan")

    from math import comb

    probs = np.array([comb(n_total, k) * (0.5**n_total) for k in range(n_total + 1)], dtype=np.float64)
    obs_prob = probs[int(n_positive)]
    p = float(np.sum(probs[probs <= obs_prob + 1e-15]))
    return min(1.0, max(0.0, p))


def _exact_sign_test_two_sided(nonzero):
    arr = np.asarray(nonzero, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_eff = int(arr.size)
    if n_eff <= 0:
        return {
            "test": "sign_test_exact_two_sided",
            "p_value": 1.0,
            "n_nonzero": 0,
            "n_positive": 0,
            "n_negative": 0,
            "p_min_two_sided_given_n": 1.0,
        }

    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    if binomtest is not None:
        try:
            p_val = float(binomtest(k=n_pos, n=n_eff, p=0.5, alternative="two-sided").pvalue)
        except Exception:
            p_val = _manual_sign_test_two_sided(n_positive=n_pos, n_total=n_eff)
    else:
        p_val = _manual_sign_test_two_sided(n_positive=n_pos, n_total=n_eff)

    p_min = float(min(1.0, 2.0 * (0.5**n_eff)))
    return {
        "test": "sign_test_exact_two_sided",
        "p_value": p_val,
        "n_nonzero": n_eff,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "p_min_two_sided_given_n": p_min,
    }


def _wilcoxon_two_sided(nonzero):
    arr = np.asarray(nonzero, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2 or wilcoxon is None:
        return {"test": "wilcoxon_two_sided", "p_value": float("nan")}
    try:
        _, p_val = wilcoxon(arr, alternative="two-sided", zero_method="wilcox")
        return {"test": "wilcoxon_two_sided", "p_value": float(p_val)}
    except Exception:
        return {"test": "wilcoxon_two_sided", "p_value": float("nan")}


def _bootstrap_center_interval(values, center="median", n_boot=2000, random_seed=2026):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    center_key = str(center).strip().lower()
    if center_key not in ("median", "mean"):
        center_key = "median"
    center_val = float(np.median(arr) if center_key == "median" else np.mean(arr))
    if arr.size == 1:
        return center_val, center_val, center_val

    n_boot = max(200, int(n_boot))
    rng = np.random.default_rng(int(random_seed))
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    sampled = arr[idx]
    if center_key == "median":
        boot_vals = np.median(sampled, axis=1)
    else:
        boot_vals = np.mean(sampled, axis=1)
    lo = float(np.percentile(boot_vals, 2.5))
    hi = float(np.percentile(boot_vals, 97.5))
    return center_val, lo, hi


def _pair_delta_stats(delta_vals):
    arr = np.asarray(delta_vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    n_pairs = int(arr.size)
    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    n_tie = int(np.sum(arr == 0.0))
    nonzero = arr[np.abs(arr) > 0.0]

    sign_info = _exact_sign_test_two_sided(nonzero)
    wilcoxon_info = _wilcoxon_two_sided(nonzero)
    center_median, ci_low, ci_high = _bootstrap_center_interval(
        arr, center="median", n_boot=3000, random_seed=2026
    )

    return {
        "n_pairs": n_pairs,
        "n_pairs_right_better": n_pos,
        "n_pairs_left_better": n_neg,
        "n_pairs_tie": n_tie,
        "fraction_right_better": float(n_pos / n_pairs) if n_pairs > 0 else float("nan"),
        "delta_effect_median_pairs": float(np.median(arr)),
        "delta_effect_mean_pairs": float(np.mean(arr)),
        "delta_effect_std_pairs": float(np.std(arr, ddof=0)),
        "delta_ci_low_95": float(ci_low),
        "delta_ci_high_95": float(ci_high),
        "delta_sign_test": str(sign_info["test"]),
        "delta_sign_p_value": float(sign_info["p_value"]),
        "delta_sign_n_nonzero": int(sign_info["n_nonzero"]),
        "delta_sign_n_positive": int(sign_info["n_positive"]),
        "delta_sign_n_negative": int(sign_info["n_negative"]),
        "p_min_two_sided_given_n": float(sign_info["p_min_two_sided_given_n"]),
        "delta_wilcoxon_test": str(wilcoxon_info["test"]),
        "delta_wilcoxon_p_value": float(wilcoxon_info["p_value"]),
        "delta_test": str(sign_info["test"]),
        "delta_p_value": float(sign_info["p_value"]),
        "delta_n_test": int(n_pairs),
        "delta_n_nonzero": int(sign_info["n_nonzero"]),
    }


def _build_metric_delta_summary(run_level_merged_df, across_merged_df, left_tag, right_tag):
    if run_level_merged_df is None or run_level_merged_df.empty:
        return pd.DataFrame()

    across_lookup = {}
    if across_merged_df is not None and not across_merged_df.empty:
        for _, row in across_merged_df.iterrows():
            k = (_normalize_split(row.get("split")), str(row.get("metric", "")))
            across_lookup[k] = row

    rows = []
    for (split, metric), g in run_level_merged_df.groupby(["split", "metric"], dropna=False):
        delta = pd.to_numeric(g["delta_effect"], errors="coerce").to_numpy(dtype=np.float64)
        delta = delta[np.isfinite(delta)]
        if delta.size == 0:
            continue

        stats = _pair_delta_stats(delta)
        if stats is None:
            continue

        row = {
            "split": str(split),
            "metric": str(metric),
            **stats,
        }

        across_key = (str(split), str(metric))
        across_row = across_lookup.get(across_key)
        if across_row is not None:
            row[f"across_run_center_{left_tag}"] = float(
                pd.to_numeric(across_row.get(f"across_run_center_{left_tag}"), errors="coerce")
            )
            row[f"across_run_center_{right_tag}"] = float(
                pd.to_numeric(across_row.get(f"across_run_center_{right_tag}"), errors="coerce")
            )
            row["delta_across_run_center"] = float(
                pd.to_numeric(across_row.get("delta_across_run_center"), errors="coerce")
            )
            row[f"ci_low_{left_tag}"] = float(pd.to_numeric(across_row.get(f"ci_low_{left_tag}"), errors="coerce"))
            row[f"ci_high_{left_tag}"] = float(
                pd.to_numeric(across_row.get(f"ci_high_{left_tag}"), errors="coerce")
            )
            row[f"ci_low_{right_tag}"] = float(
                pd.to_numeric(across_row.get(f"ci_low_{right_tag}"), errors="coerce")
            )
            row[f"ci_high_{right_tag}"] = float(
                pd.to_numeric(across_row.get(f"ci_high_{right_tag}"), errors="coerce")
            )
        else:
            row[f"across_run_center_{left_tag}"] = float("nan")
            row[f"across_run_center_{right_tag}"] = float("nan")
            row["delta_across_run_center"] = float("nan")
            row[f"ci_low_{left_tag}"] = float("nan")
            row[f"ci_high_{left_tag}"] = float("nan")
            row[f"ci_low_{right_tag}"] = float("nan")
            row[f"ci_high_{right_tag}"] = float("nan")

        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    out["delta_sign_q_value"] = _benjamini_hochberg_qvalues(out["delta_sign_p_value"])
    out["delta_wilcoxon_q_value"] = _benjamini_hochberg_qvalues(out["delta_wilcoxon_p_value"])
    out["delta_q_value"] = out["delta_sign_q_value"]
    out = _apply_method_metric_order(out, split_col="split", metric_col="metric")
    return out


def _build_across_lookup_from_table(table_df, split_col="split", metric_col="metric"):
    out = {}
    if table_df is None or table_df.empty:
        return out
    for _, row in table_df.iterrows():
        out[(str(row.get(split_col)), str(row.get(metric_col)))] = row
    return out


def _build_pair_detail_from_regular(run_level_merged_df, left_tag, right_tag, run_effect="median", split=None):
    if run_level_merged_df is None or run_level_merged_df.empty:
        return pd.DataFrame(
            columns=["split", "metric", "pair_key", "left_value", "right_value", "delta_effect", "source"]
        )
    effect_key = "effect_median" if str(run_effect).strip().lower() == "median" else "effect_mean"
    left_col = f"{effect_key}_{left_tag}"
    right_col = f"{effect_key}_{right_tag}"
    if left_col not in run_level_merged_df.columns or right_col not in run_level_merged_df.columns:
        return pd.DataFrame(
            columns=["split", "metric", "pair_key", "left_value", "right_value", "delta_effect", "source"]
        )
    out = run_level_merged_df.copy()
    out["left_value"] = pd.to_numeric(out[left_col], errors="coerce")
    out["right_value"] = pd.to_numeric(out[right_col], errors="coerce")
    out["delta_effect"] = pd.to_numeric(out["delta_effect"], errors="coerce")
    out = out[["split", "metric", "pair_key", "left_value", "right_value", "delta_effect"]].copy()
    out["source"] = "run_level_signed_relative"
    if split is not None:
        split_key = _normalize_split(split)
        out = out[out["split"].astype(str).str.lower() == split_key].copy()
    out = out[np.isfinite(out["left_value"]) & np.isfinite(out["right_value"]) & np.isfinite(out["delta_effect"])].copy()
    return out.reset_index(drop=True)


def _run_identity_from_run_level(run_level_df, split):
    if run_level_df is None or run_level_df.empty:
        return pd.DataFrame(columns=["run_id", "run_dir", "split", "pair_key"])
    out = run_level_df.copy()
    out["split"] = out["split"].map(_normalize_split)
    out = out[out["split"].astype(str) == _normalize_split(split)].copy()
    if out.empty:
        return pd.DataFrame(columns=["run_id", "run_dir", "split", "pair_key"])
    out["pair_key"] = out.apply(_pair_key_from_row, axis=1).astype(str)
    out["pair_key"] = out["pair_key"].str.strip()
    out = out[out["pair_key"] != ""].copy()
    out = out[["run_id", "run_dir", "split", "pair_key"]].drop_duplicates(
        subset=["run_id", "run_dir", "split", "pair_key"], keep="first"
    )
    return out.reset_index(drop=True)


def _normalize_key_for_match(txt):
    return "".join(ch for ch in str(txt).lower() if ch.isalnum())


def _resolve_cpu_gpu_benchmark_summary_paths(summary_csv_paths=None, summary_dirs=None):
    raw_paths = []
    for raw in (summary_csv_paths or []):
        txt = str(raw).strip()
        if txt:
            raw_paths.append(Path(txt).expanduser())
    for raw in (summary_dirs or []):
        txt = str(raw).strip()
        if txt:
            raw_paths.append(Path(txt).expanduser() / "cpu_gpu_benchmark_summary.csv")

    resolved = []
    seen = set()
    for p in raw_paths:
        p2 = p
        if p2.is_dir():
            p2 = p2 / "cpu_gpu_benchmark_summary.csv"
        key = str(p2).replace("\\", "/").lower()
        if key in seen:
            continue
        seen.add(key)
        resolved.append(p2.resolve())
    return resolved


def _normalize_cpu_gpu_dataset_tokens(values):
    out = []
    seen = set()
    for raw in (values or []):
        token = str(raw).strip().lower()
        if not token or token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def _peek_cpu_gpu_summary_dataset_keys(csv_path):
    path = Path(csv_path).expanduser().resolve()
    try:
        ds_col = pd.read_csv(path, usecols=["dataset"])["dataset"]
        row_count = int(ds_col.shape[0])
    except Exception:
        try:
            tmp_df = pd.read_csv(path)
        except Exception:
            return set(), 0
        if "dataset" not in tmp_df.columns:
            return set(), int(tmp_df.shape[0])
        ds_col = tmp_df["dataset"]
        row_count = int(tmp_df.shape[0])

    ds_keys = {
        str(v).strip().lower()
        for v in ds_col.astype(str).tolist()
        if str(v).strip()
    }
    return ds_keys, row_count


def _find_supplemental_cpu_gpu_summary_paths(existing_paths, scan_anchor_dirs, missing_datasets):
    missing = set(_normalize_cpu_gpu_dataset_tokens(missing_datasets))
    if not missing:
        return []

    seen_paths = {str(Path(p).expanduser().resolve()).replace("\\", "/").lower() for p in (existing_paths or [])}
    candidate_entries = []
    for raw_anchor in (scan_anchor_dirs or []):
        txt = str(raw_anchor).strip()
        if not txt:
            continue
        anchor_path = Path(txt).expanduser()
        if anchor_path.is_file():
            anchor_path = anchor_path.parent
        if not anchor_path.exists():
            continue
        parent_dir = anchor_path.parent if anchor_path.name else anchor_path
        if not parent_dir.is_dir():
            continue

        for sib in sorted(parent_dir.iterdir(), key=lambda p: p.name.lower()):
            if not sib.is_dir():
                continue
            candidate_csv = sib / "cpu_gpu_benchmark_summary.csv"
            if not candidate_csv.is_file():
                continue
            candidate_resolved = candidate_csv.resolve()
            key = str(candidate_resolved).replace("\\", "/").lower()
            if key in seen_paths:
                continue

            ds_keys, row_count = _peek_cpu_gpu_summary_dataset_keys(candidate_resolved)
            overlap = missing.intersection(ds_keys)
            if not overlap:
                continue
            try:
                mtime = float(candidate_resolved.stat().st_mtime)
            except Exception:
                mtime = 0.0
            candidate_entries.append((candidate_resolved, sorted(overlap), int(row_count), float(mtime)))
            seen_paths.add(key)

    if not candidate_entries:
        return []

    candidate_entries.sort(
        key=lambda item: (-len(item[1]), -item[2], -item[3], str(item[0]).lower()),
    )
    selected = []
    covered = set()
    for path_obj, overlap_list, _, _ in candidate_entries:
        selected.append(path_obj)
        covered.update(overlap_list)
        if missing.issubset(covered):
            break
    return selected


def _fill_missing_time_from_fps(df, fps_col, time_col):
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df.copy()
    out = df.copy()
    fps_vals = pd.to_numeric(out.get(fps_col), errors="coerce").to_numpy(dtype=np.float64)
    time_vals = pd.to_numeric(out.get(time_col), errors="coerce").to_numpy(dtype=np.float64)
    need_fill = (~np.isfinite(time_vals)) & np.isfinite(fps_vals) & (fps_vals > 0.0)
    if np.any(need_fill):
        time_vals[need_fill] = 1000.0 / fps_vals[need_fill]
        out[time_col] = time_vals
    return out


def _load_cpu_gpu_benchmark_summary_table(csv_paths, strict=False):
    if not csv_paths:
        return pd.DataFrame(columns=list(CPU_GPU_BENCHMARK_REQUIRED_COLUMNS))

    frames = []
    for src_idx, raw_path in enumerate(csv_paths):
        csv_path = Path(raw_path).expanduser().resolve()
        if not csv_path.is_file():
            msg = f"Missing CPU/GPU benchmark summary CSV: {csv_path}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            msg = f"Failed to read CPU/GPU benchmark summary CSV: {csv_path} ({exc})"
            if strict:
                raise RuntimeError(msg) from exc
            warnings.warn(msg, RuntimeWarning)
            continue
        if df is None or df.empty:
            warnings.warn(f"Skipping empty CPU/GPU benchmark summary CSV: {csv_path}", RuntimeWarning)
            continue
        missing = [c for c in CPU_GPU_BENCHMARK_REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            msg = f"CPU/GPU benchmark summary CSV missing columns {missing}: {csv_path}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        frame = df.copy()
        frame["dataset"] = frame["dataset"].astype(str).str.strip().str.lower()
        frame["model"] = frame["model"].astype(str).str.strip().str.lower()
        frame["split_tag"] = frame["split_tag"].astype(str).str.strip()
        frame["cpu_inference_fps"] = pd.to_numeric(frame["cpu_inference_fps"], errors="coerce")
        frame["gpu_inference_fps"] = pd.to_numeric(frame["gpu_inference_fps"], errors="coerce")
        frame["cpu_inference_time_ms"] = pd.to_numeric(frame["cpu_inference_time_ms"], errors="coerce")
        frame["gpu_inference_time_ms"] = pd.to_numeric(frame["gpu_inference_time_ms"], errors="coerce")
        if "num_timed_samples" in frame.columns:
            frame["num_timed_samples"] = pd.to_numeric(frame["num_timed_samples"], errors="coerce")
        else:
            frame["num_timed_samples"] = np.nan
        frame["_source_csv"] = str(csv_path)
        frame["_source_rank"] = int(src_idx)
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=list(CPU_GPU_BENCHMARK_REQUIRED_COLUMNS))

    out = pd.concat(frames, axis=0, ignore_index=True)
    out = _fill_missing_time_from_fps(out, fps_col="cpu_inference_fps", time_col="cpu_inference_time_ms")
    out = _fill_missing_time_from_fps(out, fps_col="gpu_inference_fps", time_col="gpu_inference_time_ms")

    cpu_fps_ok = np.isfinite(pd.to_numeric(out["cpu_inference_fps"], errors="coerce").to_numpy(dtype=np.float64))
    gpu_fps_ok = np.isfinite(pd.to_numeric(out["gpu_inference_fps"], errors="coerce").to_numpy(dtype=np.float64))
    cpu_ms_ok = np.isfinite(pd.to_numeric(out["cpu_inference_time_ms"], errors="coerce").to_numpy(dtype=np.float64))
    gpu_ms_ok = np.isfinite(pd.to_numeric(out["gpu_inference_time_ms"], errors="coerce").to_numpy(dtype=np.float64))
    sample_vals = pd.to_numeric(out["num_timed_samples"], errors="coerce").to_numpy(dtype=np.float64)
    sample_vals = np.where(np.isfinite(sample_vals), sample_vals, -1.0)

    out["_row_score"] = (
        cpu_fps_ok.astype(np.int32)
        + gpu_fps_ok.astype(np.int32)
        + cpu_ms_ok.astype(np.int32)
        + gpu_ms_ok.astype(np.int32)
    )
    out["_sample_rank"] = sample_vals

    out = out.sort_values(
        ["dataset", "split_tag", "model", "_row_score", "_sample_rank", "_source_rank"],
        ascending=[True, True, True, False, False, True],
        kind="mergesort",
    )
    dup_mask = out.duplicated(subset=["dataset", "split_tag", "model"], keep="first")
    dup_count = int(dup_mask.sum())
    if dup_count > 0:
        warnings.warn(
            f"Dropping {dup_count} duplicate CPU/GPU benchmark rows by dataset+split_tag+model.",
            RuntimeWarning,
        )
    out = out[~dup_mask].copy()

    keep_cols = list(CPU_GPU_BENCHMARK_REQUIRED_COLUMNS) + ["num_timed_samples", "_source_csv"]
    for col in keep_cols:
        if col not in out.columns:
            out[col] = np.nan
    return out[keep_cols].reset_index(drop=True)


def _build_cpu_gpu_benchmark_long_rows(summary_df, value_key):
    if summary_df is None or summary_df.empty:
        return pd.DataFrame(columns=["dataset", "split_tag", "model", "device", "value"])
    vk = str(value_key).strip()
    if not vk:
        raise ValueError("value_key must be non-empty.")

    rows = []
    for _, row in summary_df.iterrows():
        dataset = str(row.get("dataset", "")).strip().lower()
        model = str(row.get("model", "")).strip().lower()
        split_tag = str(row.get("split_tag", "")).strip()
        gpu_val = pd.to_numeric(row.get(f"gpu_{vk}"), errors="coerce")
        cpu_val = pd.to_numeric(row.get(f"cpu_{vk}"), errors="coerce")
        if pd.notna(gpu_val) and math.isfinite(float(gpu_val)):
            rows.append(
                {
                    "dataset": dataset,
                    "split_tag": split_tag,
                    "model": model,
                    "device": "gpu",
                    "value": float(gpu_val),
                }
            )
        if pd.notna(cpu_val) and math.isfinite(float(cpu_val)):
            rows.append(
                {
                    "dataset": dataset,
                    "split_tag": split_tag,
                    "model": model,
                    "device": "cpu",
                    "value": float(cpu_val),
                }
            )
    return pd.DataFrame(rows)


def _plot_grouped_cpu_gpu_benchmark_boxplots(
    long_df,
    out_path,
    dataset_order=None,
    model_order=None,
    title=r"Cross-Run $\mathrm{FPS}_{\mathrm{inf}}$ by Hardware",
    x_label=r"Run-level $\mathrm{FPS}_{\mathrm{inf}}$",
    value_col="value",
    x_log=False,
    dpi=300,
):
    if long_df is None or long_df.empty:
        warnings.warn("No rows available for grouped CPU/GPU benchmark plot.", RuntimeWarning)
        return None

    plot_df = long_df.copy()
    plot_df["dataset"] = plot_df["dataset"].astype(str).str.strip().str.lower()
    plot_df["model"] = plot_df["model"].astype(str).str.strip().str.lower()
    plot_df["device"] = plot_df["device"].astype(str).str.strip().str.lower()
    plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
    plot_df = plot_df[
        plot_df["device"].isin({"gpu", "cpu"}) & np.isfinite(plot_df[value_col].to_numpy(dtype=np.float64))
    ].copy()
    if plot_df.empty:
        warnings.warn("No finite rows remain for grouped CPU/GPU benchmark plot.", RuntimeWarning)
        return None
    if bool(x_log):
        positive_mask = plot_df[value_col].to_numpy(dtype=np.float64) > 0.0
        dropped_nonpositive = int((~positive_mask).sum())
        if dropped_nonpositive > 0:
            warnings.warn(
                f"Dropping {dropped_nonpositive} non-positive row(s) for log-scaled grouped CPU/GPU benchmark plot.",
                RuntimeWarning,
            )
        plot_df = plot_df[positive_mask].copy()
        if plot_df.empty:
            warnings.warn(
                "No positive values remain for log-scaled grouped CPU/GPU benchmark plot.",
                RuntimeWarning,
            )
            return None

    requested_models = [str(m).strip().lower() for m in (model_order or []) if str(m).strip()]
    if not requested_models:
        requested_models = sorted(set(plot_df["model"].tolist()))
    requested_datasets = [str(d).strip().lower() for d in (dataset_order or []) if str(d).strip()]
    if not requested_datasets:
        requested_datasets = sorted(set(plot_df["dataset"].tolist()))

    group_defs = []
    for ds in requested_datasets:
        for model in requested_models:
            sub = plot_df[(plot_df["dataset"] == ds) & (plot_df["model"] == model)].copy()
            if sub.empty:
                continue
            label = f"{_display_dataset_name(ds)} + {_canonical_display_label(model)}"
            group_defs.append((label, ds, model))
    if not group_defs:
        for (ds, model), _ in plot_df.groupby(["dataset", "model"], dropna=False):
            label = f"{_display_dataset_name(ds)} + {_canonical_display_label(model)}"
            group_defs.append((label, ds, model))
    if not group_defs:
        warnings.warn("Unable to assemble dataset+model groups for CPU/GPU benchmark plot.", RuntimeWarning)
        return None

    device_order = ["gpu", "cpu"]
    device_colors = {
        "gpu": "#E45756",
        "cpu": "#4C78A8",
    }

    n_groups = len(group_defs)
    y_base = np.arange(n_groups, dtype=np.float64)
    offsets = np.linspace(-0.18, 0.18, num=len(device_order), dtype=np.float64)
    box_width = 0.28
    rng = np.random.default_rng(2026)

    fig_w = 12.0
    fig_h = max(4.8, 0.96 * n_groups + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    all_vals = []
    for gi, (_, ds, model) in enumerate(group_defs):
        for di, dev in enumerate(device_order):
            vals = pd.to_numeric(
                plot_df[
                    (plot_df["dataset"] == ds) & (plot_df["model"] == model) & (plot_df["device"] == dev)
                ][value_col],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            y_pos = float(y_base[gi] + offsets[di])
            color = device_colors.get(dev, "#4C78A8")
            bp = ax.boxplot(
                [vals],
                positions=[y_pos],
                vert=False,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for box in bp.get("boxes", []):
                box.set(facecolor=color, alpha=0.30, edgecolor=color, linewidth=1.2)
            for whisker in bp.get("whiskers", []):
                whisker.set(color=color, linewidth=1.0)
            for cap in bp.get("caps", []):
                cap.set(color=color, linewidth=1.0)
            for med in bp.get("medians", []):
                med.set(color=color, linewidth=1.4)

            jitter = rng.uniform(-0.34 * box_width, 0.34 * box_width, size=vals.size)
            ax.scatter(
                vals,
                np.full(vals.size, y_pos, dtype=np.float64) + jitter,
                color=color,
                edgecolors="white",
                linewidths=0.25,
                s=34,
                alpha=0.80,
                zorder=3,
            )
            all_vals.extend(vals.tolist())

    all_vals = np.asarray([v for v in all_vals if math.isfinite(v)], dtype=np.float64)
    if all_vals.size == 0:
        plt.close(fig)
        warnings.warn("No finite values were plotted for grouped CPU/GPU benchmark plot.", RuntimeWarning)
        return None

    x_min = float(np.min(all_vals))
    x_max = float(np.max(all_vals))
    if bool(x_log):
        log_min = float(np.log10(x_min))
        log_max = float(np.log10(x_max))
        log_span = max(log_max - log_min, 1e-6)
        log_pad = max(0.06 * log_span, 0.04)
        x_left = float(10.0 ** (log_min - log_pad))
        x_right = float(10.0 ** (log_max + log_pad))
        if (
            not math.isfinite(x_left)
            or not math.isfinite(x_right)
            or x_left <= 0.0
            or x_right <= x_left
        ):
            x_left = max(x_min / 1.25, 1e-6)
            x_right = max(x_max * 1.25, x_left * 1.1)
        ax.set_xscale("log")
    else:
        pad = max(0.08 * (x_max - x_min + 1e-9), 0.05)
        x_left = 0.0 if x_min >= 0.0 else x_min - pad
        x_right = x_max + pad
        if not math.isfinite(x_right) or x_right <= x_left:
            x_right = x_left + 1.0

    ax.set_yticks(y_base)
    ax.set_yticklabels([g[0] for g in group_defs])
    ax.invert_yaxis()
    ax.set_xlim(x_left, x_right)
    if not bool(x_log) and x_left <= 0.0 <= x_right:
        ticks = [float(t) for t in ax.get_xticks() if math.isfinite(float(t)) and x_left <= float(t) <= x_right]
        if not any(abs(t) < 1e-12 for t in ticks):
            ticks.append(0.0)
        ax.set_xticks(sorted(set(ticks)))
        ax.set_xlim(x_left, x_right)
    ax.set_xlabel(str(x_label), fontsize=CPU_GPU_BENCHMARK_AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Dataset + Model", fontsize=CPU_GPU_BENCHMARK_AXIS_LABEL_FONTSIZE)
    ax.set_title(str(title), fontsize=CPU_GPU_BENCHMARK_TITLE_FONTSIZE, fontweight="bold")
    if (not bool(x_log)) and x_left <= 0.0 <= x_right:
        ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax.grid(True, axis="x", alpha=0.26)
    # Draw horizontal separators between dataset+model rows so both device
    # boxplots (GPU+CPU) sit within the same band.
    y_boundaries = np.arange(-0.5, float(n_groups) + 0.5, 1.0, dtype=np.float64)
    ax.set_yticks(y_boundaries, minor=True)
    ax.grid(True, axis="y", which="minor", alpha=0.55, linewidth=0.8, color="#D3D3D3")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=CPU_GPU_BENCHMARK_TICK_FONTSIZE)

    legend_handles = []
    for dev in device_order:
        color = device_colors.get(dev, "#4C78A8")
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="None",
                markersize=CPU_GPU_BENCHMARK_LEGEND_MARKER_SIZE,
                markerfacecolor=color,
                markeredgecolor=color,
                alpha=0.65,
                label=dev.upper(),
            )
        )
    ax.legend(handles=legend_handles, loc="best", frameon=True, fontsize=CPU_GPU_BENCHMARK_LEGEND_FONTSIZE)

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _emit_cpu_gpu_benchmark_boxplot_suite(
    summary_csv_paths,
    summary_dirs,
    out_dir,
    dataset_order=None,
    model_order=None,
    dpi=300,
    strict=False,
):
    resolved_paths = _resolve_cpu_gpu_benchmark_summary_paths(
        summary_csv_paths=summary_csv_paths,
        summary_dirs=summary_dirs,
    )
    if not resolved_paths:
        return {}

    summary_df = _load_cpu_gpu_benchmark_summary_table(resolved_paths, strict=bool(strict))
    if summary_df is None or summary_df.empty:
        warnings.warn("No usable rows found in CPU/GPU benchmark summary inputs.", RuntimeWarning)
        return {}

    requested_ds = _normalize_cpu_gpu_dataset_tokens(dataset_order or CPU_GPU_BENCHMARK_DEFAULT_DATASET_ORDER)
    if requested_ds:
        present_ds = {
            str(v).strip().lower()
            for v in summary_df.get("dataset", pd.Series(dtype=str)).astype(str).tolist()
            if str(v).strip()
        }
        missing_ds = [ds for ds in requested_ds if ds not in present_ds]
        if missing_ds:
            scan_anchors = list(summary_dirs or []) + list(summary_csv_paths or [])
            supplemental_paths = _find_supplemental_cpu_gpu_summary_paths(
                existing_paths=resolved_paths,
                scan_anchor_dirs=scan_anchors,
                missing_datasets=missing_ds,
            )
            if supplemental_paths:
                resolved_paths = list(resolved_paths) + list(supplemental_paths)
                warnings.warn(
                    "CPU/GPU benchmark inputs were missing requested dataset(s) "
                    f"{missing_ds}; auto-supplementing from sibling benchmark CSV(s): "
                    + ", ".join(str(p) for p in supplemental_paths),
                    RuntimeWarning,
                )
                summary_df = _load_cpu_gpu_benchmark_summary_table(resolved_paths, strict=bool(strict))
                if summary_df is None or summary_df.empty:
                    warnings.warn("No usable rows found after CPU/GPU benchmark auto-supplement.", RuntimeWarning)
                    return {}
                present_ds = {
                    str(v).strip().lower()
                    for v in summary_df.get("dataset", pd.Series(dtype=str)).astype(str).tolist()
                    if str(v).strip()
                }
                missing_ds = [ds for ds in requested_ds if ds not in present_ds]
            if missing_ds:
                warnings.warn(
                    "CPU/GPU benchmark inputs do not include requested dataset(s): "
                    f"{missing_ds}. Available datasets: {sorted(present_ds)}",
                    RuntimeWarning,
                )

    out_root = Path(out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    merged_summary_csv = out_root / "cpu_gpu_benchmark_summary_merged_for_plots.csv"
    summary_df.to_csv(merged_summary_csv, index=False)

    long_fps_df = _build_cpu_gpu_benchmark_long_rows(summary_df, value_key="inference_fps")
    long_ms_df = _build_cpu_gpu_benchmark_long_rows(summary_df, value_key="inference_time_ms")

    long_fps_csv = out_root / "cpu_gpu_benchmark_plot_rows_inference_fps.csv"
    long_ms_csv = out_root / "cpu_gpu_benchmark_plot_rows_inference_time_ms.csv"
    long_fps_df.to_csv(long_fps_csv, index=False)
    long_ms_df.to_csv(long_ms_csv, index=False)

    ds_order = list(dataset_order or CPU_GPU_BENCHMARK_DEFAULT_DATASET_ORDER)
    mdl_order = list(model_order or CPU_GPU_BENCHMARK_DEFAULT_MODEL_ORDER)

    fps_plot_path = _plot_grouped_cpu_gpu_benchmark_boxplots(
        long_df=long_fps_df,
        out_path=out_root / "cpu_gpu_inference_fps_grouped_boxplots.png",
        dataset_order=ds_order,
        model_order=mdl_order,
        title=f"Cross-Run {_metric_symbol_label('InferenceFPS')} by Hardware",
        x_label=f"Run-level {_metric_symbol_label('InferenceFPS')} (higher is better)",
        value_col="value",
        dpi=int(dpi),
    )
    ms_plot_path = _plot_grouped_cpu_gpu_benchmark_boxplots(
        long_df=long_ms_df,
        out_path=out_root / "cpu_gpu_inference_time_ms_grouped_boxplots.png",
        dataset_order=ds_order,
        model_order=mdl_order,
        title="Cross-Run Inference Time by Hardware",
        x_label="Inference time per run (ms/frame, lower is better)",
        value_col="value",
        dpi=int(dpi),
    )

    return {
        "input_csv_paths": [str(p) for p in resolved_paths],
        "merged_summary_csv": str(merged_summary_csv),
        "fps_rows_csv": str(long_fps_csv),
        "ms_rows_csv": str(long_ms_csv),
        "fps_plot": str(fps_plot_path) if fps_plot_path is not None else "",
        "ms_plot": str(ms_plot_path) if ms_plot_path is not None else "",
    }


def _resolve_metric_column_from_row(metric_name, columns):
    cols = [str(c) for c in columns]
    lower_map = {c.lower(): c for c in cols}
    target = str(metric_name).strip()
    target_low = target.lower()
    if target_low in lower_map:
        return lower_map[target_low]

    alias_list = SUPPLEMENTAL_METRIC_ALIASES.get(target, ())
    for alias in alias_list:
        alias_low = str(alias).strip().lower()
        if alias_low in lower_map:
            return lower_map[alias_low]

    norm_map = {_normalize_key_for_match(c): c for c in cols}
    target_norm = _normalize_key_for_match(target)
    if target_norm in norm_map:
        return norm_map[target_norm]
    for alias in alias_list:
        alias_norm = _normalize_key_for_match(alias)
        if alias_norm in norm_map:
            return norm_map[alias_norm]
    return None


def _load_single_test_metrics_row(run_dir, split):
    csv_path = Path(run_dir).expanduser().resolve() / str(split).strip().lower() / "test_metrics.csv"
    if not csv_path.is_file():
        return None, csv_path
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None, csv_path
    if df.empty:
        return None, csv_path
    return df.iloc[0].to_dict(), csv_path


def _load_supplemental_run_metrics(identity_df, split, metrics, strict=False):
    rows = []
    for _, run_row in identity_df.iterrows():
        run_id = str(run_row.get("run_id", ""))
        run_dir = str(run_row.get("run_dir", ""))
        pair_key = str(run_row.get("pair_key", ""))
        row_dict, csv_path = _load_single_test_metrics_row(run_dir=run_dir, split=split)
        if row_dict is None:
            msg = f"Missing/invalid test_metrics.csv for supplemental metrics: {csv_path}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        available_cols = list(row_dict.keys())
        for metric in metrics:
            metric_txt = str(metric).strip()
            if not metric_txt:
                continue
            resolved_col = _resolve_metric_column_from_row(metric_txt, available_cols)
            if resolved_col is None:
                continue
            raw_val = pd.to_numeric(row_dict.get(resolved_col), errors="coerce")
            raw_val = float(raw_val) if pd.notna(raw_val) and math.isfinite(float(raw_val)) else float("nan")
            if not math.isfinite(raw_val):
                continue
            sign = _direction_sign(metric_txt)
            adj_val = float(sign * raw_val)
            rows.append(
                {
                    "run_id": run_id,
                    "run_dir": run_dir,
                    "split": _normalize_split(split),
                    "pair_key": pair_key,
                    "metric": metric_txt,
                    "resolved_metric_column": str(resolved_col),
                    "raw_value": raw_val,
                    "adj_value": adj_val,
                    "metric_direction": _metric_direction(metric_txt),
                    "csv_path": str(csv_path),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "run_id",
                "run_dir",
                "split",
                "pair_key",
                "metric",
                "resolved_metric_column",
                "raw_value",
                "adj_value",
                "metric_direction",
                "csv_path",
            ]
        )
    return pd.DataFrame(rows)


def _merge_supplemental_pair_metrics(left_identity_df, right_identity_df, split, metrics, strict=False):
    left_df = _load_supplemental_run_metrics(
        identity_df=left_identity_df,
        split=split,
        metrics=metrics,
        strict=strict,
    ).copy()
    right_df = _load_supplemental_run_metrics(
        identity_df=right_identity_df,
        split=split,
        metrics=metrics,
        strict=strict,
    ).copy()

    if left_df.empty or right_df.empty:
        empty = pd.DataFrame(
            columns=[
                "split",
                "metric",
                "pair_key",
                "left_value",
                "right_value",
                "delta_effect",
                "left_raw_value",
                "right_raw_value",
                "source",
            ]
        )
        centers = {}
        raw_centers = {"left": {}, "right": {}}
        return empty, centers, raw_centers

    left_df = left_df.rename(
        columns={
            "adj_value": "left_value",
            "raw_value": "left_raw_value",
        }
    )
    right_df = right_df.rename(
        columns={
            "adj_value": "right_value",
            "raw_value": "right_raw_value",
        }
    )
    keep_left = ["split", "metric", "pair_key", "left_value", "left_raw_value"]
    keep_right = ["split", "metric", "pair_key", "right_value", "right_raw_value"]
    merged = left_df[keep_left].merge(
        right_df[keep_right],
        on=["split", "metric", "pair_key"],
        how="inner",
    )
    if merged.empty:
        empty = pd.DataFrame(
            columns=[
                "split",
                "metric",
                "pair_key",
                "left_value",
                "right_value",
                "delta_effect",
                "left_raw_value",
                "right_raw_value",
                "source",
            ]
        )
        centers = {}
        raw_centers = {"left": {}, "right": {}}
        return empty, centers, raw_centers

    merged["left_value"] = pd.to_numeric(merged["left_value"], errors="coerce")
    merged["right_value"] = pd.to_numeric(merged["right_value"], errors="coerce")
    merged["left_raw_value"] = pd.to_numeric(merged["left_raw_value"], errors="coerce")
    merged["right_raw_value"] = pd.to_numeric(merged["right_raw_value"], errors="coerce")
    merged["delta_effect"] = merged["right_value"] - merged["left_value"]
    merged = merged[
        np.isfinite(merged["left_value"])
        & np.isfinite(merged["right_value"])
        & np.isfinite(merged["delta_effect"])
    ].copy()
    merged["source"] = "supplemental_test_metrics_direction_adjusted"
    merged = merged.reset_index(drop=True)

    center_lookup = {}
    raw_centers = {"left": {}, "right": {}}
    for (split_key, metric_key), g in merged.groupby(["split", "metric"], dropna=False):
        lv = pd.to_numeric(g["left_value"], errors="coerce").to_numpy(dtype=np.float64)
        rv = pd.to_numeric(g["right_value"], errors="coerce").to_numpy(dtype=np.float64)
        lv = lv[np.isfinite(lv)]
        rv = rv[np.isfinite(rv)]
        if lv.size == 0 or rv.size == 0:
            continue
        left_center, left_ci_low, left_ci_high = _bootstrap_center_interval(
            lv, center="median", n_boot=3000, random_seed=2026
        )
        right_center, right_ci_low, right_ci_high = _bootstrap_center_interval(
            rv, center="median", n_boot=3000, random_seed=2026
        )
        center_lookup[(str(split_key), str(metric_key))] = {
            "left_center": float(left_center),
            "right_center": float(right_center),
            "delta_center": float(right_center - left_center),
            "left_ci_low": float(left_ci_low),
            "left_ci_high": float(left_ci_high),
            "right_ci_low": float(right_ci_low),
            "right_ci_high": float(right_ci_high),
        }

        lraw = pd.to_numeric(g["left_raw_value"], errors="coerce").to_numpy(dtype=np.float64)
        rraw = pd.to_numeric(g["right_raw_value"], errors="coerce").to_numpy(dtype=np.float64)
        lraw = lraw[np.isfinite(lraw)]
        rraw = rraw[np.isfinite(rraw)]
        if lraw.size > 0:
            raw_centers["left"][(str(split_key), str(metric_key))] = float(np.median(lraw))
        if rraw.size > 0:
            raw_centers["right"][(str(split_key), str(metric_key))] = float(np.median(rraw))

    return merged, center_lookup, raw_centers


def _concat_pair_detail_prefer_regular(regular_pair_detail_df, supplemental_pair_detail_df):
    if regular_pair_detail_df is None or regular_pair_detail_df.empty:
        base = pd.DataFrame(
            columns=[
                "split",
                "metric",
                "pair_key",
                "left_value",
                "right_value",
                "delta_effect",
                "source",
            ]
        )
    else:
        base = regular_pair_detail_df.copy()

    if supplemental_pair_detail_df is None or supplemental_pair_detail_df.empty:
        return base.reset_index(drop=True)

    out = base.copy()
    existing_metric_pairs = set(
        (str(r["split"]), str(r["metric"])) for _, r in out[["split", "metric"]].drop_duplicates().iterrows()
    )
    supp = supplemental_pair_detail_df.copy()
    keep_mask = supp.apply(
        lambda r: (str(r.get("split")), str(r.get("metric"))) not in existing_metric_pairs,
        axis=1,
    )
    supp = supp[keep_mask].copy()
    if supp.empty:
        return out.reset_index(drop=True)
    common_cols = [c for c in out.columns if c in supp.columns]
    supp = supp[common_cols].copy()
    out = pd.concat([out, supp], axis=0, ignore_index=True)
    return out.reset_index(drop=True)


def _build_delta_summary_from_pair_detail(
    pair_detail_df,
    left_tag,
    right_tag,
    center_lookup=None,
):
    if pair_detail_df is None or pair_detail_df.empty:
        return pd.DataFrame()

    center_lookup = dict(center_lookup or {})
    rows = []
    grouped = pair_detail_df.groupby(["split", "metric"], dropna=False)
    for (split_key, metric_key), g in grouped:
        delta = pd.to_numeric(g["delta_effect"], errors="coerce").to_numpy(dtype=np.float64)
        delta = delta[np.isfinite(delta)]
        if delta.size == 0:
            continue
        stats = _pair_delta_stats(delta)
        if stats is None:
            continue
        row = {"split": str(split_key), "metric": str(metric_key), **stats}
        center_row = center_lookup.get((str(split_key), str(metric_key)))
        if center_row is not None:
            row[f"across_run_center_{left_tag}"] = float(center_row.get("left_center", float("nan")))
            row[f"across_run_center_{right_tag}"] = float(center_row.get("right_center", float("nan")))
            row["delta_across_run_center"] = float(center_row.get("delta_center", float("nan")))
            row[f"ci_low_{left_tag}"] = float(center_row.get("left_ci_low", float("nan")))
            row[f"ci_high_{left_tag}"] = float(center_row.get("left_ci_high", float("nan")))
            row[f"ci_low_{right_tag}"] = float(center_row.get("right_ci_low", float("nan")))
            row[f"ci_high_{right_tag}"] = float(center_row.get("right_ci_high", float("nan")))
        else:
            left_vals = pd.to_numeric(g["left_value"], errors="coerce").to_numpy(dtype=np.float64)
            right_vals = pd.to_numeric(g["right_value"], errors="coerce").to_numpy(dtype=np.float64)
            left_vals = left_vals[np.isfinite(left_vals)]
            right_vals = right_vals[np.isfinite(right_vals)]
            if left_vals.size > 0:
                lc, llo, lhi = _bootstrap_center_interval(left_vals, center="median", n_boot=3000, random_seed=2026)
            else:
                lc, llo, lhi = (float("nan"), float("nan"), float("nan"))
            if right_vals.size > 0:
                rc, rlo, rhi = _bootstrap_center_interval(
                    right_vals, center="median", n_boot=3000, random_seed=2026
                )
            else:
                rc, rlo, rhi = (float("nan"), float("nan"), float("nan"))
            row[f"across_run_center_{left_tag}"] = float(lc)
            row[f"across_run_center_{right_tag}"] = float(rc)
            row["delta_across_run_center"] = float(rc - lc) if math.isfinite(lc) and math.isfinite(rc) else float("nan")
            row[f"ci_low_{left_tag}"] = float(llo)
            row[f"ci_high_{left_tag}"] = float(lhi)
            row[f"ci_low_{right_tag}"] = float(rlo)
            row[f"ci_high_{right_tag}"] = float(rhi)

        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["delta_sign_q_value"] = _benjamini_hochberg_qvalues(out["delta_sign_p_value"])
    out["delta_wilcoxon_q_value"] = _benjamini_hochberg_qvalues(out["delta_wilcoxon_p_value"])
    out["delta_q_value"] = out["delta_sign_q_value"]
    out = _apply_method_metric_order(out, split_col="split", metric_col="metric")
    return out


def _plot_paired_delta_heatmap(
    run_level_merged_df,
    split,
    out_path,
    right_label,
    left_label,
    annotate_max_cells=120,
    dpi=220,
):
    split_key = _normalize_split(split)
    sdf = run_level_merged_df[run_level_merged_df["split"].astype(str).str.lower() == split_key].copy()
    if sdf.empty:
        raise ValueError(f"No paired run-level rows found for split={split_key!r}.")

    metric_order = _order_metrics_like_method(sdf["metric"].astype(str).tolist())
    pair_order = sorted({str(v) for v in sdf["pair_key"].astype(str).tolist()})
    pivot = sdf.pivot_table(index="pair_key", columns="metric", values="delta_effect", aggfunc="first")
    pivot = pivot.reindex(index=pair_order, columns=metric_order)

    if pivot.empty:
        raise ValueError(f"Empty paired delta matrix for split={split_key!r}.")

    data = pivot.to_numpy(dtype=np.float64)
    finite_abs = np.abs(data[np.isfinite(data)])
    vmax = float(np.max(finite_abs)) if finite_abs.size else 1.0
    vmax = max(vmax, 1e-9)

    fig_w = max(8.0, 0.42 * pivot.shape[1] + 3.0)
    fig_h = max(4.2, 0.46 * pivot.shape[0] + 2.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(
        np.ma.masked_invalid(data),
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax),
        aspect="auto",
    )

    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels([_metric_symbol_label(metric) for metric in pivot.columns.tolist()], rotation=35, ha="right")
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_xlabel("Metric")
    ax.set_ylabel("Paired split/seed run")
    ax.set_title(
        f"{split_key.capitalize()} paired run deltas ({right_label} - {left_label})\n"
        "Run-level median signed relative improvement"
    )

    n_rows, n_cols = data.shape
    if n_rows * n_cols <= int(max(1, annotate_max_cells)):
        for r in range(n_rows):
            for c in range(n_cols):
                val = data[r, c]
                if not math.isfinite(val):
                    continue
                txt_color = "black" if abs(val) < (0.58 * vmax) else "white"
                ax.text(c, r, f"{val:+.3f}", ha="center", va="center", fontsize=7, color=txt_color)

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label(f"Delta signed relative improvement ({right_label} - {left_label})")
    fig.tight_layout()

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _plot_across_center_dumbbell(
    across_merged_df,
    split,
    out_path,
    left_label,
    right_label,
    top_k_metrics=0,
    dpi=240,
):
    split_key = _normalize_split(split)
    sdf = across_merged_df[across_merged_df["split"].astype(str).str.lower() == split_key].copy()
    if sdf.empty:
        raise ValueError(f"No across-run rows found for split={split_key!r}.")

    left_col = f"across_run_center_{left_label}"
    right_col = f"across_run_center_{right_label}"
    sdf[left_col] = pd.to_numeric(sdf[left_col], errors="coerce")
    sdf[right_col] = pd.to_numeric(sdf[right_col], errors="coerce")
    sdf["delta"] = pd.to_numeric(sdf["delta_across_run_center"], errors="coerce")
    sdf = sdf[np.isfinite(sdf[left_col]) & np.isfinite(sdf[right_col]) & np.isfinite(sdf["delta"])].copy()
    if sdf.empty:
        raise ValueError(f"No finite across-run centers for split={split_key!r}.")

    if int(top_k_metrics) > 0:
        sdf = (
            sdf.assign(abs_delta=np.abs(sdf["delta"]))
            .sort_values(["abs_delta", "metric"], ascending=[False, True], kind="mergesort")
            .head(int(top_k_metrics))
            .drop(columns=["abs_delta"])
            .copy()
        )

    metric_order = _order_metrics_like_method(sdf["metric"].astype(str).tolist())
    metric_rank = {metric: idx for idx, metric in enumerate(metric_order)}
    sdf["_metric_rank"] = sdf["metric"].astype(str).map(lambda m: metric_rank.get(str(m), len(metric_rank)))
    sdf = (
        sdf.sort_values(["_metric_rank", "metric"], ascending=[True, True], kind="mergesort")
        .drop(columns=["_metric_rank"])
        .reset_index(drop=True)
    )
    n_metrics = int(len(sdf))
    y = np.arange(n_metrics, dtype=np.float64)

    left_color = "#4C78A8"
    right_color = "#F58518"
    better_right_color = "#2E8B57"
    better_left_color = "#C44E52"
    tie_color = "#7A7A7A"

    fig_w = max(9.0, 12.0)
    fig_h = max(4.8, 0.44 * n_metrics + 1.7)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    x_min = []
    x_max = []
    for yi, row in sdf.iterrows():
        x_left = float(row[left_col])
        x_right = float(row[right_col])
        delta = float(row["delta"])

        if delta > 0.0:
            line_color = better_right_color
        elif delta < 0.0:
            line_color = better_left_color
        else:
            line_color = tie_color

        ax.plot([x_left, x_right], [yi, yi], color=line_color, linewidth=1.8, alpha=0.82, zorder=1)
        ax.scatter([x_left], [yi], color=left_color, s=28, zorder=3)
        ax.scatter([x_right], [yi], color=right_color, s=28, marker="s", zorder=3)

        lo_left = float(pd.to_numeric(row.get(f"ci_low_{left_label}"), errors="coerce"))
        hi_left = float(pd.to_numeric(row.get(f"ci_high_{left_label}"), errors="coerce"))
        if math.isfinite(lo_left) and math.isfinite(hi_left):
            ax.plot([lo_left, hi_left], [yi - 0.08, yi - 0.08], color=left_color, linewidth=1.0, alpha=0.7)

        lo_right = float(pd.to_numeric(row.get(f"ci_low_{right_label}"), errors="coerce"))
        hi_right = float(pd.to_numeric(row.get(f"ci_high_{right_label}"), errors="coerce"))
        if math.isfinite(lo_right) and math.isfinite(hi_right):
            ax.plot([lo_right, hi_right], [yi + 0.08, yi + 0.08], color=right_color, linewidth=1.0, alpha=0.7)

        x_min.append(min(x_left, x_right))
        x_max.append(max(x_left, x_right))

    x_min_v = float(min(x_min)) if x_min else -1.0
    x_max_v = float(max(x_max)) if x_max else 1.0
    pad = max(0.05 * (x_max_v - x_min_v + 1e-9), 0.02)

    ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels([_metric_symbol_label(metric) for metric in sdf["metric"].astype(str).tolist()])
    ax.set_ylim(-0.6, float(n_metrics) - 0.4)
    ax.invert_yaxis()
    ax.set_xlim(x_min_v - pad, x_max_v + pad)
    ax.set_xlabel("Across-run center (signed relative improvement, + better)")
    ax.set_ylabel("Metric")
    ax.set_title(f"{split_key.capitalize()} across-run dumbbell ({right_label} vs {left_label})")

    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker="o", linestyle="None", color=left_color, label=left_label),
        Line2D([0], [0], marker="s", linestyle="None", color=right_color, label=right_label),
        Line2D([0], [0], color=better_right_color, linewidth=2, label=f"{right_label} > {left_label}"),
        Line2D([0], [0], color=better_left_color, linewidth=2, label=f"{left_label} > {right_label}"),
    ]
    ax.legend(handles=legend_handles, loc="best", frameon=True)

    fig.tight_layout()
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _resolve_metric_selection(available_metrics, selectors):
    available = [str(m) for m in available_metrics]
    lower_map = {str(m).lower(): str(m) for m in available}
    selected = []
    seen = set()
    for rule, token in selectors:
        mode = str(rule).strip().lower()
        key = str(token).strip()
        if not key:
            continue
        key_low = key.lower()
        if mode == "exact":
            resolved = lower_map.get(key_low)
            if resolved is not None and resolved not in seen:
                seen.add(resolved)
                selected.append(resolved)
        elif mode == "prefix":
            for metric in available:
                if metric.lower().startswith(key_low) and metric not in seen:
                    seen.add(metric)
                    selected.append(metric)
    return selected


def _set_smart_ylim(ax, metric_names, data_points):
    arr = np.asarray(data_points, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return

    token_str = " ".join(str(m).lower() for m in (metric_names or []))

    if any(tok in token_str for tok in ("ssim", "gradcorr", "nmi", "cwssim", "accuracy", "f1", "dice", "corr")):
        ax.set_ylim(0.0, 1.0)
        return
    if "psnr" in token_str:
        ax.set_ylim(bottom=0.0)
        return
    ax.set_ylim(0.0, 100.0)


def _plot_selected_metric_overlay(
    left_summary_df,
    right_summary_df,
    left_label,
    right_label,
    out_path,
    dpi=260,
):
    left_df = _prepare_history_summary_df(left_summary_df)
    right_df = _prepare_history_summary_df(right_summary_df)
    if left_df is None or right_df is None:
        return None

    available = sorted(
        set(left_df["metric"].astype(str).tolist()).union(set(right_df["metric"].astype(str).tolist()))
    )
    metric_specs = [
        {
            "title": "TGCClip_U_low",
            "selectors": [("exact", "TGCClip_U_low")],
            "y_label": "Value",
        },
        {
            "title": "TGCClip_fid",
            "selectors": [("exact", "TGCClip_fid")],
            "y_label": "Value",
        },
        {
            "title": "TGCClip_ref_hist_wasserstein_depth (mean/std)",
            "selectors": [
                ("exact", "TGCClip_ref_hist_wasserstein_depth_mean"),
                ("exact", "TGCClip_ref_hist_wasserstein_depth_std"),
            ],
            "y_label": "Value",
        },
    ]

    prepared_specs = []
    for spec in metric_specs:
        metrics = _resolve_metric_selection(available_metrics=available, selectors=spec["selectors"])
        if metrics:
            prepared_specs.append(
                {
                    "title": _metric_symbol_title(spec.get("title", "Metric"), metrics),
                    "metrics": [str(m) for m in metrics],
                    "y_label": str(spec.get("y_label", "Value")),
                }
            )

    if not prepared_specs:
        warnings.warn("No selected over-time metrics found in both summaries.", RuntimeWarning)
        return None

    model_specs = [
        (str(left_label), left_df),
        (str(right_label), right_df),
    ]

    all_epochs = []
    for _, df in model_specs:
        all_epochs.extend(pd.to_numeric(df["epoch"], errors="coerce").to_numpy(dtype=np.float64).tolist())
    all_epochs = [v for v in all_epochs if math.isfinite(float(v))]
    x_min = float(min(all_epochs)) if all_epochs else 0.0
    x_max = float(max(all_epochs)) if all_epochs else 1.0
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5

    selected_metrics = []
    for spec in prepared_specs:
        for metric in spec["metrics"]:
            if metric not in selected_metrics:
                selected_metrics.append(metric)

    palette = plt.get_cmap("tab10")
    metric_color = {metric: palette(i % 10) for i, metric in enumerate(selected_metrics)}

    n_rows = len(prepared_specs)
    n_cols = len(model_specs)
    fig_w = max(10.8, 5.2 * n_cols)
    fig_h = max(6.2, 2.9 * n_rows + 1.3)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_w, fig_h),
        squeeze=False,
        sharex=True,
        sharey="row",
    )

    plotted_metric_set = set()
    for r_idx, spec in enumerate(prepared_specs):
        row_metrics = [str(m) for m in spec["metrics"] if str(m).strip()]
        row_values = []

        for c_idx, (model_name, df) in enumerate(model_specs):
            ax = axes[r_idx, c_idx]
            panel_label = chr(ord("a") + r_idx * n_cols + c_idx)
            ax.set_title(f"{spec['title']} | {_canonical_display_label(model_name)}", fontsize=10)
            ax.set_xlim(x_min, x_max)
            ax.grid(True, alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.text(
                0.02,
                0.96,
                f"({panel_label})",
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
            )
            if r_idx == n_rows - 1:
                ax.set_xlabel("Epoch")
            if c_idx == 0:
                ax.set_ylabel(str(spec.get("y_label", "Value")))

            any_series = False
            for metric in row_metrics:
                g = df[df["metric"].astype(str) == str(metric)].copy()
                if g.empty:
                    continue
                g = g.sort_values("epoch", kind="mergesort")
                x = g["epoch"].to_numpy(dtype=np.float64)
                y = g["mean_value"].to_numpy(dtype=np.float64)
                lo = g["ci_low"].to_numpy(dtype=np.float64)
                hi = g["ci_high"].to_numpy(dtype=np.float64)
                finite_core = np.isfinite(x) & np.isfinite(y)
                if not np.any(finite_core):
                    continue

                x = x[finite_core]
                y = y[finite_core]
                lo = lo[finite_core]
                hi = hi[finite_core]
                color = metric_color.get(metric, "#4C78A8")

                ax.plot(x, y, color=color, linewidth=2.0, alpha=0.95)
                finite_band = np.isfinite(lo) & np.isfinite(hi)
                if np.any(finite_band):
                    ax.fill_between(
                        x,
                        lo,
                        hi,
                        where=finite_band,
                        color=color,
                        alpha=0.12,
                        linewidth=0.0,
                        interpolate=True,
                    )
                any_series = True
                plotted_metric_set.add(metric)

                vals = np.concatenate([y, lo, hi])
                vals = vals[np.isfinite(vals)]
                row_values.extend(vals.tolist())

            if not any_series:
                ax.text(0.5, 0.5, "No history", ha="center", va="center", transform=ax.transAxes, fontsize=9)

        row_arr = np.asarray(row_values, dtype=np.float64)
        row_arr = row_arr[np.isfinite(row_arr)]
        row_ylim = None
        if row_arr.size > 0:
            row_min = float(np.min(row_arr))
            row_max = float(np.max(row_arr))
            row_span = float(row_max - row_min)
            if math.isfinite(row_span):
                if row_span <= 0.0:
                    row_pad = float(max(0.02, abs(row_min) * 0.08))
                else:
                    row_pad = float(max(1e-6, row_span * 0.08))
                row_ylim = (row_min - row_pad, row_max + row_pad)
        if row_ylim is not None:
            for c_idx in range(n_cols):
                axes[r_idx, c_idx].set_ylim(float(row_ylim[0]), float(row_ylim[1]))

    legend_metrics = [m for m in selected_metrics if m in plotted_metric_set]
    legend_handles = [
        Line2D([0], [0], color=metric_color.get(m, "#4C78A8"), linewidth=2.0, label=_metric_symbol_label(m))
        for m in legend_metrics
    ]
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=min(4, len(legend_handles)),
            frameon=True,
            fontsize=9,
        )

    fig.suptitle(
        "Selected TGCClip Metrics Faceted Comparison (rows=metrics, cols=models)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.94])

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _plot_selected_metric_overlay_multi_dataset(
    dataset_histories,
    left_label,
    right_label,
    out_path,
    dpi=260,
    dataset_name_order=None,
):
    if not dataset_histories:
        return []

    selected_name_order = []
    if dataset_name_order:
        selected_name_order = [str(name).strip() for name in dataset_name_order if str(name).strip()]
        selected_name_order = [name.lower() for name in selected_name_order if name]

    prepared = []
    model_order = [str(left_label), str(right_label)]
    for idx, entry in enumerate(dataset_histories, start=1):
        if not isinstance(entry, dict):
            continue
        dataset_name = str(entry.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if selected_name_order and dataset_name.lower() not in selected_name_order:
            continue
        history_by_model = entry.get("history_summary_by_model", {})

        model_lookup = {}
        has_any = False
        for model_name in model_order:
            cleaned = _prepare_history_summary_df(history_by_model.get(model_name))
            model_lookup[model_name] = cleaned
            if cleaned is not None and not cleaned.empty:
                has_any = True
        if has_any:
            prepared.append((dataset_name, model_lookup))

    if not prepared:
        warnings.warn("No selected over-time metrics found in provided dataset histories.", RuntimeWarning)
        return []

    name_to_idx = {name.lower(): idx for idx, (name, _) in enumerate(prepared)}
    if selected_name_order:
        ordered_names = [name for name in selected_name_order if name in name_to_idx]
        dataset_order = [prepared[name_to_idx[name]][0] for name in ordered_names]
        dataset_order.extend([name for name, _ in prepared if name not in dataset_order])
    else:
        dataset_order = [name for name, _ in prepared]

    history_lookup = {name: model_lookup for name, model_lookup in prepared}

    available = []
    for _, model_lookup in prepared:
        for model_name in model_order:
            df = model_lookup.get(model_name)
            if df is None or df.empty:
                continue
            available.extend(df["metric"].astype(str).tolist())
    available = sorted({str(m) for m in available if str(m).strip()})

    metric_specs = [
        {
            "title": "TGCClip_U_low",
            "selectors": [("exact", "TGCClip_U_low")],
            "file_suffix": "tgcclip_u_low",
            "y_label": "Value",
        },
        {
            "title": "TGCClip_fid",
            "selectors": [("exact", "TGCClip_fid")],
            "file_suffix": "tgcclip_fid",
            "y_label": "Value",
        },
        {
            "title": "TGCClip_ref_hist_wasserstein_depth_mean",
            "selectors": [("exact", "TGCClip_ref_hist_wasserstein_depth_mean")],
            "file_suffix": "tgcclip_ref_hist_wasserstein_depth_mean",
            "y_label": "Value",
            "fixed_ylim": (0.0, 0.3),
        },
        {
            "title": "TGCClip_ref_hist_wasserstein_depth_std",
            "selectors": [("exact", "TGCClip_ref_hist_wasserstein_depth_std")],
            "file_suffix": "tgcclip_ref_hist_wasserstein_depth_std",
            "y_label": "Value",
            "fixed_ylim": (0.0, 0.15),
        },
    ]
    prepared_specs = []
    for spec in metric_specs:
        metrics = _resolve_metric_selection(available_metrics=available, selectors=spec["selectors"])
        clean_metrics = [str(m) for m in metrics if str(m).strip()]
        if not clean_metrics:
            continue
        prepared_specs.append(
            {
                "title": _metric_symbol_title(spec.get("title", "Metric"), clean_metrics),
                "metrics": clean_metrics,
                "y_label": str(spec.get("y_label", "Value")),
                "file_suffix": str(spec.get("file_suffix", "")).strip(),
                "fixed_ylim": spec.get("fixed_ylim"),
            }
        )

    if not prepared_specs:
        warnings.warn("No selected over-time metrics found in both summaries.", RuntimeWarning)
        return []

    if not dataset_order or not model_order:
        warnings.warn("No dataset/model panels available for selected over-time metrics.", RuntimeWarning)
        return []

    all_epochs = []
    for dataset_name in dataset_order:
        for model_name in model_order:
            df = history_lookup.get(dataset_name, {}).get(model_name)
            if df is None or df.empty:
                continue
            all_epochs.extend(pd.to_numeric(df["epoch"], errors="coerce").to_numpy(dtype=np.float64).tolist())

    all_epochs = [v for v in all_epochs if math.isfinite(float(v))]
    x_min = float(min(all_epochs)) if all_epochs else 0.0
    x_max = float(max(all_epochs)) if all_epochs else 1.0
    if not math.isfinite(x_min) or not math.isfinite(x_max):
        x_min, x_max = 0.0, 1.0
    if x_min == x_max:
        x_min -= 0.5
        x_max += 0.5

    out_path = Path(out_path).expanduser().resolve()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_stem = str(out_path.stem).strip() or "selected_metrics_over_time_overlay"
    out_suffix = str(out_path.suffix).strip() or ".png"

    out_paths = []
    for spec in prepared_specs:
        row_metrics = [str(m) for m in spec.get("metrics", []) if str(m).strip()]
        if not row_metrics:
            continue
        palette = plt.get_cmap("tab10")
        metric_color = {metric: palette(i % 10) for i, metric in enumerate(row_metrics)}

        def panel_color_for(dataset_name, model_name):
            ds_low = str(dataset_name).strip().lower()
            model_disp_low = _canonical_display_label(model_name).strip().lower()
            is_geo = ("geo" in model_disp_low) or (str(model_name).strip().lower() == str(right_label).strip().lower())

            # Match the color language used by rq2_anatomy_metrics_boxplots_test_cross_dataset.png
            if ds_low == "real":
                return "#E45756" if is_geo else "#54A24B"  # GeoGain red, Retinex green
            if ds_low == "echonet":
                return "#B279A2" if is_geo else "#72B7B2"  # GeoGain violet, Retinex blue/teal
            return "#F58518" if is_geo else "#4C78A8"

        n_rows = len(dataset_order)
        n_cols = len(model_order)
        fig_w = max(10.0, 4.5 * n_cols)
        fig_h = max(6.0, 2.8 * n_rows + 0.9)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(fig_w, fig_h),
            squeeze=False,
            sharex=True,
            sharey="row",
        )

        row_metrics = [str(m) for m in spec.get("metrics", []) if str(m).strip()]
        row_values = []
        plotted_metric_set = set()
        for r_idx, dataset_name in enumerate(dataset_order):
            for c_idx, model_name in enumerate(model_order):
                ax = axes[r_idx, c_idx]

                dataset_display = str(dataset_name).strip()
                if dataset_display.lower() == "real":
                    dataset_display = "Real"
                elif dataset_display.lower() == "echonet":
                    dataset_display = "EchoNet"

                ax.set_title(
                    f"{dataset_display} | {_canonical_display_label(model_name)}",
                    fontsize=SELECTED_TGCCLIP_OVERLAY_PANEL_TITLE_FONTSIZE,
                    fontweight="bold",
                )
                ax.set_xlim(x_min, x_max)
                ax.grid(True, alpha=0.28, linewidth=SELECTED_TGCCLIP_OVERLAY_GRID_LINEWIDTH)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(axis="both", labelsize=SELECTED_TGCCLIP_OVERLAY_TICK_FONTSIZE)
                if r_idx == n_rows - 1:
                    ax.set_xlabel("Epoch", fontsize=SELECTED_TGCCLIP_OVERLAY_AXIS_LABEL_FONTSIZE, labelpad=7)
                if c_idx == 0:
                    ax.set_ylabel(
                        str(spec.get("y_label", "Value")),
                        fontsize=SELECTED_TGCCLIP_OVERLAY_AXIS_LABEL_FONTSIZE,
                        labelpad=9,
                    )

                df = history_lookup.get(dataset_name, {}).get(model_name)
                if df is None or df.empty:
                    ax.text(
                        0.5,
                        0.5,
                        "No history",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=SELECTED_TGCCLIP_OVERLAY_EMPTY_FONTSIZE,
                    )
                    continue

                any_series = False
                for metric in row_metrics:
                    g = df[df["metric"].astype(str) == str(metric)].copy()
                    if g.empty:
                        continue
                    g = g.sort_values("epoch", kind="mergesort")
                    x = g["epoch"].to_numpy(dtype=np.float64)
                    y = g["mean_value"].to_numpy(dtype=np.float64)
                    lo = g["ci_low"].to_numpy(dtype=np.float64)
                    hi = g["ci_high"].to_numpy(dtype=np.float64)
                    finite_core = np.isfinite(x) & np.isfinite(y)
                    if not np.any(finite_core):
                        continue
                    x = x[finite_core]
                    y = y[finite_core]
                    lo = lo[finite_core]
                    hi = hi[finite_core]

                    color = panel_color_for(dataset_name=dataset_name, model_name=model_name)
                    ax.plot(x, y, color=color, linewidth=SELECTED_TGCCLIP_OVERLAY_LINEWIDTH, alpha=0.96)
                    finite_band = np.isfinite(lo) & np.isfinite(hi)
                    if np.any(finite_band):
                        ax.fill_between(
                            x,
                            lo,
                            hi,
                            where=finite_band,
                            color=color,
                            alpha=0.15,
                            linewidth=0.0,
                            interpolate=True,
                        )
                    any_series = True
                    plotted_metric_set.add(metric)

                    vals = np.concatenate([y, lo, hi])
                    vals = vals[np.isfinite(vals)]
                    row_values.extend(vals.tolist())

                if not any_series:
                    ax.text(
                        0.5,
                        0.5,
                        "No history",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=SELECTED_TGCCLIP_OVERLAY_EMPTY_FONTSIZE,
                    )

        row_arr = np.asarray(row_values, dtype=np.float64)
        row_arr = row_arr[np.isfinite(row_arr)]
        row_ylim = None
        if row_arr.size > 0:
            row_min = float(np.min(row_arr))
            row_max = float(np.max(row_arr))
            row_span = float(row_max - row_min)
            if math.isfinite(row_span):
                if row_span <= 0.0:
                    row_pad = float(max(0.02, abs(row_min) * 0.08))
                else:
                    row_pad = float(max(1e-6, row_span * 0.08))
                row_ylim = (row_min - row_pad, row_max + row_pad)

        fixed_ylim = spec.get("fixed_ylim")
        if fixed_ylim is not None and len(fixed_ylim) == 2:
            y0 = float(fixed_ylim[0])
            y1 = float(fixed_ylim[1])
            for r_idx in range(n_rows):
                for c_idx in range(n_cols):
                    axes[r_idx, c_idx].set_ylim(y0, y1)
        elif row_ylim is not None:
            for r_idx in range(n_rows):
                for c_idx in range(n_cols):
                    axes[r_idx, c_idx].set_ylim(float(row_ylim[0]), float(row_ylim[1]))

        legend_metrics = [m for m in row_metrics if m in plotted_metric_set]
        legend_handles = [
            Line2D(
                [0],
                [0],
                color=metric_color.get(m, "#4C78A8"),
                linewidth=SELECTED_TGCCLIP_OVERLAY_LINEWIDTH,
                label=_metric_symbol_label(m),
            )
            for m in legend_metrics
        ]
        if legend_handles and len(legend_handles) > 1:
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.01),
                ncol=min(4, len(legend_handles)),
                frameon=True,
                fontsize=SELECTED_TGCCLIP_OVERLAY_LEGEND_FONTSIZE,
            )

        fig.suptitle(
            f"{spec['title']} across Training",
            fontsize=SELECTED_TGCCLIP_OVERLAY_SUPTITLE_FONTSIZE,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.94])

        suffix_raw = str(spec.get("file_suffix", "")).strip()
        suffix_token = _normalize_label_token(suffix_raw or "_".join(row_metrics)).lower()
        metric_out_path = out_dir / f"{out_stem}_{suffix_token}{out_suffix}"
        fig.savefig(metric_out_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        out_paths.append(metric_out_path)

    return out_paths


def _build_selected_overlay_dataset_histories(
    dataset_name,
    left_dir,
    right_dir,
    left_label,
    right_label,
    left_history_df,
    right_history_df,
):
    current_name = _resolve_title_dataset_name(dataset_name, left_dir, right_dir)
    current_name = _dataset_name_from_compare_dir(current_name)
    dataset_histories = [
        {
            "dataset_name": str(current_name).strip() or str(dataset_name).strip() or "dataset",
            "history_summary_by_model": {
                str(left_label): left_history_df,
                str(right_label): right_history_df,
            },
        }
    ]

    swap_pairs = (
        ("real_multisplit_compare", "echonet_multisplit_compare"),
        ("echonet_multisplit_compare", "real_multisplit_compare"),
    )
    for source_token, target_token in swap_pairs:
        alt_left = _replace_path_part_token(left_dir, source_token=source_token, target_token=target_token)
        alt_right = _replace_path_part_token(right_dir, source_token=source_token, target_token=target_token)
        if alt_left is None or alt_right is None:
            continue
        if not alt_left.is_dir() or not alt_right.is_dir():
            continue
        try:
            alt_left_bundle = _load_consistency_bundle(alt_left, strict=False)
            alt_right_bundle = _load_consistency_bundle(alt_right, strict=False)
        except Exception:
            continue

        alt_left_hist = alt_left_bundle.get("history_df")
        alt_right_hist = alt_right_bundle.get("history_df")
        if alt_left_hist is None and alt_right_hist is None:
            continue

        sibling_name = _resolve_title_dataset_name(str(target_token).strip(), alt_left, alt_right)
        sibling_name = _dataset_name_from_compare_dir(sibling_name)
        dataset_histories.append(
            {
                "dataset_name": str(sibling_name).strip() or str(target_token).strip(),
                "history_summary_by_model": {
                    str(left_label): alt_left_hist,
                    str(right_label): alt_right_hist,
                },
            }
        )
        break

    deduped = []
    seen = set()
    for entry in dataset_histories:
        key = str(entry.get("dataset_name", "")).strip().lower()
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        deduped.append(entry)
    return deduped


def _prepare_history_summary_df(summary_df):
    if summary_df is None:
        return None
    if not isinstance(summary_df, pd.DataFrame) or summary_df.empty:
        return None

    required = {"metric", "epoch", "mean_value", "ci_low", "ci_high"}
    missing = sorted(required - set(summary_df.columns))
    if missing:
        warnings.warn(
            f"History summary missing required columns {missing}; skipping this panel.",
            RuntimeWarning,
        )
        return None

    out = summary_df.copy()
    out["metric"] = out["metric"].astype(str)
    out["epoch"] = pd.to_numeric(out["epoch"], errors="coerce")
    out["mean_value"] = pd.to_numeric(out["mean_value"], errors="coerce")
    out["ci_low"] = pd.to_numeric(out["ci_low"], errors="coerce")
    out["ci_high"] = pd.to_numeric(out["ci_high"], errors="coerce")

    finite_mask = (
        np.isfinite(out["epoch"].to_numpy(dtype=np.float64))
        & np.isfinite(out["mean_value"].to_numpy(dtype=np.float64))
    )
    out = out[finite_mask].copy()
    if out.empty:
        return None

    out = out.sort_values(["metric", "epoch"], kind="mergesort").reset_index(drop=True)
    return out


def _compute_shared_ylim(metric_names, data_points):
    arr = np.asarray(data_points, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    token_str = " ".join(str(m).lower() for m in (metric_names or []))
    if any(tok in token_str for tok in ("ssim", "gradcorr", "nmi", "cwssim", "accuracy", "f1", "dice", "corr")):
        return (0.0, 1.0)
    if "psnr" in token_str:
        data_max = float(np.max(arr))
        top = float(max(1.0, data_max * 1.05))
        return (0.0, top)
    return (0.0, 100.0)


def _build_faceted_family_specs(ordered_metrics):
    ordered = [str(m) for m in (ordered_metrics or []) if str(m).strip()]
    resolved = {m.lower(): m for m in ordered}

    def pick_exact(metric_names):
        out = []
        seen = set()
        for raw in metric_names:
            key = str(raw).strip().lower()
            if not key:
                continue
            val = resolved.get(key)
            if val is not None and val not in seen:
                seen.add(val)
                out.append(val)
        return out

    gan_metrics = pick_exact(("train_G", "train_D"))
    recon_metrics = pick_exact(("L1", "PatchL1", "Perceptual"))
    image_metrics = pick_exact(("SSIM", "PSNR"))
    robust_metrics = pick_exact(("GradCorr", "Histogram"))

    component_metrics = [
        m
        for m in ordered
        if any(term in str(m).lower() for term in ("edge", "illum", "gain", "residual"))
    ][:5]

    clip_tgc_metrics = [m for m in ordered if str(m).startswith("TGCClip_")]
    nr_tgc_metrics = [m for m in ordered if str(m).startswith("NR_")]
    if clip_tgc_metrics:
        other_metrics = clip_tgc_metrics[:4]
        other_title = "Clip-Level TGC Metrics"
    elif nr_tgc_metrics:
        other_metrics = nr_tgc_metrics[:4]
        other_title = "No-Reference TGC Metrics"
    else:
        check_list = set(
            list(gan_metrics)
            + list(recon_metrics)
            + list(image_metrics)
            + list(robust_metrics)
            + list(component_metrics)
        )
        other_metrics = [m for m in ordered if m not in check_list][:3]
        other_title = "Other Metrics"

    return [
        {
            "family_key": "gan_losses",
            "title": "GAN Losses",
            "metrics": gan_metrics,
            "y_label": "Loss",
            "dual_axis": False,
        },
        {
            "family_key": "reconstruction_losses",
            "title": "Reconstruction Losses",
            "metrics": recon_metrics,
            "y_label": "Loss",
            "dual_axis": False,
        },
        {
            "family_key": "image_quality",
            "title": "Image Quality Metrics",
            "metrics": image_metrics,
            "y_label": "SSIM",
            "dual_axis": True,
        },
        {
            "family_key": "robust_similarity",
            "title": "Robust Similarity Metrics",
            "metrics": robust_metrics,
            "y_label": "Similarity",
            "dual_axis": False,
        },
        {
            "family_key": "component_losses",
            "title": "Component Losses",
            "metrics": component_metrics,
            "y_label": "Loss",
            "dual_axis": False,
        },
        {
            "family_key": "clip_nr_other",
            "title": other_title,
            "metrics": other_metrics,
            "y_label": "Value",
            "dual_axis": False,
        },
    ]


def _plot_faceted_comprehensive_family_figures(dataset_results, left_label, right_label, out_dir, dpi=300):
    if not dataset_results:
        return []

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model_order = [str(left_label), str(right_label)]
    dataset_order = []
    summary_lookup = {}
    all_metrics = []

    for idx, res in enumerate(dataset_results, start=1):
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        dataset_order.append(dataset_name)

        history_by_model = res.get("history_summary_by_model", {})
        for model_name in model_order:
            cleaned = _prepare_history_summary_df(history_by_model.get(model_name))
            summary_lookup[(dataset_name, model_name)] = cleaned
            if cleaned is not None and not cleaned.empty:
                all_metrics.extend(cleaned["metric"].astype(str).tolist())

    has_any_history = any(df is not None and not df.empty for df in summary_lookup.values())
    if not has_any_history:
        warnings.warn(
            "Skipping faceted comprehensive figures because no history summaries were available.",
            RuntimeWarning,
        )
        return []

    ordered_metrics = _order_metrics_like_method(all_metrics)
    family_specs = _build_faceted_family_specs(ordered_metrics)
    out_paths = []

    n_rows = max(1, len(dataset_order))
    n_cols = max(1, len(model_order))

    for spec in family_specs:
        metrics = [str(m) for m in (spec.get("metrics") or []) if str(m).strip()]
        if not metrics:
            continue
        family_key = str(spec.get("family_key", "")).strip().lower()
        fixed_ylim = (0.0, 3.0) if family_key in {"gan_losses", "reconstruction_losses"} else None

        panel_series = {}
        all_epochs = []
        all_vals = []
        all_primary_vals = []
        all_secondary_vals = []
        plotted_metric_set = set()

        for dataset_name in dataset_order:
            for model_name in model_order:
                df = summary_lookup.get((dataset_name, model_name))
                series_list = []
                if df is not None and not df.empty:
                    for metric in metrics:
                        g = df[df["metric"].astype(str) == str(metric)].copy()
                        if g.empty:
                            continue
                        g = g.sort_values("epoch", kind="mergesort")

                        x = g["epoch"].to_numpy(dtype=np.float64)
                        y = g["mean_value"].to_numpy(dtype=np.float64)
                        lo = g["ci_low"].to_numpy(dtype=np.float64)
                        hi = g["ci_high"].to_numpy(dtype=np.float64)

                        finite_core = np.isfinite(x) & np.isfinite(y)
                        if not np.any(finite_core):
                            continue

                        x = x[finite_core]
                        y = y[finite_core]
                        lo = lo[finite_core]
                        hi = hi[finite_core]

                        series_list.append(
                            {
                                "metric": str(metric),
                                "x": x,
                                "y": y,
                                "lo": lo,
                                "hi": hi,
                            }
                        )
                        plotted_metric_set.add(str(metric))
                        all_epochs.extend(x[np.isfinite(x)].tolist())

                        vals = np.concatenate([y, lo, hi])
                        vals = vals[np.isfinite(vals)]
                        all_vals.extend(vals.tolist())
                        if bool(spec.get("dual_axis")) and "psnr" in str(metric).lower():
                            all_secondary_vals.extend(vals.tolist())
                        else:
                            all_primary_vals.extend(vals.tolist())

                panel_series[(dataset_name, model_name)] = series_list

        if not plotted_metric_set:
            continue

        x_min = float(min(all_epochs)) if all_epochs else 0.0
        x_max = float(max(all_epochs)) if all_epochs else 1.0
        if not math.isfinite(x_min) or not math.isfinite(x_max):
            x_min, x_max = 0.0, 1.0
        if x_min == x_max:
            x_min -= 0.5
            x_max += 0.5

        shared_ylim = _compute_shared_ylim(metrics, all_vals)
        primary_ylim = _compute_shared_ylim(
            [m for m in metrics if "psnr" not in str(m).lower()],
            all_primary_vals,
        )
        secondary_ylim = _compute_shared_ylim(
            [m for m in metrics if "psnr" in str(m).lower()],
            all_secondary_vals,
        )

        fig_w, fig_h = FACETED_COMPREHENSIVE_FIGSIZE
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(fig_w, fig_h),
            squeeze=False,
            sharex=True,
            sharey=not bool(spec.get("dual_axis")),
        )

        palette = plt.get_cmap("tab10")
        metric_color = {metric: palette(i % 10) for i, metric in enumerate(metrics)}
        primary_metric_candidates = [m for m in metrics if "psnr" not in str(m).lower()]
        secondary_metric_candidates = [m for m in metrics if "psnr" in str(m).lower()]
        primary_axis_color = metric_color.get(primary_metric_candidates[0], "#1f77b4") if primary_metric_candidates else "#1f77b4"
        secondary_axis_color = (
            metric_color.get(secondary_metric_candidates[0], "#ff7f0e") if secondary_metric_candidates else "#ff7f0e"
        )

        for r_idx, dataset_name in enumerate(dataset_order):
            for c_idx, model_name in enumerate(model_order):
                ax = axes[r_idx, c_idx]
                panel_key = (dataset_name, model_name)
                series_list = panel_series.get(panel_key, [])
                dataset_display = str(dataset_name)
                if str(dataset_name).strip().lower() == "real":
                    dataset_display = "Real"
                elif str(dataset_name).strip().lower() == "echonet":
                    dataset_display = "EchoNet"

                ax.set_title(
                    f"{dataset_display} | {_canonical_display_label(model_name)}",
                    fontsize=FACETED_COMPREHENSIVE_PANEL_TITLE_FONTSIZE,
                    fontweight="bold",
                    pad=2,
                )
                ax.set_xlim(x_min, x_max)
                ax.grid(True, alpha=0.28, linewidth=FACETED_COMPREHENSIVE_GRID_LINEWIDTH)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.tick_params(axis="both", labelsize=FACETED_COMPREHENSIVE_TICK_FONTSIZE)

                if r_idx == n_rows - 1:
                    ax.set_xlabel("Epoch", fontsize=FACETED_COMPREHENSIVE_AXIS_LABEL_FONTSIZE, labelpad=1)
                if c_idx == 0:
                    ax.set_ylabel(
                        _metric_symbol_label(str(spec.get("y_label", "Value"))),
                        fontsize=FACETED_COMPREHENSIVE_AXIS_LABEL_FONTSIZE,
                        labelpad=2,
                    )
                    if bool(spec.get("dual_axis")):
                        ax.yaxis.label.set_color(primary_axis_color)
                        ax.tick_params(axis="y", colors=primary_axis_color)

                if not series_list:
                    ax.text(
                        0.5,
                        0.5,
                        "No history",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=FACETED_COMPREHENSIVE_PANEL_LABEL_FONTSIZE,
                    )
                    continue

                ax2 = None
                for s in series_list:
                    metric = str(s["metric"])
                    color = metric_color.get(metric, "#4C78A8")
                    x = np.asarray(s["x"], dtype=np.float64)
                    y = np.asarray(s["y"], dtype=np.float64)
                    lo = np.asarray(s["lo"], dtype=np.float64)
                    hi = np.asarray(s["hi"], dtype=np.float64)

                    target_ax = ax
                    if bool(spec.get("dual_axis")) and "psnr" in metric.lower():
                        if ax2 is None:
                            ax2 = ax.twinx()
                            ax2.grid(False)
                        target_ax = ax2

                    target_ax.plot(x, y, color=color, linewidth=FACETED_COMPREHENSIVE_LINEWIDTH, alpha=0.96)
                    finite_band = np.isfinite(lo) & np.isfinite(hi)
                    if np.any(finite_band):
                        target_ax.fill_between(
                            x,
                            lo,
                            hi,
                            where=finite_band,
                            color=color,
                            alpha=0.15,
                            linewidth=0.0,
                            interpolate=True,
                        )

                if bool(spec.get("dual_axis")):
                    if primary_ylim is not None:
                        ax.set_ylim(float(primary_ylim[0]), float(primary_ylim[1]))
                    if ax2 is not None and secondary_ylim is not None:
                        ax2.set_ylim(float(secondary_ylim[0]), float(secondary_ylim[1]))
                    if ax2 is not None:
                        if c_idx == n_cols - 1:
                            ax2.set_ylabel(
                                _metric_symbol_label("PSNR"),
                                fontsize=FACETED_COMPREHENSIVE_AXIS_LABEL_FONTSIZE,
                                labelpad=2,
                            )
                            ax2.yaxis.label.set_color(secondary_axis_color)
                            ax2.tick_params(axis="y", colors=secondary_axis_color)
                            ax2.tick_params(axis="y", labelsize=FACETED_COMPREHENSIVE_TICK_FONTSIZE)
                        else:
                            ax2.tick_params(labelright=False)
                else:
                    if fixed_ylim is not None:
                        ax.set_ylim(float(fixed_ylim[0]), float(fixed_ylim[1]))
                    elif shared_ylim is not None:
                        ax.set_ylim(float(shared_ylim[0]), float(shared_ylim[1]))

        legend_metrics = [m for m in metrics if m in plotted_metric_set]
        legend_handles = [
            Line2D(
                [0],
                [0],
                color=metric_color.get(m, "#4C78A8"),
                linewidth=FACETED_COMPREHENSIVE_LINEWIDTH,
                label=_metric_symbol_label(m),
            )
            for m in legend_metrics
        ]
        if legend_handles:
            legend_y = 0.024
            legend_bottom = 0.095
            legend_ncol = min(4, len(legend_handles))
            if family_key in {"component_losses", "clip_nr_other"}:
                legend_y = 0.026
                legend_bottom = 0.115
                legend_ncol = len(legend_handles)
            fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, legend_y),
                ncol=legend_ncol,
                frameon=True,
                fontsize=FACETED_COMPREHENSIVE_LEGEND_FONTSIZE,
                handlelength=1.1,
                handletextpad=0.35,
                columnspacing=0.55,
                borderpad=0.35,
            )
        else:
            legend_bottom = 0.04

        fig.tight_layout(rect=[0.0, legend_bottom, 1.0, 0.985])

        out_path = out_dir / f"faceted_comprehensive_{spec['family_key']}.png"
        fig.savefig(out_path, dpi=int(dpi))
        plt.close(fig)
        out_paths.append(out_path)

    return out_paths


def _build_forest_split_label_map(split_keys):
    out = {}
    for raw_split in split_keys:
        split_txt = str(raw_split).strip()
        if not split_txt:
            continue
        model_txt = split_txt
        phase_txt = ""
        if "_" in split_txt:
            model_txt, phase_txt = split_txt.rsplit("_", 1)

        model_label = _canonical_display_label(model_txt)
        if phase_txt:
            phase_low = phase_txt.strip().lower()
            phase_label = phase_low.upper() if phase_low in ("val", "test", "train") else phase_txt
            out[split_txt] = f"{model_label} {phase_label}"
        else:
            out[split_txt] = model_label
    return out


def _infer_dataset_name_from_paths(*paths):
    for raw_path in paths:
        txt = str(raw_path).strip().lower()
        if not txt:
            continue
        if "echonet" in txt:
            return "echonet"
        if "real_multisplit_compare" in txt:
            return "real"
        path_tokens = [tok for tok in txt.replace("\\", "/").split("/") if tok]
        for tok in path_tokens:
            tok_norm = tok.strip().lower()
            if tok_norm == "real":
                return "real"
            if tok_norm == "echonet":
                return "echonet"
    return ""


def _resolve_title_dataset_name(dataset_name, *path_hints):
    raw = str(dataset_name).strip()
    key = raw.lower()
    if key not in ("", "dataset"):
        return raw
    inferred = _infer_dataset_name_from_paths(*path_hints)
    return inferred if inferred else raw


def _dataset_title_suffix(dataset_name):
    raw = str(dataset_name).strip()
    key = raw.lower()
    if key in ("", "dataset"):
        return ""
    if key == "real":
        return " (Real Dataset)"
    if key == "echonet":
        return " (EchoNet Dataset)"
    if key.endswith(" dataset"):
        return f" ({raw})"
    return f" ({raw} Dataset)" if raw else ""


def _build_consistency_suptitle(dataset_name):
    return "Cross-Run Metric Behavior" + _dataset_title_suffix(dataset_name)


def _build_grouped_consistency_suptitle(dataset_name):
    return "Cross-Run Metric Behavior" + _dataset_title_suffix(dataset_name)


def _resolve_consistency_effect_xlabel(run_effect, dataset_name, *path_hints):
    run_effect_key = str(run_effect).strip().lower() or "median"
    base_label = f"Run-level {run_effect_key} signed relative improvement"
    return f"{base_label} (+ better)"


def _resolve_consistency_variability_xlabel_x(dataset_name, *path_hints):
    inferred = _infer_dataset_name_from_paths(dataset_name, *path_hints)
    key = str(inferred).strip().lower()
    if not key:
        key = str(dataset_name).strip().lower()
    # Keep the wrapped right-panel x-label centered under the IQR panel.
    if key in {"real", "echonet"}:
        return 0.50
    return None


def _resolve_consistency_metric_ylabel_x(dataset_name, *path_hints):
    inferred = _infer_dataset_name_from_paths(dataset_name, *path_hints)
    key = str(inferred).strip().lower()
    if not key:
        key = str(dataset_name).strip().lower()
    if key in {"real", "echonet"}:
        return GROUPED_CONSISTENCY_METRIC_YLABEL_X
    return None


def _use_grouped_metric_family_prefix(dataset_name, *path_hints):
    return True


def _show_grouped_consistency_legend(dataset_name, *path_hints):
    return True


def _build_four_group_forest_data(
    left_run_level_df,
    right_run_level_df,
    left_label,
    right_label,
    selected_splits,
):
    keep_cols = [
        "run_id",
        "run_dir",
        "split",
        "metric",
        "effect_median",
        "effect_mean",
        "effect_std",
        "effect_iqr",
        "n_samples",
        "n_positive",
        "fraction_positive",
    ]
    missing_left = sorted(set(keep_cols) - set(left_run_level_df.columns))
    missing_right = sorted(set(keep_cols) - set(right_run_level_df.columns))
    if missing_left:
        raise ValueError(f"Left run-level data missing columns required for forest plot: {missing_left}")
    if missing_right:
        raise ValueError(f"Right run-level data missing columns required for forest plot: {missing_right}")

    left_tag = _normalize_label_token(left_label)
    right_tag = _normalize_label_token(right_label)
    selected = [_normalize_split(s) for s in (selected_splits or []) if str(s).strip()]
    if not selected:
        raise ValueError("No selected splits provided for combined forest plot.")

    frames = []
    split_order = []
    for model_tag, raw_df in ((left_tag, left_run_level_df), (right_tag, right_run_level_df)):
        sdf = raw_df.copy()
        sdf["split"] = sdf["split"].map(_normalize_split)
        sdf = sdf[sdf["split"].astype(str).isin(selected)].copy()
        if sdf.empty:
            continue

        sdf["split"] = sdf["split"].map(lambda s: f"{model_tag}_{s}")
        sdf["run_id"] = sdf["run_id"].astype(str).map(lambda rid: f"{model_tag}::{rid}")
        frames.append(sdf[keep_cols].copy())
        for sp in selected:
            split_order.append(f"{model_tag}_{sp}")

    if not frames:
        raise ValueError("No rows available to build combined run_consistency_forest plot.")

    split_order_unique = []
    seen = set()
    for s in split_order:
        if s not in seen:
            seen.add(s)
            split_order_unique.append(s)

    out_df = pd.concat(frames, axis=0, ignore_index=True)
    metric_order = _order_metrics_like_method(out_df["metric"].astype(str).tolist())
    metric_rank = {metric: idx for idx, metric in enumerate(metric_order)}
    split_rank = {split_name: idx for idx, split_name in enumerate(split_order_unique)}
    out_df["_split_rank"] = out_df["split"].astype(str).map(lambda s: split_rank.get(str(s), len(split_rank)))
    out_df["_metric_rank"] = out_df["metric"].astype(str).map(lambda m: metric_rank.get(str(m), len(metric_rank)))
    out_df = (
        out_df.sort_values(
            ["_split_rank", "_metric_rank", "metric", "run_id"],
            kind="mergesort",
        )
        .drop(columns=["_split_rank", "_metric_rank"])
        .reset_index(drop=True)
    )
    return out_df, split_order_unique


def _collect_forest_effect_values(run_summary_df, run_effect="median"):
    if run_summary_df is None or not isinstance(run_summary_df, pd.DataFrame) or run_summary_df.empty:
        return np.asarray([], dtype=np.float64)

    effect_key = "effect_median" if str(run_effect).strip().lower() == "median" else "effect_mean"
    if effect_key not in run_summary_df.columns:
        return np.asarray([], dtype=np.float64)

    vals = pd.to_numeric(run_summary_df[effect_key], errors="coerce").to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    return vals


def _collect_forest_variability_values(run_summary_df, interval="iqr"):
    if run_summary_df is None or not isinstance(run_summary_df, pd.DataFrame) or run_summary_df.empty:
        return np.asarray([], dtype=np.float64)

    interval_key = str(interval).strip().lower()
    variability_key = "effect_std" if interval_key == "sd" else "effect_iqr"
    if variability_key not in run_summary_df.columns:
        return np.asarray([], dtype=np.float64)

    vals = pd.to_numeric(run_summary_df[variability_key], errors="coerce").to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    return vals


def _compute_symmetric_effect_xlim(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    max_abs = float(np.max(np.abs(arr)))
    max_abs = max(max_abs, 1e-6)
    pad = max(0.05 * max_abs, 0.02)
    lim = max_abs + pad
    return (-lim, lim)


def _compute_nonnegative_xlim(values, left=0.0):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None

    right = float(np.max(arr))
    if not math.isfinite(right):
        return None
    right = max(right, float(left) + 1e-6)
    pad = max(0.05 * right, 0.02)
    return (float(left), right + pad)


def _replace_path_part_token(path_value, source_token, target_token):
    p = Path(path_value).expanduser().resolve()
    parts = list(p.parts)
    src = str(source_token).strip().lower()
    if not src:
        return None

    hit_idx = None
    for idx, part in enumerate(parts):
        if str(part).strip().lower() == src:
            hit_idx = idx
            break
    if hit_idx is None:
        return None

    parts[hit_idx] = str(target_token).strip()
    rebuilt = Path(parts[0])
    for part in parts[1:]:
        rebuilt = rebuilt / part
    return rebuilt.resolve()


def _infer_real_echonet_grouped_effect_xlim(
    current_grouped_df,
    left_dir,
    right_dir,
    left_label,
    right_label,
    selected_splits,
    run_effect,
):
    current_vals = _collect_forest_effect_values(current_grouped_df, run_effect=run_effect)
    if current_vals.size == 0:
        return None

    swap_pairs = (
        ("real_multisplit_compare", "echonet_multisplit_compare"),
        ("echonet_multisplit_compare", "real_multisplit_compare"),
    )
    for source_token, target_token in swap_pairs:
        alt_left = _replace_path_part_token(left_dir, source_token=source_token, target_token=target_token)
        alt_right = _replace_path_part_token(right_dir, source_token=source_token, target_token=target_token)
        if alt_left is None or alt_right is None:
            continue
        if not alt_left.is_dir() or not alt_right.is_dir():
            continue

        try:
            alt_left_bundle = _load_consistency_bundle(alt_left, strict=False)
            alt_right_bundle = _load_consistency_bundle(alt_right, strict=False)
            alt_forest_df, _ = _build_four_group_forest_data(
                left_run_level_df=alt_left_bundle["run_level_df"],
                right_run_level_df=alt_right_bundle["run_level_df"],
                left_label=left_label,
                right_label=right_label,
                selected_splits=selected_splits,
            )
            grouped_exclude = {
                str(m).strip().lower() for m in GROUPED_RUN_CONSISTENCY_EXCLUDE_METRICS_DEFAULT if str(m).strip()
            }
            alt_grouped_df = alt_forest_df[
                ~alt_forest_df["metric"].astype(str).str.lower().isin(grouped_exclude)
            ].copy()
            if alt_grouped_df.empty:
                alt_grouped_df = alt_forest_df.copy()

            alt_vals = _collect_forest_effect_values(alt_grouped_df, run_effect=run_effect)
            combined = np.concatenate([current_vals, alt_vals]) if alt_vals.size > 0 else current_vals
            return _compute_symmetric_effect_xlim(combined)
        except Exception:
            continue
    return None


def _infer_real_echonet_grouped_variability_xlim(
    current_grouped_df,
    left_dir,
    right_dir,
    left_label,
    right_label,
    selected_splits,
    interval="iqr",
):
    current_vals = _collect_forest_variability_values(current_grouped_df, interval=interval)
    if current_vals.size == 0:
        return None

    swap_pairs = (
        ("real_multisplit_compare", "echonet_multisplit_compare"),
        ("echonet_multisplit_compare", "real_multisplit_compare"),
    )
    for source_token, target_token in swap_pairs:
        alt_left = _replace_path_part_token(left_dir, source_token=source_token, target_token=target_token)
        alt_right = _replace_path_part_token(right_dir, source_token=source_token, target_token=target_token)
        if alt_left is None or alt_right is None:
            continue
        if not alt_left.is_dir() or not alt_right.is_dir():
            continue

        try:
            alt_left_bundle = _load_consistency_bundle(alt_left, strict=False)
            alt_right_bundle = _load_consistency_bundle(alt_right, strict=False)
            alt_forest_df, _ = _build_four_group_forest_data(
                left_run_level_df=alt_left_bundle["run_level_df"],
                right_run_level_df=alt_right_bundle["run_level_df"],
                left_label=left_label,
                right_label=right_label,
                selected_splits=selected_splits,
            )
            grouped_exclude = {
                str(m).strip().lower() for m in GROUPED_RUN_CONSISTENCY_EXCLUDE_METRICS_DEFAULT if str(m).strip()
            }
            alt_grouped_df = alt_forest_df[
                ~alt_forest_df["metric"].astype(str).str.lower().isin(grouped_exclude)
            ].copy()
            if alt_grouped_df.empty:
                alt_grouped_df = alt_forest_df.copy()

            alt_vals = _collect_forest_variability_values(alt_grouped_df, interval=interval)
            combined = np.concatenate([current_vals, alt_vals]) if alt_vals.size > 0 else current_vals
            return _compute_nonnegative_xlim(combined, left=0.0)
        except Exception:
            continue
    return None


def _compute_shared_grouped_effect_xlim(dataset_results, run_effect="median", dataset_name_filter=("real", "echonet")):
    wanted = {str(n).strip().lower() for n in (dataset_name_filter or []) if str(n).strip()}
    all_vals = []
    for idx, res in enumerate(dataset_results or [], start=1):
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if wanted and dataset_name.lower() not in wanted:
            continue
        grouped_df = res.get("grouped_forest_df")
        vals = _collect_forest_effect_values(grouped_df, run_effect=run_effect)
        if vals.size > 0:
            all_vals.extend(vals.tolist())

    if not all_vals:
        return None

    return _compute_symmetric_effect_xlim(all_vals)


def _compute_shared_grouped_variability_xlim(dataset_results, interval="iqr", dataset_name_filter=("real", "echonet")):
    wanted = {str(n).strip().lower() for n in (dataset_name_filter or []) if str(n).strip()}
    all_vals = []
    for idx, res in enumerate(dataset_results or [], start=1):
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if wanted and dataset_name.lower() not in wanted:
            continue
        grouped_df = res.get("grouped_forest_df")
        vals = _collect_forest_variability_values(grouped_df, interval=interval)
        if vals.size > 0:
            all_vals.extend(vals.tolist())

    if not all_vals:
        return None

    return _compute_nonnegative_xlim(all_vals, left=0.0)


def _replot_grouped_run_consistency_with_effect_xlim(
    dataset_results,
    run_effect,
    effect_xlim,
    variability_xlim=None,
    dpi=300,
    dataset_name_filter=("real", "echonet"),
):
    if effect_xlim is None and variability_xlim is None:
        return []

    wanted = {str(n).strip().lower() for n in (dataset_name_filter or []) if str(n).strip()}
    rewritten_paths = []
    for idx, res in enumerate(dataset_results or [], start=1):
        if not isinstance(res, dict):
            continue

        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if wanted and dataset_name.lower() not in wanted:
            continue

        grouped_df = res.get("grouped_forest_df")
        grouped_split_order = res.get("grouped_forest_split_order")
        grouped_metric_order = res.get("grouped_forest_metric_order")
        grouped_out_path = res.get("grouped_forest_path")
        grouped_show_legend = res.get("grouped_forest_show_legend")
        title_dataset_name = _resolve_title_dataset_name(
            res.get("title_dataset_name", dataset_name),
            grouped_out_path,
            res.get("dataset_out_dir"),
        )
        if grouped_show_legend is None:
            grouped_show_legend = _show_grouped_consistency_legend(
                dataset_name,
                title_dataset_name,
                grouped_out_path,
                res.get("dataset_out_dir"),
            )

        if (
            grouped_df is None
            or not isinstance(grouped_df, pd.DataFrame)
            or grouped_df.empty
            or not grouped_split_order
            or not grouped_metric_order
            or grouped_out_path is None
        ):
            continue

        split_label_map = _build_forest_split_label_map(grouped_split_order)
        effect_xlabel = _resolve_consistency_effect_xlabel(
            run_effect,
            title_dataset_name,
            grouped_out_path,
        )
        variability_xlabel_x = _resolve_consistency_variability_xlabel_x(
            title_dataset_name,
            grouped_out_path,
            res.get("dataset_out_dir"),
        )
        metric_ylabel_x = _resolve_consistency_metric_ylabel_x(
            title_dataset_name,
            grouped_out_path,
            res.get("dataset_out_dir"),
        )
        plot_run_consistency_forest(
            run_summary_df=grouped_df,
            out_path=grouped_out_path,
            run_effect=str(run_effect),
            center=str(run_effect),
            interval="iqr",
            splits=grouped_split_order,
            n_boot=2000,
            random_seed=2026,
            dpi=int(dpi),
            cluster_span=GROUPED_CONSISTENCY_CLUSTER_SPAN,
            box_width=GROUPED_CONSISTENCY_BOX_WIDTH,
            split_label_overrides=split_label_map,
            metric_order=grouped_metric_order,
            left_margin=0.26,
            effect_xlabel=effect_xlabel,
            variability_xlabel_x=variability_xlabel_x,
            metric_ylabel_x=metric_ylabel_x,
            effect_xlim=effect_xlim,
            variability_xlim=variability_xlim,
            metric_separator_grid=True,
            suptitle=_build_grouped_consistency_suptitle(title_dataset_name),
            show_legend=bool(grouped_show_legend),
            legend_position="bottom",
            font_scale=GROUPED_CONSISTENCY_FONT_SCALE,
            row_height=GROUPED_CONSISTENCY_ROW_HEIGHT,
            fig_width=GROUPED_CONSISTENCY_FIG_WIDTH,
            point_size=GROUPED_CONSISTENCY_POINT_SIZE,
            save_tight=True,
        )
        rewritten_paths.append(Path(grouped_out_path).expanduser().resolve())
    return rewritten_paths


def _plot_rq2_grouped_delta_forest(
    pair_detail_df,
    split,
    out_path,
    dataset_name,
    left_label,
    right_label,
    dpi=300,
):
    if pair_detail_df is None or pair_detail_df.empty:
        return None

    split_key = _normalize_split(split)
    sdf = pair_detail_df[pair_detail_df["split"].astype(str).str.lower() == split_key].copy()
    if sdf.empty:
        warnings.warn(f"No pair-detail rows available for RQ2 grouped forest split={split_key}.", RuntimeWarning)
        return None

    sdf["metric"] = sdf["metric"].astype(str)
    sdf["delta_effect"] = pd.to_numeric(sdf["delta_effect"], errors="coerce")
    sdf = sdf[np.isfinite(sdf["delta_effect"].to_numpy(dtype=np.float64))].copy()
    if sdf.empty:
        warnings.warn(f"No finite pair deltas for RQ2 grouped forest split={split_key}.", RuntimeWarning)
        return None

    # Keep deployment/throughput out of the grouped forest x-range so quality/trade-off
    # metrics remain readable; deployment is already represented in the Pareto plot.
    excluded_metric_aliases = {
        "inferencefps",
        "inference_fps",
        "fps",
        "inferencetimems",
        "inference_time_ms",
        "latency",
        "latencyms",
        "fid",
        "kid",
    }
    drop_mask = sdf["metric"].astype(str).str.lower().isin(excluded_metric_aliases)
    n_dropped = int(np.sum(drop_mask.to_numpy(dtype=bool)))
    if n_dropped > 0:
        warnings.warn(
            f"Excluded {n_dropped} runtime/FID/KID metric row(s) from RQ2 grouped forest.",
            RuntimeWarning,
        )
        sdf = sdf[~drop_mask].copy()
    if sdf.empty:
        warnings.warn(
            f"No rows left for RQ2 grouped forest split={split_key} after runtime exclusion.",
            RuntimeWarning,
        )
        return None

    sdf["family"] = sdf["metric"].map(_rq2_metric_family)
    metric_order = _order_metrics_like_method(sdf["metric"].astype(str).tolist())
    metric_rank = {metric: idx for idx, metric in enumerate(metric_order)}
    sdf["_family_rank"] = sdf["family"].astype(str).map(
        lambda f: RQ2_FAMILY_ORDER.index(f) if f in RQ2_FAMILY_ORDER else 99
    )
    sdf["_metric_rank"] = sdf["metric"].astype(str).map(lambda m: metric_rank.get(str(m), len(metric_rank)))
    sdf = sdf.sort_values(["_family_rank", "_metric_rank", "metric", "pair_key"], kind="mergesort").reset_index(drop=True)
    sdf = sdf.drop(columns=["_family_rank", "_metric_rank"])

    labels = []
    y = np.arange(len(metric_order), dtype=np.float64)
    family_by_metric = {}
    for metric in metric_order:
        g = sdf[sdf["metric"].astype(str) == str(metric)]
        if g.empty:
            family_by_metric[str(metric)] = _rq2_metric_family(metric)
        else:
            family_by_metric[str(metric)] = str(g["family"].iloc[0])
        labels.append(f"{family_by_metric[str(metric)]} | {_metric_symbol_label(metric)}")

    fig_h = max(5.0, 0.43 * len(metric_order) + 1.8)
    fig_w = 12.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    box_color = "#4C78A8"
    edge_color = "#2F4B7C"
    rng = np.random.default_rng(2026)

    x_vals = []
    for yi, metric in enumerate(metric_order):
        g = sdf[sdf["metric"].astype(str) == str(metric)]
        vals = pd.to_numeric(g["delta_effect"], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue

        bp = ax.boxplot(
            [vals],
            positions=[float(yi)],
            vert=False,
            widths=0.56,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
        )
        for box in bp.get("boxes", []):
            box.set(facecolor=box_color, alpha=0.28, edgecolor=edge_color, linewidth=1.15)
        for whisker in bp.get("whiskers", []):
            whisker.set(color=edge_color, linewidth=1.0)
        for cap in bp.get("caps", []):
            cap.set(color=edge_color, linewidth=1.0)
        for median in bp.get("medians", []):
            median.set(color=edge_color, linewidth=1.4)

        jitter = rng.uniform(-0.12, 0.12, size=vals.size)
        ax.scatter(
            vals,
            np.full(vals.size, float(yi), dtype=np.float64) + jitter,
            color=box_color,
            edgecolors="white",
            linewidths=0.25,
            s=20,
            alpha=0.78,
            zorder=3,
        )
        x_vals.extend(vals.tolist())

    x_vals = [x for x in x_vals if math.isfinite(x)]
    x_min = min(x_vals) if x_vals else -1.0
    x_max = max(x_vals) if x_vals else 1.0
    pad = max(0.08 * (x_max - x_min + 1e-9), 0.03)

    ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.7, len(metric_order) - 0.3)
    ax.invert_yaxis()
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_xlabel("ΔGeo−Ret (direction-aligned, + favors GeoGainNet)")
    ax.set_ylabel("Metric (grouped by family)")
    ax.set_title(
        f"RQ2 grouped model deltas with paired boxplots ({dataset_name}, {split_key.upper()})",
        fontsize=11,
    )
    fig.text(0.5, 0.01, RQ2_SIGN_CAVEAT_TEXT, ha="center", va="bottom", fontsize=9)

    ax.grid(True, axis="x", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            markersize=8,
            markerfacecolor=box_color,
            markeredgecolor=edge_color,
            alpha=0.55,
            label=f"{dataset_name} box (IQR/median)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=5,
            markerfacecolor=box_color,
            markeredgecolor="white",
            label=f"{dataset_name} paired runs (jittered)",
        ),
    ]
    ax.legend(handles=legend_handles, loc="best", fontsize=8, frameon=True)

    fig.tight_layout(rect=[0.0, 0.03, 1.0, 1.0])

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _plot_rq2_grouped_delta_forest_multi_dataset(
    dataset_results,
    split,
    out_path,
    left_label,
    right_label,
    dpi=300,
    dataset_name_order=None,
):
    if not dataset_results:
        return None

    split_key = _normalize_split(split)
    selected_name_order = []
    if dataset_name_order:
        selected_name_order = [str(name).strip() for name in dataset_name_order if str(name).strip()]
        selected_name_order = [name for name in selected_name_order if name]
        selected_name_order = [name.lower() for name in selected_name_order]

    prepared = []
    for idx, res in enumerate(dataset_results, start=1):
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if selected_name_order and dataset_name.lower() not in selected_name_order:
            continue

        pair_df = res.get("rq2_pair_detail_df")
        if pair_df is None or not isinstance(pair_df, pd.DataFrame) or pair_df.empty:
            continue

        sdf = pair_df[pair_df["split"].astype(str).str.lower() == split_key].copy()
        if sdf.empty:
            continue
        sdf["metric"] = sdf["metric"].astype(str)
        sdf["delta_effect"] = pd.to_numeric(sdf["delta_effect"], errors="coerce")
        sdf = sdf[np.isfinite(sdf["delta_effect"].to_numpy(dtype=np.float64))].copy()
        if sdf.empty:
            continue

        excluded_metric_aliases = {
            "inferencefps",
            "inference_fps",
            "fps",
            "inferencetimems",
            "inference_time_ms",
            "latency",
            "latencyms",
            "fid",
            "kid",
        }
        sdf = sdf[~sdf["metric"].astype(str).str.lower().isin(excluded_metric_aliases)].copy()
        if sdf.empty:
            continue

        sdf["family"] = sdf["metric"].map(_rq2_metric_family)
        prepared.append((dataset_name, sdf))

    if not prepared:
        warnings.warn(
            f"No usable pair-detail rows for cross-dataset grouped forest split={split_key}.",
            RuntimeWarning,
        )
        return None

    name_to_idx = {name.lower(): idx for idx, (name, _) in enumerate(prepared)}
    if selected_name_order:
        ordered_names = [name for name in selected_name_order if name in name_to_idx]
        dataset_order = [prepared[name_to_idx[name]][0] for name in ordered_names]
        dataset_order.extend([name for name, _ in prepared if name not in dataset_order])
    else:
        dataset_order = [name for name, _ in prepared]

    merged_metrics = []
    family_map = {}
    dfs_by_dataset = {}
    for dataset_name, sdf in prepared:
        dfs_by_dataset[dataset_name] = sdf
        merged_metrics.extend(sdf["metric"].astype(str).tolist())
        for metric in sdf["metric"].astype(str).tolist():
            family_map.setdefault(str(metric), _rq2_metric_family(metric))

    reference_metric_order = _resolve_grouped_reference_metric_order(
        dataset_results,
        preferred_dataset="real",
    )
    metric_order = _order_metrics_like_grouped_reference(
        merged_metrics,
        reference_metric_order=reference_metric_order,
    )
    if not metric_order:
        return None

    labels = [
        f"{family_map.get(str(metric), _rq2_metric_family(metric))} | {_metric_symbol_label(metric)}"
        for metric in metric_order
    ]
    metric_row_gap = 1.42
    y_base = np.arange(len(metric_order), dtype=np.float64) * metric_row_gap

    n_datasets = max(1, len(dataset_order))
    offset_span = min(0.86, 0.28 * n_datasets)
    offset_step = (offset_span / max(1, n_datasets - 1)) if n_datasets > 1 else 0.0
    box_width = min(0.34, 0.98 / max(1, n_datasets))

    dataset_colors = {}
    for i, dataset_name in enumerate(dataset_order):
        dlow = str(dataset_name).strip().lower()
        if dlow == "echonet":
            dataset_colors[dataset_name] = "#2E8B57"  # green
        elif dlow == "real":
            dataset_colors[dataset_name] = "#F58518"  # orange
        else:
            palette = plt.get_cmap("Set2")
            dataset_colors[dataset_name] = palette(i % 8)
    rng = np.random.default_rng(2026)

    fig_h = max(7.0, RQ2_CROSS_DELTA_ROW_HEIGHT * len(metric_order) + 2.6)
    fig_w = RQ2_CROSS_DELTA_FIG_WIDTH
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    x_vals = []
    for mi, metric in enumerate(metric_order):
        for di, dataset_name in enumerate(dataset_order):
            sdf = dfs_by_dataset.get(dataset_name)
            if sdf is None or sdf.empty:
                continue
            vals = pd.to_numeric(
                sdf[sdf["metric"].astype(str) == str(metric)]["delta_effect"],
                errors="coerce",
            ).to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            offset = (float(di) - 0.5 * float(n_datasets - 1)) * float(offset_step)
            y_pos = float(y_base[mi]) + offset
            color = dataset_colors.get(dataset_name, "#4C78A8")

            bp = ax.boxplot(
                [vals],
                positions=[y_pos],
                vert=False,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for box in bp.get("boxes", []):
                box.set(facecolor=color, alpha=0.30, edgecolor=color, linewidth=1.35)
            for whisker in bp.get("whiskers", []):
                whisker.set(color=color, linewidth=1.25)
            for cap in bp.get("caps", []):
                cap.set(color=color, linewidth=1.25)
            for median in bp.get("medians", []):
                median.set(color=color, linewidth=1.75)

            jitter = rng.uniform(-0.36 * box_width, 0.36 * box_width, size=vals.size)
            ax.scatter(
                vals,
                np.full(vals.size, y_pos, dtype=np.float64) + jitter,
                color=color,
                edgecolors="white",
                linewidths=0.35,
                s=26,
                alpha=0.84,
                zorder=3,
            )
            x_vals.extend(vals.tolist())

    x_vals = [x for x in x_vals if math.isfinite(x)]
    x_min = min(x_vals) if x_vals else -1.0
    x_max = max(x_vals) if x_vals else 1.0
    pad = max(0.08 * (x_max - x_min + 1e-9), 0.03)

    ax.axvline(0.0, color="#444444", linewidth=1.15, linestyle="--", zorder=1)
    ax.set_yticks(y_base)
    ax.set_yticklabels(labels, fontsize=RQ2_CROSS_DELTA_YTICK_FONTSIZE)
    ax.set_ylim(-0.9, (len(metric_order) - 1) * metric_row_gap + 0.9)
    ax.invert_yaxis()
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_xlabel(
        r"$\Delta_{\mathrm{Geo-Ret}}$ "
        "(direction-aligned, + favors GeoGainNet)",
        fontsize=RQ2_CROSS_DELTA_AXIS_LABEL_FONTSIZE,
        labelpad=8,
    )
    ax.set_ylabel("Metric", fontsize=RQ2_CROSS_DELTA_AXIS_LABEL_FONTSIZE, labelpad=28)
    ax.set_title(
        "Cross-Run Metric Deltas (on Test Sets)",
        fontsize=RQ2_CROSS_DELTA_TITLE_FONTSIZE,
        fontweight="bold",
        pad=12,
    )

    # Draw row separators between metrics (not through within-metric dataset offsets).
    if len(metric_order) > 1:
        separators = y_base[:-1] + 0.5 * metric_row_gap
        for y_sep in separators:
                ax.axhline(float(y_sep), color="#D3D3D3", linewidth=0.95, linestyle="-", alpha=0.9, zorder=1)

    ax.grid(True, axis="x", alpha=0.30, linewidth=0.95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=RQ2_CROSS_DELTA_XTICK_FONTSIZE)
    ax.tick_params(axis="y", labelsize=RQ2_CROSS_DELTA_YTICK_FONTSIZE)

    legend_handles = []
    preferred_legend_order = [
        ("real", "Real Dataset"),
        ("echonet", "EchoNet Dataset"),
    ]
    present_by_key = {
        str(name).strip().lower(): str(name)
        for name in dataset_order
        if str(name).strip()
    }
    for key, label in preferred_legend_order:
        present_name = present_by_key.get(key)
        if present_name is None:
            continue
        color = dataset_colors.get(present_name, "#4C78A8")
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="None",
                markersize=11,
                markerfacecolor=color,
                markeredgecolor=color,
                alpha=0.60,
                label=label,
            )
        )
    if not legend_handles:
        for dataset_name in dataset_order:
            color = dataset_colors.get(dataset_name, "#4C78A8")
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="s",
                    linestyle="None",
                    markersize=11,
                    markerfacecolor=color,
                    markeredgecolor=color,
                    alpha=0.60,
                    label=str(dataset_name),
                )
            )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="best",
            fontsize=RQ2_CROSS_DELTA_LEGEND_FONTSIZE,
            frameon=True,
            ncol=1,
        )

    fig.tight_layout(rect=[0.0, 0.025, 1.0, 1.0])
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def _plot_efficiency_run_consistency_forest_multi_dataset(
    dataset_results,
    split,
    out_path,
    left_label,
    right_label,
    metric_aliases,
    x_label,
    title,
    metric_display_name,
    dpi=300,
    dataset_name_order=None,
):
    if not dataset_results:
        return None

    split_key = _normalize_split(split)
    selected_name_order = []
    if dataset_name_order:
        selected_name_order = [str(name).strip() for name in dataset_name_order if str(name).strip()]
        selected_name_order = [name.lower() for name in selected_name_order if name]

    metric_norm_aliases = {
        _normalize_key_for_match(metric_alias)
        for metric_alias in (metric_aliases or [])
        if str(metric_alias).strip()
    }
    if not metric_norm_aliases:
        return None
    prepared = []
    for idx, res in enumerate(dataset_results, start=1):
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if selected_name_order and dataset_name.lower() not in selected_name_order:
            continue

        pair_df = res.get("rq2_efficiency_pair_detail_df")
        if pair_df is None or not isinstance(pair_df, pd.DataFrame) or pair_df.empty:
            pair_df = res.get("rq2_pair_detail_df")
        if pair_df is None or not isinstance(pair_df, pd.DataFrame) or pair_df.empty:
            continue

        sdf = pair_df.copy()
        if "split" in sdf.columns:
            sdf = sdf[sdf["split"].astype(str).str.lower() == split_key].copy()
        if sdf.empty:
            continue

        sdf["metric"] = sdf["metric"].astype(str)
        sdf["metric_norm"] = sdf["metric"].map(_normalize_key_for_match)
        sdf = sdf[sdf["metric_norm"].isin(metric_norm_aliases)].copy()
        if sdf.empty:
            continue

        sdf["left_value"] = pd.to_numeric(sdf["left_value"], errors="coerce")
        sdf["right_value"] = pd.to_numeric(sdf["right_value"], errors="coerce")
        sdf = sdf[np.isfinite(sdf["left_value"]) & np.isfinite(sdf["right_value"])].copy()
        if sdf.empty:
            continue

        prepared.append((dataset_name, sdf))

    if not prepared:
        warnings.warn(
            f"No usable {metric_display_name} rows for cross-dataset efficiency forest split={split_key}.",
            RuntimeWarning,
        )
        return None

    name_to_idx = {name.lower(): idx for idx, (name, _) in enumerate(prepared)}
    if selected_name_order:
        ordered_names = [name for name in selected_name_order if name in name_to_idx]
        dataset_order = [prepared[name_to_idx[name]][0] for name in ordered_names]
        dataset_order.extend([name for name, _ in prepared if name not in dataset_order])
    else:
        dataset_order = [name for name, _ in prepared]

    dfs_by_dataset = {name: sdf for name, sdf in prepared}
    group_order = []
    group_values = {}
    group_color = {}
    for dataset_name in dataset_order:
        sdf = dfs_by_dataset.get(dataset_name)
        if sdf is None or sdf.empty:
            continue

        ds_display = str(dataset_name).strip()
        if ds_display.lower() == "echonet":
            ds_display = "EchoNet"
        elif ds_display.lower() == "real":
            ds_display = "Real"

        left_group = f"{_canonical_display_label(left_label)} + {ds_display}"
        right_group = f"{_canonical_display_label(right_label)} + {ds_display}"
        for gname in (left_group, right_group):
            if gname not in group_order:
                group_order.append(gname)
                group_values[gname] = []

        # Keep the same color language as grouped consistency plots.
        if ds_display.lower() == "real":
            group_color[left_group] = "#54A24B"   # green
            group_color[right_group] = "#E45756"  # red
        elif ds_display.lower() == "echonet":
            group_color[left_group] = "#72B7B2"   # teal
            group_color[right_group] = "#B279A2"  # purple
        else:
            group_color[left_group] = "#4C78A8"
            group_color[right_group] = "#F58518"

        left_vals = pd.to_numeric(sdf["left_value"], errors="coerce").to_numpy(dtype=np.float64)
        right_vals = pd.to_numeric(sdf["right_value"], errors="coerce").to_numpy(dtype=np.float64)
        left_vals = left_vals[np.isfinite(left_vals)]
        right_vals = right_vals[np.isfinite(right_vals)]
        if left_vals.size > 0:
            group_values[left_group].extend(left_vals.tolist())
        if right_vals.size > 0:
            group_values[right_group].extend(right_vals.tolist())

    plotted_groups = [g for g in group_order if len(group_values.get(g, [])) > 0]
    if not plotted_groups:
        warnings.warn(
            f"Unable to assemble rows for cross-dataset efficiency forest split={split_key}.",
            RuntimeWarning,
        )
        return None

    rng = np.random.default_rng(2026)
    y = np.arange(len(plotted_groups), dtype=np.float64)
    fig_w = 11.6
    fig_h = max(4.8, 0.95 * len(plotted_groups) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    all_vals = []
    box_width = 0.52
    for yi, gname in enumerate(plotted_groups):
        vals = np.asarray(group_values.get(gname, []), dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        all_vals.extend(vals.tolist())
        color = group_color.get(gname, "#4C78A8")

        bp = ax.boxplot(
            [vals],
            positions=[float(yi)],
            vert=False,
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
        )
        for box in bp.get("boxes", []):
            box.set(facecolor=color, alpha=0.28, edgecolor=color, linewidth=1.2)
        for whisker in bp.get("whiskers", []):
            whisker.set(color=color, linewidth=1.0)
        for cap in bp.get("caps", []):
            cap.set(color=color, linewidth=1.0)
        for med in bp.get("medians", []):
            med.set(color=color, linewidth=1.4)

        jitter = rng.uniform(-0.36 * box_width, 0.36 * box_width, size=vals.size)
        ax.scatter(
            vals,
            np.full(vals.size, float(yi), dtype=np.float64) + jitter,
            color=color,
            edgecolors="white",
            linewidths=0.25,
            s=35,
            alpha=0.78,
            zorder=3,
        )

    all_vals = [v for v in all_vals if math.isfinite(v)]
    x_min = min(all_vals) if all_vals else 0.0
    x_max = max(all_vals) if all_vals else 1.0
    pad = max(0.08 * (x_max - x_min + 1e-9), 0.05)
    x_left = 0.0
    x_right = x_max + pad
    if not math.isfinite(x_right) or x_right <= x_left:
        x_right = x_left + 1.0

    ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(plotted_groups)
    ax.invert_yaxis()
    ax.set_xlim(x_left, x_right)
    ax.set_xlabel(str(x_label), fontsize=THESIS_AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("Model + Dataset", fontsize=THESIS_AXIS_LABEL_FONTSIZE)
    fig.suptitle(str(title), fontsize=THESIS_SUPTITLE_FONTSIZE, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(True, axis="x", alpha=0.26)
    ax.grid(True, axis="y", alpha=0.30, linewidth=0.8, color="#D3D3D3")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=THESIS_TICK_FONTSIZE)

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _plot_fps_run_consistency_forest_multi_dataset(
    dataset_results,
    split,
    out_path,
    left_label,
    right_label,
    dpi=300,
    dataset_name_order=None,
):
    return _plot_efficiency_run_consistency_forest_multi_dataset(
        dataset_results=dataset_results,
        split=split,
        out_path=out_path,
        left_label=left_label,
        right_label=right_label,
        metric_aliases=("InferenceFPS", "fps"),
        x_label=f"Run-level {_metric_symbol_label('InferenceFPS')}",
        title=f"Cross-Run {_metric_symbol_label('InferenceFPS')}",
        metric_display_name=_metric_symbol_label("InferenceFPS"),
        dpi=dpi,
        dataset_name_order=dataset_name_order,
    )


def _plot_inference_time_ms_run_consistency_forest_multi_dataset(
    dataset_results,
    split,
    out_path,
    left_label,
    right_label,
    dpi=300,
    dataset_name_order=None,
):
    return _plot_efficiency_run_consistency_forest_multi_dataset(
        dataset_results=dataset_results,
        split=split,
        out_path=out_path,
        left_label=left_label,
        right_label=right_label,
        metric_aliases=("InferenceTimeMs", "inference_time_ms", "latency_ms", "latency"),
        x_label=f"Run-level {_metric_symbol_label('InferenceTimeMs')} (ms/frame, lower is better)",
        title=f"Cross-Run {_metric_symbol_label('InferenceTimeMs')} (ms/frame)",
        metric_display_name=_metric_symbol_label("InferenceTimeMs"),
        dpi=dpi,
        dataset_name_order=dataset_name_order,
    )


def _plot_rq2_anatomy_metric_boxplots_multi_dataset(
    dataset_results,
    split,
    out_path,
    left_label,
    right_label,
    dpi=300,
    dataset_name_order=None,
):
    if not dataset_results:
        return None

    split_key = _normalize_split(split)
    metric_order = [str(m) for m in RQ2_ANATOMY_BOXPLOT_METRICS]
    metric_norm_map = {_normalize_key_for_match(metric): metric for metric in metric_order}

    selected_name_order = []
    if dataset_name_order:
        selected_name_order = [str(name).strip() for name in dataset_name_order if str(name).strip()]
        selected_name_order = [name.lower() for name in selected_name_order if name]

    prepared = []
    used_effect_fallback = False
    for idx, res in enumerate(dataset_results, start=1):
        if not isinstance(res, dict):
            continue
        dataset_name = str(res.get("dataset_name", "")).strip() or f"dataset_{idx:02d}"
        if selected_name_order and dataset_name.lower() not in selected_name_order:
            continue

        dataset_frames = []
        raw_metric_norms = set()

        supplemental_df = res.get("rq2_supplemental_pair_detail_df")
        if supplemental_df is not None and isinstance(supplemental_df, pd.DataFrame) and not supplemental_df.empty:
            rdf = supplemental_df.copy()
            if "split" in rdf.columns:
                rdf = rdf[rdf["split"].astype(str).str.lower() == split_key].copy()
            if not rdf.empty:
                rdf["metric"] = rdf["metric"].astype(str)
                rdf["metric_norm"] = rdf["metric"].map(_normalize_key_for_match)
                rdf = rdf[rdf["metric_norm"].isin(set(metric_norm_map.keys()))].copy()
            if not rdf.empty:
                left_col = "left_raw_value" if "left_raw_value" in rdf.columns else "left_value"
                right_col = "right_raw_value" if "right_raw_value" in rdf.columns else "right_value"
                rdf["left_plot_value"] = pd.to_numeric(rdf[left_col], errors="coerce")
                rdf["right_plot_value"] = pd.to_numeric(rdf[right_col], errors="coerce")
                rdf = rdf[np.isfinite(rdf["left_plot_value"]) & np.isfinite(rdf["right_plot_value"])].copy()
                if not rdf.empty:
                    rdf["metric"] = rdf["metric_norm"].map(lambda n: metric_norm_map.get(str(n), str(n)))
                    raw_metric_norms = set(rdf["metric_norm"].astype(str).tolist())
                    dataset_frames.append(
                        rdf[["metric", "metric_norm", "left_plot_value", "right_plot_value"]].copy()
                    )

        pair_df = res.get("rq2_pair_detail_df")
        if pair_df is not None and isinstance(pair_df, pd.DataFrame) and not pair_df.empty:
            sdf = pair_df.copy()
            if "split" in sdf.columns:
                sdf = sdf[sdf["split"].astype(str).str.lower() == split_key].copy()
            if not sdf.empty:
                sdf["metric"] = sdf["metric"].astype(str)
                sdf["metric_norm"] = sdf["metric"].map(_normalize_key_for_match)
                sdf = sdf[sdf["metric_norm"].isin(set(metric_norm_map.keys()))].copy()
            if raw_metric_norms:
                sdf = sdf[~sdf["metric_norm"].isin(raw_metric_norms)].copy()
            if not sdf.empty:
                sdf["left_plot_value"] = pd.to_numeric(sdf["left_value"], errors="coerce")
                sdf["right_plot_value"] = pd.to_numeric(sdf["right_value"], errors="coerce")
                sdf = sdf[np.isfinite(sdf["left_plot_value"]) & np.isfinite(sdf["right_plot_value"])].copy()
                if not sdf.empty:
                    used_effect_fallback = True
                    sdf["metric"] = sdf["metric_norm"].map(lambda n: metric_norm_map.get(str(n), str(n)))
                    dataset_frames.append(
                        sdf[["metric", "metric_norm", "left_plot_value", "right_plot_value"]].copy()
                    )

        if not dataset_frames:
            continue
        sdf = pd.concat(dataset_frames, axis=0, ignore_index=True)
        if sdf.empty:
            continue
        prepared.append((dataset_name, sdf))

    if not prepared:
        warnings.warn(
            f"No usable anatomy rows for cross-dataset anatomy boxplots split={split_key}.",
            RuntimeWarning,
        )
        return None
    if used_effect_fallback:
        warnings.warn(
            "Some anatomy metrics were missing raw test-metric values; "
            "falling back to run-level effect values for those rows.",
            RuntimeWarning,
        )

    name_to_idx = {name.lower(): idx for idx, (name, _) in enumerate(prepared)}
    if selected_name_order:
        ordered_names = [name for name in selected_name_order if name in name_to_idx]
        dataset_order = [prepared[name_to_idx[name]][0] for name in ordered_names]
        dataset_order.extend([name for name, _ in prepared if name not in dataset_order])
    else:
        dataset_order = [name for name, _ in prepared]

    dfs_by_dataset = {name: sdf for name, sdf in prepared}
    group_order = []
    group_color = {}
    metric_group_values = {metric: {} for metric in metric_order}

    for dataset_name in dataset_order:
        sdf = dfs_by_dataset.get(dataset_name)
        if sdf is None or sdf.empty:
            continue

        ds_display = str(dataset_name).strip()
        if ds_display.lower() == "echonet":
            ds_display = "Echonet"
        elif ds_display.lower() == "real":
            ds_display = "Real"

        left_group = f"{_canonical_display_label(left_label)} + {ds_display}"
        right_group = f"{_canonical_display_label(right_label)} + {ds_display}"
        for gname in (left_group, right_group):
            if gname not in group_order:
                group_order.append(gname)

        if ds_display.lower() == "real":
            group_color[left_group] = "#54A24B"
            group_color[right_group] = "#E45756"
        elif ds_display.lower() == "echonet":
            group_color[left_group] = "#72B7B2"
            group_color[right_group] = "#B279A2"
        else:
            group_color[left_group] = "#4C78A8"
            group_color[right_group] = "#F58518"

        for metric in metric_order:
            metric_norm = _normalize_key_for_match(metric)
            g = sdf[sdf["metric_norm"] == metric_norm].copy()
            if g.empty:
                continue

            left_vals = pd.to_numeric(g["left_plot_value"], errors="coerce").to_numpy(dtype=np.float64)
            right_vals = pd.to_numeric(g["right_plot_value"], errors="coerce").to_numpy(dtype=np.float64)
            left_vals = left_vals[np.isfinite(left_vals)]
            right_vals = right_vals[np.isfinite(right_vals)]

            if left_vals.size > 0:
                metric_group_values[metric].setdefault(left_group, []).extend(left_vals.tolist())
            if right_vals.size > 0:
                metric_group_values[metric].setdefault(right_group, []).extend(right_vals.tolist())

    plotted_groups = [
        g
        for g in group_order
        if any(len(metric_group_values.get(metric, {}).get(g, [])) > 0 for metric in metric_order)
    ]
    if not plotted_groups:
        warnings.warn(
            f"Unable to assemble model+dataset groups for anatomy boxplots split={split_key}.",
            RuntimeWarning,
        )
        return None

    plotted_metrics = [
        metric
        for metric in metric_order
        if any(len(metric_group_values.get(metric, {}).get(g, [])) > 0 for g in plotted_groups)
    ]
    if not plotted_metrics:
        warnings.warn(
            f"No finite anatomy values available for cross-dataset anatomy boxplots split={split_key}.",
            RuntimeWarning,
        )
        return None

    n_metrics = len(plotted_metrics)
    n_groups = len(plotted_groups)
    fig_w = RQ2_ANATOMY_BOXPLOT_FIG_WIDTH
    fig_h = max(
        6.1,
        RQ2_ANATOMY_BOXPLOT_ROW_HEIGHT * n_metrics + RQ2_ANATOMY_BOXPLOT_BASE_HEIGHT,
    )
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_axisbelow(True)

    if n_groups == 1:
        y_offsets = np.array([0.0], dtype=np.float64)
        box_width = 0.28
    else:
        box_width = min(0.20, 0.88 / max(1, n_groups))
        min_center_gap = max(0.23, 1.25 * box_width)
        cluster_span = min(0.96, min_center_gap * (n_groups - 1))
        y_offsets = np.linspace(
            -0.5 * cluster_span,
            0.5 * cluster_span,
            num=n_groups,
            dtype=np.float64,
        )
    dot_jitter = max(0.006, 0.11 * box_width)
    rng = np.random.default_rng(2026)
    metric_positions = np.arange(n_metrics, dtype=np.float64)

    x_vals = []
    for mi, metric in enumerate(plotted_metrics):
        for gi, gname in enumerate(plotted_groups):
            vals = np.asarray(metric_group_values.get(metric, {}).get(gname, []), dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue

            y_pos = float(metric_positions[mi] + y_offsets[gi])
            color = group_color.get(gname, "#4C78A8")
            bp = ax.boxplot(
                [vals],
                positions=[y_pos],
                vert=False,
                widths=box_width,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
            )
            for box in bp.get("boxes", []):
                box.set(facecolor=color, alpha=0.30, edgecolor=color, linewidth=1.6)
            for whisker in bp.get("whiskers", []):
                whisker.set(color=color, linewidth=1.45)
            for cap in bp.get("caps", []):
                cap.set(color=color, linewidth=1.45)
            for med in bp.get("medians", []):
                med.set(color=color, linewidth=2.1)

            yj = y_pos + rng.normal(0.0, dot_jitter, size=vals.size)
            ax.scatter(
                vals,
                yj,
                color=color,
                edgecolors="white",
                linewidths=0.45,
                s=36,
                alpha=0.78,
                zorder=3,
            )
            x_vals.extend(vals.tolist())

    if split_key == "test":
        ax.set_xlim(0.0, 1.05)
        ax.set_xticks(np.linspace(0.0, 1.0, 6))
    else:
        x_vals = [v for v in x_vals if math.isfinite(v)]
        x_min = min(x_vals) if x_vals else 0.0
        x_max = max(x_vals) if x_vals else 1.0
        pad = max(0.06 * (x_max - x_min + 1e-9), 0.02)
        if not math.isfinite(x_min) or not math.isfinite(x_max) or x_max <= x_min:
            x_min, x_max = 0.0, 1.0
        ax.set_xlim(x_min - pad, x_max + pad)

    ax.set_yticks(metric_positions)
    ax.set_yticklabels([_metric_symbol_label(metric) for metric in plotted_metrics])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Raw run-level metric value",
        fontsize=RQ2_ANATOMY_BOXPLOT_AXIS_LABEL_FONTSIZE,
        labelpad=8,
    )
    ax.set_ylabel(
        "Metric",
        fontsize=RQ2_ANATOMY_BOXPLOT_AXIS_LABEL_FONTSIZE,
        labelpad=10,
    )

    if n_metrics > 1:
        separators = np.arange(0.5, float(n_metrics) - 0.5, 1.0, dtype=np.float64)
        for y_sep in separators:
            ax.axhline(float(y_sep), color="#D3D3D3", linewidth=0.95, linestyle="-", alpha=0.9, zorder=1)

    ax.grid(True, axis="x", alpha=0.28, linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=RQ2_ANATOMY_BOXPLOT_TICK_FONTSIZE)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            markersize=RQ2_ANATOMY_BOXPLOT_LEGEND_MARKER_SIZE,
            markerfacecolor=group_color.get(gname, "#4C78A8"),
            markeredgecolor=group_color.get(gname, "#4C78A8"),
            alpha=0.65,
            label=str(gname),
        )
        for gname in plotted_groups
    ]
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            ncol=min(2, len(legend_handles)),
            frameon=True,
            fontsize=RQ2_ANATOMY_BOXPLOT_LEGEND_FONTSIZE,
            borderpad=0.55,
            columnspacing=1.55,
            handletextpad=0.65,
        )

    fig.suptitle(
        "Cross-Run Anatomy Metrics (on Test Sets)",
        fontsize=RQ2_ANATOMY_BOXPLOT_TITLE_FONTSIZE,
        fontweight="bold",
        y=0.975,
    )
    fig.tight_layout(rect=[0.0, 0.16, 1.0, 0.92])

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def _plot_rq2_split_slope_primary_metrics(
    pair_detail_df,
    split,
    primary_metrics,
    out_path,
    dataset_name,
    left_label,
    right_label,
    dpi=300,
):
    if pair_detail_df is None or pair_detail_df.empty:
        return None
    split_key = _normalize_split(split)
    sdf = pair_detail_df[pair_detail_df["split"].astype(str).str.lower() == split_key].copy()
    if sdf.empty:
        warnings.warn(f"No pair-detail rows for RQ2 slope plot split={split_key}.", RuntimeWarning)
        return None

    available = {str(m) for m in sdf["metric"].astype(str).tolist()}
    selected = []
    missing = []
    for metric in (primary_metrics or []):
        mt = str(metric).strip()
        if mt and mt in available and mt not in selected:
            selected.append(mt)
        elif mt and mt not in available:
            missing.append(mt)
    if missing:
        warnings.warn(
            "Dropping unavailable primary metrics for RQ2 slope plot: " + ", ".join(sorted(set(missing))),
            RuntimeWarning,
        )
    if not selected:
        warnings.warn("No primary metrics available for RQ2 slope plot.", RuntimeWarning)
        return None

    n_panels = len(selected)
    ncols = 2 if n_panels > 1 else 1
    nrows = int(math.ceil(float(n_panels) / float(ncols)))
    fig_w = 11.5 if ncols == 2 else 6.2
    fig_h = max(3.2, 2.7 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    axes_flat = axes.flatten()

    left_color = "#4C78A8"
    right_color = "#F58518"
    pos_color = "#2E8B57"
    neg_color = "#C44E52"
    tie_color = "#7A7A7A"

    for ax_idx, metric in enumerate(selected):
        ax = axes_flat[ax_idx]
        g = sdf[sdf["metric"].astype(str) == str(metric)].copy()
        if g.empty:
            ax.axis("off")
            continue
        g["left_value"] = pd.to_numeric(g["left_value"], errors="coerce")
        g["right_value"] = pd.to_numeric(g["right_value"], errors="coerce")
        g["delta_effect"] = pd.to_numeric(g["delta_effect"], errors="coerce")
        g = g[np.isfinite(g["left_value"]) & np.isfinite(g["right_value"]) & np.isfinite(g["delta_effect"])].copy()
        if g.empty:
            ax.axis("off")
            continue
        g = g.sort_values(["pair_key"], kind="mergesort").reset_index(drop=True)
        y_points = []
        n_pos = int(np.sum(g["delta_effect"].to_numpy(dtype=np.float64) > 0.0))
        n_pairs = int(len(g))
        for _, row in g.iterrows():
            lv = float(row["left_value"])
            rv = float(row["right_value"])
            delta = float(row["delta_effect"])
            color = pos_color if delta > 0.0 else neg_color if delta < 0.0 else tie_color
            ax.plot([0.0, 1.0], [lv, rv], color=color, linewidth=1.5, alpha=0.78, zorder=1)
            ax.scatter([0.0], [lv], color=left_color, s=20, zorder=3)
            ax.scatter([1.0], [rv], color=right_color, s=20, marker="s", zorder=3)
            y_points.extend([lv, rv])

        ax.set_xticks([0.0, 1.0])
        ax.set_xticklabels([left_label, right_label])
        ax.set_title(f"{metric} (Geo better pairs = {n_pos}/{n_pairs})", fontsize=10)
        ax.set_ylabel("Direction-adjusted score (+ better)")
        ax.grid(True, axis="y", alpha=0.25)
        _set_smart_ylim(ax, [metric], y_points)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for extra_idx in range(n_panels, len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    fig.suptitle(f"RQ2 paired split-level model slopes ({dataset_name}, {split_key.upper()})", fontsize=12)
    fig.text(0.5, 0.01, RQ2_SIGN_CAVEAT_TEXT, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 0.95])

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _resolve_path_from_manifest(manifest_path, raw_value):
    txt = str(raw_value).strip()
    if not txt:
        return None
    p = Path(txt)
    if p.is_absolute():
        return p.expanduser().resolve()
    return (Path(manifest_path).expanduser().resolve().parent / p).resolve()


def _load_image_for_panel(path):
    arr = plt.imread(str(path))
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def _plot_rq2_qualitative_panel(
    manifest_csv,
    dataset_names,
    out_path,
    strict=False,
    dpi=260,
):
    manifest_path = Path(manifest_csv).expanduser().resolve()
    if not manifest_path.is_file():
        msg = f"Qualitative manifest not found: {manifest_path}"
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning)
        return None

    df = pd.read_csv(manifest_path)
    missing = sorted(set(RQ2_QUAL_REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        msg = f"Qualitative manifest missing required columns {missing}: {manifest_path}"
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning)
        return None

    allowed = {str(d).strip().lower() for d in (dataset_names or [])}
    rows = []
    path_cols = [
        "bad_path",
        "reference_path",
        "retinex_path",
        "geo_path",
        "retinex_gain_map_path",
        "geo_gain_map_path",
        "target_gain_map_path",
    ]
    for _, row in df.iterrows():
        ds = str(row.get("dataset", "")).strip()
        if allowed and ds.lower() not in allowed:
            continue
        case_id = str(row.get("case_id", "")).strip() or "case"
        resolved = {}
        row_ok = True
        for col in path_cols:
            p = _resolve_path_from_manifest(manifest_path, row.get(col, ""))
            if p is None or (not p.is_file()):
                msg = f"Qualitative panel asset missing for dataset={ds}, case={case_id}, column={col}: {p}"
                if strict:
                    raise FileNotFoundError(msg)
                warnings.warn(msg, RuntimeWarning)
                row_ok = False
                break
            resolved[col] = p
        if row_ok:
            rows.append({"dataset": ds, "case_id": case_id, **resolved})

    if not rows:
        warnings.warn("No valid rows found for qualitative panel manifest.", RuntimeWarning)
        return None

    col_defs = [
        ("Bad input", "bad_path"),
        ("Good/reference", "reference_path"),
        ("Retinex corrected", "retinex_path"),
        ("Geo corrected", "geo_path"),
        ("Retinex gain map", "retinex_gain_map_path"),
        ("Geo gain map", "geo_gain_map_path"),
        ("Target/reference gain map", "target_gain_map_path"),
    ]

    nrows = len(rows)
    ncols = len(col_defs)
    fig_w = max(12.0, 2.4 * ncols)
    fig_h = max(4.0, 2.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h), squeeze=False)
    for r_idx, row in enumerate(rows):
        for c_idx, (title, key) in enumerate(col_defs):
            ax = axes[r_idx, c_idx]
            img = _load_image_for_panel(row[key])
            if img.ndim == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(title, fontsize=8)
            if c_idx == 0:
                ax.set_ylabel(f"{row['dataset']}\n{row['case_id']}", fontsize=8)
    fig.suptitle("RQ2 representative qualitative panel", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _load_profile_vector(path):
    p = Path(path).expanduser().resolve()
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, allow_pickle=False)
    elif suffix == ".npz":
        with np.load(p, allow_pickle=False) as obj:
            if "profile" in obj:
                arr = obj["profile"]
            elif "arr_0" in obj:
                arr = obj["arr_0"]
            else:
                keys = list(obj.keys())
                if not keys:
                    raise ValueError(f"NPZ profile file has no arrays: {p}")
                arr = obj[keys[0]]
    elif suffix in (".csv", ".txt"):
        arr = np.loadtxt(p, delimiter=",")
    elif suffix == ".json":
        payload = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            arr = np.asarray(payload, dtype=np.float64)
        elif isinstance(payload, dict):
            candidate = None
            for key in ("profile", "values", "data", "y"):
                if key in payload:
                    candidate = payload[key]
                    break
            if candidate is None:
                raise ValueError(f"JSON profile missing profile-like key: {p}")
            arr = np.asarray(candidate, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported JSON profile payload: {p}")
    else:
        raise ValueError(f"Unsupported profile file extension: {p}")
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError(f"Profile file has no finite values: {p}")
    return arr


def _plot_rq2_gain_profile_overlay(
    manifest_csv,
    dataset_names,
    out_path,
    strict=False,
    dpi=260,
):
    manifest_path = Path(manifest_csv).expanduser().resolve()
    if not manifest_path.is_file():
        msg = f"Gain-profile manifest not found: {manifest_path}"
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning)
        return None

    df = pd.read_csv(manifest_path)
    missing = sorted(set(RQ2_GAIN_PROFILE_REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        msg = f"Gain-profile manifest missing required columns {missing}: {manifest_path}"
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning)
        return None

    allowed = {str(d).strip().lower() for d in (dataset_names or [])}
    rows = []
    for _, row in df.iterrows():
        ds = str(row.get("dataset", "")).strip()
        if allowed and ds.lower() not in allowed:
            continue
        case_id = str(row.get("case_id", "")).strip() or "case"

        def _resolve_and_check(col_name):
            p = _resolve_path_from_manifest(manifest_path, row.get(col_name, ""))
            if p is None or not p.is_file():
                raise FileNotFoundError(f"{col_name} missing: {p}")
            return p

        try:
            target_p = _resolve_and_check("target_profile_path")
            ret_p = _resolve_and_check("retinex_profile_path")
            geo_p = _resolve_and_check("geo_profile_path")
            depth_p = None
            if "depth_axis_path" in df.columns:
                depth_raw = str(row.get("depth_axis_path", "")).strip()
                if depth_raw:
                    depth_p = _resolve_path_from_manifest(manifest_path, depth_raw)
                    if depth_p is not None and not depth_p.is_file():
                        raise FileNotFoundError(f"depth_axis_path missing: {depth_p}")
        except Exception as exc:
            msg = f"Gain-profile row skipped for dataset={ds}, case={case_id}: {exc}"
            if strict:
                raise
            warnings.warn(msg, RuntimeWarning)
            continue

        try:
            target = _load_profile_vector(target_p)
            ret = _load_profile_vector(ret_p)
            geo = _load_profile_vector(geo_p)
            depth = None
            if depth_p is not None and depth_p.is_file():
                depth = _load_profile_vector(depth_p)
        except Exception as exc:
            msg = f"Gain-profile load failed for dataset={ds}, case={case_id}: {exc}"
            if strict:
                raise
            warnings.warn(msg, RuntimeWarning)
            continue

        n = min(int(target.size), int(ret.size), int(geo.size))
        if depth is not None:
            n = min(n, int(depth.size))
        if n < 2:
            msg = f"Gain-profile row has too few points dataset={ds}, case={case_id}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue
        target = target[:n]
        ret = ret[:n]
        geo = geo[:n]
        if depth is not None:
            depth = depth[:n]
            if np.any(~np.isfinite(depth)):
                depth = np.linspace(0.0, 1.0, n, dtype=np.float64)
            else:
                dmin = float(np.min(depth))
                dmax = float(np.max(depth))
                if not math.isfinite(dmin) or not math.isfinite(dmax) or abs(dmax - dmin) < 1e-12:
                    depth = np.linspace(0.0, 1.0, n, dtype=np.float64)
                else:
                    depth = (depth - dmin) / (dmax - dmin)
        else:
            depth = np.linspace(0.0, 1.0, n, dtype=np.float64)
        rows.append(
            {
                "dataset": ds,
                "case_id": case_id,
                "depth": depth,
                "target": target,
                "retinex": ret,
                "geo": geo,
            }
        )

    if not rows:
        warnings.warn("No valid rows found for gain-profile manifest.", RuntimeWarning)
        return None

    nrows = len(rows)
    fig_h = max(3.5, 2.4 * nrows)
    fig, axes = plt.subplots(nrows, 1, figsize=(9.0, fig_h), squeeze=False)
    axes = axes.flatten()
    for idx, row in enumerate(rows):
        ax = axes[idx]
        ax.plot(row["depth"], row["target"], color="black", linewidth=2.0, label="Target/reference")
        ax.plot(row["depth"], row["retinex"], color="#4C78A8", linewidth=1.8, label="RetinexNet")
        ax.plot(row["depth"], row["geo"], color="#F58518", linewidth=1.8, label="GeoGainNet")
        ax.set_title(f"{row['dataset']} | {row['case_id']}", fontsize=9)
        ax.set_xlabel("Normalized depth")
        ax.set_ylabel("Gain/profile")
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(loc="best", fontsize=8)

    fig.suptitle("RQ2 gain-profile overlays", fontsize=12)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _build_model_metric_centers(
    across_merged_df,
    split,
    left_label,
    right_label,
    supplemental_center_lookup=None,
):
    supplemental_center_lookup = dict(supplemental_center_lookup or {})
    split_key = _normalize_split(split)
    out = {
        left_label: {},
        right_label: {},
    }
    if across_merged_df is not None and not across_merged_df.empty:
        sdf = across_merged_df[across_merged_df["split"].astype(str).str.lower() == split_key].copy()
        if not sdf.empty:
            left_col = f"across_run_center_{left_label}"
            right_col = f"across_run_center_{right_label}"
            for _, row in sdf.iterrows():
                metric = str(row.get("metric", ""))
                lv = pd.to_numeric(row.get(left_col), errors="coerce")
                rv = pd.to_numeric(row.get(right_col), errors="coerce")
                if pd.notna(lv) and math.isfinite(float(lv)):
                    out[left_label][metric] = float(lv)
                if pd.notna(rv) and math.isfinite(float(rv)):
                    out[right_label][metric] = float(rv)

    for (sp, metric), center_row in supplemental_center_lookup.items():
        if _normalize_split(sp) != split_key:
            continue
        lv = pd.to_numeric(center_row.get("left_center"), errors="coerce")
        rv = pd.to_numeric(center_row.get("right_center"), errors="coerce")
        if metric not in out[left_label] and pd.notna(lv) and math.isfinite(float(lv)):
            out[left_label][metric] = float(lv)
        if metric not in out[right_label] and pd.notna(rv) and math.isfinite(float(rv)):
            out[right_label][metric] = float(rv)

    return out


def _build_quality_efficiency_points(
    dataset_results,
    quality_metrics,
    efficiency_metric,
    left_label,
    right_label,
):
    rows = []
    for ds_res in dataset_results:
        ds_name = str(ds_res.get("dataset_name", "dataset"))
        model_adj = ds_res.get("model_metric_centers_adj", {})
        model_raw = ds_res.get("model_metric_centers_raw", {})
        for model in (left_label, right_label):
            adj_map = dict(model_adj.get(model, {}))
            raw_map = dict(model_raw.get(model, {}))
            quality_vals = {}
            for metric in (quality_metrics or []):
                val = pd.to_numeric(adj_map.get(metric), errors="coerce")
                if pd.notna(val) and math.isfinite(float(val)):
                    quality_vals[str(metric)] = float(val)
            eff_val = pd.to_numeric(raw_map.get(efficiency_metric), errors="coerce")
            if not (pd.notna(eff_val) and math.isfinite(float(eff_val))):
                eff_adj_fallback = pd.to_numeric(adj_map.get(efficiency_metric), errors="coerce")
                eff_val = float(eff_adj_fallback) if pd.notna(eff_adj_fallback) and math.isfinite(float(eff_adj_fallback)) else float("nan")
            rows.append(
                {
                    "dataset": ds_name,
                    "model": model,
                    "efficiency_metric": str(efficiency_metric),
                    "efficiency_value": float(eff_val) if math.isfinite(float(eff_val)) else float("nan"),
                    "quality_metric_values": quality_vals,
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _score_quality_points(points_df, requested_metrics=None):
    if points_df is None or points_df.empty:
        return pd.DataFrame(), []

    dicts = points_df["quality_metric_values"].tolist()
    if not dicts:
        return pd.DataFrame(), []
    common = None
    for d in dicts:
        keys = {str(k) for k, v in dict(d).items() if pd.notna(v) and math.isfinite(float(v))}
        common = keys if common is None else common.intersection(keys)
    common = sorted(common or [])
    requested = sorted({str(m).strip() for m in (requested_metrics or []) if str(m).strip()})
    if requested:
        dropped = sorted(set(requested) - set(common))
        if dropped:
            warnings.warn(
                "Pareto quality score dropped unavailable primary metrics (not present across all points): "
                + ", ".join(dropped),
                RuntimeWarning,
            )
    if not common:
        return pd.DataFrame(), []

    scored = points_df.copy()
    for metric in common:
        vals = []
        for d in scored["quality_metric_values"].tolist():
            vv = pd.to_numeric(dict(d).get(metric), errors="coerce")
            vals.append(float(vv) if pd.notna(vv) and math.isfinite(float(vv)) else float("nan"))
        scored[f"q_{metric}"] = np.asarray(vals, dtype=np.float64)

    norm_cols = []
    for metric in common:
        col = f"q_{metric}"
        arr = scored[col].to_numpy(dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            continue
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if abs(hi - lo) < 1e-12:
            norm = np.full(arr.shape, 0.5, dtype=np.float64)
        else:
            norm = (arr - lo) / (hi - lo)
        scored[f"norm_{metric}"] = norm
        norm_cols.append(f"norm_{metric}")

    if not norm_cols:
        return pd.DataFrame(), []
    scored["primary_quality_score"] = np.nanmean(scored[norm_cols].to_numpy(dtype=np.float64), axis=1)
    scored["n_quality_metrics_used"] = int(len(norm_cols))
    scored["quality_metrics_used"] = ",".join(common)
    return scored, common


def _pareto_metric_suffix(efficiency_metric):
    tok = _normalize_label_token(efficiency_metric).lower()
    if tok in ("inferencefps", "fps"):
        return "fps"
    if "latency" in tok or "time" in tok or tok.endswith("ms"):
        return "latency"
    if "param" in tok:
        return "params"
    return tok


def _plot_quality_efficiency_pareto(
    scored_df,
    efficiency_metric,
    out_path,
    left_label,
    right_label,
    dpi=300,
):
    if scored_df is None or scored_df.empty:
        return None
    sdf = scored_df.copy()
    sdf["efficiency_value"] = pd.to_numeric(sdf["efficiency_value"], errors="coerce")
    sdf["primary_quality_score"] = pd.to_numeric(sdf["primary_quality_score"], errors="coerce")
    sdf = sdf[np.isfinite(sdf["efficiency_value"]) & np.isfinite(sdf["primary_quality_score"])].copy()
    if sdf.empty:
        warnings.warn("No finite points for Pareto plot.", RuntimeWarning)
        return None

    model_color = {left_label: "#4C78A8", right_label: "#F58518"}
    markers = ["o", "s", "D", "^", "v", "P", "X"]
    dataset_order = sorted({str(d) for d in sdf["dataset"].astype(str).tolist()})
    dataset_marker = {ds: markers[i % len(markers)] for i, ds in enumerate(dataset_order)}

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for _, row in sdf.iterrows():
        ds = str(row["dataset"])
        model = str(row["model"])
        x = float(row["efficiency_value"])
        y = float(row["primary_quality_score"])
        ax.scatter(
            [x],
            [y],
            s=78,
            color=model_color.get(model, "#7A7A7A"),
            marker=dataset_marker.get(ds, "o"),
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        ax.text(x, y, f" {ds}-{model}", fontsize=8, va="center")

    eff_dir = _metric_direction(efficiency_metric)
    eff_hint = "higher is better" if eff_dir == "higher" else "lower is better"
    ax.set_xlabel(f"{_metric_symbol_label(efficiency_metric)} ({eff_hint})")
    ax.set_ylabel("Primary quality score (normalized, higher better)")
    ax.set_title("RQ2 quality-efficiency Pareto")
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = []
    for model in (left_label, right_label):
        legend_handles.append(
            Line2D([0], [0], marker="o", linestyle="None", color=model_color.get(model, "#7A7A7A"), label=model)
        )
    for ds in dataset_order:
        legend_handles.append(
            Line2D([0], [0], marker=dataset_marker[ds], linestyle="None", color="#555555", label=f"Dataset: {ds}")
        )
    ax.legend(handles=legend_handles, loc="best", fontsize=8, frameon=True)
    fig.tight_layout()

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _plot_dataset_model_avg_efficiency(
    points_df,
    efficiency_metric,
    out_path,
    left_label,
    right_label,
    dpi=300,
):
    if points_df is None or points_df.empty:
        return None

    sdf = points_df.copy()
    sdf["dataset"] = sdf["dataset"].astype(str)
    sdf["model"] = sdf["model"].astype(str)
    sdf["efficiency_value"] = pd.to_numeric(sdf["efficiency_value"], errors="coerce")
    sdf = sdf[np.isfinite(sdf["efficiency_value"])].copy()
    if sdf.empty:
        warnings.warn("No finite efficiency values for average efficiency plot.", RuntimeWarning)
        return None

    avg_df = (
        sdf.groupby(["dataset", "model"], dropna=False)["efficiency_value"]
        .mean()
        .reset_index()
        .rename(columns={"efficiency_value": "avg_efficiency_value"})
    )
    if avg_df.empty:
        warnings.warn("No rows available for average efficiency plot.", RuntimeWarning)
        return None

    dataset_order = list(dict.fromkeys(avg_df["dataset"].astype(str).tolist()))
    model_seen = [str(m) for m in avg_df["model"].astype(str).tolist()]
    model_order = [m for m in (left_label, right_label) if m in model_seen]
    model_order.extend(sorted({m for m in model_seen if m not in model_order}))
    if not dataset_order or not model_order:
        return None

    value_lookup = {
        (str(row["dataset"]), str(row["model"])): float(row["avg_efficiency_value"])
        for _, row in avg_df.iterrows()
    }

    model_color = {left_label: "#4C78A8", right_label: "#F58518"}
    x = np.arange(len(dataset_order), dtype=np.float64)
    width = min(0.82 / max(len(model_order), 1), 0.36)
    offsets = (np.arange(len(model_order), dtype=np.float64) - (len(model_order) - 1) / 2.0) * width

    fig_w = max(7.0, 1.7 * len(dataset_order))
    fig, ax = plt.subplots(figsize=(fig_w, 5.2))

    finite_vals = []
    for model_idx, model in enumerate(model_order):
        shown_label = False
        for ds_idx, dataset_name in enumerate(dataset_order):
            val = value_lookup.get((dataset_name, model), float("nan"))
            if not np.isfinite(val):
                continue
            xpos = float(x[ds_idx] + offsets[model_idx])
            bars = ax.bar(
                [xpos],
                [val],
                width=width * 0.92,
                color=model_color.get(model, "#7A7A7A"),
                edgecolor="white",
                linewidth=0.7,
                label=_canonical_display_label(model) if not shown_label else None,
                zorder=3,
            )
            shown_label = True
            rect = bars.patches[0]
            finite_vals.append(float(val))
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height(),
                f"{float(val):.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    if not finite_vals:
        plt.close(fig)
        warnings.warn("No finite bars were drawn for average efficiency plot.", RuntimeWarning)
        return None

    y_min = float(np.min(finite_vals))
    y_max = float(np.max(finite_vals))
    if y_max - y_min < 1e-12:
        y_pad = max(1.0, 0.15 * abs(y_max))
    else:
        y_pad = 0.10 * (y_max - y_min)
    lower = min(0.0, y_min - 0.04 * max(y_max - y_min, 1.0))
    ax.set_ylim(lower, y_max + max(y_pad, 0.5))

    eff_dir = _metric_direction(efficiency_metric)
    eff_hint = "higher is better" if eff_dir == "higher" else "lower is better"
    eff_label = _metric_symbol_label(efficiency_metric)
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_order)
    ax.set_xlabel("Dataset")
    ax.set_ylabel(f"Average {eff_label} ({eff_hint})")
    ax.set_title(f"RQ2 average {eff_label} by dataset and model")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _write_rq2_significance_caveat(summary_df, split, out_path):
    payload = {
        "split": str(split),
        "note": RQ2_SIGN_CAVEAT_TEXT,
        "rows": 0,
        "n_nonzero_unique": [],
        "p_min_two_sided_given_n_unique": [],
    }
    if summary_df is not None and not summary_df.empty:
        sdf = summary_df[summary_df["split"].astype(str).str.lower() == _normalize_split(split)].copy()
        payload["rows"] = int(len(sdf))
        if not sdf.empty:
            n_nonzero = pd.to_numeric(sdf.get("delta_sign_n_nonzero"), errors="coerce").dropna().astype(int).unique()
            pmins = pd.to_numeric(sdf.get("p_min_two_sided_given_n"), errors="coerce")
            pmins = pmins[np.isfinite(pmins.to_numpy(dtype=np.float64))]
            payload["n_nonzero_unique"] = sorted(int(v) for v in n_nonzero.tolist())
            payload["p_min_two_sided_given_n_unique"] = sorted(float(v) for v in np.unique(pmins))
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def _process_single_dataset(
    dataset_name,
    left_dir,
    right_dir,
    out_dir,
    left_label,
    right_label,
    selected_splits_request,
    rq2_split,
    run_effect,
    top_k_metrics,
    annotate_heatmap_max_cells,
    dpi,
    strict,
    rq2_primary_metrics,
    rq2_efficiency_metric,
    grouped_effect_xlim=None,
    grouped_variability_xlim=None,
):
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    title_dataset_name = _resolve_title_dataset_name(dataset_name, left_dir, right_dir, out_dir)
    effect_xlabel = _resolve_consistency_effect_xlabel(
        run_effect,
        title_dataset_name,
        left_dir,
        right_dir,
        out_dir,
    )
    variability_xlabel_x = _resolve_consistency_variability_xlabel_x(
        title_dataset_name,
        left_dir,
        right_dir,
        out_dir,
    )
    metric_ylabel_x = _resolve_consistency_metric_ylabel_x(
        title_dataset_name,
        left_dir,
        right_dir,
        out_dir,
    )
    show_grouped_legend = _show_grouped_consistency_legend(
        dataset_name,
        title_dataset_name,
        left_dir,
        right_dir,
        out_dir,
    )

    left_bundle = _load_consistency_bundle(left_dir, strict=bool(strict))
    right_bundle = _load_consistency_bundle(right_dir, strict=bool(strict))

    run_level_merged_df = _merge_run_level(
        left_df=left_bundle["run_level_df"],
        right_df=right_bundle["run_level_df"],
        left_tag=left_label,
        right_tag=right_label,
        run_effect=str(run_effect),
    )
    if run_level_merged_df.empty:
        raise RuntimeError(
            "No paired run-level rows matched between the two folders. "
            "Check that split/seed pair keys overlap."
        )

    across_merged_df = _merge_across(
        left_df=left_bundle["across_df"],
        right_df=right_bundle["across_df"],
        left_tag=left_label,
        right_tag=right_label,
    )
    if across_merged_df.empty:
        raise RuntimeError("No shared split/metric rows matched in across_run_results.csv.")

    requested_splits = [_normalize_split(s) for s in selected_splits_request if str(s).strip()]
    available_splits = sorted(
        set(run_level_merged_df["split"].astype(str).tolist()).intersection(
            set(across_merged_df["split"].astype(str).tolist())
        )
    )
    selected_splits = [s for s in requested_splits if s in available_splits]
    if not selected_splits:
        raise RuntimeError(
            "None of the requested splits are available after merging both consistency folders."
        )

    # Legacy summary (kept, now with sign+wilcoxon columns).
    summary_df = _build_metric_delta_summary(
        run_level_merged_df=run_level_merged_df,
        across_merged_df=across_merged_df,
        left_tag=left_label,
        right_tag=right_label,
    )
    if not summary_df.empty:
        summary_df = summary_df[summary_df["split"].astype(str).isin(selected_splits)].copy()
        summary_df = _apply_method_metric_order(summary_df, split_col="split", metric_col="metric")
        summary_csv_path = out_dir / "paired_model_metric_delta_summary.csv"
        summary_df.to_csv(summary_csv_path, index=False)
    else:
        summary_csv_path = None

    split_rows = []
    legacy_split_source = summary_df.copy()
    for split_key, g in legacy_split_source.groupby("split", dropna=False):
        delta_vals = pd.to_numeric(g["delta_across_run_center"], errors="coerce").to_numpy(dtype=np.float64)
        delta_vals = delta_vals[np.isfinite(delta_vals)]
        n_metrics = int(delta_vals.size)
        split_rows.append(
            {
                "split": str(split_key),
                "n_metrics": n_metrics,
                f"n_metrics_{right_label}_better": int(np.sum(delta_vals > 0.0)),
                f"n_metrics_{left_label}_better": int(np.sum(delta_vals < 0.0)),
                "n_metrics_tie": int(np.sum(delta_vals == 0.0)),
                f"fraction_metrics_{right_label}_better": (
                    float(np.sum(delta_vals > 0.0) / n_metrics) if n_metrics > 0 else float("nan")
                ),
            }
        )
    split_win_df = pd.DataFrame(split_rows).sort_values("split", kind="mergesort").reset_index(drop=True)
    split_win_csv_path = out_dir / "paired_model_split_win_summary.csv"
    split_win_df.to_csv(split_win_csv_path, index=False)

    # Legacy figures.
    paired_heatmaps = []
    dumbbells = []
    for split in selected_splits:
        heatmap_path = out_dir / f"paired_delta_heatmap_{split}.png"
        dumbbell_path = out_dir / f"across_center_dumbbell_{split}.png"
        _plot_paired_delta_heatmap(
            run_level_merged_df=run_level_merged_df,
            split=split,
            out_path=heatmap_path,
            right_label=right_label,
            left_label=left_label,
            annotate_max_cells=int(annotate_heatmap_max_cells),
            dpi=int(dpi),
        )
        _plot_across_center_dumbbell(
            across_merged_df=across_merged_df,
            split=split,
            out_path=dumbbell_path,
            left_label=left_label,
            right_label=right_label,
            top_k_metrics=int(top_k_metrics),
            dpi=int(dpi),
        )
        paired_heatmaps.append(heatmap_path)
        dumbbells.append(dumbbell_path)

    forest_path = out_dir / "run_consistency_forest.png"
    forest_df, forest_split_order = _build_four_group_forest_data(
        left_run_level_df=left_bundle["run_level_df"],
        right_run_level_df=right_bundle["run_level_df"],
        left_label=left_label,
        right_label=right_label,
        selected_splits=selected_splits,
    )
    plot_run_consistency_forest(
        run_summary_df=forest_df,
        out_path=forest_path,
        run_effect=str(run_effect),
        center=str(run_effect),
        interval="iqr",
        splits=forest_split_order,
        n_boot=2000,
        random_seed=2026,
        dpi=int(dpi),
        cluster_span=0.60,
        box_width=0.12,
        split_label_overrides=_build_forest_split_label_map(forest_split_order),
        metric_order=_order_metrics_like_method(forest_df["metric"].astype(str).tolist()),
        effect_xlabel=effect_xlabel,
        variability_xlabel_x=variability_xlabel_x,
        metric_ylabel_x=metric_ylabel_x,
        suptitle=_build_consistency_suptitle(title_dataset_name),
    )
    grouped_forest_path = out_dir / "run_consistency_boxplots_grouped.png"
    grouped_exclude = {
        str(m).strip().lower() for m in GROUPED_RUN_CONSISTENCY_EXCLUDE_METRICS_DEFAULT if str(m).strip()
    }
    forest_grouped_df = forest_df[
        ~forest_df["metric"].astype(str).str.lower().isin(grouped_exclude)
    ].copy()
    if forest_grouped_df.empty:
        warnings.warn(
            "All rows were excluded for grouped run-consistency forest; falling back to full metric set.",
            RuntimeWarning,
        )
        forest_grouped_df = forest_df.copy()
    use_grouped_family_prefix = _use_grouped_metric_family_prefix(
        title_dataset_name,
        left_dir,
        right_dir,
        out_dir,
    )
    grouped_metric_order, grouped_metric_label_map, grouped_metric_label_order = _build_rq2_grouped_metric_label_map(
        forest_grouped_df["metric"].astype(str).tolist(),
        include_family_prefix=use_grouped_family_prefix,
    )
    forest_grouped_df["metric"] = forest_grouped_df["metric"].astype(str).map(
        lambda m: grouped_metric_label_map.get(str(m), str(m))
    )
    resolved_grouped_effect_xlim = grouped_effect_xlim
    if resolved_grouped_effect_xlim is None:
        resolved_grouped_effect_xlim = _infer_real_echonet_grouped_effect_xlim(
            current_grouped_df=forest_grouped_df,
            left_dir=left_dir,
            right_dir=right_dir,
            left_label=left_label,
            right_label=right_label,
            selected_splits=selected_splits,
            run_effect=run_effect,
        )
    resolved_grouped_variability_xlim = grouped_variability_xlim
    if resolved_grouped_variability_xlim is None:
        resolved_grouped_variability_xlim = _infer_real_echonet_grouped_variability_xlim(
            current_grouped_df=forest_grouped_df,
            left_dir=left_dir,
            right_dir=right_dir,
            left_label=left_label,
            right_label=right_label,
            selected_splits=selected_splits,
            interval="iqr",
        )
    plot_run_consistency_forest(
        run_summary_df=forest_grouped_df,
        out_path=grouped_forest_path,
        run_effect=str(run_effect),
        center=str(run_effect),
        interval="iqr",
        splits=forest_split_order,
        n_boot=2000,
        random_seed=2026,
        dpi=int(dpi),
        cluster_span=GROUPED_CONSISTENCY_CLUSTER_SPAN,
        box_width=GROUPED_CONSISTENCY_BOX_WIDTH,
        split_label_overrides=_build_forest_split_label_map(forest_split_order),
        metric_order=grouped_metric_label_order,
        left_margin=0.26,
        effect_xlabel=effect_xlabel,
        variability_xlabel_x=variability_xlabel_x,
        metric_ylabel_x=metric_ylabel_x,
        effect_xlim=resolved_grouped_effect_xlim,
        variability_xlim=resolved_grouped_variability_xlim,
        metric_separator_grid=True,
        suptitle=_build_grouped_consistency_suptitle(title_dataset_name),
        show_legend=show_grouped_legend,
        legend_position="bottom",
        font_scale=GROUPED_CONSISTENCY_FONT_SCALE,
        row_height=GROUPED_CONSISTENCY_ROW_HEIGHT,
        fig_width=GROUPED_CONSISTENCY_FIG_WIDTH,
        point_size=GROUPED_CONSISTENCY_POINT_SIZE,
        save_tight=True,
    )

    selected_overlay_base_path = out_dir / "selected_metrics_over_time_overlay.png"
    selected_overlay_histories = _build_selected_overlay_dataset_histories(
        dataset_name=title_dataset_name,
        left_dir=left_dir,
        right_dir=right_dir,
        left_label=left_label,
        right_label=right_label,
        left_history_df=left_bundle.get("history_df"),
        right_history_df=right_bundle.get("history_df"),
    )
    selected_overlay_paths = _plot_selected_metric_overlay_multi_dataset(
        dataset_histories=selected_overlay_histories,
        left_label=left_label,
        right_label=right_label,
        out_path=selected_overlay_base_path,
        dpi=int(dpi),
        dataset_name_order=["real", "echonet"],
    )
    if not selected_overlay_paths:
        warnings.warn(
            "Skipping selected over-time faceted metric plots because no usable history summaries were available.",
            RuntimeWarning,
        )

    # RQ2 supplemental metrics (missing in paired-consistency tables).
    rq2_split_key = _normalize_split(rq2_split)
    rq2_needed_metrics = []
    for m in list(rq2_primary_metrics) + [rq2_efficiency_metric] + list(RQ2_ANATOMY_BOXPLOT_METRICS):
        mt = str(m).strip()
        if mt and mt not in rq2_needed_metrics:
            rq2_needed_metrics.append(mt)
    rq2_efficiency_needed_metrics = []
    for m in list(RQ2_SUPPLEMENTAL_EFFICIENCY_METRICS) + [rq2_efficiency_metric]:
        mt = str(m).strip()
        if mt and mt not in rq2_efficiency_needed_metrics:
            rq2_efficiency_needed_metrics.append(mt)

    left_identity = _run_identity_from_run_level(left_bundle["run_level_df"], split=rq2_split_key)
    right_identity = _run_identity_from_run_level(right_bundle["run_level_df"], split=rq2_split_key)
    supplemental_pair_df, supplemental_center_lookup, supplemental_raw_centers = _merge_supplemental_pair_metrics(
        left_identity_df=left_identity,
        right_identity_df=right_identity,
        split=rq2_split_key,
        metrics=rq2_needed_metrics,
        strict=False,
    )
    supplemental_efficiency_pair_df, _, _ = _merge_supplemental_pair_metrics(
        left_identity_df=left_identity,
        right_identity_df=right_identity,
        split=rq2_split_key,
        metrics=rq2_efficiency_needed_metrics,
        strict=False,
    )

    regular_pair_df = _build_pair_detail_from_regular(
        run_level_merged_df=run_level_merged_df,
        left_tag=left_label,
        right_tag=right_label,
        run_effect=run_effect,
        split=rq2_split_key,
    )
    rq2_pair_df = _concat_pair_detail_prefer_regular(
        regular_pair_detail_df=regular_pair_df,
        supplemental_pair_detail_df=supplemental_pair_df,
    )

    regular_center_lookup = {}
    if across_merged_df is not None and not across_merged_df.empty:
        for _, row in across_merged_df.iterrows():
            sp = str(row.get("split", ""))
            metric = str(row.get("metric", ""))
            regular_center_lookup[(sp, metric)] = {
                "left_center": pd.to_numeric(row.get(f"across_run_center_{left_label}"), errors="coerce"),
                "right_center": pd.to_numeric(row.get(f"across_run_center_{right_label}"), errors="coerce"),
                "delta_center": pd.to_numeric(row.get("delta_across_run_center"), errors="coerce"),
                "left_ci_low": pd.to_numeric(row.get(f"ci_low_{left_label}"), errors="coerce"),
                "left_ci_high": pd.to_numeric(row.get(f"ci_high_{left_label}"), errors="coerce"),
                "right_ci_low": pd.to_numeric(row.get(f"ci_low_{right_label}"), errors="coerce"),
                "right_ci_high": pd.to_numeric(row.get(f"ci_high_{right_label}"), errors="coerce"),
            }
    combined_center_lookup = dict(regular_center_lookup)
    for k, v in supplemental_center_lookup.items():
        if k not in combined_center_lookup:
            combined_center_lookup[k] = v

    rq2_summary_df = _build_delta_summary_from_pair_detail(
        pair_detail_df=rq2_pair_df,
        left_tag=left_label,
        right_tag=right_label,
        center_lookup=combined_center_lookup,
    )
    rq2_summary_csv_path = out_dir / f"rq2_metric_delta_summary_{rq2_split_key}.csv"
    if rq2_summary_df.empty:
        warnings.warn(f"RQ2 summary empty for split={rq2_split_key} dataset={dataset_name}.", RuntimeWarning)
    else:
        rq2_summary_df.to_csv(rq2_summary_csv_path, index=False)

    rq2_significance_json = _write_rq2_significance_caveat(
        summary_df=rq2_summary_df,
        split=rq2_split_key,
        out_path=out_dir / f"rq2_significance_caveat_{rq2_split_key}.json",
    )

    rq2_grouped_forest_path = _plot_rq2_grouped_delta_forest(
        pair_detail_df=rq2_pair_df,
        split=rq2_split_key,
        out_path=out_dir / f"rq2_grouped_delta_forest_{rq2_split_key}.png",
        dataset_name=dataset_name,
        left_label=left_label,
        right_label=right_label,
        dpi=int(dpi),
    )

    rq2_slope_plot_path = _plot_rq2_split_slope_primary_metrics(
        pair_detail_df=rq2_pair_df,
        split=rq2_split_key,
        primary_metrics=rq2_primary_metrics,
        out_path=out_dir / f"rq2_split_slope_primary_metrics_{rq2_split_key}.png",
        dataset_name=dataset_name,
        left_label=left_label,
        right_label=right_label,
        dpi=int(dpi),
    )

    model_metric_centers_adj = _build_model_metric_centers(
        across_merged_df=across_merged_df,
        split=rq2_split_key,
        left_label=left_label,
        right_label=right_label,
        supplemental_center_lookup=supplemental_center_lookup,
    )

    model_metric_centers_raw = {
        left_label: {},
        right_label: {},
    }
    for (sp, metric), raw_val in supplemental_raw_centers.get("left", {}).items():
        if _normalize_split(sp) == rq2_split_key and math.isfinite(float(raw_val)):
            model_metric_centers_raw[left_label][str(metric)] = float(raw_val)
    for (sp, metric), raw_val in supplemental_raw_centers.get("right", {}).items():
        if _normalize_split(sp) == rq2_split_key and math.isfinite(float(raw_val)):
            model_metric_centers_raw[right_label][str(metric)] = float(raw_val)

    print(f"[{dataset_name}] Combined paired consistency comparison complete.")
    print("Left directory:")
    print(" ", left_bundle["base_dir"])
    print("Right directory:")
    print(" ", right_bundle["base_dir"])
    if summary_csv_path is not None:
        print("Paired metric delta summary:")
        print(" ", summary_csv_path)
    print("Split win summary:")
    print(" ", split_win_csv_path)
    print("Paired delta heatmaps:")
    for p in paired_heatmaps:
        print(" ", p)
    print("Across-center dumbbells:")
    for p in dumbbells:
        print(" ", p)
    print("Combined run-consistency forest:")
    print(" ", forest_path)
    print("Grouped run-consistency forest (RQ2 family order):")
    print(" ", grouped_forest_path)
    if resolved_grouped_effect_xlim is not None:
        gx0, gx1 = resolved_grouped_effect_xlim
        print("Grouped run-consistency effect x-axis:")
        print(" ", f"[{float(gx0):.4f}, {float(gx1):.4f}]")
    if resolved_grouped_variability_xlim is not None:
        vx0, vx1 = resolved_grouped_variability_xlim
        print("Grouped run-consistency variability x-axis:")
        print(" ", f"[{float(vx0):.4f}, {float(vx1):.4f}]")
    if selected_overlay_paths:
        print("Selected over-time faceted metric plots:")
        for p in selected_overlay_paths:
            if p is not None and Path(p).is_file():
                print(" ", p)
    if rq2_summary_csv_path.is_file():
        print("RQ2 metric delta summary:")
        print(" ", rq2_summary_csv_path)
    if rq2_grouped_forest_path is not None and Path(rq2_grouped_forest_path).is_file():
        print("RQ2 grouped delta forest:")
        print(" ", rq2_grouped_forest_path)
    if rq2_slope_plot_path is not None and Path(rq2_slope_plot_path).is_file():
        print("RQ2 split slope plot:")
        print(" ", rq2_slope_plot_path)
    if rq2_significance_json.is_file():
        print("RQ2 significance caveat metadata:")
        print(" ", rq2_significance_json)

    return {
        "dataset_name": str(dataset_name),
        "dataset_out_dir": out_dir,
        "left_label": left_label,
        "right_label": right_label,
        "history_summary_by_model": {
            str(left_label): left_bundle.get("history_df"),
            str(right_label): right_bundle.get("history_df"),
        },
        "rq2_pair_detail_df": rq2_pair_df,
        "rq2_supplemental_pair_detail_df": supplemental_pair_df,
        "rq2_efficiency_pair_detail_df": supplemental_efficiency_pair_df,
        "model_metric_centers_adj": model_metric_centers_adj,
        "model_metric_centers_raw": model_metric_centers_raw,
        "rq2_split": rq2_split_key,
        "rq2_summary_csv": rq2_summary_csv_path,
        "grouped_forest_path": grouped_forest_path,
        "grouped_forest_df": forest_grouped_df.copy(),
        "grouped_forest_split_order": list(forest_split_order),
        "grouped_forest_raw_metric_order": list(grouped_metric_order),
        "grouped_forest_metric_order": list(grouped_metric_label_order),
        "grouped_forest_show_legend": bool(show_grouped_legend),
        "grouped_forest_effect_xlim": resolved_grouped_effect_xlim,
        "grouped_forest_variability_xlim": resolved_grouped_variability_xlim,
        "title_dataset_name": str(title_dataset_name).strip(),
        "rq2_grouped_forest_path": rq2_grouped_forest_path,
        "rq2_slope_plot_path": rq2_slope_plot_path,
        "selected_metric_facet_paths": list(selected_overlay_paths),
    }


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Combine paired-quality consistency outputs into paired comparison plots "
            "(paired by split/seed run key), with additional RQ2 figure suite."
        )
    )
    ap.add_argument(
        "--left_dir",
        type=str,
        default="",
        help="First consistency folder (for example consistency_default).",
    )
    ap.add_argument(
        "--right_dir",
        type=str,
        default="",
        help="Second consistency folder (for example consistency_geogain).",
    )
    ap.add_argument("--left_label", type=str, default="left", help="Label for --left_dir.")
    ap.add_argument("--right_label", type=str, default="right", help="Label for --right_dir.")
    ap.add_argument(
        "--dataset_name",
        type=str,
        default="dataset",
        help="Dataset name for the base --left_dir/--right_dir pair (default: dataset).",
    )
    ap.add_argument(
        "--extra_dataset",
        nargs=3,
        action="append",
        default=[],
        metavar=("NAME", "LEFT_DIR", "RIGHT_DIR"),
        help="Optional extra dataset triple: <name> <left_dir> <right_dir>. Repeatable.",
    )
    ap.add_argument(
        "--auto_multisplit_compare",
        action="store_true",
        help=(
            "Auto-run the comparison on common multisplit datasets in --runs_root "
            "(default: real_multisplit_compare and echonet_multisplit_compare)."
        ),
    )
    ap.add_argument(
        "--runs_root",
        type=str,
        default="runs",
        help="Base runs directory used by --auto_multisplit_compare (default: runs).",
    )
    ap.add_argument(
        "--auto_dataset_dirs",
        nargs="+",
        default=AUTO_MULTISPLIT_DATASET_DIRS_DEFAULT,
        metavar="DATASET_DIR",
        help=(
            "Dataset compare folders under --runs_root for --auto_multisplit_compare "
            f"(default: {' '.join(AUTO_MULTISPLIT_DATASET_DIRS_DEFAULT)})."
        ),
    )
    ap.add_argument(
        "--auto_left_subdir",
        type=str,
        default=AUTO_MULTISPLIT_LEFT_SUBDIR_DEFAULT,
        help=(
            "Left consistency subfolder within each auto dataset dir "
            f"(default: {AUTO_MULTISPLIT_LEFT_SUBDIR_DEFAULT})."
        ),
    )
    ap.add_argument(
        "--auto_right_subdir",
        type=str,
        default=AUTO_MULTISPLIT_RIGHT_SUBDIR_DEFAULT,
        help=(
            "Right consistency subfolder within each auto dataset dir "
            f"(default: {AUTO_MULTISPLIT_RIGHT_SUBDIR_DEFAULT})."
        ),
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=("val", "test"),
        help="Splits to include for legacy outputs (default: val test).",
    )
    ap.add_argument(
        "--rq2_split",
        type=str,
        default="test",
        help="Split for RQ2 figures (default: test).",
    )
    ap.add_argument(
        "--run_effect",
        type=str,
        choices=("median", "mean"),
        default="median",
        help="Run-level effect used in paired-delta heatmaps and summary deltas.",
    )
    ap.add_argument(
        "--top_k_metrics",
        type=int,
        default=0,
        help="Limit dumbbell plots to top-K metrics by |delta| (0 keeps all).",
    )
    ap.add_argument(
        "--annotate_heatmap_max_cells",
        type=int,
        default=140,
        help="Annotate heatmap cells only when rows*cols <= this threshold.",
    )
    ap.add_argument(
        "--rq2_primary_metrics",
        nargs="+",
        default=(
            "L1",
            "SSIM",
            "TGCProfileErr",
            "GainGT_MAE",
            "AnatomyGradCorr_Input",
            "TemporalSeqProfileL1",
        ),
        help=(
            "Primary metrics for RQ2 paired split slopes and quality score "
            "(default: L1 SSIM TGCProfileErr GainGT_MAE AnatomyGradCorr_Input TemporalSeqProfileL1)."
        ),
    )
    ap.add_argument(
        "--rq2_efficiency_metric",
        type=str,
        default="InferenceFPS",
        help="Efficiency metric for Pareto x-axis (default: InferenceFPS).",
    )
    ap.add_argument(
        "--qualitative_manifest_csv",
        type=str,
        default="",
        help=(
            "Optional CSV manifest for qualitative panel with columns: "
            "dataset,case_id,bad_path,reference_path,retinex_path,geo_path,"
            "retinex_gain_map_path,geo_gain_map_path,target_gain_map_path."
        ),
    )
    ap.add_argument(
        "--gain_profile_manifest_csv",
        type=str,
        default="",
        help=(
            "Optional CSV manifest for gain-profile overlays with columns: "
            "dataset,case_id,target_profile_path,retinex_profile_path,geo_profile_path "
            "(optional depth_axis_path)."
        ),
    )
    ap.add_argument(
        "--rq2_strict_manifests",
        action="store_true",
        help="Fail on missing/invalid manifest files or rows. Default: warn and skip.",
    )
    ap.add_argument(
        "--cpu_gpu_benchmark_summary_csv",
        action="append",
        default=[],
        metavar="CSV",
        help=(
            "Optional path to cpu_gpu_benchmark_summary.csv (repeatable). "
            "If a directory is passed, cpu_gpu_benchmark_summary.csv is appended."
        ),
    )
    ap.add_argument(
        "--cpu_gpu_benchmark_summary_dir",
        action="append",
        default=[],
        metavar="DIR",
        help=(
            "Optional directory containing cpu_gpu_benchmark_summary.csv (repeatable). "
            "Useful when sourcing separate benchmark roots."
        ),
    )
    ap.add_argument(
        "--cpu_gpu_dataset_order",
        nargs="+",
        default=CPU_GPU_BENCHMARK_DEFAULT_DATASET_ORDER,
        metavar="DATASET",
        help=(
            "Dataset order for grouped CPU/GPU benchmark boxplots "
            f"(default: {' '.join(CPU_GPU_BENCHMARK_DEFAULT_DATASET_ORDER)})."
        ),
    )
    ap.add_argument(
        "--cpu_gpu_model_order",
        nargs="+",
        default=CPU_GPU_BENCHMARK_DEFAULT_MODEL_ORDER,
        metavar="MODEL",
        help=(
            "Model order for grouped CPU/GPU benchmark boxplots "
            f"(default: {' '.join(CPU_GPU_BENCHMARK_DEFAULT_MODEL_ORDER)})."
        ),
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="",
        help=(
            "Output directory for combined tables and figures. "
            f"In --auto_multisplit_compare mode, defaults to {AUTO_MULTISPLIT_OUT_DIR_DEFAULT}."
        ),
    )
    ap.add_argument("--dpi", type=int, default=300, help="Saved figure DPI.")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail on optional-missing inputs (for example missing history summary CSV).",
    )
    args = ap.parse_args()

    has_cpu_gpu_benchmark_inputs = bool(args.cpu_gpu_benchmark_summary_csv or args.cpu_gpu_benchmark_summary_dir)
    has_consistency_inputs = bool(
        args.auto_multisplit_compare
        or str(args.left_dir).strip()
        or str(args.right_dir).strip()
        or bool(args.extra_dataset)
    )

    left_label_raw = str(args.left_label).strip()
    right_label_raw = str(args.right_label).strip()
    left_dir_hint = str(args.left_dir).strip()
    right_dir_hint = str(args.right_dir).strip()
    if not left_label_raw or left_label_raw.lower() == "left":
        if left_dir_hint:
            left_label_raw = _label_from_consistency_subdir(left_dir_hint, fallback="default")
    if not right_label_raw or right_label_raw.lower() == "right":
        if right_dir_hint:
            right_label_raw = _label_from_consistency_subdir(right_dir_hint, fallback="geogain")
    if args.auto_multisplit_compare:
        if not left_label_raw or left_label_raw.lower() == "left":
            left_label_raw = _label_from_consistency_subdir(args.auto_left_subdir, fallback="default")
        if not right_label_raw or right_label_raw.lower() == "right":
            right_label_raw = _label_from_consistency_subdir(args.auto_right_subdir, fallback="geogain")

    left_label = _canonical_display_label(left_label_raw)
    right_label = _canonical_display_label(right_label_raw)

    dataset_specs = []
    if has_consistency_inputs:
        if not left_label or not right_label:
            raise ValueError("Both --left_label and --right_label must be non-empty.")
        if left_label == right_label:
            raise ValueError("--left_label and --right_label must differ.")

        if args.auto_multisplit_compare:
            dataset_specs = _build_auto_multisplit_dataset_specs(
                runs_root=args.runs_root,
                dataset_dirs=args.auto_dataset_dirs,
                left_subdir=args.auto_left_subdir,
                right_subdir=args.auto_right_subdir,
            )
            if str(args.left_dir).strip() or str(args.right_dir).strip():
                warnings.warn(
                    "--left_dir/--right_dir are ignored when --auto_multisplit_compare is enabled.",
                    RuntimeWarning,
                )
            if args.extra_dataset:
                warnings.warn(
                    "--extra_dataset is ignored when --auto_multisplit_compare is enabled.",
                    RuntimeWarning,
                )
        else:
            left_dir = str(args.left_dir).strip()
            right_dir = str(args.right_dir).strip()
            if not left_dir or not right_dir:
                raise ValueError("--left_dir and --right_dir are required unless --auto_multisplit_compare is set.")

            dataset_specs = [
                {
                    "name": str(args.dataset_name).strip() or "dataset",
                    "left_dir": left_dir,
                    "right_dir": right_dir,
                }
            ]
            for triple in (args.extra_dataset or []):
                if len(triple) != 3:
                    raise ValueError(f"--extra_dataset expects exactly 3 values, got: {triple}")
                nm, ldir, rdir = triple
                dataset_specs.append(
                    {
                        "name": str(nm).strip() or f"dataset_{len(dataset_specs)+1}",
                        "left_dir": str(ldir),
                        "right_dir": str(rdir),
                    }
                )
    elif not has_cpu_gpu_benchmark_inputs:
        raise ValueError(
            "No input sources provided. Supply consistency dirs "
            "(--left_dir/--right_dir or --auto_multisplit_compare) or "
            "CPU/GPU benchmark summaries (--cpu_gpu_benchmark_summary_csv/--cpu_gpu_benchmark_summary_dir)."
        )

    # Keep legacy path behavior unchanged for single dataset.
    out_dir_value = str(args.out_dir).strip()
    if not out_dir_value:
        if args.auto_multisplit_compare or has_cpu_gpu_benchmark_inputs:
            out_dir_value = AUTO_MULTISPLIT_OUT_DIR_DEFAULT
            print(f"[default] --out_dir not set; using default: {out_dir_value}")
        else:
            raise ValueError("--out_dir is required.")
    root_out_dir = Path(out_dir_value).expanduser().resolve()
    root_out_dir.mkdir(parents=True, exist_ok=True)

    cpu_gpu_plot_outputs = _emit_cpu_gpu_benchmark_boxplot_suite(
        summary_csv_paths=args.cpu_gpu_benchmark_summary_csv,
        summary_dirs=args.cpu_gpu_benchmark_summary_dir,
        out_dir=root_out_dir,
        dataset_order=args.cpu_gpu_dataset_order,
        model_order=args.cpu_gpu_model_order,
        dpi=int(args.dpi),
        strict=bool(args.strict),
    )
    if cpu_gpu_plot_outputs:
        print("CPU/GPU benchmark grouped boxplots:")
        for src in cpu_gpu_plot_outputs.get("input_csv_paths", []):
            print("  input:", src)
        merged_csv = str(cpu_gpu_plot_outputs.get("merged_summary_csv", "")).strip()
        fps_rows_csv = str(cpu_gpu_plot_outputs.get("fps_rows_csv", "")).strip()
        ms_rows_csv = str(cpu_gpu_plot_outputs.get("ms_rows_csv", "")).strip()
        fps_plot = str(cpu_gpu_plot_outputs.get("fps_plot", "")).strip()
        ms_plot = str(cpu_gpu_plot_outputs.get("ms_plot", "")).strip()
        if merged_csv:
            print("  merged summary csv:", merged_csv)
        if fps_rows_csv:
            print("  fps rows csv:", fps_rows_csv)
        if ms_rows_csv:
            print("  ms rows csv:", ms_rows_csv)
        if fps_plot:
            print("  fps plot:", fps_plot)
        if ms_plot:
            print("  inference-time plot:", ms_plot)

    if not dataset_specs:
        if not cpu_gpu_plot_outputs:
            warnings.warn("No consistency inputs or CPU/GPU benchmark outputs were produced.", RuntimeWarning)
        return

    multi_dataset = len(dataset_specs) > 1

    dataset_results = []
    used_names = set()
    for idx, spec in enumerate(dataset_specs, start=1):
        raw_name = str(spec["name"]).strip() or f"dataset_{idx:02d}"
        safe_name = _normalize_label_token(raw_name)
        final_name = safe_name
        dedupe_idx = 2
        while final_name.lower() in used_names:
            final_name = f"{safe_name}_{dedupe_idx:02d}"
            dedupe_idx += 1
        used_names.add(final_name.lower())
        dataset_out_dir = root_out_dir / final_name if multi_dataset else root_out_dir

        res = _process_single_dataset(
            dataset_name=final_name,
            left_dir=spec["left_dir"],
            right_dir=spec["right_dir"],
            out_dir=dataset_out_dir,
            left_label=left_label,
            right_label=right_label,
            selected_splits_request=args.splits,
            rq2_split=args.rq2_split,
            run_effect=args.run_effect,
            top_k_metrics=int(args.top_k_metrics),
            annotate_heatmap_max_cells=int(args.annotate_heatmap_max_cells),
            dpi=int(args.dpi),
            strict=bool(args.strict),
            rq2_primary_metrics=[str(m).strip() for m in (args.rq2_primary_metrics or []) if str(m).strip()],
            rq2_efficiency_metric=str(args.rq2_efficiency_metric).strip(),
        )
        dataset_results.append(res)

    present_dataset_names = {
        str(r.get("dataset_name", "")).strip().lower()
        for r in dataset_results
        if isinstance(r, dict) and str(r.get("dataset_name", "")).strip()
    }
    has_real_and_echonet = {"real", "echonet"}.issubset(present_dataset_names)
    if has_real_and_echonet:
        shared_grouped_effect_xlim = _compute_shared_grouped_effect_xlim(
            dataset_results=dataset_results,
            run_effect=str(args.run_effect),
            dataset_name_filter=("real", "echonet"),
        )
        shared_grouped_variability_xlim = _compute_shared_grouped_variability_xlim(
            dataset_results=dataset_results,
            interval="iqr",
            dataset_name_filter=("real", "echonet"),
        )
        if shared_grouped_effect_xlim is not None or shared_grouped_variability_xlim is not None:
            rewritten_grouped_paths = _replot_grouped_run_consistency_with_effect_xlim(
                dataset_results=dataset_results,
                run_effect=str(args.run_effect),
                effect_xlim=shared_grouped_effect_xlim,
                variability_xlim=shared_grouped_variability_xlim,
                dpi=int(args.dpi),
                dataset_name_filter=("real", "echonet"),
            )
            if rewritten_grouped_paths:
                msg_parts = []
                if shared_grouped_effect_xlim is not None:
                    x0, x1 = shared_grouped_effect_xlim
                    msg_parts.append(f"effect xlim=[{x0:.4f}, {x1:.4f}]")
                if shared_grouped_variability_xlim is not None:
                    vx0, vx1 = shared_grouped_variability_xlim
                    msg_parts.append(f"variability xlim=[{vx0:.4f}, {vx1:.4f}]")
                msg_txt = "; ".join(msg_parts) if msg_parts else "shared x-limits"
                print(f"Rewrote grouped run-consistency forests with {msg_txt} (real+echonet).")
                for rp in rewritten_grouped_paths:
                    print(" ", rp)

    rq2_split_key = _normalize_split(args.rq2_split)
    rq2_cross_dataset_forest_path = _plot_rq2_grouped_delta_forest_multi_dataset(
        dataset_results=dataset_results,
        split=rq2_split_key,
        out_path=root_out_dir / f"rq2_grouped_delta_boxplots_{rq2_split_key}_cross_dataset.png",
        left_label=left_label,
        right_label=right_label,
        dpi=int(args.dpi),
    )
    if rq2_cross_dataset_forest_path is not None and Path(rq2_cross_dataset_forest_path).is_file():
        print("RQ2 grouped delta forest (cross-dataset boxplot+jitter):")
        print(" ", rq2_cross_dataset_forest_path)

    # User-facing convenience: overwrite Echonet grouped forest with Echonet+Real side-by-side view when both exist.
    dataset_dir_map = {
        str(r.get("dataset_name", "")).strip().lower(): Path(r.get("dataset_out_dir")).expanduser().resolve()
        for r in dataset_results
        if isinstance(r, dict) and str(r.get("dataset_name", "")).strip() and r.get("dataset_out_dir") is not None
    }
    if "echonet" in dataset_dir_map and "real" in dataset_dir_map:
        echonet_overwrite_path = dataset_dir_map["echonet"] / f"rq2_grouped_delta_forest_{rq2_split_key}.png"
        echonet_focus_path = _plot_rq2_grouped_delta_forest_multi_dataset(
            dataset_results=dataset_results,
            split=rq2_split_key,
            out_path=echonet_overwrite_path,
            left_label=left_label,
            right_label=right_label,
            dpi=int(args.dpi),
            dataset_name_order=["echonet", "real"],
        )
        if echonet_focus_path is not None and Path(echonet_focus_path).is_file():
            print("RQ2 grouped delta forest overwritten for Echonet with Echonet+Real side-by-side view:")
            print(" ", echonet_focus_path)

    eff_metric_raw = str(args.rq2_efficiency_metric).strip()
    eff_suffix_main = _pareto_metric_suffix(eff_metric_raw)
    fps_grouped_forest_cross_dataset_path = None
    latency_grouped_forest_cross_dataset_path = None
    if eff_suffix_main == "fps":
        fps_grouped_forest_cross_dataset_path = _plot_fps_run_consistency_forest_multi_dataset(
            dataset_results=dataset_results,
            split=rq2_split_key,
            out_path=root_out_dir / f"run_consistency_forest_grouped_fps_{rq2_split_key}_cross_dataset.png",
            left_label=left_label,
            right_label=right_label,
            dpi=int(args.dpi),
            dataset_name_order=["real", "echonet"],
        )
        if (
            fps_grouped_forest_cross_dataset_path is not None
            and Path(fps_grouped_forest_cross_dataset_path).is_file()
        ):
            print("FPS grouped run-consistency forest (cross-dataset, dataset groups):")
            print(" ", fps_grouped_forest_cross_dataset_path)

        if "echonet" in dataset_dir_map and "real" in dataset_dir_map:
            fps_echonet_path = dataset_dir_map["echonet"] / "run_consistency_forest_grouped_fps.png"
            fps_echonet_focus_path = _plot_fps_run_consistency_forest_multi_dataset(
                dataset_results=dataset_results,
                split=rq2_split_key,
                out_path=fps_echonet_path,
                left_label=left_label,
                right_label=right_label,
                dpi=int(args.dpi),
                dataset_name_order=["real", "echonet"],
            )
            if fps_echonet_focus_path is not None and Path(fps_echonet_focus_path).is_file():
                print("FPS grouped run-consistency forest written to Echonet folder:")
                print(" ", fps_echonet_focus_path)

    latency_grouped_forest_cross_dataset_path = _plot_inference_time_ms_run_consistency_forest_multi_dataset(
        dataset_results=dataset_results,
        split=rq2_split_key,
        out_path=root_out_dir / f"run_consistency_forest_grouped_inference_time_ms_{rq2_split_key}_cross_dataset.png",
        left_label=left_label,
        right_label=right_label,
        dpi=int(args.dpi),
        dataset_name_order=["real", "echonet"],
    )
    if (
        latency_grouped_forest_cross_dataset_path is not None
        and Path(latency_grouped_forest_cross_dataset_path).is_file()
    ):
        print("Inference-time grouped run-consistency forest (cross-dataset, dataset groups):")
        print(" ", latency_grouped_forest_cross_dataset_path)

    if "echonet" in dataset_dir_map and "real" in dataset_dir_map:
        latency_echonet_path = dataset_dir_map["echonet"] / "run_consistency_forest_grouped_inference_time_ms.png"
        latency_echonet_focus_path = _plot_inference_time_ms_run_consistency_forest_multi_dataset(
            dataset_results=dataset_results,
            split=rq2_split_key,
            out_path=latency_echonet_path,
            left_label=left_label,
            right_label=right_label,
            dpi=int(args.dpi),
            dataset_name_order=["real", "echonet"],
        )
        if latency_echonet_focus_path is not None and Path(latency_echonet_focus_path).is_file():
            print("Inference-time grouped run-consistency forest written to Echonet folder:")
            print(" ", latency_echonet_focus_path)

    anatomy_boxplot_cross_dataset_path = _plot_rq2_anatomy_metric_boxplots_multi_dataset(
        dataset_results=dataset_results,
        split=rq2_split_key,
        out_path=root_out_dir / f"rq2_anatomy_metrics_boxplots_{rq2_split_key}_cross_dataset.png",
        left_label=left_label,
        right_label=right_label,
        dpi=int(args.dpi),
        dataset_name_order=["real", "echonet"],
    )
    if (
        anatomy_boxplot_cross_dataset_path is not None
        and Path(anatomy_boxplot_cross_dataset_path).is_file()
    ):
        print("RQ2 anatomy metric boxplots across runs (cross-dataset):")
        print(" ", anatomy_boxplot_cross_dataset_path)

    faceted_family_paths = _plot_faceted_comprehensive_family_figures(
        dataset_results=dataset_results,
        left_label=left_label,
        right_label=right_label,
        out_dir=root_out_dir,
        dpi=int(args.dpi),
    )
    if faceted_family_paths:
        print("Faceted comprehensive family plots:")
        for fp in faceted_family_paths:
            print(" ", fp)

    # Cross-dataset Pareto (still works with one dataset; fewer points).
    eff_metric = eff_metric_raw
    eff_suffix = eff_suffix_main
    quality_metrics = [
        str(m).strip()
        for m in (args.rq2_primary_metrics or [])
        if str(m).strip() and str(m).strip() != eff_metric
    ]
    pareto_points_df = _build_quality_efficiency_points(
        dataset_results=dataset_results,
        quality_metrics=quality_metrics,
        efficiency_metric=eff_metric,
        left_label=left_label,
        right_label=right_label,
    )
    avg_eff_plot_name = (
        "rq2_average_fps_by_dataset_model.png"
        if eff_suffix == "fps"
        else f"rq2_average_{eff_suffix}_by_dataset_model.png"
    )
    avg_eff_plot_path = _plot_dataset_model_avg_efficiency(
        points_df=pareto_points_df,
        efficiency_metric=eff_metric,
        out_path=root_out_dir / avg_eff_plot_name,
        left_label=left_label,
        right_label=right_label,
        dpi=int(args.dpi),
    )
    scored_pareto_df, quality_used = _score_quality_points(
        pareto_points_df,
        requested_metrics=quality_metrics,
    )
    pareto_csv_path = root_out_dir / "rq2_quality_efficiency_points.csv"
    if scored_pareto_df is not None and not scored_pareto_df.empty:
        out_cols = [
            "dataset",
            "model",
            "efficiency_metric",
            "efficiency_value",
            "primary_quality_score",
            "n_quality_metrics_used",
            "quality_metrics_used",
        ]
        for c in out_cols:
            if c not in scored_pareto_df.columns:
                scored_pareto_df[c] = np.nan
        scored_pareto_df[out_cols].to_csv(pareto_csv_path, index=False)
        pareto_plot_path = _plot_quality_efficiency_pareto(
            scored_df=scored_pareto_df,
            efficiency_metric=eff_metric,
            out_path=root_out_dir / f"rq2_quality_efficiency_pareto_{eff_suffix}.png",
            left_label=left_label,
            right_label=right_label,
            dpi=int(args.dpi),
        )
    else:
        warnings.warn("Skipping Pareto output because scored points table is empty.", RuntimeWarning)
        pareto_plot_path = None

    if pareto_csv_path.is_file():
        print("RQ2 quality-efficiency points CSV:")
        print(" ", pareto_csv_path)
    if avg_eff_plot_path is not None and Path(avg_eff_plot_path).is_file():
        print("RQ2 average efficiency plot by dataset and model:")
        print(" ", avg_eff_plot_path)
    if pareto_plot_path is not None and Path(pareto_plot_path).is_file():
        print("RQ2 quality-efficiency Pareto plot:")
        print(" ", pareto_plot_path)
        if quality_used:
            print("Pareto quality metrics used:")
            print(" ", ", ".join(quality_used))

    dataset_name_list = [str(r.get("dataset_name", "")).strip() for r in dataset_results]
    if str(args.qualitative_manifest_csv).strip():
        qpath = _plot_rq2_qualitative_panel(
            manifest_csv=args.qualitative_manifest_csv,
            dataset_names=dataset_name_list,
            out_path=root_out_dir / "rq2_qualitative_panel.png",
            strict=bool(args.rq2_strict_manifests),
            dpi=int(args.dpi),
        )
        if qpath is not None and Path(qpath).is_file():
            print("RQ2 qualitative panel:")
            print(" ", qpath)
    if str(args.gain_profile_manifest_csv).strip():
        gpath = _plot_rq2_gain_profile_overlay(
            manifest_csv=args.gain_profile_manifest_csv,
            dataset_names=dataset_name_list,
            out_path=root_out_dir / "rq2_gain_profile_overlay.png",
            strict=bool(args.rq2_strict_manifests),
            dpi=int(args.dpi),
        )
        if gpath is not None and Path(gpath).is_file():
            print("RQ2 gain-profile overlay:")
            print(" ", gpath)


if __name__ == "__main__":
    main()
