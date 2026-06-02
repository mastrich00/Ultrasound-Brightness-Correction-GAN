import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np
import math


_LOWER_BETTER_TOKENS = (
    "loss",
    "err",
    "error",
    "mae",
    "rmse",
    "l1",
    "wd",
    "violation",
    "mad",
    "distance",
    "dark_fraction",
    "fid",
    "kid",
    "profilel1",
)
_HIGHER_BETTER_TOKENS = (
    "ssim",
    "psnr",
    "corr",
    "nmi",
    "improve",
    "cwssim",
    "homogeneity",
    "energy",
    "cov",
)


def smooth_curve(points, factor=0.8):
    """
    Returns a smoothed version of points using a simple exponential moving average
    or rolling window, robust to short lists.
    """
    if len(points) < 5:
        return points

    # Use pandas rolling average for robust smoothing
    series = pd.Series(points)
    # Adaptive window size based on data length (e.g., 5% of epochs or minimum 5)
    win = max(5, int(len(points) * 0.05))
    smoothed = series.rolling(window=win, min_periods=1, center=False).mean().values
    return smoothed


def set_smart_ylim(ax, metric_name, data):
    """
    Sets y-axis limits to logical ranges for comparability.
    """
    m_lower = metric_name.lower()
    data_min = np.min(data) if len(data) > 0 else 0
    data_max = np.max(data) if len(data) > 0 else 1

    # 1. Bounded metrics [0, 1]
    if any(
        x in m_lower
        for x in [
            "ssim",
            "gradcorr",
            "nmi",
            "cwssim",
            "accuracy",
            "probability",
            "f1",
            "dice",
        ]
    ):
        ax.set_ylim(0, 1.05)  # 1.05 to leave room for the line at the top
        return

    # 2. PSNR (Starts at 0, goes up)
    if "psnr" in m_lower:
        ax.set_ylim(bottom=0)
        # Optional: set a reasonable ceiling if desired, e.g. 40dB for ultrasound
        # ax.set_ylim(0, max(40, data_max * 1.1))
        return

    # 3. Losses and generic positive metrics (Start at 0)
    # Only if data is strictly positive
    if data_min >= 0:
        ax.set_ylim(bottom=0)
        # Add 10% padding on top
        ax.set_ylim(top=data_max * 1.1)


def _finite_float(value):
    try:
        v = float(value)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return v


def _metric_direction(metric_name):
    """
    Return +1 for higher-is-better, -1 for lower-is-better, 0 when unknown.
    """
    k = str(metric_name).lower()
    if k.startswith("delta_"):
        return 1
    if any(tok in k for tok in _LOWER_BETTER_TOKENS):
        return -1
    if any(tok in k for tok in _HIGHER_BETTER_TOKENS):
        return 1
    return 0


def _split_test_metric_groups(metrics):
    """
    Split scalar test metrics into rough "lower is better", "higher is better",
    and uncategorized groups using metric-name heuristics.
    """
    low, high, other = {}, {}, {}
    for key, value in (metrics or {}).items():
        v = _finite_float(value)
        if v is None:
            continue
        direction = _metric_direction(key)
        if direction < 0:
            low[key] = v
        elif direction > 0:
            high[key] = v
        else:
            other[key] = v
    return low, high, other


def _extract_improvement_scalars(metrics):
    """
    Return explicit improvement scalars:
    - Delta_* metrics
    - *Improve* metrics
    """
    out = {}
    for key, value in (metrics or {}).items():
        v = _finite_float(value)
        if v is None:
            continue
        k = str(key).lower()
        if k.startswith("delta_") or ("improve" in k):
            out[key] = v
    return out


def _collect_bad_reference_improvements(metrics):
    """
    Build signed improvements from paired Bad_* and model metrics.
    Positive means model output is better than bad input.
    """
    out = {}
    metrics = metrics or {}
    for key, bad_value in metrics.items():
        if not str(key).startswith("Bad_"):
            continue
        metric_name = str(key)[4:]
        direction = _metric_direction(metric_name)
        if direction == 0:
            continue
        pred_value = _finite_float(metrics.get(metric_name))
        bad_value = _finite_float(bad_value)
        if pred_value is None or bad_value is None:
            continue
        signed_improvement = (
            (pred_value - bad_value) if direction > 0 else (bad_value - pred_value)
        )
        out[f"{metric_name} (vs bad)"] = signed_improvement
    return out


def _plot_anatomy_metric_summary(test_metrics, out_path):
    metrics = test_metrics or {}
    anatomy_rows = [
        ("AnatomyGradCorr_Input", "GradCorr: model vs input", "#4C78A8"),
        ("AnatomyGradCorr_Target", "GradCorr: model vs target", "#59A14F"),
        ("Bad_AnatomyGradCorr_Target", "GradCorr: input vs target", "#9C755F"),
        ("AnatomyNMI_Input", "NMI: model vs input", "#4C78A8"),
        ("AnatomyNMI_Target", "NMI: model vs target", "#59A14F"),
        ("Bad_AnatomyNMI_Target", "NMI: input vs target", "#9C755F"),
    ]
    names = []
    values = []
    colors = []
    for key, label, color in anatomy_rows:
        value = _finite_float(metrics.get(key))
        if value is None and key.endswith("_Input"):
            legacy_key = "AnatomyGradCorr" if "GradCorr" in key else "AnatomyNMI"
            value = _finite_float(metrics.get(legacy_key))
        if value is None:
            continue
        names.append(label)
        values.append(value)
        colors.append(color)

    if not values:
        return None

    fig_h = max(4.2, 0.52 * len(values) + 1.2)
    plt.figure(figsize=(10, fig_h))
    ax = plt.gca()
    y = np.arange(len(values))
    ax.barh(y, values, color=colors, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Metric value")
    ax.set_title("Anatomy Preservation Summary")
    ax.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def _plot_scalar_metric_group(metric_map, title, out_path, higher_is_better=False):
    if not metric_map:
        return None

    items = sorted(metric_map.items(), key=lambda kv: kv[1], reverse=higher_is_better)
    names = [k for k, _ in items]
    values = [v for _, v in items]
    y = np.arange(len(names))

    fig_h = max(4.0, 0.32 * len(names) + 1.2)
    plt.figure(figsize=(12, fig_h))
    ax = plt.gca()
    ax.barh(y, values, color="#4C78A8", alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Metric value")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def _plot_signed_improvement_group(metric_map, title, out_path):
    """
    Plot signed improvements where positive values indicate better performance.
    """
    if not metric_map:
        return None

    items = sorted(metric_map.items(), key=lambda kv: kv[1], reverse=True)
    names = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#59A14F" if v >= 0.0 else "#E15759" for v in values]
    y = np.arange(len(names))

    fig_h = max(4.0, 0.32 * len(names) + 1.2)
    plt.figure(figsize=(12, fig_h))
    ax = plt.gca()
    ax.barh(y, values, color=colors, alpha=0.92)
    ax.axvline(0.0, color="#444444", linewidth=1.1)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Signed improvement (+ better)")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def _plot_tgc_frame_distributions(tgc_eval_csv, out_path):
    if not tgc_eval_csv or not os.path.isfile(tgc_eval_csv):
        return []

    try:
        df = pd.read_csv(tgc_eval_csv)
    except Exception:
        return []
    if df.empty:
        return []

    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and c != "frame_index"
    ]
    if not numeric_cols:
        return []

    preferred = [
        "U_cov",
        "U_skew",
        "log_slope",
        "U_low",
        "enl_mean",
        "glcm_contrast_mean",
        "glcm_homogeneity_mean",
        "glcm_energy_mean",
        "glcm_entropy_mean",
        "niqe",
        "brisque",
        "tenengrad_mean",
        "gradient_energy_mean",
        "speckle_contrast_mean",
        "dark_fraction",
        "ref_l1",
        "ref_hist_wasserstein",
        "ref_nmi",
        "ref_cwssim",
    ]
    cols = [c for c in preferred if c in numeric_cols]
    for c in numeric_cols:
        if c not in cols:
            cols.append(c)
    if not cols:
        return []

    saved = []
    stem, ext = os.path.splitext(out_path)
    chunk_size = 8
    for chunk_idx, start in enumerate(range(0, len(cols), chunk_size), start=1):
        chunk = cols[start : start + chunk_size]
        n = len(chunk)
        n_cols = 2
        n_rows = int(math.ceil(n / float(n_cols)))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.4 * n_rows))
        axes = np.atleast_1d(axes).flatten()

        for i, col in enumerate(chunk):
            ax = axes[i]
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                ax.set_title(f"{col} (no finite data)")
                ax.axis("off")
                continue
            bins = int(min(40, max(10, vals.size // 5)))
            ax.hist(vals, bins=bins, color="#4C78A8", alpha=0.85)
            mu = float(np.mean(vals))
            ax.axvline(
                mu,
                color="#E45756",
                linestyle="--",
                linewidth=1.6,
                label=f"mean={mu:.4g}",
            )
            ax.set_title(col)
            ax.grid(True, axis="y", alpha=0.25)
            ax.legend(fontsize=8)

        for j in range(n, len(axes)):
            axes[j].axis("off")

        plt.tight_layout()
        page_path = (
            out_path if len(cols) <= chunk_size else f"{stem}_{chunk_idx:02d}{ext}"
        )
        plt.savefig(page_path, dpi=150)
        plt.close()
        saved.append(page_path)

    return saved


def _plot_inference_time_boxplot(inference_time_csv, out_path):
    if not inference_time_csv or not os.path.isfile(inference_time_csv):
        return None

    try:
        df = pd.read_csv(inference_time_csv)
    except Exception:
        return None
    if df.empty:
        return None

    time_col = None
    for candidate in ("inference_time_ms", "InferenceTimeMs", "latency_ms", "time_ms"):
        if candidate in df.columns:
            time_col = candidate
            break
    if time_col is None:
        return None

    model_col = None
    for candidate in ("model", "model_type", "model_name", "Model", "ModelType"):
        if candidate in df.columns:
            model_col = candidate
            break

    labels = []
    data = []
    if model_col is None:
        vals = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return None
        labels = ["model"]
        data = [vals]
    else:
        work = df[[model_col, time_col]].copy()
        work[time_col] = pd.to_numeric(work[time_col], errors="coerce")
        work = work.dropna(subset=[model_col])
        if work.empty:
            return None
        for model_name, group in work.groupby(model_col, sort=True):
            vals = group[time_col].to_numpy(dtype=np.float64)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            labels.append(str(model_name))
            data.append(vals)
        if not data:
            return None

    fig_w = max(7.5, 1.6 * len(labels) + 2.5)
    plt.figure(figsize=(fig_w, 5.2))
    ax = plt.gca()
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#9C755F")
        patch.set_alpha(0.32)
        patch.set_edgecolor("#2F2F2F")
    for med in bp["medians"]:
        med.set_color("#2F2F2F")
        med.set_linewidth(1.6)

    rng = np.random.default_rng(1337)
    for i, vals in enumerate(data, start=1):
        jitter = rng.uniform(-0.08, 0.08, size=vals.shape[0])
        ax.scatter(
            np.full(vals.shape[0], float(i), dtype=np.float64) + jitter,
            vals,
            s=16,
            alpha=0.45,
            color="#4C78A8",
            edgecolors="none",
        )
        med = float(np.median(vals))
        ax.text(
            i,
            med,
            f"{med:.2f} ms",
            fontsize=8,
            ha="center",
            va="bottom",
            color="#2F2F2F",
        )

    ax.set_ylabel("Inference time per sample (ms)")
    ax.set_title("Test Inference Time Distribution")
    ax.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def plot_test_evaluation_summary(
    test_metrics, out_dir, tgc_eval_csv=None, inference_time_csv=None
):
    """
    Create sensible one-shot plots for final test-set evaluation.
    Returns list of generated file paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    saved = []

    low, high, other = _split_test_metric_groups(test_metrics or {})
    p = _plot_scalar_metric_group(
        low,
        title="Test Metrics (Lower Is Better)",
        out_path=os.path.join(out_dir, "test_metrics_lower_better.png"),
        higher_is_better=False,
    )
    if p:
        saved.append(p)

    p = _plot_scalar_metric_group(
        high,
        title="Test Metrics (Higher Is Better)",
        out_path=os.path.join(out_dir, "test_metrics_higher_better.png"),
        higher_is_better=True,
    )
    if p:
        saved.append(p)

    p = _plot_scalar_metric_group(
        other,
        title="Test Metrics (Other)",
        out_path=os.path.join(out_dir, "test_metrics_other.png"),
        higher_is_better=False,
    )
    if p:
        saved.append(p)

    improvement_scalars = _extract_improvement_scalars(test_metrics or {})
    p = _plot_signed_improvement_group(
        improvement_scalars,
        title="Test Metrics (Explicit Improvements)",
        out_path=os.path.join(out_dir, "test_metrics_improvement_scalars.png"),
    )
    if p:
        saved.append(p)

    bad_vs_pred = _collect_bad_reference_improvements(test_metrics or {})
    p = _plot_signed_improvement_group(
        bad_vs_pred,
        title="Test Metrics (Model vs Bad Input Improvements)",
        out_path=os.path.join(out_dir, "test_metrics_improvement_vs_bad.png"),
    )
    if p:
        saved.append(p)

    anatomy_summary_path = _plot_anatomy_metric_summary(
        test_metrics or {},
        out_path=os.path.join(out_dir, "test_metrics_anatomy_summary.png"),
    )
    if anatomy_summary_path:
        saved.append(anatomy_summary_path)

    anatomy_improvements = {}
    for key in ("Delta_AnatomyGradCorr_Target", "Delta_AnatomyNMI_Target"):
        value = _finite_float((test_metrics or {}).get(key))
        if value is not None:
            anatomy_improvements[key] = value
    p = _plot_signed_improvement_group(
        anatomy_improvements,
        title="Test Metrics (Anatomy-Target Improvements)",
        out_path=os.path.join(out_dir, "test_metrics_anatomy_improvements.png"),
    )
    if p:
        saved.append(p)

    tgc_dist_paths = _plot_tgc_frame_distributions(
        tgc_eval_csv=tgc_eval_csv,
        out_path=os.path.join(out_dir, "test_tgc_frame_distributions.png"),
    )
    if tgc_dist_paths:
        saved.extend(tgc_dist_paths)

    if tgc_eval_csv:
        stem, ext = os.path.splitext(tgc_eval_csv)
        bad_input_csv = f"{stem}_bad_input{ext}"
        bad_input_paths = _plot_tgc_frame_distributions(
            tgc_eval_csv=bad_input_csv,
            out_path=os.path.join(
                out_dir, "test_tgc_frame_distributions_bad_input.png"
            ),
        )
        if bad_input_paths:
            saved.extend(bad_input_paths)

    if not inference_time_csv:
        default_inference_csv = os.path.join(out_dir, "inference_times_test.csv")
        if os.path.isfile(default_inference_csv):
            inference_time_csv = default_inference_csv
    p = _plot_inference_time_boxplot(
        inference_time_csv=inference_time_csv,
        out_path=os.path.join(out_dir, "test_inference_time_boxplot.png"),
    )
    if p:
        saved.append(p)

    return saved


def plot_training_curves(history, out_dir, cfg=None):
    """
    history: dict with lists for various metrics.
    Plots all available metrics in organized subplots.
    cfg: optional config for visualization settings
    """
    os.makedirs(out_dir, exist_ok=True)

    # Get visualization config
    vis_cfg = cfg.get("visualization", {}) if cfg else {}

    # Separate metrics by type
    loss_metrics = []
    similarity_metrics = []
    other_metrics = []
    nr_tgc_metrics = []
    clip_tgc_metrics = []
    temporal_metrics = []
    harmonization_metrics = []
    gain_profile_metrics = []

    harmonization_metric_keys = {
        "maskedl1",
        "maskedssim",
        "nmi",
        "anatomynmi",
        "anatomygradcorr",
        "histwd",
        "histwdimprove",
        "histwddepth",
        "histwddepthimprove",
    }
    gain_profile_metric_keys = {
        "gaingt_logmae",
        "gaingt_logrmse",
        "gaingt_profileerr",
        "gaingt_profilecorr",
        "gaingt_profileslopeerr",
        "gaingt_profilecurverr",
    }

    for key in history.keys():
        if not history[key]:  # Skip empty lists
            continue
        key_lower = key.lower()
        if key in ("TemporalSeqMAD", "TemporalSeqProfileL1") or key.startswith(
            "TGCClip_temporal_"
        ):
            temporal_metrics.append(key)
        if key.startswith("TGCClip_"):
            clip_tgc_metrics.append(key)
        elif key.startswith("NR_"):
            nr_tgc_metrics.append(key)
        elif key_lower in harmonization_metric_keys or key_lower.startswith("anatomy"):
            harmonization_metrics.append(key)
        elif key_lower in gain_profile_metric_keys:
            gain_profile_metrics.append(key)
        elif any(term in key_lower for term in ["loss", "l1", "mse", "mae", "error"]):
            loss_metrics.append(key)
        elif any(
            term in key_lower
            for term in [
                "ssim",
                "psnr",
                "gradcorr",
                "histogram",
                "similarity",
                "correlation",
            ]
        ):
            similarity_metrics.append(key)
        else:
            other_metrics.append(key)

    # --- Helper to plot raw + smooth ---
    def plot_metric_with_smooth(ax, data, label, color=None):
        epochs = range(1, len(data) + 1)
        # Plot raw data faintly
        ax.plot(epochs, data, alpha=0.25, color=color, linewidth=1)
        # Plot smoothed data boldly
        smooth = smooth_curve(data)
        (line,) = ax.plot(
            epochs, smooth, label=label, alpha=1.0, color=color, linewidth=2
        )
        return line.get_color()

    # 1. Plot all loss metrics together
    if loss_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in loss_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Loss Value")
        plt.title("Training and Validation Losses")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        set_smart_ylim(ax, "loss", [v for m in loss_metrics for v in history[m]])
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "all_losses.png"), dpi=150)
        plt.close()

        # Also save individual loss plots
        if vis_cfg.get("save_individual_plots", True):
            for metric in loss_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(ax, history[metric], metric, color="blue")
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    set_smart_ylim(ax, metric, history[metric])
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"loss_{metric}.png"), dpi=150)
                    plt.close()

    # 2. Plot all similarity metrics together
    if similarity_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        # Collect all data to determine global range if needed,
        # but similarity metrics often have different scales (PSNR vs SSIM),
        # so we just plot them. Normalization might be needed for a combined plot
        # but raw is safer.
        for metric in similarity_metrics:
            if len(history[metric]) > 0:
                # Use secondary axis for PSNR if mixed with [0,1] metrics?
                # For simplicity, just plot standard.
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("Similarity Metrics (Higher is Better)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        # Don't forceylim here as scales mix (PSNR=20, SSIM=0.5)
        plt.ylim(bottom=0)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "all_similarity_metrics.png"), dpi=150)
        plt.close()

        # Individual plots
        if vis_cfg.get("save_individual_plots", True):
            for metric in similarity_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(ax, history[metric], metric, color="green")
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    set_smart_ylim(ax, metric, history[metric])
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"metric_{metric}.png"), dpi=150)
                    plt.close()

    # 3. Plot GAN losses separately
    gan_metrics = [
        m
        for m in history.keys()
        if any(term in m.lower() for term in ["train_g", "train_d", "g_", "d_", "gan"])
    ]
    if gan_metrics:
        plt.figure(figsize=(10, 5))
        ax = plt.gca()
        for metric in gan_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("GAN Training Losses")
        plt.legend()
        plt.grid(True, alpha=0.3)
        set_smart_ylim(ax, "loss", [v for m in gan_metrics for v in history[m]])
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "gan_losses.png"), dpi=150)
        plt.close()

    # 4. Plot optional no-reference TGC clip metrics together
    if nr_tgc_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in nr_tgc_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("No-Reference TGC Clip Metrics")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        finite_values = []
        for metric in nr_tgc_metrics:
            finite_values.extend([v for v in history[metric] if np.isfinite(v)])
        if finite_values:
            set_smart_ylim(ax, "nr_tgc", finite_values)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "no_reference_tgc_metrics.png"), dpi=150)
        plt.close()

        if vis_cfg.get("save_individual_plots", True):
            for metric in nr_tgc_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(
                        ax, history[metric], metric, color="darkcyan"
                    )
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    finite_data = [v for v in history[metric] if np.isfinite(v)]
                    if finite_data:
                        set_smart_ylim(ax, metric, finite_data)
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"nr_{metric}.png"), dpi=150)
                    plt.close()

    # 5. Plot clip-level tgc_eval metrics together
    if clip_tgc_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in clip_tgc_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("Clip-Level TGC Eval Metrics")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        finite_values = []
        for metric in clip_tgc_metrics:
            finite_values.extend([v for v in history[metric] if np.isfinite(v)])
        if finite_values:
            set_smart_ylim(ax, "other", finite_values)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "clip_tgc_eval_metrics.png"), dpi=150)
        plt.close()

        if vis_cfg.get("save_individual_plots", True):
            for metric in clip_tgc_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(
                        ax, history[metric], metric, color="darkorange"
                    )
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    finite_data = [v for v in history[metric] if np.isfinite(v)]
                    if finite_data:
                        set_smart_ylim(ax, metric, finite_data)
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"clip_{metric}.png"), dpi=150)
                    plt.close()

    # 5b. Plot dedicated temporal consistency metrics
    if temporal_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in temporal_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value (lower is better)")
        plt.title("Temporal Consistency Metrics")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        finite_values = []
        for metric in temporal_metrics:
            finite_values.extend([v for v in history[metric] if np.isfinite(v)])
        if finite_values:
            set_smart_ylim(ax, "loss", finite_values)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "temporal_consistency_metrics.png"), dpi=150)
        plt.close()

        if vis_cfg.get("save_individual_plots", True):
            for metric in temporal_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(ax, history[metric], metric, color="purple")
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    finite_data = [v for v in history[metric] if np.isfinite(v)]
                    if finite_data:
                        set_smart_ylim(ax, "loss", finite_data)
                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(out_dir, f"temporal_{metric}.png"), dpi=150
                    )
                    plt.close()

    # 6. Plot paired harmonization/anatomy metrics together
    if harmonization_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in harmonization_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("Paired Harmonization / Anatomy Metrics")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        finite_values = []
        for metric in harmonization_metrics:
            finite_values.extend([v for v in history[metric] if np.isfinite(v)])
        if finite_values:
            set_smart_ylim(ax, "other", finite_values)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "harmonization_metrics.png"), dpi=150)
        plt.close()

        if vis_cfg.get("save_individual_plots", True):
            for metric in harmonization_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(
                        ax, history[metric], metric, color="darkgreen"
                    )
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    finite_data = [v for v in history[metric] if np.isfinite(v)]
                    if finite_data:
                        set_smart_ylim(ax, metric, finite_data)
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"harm_{metric}.png"), dpi=150)
                    plt.close()

    # 7. Plot gain-profile fidelity metrics together
    if gain_profile_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in gain_profile_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("Gain Profile Fidelity Metrics")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        finite_values = []
        for metric in gain_profile_metrics:
            finite_values.extend([v for v in history[metric] if np.isfinite(v)])
        if finite_values:
            set_smart_ylim(ax, "other", finite_values)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "gain_profile_metrics.png"), dpi=150)
        plt.close()

        if vis_cfg.get("save_individual_plots", True):
            for metric in gain_profile_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(
                        ax, history[metric], metric, color="darkred"
                    )
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    finite_data = [v for v in history[metric] if np.isfinite(v)]
                    if finite_data:
                        set_smart_ylim(ax, metric, finite_data)
                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(out_dir, f"gainprof_{metric}.png"), dpi=150
                    )
                    plt.close()

    # 7b. Plot metrics that do not fit the standard buckets yet
    if other_metrics:
        plt.figure(figsize=(12, 6))
        ax = plt.gca()
        for metric in other_metrics:
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)

        plt.xlabel("Epoch")
        plt.ylabel("Metric Value")
        plt.title("Additional Metrics")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.grid(True, alpha=0.3)
        finite_values = []
        for metric in other_metrics:
            finite_values.extend([v for v in history[metric] if np.isfinite(v)])
        if finite_values:
            set_smart_ylim(ax, "other", finite_values)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "other_metrics.png"), dpi=150)
        plt.close()

        if vis_cfg.get("save_individual_plots", True):
            for metric in other_metrics:
                if len(history[metric]) > 0:
                    plt.figure(figsize=(8, 4))
                    ax = plt.gca()
                    plot_metric_with_smooth(
                        ax, history[metric], metric, color="slateblue"
                    )
                    plt.xlabel("Epoch")
                    plt.ylabel(metric)
                    plt.title(f"{metric} Over Time")
                    plt.grid(True, alpha=0.3)
                    finite_data = [v for v in history[metric] if np.isfinite(v)]
                    if finite_data:
                        set_smart_ylim(ax, metric, finite_data)
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"other_{metric}.png"), dpi=150)
                    plt.close()

    # 8. Create comprehensive subplot view
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    plot_idx = 0

    # Plot 1: GAN losses
    if "train_G" in history and len(history["train_G"]) > 0:
        ax = axes[plot_idx]
        plot_metric_with_smooth(ax, history["train_G"], "Generator", color="red")
        if "train_D" in history and len(history["train_D"]) > 0:
            plot_metric_with_smooth(
                ax, history["train_D"], "Discriminator", color="blue"
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("GAN Losses")
        ax.legend()
        ax.grid(True, alpha=0.3)
        set_smart_ylim(ax, "loss", history["train_G"])
        plot_idx += 1

    # Plot 2: Reconstruction losses
    ax = axes[plot_idx]
    recon_metrics = ["L1", "PatchL1", "Perceptual"]
    colors = ["blue", "orange", "green"]
    data_points = []
    for metric, color in zip(recon_metrics, colors):
        if metric in history and len(history[metric]) > 0:
            plot_metric_with_smooth(ax, history[metric], metric, color=color)
            data_points.extend(history[metric])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Reconstruction Losses")
    if data_points:
        ax.legend()
        set_smart_ylim(ax, "loss", data_points)
    ax.grid(True, alpha=0.3)
    plot_idx += 1

    # Plot 3: Image quality metrics
    ax = axes[plot_idx]
    quality_metrics = ["SSIM", "PSNR"]
    colors = ["purple", "brown"]

    # Create twin axis if both PSNR and SSIM are present because scales differ widely
    has_ssim = "SSIM" in history and len(history["SSIM"]) > 0
    has_psnr = "PSNR" in history and len(history["PSNR"]) > 0

    if has_ssim and has_psnr:
        # SSIM on left
        plot_metric_with_smooth(ax, history["SSIM"], "SSIM", color="purple")
        ax.set_ylabel("SSIM", color="purple")
        ax.set_ylim(0, 1.05)

        # PSNR on right
        ax2 = ax.twinx()
        plot_metric_with_smooth(ax2, history["PSNR"], "PSNR", color="brown")
        ax2.set_ylabel("PSNR", color="brown")
        ax2.set_ylim(bottom=0)

        ax.set_title("Image Quality Metrics")
        ax.set_xlabel("Epoch")
    else:
        # Standard single axis
        for metric, color in zip(quality_metrics, colors):
            if metric in history and len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric, color=color)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title("Image Quality Metrics")
        if any(m in history for m in quality_metrics):
            ax.legend()
            # If only SSIM, limit to 1. If PSNR, limit 0 to inf
            if has_ssim and not has_psnr:
                ax.set_ylim(0, 1.05)
            else:
                ax.set_ylim(bottom=0)

    ax.grid(True, alpha=0.3)
    plot_idx += 1

    # Plot 4: Robust similarity metrics
    ax = axes[plot_idx]
    robust_metrics = ["GradCorr", "Histogram"]
    colors = ["teal", "magenta"]
    data_points = []
    for metric, color in zip(robust_metrics, colors):
        if metric in history and len(history[metric]) > 0:
            plot_metric_with_smooth(ax, history[metric], metric, color=color)
            data_points.extend(history[metric])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Similarity")
    ax.set_title("Robust Similarity Metrics")
    if data_points:
        ax.legend()
        set_smart_ylim(ax, "gradcorr", data_points)  # Forces 0-1
    ax.grid(True, alpha=0.3)
    plot_idx += 1

    # Plot 5: Component losses
    ax = axes[plot_idx]
    component_metrics = [
        m
        for m in history.keys()
        if len(history[m]) > 0
        and any(term in m.lower() for term in ["edge", "illum", "gain", "residual"])
    ]
    data_points = []
    if component_metrics:
        # Sort by mean value to plot smaller losses on top if desired, or just limit count
        for i, metric in enumerate(component_metrics[:5]):
            if len(history[metric]) > 0:
                plot_metric_with_smooth(ax, history[metric], metric)
                data_points.extend(history[metric])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Component Losses")
        ax.legend()
        ax.grid(True, alpha=0.3)
        if data_points:
            set_smart_ylim(ax, "loss", data_points)
    plot_idx += 1

    # Plot 6: Clip-level / no-reference TGC metrics or remaining metrics
    ax = axes[plot_idx]
    data_points = []
    if clip_tgc_metrics:
        for metric in clip_tgc_metrics[:4]:
            plot_metric_with_smooth(ax, history[metric], metric)
            data_points.extend([v for v in history[metric] if np.isfinite(v)])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title("Clip-Level TGC Eval")
        ax.legend()
        ax.grid(True, alpha=0.3)
        if data_points:
            set_smart_ylim(ax, "other", data_points)
    elif nr_tgc_metrics:
        for metric in nr_tgc_metrics[:4]:
            plot_metric_with_smooth(ax, history[metric], metric)
            data_points.extend([v for v in history[metric] if np.isfinite(v)])
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title("No-Reference TGC Metrics")
        ax.legend()
        ax.grid(True, alpha=0.3)
        if data_points:
            set_smart_ylim(ax, "other", data_points)
    else:
        check_list = [
            "train_G",
            "train_D",
            "L1",
            "PatchL1",
            "Perceptual",
            "SSIM",
            "PSNR",
            "GradCorr",
            "Histogram",
        ] + component_metrics
        remaining_metrics = [
            m for m in history.keys() if m not in check_list and len(history[m]) > 0
        ]
        if remaining_metrics:
            for metric in remaining_metrics[:3]:
                plot_metric_with_smooth(ax, history[metric], metric)
                data_points.extend([v for v in history[metric] if np.isfinite(v)])
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Value")
            ax.set_title("Other Metrics")
            ax.legend()
            ax.grid(True, alpha=0.3)
            if data_points:
                set_smart_ylim(ax, "other", data_points)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "comprehensive_metrics.png"), dpi=150)
    plt.close()

    # 5. Create a summary CSV file
    csv_path = os.path.join(out_dir, "training_history.csv")
    max_len = max([len(v) for v in history.values() if isinstance(v, list)], default=0)

    with open(csv_path, "w") as f:
        # Write header
        headers = list(history.keys())
        f.write("Epoch," + ",".join(headers) + "\n")

        # Write data row by row
        for epoch in range(max_len):
            row = [str(epoch + 1)]
            for header in headers:
                if epoch < len(history[header]):
                    row.append(str(history[header][epoch]))
                else:
                    row.append("")
            f.write(",".join(row) + "\n")

    # 6. Call additional visualization functions
    if vis_cfg.get("plot_comparisons", []):
        plot_metric_comparison(history, vis_cfg["plot_comparisons"], out_dir)

    if vis_cfg.get("create_html_report", False):
        create_metric_report(history, out_dir)

    print(f"Plots saved to {out_dir}")
    print(f"CSV history saved to {csv_path}")


def plot_metric_comparison(history, metric_pairs, out_dir):
    """
    Plot comparison between pairs of metrics (e.g., L1 vs PatchL1)
    """
    os.makedirs(out_dir, exist_ok=True)

    for metric1, metric2 in metric_pairs:
        if metric1 in history and metric2 in history:
            if len(history[metric1]) > 0 and len(history[metric2]) > 0:
                epochs = list(range(1, len(history[metric1]) + 1))

                fig, ax1 = plt.subplots(figsize=(10, 5))

                color1 = "tab:blue"
                ax1.set_xlabel("Epoch")
                ax1.set_ylabel(metric1, color=color1)
                ax1.plot(epochs, history[metric1], color=color1, alpha=0.3, linewidth=1)
                ax1.plot(
                    epochs,
                    smooth_curve(history[metric1]),
                    color=color1,
                    linewidth=2,
                    label=metric1,
                )
                ax1.tick_params(axis="y", labelcolor=color1)
                set_smart_ylim(ax1, metric1, history[metric1])

                ax2 = ax1.twinx()
                color2 = "tab:red"
                ax2.set_ylabel(metric2, color=color2)
                ax2.plot(
                    epochs,
                    history[metric2],
                    color=color2,
                    alpha=0.3,
                    linewidth=1,
                    linestyle="--",
                )
                ax2.plot(
                    epochs,
                    smooth_curve(history[metric2]),
                    color=color2,
                    linewidth=2,
                    linestyle="--",
                    label=metric2,
                )
                ax2.tick_params(axis="y", labelcolor=color2)
                set_smart_ylim(ax2, metric2, history[metric2])

                plt.title(f"{metric1} vs {metric2} Comparison")
                fig.tight_layout()
                plt.savefig(
                    os.path.join(out_dir, f"comparison_{metric1}_vs_{metric2}.png"),
                    dpi=150,
                )
                plt.close()


def create_metric_report(history, out_dir):
    """
    Create a comprehensive HTML report of all metrics
    """
    os.makedirs(out_dir, exist_ok=True)

    # Get current date
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Calculate summary statistics
    summary_stats = {}
    for metric, values in history.items():
        if values:
            stats = {
                "current": values[-1],
                "best": min(values)
                if any(term in metric.lower() for term in ["loss", "l1", "error"])
                else max(values),
                "worst": max(values)
                if any(term in metric.lower() for term in ["loss", "l1", "error"])
                else min(values),
                "mean": np.mean(values),
                "std": np.std(values),
                "trend": "improving"
                if (values[-1] < values[0] and "loss" in metric.lower())
                or (values[-1] > values[0] and "ssim" in metric.lower())
                else "stable",
            }
            summary_stats[metric] = stats

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Training Metrics Report</title>
        <style>
            body {{ font-family: sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
            .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; }}
            .metric-card {{ background: white; border: 1px solid #ddd; padding: 15px; border-radius: 4px; margin-bottom: 10px; }}
            .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 15px; }}
            img {{ max-width: 100%; height: auto; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Training Report - {current_date}</h1>
            <div class="grid">
    """

    for metric, stats in summary_stats.items():
        html_content += f"""
                <div class="metric-card">
                    <h3>{metric}</h3>
                    <p>Current: <b>{stats['current']:.4f}</b></p>
                    <p>Best: {stats['best']:.4f}</p>
                    <p>Mean: {stats['mean']:.4f}</p>
                </div>
        """

    html_content += """
            </div>
            <h2>Plots</h2>
            <div class="grid">
    """

    image_files = sorted([f for f in os.listdir(out_dir) if f.endswith(".png")])
    for img in image_files:
        html_content += f"""
                <div>
                    <h4>{img}</h4>
                    <img src="{img}" loading="lazy">
                </div>
        """

    html_content += """
            </div>
        </div>
    </body>
    </html>
    """

    with open(os.path.join(out_dir, "metrics_report.html"), "w") as f:
        f.write(html_content)
