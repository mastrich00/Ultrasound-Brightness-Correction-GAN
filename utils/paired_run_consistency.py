from __future__ import annotations

from collections import Counter
import json
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

try:
    from scipy.stats import binomtest, t, wilcoxon
except Exception:  # pragma: no cover - SciPy subset installs
    binomtest = None
    t = None
    wilcoxon = None


RELATIVE_FORMULA_TEXT = (
    "signed_rel = 2 * (s * (enhanced - bad)) / (abs(enhanced) + abs(bad) + eps), "
    "s=+1(higher), s=-1(lower)"
)

DEFAULT_METRIC_DIRECTION = {
    "PSNR": "higher",
    "SSIM": "higher",
    "L1": "lower",
    "GradCorr": "higher",
    "PatchL1": "lower",
    "Histogram": "higher",
    "MaskedL1": "lower",
    "MaskedSSIM": "higher",
    "AnatomyGradCorr_Target": "higher",
    "AnatomyNMI_Target": "higher",
    "HistWD": "lower",
    "HistWDDepth": "lower",
    "FID": "lower",
    "KID": "lower",
    "TGCProfileErr": "lower",
    "TGCProfileCorr": "higher",
    "TGCImprove": "higher",
    "GainGT_MAE": "lower",
    "GainGT_RMSE": "lower",
}

# Metrics that are already exported as a signed improvement ratio in the CSV
# `value` field. For these, re-deriving a symmetric relative score from
# `bad_value`/`enhanced_value` can invert or distort the intended sign.
RAW_RELATIVE_PREFERRED_METRICS = {
    "tgcimprove",
}

_LOWER_TOKENS = (
    "loss",
    "err",
    "error",
    "mae",
    "rmse",
    "l1",
    "wd",
    "fid",
    "kid",
    "distance",
)

_HIGHER_TOKENS = (
    "ssim",
    "psnr",
    "corr",
    "nmi",
    "improve",
    "homogeneity",
    "energy",
)


def _finite_float(value):
    try:
        out = float(value)
    except Exception:
        return None
    if not math.isfinite(out):
        return None
    return out


def _as_optional_text(value):
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    # Treat common null-like strings as missing so defaults are used.
    if text.lower() in {"none", "null"}:
        return ""
    return text


def normalize_metric_direction(direction, default="higher"):
    d = str(direction).strip().lower()
    if d in ("higher", "high", "maximize", "max", "greater"):
        return "higher"
    if d in ("lower", "low", "minimize", "min", "smaller"):
        return "lower"
    return str(default).strip().lower()


def _infer_metric_direction(metric_name, default="higher"):
    key = str(metric_name).strip().lower()
    if key in ("",):
        return normalize_metric_direction(default)
    if key in (k.lower() for k in DEFAULT_METRIC_DIRECTION):
        for raw_key, raw_dir in DEFAULT_METRIC_DIRECTION.items():
            if raw_key.lower() == key:
                return normalize_metric_direction(raw_dir)
    if any(tok in key for tok in _LOWER_TOKENS):
        return "lower"
    if any(tok in key for tok in _HIGHER_TOKENS):
        return "higher"
    return normalize_metric_direction(default)


def _prefer_raw_relative_value(metric_name):
    return str(metric_name).strip().lower() in RAW_RELATIVE_PREFERRED_METRICS


def merge_metric_direction(default_map=None, override_map=None):
    merged = dict(DEFAULT_METRIC_DIRECTION if default_map is None else default_map)
    if isinstance(override_map, dict):
        for raw_key, raw_dir in override_map.items():
            key = str(raw_key).strip()
            if not key:
                continue
            merged[key] = normalize_metric_direction(
                raw_dir, default=merged.get(key, "higher")
            )
    return merged


def load_metric_direction_override(path):
    p = Path(path).expanduser().resolve()
    with p.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Metric-direction override must be a JSON object: {p}")
    out = {}
    for raw_key, raw_dir in payload.items():
        key = str(raw_key).strip()
        if not key:
            continue
        out[key] = normalize_metric_direction(raw_dir, default="higher")
    return out


def _direction_sign(direction):
    return 1.0 if normalize_metric_direction(direction) == "higher" else -1.0


def signed_delta_from_values(bad_value, enhanced_value, direction):
    b = _finite_float(bad_value)
    e = _finite_float(enhanced_value)
    if b is None or e is None:
        return float("nan")
    return float(_direction_sign(direction) * (e - b))


def signed_relative_symmetric(bad_value, enhanced_value, direction, eps=1e-6):
    b = _finite_float(bad_value)
    e = _finite_float(enhanced_value)
    if b is None or e is None:
        return float("nan")
    den = abs(e) + abs(b) + float(max(1e-12, eps))
    if not math.isfinite(den) or den <= 0.0:
        return float("nan")
    num = _direction_sign(direction) * (e - b)
    out = 2.0 * num / den
    return float(out) if math.isfinite(out) else float("nan")


def resolve_paired_quality_values_csv(run_dir, split):
    run_dir = Path(run_dir).expanduser().resolve()
    split = str(split).strip().lower()
    final_csv = (
        run_dir
        / split
        / "paired_quality"
        / f"paired_metrics_diff_boxplot_{split}_values.csv"
    )
    if final_csv.is_file():
        return final_csv

    by_epoch_root = run_dir / split / "by_epoch"
    candidates = sorted(
        by_epoch_root.glob(
            f"e*/paired_quality/paired_metrics_diff_boxplot_{split}_values.csv"
        )
    )
    if candidates:
        return candidates[-1]

    raise FileNotFoundError(
        f"Could not find paired-quality values CSV for split={split!r} under run={run_dir}"
    )


def load_run_split_samples(
    values_csv_path,
    run_id,
    split,
    metric_direction=None,
    eps=1e-6,
):
    metric_direction = merge_metric_direction(override_map=metric_direction)
    csv_path = Path(values_csv_path).expanduser().resolve()
    df = pd.read_csv(csv_path)
    required = {"value_type", "metric", "sample_index", "value"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"CSV missing required columns {missing}: {csv_path}")

    rel_df = df[
        df["value_type"].astype(str).str.strip().str.lower() == "relative"
    ].copy()
    if rel_df.empty:
        warnings.warn(
            f"No relative rows found in {csv_path}; skipping.", RuntimeWarning
        )
        return pd.DataFrame(
            columns=[
                "run_id",
                "run_dir",
                "split",
                "metric",
                "sample_index",
                "signed_rel_improvement",
                "signed_delta",
                "bad_value",
                "enhanced_value",
                "metric_direction",
                "relative_formula",
                "source_mode",
                "csv_path",
            ]
        )

    out_rows = []
    for _, row in rel_df.iterrows():
        metric = str(row.get("metric", "")).strip()
        if not metric:
            continue
        prefer_raw_relative = _prefer_raw_relative_value(metric)
        direction = normalize_metric_direction(
            row.get(
                "metric_direction",
                metric_direction.get(metric, _infer_metric_direction(metric)),
            )
        )
        bad_value = _finite_float(row.get("bad_value"))
        enhanced_value = _finite_float(row.get("enhanced_value"))
        signed_delta = _finite_float(row.get("signed_delta"))
        signed_rel_col = _finite_float(row.get("signed_rel_symmetric"))
        raw_relative = _finite_float(row.get("value"))

        source_mode = None
        signed_rel = None
        if prefer_raw_relative and raw_relative is not None:
            signed_rel = float(raw_relative)
            source_mode = "preferred_raw_relative_value"
        elif signed_rel_col is not None:
            signed_rel = float(signed_rel_col)
            source_mode = "csv_signed_rel_symmetric"
        elif bad_value is not None and enhanced_value is not None:
            signed_rel = signed_relative_symmetric(
                bad_value=bad_value,
                enhanced_value=enhanced_value,
                direction=direction,
                eps=eps,
            )
            source_mode = "recomputed_from_bad_enhanced"
        elif raw_relative is not None:
            signed_rel = float(raw_relative)
            source_mode = "legacy_relative_value"
        else:
            continue

        if signed_delta is None:
            if prefer_raw_relative and raw_relative is not None:
                signed_delta = float(raw_relative)
            elif bad_value is not None and enhanced_value is not None:
                signed_delta = signed_delta_from_values(
                    bad_value=bad_value,
                    enhanced_value=enhanced_value,
                    direction=direction,
                )
        if signed_delta is None:
            signed_delta = float("nan")

        sample_index = _finite_float(row.get("sample_index"))
        if sample_index is None:
            sample_index = float("nan")

        out_rows.append(
            {
                "run_id": str(run_id),
                "run_dir": str(csv_path.parent.parent.parent),
                "split": str(split).strip().lower(),
                "metric": metric,
                "sample_index": int(sample_index)
                if math.isfinite(sample_index)
                else -1,
                "signed_rel_improvement": float(signed_rel),
                "signed_delta": float(signed_delta),
                "bad_value": float(bad_value)
                if bad_value is not None
                else float("nan"),
                "enhanced_value": float(enhanced_value)
                if enhanced_value is not None
                else float("nan"),
                "metric_direction": direction,
                "relative_formula": str(
                    row.get("relative_formula", RELATIVE_FORMULA_TEXT)
                ),
                "source_mode": source_mode,
                "csv_path": str(csv_path),
            }
        )

    return pd.DataFrame(out_rows)


def collect_cross_run_samples(
    run_dirs,
    splits=("val", "test"),
    metric_direction=None,
    eps=1e-6,
    strict=False,
):
    metric_direction = merge_metric_direction(override_map=metric_direction)

    resolved_run_dirs = [
        Path(raw_run_dir).expanduser().resolve() for raw_run_dir in run_dirs
    ]
    run_name_counts = Counter(run_dir.name for run_dir in resolved_run_dirs)
    run_id_map = {}
    used_run_ids = set()
    for run_dir in resolved_run_dirs:
        if run_name_counts[run_dir.name] > 1:
            parent_name = str(run_dir.parent.name).strip()
            base_run_id = (
                f"{parent_name}__{run_dir.name}" if parent_name else str(run_dir)
            )
        else:
            base_run_id = run_dir.name
        run_id = str(base_run_id)
        dedupe_idx = 2
        while run_id in used_run_ids:
            run_id = f"{base_run_id}__{dedupe_idx:02d}"
            dedupe_idx += 1
        used_run_ids.add(run_id)
        run_id_map[run_dir] = run_id

    out_frames = []
    for run_dir in resolved_run_dirs:
        run_id = run_id_map.get(run_dir, run_dir.name)
        if not run_dir.is_dir():
            msg = f"Run directory does not exist: {run_dir}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue
        for split in splits:
            split_key = str(split).strip().lower()
            try:
                csv_path = resolve_paired_quality_values_csv(run_dir, split=split_key)
            except Exception as exc:
                msg = f"Could not resolve values CSV for run={run_dir.name}, split={split_key}: {exc}"
                if strict:
                    raise
                warnings.warn(msg, RuntimeWarning)
                continue
            sdf = load_run_split_samples(
                values_csv_path=csv_path,
                run_id=run_id,
                split=split_key,
                metric_direction=metric_direction,
                eps=eps,
            )
            if sdf.empty:
                warnings.warn(
                    f"No usable rows for run={run_dir.name}, split={split_key} ({csv_path}).",
                    RuntimeWarning,
                )
                continue
            sdf["run_dir"] = str(run_dir)
            out_frames.append(sdf)
    if not out_frames:
        return pd.DataFrame(
            columns=[
                "run_id",
                "run_dir",
                "split",
                "metric",
                "sample_index",
                "signed_rel_improvement",
                "signed_delta",
                "bad_value",
                "enhanced_value",
                "metric_direction",
                "relative_formula",
                "source_mode",
                "csv_path",
            ]
        )
    return pd.concat(out_frames, axis=0, ignore_index=True)


def compute_run_level_summary(samples_df):
    if samples_df is None or samples_df.empty:
        return pd.DataFrame(
            columns=[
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
        )

    rows = []
    for (run_id, split, metric), g in samples_df.groupby(
        ["run_id", "split", "metric"], dropna=False
    ):
        vals = pd.to_numeric(g["signed_rel_improvement"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        rows.append(
            {
                "run_id": str(run_id),
                "run_dir": str(g["run_dir"].iloc[0]) if "run_dir" in g.columns else "",
                "split": str(split),
                "metric": str(metric),
                "effect_median": float(np.median(vals)),
                "effect_mean": float(np.mean(vals)),
                "effect_std": float(np.std(vals)),
                "effect_iqr": float(q75 - q25),
                "n_samples": int(vals.size),
                "n_positive": int(np.sum(vals > 0.0)),
                "fraction_positive": float(np.mean(vals > 0.0)),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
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
        )
    out = pd.DataFrame(rows)
    out = out.sort_values(["split", "metric", "run_id"], kind="mergesort").reset_index(
        drop=True
    )
    return out


def bootstrap_center_interval(
    values, center="median", n_boot=2000, ci=0.95, random_seed=2026
):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    center_key = str(center).strip().lower()
    if center_key not in ("median", "mean"):
        raise ValueError(f"Unsupported center: {center}")
    center_val = float(np.median(arr) if center_key == "median" else np.mean(arr))
    if arr.size == 1:
        return center_val, center_val, center_val

    n_boot = max(50, int(n_boot))
    rng = np.random.default_rng(int(random_seed))
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    sampled = arr[idx]
    if center_key == "median":
        boot_vals = np.median(sampled, axis=1)
    else:
        boot_vals = np.mean(sampled, axis=1)
    alpha = max(1e-6, min(0.5, (1.0 - float(ci)) / 2.0))
    lo = float(np.percentile(boot_vals, 100.0 * alpha))
    hi = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha)))
    return center_val, lo, hi


def compute_center_and_interval(
    values,
    center="median",
    interval="iqr",
    n_boot=2000,
    random_seed=2026,
):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")

    center_key = str(center).strip().lower()
    interval_key = str(interval).strip().lower()
    center_val = float(np.median(arr) if center_key == "median" else np.mean(arr))

    if interval_key == "iqr":
        lo = float(np.percentile(arr, 25))
        hi = float(np.percentile(arr, 75))
        return center_val, lo, hi
    if interval_key == "sd":
        sd = float(np.std(arr))
        return center_val, float(center_val - sd), float(center_val + sd)
    if interval_key == "bootstrap_ci":
        return bootstrap_center_interval(
            arr, center=center_key, n_boot=n_boot, ci=0.95, random_seed=random_seed
        )
    raise ValueError(
        f"Unsupported interval={interval!r}. Use iqr, sd, or bootstrap_ci."
    )


def run_level_zero_test(values, alternative="two-sided"):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n_runs = int(arr.size)
    alt = str(alternative).strip().lower()
    if alt not in ("two-sided", "greater", "less"):
        raise ValueError(
            f"Unsupported alternative={alternative!r}. Use two-sided, greater, or less."
        )
    if n_runs == 0:
        return {
            "test": "none",
            "alternative": alt,
            "n_runs": 0,
            "n_nonzero": 0,
            "statistic": float("nan"),
            "p_value": float("nan"),
            "note": "no_finite_run_values",
        }

    non_zero = arr[np.abs(arr) > 0.0]
    n_nonzero = int(non_zero.size)

    if wilcoxon is not None and n_runs >= 2 and n_nonzero > 0:
        try:
            res = wilcoxon(arr, alternative=alt, zero_method="wilcox", correction=False)
            stat = _finite_float(getattr(res, "statistic", None))
            pval = _finite_float(getattr(res, "pvalue", None))
            if stat is not None and pval is not None:
                return {
                    "test": "wilcoxon",
                    "alternative": alt,
                    "n_runs": n_runs,
                    "n_nonzero": n_nonzero,
                    "statistic": float(stat),
                    "p_value": float(pval),
                    "note": "",
                }
        except Exception as exc:
            note = f"wilcoxon_failed:{exc}"
        else:
            note = "wilcoxon_unavailable_or_invalid"
    else:
        if n_runs < 2:
            note = "wilcoxon_requires_at_least_2_runs"
        elif n_nonzero == 0:
            note = "all_zero_effects"
        else:
            note = "wilcoxon_unavailable"

    k_pos = int(np.sum(arr > 0.0))
    k_neg = int(np.sum(arr < 0.0))
    if n_nonzero == 0:
        pval = 1.0
    elif binomtest is not None:
        pval = float(binomtest(k_pos, n_nonzero, p=0.5, alternative=alt).pvalue)
    else:  # pragma: no cover - fallback when scipy.stats.binomtest unavailable
        from math import comb

        if alt == "two-sided":
            k = min(k_pos, k_neg)
            cdf = sum(comb(n_nonzero, i) for i in range(0, k + 1)) / float(2**n_nonzero)
            pval = min(1.0, 2.0 * cdf)
        elif alt == "greater":
            pval = sum(comb(n_nonzero, i) for i in range(k_pos, n_nonzero + 1)) / float(
                2**n_nonzero
            )
        else:
            pval = sum(comb(n_nonzero, i) for i in range(0, k_pos + 1)) / float(
                2**n_nonzero
            )

    return {
        "test": "sign_test",
        "alternative": alt,
        "n_runs": n_runs,
        "n_nonzero": n_nonzero,
        "statistic": float(k_pos),
        "p_value": float(pval),
        "note": note,
    }


def benjamini_hochberg_fdr(p_values):
    p_arr = np.asarray(p_values, dtype=np.float64)
    q = np.full(p_arr.shape, np.nan, dtype=np.float64)
    finite_mask = np.isfinite(p_arr)
    if not np.any(finite_mask):
        return q
    finite_idx = np.where(finite_mask)[0]
    finite_p = p_arr[finite_idx]
    order = np.argsort(finite_p)
    sorted_p = finite_p[order]
    m = float(sorted_p.size)
    ranks = np.arange(1, sorted_p.size + 1, dtype=np.float64)
    raw_q = sorted_p * (m / ranks)
    raw_q = np.minimum(raw_q, 1.0)
    monotone = np.minimum.accumulate(raw_q[::-1])[::-1]
    q_sorted = np.empty_like(monotone)
    q_sorted[order] = monotone
    q[finite_idx] = q_sorted
    return q


def build_across_run_results(
    run_summary_df,
    run_effect="median",
    center="median",
    n_boot=2000,
    random_seed=2026,
    improvement_alternative="greater",
):
    if run_summary_df is None or run_summary_df.empty:
        return pd.DataFrame()

    run_effect = str(run_effect).strip().lower()
    center = str(center).strip().lower()
    effect_col = "effect_median" if run_effect == "median" else "effect_mean"
    if effect_col not in run_summary_df.columns:
        raise ValueError(f"run_summary_df missing required column: {effect_col}")

    rows = []
    for (split, metric), g in run_summary_df.groupby(["split", "metric"], dropna=False):
        vals = pd.to_numeric(g[effect_col], errors="coerce").to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        center_val = float(np.median(vals) if center == "median" else np.mean(vals))
        q25 = float(np.percentile(vals, 25))
        q75 = float(np.percentile(vals, 75))
        iqr = float(q75 - q25)
        sd = float(np.std(vals))
        bs_center, bs_low, bs_high = bootstrap_center_interval(
            vals, center=center, n_boot=n_boot, ci=0.95, random_seed=random_seed
        )

        if vals.size >= 2 and t is not None:
            sem = float(np.std(vals, ddof=1) / math.sqrt(vals.size))
            tcrit = float(t.ppf(0.975, df=vals.size - 1))
            mean_ci_low = float(np.mean(vals) - tcrit * sem)
            mean_ci_high = float(np.mean(vals) + tcrit * sem)
        else:
            mean_ci_low = float("nan")
            mean_ci_high = float("nan")

        test_row = run_level_zero_test(vals, alternative="two-sided")
        improve_test_row = run_level_zero_test(
            vals, alternative=improvement_alternative
        )
        positive_runs = int(np.sum(vals > 0.0))
        total_runs = int(vals.size)
        rows.append(
            {
                "split": str(split),
                "metric": str(metric),
                "run_effect": run_effect,
                "across_center": center,
                "across_run_center": center_val,
                "q25": q25,
                "q75": q75,
                "iqr": iqr,
                "sd": sd,
                "bootstrap_center": bs_center,
                "bootstrap_ci_low": bs_low,
                "bootstrap_ci_high": bs_high,
                "mean_ci_low": mean_ci_low,
                "mean_ci_high": mean_ci_high,
                "positive_runs": positive_runs,
                "total_runs": total_runs,
                "fraction_positive_runs": float(positive_runs / max(1, total_runs)),
                "test": test_row.get("test"),
                "n_runs_test": test_row.get("n_runs"),
                "n_nonzero_runs_test": test_row.get("n_nonzero"),
                "statistic": test_row.get("statistic"),
                "p_value": test_row.get("p_value"),
                "test_note": test_row.get("note", ""),
                "improvement_test": improve_test_row.get("test"),
                "improvement_test_alternative": improve_test_row.get("alternative"),
                "improvement_n_runs_test": improve_test_row.get("n_runs"),
                "improvement_n_nonzero_runs_test": improve_test_row.get("n_nonzero"),
                "improvement_statistic": improve_test_row.get("statistic"),
                "improvement_p_value": improve_test_row.get("p_value"),
                "improvement_test_note": improve_test_row.get("note", ""),
            }
        )
    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    out["q_value"] = np.nan
    out["improvement_q_value"] = np.nan
    for split, idx in out.groupby("split").groups.items():
        p_vals = out.loc[idx, "p_value"].to_numpy(dtype=np.float64)
        q_vals = benjamini_hochberg_fdr(p_vals)
        out.loc[idx, "q_value"] = q_vals
        improve_p_vals = out.loc[idx, "improvement_p_value"].to_numpy(dtype=np.float64)
        improve_q_vals = benjamini_hochberg_fdr(improve_p_vals)
        out.loc[idx, "improvement_q_value"] = improve_q_vals
    out = out.sort_values(["split", "metric"], kind="mergesort").reset_index(drop=True)
    return out


def format_results_entry(row, center="median", precision=4):
    center = str(center).strip().lower()
    c = _finite_float(row.get("across_run_center"))
    qv = _finite_float(row.get("q_value"))
    positive_runs = int(row.get("positive_runs", 0))
    total_runs = int(row.get("total_runs", 0))
    qv_str = "NA" if qv is None else f"{qv:.{precision}g}"

    if center == "median":
        q25 = _finite_float(row.get("q25"))
        q75 = _finite_float(row.get("q75"))
        if c is None or q25 is None or q75 is None:
            center_str = "NA [NA, NA]"
        else:
            center_str = f"{c:.{precision}f} [{q25:.{precision}f}, {q75:.{precision}f}]"
    else:
        sd = _finite_float(row.get("sd"))
        if c is None or sd is None:
            center_str = "NA ± NA"
        else:
            center_str = f"{c:.{precision}f} ± {sd:.{precision}f}"
    return f"{center_str}, {positive_runs}/{total_runs}, q={qv_str}"


def build_formatted_results_table(results_df, center="median", precision=4):
    if results_df is None or results_df.empty:
        return pd.DataFrame()
    out = results_df.copy()
    out["summary_compact"] = out.apply(
        lambda r: format_results_entry(r, center=center, precision=precision),
        axis=1,
    )
    return out


def plot_run_consistency_forest(
    run_summary_df,
    out_path,
    run_effect="median",
    center="median",
    interval="bootstrap_ci",
    splits=("val", "test"),
    n_boot=2000,
    random_seed=2026,
    dpi=300,
    cluster_span=None,
    box_width=None,
    split_label_overrides=None,
    metric_order=None,
    left_margin=None,
    effect_xlabel=None,
    variability_xlabel=None,
    variability_xlabel_x=None,
    metric_ylabel_x=None,
    effect_title=None,
    variability_title=None,
    suptitle=None,
    legend_title="Split",
    show_legend=True,
    legend_position="right",
    effect_xlim=None,
    variability_xlim=None,
    metric_separator_grid=False,
    font_scale=1.0,
    row_height=None,
    fig_width=None,
    point_size=None,
    save_tight=False,
):
    if run_summary_df is None or run_summary_df.empty:
        raise ValueError("run_summary_df is empty.")

    font_scale = max(0.75, min(1.50, float(font_scale)))
    title_fontsize = 13 * font_scale
    suptitle_fontsize = 15 * font_scale
    axis_label_fontsize = 12 * font_scale
    tick_fontsize = 10 * font_scale
    legend_fontsize = 10 * font_scale
    legend_title_fontsize = 11 * font_scale

    run_effect = str(run_effect).strip().lower()
    effect_col = "effect_median" if run_effect == "median" else "effect_mean"
    if effect_col not in run_summary_df.columns:
        raise ValueError(f"Missing required run effect column: {effect_col}")

    interval_key = str(interval).strip().lower()
    variability_col = "effect_std" if interval_key == "sd" else "effect_iqr"
    if variability_col not in run_summary_df.columns:
        raise ValueError(f"Missing required variability column: {variability_col}")

    split_list = [str(s).strip().lower() for s in splits]
    split_list = [
        s
        for s in split_list
        if s in set(run_summary_df["split"].astype(str).str.lower())
    ]
    if not split_list:
        raise ValueError("No requested splits are available in run_summary_df.")

    available_metrics = [
        str(m) for m in run_summary_df["metric"].astype(str).tolist() if str(m).strip()
    ]
    unique_available = []
    seen_available = set()
    for metric in available_metrics:
        if metric not in seen_available:
            seen_available.add(metric)
            unique_available.append(metric)

    if metric_order is None:
        metrics = sorted(unique_available)
    else:
        normalized_available = {}
        for metric in unique_available:
            normalized_available.setdefault(metric.strip().lower(), metric)

        metrics = []
        seen_metrics = set()
        for requested in metric_order:
            key = str(requested).strip().lower()
            resolved = normalized_available.get(key)
            if resolved is not None and resolved not in seen_metrics:
                metrics.append(resolved)
                seen_metrics.add(resolved)

        for metric in unique_available:
            if metric not in seen_metrics:
                metrics.append(metric)
                seen_metrics.add(metric)

    n_metrics = len(metrics)
    if n_metrics == 0:
        raise ValueError("No metrics found in run_summary_df.")

    fig_w = max(12.2, 0.08 * n_metrics + 10.3)
    if fig_width is not None:
        fig_w = max(fig_w, float(fig_width))
    n_splits = len(split_list)
    default_row_height = 0.48 + 0.05 * max(0, n_splits - 2)
    resolved_row_height = (
        max(0.35, float(row_height)) if row_height is not None else default_row_height
    )
    fig_h = max(5.2, resolved_row_height * n_metrics + 2.0)
    fig, (ax_effect, ax_var) = plt.subplots(
        1,
        2,
        figsize=(fig_w, fig_h),
        sharey=True,
        gridspec_kw={"width_ratios": [3.2, 2.0], "wspace": 0.08},
    )

    rng = np.random.default_rng(int(random_seed))

    split_colors = {"val": "#4C78A8", "test": "#F58518"}
    fallback_colors = ["#54A24B", "#E45756", "#72B7B2", "#B279A2"]
    color_map = {}
    for i, split in enumerate(split_list):
        color_map[split] = split_colors.get(
            split, fallback_colors[i % len(fallback_colors)]
        )

    if n_splits == 1:
        y_offsets = np.array([0.0], dtype=np.float64)
        resolved_box_width = float(box_width) if box_width is not None else 0.24
    else:
        if box_width is None:
            resolved_box_width = 0.16 if n_splits <= 2 else 0.12
        else:
            resolved_box_width = float(box_width)
        min_center_gap = max(0.20, 1.35 * resolved_box_width)
        if cluster_span is None:
            resolved_cluster_span = min(0.90, min_center_gap * (n_splits - 1))
        else:
            resolved_cluster_span = float(cluster_span)
        y_offsets = np.linspace(
            -0.5 * resolved_cluster_span,
            0.5 * resolved_cluster_span,
            num=n_splits,
            dtype=np.float64,
        )
    dot_jitter = max(0.006, 0.11 * resolved_box_width)
    resolved_point_size = 14 if point_size is None else max(6, float(point_size))

    def _draw_horizontal_boxplot(ax, values, y_pos, color):
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return
        ax.boxplot(
            [arr],
            positions=[y_pos],
            vert=False,
            widths=resolved_box_width,
            showfliers=False,
            patch_artist=True,
            boxprops={
                "facecolor": color,
                "edgecolor": color,
                "alpha": 0.28,
                "linewidth": 1.1,
            },
            medianprops={"color": color, "linewidth": 1.8},
            whiskerprops={"color": color, "linewidth": 1.0},
            capprops={"color": color, "linewidth": 1.0},
            zorder=2,
        )
        yj = y_pos + rng.normal(0.0, dot_jitter, size=arr.size)
        ax.scatter(
            arr,
            yj,
            s=resolved_point_size,
            alpha=0.7,
            color=color,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )

    split_series = run_summary_df["split"].astype(str).str.lower()
    metric_series = run_summary_df["metric"].astype(str)
    metric_positions = np.arange(n_metrics, dtype=np.float64)

    for yi, metric in enumerate(metrics):
        for si, split in enumerate(split_list):
            y_pos = float(metric_positions[yi] + y_offsets[si])
            mask = (split_series == split) & (metric_series == metric)
            g = run_summary_df[mask]

            effect_vals = pd.to_numeric(g[effect_col], errors="coerce").to_numpy(
                dtype=np.float64
            )
            variability_vals = pd.to_numeric(
                g[variability_col], errors="coerce"
            ).to_numpy(dtype=np.float64)
            color = color_map[split]

            _draw_horizontal_boxplot(ax_effect, effect_vals, y_pos, color)
            _draw_horizontal_boxplot(ax_var, variability_vals, y_pos, color)

    for ax in (ax_effect, ax_var):
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", alpha=0.28, linewidth=0.8, color="#9AA0A6")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    ax_effect.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    effect_xlabel_text = _as_optional_text(effect_xlabel)
    resolved_effect_xlabel = (
        effect_xlabel_text
        if effect_xlabel_text
        else f"Run-level {run_effect} signed relative improvement (+ better)"
    )
    effect_title_text = _as_optional_text(effect_title)
    resolved_effect_title = (
        effect_title_text if effect_title_text else "a) Across-Run Effect Distribution"
    )
    ax_effect.set_xlabel(resolved_effect_xlabel, fontsize=axis_label_fontsize)
    ax_effect.set_title(
        resolved_effect_title, fontsize=title_fontsize, fontweight="bold", pad=8
    )
    ax_effect.set_yticks(metric_positions)
    ax_effect.set_yticklabels(metrics)
    ax_effect.invert_yaxis()
    if bool(metric_separator_grid) and n_metrics > 1:
        separator_positions = np.arange(
            0.5, float(n_metrics) - 0.5, 1.0, dtype=np.float64
        )
        for ax in (ax_effect, ax_var):
            for y_sep in separator_positions:
                ax.axhline(
                    y_sep,
                    color="#D3D3D3",
                    linewidth=0.8,
                    linestyle="-",
                    alpha=0.9,
                    zorder=1,
                )
    if effect_xlim is not None:
        try:
            x0, x1 = effect_xlim
            x0 = float(x0)
            x1 = float(x1)
            if math.isfinite(x0) and math.isfinite(x1) and x1 > x0:
                ax_effect.set_xlim(x0, x1)
        except Exception:
            pass

    variability_label = "Std" if variability_col == "effect_std" else "IQR"
    var_xlabel_text = _as_optional_text(variability_xlabel)
    resolved_var_xlabel = (
        var_xlabel_text
        if var_xlabel_text
        else f"Within-run {variability_label} of signed\nrelative improvement\n(lower better)"
    )
    var_title_text = _as_optional_text(variability_title)
    resolved_var_title = (
        var_title_text
        if var_title_text
        else f"b) Across-Run {variability_label} Distribution"
    )
    var_xlabel_kwargs = {"fontsize": axis_label_fontsize}
    if variability_xlabel_x is not None:
        try:
            vx = float(variability_xlabel_x)
            if math.isfinite(vx):
                var_xlabel_kwargs["x"] = vx
        except Exception:
            pass
    ax_var.set_xlabel(resolved_var_xlabel, **var_xlabel_kwargs)
    ax_var.set_title(
        resolved_var_title, fontsize=title_fontsize, fontweight="bold", pad=8
    )
    if variability_xlim is not None:
        try:
            vx0, vx1 = variability_xlim
            vx0 = float(vx0)
            vx1 = float(vx1)
            if math.isfinite(vx0) and math.isfinite(vx1) and vx1 > vx0:
                ax_var.set_xlim(vx0, vx1)
            else:
                ax_var.set_xlim(left=0.0)
        except Exception:
            ax_var.set_xlim(left=0.0)
    else:
        ax_var.set_xlim(left=0.0)

    if isinstance(split_label_overrides, dict):
        normalized_overrides = {}
        for raw_k, raw_v in dict(split_label_overrides).items():
            key = _as_optional_text(raw_k).lower()
            value = _as_optional_text(raw_v)
            if key and value:
                normalized_overrides[key] = value
        split_label_overrides = normalized_overrides
    else:
        split_label_overrides = {}
    legend_position_key = str(legend_position).strip().lower()
    legend_below = legend_position_key in {"bottom", "below", "lower"}
    if bool(show_legend):
        legend_handles = [
            Patch(
                facecolor=color_map[split],
                edgecolor=color_map[split],
                alpha=0.32,
                label=split_label_overrides.get(split, split.capitalize()),
            )
            for split in split_list
        ]
        legend_title_text = _as_optional_text(legend_title)
        if legend_below:
            leg = fig.legend(
                handles=legend_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.075),
                ncol=max(1, min(len(legend_handles), 4)),
                frameon=True,
                fontsize=legend_fontsize,
            )
        else:
            leg = ax_var.legend(
                handles=legend_handles,
                title=legend_title_text if legend_title_text else "Split",
                loc="center left",
                bbox_to_anchor=(1.0, 0.5),
                ncol=1,
                frameon=True,
                fontsize=legend_fontsize,
                title_fontsize=legend_title_fontsize,
            )
        leg.get_frame().set_linewidth(0.8)
        leg.get_frame().set_edgecolor("#D0D0D0")
        leg.get_frame().set_alpha(0.95)

    suptitle_text = _as_optional_text(suptitle)
    resolved_suptitle = (
        suptitle_text
        if suptitle_text
        else f"Cross-Run Consistency Boxplots ({center} center, variability={variability_label})"
    )
    fig.suptitle(resolved_suptitle, fontsize=suptitle_fontsize, fontweight="bold")
    resolved_metric_ylabel_x = 0.03
    if metric_ylabel_x is not None:
        try:
            mx = float(metric_ylabel_x)
            if math.isfinite(mx):
                resolved_metric_ylabel_x = mx
        except Exception:
            pass
    try:
        fig.supylabel(
            "Metric", fontsize=axis_label_fontsize, x=resolved_metric_ylabel_x
        )
    except Exception:
        ax_effect.set_ylabel("Metric", fontsize=axis_label_fontsize)
    resolved_left = 0.11 if left_margin is None else float(left_margin)
    resolved_left = min(0.60, max(0.08, resolved_left))
    resolved_right = 0.98 if (legend_below or not bool(show_legend)) else 0.84
    resolved_bottom = 0.22 if (legend_below and bool(show_legend)) else 0.08
    fig.subplots_adjust(
        left=resolved_left, right=resolved_right, top=0.92, bottom=resolved_bottom, wspace=0.08
    )

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    savefig_kwargs = {"dpi": int(dpi)}
    if bool(save_tight):
        savefig_kwargs.update({"bbox_inches": "tight", "pad_inches": 0.10})
    fig.savefig(out_path, **savefig_kwargs)
    plt.close(fig)
    return out_path


def plot_run_metric_heatmap(
    run_summary_df,
    split,
    out_path,
    run_effect="median",
    annotate_max_cells=120,
    dpi=180,
):
    if run_summary_df is None or run_summary_df.empty:
        raise ValueError("run_summary_df is empty.")

    run_effect = str(run_effect).strip().lower()
    effect_col = "effect_median" if run_effect == "median" else "effect_mean"
    if effect_col not in run_summary_df.columns:
        raise ValueError(f"Missing required run effect column: {effect_col}")

    split = str(split).strip().lower()
    sdf = run_summary_df[
        run_summary_df["split"].astype(str).str.lower() == split
    ].copy()
    if sdf.empty:
        raise ValueError(f"No rows found for split={split!r}.")

    pivot = sdf.pivot_table(
        index="run_id",
        columns="metric",
        values=effect_col,
        aggfunc="first",
    )
    if pivot.empty:
        raise ValueError(f"Empty run x metric matrix for split={split!r}.")
    pivot = pivot.sort_index(axis=0).sort_index(axis=1)

    data = pivot.to_numpy(dtype=np.float64)
    finite_abs = np.abs(data[np.isfinite(data)])
    vmax = float(np.max(finite_abs)) if finite_abs.size else 1.0
    vmax = max(vmax, 1e-6)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    masked = np.ma.masked_invalid(data)

    n_rows, n_cols = pivot.shape
    fig_w = max(7.0, 0.55 * n_cols + 3.0)
    fig_h = max(4.5, 0.42 * n_rows + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(masked, cmap="RdBu_r", norm=norm, aspect="auto")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(pivot.columns.tolist(), rotation=32, ha="right")
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_xlabel("Metric")
    ax.set_ylabel("Run ID")
    ax.set_title(f"{split.capitalize()} Run x Metric ({run_effect})")

    if n_rows * n_cols <= int(max(1, annotate_max_cells)):
        for r in range(n_rows):
            for c in range(n_cols):
                val = data[r, c]
                if not math.isfinite(val):
                    continue
                txt_color = "black" if abs(val) < (0.6 * vmax) else "white"
                ax.text(
                    c,
                    r,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=txt_color,
                )

    cbar = fig.colorbar(im, ax=ax, shrink=0.9)
    cbar.set_label(f"Run-level {run_effect} signed relative improvement")
    fig.tight_layout()

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _resolve_epoch_column_name(columns):
    cols = list(columns) if columns is not None else []
    if not cols:
        return None
    if "Epoch" in cols:
        return "Epoch"
    for c in cols:
        if str(c).strip().lower() == "epoch":
            return c
    return cols[0]


def _collect_training_history_long(run_dirs, strict=False):
    resolved_run_dirs = [
        Path(raw_run_dir).expanduser().resolve() for raw_run_dir in (run_dirs or [])
    ]
    run_name_counts = Counter(run_dir.name for run_dir in resolved_run_dirs)
    run_id_map = {}
    used_run_ids = set()
    for run_dir in resolved_run_dirs:
        if run_name_counts[run_dir.name] > 1:
            parent_name = str(run_dir.parent.name).strip()
            base_run_id = (
                f"{parent_name}__{run_dir.name}" if parent_name else str(run_dir)
            )
        else:
            base_run_id = run_dir.name
        run_id = str(base_run_id)
        dedupe_idx = 2
        while run_id in used_run_ids:
            run_id = f"{base_run_id}__{dedupe_idx:02d}"
            dedupe_idx += 1
        used_run_ids.add(run_id)
        run_id_map[run_dir] = run_id

    long_frames = []
    metric_order = []
    seen_metrics = set()
    loaded_runs = 0

    for run_dir in resolved_run_dirs:
        if not run_dir.is_dir():
            msg = f"Run directory does not exist: {run_dir}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        history_csv = run_dir / "training_history.csv"
        if not history_csv.is_file():
            msg = f"Missing training_history.csv in run directory: {run_dir}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        try:
            raw_df = pd.read_csv(history_csv)
        except Exception as exc:
            msg = f"Could not parse training_history.csv for run={run_dir}: {exc}"
            if strict:
                raise RuntimeError(msg) from exc
            warnings.warn(msg, RuntimeWarning)
            continue

        if raw_df.empty:
            msg = f"training_history.csv is empty for run={run_dir}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        epoch_col = _resolve_epoch_column_name(raw_df.columns)
        if epoch_col is None or epoch_col not in raw_df.columns:
            msg = f"Could not resolve epoch column in training_history.csv for run={run_dir}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        metric_cols = [c for c in raw_df.columns if c != epoch_col]
        if not metric_cols:
            msg = f"No metric columns found in training_history.csv for run={run_dir}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        for metric in metric_cols:
            metric_key = str(metric)
            if metric_key not in seen_metrics:
                seen_metrics.add(metric_key)
                metric_order.append(metric_key)

        epoch_series = pd.to_numeric(raw_df[epoch_col], errors="coerce")
        epoch_vals = epoch_series.to_numpy(dtype=np.float64)
        if not np.any(np.isfinite(epoch_vals)):
            epoch_vals = np.arange(1, len(raw_df) + 1, dtype=np.float64)

        metrics_numeric = raw_df[metric_cols].apply(pd.to_numeric, errors="coerce")
        wide_df = pd.concat(
            [
                pd.DataFrame({"_epoch": pd.to_numeric(epoch_vals, errors="coerce")}),
                metrics_numeric,
            ],
            axis=1,
        )

        long_df = wide_df.melt(
            id_vars=["_epoch"],
            value_vars=metric_cols,
            var_name="metric",
            value_name="value",
        )
        long_df["_epoch"] = pd.to_numeric(long_df["_epoch"], errors="coerce")
        long_df["value"] = pd.to_numeric(long_df["value"], errors="coerce")
        finite_mask = np.isfinite(
            long_df["_epoch"].to_numpy(dtype=np.float64)
        ) & np.isfinite(long_df["value"].to_numpy(dtype=np.float64))
        long_df = long_df[finite_mask].copy()
        if long_df.empty:
            msg = f"No finite epoch/value rows found in training_history.csv for run={run_dir}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        long_df["epoch"] = long_df["_epoch"].round().astype(int)
        long_df["run_id"] = str(run_id_map.get(run_dir, run_dir.name))
        long_df["run_dir"] = str(run_dir)
        long_frames.append(long_df[["run_id", "run_dir", "epoch", "metric", "value"]])
        loaded_runs += 1

    if not long_frames:
        empty = pd.DataFrame(columns=["run_id", "run_dir", "epoch", "metric", "value"])
        return empty, metric_order, int(len(resolved_run_dirs)), int(loaded_runs)

    out_df = pd.concat(long_frames, axis=0, ignore_index=True)
    out_df = out_df.sort_values(
        ["metric", "epoch", "run_id"], kind="mergesort"
    ).reset_index(drop=True)
    return out_df, metric_order, int(len(resolved_run_dirs)), int(loaded_runs)


def _compute_epochwise_mean_ci(long_df, ci=0.95):
    ci = float(ci)
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    if long_df is None or long_df.empty:
        return pd.DataFrame(
            columns=[
                "metric",
                "epoch",
                "n_values",
                "n_runs",
                "mean_value",
                "std_value",
                "ci_low",
                "ci_high",
            ]
        )

    grouped = (
        long_df.groupby(["metric", "epoch"], dropna=False)
        .agg(
            n_values=("value", "count"),
            n_runs=("run_id", "nunique"),
            mean_value=("value", "mean"),
            std_value=("value", "std"),
        )
        .reset_index()
    )
    grouped["n_values"] = grouped["n_values"].astype(int)
    grouped["n_runs"] = grouped["n_runs"].astype(int)

    alpha = (1.0 - ci) / 2.0
    z_crit = 1.959963984540054
    ci_low = []
    ci_high = []
    for _, row in grouped.iterrows():
        mean_val = _finite_float(row.get("mean_value"))
        std_val = _finite_float(row.get("std_value"))
        n_runs = int(row.get("n_runs", 0))
        if mean_val is None:
            ci_low.append(float("nan"))
            ci_high.append(float("nan"))
            continue
        if n_runs <= 1 or std_val is None or not math.isfinite(std_val):
            ci_low.append(float(mean_val))
            ci_high.append(float(mean_val))
            continue
        sem = float(std_val / math.sqrt(max(1, n_runs)))
        if not math.isfinite(sem):
            ci_low.append(float(mean_val))
            ci_high.append(float(mean_val))
            continue
        if t is not None:
            try:
                crit = float(t.ppf(1.0 - alpha, df=n_runs - 1))
                if not math.isfinite(crit):
                    crit = z_crit
            except Exception:
                crit = z_crit
        else:
            crit = z_crit
        half_width = float(crit * sem)
        ci_low.append(float(mean_val - half_width))
        ci_high.append(float(mean_val + half_width))

    grouped["ci_low"] = np.asarray(ci_low, dtype=np.float64)
    grouped["ci_high"] = np.asarray(ci_high, dtype=np.float64)
    grouped = grouped.sort_values(["metric", "epoch"], kind="mergesort").reset_index(
        drop=True
    )
    return grouped


def _set_smart_ylim_for_metric(ax, metric_name, data_points):
    arr = np.asarray(data_points, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    m_lower = str(metric_name).lower()

    if any(
        tok in m_lower
        for tok in (
            "ssim",
            "gradcorr",
            "nmi",
            "cwssim",
            "accuracy",
            "probability",
            "f1",
            "dice",
            "corr",
        )
    ):
        ax.set_ylim(0.0, 1.0)
        return
    if "psnr" in m_lower:
        ax.set_ylim(bottom=0.0)
        return
    ax.set_ylim(0.0, 100.0)


def _plot_metric_mean_ci(ax, summary_df, metric, color=None, alpha=0.18):
    metric_df = summary_df[summary_df["metric"].astype(str) == str(metric)].copy()
    if metric_df.empty:
        return False
    metric_df = metric_df.sort_values("epoch", kind="mergesort")
    x = metric_df["epoch"].to_numpy(dtype=np.float64)
    y = metric_df["mean_value"].to_numpy(dtype=np.float64)
    lo = metric_df["ci_low"].to_numpy(dtype=np.float64)
    hi = metric_df["ci_high"].to_numpy(dtype=np.float64)

    (line,) = ax.plot(x, y, label=str(metric), color=color, linewidth=2.0, alpha=0.95)
    finite_band = np.isfinite(lo) & np.isfinite(hi)
    if np.any(finite_band):
        ax.fill_between(
            x, lo, hi, color=line.get_color(), alpha=float(alpha), linewidth=0.0
        )
    return True


def _format_dataset_label(raw_value):
    txt = str(raw_value).strip()
    if not txt:
        return ""
    base = Path(txt).name.strip() or txt
    base_low = base.lower()
    suffix = "_multisplit_compare"
    if base_low.endswith(suffix) and len(base) > len(suffix):
        base = base[: -len(suffix)]
    return base.replace("_", " ").strip()


def _format_model_label(raw_value):
    txt = str(raw_value).strip()
    if not txt:
        return ""
    base = Path(txt).name.strip() or txt
    prefix = "consistency_"
    if base.lower().startswith(prefix) and len(base) > len(prefix):
        base = base[len(prefix) :]
    return base.replace("_", " ").strip()


def _infer_dataset_model_labels_from_output_path(out_path):
    out_p = Path(out_path).expanduser().resolve()
    model_label = _format_model_label(out_p.parent.name)
    dataset_label = _format_dataset_label(out_p.parent.parent.name)
    return dataset_label, model_label


def plot_combined_comprehensive_metrics(
    run_dirs,
    out_path,
    summary_out_path=None,
    ci=0.95,
    dpi=300,
    strict=False,
    dataset_label=None,
    model_label=None,
):
    history_df, metric_order, n_requested_runs, n_loaded_runs = (
        _collect_training_history_long(
            run_dirs=run_dirs,
            strict=bool(strict),
        )
    )
    if history_df.empty:
        raise ValueError(
            "No usable training_history.csv rows were collected from the provided runs."
        )

    summary_df = _compute_epochwise_mean_ci(history_df, ci=ci)
    if summary_df.empty:
        raise ValueError("Epoch-wise aggregated history table is empty.")

    dataset_title = _format_dataset_label(dataset_label)
    model_title = _format_model_label(model_label)
    if not dataset_title or not model_title:
        inferred_dataset, inferred_model = _infer_dataset_model_labels_from_output_path(
            out_path=out_path
        )
        if not dataset_title:
            dataset_title = inferred_dataset
        if not model_title:
            model_title = inferred_model

    available_metrics = set(summary_df["metric"].astype(str).tolist())
    if not metric_order:
        metric_order = sorted(available_metrics)
    else:
        metric_order = [m for m in metric_order if m in available_metrics]
        for m in sorted(available_metrics):
            if m not in metric_order:
                metric_order.append(m)

    def _metric_points(metric_name):
        g = summary_df[summary_df["metric"].astype(str) == str(metric_name)]
        if g.empty:
            return np.array([], dtype=np.float64)
        vals = np.concatenate(
            [
                g["mean_value"].to_numpy(dtype=np.float64),
                g["ci_low"].to_numpy(dtype=np.float64),
                g["ci_high"].to_numpy(dtype=np.float64),
            ]
        )
        return vals[np.isfinite(vals)]

    component_metrics = [
        m
        for m in metric_order
        if any(term in str(m).lower() for term in ("edge", "illum", "gain", "residual"))
    ]
    clip_tgc_metrics = [m for m in metric_order if str(m).startswith("TGCClip_")]
    nr_tgc_metrics = [m for m in metric_order if str(m).startswith("NR_")]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    # Panel 1: GAN losses
    ax = axes[0]
    p1_data = []
    for metric, color in (("train_G", "red"), ("train_D", "blue")):
        if metric in available_metrics and _plot_metric_mean_ci(
            ax, summary_df, metric, color=color
        ):
            p1_data.extend(_metric_points(metric).tolist())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("GAN Losses")
    if p1_data:
        ax.legend()
        _set_smart_ylim_for_metric(ax, "loss", p1_data)
    else:
        ax.text(
            0.5,
            0.5,
            "No train_G/train_D",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.grid(True, alpha=0.3)

    # Panel 2: Reconstruction losses
    ax = axes[1]
    p2_data = []
    for metric, color in (
        ("L1", "blue"),
        ("PatchL1", "orange"),
        ("Perceptual", "green"),
    ):
        if metric in available_metrics and _plot_metric_mean_ci(
            ax, summary_df, metric, color=color
        ):
            p2_data.extend(_metric_points(metric).tolist())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Reconstruction Losses")
    if p2_data:
        ax.legend()
        _set_smart_ylim_for_metric(ax, "loss", p2_data)
    else:
        ax.text(
            0.5,
            0.5,
            "No L1/PatchL1/Perceptual",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.grid(True, alpha=0.3)

    # Panel 3: Image quality metrics
    ax = axes[2]
    has_ssim = "SSIM" in available_metrics
    has_psnr = "PSNR" in available_metrics
    if has_ssim and has_psnr:
        _plot_metric_mean_ci(ax, summary_df, "SSIM", color="purple")
        ax.set_ylabel("SSIM", color="purple")
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(axis="y", labelcolor="purple")

        ax2 = ax.twinx()
        _plot_metric_mean_ci(ax2, summary_df, "PSNR", color="brown")
        ax2.set_ylabel("PSNR", color="brown")
        ax2.set_ylim(bottom=0.0)
        ax2.tick_params(axis="y", labelcolor="brown")

        handles = ax.get_lines() + ax2.get_lines()
        labels = [h.get_label() for h in handles]
        if handles:
            ax.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.02),
                ncol=min(2, len(handles)),
                fontsize=8,
                frameon=True,
            )
        ax.set_title("Image Quality Metrics")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax2.grid(False)
    else:
        p3_data = []
        for metric, color in (("SSIM", "purple"), ("PSNR", "brown")):
            if metric in available_metrics and _plot_metric_mean_ci(
                ax, summary_df, metric, color=color
            ):
                p3_data.extend(_metric_points(metric).tolist())
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title("Image Quality Metrics")
        if p3_data:
            ax.legend()
            if has_ssim and not has_psnr:
                ax.set_ylim(0.0, 1.0)
            else:
                _set_smart_ylim_for_metric(ax, "other", p3_data)
        else:
            ax.text(
                0.5,
                0.5,
                "No SSIM/PSNR",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.grid(True, alpha=0.3)

    # Panel 4: Robust similarity metrics
    ax = axes[3]
    p4_data = []
    for metric, color in (("GradCorr", "teal"), ("Histogram", "magenta")):
        if metric in available_metrics and _plot_metric_mean_ci(
            ax, summary_df, metric, color=color
        ):
            p4_data.extend(_metric_points(metric).tolist())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Similarity")
    ax.set_title("Robust Similarity Metrics")
    if p4_data:
        ax.legend()
        _set_smart_ylim_for_metric(ax, "gradcorr", p4_data)
    else:
        ax.text(
            0.5,
            0.5,
            "No GradCorr/Histogram",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.grid(True, alpha=0.3)

    # Panel 5: Component losses
    ax = axes[4]
    p5_data = []
    selected_component = [m for m in component_metrics if m in available_metrics][:5]
    for metric in selected_component:
        if _plot_metric_mean_ci(ax, summary_df, metric):
            p5_data.extend(_metric_points(metric).tolist())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Component Losses")
    if p5_data:
        ax.legend()
        _set_smart_ylim_for_metric(ax, "loss", p5_data)
    else:
        ax.text(
            0.5,
            0.5,
            "No component losses",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.grid(True, alpha=0.3)

    # Panel 6: Clip-level / no-reference / fallback
    ax = axes[5]
    p6_data = []
    p6_title = "Other Metrics"
    if clip_tgc_metrics:
        selected_metrics = [m for m in clip_tgc_metrics if m in available_metrics][:4]
        p6_title = "Clip-Level TGC Eval"
    elif nr_tgc_metrics:
        selected_metrics = [m for m in nr_tgc_metrics if m in available_metrics][:4]
        p6_title = "No-Reference TGC Metrics"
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
        ] + selected_component
        selected_metrics = [
            m for m in metric_order if m not in check_list and m in available_metrics
        ][:3]

    for metric in selected_metrics:
        if _plot_metric_mean_ci(ax, summary_df, metric):
            p6_data.extend(_metric_points(metric).tolist())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title(p6_title)
    if p6_data:
        ax.legend()
        _set_smart_ylim_for_metric(ax, "other", p6_data)
    else:
        ax.text(
            0.5,
            0.5,
            "No metrics found",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.grid(True, alpha=0.3)

    ci_pct = 100.0 * float(ci)
    context_parts = []
    if dataset_title:
        context_parts.append(f"dataset={dataset_title}")
    if model_title:
        context_parts.append(f"model={model_title}")
    context_txt = f" [{', '.join(context_parts)}]" if context_parts else ""
    fig.suptitle(
        (
            f"Cross-Run Comprehensive Metrics{context_txt} "
            f"(mean ± {ci_pct:.0f}% CI, runs={n_loaded_runs}/{n_requested_runs})"
        ),
        fontsize=12,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)

    if summary_out_path is not None:
        summary_out_path = Path(summary_out_path).expanduser().resolve()
        summary_out_path.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(summary_out_path, index=False)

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


def plot_selected_metrics_over_time_from_summary(
    summary_df,
    out_dir,
    metric_specs,
    dpi=300,
):
    if summary_df is None or summary_df.empty:
        raise ValueError("summary_df is empty.")

    required_cols = {"metric", "epoch", "mean_value", "ci_low", "ci_high"}
    missing = sorted(required_cols - set(summary_df.columns))
    if missing:
        raise ValueError(f"summary_df missing required columns {missing}.")

    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    available_metrics = sorted(
        {str(m) for m in summary_df["metric"].astype(str).tolist() if str(m).strip()}
    )
    out_paths = []
    for spec in metric_specs or []:
        if not isinstance(spec, dict):
            continue
        title = str(spec.get("title", "")).strip()
        filename = str(spec.get("filename", "")).strip()
        selectors = spec.get("selectors", [])
        if not title or not filename or not selectors:
            continue

        metrics = _resolve_metric_selection(
            available_metrics=available_metrics, selectors=selectors
        )
        if not metrics:
            warnings.warn(
                f"No metrics matched for requested plot '{title}'.",
                RuntimeWarning,
            )
            continue

        fig, ax = plt.subplots(figsize=(10, 5))
        panel_points = []
        for metric in metrics:
            if _plot_metric_mean_ci(ax, summary_df=summary_df, metric=metric):
                metric_rows = summary_df[
                    summary_df["metric"].astype(str) == str(metric)
                ]
                vals = np.concatenate(
                    [
                        metric_rows["mean_value"].to_numpy(dtype=np.float64),
                        metric_rows["ci_low"].to_numpy(dtype=np.float64),
                        metric_rows["ci_high"].to_numpy(dtype=np.float64),
                    ]
                )
                vals = vals[np.isfinite(vals)]
                panel_points.extend(vals.tolist())

        if not panel_points:
            plt.close(fig)
            warnings.warn(
                f"Matched metrics had no finite points for plot '{title}'.",
                RuntimeWarning,
            )
            continue

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Value")
        ax.set_title(title)
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        _set_smart_ylim_for_metric(ax, metrics[0], panel_points)
        fig.tight_layout()

        out_path = out_dir / filename
        fig.savefig(out_path, dpi=int(dpi))
        plt.close(fig)
        out_paths.append(out_path)

    return out_paths
