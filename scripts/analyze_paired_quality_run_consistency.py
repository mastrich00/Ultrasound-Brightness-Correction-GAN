"""
Cross-run consistency analysis for paired-quality metrics.

This script treats each training run as the statistical unit (one summary value per run),
instead of pooling all per-sample values across runs.

Example: full analysis from run directories
  python scripts/analyze_paired_quality_run_consistency.py ^
    --runs runs/exp40_default_real runs/exp41_geogain_real runs/exp42_default_echonet runs/exp43_geogain_echonet ^
    --splits val test ^
    --center median ^
    --interval bootstrap_ci ^
    --out_dir runs/paired_quality_run_consistency

Example: replot/recompute tables from a saved run-level summary table
  python scripts/analyze_paired_quality_run_consistency.py ^
    --run_level_csv runs/paired_quality_run_consistency/run_level_summary.csv ^
    --center median ^
    --interval iqr ^
    --out_dir runs/paired_quality_run_consistency_replot

Example: apply metric-direction overrides
  python scripts/analyze_paired_quality_run_consistency.py ^
    --runs runs/exp40_default_real runs/exp41_geogain_real ^
    --metric_direction_json config/metric_direction_override.json ^
    --out_dir runs/paired_quality_run_consistency_custom

Example: auto-discover split chunks from experiment summary folders
  python scripts/analyze_paired_quality_run_consistency.py ^
    --summary_roots runs/echonet_multisplit_compare/experiment ^
    --splits val test ^
    --out_dir runs/echonet_multisplit_compare/consistency_auto

Example: compact run discovery from experiment + model folders
  python scripts/analyze_paired_quality_run_consistency.py ^
    --experiment real_multisplit_compare ^
    --model geogain ^
    --splits val test ^
    --out_dir runs/real_multisplit_compare/consistency_geogain

Example: run all dataset/model combinations in one call
  python scripts/analyze_paired_quality_run_consistency.py ^
    --experiment echonet_multisplit_compare real_multisplit_compare ^
    --model default geogain ^
    --splits val test
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.paired_run_consistency import (
    benjamini_hochberg_fdr,
    build_across_run_results,
    build_formatted_results_table,
    collect_cross_run_samples,
    compute_run_level_summary,
    load_metric_direction_override,
    plot_combined_comprehensive_metrics,
    plot_run_consistency_forest,
    plot_run_metric_heatmap,
    plot_selected_metrics_over_time_from_summary,
)


FDR_SUBSET_SPECS = (
    {
        "subset_key": "all_metrics",
        "subset_label": "All metrics",
        "subset_note": "Baseline FDR family with all tracked metrics.",
        "exclude_metrics": (),
    },
    {
        "subset_key": "exclude_fid_kid",
        "subset_label": "Exclude FID/KID",
        "subset_note": "Removes perceptual-distribution metrics FID and KID.",
        "exclude_metrics": ("FID", "KID"),
    },
    {
        "subset_key": "exclude_fid_kid_anatomy_target",
        "subset_label": "Exclude FID/KID + target anatomy checks",
        "subset_note": (
            "Removes FID, KID, AnatomyGradCorr_Target, and AnatomyNMI_Target "
            "before recomputing BH-FDR."
        ),
        "exclude_metrics": ("FID", "KID", "AnatomyGradCorr_Target", "AnatomyNMI_Target"),
    },
)


def _normalize_metric_key(metric_name):
    return str(metric_name).strip().lower()


def _prepare_improvement_significance_detail(results_df, alpha=0.05):
    if results_df is None or results_df.empty:
        return pd.DataFrame()

    alpha = float(alpha)
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"--significance_alpha must be in (0, 1], got {alpha}")

    detail = results_df.copy()
    if "improvement_p_value" not in detail.columns:
        detail["improvement_p_value"] = pd.to_numeric(detail.get("p_value"), errors="coerce")
    if "improvement_q_value" not in detail.columns:
        detail["improvement_q_value"] = pd.to_numeric(detail.get("q_value"), errors="coerce")
    if "improvement_test" not in detail.columns:
        detail["improvement_test"] = detail.get("test", "unknown")
    if "improvement_test_alternative" not in detail.columns:
        detail["improvement_test_alternative"] = "two-sided"

    center_vals = pd.to_numeric(detail.get("across_run_center"), errors="coerce")
    improve_p_vals = pd.to_numeric(detail.get("improvement_p_value"), errors="coerce")
    detail["improved_directionally"] = center_vals > 0.0
    detail["significant_improvement_raw"] = detail["improved_directionally"] & (improve_p_vals <= alpha)
    detail["significance_alpha"] = alpha

    keep_cols = [
        "split",
        "metric",
        "across_run_center",
        "positive_runs",
        "total_runs",
        "fraction_positive_runs",
        "test",
        "p_value",
        "q_value",
        "improvement_test",
        "improvement_test_alternative",
        "improvement_p_value",
        "improvement_q_value",
        "improved_directionally",
        "significant_improvement_raw",
        "significance_alpha",
    ]
    keep_cols = [c for c in keep_cols if c in detail.columns]
    detail = detail[keep_cols].copy()
    detail = detail.sort_values(["split", "metric"], kind="mergesort").reset_index(drop=True)
    return detail


def _summarize_improvement_significance(detail_df, alpha=0.05, fdr_sig_col="significant_improvement_fdr"):
    if detail_df is None or detail_df.empty:
        return pd.DataFrame()

    summary_rows = []
    for split, g in detail_df.groupby("split", dropna=False):
        n_metrics = int(len(g))
        n_directional = int(g["improved_directionally"].sum())
        n_sig_raw = int(g["significant_improvement_raw"].sum())
        n_sig_fdr = int(g[fdr_sig_col].sum())
        summary_rows.append(
            {
                "split": str(split),
                "n_metrics": n_metrics,
                "n_directionally_improved": n_directional,
                "n_significant_improvement_raw": n_sig_raw,
                "n_significant_improvement_fdr": n_sig_fdr,
                "all_metrics_directionally_improved": bool(n_metrics > 0 and n_directional == n_metrics),
                "all_metrics_significant_improvement_raw": bool(n_metrics > 0 and n_sig_raw == n_metrics),
                "all_metrics_significant_improvement_fdr": bool(n_metrics > 0 and n_sig_fdr == n_metrics),
                "significance_alpha": float(alpha),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["split"], kind="mergesort").reset_index(drop=True)
    return summary_df


def _load_run_level_csv(path):
    p = Path(path).expanduser().resolve()
    df = pd.read_csv(p)
    required = {
        "run_id",
        "split",
        "metric",
        "effect_median",
        "effect_mean",
        "effect_std",
        "effect_iqr",
        "n_samples",
        "fraction_positive",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Run-level CSV missing required columns {missing}: {p}")
    return df


def _dedupe_paths(paths):
    unique = []
    seen = set()
    for p in paths:
        rp = Path(p).expanduser().resolve()
        key = str(rp).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(rp)
    return unique


def _extract_run_dirs_from_run_summary(run_summary_df):
    if run_summary_df is None or run_summary_df.empty:
        return []
    if "run_dir" not in run_summary_df.columns:
        return []
    raw_dirs = []
    for raw_val in run_summary_df["run_dir"].dropna().astype(str).tolist():
        txt = str(raw_val).strip()
        if not txt:
            continue
        raw_dirs.append(Path(txt).expanduser().resolve())
    return _dedupe_paths(raw_dirs)


def _discover_summary_dirs(summary_roots, strict=False):
    discovered = []
    for raw_root in (summary_roots or []):
        root = Path(raw_root).expanduser().resolve()
        if not root.exists():
            msg = f"Summary root does not exist: {root}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue
        if not root.is_dir():
            msg = f"Summary root is not a directory: {root}"
            if strict:
                raise NotADirectoryError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        found_here = []
        direct_manifest = root / "run_manifest.json"
        if direct_manifest.is_file():
            found_here.append(root)
        for manifest_path in root.rglob("run_manifest.json"):
            parent = manifest_path.parent
            if parent == root and direct_manifest.is_file():
                continue
            if str(parent.name).strip().lower().startswith("summary"):
                found_here.append(parent.resolve())

        if not found_here:
            msg = f"No summary directories with run_manifest.json found under: {root}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue
        discovered.extend(found_here)

    return _dedupe_paths(discovered)


def _resolve_experiment_candidates(experiment, runs_root="runs"):
    exp_txt = str(experiment).strip()
    if not exp_txt:
        return []

    exp_path = Path(exp_txt).expanduser()
    candidates = []
    if exp_path.is_absolute():
        candidates.append(exp_path.resolve())
    else:
        cwd = Path.cwd().resolve()
        candidates.extend(
            [
                (cwd / exp_path).resolve(),
                (PROJECT_ROOT / exp_path).resolve(),
                (cwd / runs_root / exp_path).resolve(),
                (PROJECT_ROOT / runs_root / exp_path).resolve(),
            ]
        )
    return _dedupe_paths(candidates)


def _resolve_model_dir_in_split(split_dir, model_name):
    split_dir = Path(split_dir).expanduser().resolve()
    model_name = str(model_name).strip()
    if not model_name:
        return None

    direct = (split_dir / model_name).resolve()
    if direct.is_dir():
        return direct

    model_name_lc = model_name.lower()
    for child in split_dir.iterdir():
        if child.is_dir() and child.name.strip().lower() == model_name_lc:
            return child.resolve()
    return None


def _discover_run_dirs_from_experiment_model(experiment, model, runs_root="runs", strict=False):
    model_name = str(model).strip()
    if not model_name:
        raise ValueError("Missing --model value for compact run discovery.")

    exp_candidates = _resolve_experiment_candidates(experiment=experiment, runs_root=runs_root)
    run_root_candidates = []
    for exp_dir in exp_candidates:
        run_root_candidates.extend(
            [
                (exp_dir / "experiment" / "runs").resolve(),
                (exp_dir / "runs").resolve(),
            ]
        )
    run_roots = [p for p in _dedupe_paths(run_root_candidates) if p.is_dir()]
    if not run_roots:
        msg = (
            f"Could not locate runs directory for --experiment {experiment!r}. "
            "Expected either <experiment>/experiment/runs or <experiment>/runs."
        )
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning)
        return []

    run_dirs = []
    for run_root in run_roots:
        split_dirs = sorted(
            [p for p in run_root.iterdir() if p.is_dir() and p.name.strip().lower().startswith("split_")],
            key=lambda p: p.name.lower(),
        )
        if not split_dirs:
            split_dirs = sorted(
                [p for p in run_root.iterdir() if p.is_dir()],
                key=lambda p: p.name.lower(),
            )
        for split_dir in split_dirs:
            model_dir = _resolve_model_dir_in_split(split_dir, model_name=model_name)
            if model_dir is not None:
                run_dirs.append(model_dir)

    run_dirs = _dedupe_paths(run_dirs)
    if not run_dirs:
        msg = (
            f"No split run directories found for --experiment {experiment!r} and --model {model_name!r}. "
            "Expected pattern: .../runs/split_*/<model>."
        )
        if strict:
            raise FileNotFoundError(msg)
        warnings.warn(msg, RuntimeWarning)
    return run_dirs


def _resolve_run_dir_from_manifest_record(record, summary_dir):
    summary_dir = Path(summary_dir).expanduser().resolve()
    run_out_dir = str(record.get("run_out_dir", "")).strip()
    split_tag = str(record.get("split_tag", "")).strip()
    model = str(record.get("model", "")).strip()

    candidates = []
    if run_out_dir:
        raw = Path(run_out_dir).expanduser()
        if raw.is_absolute():
            candidates.append(raw.resolve())
        else:
            anchors = [
                Path.cwd().resolve(),
                PROJECT_ROOT.resolve(),
                summary_dir.resolve(),
                summary_dir.parent.resolve(),
                summary_dir.parent.parent.resolve(),
            ]
            for anchor in anchors:
                candidates.append((anchor / raw).resolve())

    if split_tag and model:
        candidates.extend(
            [
                (summary_dir / "runs" / split_tag / model).resolve(),
                (summary_dir.parent / "runs" / split_tag / model).resolve(),
                (summary_dir.parent.parent / "runs" / split_tag / model).resolve(),
                (summary_dir.parent.parent / "experiment" / "runs" / split_tag / model).resolve(),
            ]
        )

    for cand in _dedupe_paths(candidates):
        if cand.is_dir():
            return cand
    return None


def _collect_run_dirs_from_summary_dirs(summary_dirs, strict=False):
    run_dirs = []
    for raw_summary_dir in (summary_dirs or []):
        summary_dir = Path(raw_summary_dir).expanduser().resolve()
        manifest_path = summary_dir / "run_manifest.json"
        if not manifest_path.is_file():
            msg = f"Missing run_manifest.json in summary directory: {summary_dir}"
            if strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue
        try:
            with manifest_path.open("r", encoding="utf-8") as f_manifest:
                manifest = json.load(f_manifest)
        except Exception as exc:
            msg = f"Failed to parse manifest {manifest_path}: {exc}"
            if strict:
                raise RuntimeError(msg) from exc
            warnings.warn(msg, RuntimeWarning)
            continue

        records = manifest.get("records", [])
        if not isinstance(records, list):
            msg = f"Invalid records payload in manifest: {manifest_path}"
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        for rec in records:
            if not isinstance(rec, dict):
                continue
            run_dir = _resolve_run_dir_from_manifest_record(rec, summary_dir=summary_dir)
            if run_dir is None:
                msg = (
                    "Could not resolve run directory from manifest record "
                    f"(summary={summary_dir}, split_tag={rec.get('split_tag')}, model={rec.get('model')}, "
                    f"run_out_dir={rec.get('run_out_dir')})."
                )
                if strict:
                    raise FileNotFoundError(msg)
                warnings.warn(msg, RuntimeWarning)
                continue
            run_dirs.append(run_dir)
    return _dedupe_paths(run_dirs)


def _build_improvement_significance_tables(results_df, alpha=0.05):
    detail = _prepare_improvement_significance_detail(results_df=results_df, alpha=alpha)
    if detail.empty:
        return pd.DataFrame(), pd.DataFrame()

    improve_q_vals = pd.to_numeric(detail.get("improvement_q_value"), errors="coerce")
    detail["significant_improvement_fdr"] = detail["improved_directionally"] & (improve_q_vals <= float(alpha))
    summary_df = _summarize_improvement_significance(
        detail_df=detail,
        alpha=float(alpha),
        fdr_sig_col="significant_improvement_fdr",
    )
    return detail, summary_df


def _build_improvement_significance_subset_tables(results_df, alpha=0.05, subset_specs=None):
    base_detail = _prepare_improvement_significance_detail(results_df=results_df, alpha=alpha)
    if base_detail.empty:
        return pd.DataFrame(), pd.DataFrame()

    specs = list(subset_specs or FDR_SUBSET_SPECS)
    if not specs:
        return pd.DataFrame(), pd.DataFrame()

    metric_keys = base_detail["metric"].astype(str).map(_normalize_metric_key)
    subset_detail_parts = []
    subset_summary_parts = []
    subset_rank = {}

    for rank, spec in enumerate(specs):
        subset_key = str(spec.get("subset_key", "")).strip()
        if not subset_key:
            continue
        subset_rank[subset_key] = rank
        subset_label = str(spec.get("subset_label", subset_key)).strip()
        subset_note = str(spec.get("subset_note", "")).strip()
        exclude_metrics = [str(m).strip() for m in spec.get("exclude_metrics", ()) if str(m).strip()]
        exclude_key_set = {_normalize_metric_key(m) for m in exclude_metrics}

        keep_mask = ~metric_keys.isin(exclude_key_set)
        subset_detail = base_detail.loc[keep_mask].copy()
        if subset_detail.empty:
            continue

        subset_detail["subset_key"] = subset_key
        subset_detail["subset_label"] = subset_label
        subset_detail["subset_note"] = subset_note
        subset_detail["subset_excluded_metrics"] = ";".join(exclude_metrics)
        subset_detail["subset_improvement_q_value"] = pd.Series(np.nan, index=subset_detail.index, dtype=np.float64)

        for _, idx in subset_detail.groupby("split", dropna=False).groups.items():
            p_vals = pd.to_numeric(subset_detail.loc[idx, "improvement_p_value"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            subset_q_vals = benjamini_hochberg_fdr(p_vals)
            subset_detail.loc[idx, "subset_improvement_q_value"] = subset_q_vals

        subset_q_vals = pd.to_numeric(subset_detail["subset_improvement_q_value"], errors="coerce")
        subset_detail["significant_improvement_fdr"] = (
            subset_detail["improved_directionally"] & (subset_q_vals <= float(alpha))
        )
        subset_detail = subset_detail.sort_values(["split", "metric"], kind="mergesort").reset_index(drop=True)

        summary_df = _summarize_improvement_significance(
            detail_df=subset_detail,
            alpha=float(alpha),
            fdr_sig_col="significant_improvement_fdr",
        )
        if not summary_df.empty:
            summary_df["subset_key"] = subset_key
            summary_df["subset_label"] = subset_label
            summary_df["subset_note"] = subset_note
            summary_df["subset_excluded_metrics"] = ";".join(exclude_metrics)
            summary_df["subset_n_excluded_metrics"] = int(len(exclude_metrics))
            summary_df = summary_df[
                [
                    "subset_key",
                    "subset_label",
                    "subset_note",
                    "subset_excluded_metrics",
                    "subset_n_excluded_metrics",
                    "split",
                    "n_metrics",
                    "n_directionally_improved",
                    "n_significant_improvement_raw",
                    "n_significant_improvement_fdr",
                    "all_metrics_directionally_improved",
                    "all_metrics_significant_improvement_raw",
                    "all_metrics_significant_improvement_fdr",
                    "significance_alpha",
                ]
            ].copy()
            subset_summary_parts.append(summary_df)

        subset_detail_parts.append(subset_detail)

    if not subset_detail_parts:
        return pd.DataFrame(), pd.DataFrame()

    subset_detail_out = pd.concat(subset_detail_parts, axis=0, ignore_index=True)
    subset_detail_out["_subset_rank"] = subset_detail_out["subset_key"].map(
        lambda k: subset_rank.get(str(k), len(subset_rank))
    )
    subset_detail_out = (
        subset_detail_out.sort_values(["_subset_rank", "split", "metric"], kind="mergesort")
        .drop(columns=["_subset_rank"])
        .reset_index(drop=True)
    )

    if subset_summary_parts:
        subset_summary_out = pd.concat(subset_summary_parts, axis=0, ignore_index=True)
        subset_summary_out["_subset_rank"] = subset_summary_out["subset_key"].map(
            lambda k: subset_rank.get(str(k), len(subset_rank))
        )
        subset_summary_out = (
            subset_summary_out.sort_values(["_subset_rank", "split"], kind="mergesort")
            .drop(columns=["_subset_rank"])
            .reset_index(drop=True)
        )
    else:
        subset_summary_out = pd.DataFrame()

    return subset_detail_out, subset_summary_out


def _normalize_cli_value_list(raw_values):
    if raw_values is None:
        return []
    out = []
    for val in raw_values:
        txt = str(val).strip()
        if txt:
            out.append(txt)
    return out


def _experiment_name_from_value(experiment):
    exp_txt = str(experiment).strip()
    if not exp_txt:
        return "experiment"
    exp_name = Path(exp_txt).name.strip()
    return exp_name if exp_name else exp_txt.replace("\\", "_").replace("/", "_")


def _resolve_job_out_dir(args, experiment=None, model=None, multi_job=False):
    if args.out_dir_template:
        try:
            out_txt = str(args.out_dir_template).format(
                experiment=str(experiment or "").strip(),
                experiment_name=_experiment_name_from_value(experiment),
                model=str(model or "").strip(),
            )
        except KeyError as exc:
            raise ValueError(
                f"Invalid --out_dir_template placeholder {exc!s}. "
                "Supported placeholders: {experiment}, {experiment_name}, {model}."
            ) from exc
        out_txt = out_txt.strip()
        if not out_txt:
            raise ValueError("Resolved --out_dir_template is empty.")
        return Path(out_txt).expanduser().resolve()

    if multi_job:
        if not experiment or not model:
            raise ValueError("Internal error: missing experiment/model for multi-job out_dir resolution.")
        return (Path("runs") / _experiment_name_from_value(experiment) / f"consistency_{str(model).strip()}").resolve()

    return Path(args.out_dir).expanduser().resolve()


def _run_single_consistency_job(args, out_dir, experiment=None, model=None):
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_list = [str(s).strip().lower() for s in args.splits if str(s).strip()]
    if not split_list:
        raise ValueError("No valid splits provided.")

    if args.metric_direction_json:
        metric_direction_override = load_metric_direction_override(args.metric_direction_json)
    else:
        metric_direction_override = {}

    run_dirs_for_history = []
    if args.run_level_csv:
        run_summary_df = _load_run_level_csv(args.run_level_csv)
        run_level_csv_path = out_dir / "run_level_summary.csv"
        run_summary_df.to_csv(run_level_csv_path, index=False)
        run_dirs_for_history = _extract_run_dirs_from_run_summary(run_summary_df)
        per_sample_out = None
    else:
        run_dirs = []
        if args.runs:
            run_dirs.extend(Path(p).expanduser().resolve() for p in args.runs)
        if experiment and model:
            compact_run_dirs = _discover_run_dirs_from_experiment_model(
                experiment=experiment,
                model=model,
                strict=bool(args.strict),
            )
            run_dirs.extend(compact_run_dirs)
            if compact_run_dirs:
                print(
                    "[INFO] Compact run discovery "
                    f"(--experiment={experiment}, --model={model}) "
                    f"found {len(compact_run_dirs)} run directories."
                )

        explicit_summary_dirs = []
        if args.summary_dirs:
            explicit_summary_dirs.extend(Path(p).expanduser().resolve() for p in args.summary_dirs)
        discovered_summary_dirs = _discover_summary_dirs(
            summary_roots=args.summary_roots,
            strict=bool(args.strict),
        )
        summary_dirs = _dedupe_paths(explicit_summary_dirs + discovered_summary_dirs)
        if summary_dirs:
            run_dirs.extend(
                _collect_run_dirs_from_summary_dirs(
                    summary_dirs=summary_dirs,
                    strict=bool(args.strict),
                )
            )

        run_dirs = _dedupe_paths(run_dirs)
        if not run_dirs:
            raise ValueError(
                "Provide --runs and/or --summary_dirs/--summary_roots and/or --experiment+--model for raw mode, "
                "or use --run_level_csv for replot mode."
            )

        print(f"[INFO] Using {len(run_dirs)} run directories for raw extraction.")
        if summary_dirs:
            print(f"[INFO] Summary directories considered: {len(summary_dirs)}")
        per_sample_df = collect_cross_run_samples(
            run_dirs=run_dirs,
            splits=split_list,
            metric_direction=metric_direction_override,
            eps=float(args.eps),
            strict=bool(args.strict),
        )
        if per_sample_df.empty:
            raise RuntimeError("No usable per-sample rows were collected from the provided runs.")
        per_sample_out = out_dir / "per_sample_signed_relative.csv"
        per_sample_df.to_csv(per_sample_out, index=False)

        run_summary_df = compute_run_level_summary(per_sample_df)
        if run_summary_df.empty:
            raise RuntimeError("Run-level summary is empty after processing per-sample rows.")
        run_level_csv_path = out_dir / "run_level_summary.csv"
        run_summary_df.to_csv(run_level_csv_path, index=False)
        run_dirs_for_history = list(run_dirs)

    results_df = build_across_run_results(
        run_summary_df=run_summary_df,
        run_effect=str(args.center),
        center=str(args.center),
        n_boot=int(args.bootstrap_samples),
        random_seed=int(args.random_seed),
        improvement_alternative=str(args.improvement_alternative),
    )
    if results_df.empty:
        raise RuntimeError("Across-run results table is empty; check input data.")
    results_csv_path = out_dir / "across_run_results.csv"
    results_df.to_csv(results_csv_path, index=False)

    formatted_df = build_formatted_results_table(
        results_df=results_df,
        center=str(args.center),
        precision=4,
    )
    formatted_csv_path = out_dir / "across_run_results_formatted.csv"
    formatted_df.to_csv(formatted_csv_path, index=False)

    improvement_detail_df, improvement_summary_df = _build_improvement_significance_tables(
        results_df=results_df,
        alpha=float(args.significance_alpha),
    )
    improvement_csv_path = out_dir / "metric_improvement_significance.csv"
    improvement_detail_df.to_csv(improvement_csv_path, index=False)
    improvement_summary_csv_path = out_dir / "metric_improvement_significance_summary.csv"
    improvement_summary_df.to_csv(improvement_summary_csv_path, index=False)
    subset_improvement_csv_path = out_dir / "metric_improvement_significance_fdr_subsets.csv"
    subset_improvement_summary_csv_path = out_dir / "metric_improvement_significance_summary_fdr_subsets.csv"
    subset_improvement_detail_df, subset_improvement_summary_df = _build_improvement_significance_subset_tables(
        results_df=results_df,
        alpha=float(args.significance_alpha),
    )
    subset_improvement_detail_df.to_csv(subset_improvement_csv_path, index=False)
    subset_improvement_summary_df.to_csv(subset_improvement_summary_csv_path, index=False)

    available_splits = sorted(
        {
            str(s).strip().lower()
            for s in run_summary_df["split"].astype(str).tolist()
            if str(s).strip()
        }
    )
    selected_splits = [s for s in split_list if s in available_splits]
    if not selected_splits:
        raise RuntimeError("None of the requested splits are available in run-level summary data.")

    forest_path = out_dir / "run_consistency_forest.png"
    plot_run_consistency_forest(
        run_summary_df=run_summary_df,
        out_path=forest_path,
        run_effect=str(args.center),
        center=str(args.center),
        interval=str(args.interval),
        splits=selected_splits,
        n_boot=int(args.bootstrap_samples),
        random_seed=int(args.random_seed),
        dpi=int(args.dpi),
    )

    heatmap_paths = []
    for split in selected_splits:
        heatmap_path = out_dir / f"run_metric_heatmap_{split}.png"
        plot_run_metric_heatmap(
            run_summary_df=run_summary_df,
            split=split,
            out_path=heatmap_path,
            run_effect=str(args.center),
            annotate_max_cells=int(args.annotate_heatmap_max_cells),
            dpi=int(args.dpi),
        )
        heatmap_paths.append(heatmap_path)

    comprehensive_plot_path = None
    comprehensive_summary_path = None
    selected_metric_plot_paths = []
    if run_dirs_for_history:
        comprehensive_plot_path = out_dir / "comprehensive_metrics_across_runs.png"
        comprehensive_summary_path = out_dir / "comprehensive_metrics_across_runs_summary.csv"
        try:
            plot_combined_comprehensive_metrics(
                run_dirs=run_dirs_for_history,
                out_path=comprehensive_plot_path,
                summary_out_path=comprehensive_summary_path,
                ci=float(args.comprehensive_ci),
                dpi=int(args.dpi),
                strict=bool(args.strict),
                dataset_label=experiment,
                model_label=model,
            )
            combined_summary_df = pd.read_csv(comprehensive_summary_path)
            selected_metric_plot_paths = plot_selected_metrics_over_time_from_summary(
                summary_df=combined_summary_df,
                out_dir=out_dir,
                metric_specs=[
                    {
                        "title": "TGCClip_U_low Over Time",
                        "filename": "TGCClip_U_low_over_time_across_runs.png",
                        "selectors": [("exact", "TGCClip_U_low")],
                    },
                    {
                        "title": "TGCClip_fid Over Time",
                        "filename": "TGCClip_fid_over_time_across_runs.png",
                        "selectors": [("exact", "TGCClip_fid")],
                    },
                    {
                        "title": "TGCClip_ref_hist_wasserstein_depth Over Time",
                        "filename": "TGCClip_ref_hist_wasserstein_depth_over_time_across_runs.png",
                        "selectors": [
                            ("exact", "TGCClip_ref_hist_wasserstein_depth"),
                            ("prefix", "TGCClip_ref_hist_wasserstein_depth_"),
                        ],
                    },
                ],
                dpi=int(args.dpi),
            )
        except Exception as exc:
            msg = f"Could not generate combined comprehensive metrics plot: {exc}"
            if args.strict:
                raise RuntimeError(msg) from exc
            warnings.warn(msg, RuntimeWarning)
            comprehensive_plot_path = None
            comprehensive_summary_path = None
            selected_metric_plot_paths = []
    else:
        print("[INFO] Skipping combined comprehensive metrics plot (no run directories available).")

    print("Cross-run consistency analysis complete.")
    if per_sample_out is not None:
        print("Per-sample signed-relative rows:")
        print(" ", per_sample_out)
    print("Run-level summary:")
    print(" ", run_level_csv_path)
    print("Across-run results:")
    print(" ", results_csv_path)
    print("Formatted results:")
    print(" ", formatted_csv_path)
    print("Metric improvement significance:")
    print(" ", improvement_csv_path)
    print("Metric improvement significance summary:")
    print(" ", improvement_summary_csv_path)
    print("Metric improvement significance with subset-specific FDR:")
    print(" ", subset_improvement_csv_path)
    print("Metric improvement significance summary with subset-specific FDR:")
    print(" ", subset_improvement_summary_csv_path)
    if not improvement_summary_df.empty:
        print("[Significance summary]")
        for _, row in improvement_summary_df.iterrows():
            split = str(row.get("split", ""))
            all_dir = bool(row.get("all_metrics_directionally_improved", False))
            all_raw = bool(row.get("all_metrics_significant_improvement_raw", False))
            all_fdr = bool(row.get("all_metrics_significant_improvement_fdr", False))
            alpha = float(row.get("significance_alpha", float(args.significance_alpha)))
            print(
                " ",
                (
                    f"split={split}: all_directional={all_dir}, "
                    f"all_significant_raw@alpha={all_raw}, "
                    f"all_significant_fdr@alpha={all_fdr} (alpha={alpha:g})"
                ),
            )
    if not subset_improvement_summary_df.empty:
        print("[Subset FDR significance summary]")
        for _, row in subset_improvement_summary_df.iterrows():
            subset_key = str(row.get("subset_key", ""))
            split = str(row.get("split", ""))
            n_sig_fdr = int(row.get("n_significant_improvement_fdr", 0))
            n_metrics = int(row.get("n_metrics", 0))
            alpha = float(row.get("significance_alpha", float(args.significance_alpha)))
            print(
                " ",
                f"subset={subset_key}, split={split}: significant_fdr={n_sig_fdr}/{n_metrics} (alpha={alpha:g})",
            )
    print("Forest plot:")
    print(" ", forest_path)
    print("Heatmaps:")
    for hp in heatmap_paths:
        print(" ", hp)
    if comprehensive_plot_path is not None:
        print("Combined comprehensive metrics plot:")
        print(" ", comprehensive_plot_path)
    if comprehensive_summary_path is not None:
        print("Combined comprehensive metrics summary:")
        print(" ", comprehensive_summary_path)
    if selected_metric_plot_paths:
        print("Selected combined metric plots:")
        for sp in selected_metric_plot_paths:
            print(" ", sp)


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Analyze paired-quality improvement consistency across multiple training runs "
            "using run-level summaries."
        )
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help=(
            "Run directories containing val/test paired-quality CSV exports "
            "(paired_metrics_diff_boxplot_<split>_values.csv). "
            "Optional when --summary_dirs, --summary_roots, or --experiment+--model are used."
        ),
    )
    ap.add_argument(
        "--experiment",
        nargs="+",
        default=None,
        help=(
            "Compact run discovery: one or more experiment folder names/paths "
            "(e.g. real_multisplit_compare runs/echonet_multisplit_compare). "
            "Use together with --model."
        ),
    )
    ap.add_argument(
        "--model",
        nargs="+",
        default=None,
        help=(
            "Compact run discovery: one or more model folder names under each split run "
            "(e.g. default geogain). Use together with --experiment."
        ),
    )
    ap.add_argument(
        "--out_dir_template",
        type=str,
        default=None,
        help=(
            "Optional per-job output template for multi-job mode. "
            "Supported placeholders: {experiment}, {experiment_name}, {model}. "
            "Example: runs/{experiment_name}/consistency_{model}."
        ),
    )
    ap.add_argument(
        "--summary_dirs",
        nargs="+",
        default=None,
        help=(
            "One or more experiment summary directories containing run_manifest.json "
            "(for example: .../experiment/summary .../experiment/summary_split_02). "
            "Run directories are auto-discovered from manifest records."
        ),
    )
    ap.add_argument(
        "--summary_roots",
        nargs="+",
        default=None,
        help=(
            "One or more root directories to recursively search for summary*/run_manifest.json. "
            "Useful when split chunks were downloaded separately."
        ),
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=("val", "test"),
        help="Splits to include (default: val test).",
    )
    ap.add_argument(
        "--run_level_csv",
        type=str,
        default=None,
        help=(
            "Optional existing run-level summary CSV for replot/recompute mode. "
            "When provided, raw run CSV extraction is skipped."
        ),
    )
    ap.add_argument(
        "--metric_direction_json",
        type=str,
        default=None,
        help="Optional JSON file mapping metric names to 'higher'/'lower'.",
    )
    ap.add_argument(
        "--center",
        type=str,
        choices=("median", "mean"),
        default="median",
        help="Run-level effect and across-run center statistic.",
    )
    ap.add_argument(
        "--interval",
        type=str,
        choices=("iqr", "sd", "bootstrap_ci"),
        default="bootstrap_ci",
        help="Across-run interval for the forest plot.",
    )
    ap.add_argument(
        "--bootstrap_samples",
        type=int,
        default=2000,
        help="Bootstrap resamples for confidence intervals.",
    )
    ap.add_argument(
        "--random_seed",
        type=int,
        default=2026,
        help="Random seed used for bootstrap and jitter.",
    )
    ap.add_argument(
        "--eps",
        type=float,
        default=1e-6,
        help="Numerical epsilon for symmetric relative-improvement computation.",
    )
    ap.add_argument(
        "--annotate_heatmap_max_cells",
        type=int,
        default=120,
        help="Annotate heatmap cell values only when rows*cols <= this threshold.",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="runs/paired_quality_run_consistency",
        help="Output directory for tables and figures (single-job mode).",
    )
    ap.add_argument(
        "--improvement_alternative",
        type=str,
        choices=("greater", "two-sided", "less"),
        default="greater",
        help=(
            "Alternative hypothesis for the dedicated improvement test. "
            "'greater' tests whether run-level effects are > 0."
        ),
    )
    ap.add_argument(
        "--significance_alpha",
        type=float,
        default=0.05,
        help="Alpha threshold used for significance flags in metric improvement tables.",
    )
    ap.add_argument(
        "--comprehensive_ci",
        type=float,
        default=0.95,
        help="Confidence level for aggregated comprehensive training-history plot.",
    )
    ap.add_argument("--dpi", type=int, default=300, help="Saved figure DPI.")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail on missing runs/splits instead of emitting warnings and continuing.",
    )
    args = ap.parse_args()

    experiments = _normalize_cli_value_list(args.experiment)
    models = _normalize_cli_value_list(args.model)
    if bool(experiments) ^ bool(models):
        raise ValueError("Use --experiment and --model together (or omit both).")

    job_specs = []
    if experiments and models:
        for experiment in experiments:
            for model in models:
                job_specs.append((experiment, model))
    else:
        job_specs.append((None, None))

    if args.run_level_csv and len(job_specs) > 1:
        raise ValueError("--run_level_csv can only be used with a single job.")

    multi_job = len(job_specs) > 1
    if multi_job:
        print(f"[INFO] Running multi-job consistency analysis for {len(job_specs)} experiment/model combinations.")

    completed_out_dirs = []
    for idx, (experiment, model) in enumerate(job_specs, start=1):
        out_dir = _resolve_job_out_dir(
            args=args,
            experiment=experiment,
            model=model,
            multi_job=multi_job,
        )
        if multi_job:
            print(
                f"[INFO] Job {idx}/{len(job_specs)}: experiment={experiment}, model={model}, out_dir={out_dir}"
            )
        _run_single_consistency_job(
            args=args,
            out_dir=out_dir,
            experiment=experiment,
            model=model,
        )
        completed_out_dirs.append(out_dir)

    if multi_job:
        print("[INFO] Multi-job analysis complete. Output directories:")
        for out_dir in completed_out_dirs:
            print(" ", out_dir)


if __name__ == "__main__":
    main()
