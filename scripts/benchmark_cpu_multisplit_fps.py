#!/usr/bin/env python3
"""
Benchmark CPU inference FPS for multisplit experiments, with optional split
recreation/cleanup and cross-dataset plotting.

This script is intended for the RQ2 FPS figure workflow:
  runs/rq2_tradeoff_suite/run_consistency_forest_grouped_fps_test_cross_dataset.png

It will:
1) Discover split runs under one or more experiment folders.
2) Recreate missing split data roots when requested.
3) Measure CPU inference time/FPS per run on the selected eval split.
4) Optionally delete recreated split data right after each split finishes.
5) Emit CPU-only and GPU-vs-CPU grouped FPS plots.

Example:
  python scripts/benchmark_cpu_multisplit_fps.py ^
    --datasets echonet ^
    --recreate_missing_splits ^
    --delete_split_after_benchmark ^
    --echonet_video_dir "C:/path/to/echonet/videos"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import warnings
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
import cv2
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.video_pairs import WindowDataset
from models.generator import Generator, PhysicsGainGenerator
from models.geogain import GeoGainNet
from models.pix2pix import UNetGenerator as Pix2PixGenerator
from train import (
    _build_aug_cfg,
    _build_generator_input,
    _extract_pred_and_aux,
    _forward_generator_with_geometry,
    _gt_gain_to_correction_target,
    _normalize_gain_for_vis,
    _prepare_gain_map,
    _prepare_model_geometry_inputs,
    _resolve_gain_tgc_bias,
    _resolve_model_input_channels,
    _resolve_paired_neighbor_cfg,
    _resolve_tgc_geometry,
    _write_inference_time_samples,
    _write_scalar_metrics,
)


DEFAULT_EXPERIMENT_DIRS = (
    "runs/real_multisplit_compare/experiment",
    "runs/echonet_multisplit_compare/experiment",
)
DEFAULT_MODELS = ("default", "geogain")
DEFAULT_EVAL_SPLIT = "test"
DEFAULT_CPU_OUT_DIR = "runs_cpu/rq2_cpu_fps_benchmark"
DEFAULT_PLOT_OUT_DIR = "runs/rq2_tradeoff_suite"
DEFAULT_GPU_PLOT_PATH = "runs/rq2_tradeoff_suite/run_consistency_forest_grouped_fps_test_cross_dataset.png"
DEFAULT_QUALITATIVE_MODELS = ("default", "geogain")
DEFAULT_QUALITATIVE_SPLITS = ("train", "val", "test")

MODEL_LABEL_ALIASES = {
    "default": "RetinexNet",
    "geogain": "GeoGainNet",
}

CONTROLLED_PREP_KEYS = {
    "out_dir",
    "split_ratio",
    "test_ratio",
    "seed",
    "generate_test_split",
    "no_test_split",
}

PREP_KIND_TO_SCRIPT = {
    "real_ffmpeg": PROJECT_ROOT / "scripts" / "prepare_from_videos_ffmpeg.py",
    "echonet_curved_pairs": PROJECT_ROOT / "scripts" / "prepare_echonet_curved_pairs.py",
}

SUPPLEMENTAL_METRIC_ALIASES = {
    "InferenceFPS": ("InferenceFPS", "fps", "FPS", "inference_fps"),
    "InferenceTimeMs": (
        "InferenceTimeMs",
        "inference_time_ms",
        "inference_time",
        "latency_ms",
        "latency",
    ),
}


def _normalize_cli_key(raw_key) -> str:
    key = str(raw_key or "").strip()
    while key.startswith("-"):
        key = key[1:]
    return key


def _mapping_to_cli_args(mapping: Dict) -> List[str]:
    args: List[str] = []
    for raw_key, raw_value in (mapping or {}).items():
        if raw_value is None:
            continue
        flag = str(raw_key).strip()
        if not flag:
            continue
        if not flag.startswith("-"):
            flag = f"--{flag}"
        if isinstance(raw_value, bool):
            if raw_value:
                args.append(flag)
            continue
        if isinstance(raw_value, (list, tuple)):
            args.append(flag)
            args.extend(str(v) for v in raw_value)
            continue
        args.extend([flag, str(raw_value)])
    return args


def _load_yaml(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if obj is None:
        obj = {}
    if not isinstance(obj, dict):
        raise ValueError(f"Config must be a mapping/dict: {path}")
    return obj


def _resolve_existing_path(path_text: str, run_dir: Path) -> Path:
    raw = Path(os.path.expanduser(str(path_text)))
    if raw.is_absolute():
        return raw
    candidates = [
        (PROJECT_ROOT / raw).resolve(),
        (run_dir / raw).resolve(),
        raw.resolve(),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


def _looks_like_state_dict(candidate) -> bool:
    if not isinstance(candidate, dict) or not candidate:
        return False
    tensor_values = sum(torch.is_tensor(v) for v in candidate.values())
    return tensor_values >= max(5, int(0.7 * len(candidate)))


def _select_state_dict(checkpoint: Dict, prefer_ema: bool) -> Tuple[Dict, str]:
    if prefer_ema and _looks_like_state_dict(checkpoint.get("ema_G")):
        return checkpoint["ema_G"], "ema_G"
    if _looks_like_state_dict(checkpoint.get("G")):
        return checkpoint["G"], "G"
    if _looks_like_state_dict(checkpoint.get("state_dict")):
        return checkpoint["state_dict"], "state_dict"
    if _looks_like_state_dict(checkpoint):
        return checkpoint, "root"
    raise RuntimeError("Could not find generator weights in checkpoint.")


def _latest_checkpoint_path(run_dir: Path) -> Path:
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Missing checkpoints directory: {ckpt_dir}")
    candidates = sorted(ckpt_dir.glob("ckpt_e*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No ckpt_e*.pt checkpoint found in: {ckpt_dir}")
    return candidates[-1]


def _resolve_eval_split_name(cfg: Dict, eval_split_key: str) -> str:
    split_key = str(eval_split_key or "").strip().lower()
    if split_key not in {"train", "val", "test"}:
        raise ValueError(
            f"Unsupported eval split key: {eval_split_key!r}. Expected one of: train, val, test."
        )
    data_cfg = cfg.get("data", {}) or {}
    split_name = str(data_cfg.get(f"split_{split_key}", "") or "").strip()
    if not split_name:
        raise RuntimeError(f"data.split_{split_key} is empty; cannot build {split_key} loader.")
    return split_name


def _build_eval_loader(cfg: Dict, num_workers: int, eval_split_key: str) -> Tuple[WindowDataset, DataLoader, str]:
    split_key = str(eval_split_key or "").strip().lower()
    split_name = _resolve_eval_split_name(cfg, split_key)
    te_neighbor_mode, te_bad_neighbor_prob = _resolve_paired_neighbor_cfg(cfg, split_key)
    ds = WindowDataset(
        cfg["data"]["root"],
        split_name,
        cfg["data"]["win"],
        cfg["data"]["height"],
        cfg["data"]["width"],
        cfg.get("degrade", {}) or {},
        cfg["data"].get("synth_identity_prob", 0.0),
        augment_cfg=_build_aug_cfg(cfg),
        register_pairs=cfg.get("data", {}).get("register_pairs", False),
        paired_neighbor_mode=te_neighbor_mode,
        paired_bad_neighbor_prob=te_bad_neighbor_prob,
    )
    if cfg.get("data", {}).get("paired_only", False) and hasattr(ds, "samples"):
        ds.samples = [s for s in ds.samples if s.get("mode") == "paired"]
    if len(ds) == 0:
        raise RuntimeError(f"{split_key} dataset resolved to zero samples after filtering.")
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(num_workers))
    return ds, loader, split_name


def _build_generator(cfg: Dict, device: torch.device):
    model_type = str(cfg.get("model", {}).get("type", "default")).strip().lower()
    model_in_ch = _resolve_model_input_channels(cfg)
    if model_type == "physics_gain":
        model = PhysicsGainGenerator(in_ch=model_in_ch, base=32).to(device)
    elif model_type == "geogain":
        model = GeoGainNet(
            in_ch=model_in_ch,
            win=cfg["model"].get("win", cfg.get("data", {}).get("win", 5)),
            base_ch=cfg["model"].get("base_ch", 24),
            width_mult=float(cfg["model"].get("width_mult", 1.0)),
            gain_min=float(cfg.get("train", {}).get("gain_min", 0.6)),
            gain_max=float(cfg.get("train", {}).get("gain_max", 1.6)),
            tgc_geometry=_resolve_tgc_geometry(cfg),
            strict_gain_path=bool(cfg.get("train", {}).get("strict_gain_path", True)),
            profile_bins=int(cfg.get("train", {}).get("gain_profile_bins", 8)),
            residual_downsample=int(cfg.get("train", {}).get("gain_residual_downsample", 8)),
            log_gain_min=float(cfg.get("train", {}).get("gain_log_min", -0.6)),
            log_gain_max=float(cfg.get("train", {}).get("gain_log_max", 0.6)),
            residual_log_gain_max=float(cfg.get("train", {}).get("gain_residual_log_max", 0.20)),
            non_strict_refine=bool(cfg.get("train", {}).get("gain_non_strict_refine", False)),
            refine_scale=float(cfg.get("train", {}).get("gain_refine_scale", 0.02)),
            curved_mask_quantile=float(cfg.get("train", {}).get("curved_mask_quantile", 0.08)),
            curved_mask_smooth_kernel=int(cfg.get("train", {}).get("curved_mask_smooth_kernel", 7)),
            curved_mask_min_threshold=float(cfg.get("train", {}).get("curved_mask_min_threshold", 1.0 / 255.0)),
            curved_mask_dilate_kernel=int(cfg.get("train", {}).get("curved_mask_dilate_kernel", 5)),
            curved_mask_erode_kernel=int(cfg.get("train", {}).get("curved_mask_erode_kernel", 3)),
        ).to(device)
    elif model_type == "pix2pix":
        if Pix2PixGenerator is None:
            raise RuntimeError("pix2pix checkpoint requested, but models/pix2pix.py is unavailable.")
        pix_cfg = cfg.get("pix2pix", {})
        model = Pix2PixGenerator(
            in_ch=model_in_ch,
            out_ch=1,
            ngf=pix_cfg.get("ngf", 64),
            bilinear=pix_cfg.get("bilinear", True),
            predict_residual=pix_cfg.get("predict_residual", True),
            residual_scale=pix_cfg.get("residual_scale", 0.2),
        ).to(device)
    else:
        model = Generator(
            in_ch=model_in_ch,
            base=cfg["model"]["base_ch"],
            win=cfg["model"]["win"],
            heads=cfg["model"]["heads"],
            dim_attn=cfg["model"]["dim_attn"],
            use_skips=cfg["model"].get("use_skips", True),
            residual_scale=cfg.get("train", {}).get("residual_scale", 0.12),
            predict_gain=cfg.get("train", {}).get("predict_gain", False),
            gain_min=cfg.get("train", {}).get("gain_min", 0.6),
            gain_max=cfg.get("train", {}).get("gain_max", 1.6),
            blend_policy=cfg.get("train", {}).get("blend_policy", 0.15),
            enforce_vertical_illum=cfg["model"].get("enforce_vertical_illum", False),
            hf_preserve=cfg["train"].get("hf_preserve", 0.25),
            residual_clip=cfg["train"].get("residual_clip", 0.10),
            strict_gain_path=cfg.get("train", {}).get("strict_gain_path", True),
            gain_tgc_bias=_resolve_gain_tgc_bias(cfg),
            gain_profile_smooth_kernel=cfg.get("train", {}).get("gain_profile_smooth_kernel", 25),
            gain_map_smooth_kernel=cfg.get("train", {}).get("gain_map_smooth_kernel", 7),
        ).to(device)
    return model


def _split_seed_from_tag(split_tag: str) -> Optional[int]:
    m = re.search(r"_seed_(\d+)$", str(split_tag).strip())
    if not m:
        return None
    return int(m.group(1))


def _dataset_key_from_experiment_dir(experiment_dir: Path) -> str:
    txt = str(experiment_dir).replace("\\", "/").lower()
    if "echonet" in txt:
        return "echonet"
    if "real_multisplit_compare" in txt or "/real/" in txt or txt.endswith("/real"):
        return "real"
    parent = experiment_dir.parent.name.strip().lower()
    if parent.endswith("_multisplit_compare"):
        parent = parent[: -len("_multisplit_compare")]
    return parent or "dataset"


def _canonical_model_label(model_name: str) -> str:
    txt = str(model_name).strip()
    return MODEL_LABEL_ALIASES.get(txt.lower(), txt or "model")


def _display_dataset_name(dataset_key: str) -> str:
    dk = str(dataset_key).strip().lower()
    if dk == "real":
        return "Real"
    if dk == "echonet":
        return "EchoNet"
    return str(dataset_key).strip() or "Dataset"


def _discover_run_dirs(
    experiment_dir: Path,
    models_filter: Optional[Sequence[str]],
    split_filter: Optional[Sequence[str]],
) -> List[Path]:
    run_root = experiment_dir / "runs"
    if not run_root.is_dir():
        raise FileNotFoundError(f"Missing experiment runs directory: {run_root}")

    model_allow = {m.strip().lower() for m in (models_filter or []) if str(m).strip()}
    split_allow = {s.strip().lower() for s in (split_filter or []) if str(s).strip()}

    out: List[Path] = []
    for split_dir in sorted(run_root.glob("split_*")):
        if not split_dir.is_dir():
            continue
        split_tag = split_dir.name
        if split_allow and split_tag.lower() not in split_allow:
            continue
        for model_dir in sorted(split_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            if model_allow and model_name.lower() not in model_allow:
                continue
            if not (model_dir / "config_used.yaml").is_file():
                continue
            if not (model_dir / "checkpoints").is_dir():
                continue
            out.append(model_dir.resolve())
    return out


def _parse_key_value_overrides(raw_items: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in raw_items or []:
        txt = str(raw).strip()
        if not txt:
            continue
        if "=" not in txt:
            raise ValueError(f"Invalid --prep_override entry {txt!r}. Expected key=value.")
        key, value = txt.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Invalid --prep_override entry {txt!r}. Key is empty.")
        out[key] = value
    return out


def _choose_experiment_cfg_for_dataset(dataset_key: str, args) -> Optional[Path]:
    dk = str(dataset_key).strip().lower()
    if dk == "real":
        txt = str(args.real_experiment_cfg).strip()
    elif dk == "echonet":
        txt = str(args.echonet_experiment_cfg).strip()
    else:
        txt = str(args.experiment_cfg).strip()
    if not txt:
        return None
    return _resolve_existing_path(txt, run_dir=PROJECT_ROOT)


def _load_prep_spec(experiment_cfg: Path, args, dataset_key: str) -> Dict:
    cfg = _load_yaml(experiment_cfg)
    exp = cfg.get("experiment", {}) or {}
    prep = exp.get("prep", {}) or {}
    if not isinstance(prep, dict):
        raise ValueError("experiment.prep must be a mapping/dict")

    prep_kind = str(prep.get("kind", "")).strip().lower()
    if prep_kind not in PREP_KIND_TO_SCRIPT:
        supported = ", ".join(sorted(PREP_KIND_TO_SCRIPT.keys()))
        raise ValueError(
            f"Unsupported experiment.prep.kind={prep_kind!r} in {experiment_cfg}. Supported: {supported}"
        )

    prep_args = prep.get("args", {}) or {}
    if not isinstance(prep_args, dict):
        raise ValueError("experiment.prep.args must be a mapping/dict")

    split_ratio = float(args.split_ratio) if args.split_ratio is not None else float(exp.get("split_ratio", 0.8))
    test_ratio = float(args.test_ratio) if args.test_ratio is not None else float(exp.get("test_ratio", 0.1))

    pass_through = {}
    for k, v in prep_args.items():
        if _normalize_cli_key(k) in CONTROLLED_PREP_KEYS:
            continue
        pass_through[k] = v

    if prep_kind == "real_ffmpeg" and args.real_dataset_root:
        pass_through["dataset_root"] = str(Path(args.real_dataset_root).expanduser())
    if prep_kind == "echonet_curved_pairs" and args.echonet_video_dir:
        pass_through["video_dir"] = str(Path(args.echonet_video_dir).expanduser())

    override_map = _parse_key_value_overrides(args.prep_override)
    for key, value in override_map.items():
        pass_through[str(key)] = value

    return {
        "kind": prep_kind,
        "args": pass_through,
        "split_ratio": split_ratio,
        "test_ratio": test_ratio,
    }


def _prepare_split_dataset(
    split_data_root: Path,
    split_seed: int,
    prep_spec: Dict,
    dry_run: bool,
    force_clean_existing: bool = False,
) -> None:
    prep_kind = str(prep_spec.get("kind", "")).strip().lower()
    prep_script = PREP_KIND_TO_SCRIPT.get(prep_kind)
    if prep_script is None:
        raise ValueError(f"Unsupported prep kind: {prep_kind!r}")
    if not prep_script.is_file():
        raise FileNotFoundError(f"Missing preparation script: {prep_script}")

    split_ratio = float(prep_spec.get("split_ratio", 0.8))
    test_ratio = float(prep_spec.get("test_ratio", 0.1))
    pass_through = dict(prep_spec.get("args", {}) or {})

    cmd = [sys.executable, str(prep_script)]
    cmd.extend(_mapping_to_cli_args(pass_through))
    cmd.extend(
        [
            "--out_dir",
            str(split_data_root),
            "--split_ratio",
            str(split_ratio),
            "--seed",
            str(int(split_seed)),
        ]
    )
    if test_ratio > 0.0:
        cmd.extend(["--generate_test_split", "--test_ratio", str(test_ratio)])

    if force_clean_existing:
        print("[PREP] Rebuilding split data (existing data was incomplete):")
    else:
        print("[PREP] Split data missing, preparing:")
    print(" ", " ".join(cmd))
    if dry_run:
        return

    split_data_root.parent.mkdir(parents=True, exist_ok=True)
    if force_clean_existing and split_data_root.exists():
        shutil.rmtree(split_data_root)
        if split_data_root.exists():
            raise RuntimeError(f"Failed to fully remove existing split data: {split_data_root}")
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Split preparation failed with return code {proc.returncode}: {split_data_root}")


def _count_windows_for_split(split_root: Path) -> int:
    if not split_root.is_dir():
        return 0
    return len(list(split_root.rglob("seq_*")))


def _split_data_ready(data_root: Path, split_name: str) -> Tuple[bool, int]:
    split_root = data_root / "windows" / str(split_name)
    count = _count_windows_for_split(split_root)
    return (count > 0), count


def _prune_to_eval_only(data_root: Path, keep_split: str, dry_run: bool) -> List[Path]:
    keep = str(keep_split or "").strip()
    known_splits = ("train", "val", "test")
    remove_targets: List[Path] = []
    for split_name in known_splits:
        if split_name == keep:
            continue
        remove_targets.append(data_root / "frames" / split_name)
        remove_targets.append(data_root / "windows" / split_name)
        remove_targets.append(data_root / "meta" / split_name)
    removed: List[Path] = []
    for target in remove_targets:
        if target.exists():
            if dry_run:
                print(f"[PRUNE][DRY-RUN] would remove: {target}")
            else:
                shutil.rmtree(target)
                if target.exists():
                    raise RuntimeError(f"Failed to fully remove split directory: {target}")
                print(f"[PRUNE] removed: {target}")
            removed.append(target)
    return removed


def _delete_split_data_root(data_root: Path, dry_run: bool) -> bool:
    target = Path(data_root).expanduser().resolve()
    if not target.exists():
        return False
    if dry_run:
        print(f"[CLEANUP][DRY-RUN] would remove recreated split data root: {target}")
        return True
    shutil.rmtree(target)
    if target.exists():
        raise RuntimeError(f"Failed to fully remove recreated split data root: {target}")
    print(f"[CLEANUP] removed recreated split data root: {target}")
    return True


def _ensure_data_root_for_run(
    run_dir: Path,
    cfg: Dict,
    args,
    eval_split_key: str,
    prune_eval_only: bool,
    prep_spec: Optional[Dict],
    prepared_data_roots: set,
    pruned_data_roots: set,
    recreated_data_roots: set,
) -> Tuple[Path, bool, str]:
    data_root_raw = str(cfg.get("data", {}).get("root", "")).strip()
    if not data_root_raw:
        raise RuntimeError(f"Missing cfg.data.root in {run_dir / 'config_used.yaml'}")
    data_root = _resolve_existing_path(data_root_raw, run_dir=run_dir)

    eval_split_name = _resolve_eval_split_name(cfg, str(eval_split_key))
    ready = False
    ready_count = 0
    if data_root.is_dir():
        ready, ready_count = _split_data_ready(data_root, split_name=eval_split_name)

    key = str(data_root.resolve()).lower()
    recreated_here = False
    if data_root.is_dir() and ready:
        if bool(prune_eval_only) and key not in pruned_data_roots:
            _prune_to_eval_only(
                data_root=data_root,
                keep_split=eval_split_name,
                dry_run=bool(args.dry_run),
            )
            pruned_data_roots.add(key)
        return data_root, recreated_here, eval_split_name

    if not args.recreate_missing_splits:
        if data_root.is_dir():
            raise RuntimeError(
                f"Split data exists but is incomplete for run {run_dir}:\n"
                f"  data root: {data_root}\n"
                f"  expected non-empty windows/{eval_split_name}, found seq_count={ready_count}\n"
                "Run again with --recreate_missing_splits to rebuild this split."
            )
        raise FileNotFoundError(
            f"Missing data root for run {run_dir}:\n"
            f"  resolved data root: {data_root}\n"
            "Run again with --recreate_missing_splits and supply dataset overrides if needed."
        )

    if prep_spec is None:
        raise RuntimeError(
            "Need prep configuration to recreate missing splits, but no experiment config was provided."
        )

    split_tag = run_dir.parent.name
    split_seed = _split_seed_from_tag(split_tag)
    if split_seed is None:
        raise RuntimeError(f"Could not parse split seed from tag: {split_tag}")

    force_clean_existing = bool(data_root.is_dir())
    if key not in prepared_data_roots:
        _prepare_split_dataset(
            split_data_root=data_root,
            split_seed=split_seed,
            prep_spec=prep_spec,
            dry_run=bool(args.dry_run),
            force_clean_existing=force_clean_existing,
        )
        prepared_data_roots.add(key)
        recreated_data_roots.add(key)
        recreated_here = True

    if not args.dry_run:
        if not data_root.is_dir():
            raise FileNotFoundError(f"Prepared split path still missing: {data_root}")
        ready_after, count_after = _split_data_ready(data_root, split_name=eval_split_name)
        if not ready_after:
            raise RuntimeError(
                f"Prepared split data is still empty for windows/{eval_split_name}: {data_root} "
                f"(seq_count={count_after})"
            )

    if bool(prune_eval_only) and key not in pruned_data_roots:
        _prune_to_eval_only(
            data_root=data_root,
            keep_split=eval_split_name,
            dry_run=bool(args.dry_run),
        )
        pruned_data_roots.add(key)
    return data_root, recreated_here, eval_split_name


def _resolve_metric_column_from_row(metric_name: str, columns: Sequence[str]) -> Optional[str]:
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
    return None


def _read_metric_from_test_metrics_csv(metrics_csv: Path, metric_name: str) -> float:
    if not metrics_csv.is_file():
        return float("nan")
    try:
        df = pd.read_csv(metrics_csv)
    except Exception:
        return float("nan")
    if df.empty:
        return float("nan")
    row = df.iloc[0].to_dict()
    resolved_col = _resolve_metric_column_from_row(metric_name, list(row.keys()))
    if resolved_col is None:
        return float("nan")
    value = pd.to_numeric(row.get(resolved_col), errors="coerce")
    if pd.notna(value) and math.isfinite(float(value)):
        return float(value)
    return float("nan")


def _time_cpu_inference_only(
    cfg: Dict,
    loader: DataLoader,
    model,
    device: torch.device,
    eval_name: str,
    run_dir_label: str,
    model_label: str,
) -> Tuple[List[float], List[Dict]]:
    per_sample_ms: List[float] = []
    sample_rows: List[Dict] = []
    sample_index = 0
    eval_name_txt = str(eval_name).strip().lower() or "eval"
    model_type_txt = str(model_label).strip() or "model"
    run_dir_txt = str(run_dir_label).strip()

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"cpu:{eval_name_txt}", leave=False)):
            frames = batch["frames"].to(device)
            bad_center = batch["bad_center"].to(device)
            good_center = batch["good_center"].to(device)
            frames_in, _ = _build_generator_input(frames, bad_center, cfg)
            geo = _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, frames_in.shape[-2:])

            infer_t0 = time.perf_counter()
            _extract_pred_and_aux(_forward_generator_with_geometry(model, frames_in, geometry=geo))
            batch_ms = (time.perf_counter() - infer_t0) * 1000.0

            bs = max(1, int(frames_in.shape[0]))
            ms = float(batch_ms / float(bs))
            for _ in range(bs):
                per_sample_ms.append(ms)
                sample_rows.append(
                    {
                        "sample_index": int(sample_index),
                        "batch_index": int(batch_idx),
                        "batch_size": int(bs),
                        "inference_time_ms": float(ms),
                        "eval_name": eval_name_txt,
                        "model_type": model_type_txt,
                        "device": "cpu",
                        "run_dir": run_dir_txt,
                    }
                )
                sample_index += 1
    return per_sample_ms, sample_rows


def _run_cpu_benchmark_for_run(
    run_dir: Path,
    dataset_key: str,
    resolved_data_root: Path,
    eval_split_key: str,
    eval_split_name: str,
    args,
    out_root: Path,
) -> Dict:
    split_tag = run_dir.parent.name
    model_name = run_dir.name
    cfg_path = run_dir / "config_used.yaml"
    cfg = _load_yaml(cfg_path)
    cfg = deepcopy(cfg)
    cfg.setdefault("data", {})["root"] = str(resolved_data_root)
    cfg["device"] = "cpu"
    cfg.setdefault("train", {})["num_workers"] = int(args.num_workers)

    out_run_dir = out_root / str(dataset_key) / "runs" / split_tag / model_name
    out_eval_dir = out_run_dir / str(eval_split_key).strip().lower()
    metrics_csv_path = out_eval_dir / f"{eval_split_key}_metrics.csv"
    metrics_json_path = out_eval_dir / f"{eval_split_key}_metrics.json"
    inference_csv_path = out_eval_dir / f"inference_times_{str(eval_split_key).strip().lower()}.csv"

    if metrics_csv_path.is_file() and (not args.force) and (not args.dry_run):
        fps_existing = _read_metric_from_test_metrics_csv(metrics_csv_path, "InferenceFPS")
        ms_existing = _read_metric_from_test_metrics_csv(metrics_csv_path, "InferenceTimeMs")
        return {
            "dataset": str(dataset_key),
            "split_tag": str(split_tag),
            "model": str(model_name),
            "eval_split": str(eval_split_key),
            "eval_split_name": str(eval_split_name),
            "gpu_run_dir": str(run_dir.resolve()),
            "cpu_run_dir": str(out_run_dir.resolve()),
            "cpu_metrics_csv": str(metrics_csv_path.resolve()),
            "cpu_metrics_json": str(metrics_json_path.resolve()) if metrics_json_path.is_file() else "",
            "cpu_inference_csv": str(inference_csv_path.resolve()) if inference_csv_path.is_file() else "",
            "cpu_inference_fps": float(fps_existing) if math.isfinite(float(fps_existing)) else float("nan"),
            "cpu_inference_time_ms": float(ms_existing) if math.isfinite(float(ms_existing)) else float("nan"),
            "num_timed_samples": int(0),
            "data_root": str(resolved_data_root.resolve()),
            "skipped_existing": True,
        }

    ckpt_path = Path(args.checkpoint).expanduser() if args.checkpoint else _latest_checkpoint_path(run_dir)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint format (expected dict): {ckpt_path}")

    prefer_ema = bool(args.prefer_ema)
    if not args.prefer_ema:
        prefer_ema = bool(cfg.get("train", {}).get("use_ema", True))
    state_dict, source = _select_state_dict(checkpoint, prefer_ema=prefer_ema)

    device = torch.device("cpu")
    model = _build_generator(cfg, device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    model.eval()

    if args.dry_run:
        print("[DRY-RUN] CPU benchmark plan")
        print(f"  run:        {run_dir}")
        print(f"  split/model:{split_tag}/{model_name}")
        print(f"  eval split: {eval_split_key} (data split name: {eval_split_name})")
        print(f"  data.root:  {resolved_data_root} (exists={resolved_data_root.is_dir()})")
        print(f"  checkpoint: {ckpt_path} (weights={source})")
        return {
            "dataset": str(dataset_key),
            "split_tag": str(split_tag),
            "model": str(model_name),
            "eval_split": str(eval_split_key),
            "eval_split_name": str(eval_split_name),
            "gpu_run_dir": str(run_dir.resolve()),
            "cpu_run_dir": str(out_run_dir.resolve()),
            "cpu_metrics_csv": str(metrics_csv_path.resolve()),
            "cpu_metrics_json": str(metrics_json_path.resolve()),
            "cpu_inference_csv": str(inference_csv_path.resolve()),
            "cpu_inference_fps": float("nan"),
            "cpu_inference_time_ms": float("nan"),
            "num_timed_samples": int(0),
            "data_root": str(resolved_data_root.resolve()),
            "skipped_existing": False,
        }

    _, loader, _ = _build_eval_loader(cfg, num_workers=int(args.num_workers), eval_split_key=eval_split_key)
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    per_sample_ms, sample_rows = _time_cpu_inference_only(
        cfg=cfg,
        loader=loader,
        model=model,
        device=device,
        eval_name=eval_split_key,
        run_dir_label=str(run_dir.resolve()),
        model_label=model_name,
    )
    if not per_sample_ms:
        raise RuntimeError(f"No timed samples were produced for run: {run_dir}")

    per_sample_arr = np.asarray(per_sample_ms, dtype=np.float64)
    per_sample_arr = per_sample_arr[np.isfinite(per_sample_arr)]
    if per_sample_arr.size == 0:
        raise RuntimeError(f"No finite timing samples were produced for run: {run_dir}")

    mean_ms = float(np.mean(per_sample_arr))
    mean_fps = float(1000.0 / max(mean_ms, 1e-9))
    metrics = {
        "InferenceTimeMs": float(mean_ms),
        "InferenceFPS": float(mean_fps),
        "NumTimedSamples": int(per_sample_arr.size),
    }
    metrics_json, metrics_csv = _write_scalar_metrics(str(out_eval_dir), f"{eval_split_key}_metrics", metrics)
    inference_csv = _write_inference_time_samples(str(out_eval_dir), eval_split_key, sample_rows)

    print(f"[CPU FPS] {dataset_key}/{split_tag}/{model_name}")
    print(f"  checkpoint: {ckpt_path} (weights={source})")
    print(f"  data.root:  {resolved_data_root}")
    print(f"  samples:    {int(per_sample_arr.size)}")
    print(f"  mean ms:    {mean_ms:.4f}")
    print(f"  mean fps:   {mean_fps:.4f}")
    print("  outputs:")
    print(f"    {metrics_csv}")
    if inference_csv:
        print(f"    {inference_csv}")
    if getattr(incompatible, "missing_keys", None):
        print(f"  [WARN] missing keys: {len(incompatible.missing_keys)}")
    if getattr(incompatible, "unexpected_keys", None):
        print(f"  [WARN] unexpected keys: {len(incompatible.unexpected_keys)}")

    return {
        "dataset": str(dataset_key),
        "split_tag": str(split_tag),
        "model": str(model_name),
        "eval_split": str(eval_split_key),
        "eval_split_name": str(eval_split_name),
        "gpu_run_dir": str(run_dir.resolve()),
        "cpu_run_dir": str(out_run_dir.resolve()),
        "cpu_metrics_csv": str(Path(metrics_csv).resolve()),
        "cpu_metrics_json": str(Path(metrics_json).resolve()),
        "cpu_inference_csv": str(Path(inference_csv).resolve()) if inference_csv else "",
        "cpu_inference_fps": float(mean_fps),
        "cpu_inference_time_ms": float(mean_ms),
        "num_timed_samples": int(per_sample_arr.size),
        "data_root": str(resolved_data_root.resolve()),
        "skipped_existing": False,
    }


def _sanitize_name(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))
    clean = clean.strip("._")
    return clean or "sample"


def _sample_folder_name(ds: WindowDataset, sample_index: int) -> str:
    base = f"{int(sample_index):05d}"
    sample_meta = None
    if hasattr(ds, "samples"):
        try:
            if 0 <= int(sample_index) < len(ds.samples):
                sample_meta = ds.samples[int(sample_index)]
        except Exception:
            sample_meta = None
    if not isinstance(sample_meta, dict):
        return base

    mode = _sanitize_name(str(sample_meta.get("mode", "sample")))
    ref_path = str(sample_meta.get("good") or sample_meta.get("bad") or "").strip()
    if not ref_path:
        return f"{base}_{mode}"

    ref = Path(ref_path)
    ref_txt = _sanitize_name(f"{ref.parent.name}_{ref.name}")
    return f"{base}_{mode}_{ref_txt}"


def _tensor_to_gray_numpy(x: torch.Tensor) -> np.ndarray:
    t = x.detach().float().cpu()
    while t.dim() > 2:
        t = t[0]
    arr = t.numpy()
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _write_gray_png(path: Path, img01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img_u8 = np.clip(np.round(np.asarray(img01, dtype=np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)
    ok = cv2.imwrite(str(path), img_u8)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _stable_int_seed(text: str) -> int:
    s = str(text or "")
    v = 2166136261
    for ch in s.encode("utf-8", errors="ignore"):
        v = (v ^ int(ch)) * 16777619
        v &= 0xFFFFFFFF
    return int(v)


def _choose_qualitative_indices(
    ds: WindowDataset,
    num_samples: int,
    rng: random.Random,
    paired_only: bool,
) -> List[int]:
    max_samples = max(0, int(num_samples))
    if max_samples <= 0:
        return []
    total = int(len(ds))
    if total <= 0:
        return []

    candidate_indices: Sequence[int] = range(total)
    if bool(paired_only) and hasattr(ds, "samples"):
        try:
            paired_idx = [
                i
                for i, s in enumerate(ds.samples)
                if isinstance(s, dict) and str(s.get("mode", "")).strip().lower() == "paired"
            ]
            if paired_idx:
                candidate_indices = paired_idx
        except Exception:
            candidate_indices = range(total)

    n_candidates = len(candidate_indices) if not isinstance(candidate_indices, range) else int(total)
    if n_candidates <= 0:
        return []

    k = min(max_samples, n_candidates)
    if isinstance(candidate_indices, range):
        if k >= n_candidates:
            return list(candidate_indices)
        return sorted(int(i) for i in rng.sample(candidate_indices, k=k))

    candidate_list = [int(i) for i in candidate_indices]
    if k >= len(candidate_list):
        return sorted(candidate_list)
    return sorted(int(i) for i in rng.sample(candidate_list, k=k))


def _load_cpu_model_for_run(run_dir: Path, resolved_data_root: Path, args):
    cfg = _load_yaml(run_dir / "config_used.yaml")
    cfg = deepcopy(cfg)
    cfg.setdefault("data", {})["root"] = str(resolved_data_root)
    cfg["device"] = "cpu"
    cfg.setdefault("train", {})["num_workers"] = int(args.num_workers)

    ckpt_path = Path(args.checkpoint).expanduser() if args.checkpoint else _latest_checkpoint_path(run_dir)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint format (expected dict): {ckpt_path}")

    prefer_ema = bool(args.prefer_ema)
    if not args.prefer_ema:
        prefer_ema = bool(cfg.get("train", {}).get("use_ema", True))
    state_dict, source = _select_state_dict(checkpoint, prefer_ema=prefer_ema)

    device = torch.device("cpu")
    model = _build_generator(cfg, device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    model.eval()
    return cfg, model, device, ckpt_path, source, incompatible


def _infer_gain_map_vis(cfg: Dict, model, device: torch.device, batch: Dict) -> Optional[np.ndarray]:
    frames = batch["frames"].to(device)
    bad_center = batch["bad_center"].to(device)
    good_center = batch["good_center"].to(device)
    frames_in, _ = _build_generator_input(frames, bad_center, cfg)
    geo = _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, frames_in.shape[-2:])
    _, aux = _extract_pred_and_aux(_forward_generator_with_geometry(model, frames_in, geometry=geo))
    if not isinstance(aux, dict):
        return None
    gain_map = aux.get("gain", None)
    if not torch.is_tensor(gain_map):
        return None
    gain_map = _prepare_gain_map(cfg, gain_map, bad_center.shape[-2:])
    gain_vis = _normalize_gain_for_vis(cfg, gain_map)
    return _tensor_to_gray_numpy(gain_vis)


def _infer_reference_gain_map_vis(cfg: Dict, batch: Dict) -> Optional[np.ndarray]:
    gt_gain = batch.get("degrade_gt_gain", None)
    if not torch.is_tensor(gt_gain):
        return None
    gain_ref = _gt_gain_to_correction_target(cfg, gt_gain)
    gain_vis = _normalize_gain_for_vis(cfg, gain_ref)
    return _tensor_to_gray_numpy(gain_vis)


def _export_cpu_gain_map_samples_for_split(
    dataset_key: str,
    split_tag: str,
    split_run_dirs: Sequence[Path],
    resolved_data_root: Path,
    args,
    out_root: Path,
) -> List[Dict]:
    if not bool(args.export_qualitative_gain_maps):
        return []

    model_pair = [str(m).strip() for m in (args.qualitative_models or []) if str(m).strip()]
    if len(model_pair) != 2:
        raise ValueError("--qualitative_models must contain exactly two model names.")
    model_a_name, model_b_name = model_pair[0], model_pair[1]
    model_a_key = model_a_name.lower()
    model_b_key = model_b_name.lower()
    run_lookup = {str(p.name).strip().lower(): p for p in split_run_dirs or []}
    run_a = run_lookup.get(model_a_key)
    run_b = run_lookup.get(model_b_key)
    if run_a is None or run_b is None:
        missing = [name for name, run in ((model_a_name, run_a), (model_b_name, run_b)) if run is None]
        warnings.warn(
            f"Skipping qualitative export for {dataset_key}/{split_tag}: missing run(s) for {missing}",
            RuntimeWarning,
        )
        return []

    split_keys = [str(s).strip().lower() for s in (args.qualitative_splits or []) if str(s).strip()]
    split_keys = [s for s in split_keys if s in {"train", "val", "test"}]
    if not split_keys:
        warnings.warn(
            f"Skipping qualitative export for {dataset_key}/{split_tag}: no valid qualitative splits.",
            RuntimeWarning,
        )
        return []

    qual_root_txt = str(args.qualitative_out_dir or "").strip()
    if qual_root_txt:
        qual_root = Path(qual_root_txt).expanduser().resolve()
    else:
        qual_root = (out_root / "qualitative_gain_maps").resolve()

    if args.dry_run:
        print("[DRY-RUN] qualitative export plan")
        print(f"  dataset/split: {dataset_key}/{split_tag}")
        print(f"  models:        {model_a_name}, {model_b_name}")
        print(f"  splits:        {' '.join(split_keys)}")
        print(f"  out root:      {qual_root}")
        print(f"  per split max: {int(args.qualitative_samples_per_split)}")
        return []

    cfg_a, model_a, device, ckpt_a, src_a, _ = _load_cpu_model_for_run(
        run_dir=run_a,
        resolved_data_root=resolved_data_root,
        args=args,
    )
    cfg_b, model_b, _, ckpt_b, src_b, _ = _load_cpu_model_for_run(
        run_dir=run_b,
        resolved_data_root=resolved_data_root,
        args=args,
    )
    print(f"[QUAL] {dataset_key}/{split_tag}")
    print(f"  model {model_a_name}: {ckpt_a} (weights={src_a})")
    print(f"  model {model_b_name}: {ckpt_b} (weights={src_b})")

    rows: List[Dict] = []
    with torch.no_grad():
        for split_key in split_keys:
            try:
                ds, loader, split_name = _build_eval_loader(cfg_a, num_workers=0, eval_split_key=split_key)
            except Exception as exc:
                warnings.warn(
                    f"Skipping qualitative split {dataset_key}/{split_tag}/{split_key}: {exc}",
                    RuntimeWarning,
                )
                continue

            seed_txt = f"{args.qualitative_seed}|{dataset_key}|{split_tag}|{split_key}"
            split_seed = int(args.qualitative_seed) ^ _stable_int_seed(seed_txt)
            rng = random.Random(split_seed)
            sample_indices = _choose_qualitative_indices(
                ds=ds,
                num_samples=int(args.qualitative_samples_per_split),
                rng=rng,
                paired_only=bool(args.qualitative_paired_only),
            )
            if not sample_indices:
                warnings.warn(
                    f"No qualitative samples selected for {dataset_key}/{split_tag}/{split_key}.",
                    RuntimeWarning,
                )
                continue
            sample_index_set = set(int(i) for i in sample_indices)
            max_needed_idx = max(sample_index_set)
            exported_count = 0
            for sample_idx, batch in enumerate(
                tqdm(loader, desc=f"qual:{dataset_key}:{split_tag}:{split_key}", leave=False)
            ):
                if sample_idx not in sample_index_set:
                    if sample_idx > max_needed_idx and exported_count >= len(sample_index_set):
                        break
                    continue

                bad_img = _tensor_to_gray_numpy(batch["bad_center"])
                good_img = _tensor_to_gray_numpy(batch["good_center"])
                gain_a_img = _infer_gain_map_vis(cfg=cfg_a, model=model_a, device=device, batch=batch)
                gain_b_img = _infer_gain_map_vis(cfg=cfg_b, model=model_b, device=device, batch=batch)
                gain_ref_img = _infer_reference_gain_map_vis(cfg=cfg_a, batch=batch)

                has_gain_a = gain_a_img is not None
                has_gain_b = gain_b_img is not None
                has_gain_ref = gain_ref_img is not None
                if gain_a_img is None:
                    gain_a_img = np.zeros_like(bad_img, dtype=np.float32)
                if gain_b_img is None:
                    gain_b_img = np.zeros_like(bad_img, dtype=np.float32)
                if gain_ref_img is None:
                    gain_ref_img = np.zeros_like(bad_img, dtype=np.float32)

                sample_key = _sample_folder_name(ds, sample_idx)
                sample_dir = qual_root / str(dataset_key) / str(split_tag) / str(split_key) / sample_key
                bad_png = sample_dir / "bad_input.png"
                gain_a_png = sample_dir / "gain_map_retinexnet_default.png"
                gain_b_png = sample_dir / "gain_map_geogainnet.png"
                gain_ref_png = sample_dir / "gain_map_reference_gt.png"
                good_png = sample_dir / "good_reference.png"

                _write_gray_png(bad_png, bad_img)
                _write_gray_png(gain_a_png, gain_a_img)
                _write_gray_png(gain_b_png, gain_b_img)
                _write_gray_png(gain_ref_png, gain_ref_img)
                _write_gray_png(good_png, good_img)

                rows.append(
                    {
                        "dataset": str(dataset_key),
                        "split_tag": str(split_tag),
                        "eval_split": str(split_key),
                        "eval_split_name": str(split_name),
                        "sample_index": int(sample_idx),
                        "sample_key": str(sample_key),
                        "model_a": str(model_a_name),
                        "model_b": str(model_b_name),
                        "model_a_has_gain": bool(has_gain_a),
                        "model_b_has_gain": bool(has_gain_b),
                        "gt_gain_available": bool(has_gain_ref),
                        "data_root": str(Path(resolved_data_root).resolve()),
                        "run_dir_model_a": str(run_a.resolve()),
                        "run_dir_model_b": str(run_b.resolve()),
                        "output_dir": str(sample_dir.resolve()),
                        "bad_input_png": str(bad_png.resolve()),
                        "gain_map_model_a_png": str(gain_a_png.resolve()),
                        "gain_map_model_b_png": str(gain_b_png.resolve()),
                        "gain_map_reference_gt_png": str(gain_ref_png.resolve()),
                        "good_reference_png": str(good_png.resolve()),
                    }
                )
                exported_count += 1
                if exported_count >= len(sample_index_set):
                    break
            print(
                f"  [QUAL] split={split_key} data_split={split_name} "
                f"selected={len(sample_indices)} exported={exported_count}"
            )
    return rows


def _attach_gpu_metrics(summary_df: pd.DataFrame, eval_split_key: str) -> pd.DataFrame:
    if summary_df is None or summary_df.empty:
        return pd.DataFrame() if summary_df is None else summary_df.copy()

    out = summary_df.copy()
    eval_key = str(eval_split_key).strip().lower()
    gpu_metrics_csv = []
    gpu_fps = []
    gpu_ms = []
    for _, row in out.iterrows():
        gpu_run_dir = Path(str(row.get("gpu_run_dir", "")).strip())
        metrics_csv = gpu_run_dir / eval_key / f"{eval_key}_metrics.csv"
        gpu_metrics_csv.append(str(metrics_csv.resolve()))
        gpu_fps.append(_read_metric_from_test_metrics_csv(metrics_csv, "InferenceFPS"))
        gpu_ms.append(_read_metric_from_test_metrics_csv(metrics_csv, "InferenceTimeMs"))
    out["gpu_metrics_csv"] = gpu_metrics_csv
    out["gpu_inference_fps"] = pd.to_numeric(pd.Series(gpu_fps), errors="coerce")
    out["gpu_inference_time_ms"] = pd.to_numeric(pd.Series(gpu_ms), errors="coerce")
    # Fallback: if ms is missing but FPS is available, derive ms = 1000 / FPS.
    ms_vals = out["gpu_inference_time_ms"].to_numpy(dtype=np.float64, copy=True)
    fps_vals = out["gpu_inference_fps"].to_numpy(dtype=np.float64, copy=True)
    need_fill = (~np.isfinite(ms_vals)) & np.isfinite(fps_vals) & (fps_vals > 0.0)
    if np.any(need_fill):
        ms_vals[need_fill] = 1000.0 / fps_vals[need_fill]
        out["gpu_inference_time_ms"] = ms_vals
    return out


def _filter_complete_pairs(summary_df: pd.DataFrame, models_required: Sequence[str]) -> pd.DataFrame:
    if summary_df is None or summary_df.empty:
        return pd.DataFrame()
    req = [str(m).strip().lower() for m in (models_required or []) if str(m).strip()]
    if not req:
        return summary_df.copy().reset_index(drop=True)

    keep_keys = set()
    for (dataset, split_tag), g in summary_df.groupby(["dataset", "split_tag"], dropna=False):
        g2 = g.copy()
        g2["model_norm"] = g2["model"].astype(str).str.strip().str.lower()
        present = set(g2["model_norm"].tolist())
        if not set(req).issubset(present):
            continue
        sub = g2[g2["model_norm"].isin(set(req))].copy()
        cpu_ok = np.isfinite(pd.to_numeric(sub["cpu_inference_fps"], errors="coerce").to_numpy(dtype=np.float64))
        gpu_ok = np.isfinite(pd.to_numeric(sub["gpu_inference_fps"], errors="coerce").to_numpy(dtype=np.float64))
        if bool(np.all(cpu_ok)) and bool(np.all(gpu_ok)):
            keep_keys.add((str(dataset), str(split_tag)))

    if not keep_keys:
        return pd.DataFrame(columns=list(summary_df.columns))

    keep_mask = summary_df.apply(lambda r: (str(r.get("dataset")), str(r.get("split_tag"))) in keep_keys, axis=1)
    out = summary_df[keep_mask].copy().reset_index(drop=True)
    return out


def _build_long_plot_rows(summary_df: pd.DataFrame, value_key: str) -> pd.DataFrame:
    if summary_df is None or summary_df.empty:
        return pd.DataFrame(columns=["dataset", "split_tag", "model", "device", "value"])
    rows = []
    value_key_txt = str(value_key).strip()
    if not value_key_txt:
        raise ValueError("value_key must be non-empty.")
    for _, row in summary_df.iterrows():
        dataset = str(row.get("dataset", "")).strip()
        split_tag = str(row.get("split_tag", "")).strip()
        model = str(row.get("model", "")).strip()
        cpu_val = pd.to_numeric(row.get(f"cpu_{value_key_txt}"), errors="coerce")
        gpu_val = pd.to_numeric(row.get(f"gpu_{value_key_txt}"), errors="coerce")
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


def _fill_missing_time_from_fps(df: pd.DataFrame, fps_col: str, time_col: str) -> pd.DataFrame:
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


def _plot_grouped_fps(
    long_df: pd.DataFrame,
    devices: Sequence[str],
    out_path: Path,
    model_order: Sequence[str],
    dataset_order: Sequence[str] = ("real", "echonet"),
    title: str = "Cross-Run FPS",
    x_label: str = "Run-level InferenceFPS",
    value_col: str = "value",
    dpi: int = 300,
) -> Optional[Path]:
    if long_df is None or long_df.empty:
        warnings.warn("No rows available for FPS plot.", RuntimeWarning)
        return None

    devices = [str(d).strip().lower() for d in devices if str(d).strip()]
    if not devices:
        warnings.warn("No devices selected for FPS plot.", RuntimeWarning)
        return None

    plot_df = long_df.copy()
    plot_df["dataset"] = plot_df["dataset"].astype(str).str.strip().str.lower()
    plot_df["model"] = plot_df["model"].astype(str).str.strip().str.lower()
    plot_df["device"] = plot_df["device"].astype(str).str.strip().str.lower()
    plot_df[value_col] = pd.to_numeric(plot_df[value_col], errors="coerce")
    plot_df = plot_df[
        plot_df["device"].isin(set(devices))
        & np.isfinite(plot_df[value_col].to_numpy(dtype=np.float64))
    ].copy()
    if plot_df.empty:
        warnings.warn("No finite rows remain for FPS plot.", RuntimeWarning)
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
            label = f"{_canonical_model_label(model)} + {_display_dataset_name(ds)}"
            group_defs.append((label, ds, model))
    if not group_defs:
        # Fallback: whatever appears in data.
        for (ds, model), _ in plot_df.groupby(["dataset", "model"], dropna=False):
            label = f"{_canonical_model_label(model)} + {_display_dataset_name(ds)}"
            group_defs.append((label, ds, model))

    if not group_defs:
        warnings.warn("Unable to assemble FPS plot groups.", RuntimeWarning)
        return None

    device_colors = {
        "gpu": "#E45756",
        "cpu": "#4C78A8",
    }
    default_palette = plt.get_cmap("Set2")
    for idx, dev in enumerate(devices):
        device_colors.setdefault(dev, default_palette(idx % 8))

    n_groups = len(group_defs)
    y_base = np.arange(n_groups, dtype=np.float64)
    if len(devices) == 1:
        offsets = np.asarray([0.0], dtype=np.float64)
    else:
        offsets = np.linspace(-0.18, 0.18, num=len(devices), dtype=np.float64)
    box_width = 0.28 if len(devices) > 1 else 0.50

    rng = np.random.default_rng(2026)
    fig_h = max(4.6, 0.95 * n_groups + 1.6)
    fig_w = 12.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    all_vals = []
    for gi, (_, ds, model) in enumerate(group_defs):
        for di, dev in enumerate(devices):
            vals = pd.to_numeric(
                plot_df[
                    (plot_df["dataset"] == ds)
                    & (plot_df["model"] == model)
                    & (plot_df["device"] == dev)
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
        warnings.warn("No finite FPS values were plotted.", RuntimeWarning)
        return None
    x_min = float(np.min(all_vals))
    x_max = float(np.max(all_vals))
    pad = max(0.08 * (x_max - x_min + 1e-9), 0.05)
    x_left = 0.0
    x_right = x_max + pad
    if not math.isfinite(x_right) or x_right <= x_left:
        x_right = x_left + 1.0

    ax.set_yticks(y_base)
    ax.set_yticklabels([g[0] for g in group_defs])
    ax.invert_yaxis()
    ax.set_xlim(x_left, x_right)
    ax.set_xlabel(str(x_label))
    ax.set_ylabel("Model + Dataset")
    ax.set_title(title)
    ax.axvline(0.0, color="#444444", linewidth=1.0, linestyle="--", zorder=1)
    ax.grid(True, axis="x", alpha=0.26)
    ax.grid(True, axis="y", alpha=0.28, linewidth=0.8, color="#D3D3D3")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = []
    for dev in devices:
        color = device_colors.get(dev, "#4C78A8")
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="None",
                markersize=8,
                markerfacecolor=color,
                markeredgecolor=color,
                alpha=0.65,
                label=dev.upper(),
            )
        )
    if legend_handles:
        ax.legend(handles=legend_handles, loc="best", frameon=True)

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def _compose_side_by_side(left_png: Path, right_png: Path, out_path: Path, dpi: int = 260) -> Optional[Path]:
    left = Path(left_png).expanduser().resolve()
    right = Path(right_png).expanduser().resolve()
    if not left.is_file():
        warnings.warn(f"Missing left image for side-by-side compose: {left}", RuntimeWarning)
        return None
    if not right.is_file():
        warnings.warn(f"Missing right image for side-by-side compose: {right}", RuntimeWarning)
        return None

    left_img = plt.imread(left)
    right_img = plt.imread(right)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8))
    axes = np.asarray(axes).ravel().tolist()
    axes[0].imshow(left_img)
    axes[0].axis("off")
    axes[0].set_title("GPU FPS (existing)")
    axes[1].imshow(right_img)
    axes[1].axis("off")
    axes[1].set_title("CPU FPS (new)")
    fig.tight_layout()

    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)
    return out_path


def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Benchmark CPU-only FPS for multisplit runs, with optional split "
            "recreation/cleanup and GPU-vs-CPU plotting."
        )
    )
    ap.add_argument(
        "--experiment_dirs",
        nargs="+",
        default=list(DEFAULT_EXPERIMENT_DIRS),
        help=(
            "Experiment roots containing /runs/split_*/<model>. "
            f"Default: {' '.join(DEFAULT_EXPERIMENT_DIRS)}"
        ),
    )
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=(
            "Optional dataset keys to include (for example: echonet, real). "
            "When unset, all datasets discovered from --experiment_dirs are included."
        ),
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Model names to benchmark under each split folder (default: default geogain).",
    )
    ap.add_argument(
        "--split_tags",
        nargs="+",
        default=None,
        help="Optional split tags to include (for example: split_11_seed_1347).",
    )
    ap.add_argument(
        "--eval_split",
        choices=["train", "val", "test"],
        default=DEFAULT_EVAL_SPLIT,
        help="Eval split used for CPU timing (default: test).",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=DEFAULT_CPU_OUT_DIR,
        help=f"Output root for CPU benchmark artifacts (default: {DEFAULT_CPU_OUT_DIR}).",
    )
    ap.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers for CPU benchmark (default: 0).",
    )
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional explicit checkpoint path to use for every run.",
    )
    ap.add_argument(
        "--prefer_ema",
        action="store_true",
        help="Force preference for EMA weights when present.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-run CPU benchmark even when output test_metrics.csv already exists.",
    )
    ap.add_argument(
        "--recreate_missing_splits",
        action="store_true",
        help="Recreate missing split datasets before CPU timing.",
    )
    ap.add_argument(
        "--prune_to_eval_only",
        action="store_true",
        help="Prune non-selected split folders (train/val) to reduce temporary disk usage.",
    )
    ap.add_argument(
        "--delete_split_after_benchmark",
        action="store_true",
        help="Delete recreated split data roots after each split tag is benchmarked.",
    )
    ap.add_argument(
        "--real_experiment_cfg",
        type=str,
        default="config/experiment_real_multisplit.yaml",
        help="Experiment config used to recreate missing REAL splits.",
    )
    ap.add_argument(
        "--echonet_experiment_cfg",
        type=str,
        default="config/experiment_echonet_multisplit.yaml",
        help="Experiment config used to recreate missing ECHONET splits.",
    )
    ap.add_argument(
        "--experiment_cfg",
        type=str,
        default="",
        help="Fallback experiment config for non-real/non-echonet experiment folders.",
    )
    ap.add_argument(
        "--real_dataset_root",
        type=str,
        default=None,
        help="Override prep arg dataset_root for real_ffmpeg recreation.",
    )
    ap.add_argument(
        "--echonet_video_dir",
        type=str,
        default=None,
        help="Override prep arg video_dir for echonet_curved_pairs recreation.",
    )
    ap.add_argument(
        "--split_ratio",
        type=float,
        default=None,
        help="Optional override for split_ratio used during recreation.",
    )
    ap.add_argument(
        "--test_ratio",
        type=float,
        default=None,
        help="Optional override for test_ratio used during recreation.",
    )
    ap.add_argument(
        "--prep_override",
        nargs="+",
        default=None,
        help="Optional extra prep overrides as key=value (applied after dataset overrides).",
    )
    ap.add_argument(
        "--plot_out_dir",
        type=str,
        default=DEFAULT_PLOT_OUT_DIR,
        help=f"Output directory for FPS figures (default: {DEFAULT_PLOT_OUT_DIR}).",
    )
    ap.add_argument(
        "--existing_gpu_plot",
        type=str,
        default=DEFAULT_GPU_PLOT_PATH,
        help=(
            "Existing GPU figure path used for optional side-by-side compose "
            f"(default: {DEFAULT_GPU_PLOT_PATH})."
        ),
    )
    ap.add_argument(
        "--skip_plots",
        action="store_true",
        help="Skip figure generation (still writes benchmark CSV summaries).",
    )
    ap.add_argument("--dpi", type=int, default=300, help="Figure DPI (default: 300).")
    ap.add_argument(
        "--export_qualitative_gain_maps",
        action="store_true",
        help=(
            "Export sampled qualitative folders with bad input, RetinexNet gain map, "
            "GeoGainNet gain map, and good reference."
        ),
    )
    ap.add_argument(
        "--qualitative_models",
        nargs=2,
        default=list(DEFAULT_QUALITATIVE_MODELS),
        help=(
            "Two model folder names to compare in qualitative gain map export "
            f"(default: {' '.join(DEFAULT_QUALITATIVE_MODELS)})."
        ),
    )
    ap.add_argument(
        "--qualitative_splits",
        nargs="+",
        choices=["train", "val", "test"],
        default=list(DEFAULT_QUALITATIVE_SPLITS),
        help=(
            "Evaluation splits to export qualitative samples from "
            f"(default: {' '.join(DEFAULT_QUALITATIVE_SPLITS)})."
        ),
    )
    ap.add_argument(
        "--qualitative_samples_per_split",
        type=int,
        default=24,
        help="Maximum number of qualitative samples per split and split-tag (default: 24).",
    )
    ap.add_argument(
        "--qualitative_seed",
        type=int,
        default=1337,
        help="Random seed for qualitative sample selection (default: 1337).",
    )
    ap.add_argument(
        "--qualitative_paired_only",
        action="store_true",
        help="When set, prefer paired samples for qualitative export when available.",
    )
    ap.add_argument(
        "--qualitative_out_dir",
        type=str,
        default="",
        help=(
            "Optional output root for qualitative exports. "
            "Default uses <out_dir>/qualitative_gain_maps."
        ),
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail fast on the first per-run failure instead of warning and continuing.",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Print planned actions without running inference or deleting data.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    dataset_filter = {str(d).strip().lower() for d in (args.datasets or []) if str(d).strip()}
    eval_split_key = str(args.eval_split).strip().lower()
    prune_eval_only = bool(args.prune_to_eval_only)
    qual_splits = [str(s).strip().lower() for s in (args.qualitative_splits or []) if str(s).strip()]
    qual_splits = [s for s in qual_splits if s in {"train", "val", "test"}]
    if bool(args.export_qualitative_gain_maps) and bool(prune_eval_only):
        requested_non_eval = [s for s in qual_splits if s != eval_split_key]
        if requested_non_eval:
            warnings.warn(
                "--prune_to_eval_only conflicts with qualitative export on non-eval splits; "
                "disabling prune_to_eval_only for this run.",
                RuntimeWarning,
            )
            prune_eval_only = False

    out_root = Path(args.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    prepared_data_roots: set = set()
    pruned_data_roots: set = set()
    recreated_data_roots: set = set()

    summaries: List[Dict] = []
    qualitative_rows: List[Dict] = []
    total_runs_discovered = 0

    for raw_experiment_dir in (args.experiment_dirs or []):
        experiment_dir = Path(raw_experiment_dir).expanduser().resolve()
        if not experiment_dir.is_dir():
            msg = f"Experiment directory not found: {experiment_dir}"
            if args.strict:
                raise FileNotFoundError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        dataset_key = _dataset_key_from_experiment_dir(experiment_dir)
        if dataset_filter and str(dataset_key).strip().lower() not in dataset_filter:
            print(
                "[EXPERIMENT] skipping dataset not in --datasets filter: "
                f"{dataset_key} ({experiment_dir})"
            )
            continue
        run_dirs = _discover_run_dirs(
            experiment_dir=experiment_dir,
            models_filter=args.models,
            split_filter=args.split_tags,
        )
        if not run_dirs:
            msg = f"No matching runs found under: {experiment_dir / 'runs'}"
            if args.strict:
                raise RuntimeError(msg)
            warnings.warn(msg, RuntimeWarning)
            continue

        total_runs_discovered += len(run_dirs)
        print(f"[EXPERIMENT] {dataset_key}: {experiment_dir}")
        print(f"  discovered runs: {len(run_dirs)}")

        prep_spec = None
        if args.recreate_missing_splits:
            exp_cfg_path = _choose_experiment_cfg_for_dataset(dataset_key, args=args)
            if exp_cfg_path is None:
                raise RuntimeError(
                    f"--recreate_missing_splits is enabled but no experiment config is set for dataset={dataset_key!r}."
                )
            if not exp_cfg_path.is_file():
                raise FileNotFoundError(f"Experiment config not found: {exp_cfg_path}")
            prep_spec = _load_prep_spec(exp_cfg_path, args=args, dataset_key=dataset_key)

        split_to_runs: Dict[str, List[Path]] = {}
        split_order: List[str] = []
        for run_dir in run_dirs:
            split_tag = run_dir.parent.name
            if split_tag not in split_to_runs:
                split_to_runs[split_tag] = []
                split_order.append(split_tag)
            split_to_runs[split_tag].append(run_dir)

        for split_tag in split_order:
            split_run_dirs = split_to_runs.get(split_tag, [])
            split_data_roots: set = set()
            split_export_data_root: Optional[Path] = None
            print(f"[SPLIT] {dataset_key}/{split_tag}: runs={len(split_run_dirs)}")
            for run_dir in split_run_dirs:
                try:
                    cfg_path = run_dir / "config_used.yaml"
                    cfg_base = _load_yaml(cfg_path)
                    cfg_base = deepcopy(cfg_base)

                    resolved_data_root, recreated_here, eval_split_name = _ensure_data_root_for_run(
                        run_dir=run_dir,
                        cfg=cfg_base,
                        args=args,
                        eval_split_key=eval_split_key,
                        prune_eval_only=prune_eval_only,
                        prep_spec=prep_spec,
                        prepared_data_roots=prepared_data_roots,
                        pruned_data_roots=pruned_data_roots,
                        recreated_data_roots=recreated_data_roots,
                    )
                    split_data_roots.add(str(resolved_data_root.resolve()).lower())
                    if split_export_data_root is None:
                        split_export_data_root = resolved_data_root
                    summary = _run_cpu_benchmark_for_run(
                        run_dir=run_dir,
                        dataset_key=dataset_key,
                        resolved_data_root=resolved_data_root,
                        eval_split_key=eval_split_key,
                        eval_split_name=eval_split_name,
                        args=args,
                        out_root=out_root,
                    )
                    summary["experiment_dir"] = str(experiment_dir)
                    summary["recreated_data_root"] = bool(recreated_here)
                    summaries.append(summary)
                except Exception as exc:
                    msg = f"CPU benchmark failed for run {run_dir}: {exc}"
                    if args.strict:
                        raise RuntimeError(msg) from exc
                    warnings.warn(msg, RuntimeWarning)
                    continue

            if bool(args.export_qualitative_gain_maps) and split_export_data_root is not None:
                try:
                    split_qual_rows = _export_cpu_gain_map_samples_for_split(
                        dataset_key=dataset_key,
                        split_tag=split_tag,
                        split_run_dirs=split_run_dirs,
                        resolved_data_root=split_export_data_root,
                        args=args,
                        out_root=out_root,
                    )
                    if split_qual_rows:
                        qualitative_rows.extend(split_qual_rows)
                except Exception as exc:
                    msg = f"Qualitative gain-map export failed for {dataset_key}/{split_tag}: {exc}"
                    if args.strict:
                        raise RuntimeError(msg) from exc
                    warnings.warn(msg, RuntimeWarning)

            if args.delete_split_after_benchmark and (not args.dry_run):
                for data_root_key in sorted(split_data_roots):
                    if data_root_key not in recreated_data_roots:
                        print(
                            "[CLEANUP] skip split data root (not recreated in this run): "
                            f"{data_root_key}"
                        )
                        continue
                    _delete_split_data_root(Path(data_root_key), dry_run=False)

    if args.dry_run:
        print("\nDry-run complete.")
        print(f"Discovered runs total: {total_runs_discovered}")
        print(f"Planned benchmark entries: {len(summaries)}")
        return

    summary_df = pd.DataFrame(summaries)
    if summary_df.empty:
        raise RuntimeError("No CPU benchmark summaries were produced.")

    summary_csv = out_root / "cpu_benchmark_summary.csv"
    summary_json = out_root / "cpu_benchmark_summary.json"
    summary_df.to_csv(summary_csv, index=False)
    summary_json.write_text(
        json.dumps({"runs": summary_df.to_dict(orient="records")}, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    summary_with_gpu_df = _attach_gpu_metrics(summary_df, eval_split_key=eval_split_key)
    summary_with_gpu_df = _fill_missing_time_from_fps(
        summary_with_gpu_df,
        fps_col="cpu_inference_fps",
        time_col="cpu_inference_time_ms",
    )
    summary_with_gpu_df = _fill_missing_time_from_fps(
        summary_with_gpu_df,
        fps_col="gpu_inference_fps",
        time_col="gpu_inference_time_ms",
    )
    summary_with_gpu_csv = out_root / "cpu_gpu_benchmark_summary.csv"
    summary_with_gpu_df.to_csv(summary_with_gpu_csv, index=False)

    qualitative_csv = out_root / "cpu_qualitative_gain_map_exports.csv"
    qualitative_json = out_root / "cpu_qualitative_gain_map_exports.json"
    if qualitative_rows:
        qualitative_df = pd.DataFrame(qualitative_rows)
        qualitative_df.to_csv(qualitative_csv, index=False)
        qualitative_json.write_text(
            json.dumps({"samples": qualitative_df.to_dict(orient="records")}, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
    elif bool(args.export_qualitative_gain_maps):
        pd.DataFrame(columns=["dataset", "split_tag", "eval_split", "sample_index"]).to_csv(
            qualitative_csv, index=False
        )
        qualitative_json.write_text(json.dumps({"samples": []}, indent=2, ensure_ascii=True), encoding="utf-8")

    paired_df = _filter_complete_pairs(summary_with_gpu_df, models_required=args.models)
    paired_csv = out_root / "cpu_gpu_benchmark_summary_paired.csv"
    paired_df.to_csv(paired_csv, index=False)

    long_fps_df = _build_long_plot_rows(paired_df, value_key="inference_fps")
    long_fps_csv = out_root / "cpu_gpu_fps_plot_rows.csv"
    long_fps_df.to_csv(long_fps_csv, index=False)

    long_ms_df = _build_long_plot_rows(paired_df, value_key="inference_time_ms")
    long_ms_csv = out_root / "cpu_gpu_inference_time_ms_plot_rows.csv"
    long_ms_df.to_csv(long_ms_csv, index=False)

    print("\nCPU benchmark complete.")
    print(f"  cpu summary csv:       {summary_csv}")
    print(f"  cpu summary json:      {summary_json}")
    print(f"  cpu+gpu summary csv:   {summary_with_gpu_csv}")
    if bool(args.export_qualitative_gain_maps):
        print(f"  qualitative csv:       {qualitative_csv}")
        print(f"  qualitative json:      {qualitative_json}")
    print(f"  paired summary csv:    {paired_csv}")
    print(f"  fps plot rows csv:     {long_fps_csv}")
    print(f"  ms plot rows csv:      {long_ms_csv}")

    if args.skip_plots:
        print("Plot generation skipped (--skip_plots).")
        return

    plot_out_dir = Path(args.plot_out_dir).expanduser().resolve()
    plot_out_dir.mkdir(parents=True, exist_ok=True)
    cpu_only_plot = plot_out_dir / "run_consistency_forest_grouped_fps_test_cross_dataset_cpu.png"
    gpu_cpu_plot = plot_out_dir / "run_consistency_forest_grouped_fps_test_cross_dataset_gpu_cpu.png"
    side_by_side_plot = (
        plot_out_dir / "run_consistency_forest_grouped_fps_test_cross_dataset_gpu_and_cpu_side_by_side.png"
    )
    cpu_only_ms_plot = plot_out_dir / "run_consistency_forest_grouped_inference_time_ms_test_cross_dataset_cpu.png"
    gpu_cpu_ms_plot = (
        plot_out_dir / "run_consistency_forest_grouped_inference_time_ms_test_cross_dataset_gpu_cpu.png"
    )

    cpu_plot_path = _plot_grouped_fps(
        long_df=long_fps_df,
        devices=["cpu"],
        out_path=cpu_only_plot,
        model_order=args.models,
        dataset_order=("real", "echonet"),
        title="Cross-Run FPS (CPU)",
        x_label="Run-level InferenceFPS",
        dpi=int(args.dpi),
    )
    if cpu_plot_path is not None and Path(cpu_plot_path).is_file():
        print(f"  cpu plot:              {cpu_plot_path}")

    gpu_cpu_plot_path = _plot_grouped_fps(
        long_df=long_fps_df,
        devices=["gpu", "cpu"],
        out_path=gpu_cpu_plot,
        model_order=args.models,
        dataset_order=("real", "echonet"),
        title="Cross-Run FPS (GPU vs CPU)",
        x_label="Run-level InferenceFPS",
        dpi=int(args.dpi),
    )
    if gpu_cpu_plot_path is not None and Path(gpu_cpu_plot_path).is_file():
        print(f"  gpu+cpu plot:          {gpu_cpu_plot_path}")

    cpu_ms_plot_path = _plot_grouped_fps(
        long_df=long_ms_df,
        devices=["cpu"],
        out_path=cpu_only_ms_plot,
        model_order=args.models,
        dataset_order=("real", "echonet"),
        title="Cross-Run Inference Time (ms/frame, CPU)",
        x_label="Run-level InferenceTimeMs (ms/frame, lower is better)",
        dpi=int(args.dpi),
    )
    if cpu_ms_plot_path is not None and Path(cpu_ms_plot_path).is_file():
        print(f"  cpu ms plot:           {cpu_ms_plot_path}")

    gpu_cpu_ms_plot_path = _plot_grouped_fps(
        long_df=long_ms_df,
        devices=["gpu", "cpu"],
        out_path=gpu_cpu_ms_plot,
        model_order=args.models,
        dataset_order=("real", "echonet"),
        title="Cross-Run Inference Time (ms/frame, GPU vs CPU)",
        x_label="Run-level InferenceTimeMs (ms/frame, lower is better)",
        dpi=int(args.dpi),
    )
    if gpu_cpu_ms_plot_path is not None and Path(gpu_cpu_ms_plot_path).is_file():
        print(f"  gpu+cpu ms plot:       {gpu_cpu_ms_plot_path}")

    composed = _compose_side_by_side(
        left_png=Path(args.existing_gpu_plot),
        right_png=cpu_only_plot,
        out_path=side_by_side_plot,
        dpi=max(220, int(args.dpi)),
    )
    if composed is not None and Path(composed).is_file():
        print(f"  gpu+cpu side-by-side:  {composed}")


if __name__ == "__main__":
    main()
