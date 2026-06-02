#!/usr/bin/env python3
"""
Export expert-evaluation artifacts for real multisplit checkpoints.

For each discovered run under:
  <experiment_dir>/runs/split_*/<model_name>

This script exports samples from chosen evaluation split(s) (train/val/test) with:
  - bad_input.png
  - enhanced.png
  - good_reference.png
  - panel_hist.png (triplet + overlaid global histogram + overlaid depth profile)
  - histogram_counts.csv

It can also recreate missing split datasets (real_ffmpeg prep) so that old
checkpoints remain evaluable even when experiment.splits were cleaned.
"""

import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
import yaml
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
    _prepare_model_geometry_inputs,
    _resolve_effective_output,
    _resolve_gain_tgc_bias,
    _resolve_model_input_channels,
    _resolve_paired_neighbor_cfg,
    _resolve_tgc_geometry,
)


CONTROLLED_PREP_KEYS = {
    "out_dir",
    "split_ratio",
    "test_ratio",
    "seed",
    "generate_test_split",
    "no_test_split",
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
    data_cfg = cfg.get("data", {}) or {}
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
    ld = DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(num_workers))
    return ds, ld, split_name


def _split_seed_from_tag(split_tag: str) -> Optional[int]:
    m = re.search(r"_seed_(\d+)$", str(split_tag).strip())
    if not m:
        return None
    return int(m.group(1))


def _sanitize_name(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text))
    clean = clean.strip("._")
    return clean or "sample"


def _sample_id(sample: Dict, idx: int, data_root: Path, split_name: str) -> str:
    mode = str(sample.get("mode", "unknown"))
    tag = f"{idx:05d}_{_sanitize_name(mode)}"

    if mode == "paired":
        good_dir = Path(str(sample.get("good", "")))
        good_base = data_root / "windows" / split_name / "good"
        try:
            rel = good_dir.resolve().relative_to(good_base.resolve())
            rel_txt = "__".join(rel.parts)
        except Exception:
            rel_txt = "__".join(good_dir.parts[-3:])
        return f"{tag}_{_sanitize_name(rel_txt)}"

    key = str(sample.get("good") or sample.get("bad") or "")
    if key:
        return f"{tag}_{_sanitize_name(Path(key).name)}"
    return tag


def _tensor_to_gray_numpy(x: torch.Tensor) -> np.ndarray:
    t = x.detach().float().cpu()
    while t.dim() > 2:
        t = t[0]
    arr = t.numpy()
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
    return arr


def _write_gray_png(path: Path, img01: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img_u8 = np.clip(np.round(img01 * 255.0), 0, 255).astype(np.uint8)
    ok = cv2.imwrite(str(path), img_u8)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _hist_bin_edges(bins: int) -> np.ndarray:
    b = max(2, int(bins))
    return np.linspace(0.0, 256.0, b + 1, dtype=np.float64)


def _coerce_mask(mask: Optional[np.ndarray], shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    m = np.asarray(mask)
    while m.ndim > 2:
        m = m[0]
    if m.shape != shape_hw:
        m = cv2.resize(
            m.astype(np.float32),
            (int(shape_hw[1]), int(shape_hw[0])),
            interpolation=cv2.INTER_NEAREST,
        )
    m = np.asarray(m, dtype=np.float32)
    m_bool = m > 0.5
    if not np.any(m_bool):
        return None
    return m_bool


def _img01_to_u8(img01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(img01, dtype=np.float32) * 255.0), 0.0, 255.0).astype(np.uint8)


def _compute_hist_stats(
    img01: np.ndarray,
    edges: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    img_u8 = _img01_to_u8(img01)
    if mask is not None:
        vals = img_u8[mask]
    else:
        vals = img_u8.ravel()
    counts, _ = np.histogram(vals, bins=edges)
    counts = counts.astype(np.int64)
    if vals.size == 0:
        rel = np.zeros_like(counts, dtype=np.float64)
    else:
        rel = counts.astype(np.float64) / float(vals.size)
    return counts, rel


def _smooth_profile(profile: np.ndarray, kernel: int) -> np.ndarray:
    k = max(1, int(kernel))
    if k % 2 == 0:
        k += 1
    prof = np.asarray(profile, dtype=np.float32).reshape(-1)
    if k <= 1 or prof.size <= 2:
        return prof
    pad = k // 2
    filt = np.ones((k,), dtype=np.float32) / float(k)
    padded = np.pad(prof, (pad, pad), mode="edge")
    return np.convolve(padded, filt, mode="valid").astype(np.float32)


def _compute_depth_profile(img01: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    img_u8 = _img01_to_u8(img01).astype(np.float32)
    if mask is None:
        return img_u8.mean(axis=1).astype(np.float32)

    m = np.asarray(mask, dtype=np.float32)
    row_valid = m.sum(axis=1)
    row_sum = (img_u8 * m).sum(axis=1)
    profile = np.full((img_u8.shape[0],), np.nan, dtype=np.float32)
    valid = row_valid > 0.0
    if np.any(valid):
        profile[valid] = (row_sum[valid] / row_valid[valid]).astype(np.float32)
        if np.any(~valid):
            x = np.arange(profile.shape[0], dtype=np.float32)
            profile[~valid] = np.interp(x[~valid], x[valid], profile[valid]).astype(np.float32)
        return profile
    return img_u8.mean(axis=1).astype(np.float32)


def _extract_optional_mask(batch: Dict, shape_hw: Tuple[int, int]) -> Optional[np.ndarray]:
    if "degrade_gt_mask" not in batch or not torch.is_tensor(batch["degrade_gt_mask"]):
        return None
    mask_t = batch["degrade_gt_mask"].detach().float().cpu()
    while mask_t.dim() > 2:
        mask_t = mask_t[0]
    return _coerce_mask(mask_t.numpy(), shape_hw=shape_hw)


def _write_hist_csv(
    path: Path,
    edges: np.ndarray,
    bad_counts: np.ndarray,
    enh_counts: np.ndarray,
    good_counts: np.ndarray,
    bad_rel: np.ndarray,
    enh_rel: np.ndarray,
    good_rel: np.ndarray,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "bin_left",
                "bin_right",
                "bin_center",
                "bad_input_count",
                "enhanced_count",
                "good_reference_count",
                "bad_input_relative_frequency",
                "enhanced_relative_frequency",
                "good_reference_relative_frequency",
            ],
        )
        writer.writeheader()
        for i in range(len(edges) - 1):
            writer.writerow(
                {
                    "bin_left": float(edges[i]),
                    "bin_right": float(edges[i + 1]),
                    "bin_center": float(0.5 * (edges[i] + edges[i + 1])),
                    "bad_input_count": int(bad_counts[i]),
                    "enhanced_count": int(enh_counts[i]),
                    "good_reference_count": int(good_counts[i]),
                    "bad_input_relative_frequency": float(bad_rel[i]),
                    "enhanced_relative_frequency": float(enh_rel[i]),
                    "good_reference_relative_frequency": float(good_rel[i]),
                }
            )


def _save_panel_with_histograms(
    out_path: Path,
    bad_img: np.ndarray,
    enh_img: np.ndarray,
    good_img: np.ndarray,
    bins: int,
    case_id: Optional[str] = None,
    mask: Optional[np.ndarray] = None,
    profile_smooth_kernel: int = 9,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [bad_img, enh_img, good_img]
    titles = ["Bad settings", "Model enhanced", "Good/reference"]
    colors = ["#d62728", "#1f77b4", "#2ca02c"]
    mask_bool = _coerce_mask(mask, shape_hw=imgs[0].shape)
    edges = _hist_bin_edges(bins)
    hist_rels = []
    depth_profiles = []
    for img in imgs:
        _, rel = _compute_hist_stats(img, edges=edges, mask=mask_bool)
        hist_rels.append(rel)
        prof = _compute_depth_profile(img, mask=mask_bool)
        depth_profiles.append(_smooth_profile(prof, kernel=profile_smooth_kernel))

    depth_axis = np.linspace(0.0, 1.0, imgs[0].shape[0], dtype=np.float32)
    hist_x = 0.5 * (edges[:-1] + edges[1:])

    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(nrows=3, ncols=3, height_ratios=[3.4, 1.25, 1.25])
    if case_id is not None:
        fig.suptitle(
            f"Case {str(case_id)}: Bad settings vs model enhancement vs good reference",
            fontsize=13,
            y=0.99,
        )

    for col, (img, title) in enumerate(zip(imgs, titles)):
        ax_img = fig.add_subplot(gs[0, col])
        ax_img.imshow(_img01_to_u8(img), cmap="gray", vmin=0.0, vmax=255.0, aspect="auto")
        ax_img.set_title(title, fontsize=11)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    ax_hist = fig.add_subplot(gs[2, :])
    for rel, color, label in zip(hist_rels, colors, titles):
        ax_hist.plot(hist_x, rel, color=color, linewidth=1.8, label=label)
    ax_hist.set_title("Global gray-value histogram", fontsize=11, pad=20)
    ax_hist.set_xlim(0.0, 255.0)
    ax_hist.set_xlabel("Gray value")
    ax_hist.set_ylabel("Relative frequency")
    ax_hist.grid(alpha=0.2, axis="y")
    ax_hist.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9,
        frameon=False,
        borderaxespad=0.0,
    )

    ax_prof = fig.add_subplot(gs[1, :])
    for prof, color, label in zip(depth_profiles, colors, titles):
        ax_prof.plot(depth_axis, prof, color=color, linewidth=1.8, label=label)
    ax_prof.set_title("Depth-wise brightness profile / TGC profile", fontsize=11, pad=20)
    ax_prof.set_xlim(0.0, 1.0)
    ax_prof.set_ylim(0.0, 255.0)
    ax_prof.set_xlabel("Normalized depth (0 = near field, 1 = far field)")
    ax_prof.set_ylabel("Mean gray value")
    ax_prof.grid(alpha=0.2, axis="y")
    ax_prof.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=9,
        frameon=False,
        borderaxespad=0.0,
    )

    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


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


def _load_prep_spec(experiment_cfg: Path, args) -> Dict:
    cfg = _load_yaml(experiment_cfg)
    exp = cfg.get("experiment", {}) or {}
    prep = exp.get("prep", {}) or {}
    if not isinstance(prep, dict):
        raise ValueError("experiment.prep must be a mapping/dict")

    prep_kind = str(prep.get("kind", "")).strip().lower()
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

    if args.dataset_root:
        pass_through["dataset_root"] = str(Path(args.dataset_root).expanduser())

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
    if prep_kind != "real_ffmpeg":
        raise ValueError(
            f"Unsupported prep kind for this script: {prep_kind!r}. Expected 'real_ffmpeg'."
        )

    prep_script = PROJECT_ROOT / "scripts" / "prepare_from_videos_ffmpeg.py"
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
    """
    Remove non-selected split directories to save disk space.
    Keeps only the selected eval split under frames/windows/meta.
    """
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
    prepared_split_tags: set,
    pruned_split_tags: set,
) -> Path:
    data_root_raw = str(cfg.get("data", {}).get("root", "")).strip()
    if not data_root_raw:
        raise RuntimeError(f"Missing cfg.data.root in {run_dir / 'config_used.yaml'}")
    data_root = _resolve_existing_path(data_root_raw, run_dir=run_dir)

    eval_split_name = _resolve_eval_split_name(cfg, str(eval_split_key))
    ready = False
    ready_count = 0
    if data_root.is_dir():
        ready, ready_count = _split_data_ready(data_root, split_name=eval_split_name)
    if data_root.is_dir() and ready:
        split_tag_ready = run_dir.parent.name
        if bool(prune_eval_only) and split_tag_ready not in pruned_split_tags:
            _prune_to_eval_only(
                data_root=data_root,
                keep_split=eval_split_name,
                dry_run=bool(args.dry_run),
            )
            pruned_split_tags.add(split_tag_ready)
        return data_root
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
            "Run again with --recreate_missing_splits and provide --dataset_root if needed."
        )
    if prep_spec is None:
        raise RuntimeError(
            "Need prep configuration to recreate missing splits. "
            "Provide --experiment_cfg (default config/experiment_real_multisplit.yaml)."
        )

    split_tag = run_dir.parent.name
    split_seed = _split_seed_from_tag(split_tag)
    if split_seed is None:
        raise RuntimeError(f"Could not parse split seed from tag: {split_tag}")

    force_clean_existing = bool(data_root.is_dir())
    if split_tag not in prepared_split_tags:
        _prepare_split_dataset(
            split_data_root=data_root,
            split_seed=split_seed,
            prep_spec=prep_spec,
            dry_run=bool(args.dry_run),
            force_clean_existing=force_clean_existing,
        )
        prepared_split_tags.add(split_tag)

    if not args.dry_run:
        if not data_root.is_dir():
            raise FileNotFoundError(f"Prepared split path still missing: {data_root}")
        ready_after, count_after = _split_data_ready(data_root, split_name=eval_split_name)
        if not ready_after:
            raise RuntimeError(
                f"Prepared split data is still empty for windows/{eval_split_name}: {data_root} "
                f"(seq_count={count_after})"
            )
    if bool(prune_eval_only) and split_tag not in pruned_split_tags:
        _prune_to_eval_only(
            data_root=data_root,
            keep_split=eval_split_name,
            dry_run=bool(args.dry_run),
        )
        pruned_split_tags.add(split_tag)
    return data_root


def _choose_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        device = torch.device(str(device_arg))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")
    return device


def _relative_to(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def _extract_single_run(
    run_dir: Path,
    out_root: Path,
    device: torch.device,
    args,
    resolved_data_root: Path,
    eval_split_key: str,
) -> Dict:
    split_tag = run_dir.parent.name
    model_name = run_dir.name

    cfg_path = run_dir / "config_used.yaml"
    cfg = _load_yaml(cfg_path)
    cfg = deepcopy(cfg)
    cfg.setdefault("data", {})["root"] = str(resolved_data_root)
    cfg["device"] = str(device)
    cfg.setdefault("train", {})["num_workers"] = int(args.num_workers)

    ckpt_path = Path(args.checkpoint).expanduser() if args.checkpoint else _latest_checkpoint_path(run_dir)
    checkpoint = torch.load(ckpt_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint format (expected dict): {ckpt_path}")

    prefer_ema = bool(args.prefer_ema) or bool(cfg.get("train", {}).get("use_ema", True))
    state_dict, source = _select_state_dict(checkpoint, prefer_ema=prefer_ema)

    model = _build_generator(cfg, device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    model.eval()

    eval_split_key = str(eval_split_key).strip().lower()
    ds, ld, eval_split_name = _build_eval_loader(
        cfg,
        num_workers=int(args.num_workers),
        eval_split_key=eval_split_key,
    )
    data_root = Path(cfg["data"]["root"]).resolve()

    run_out = out_root / eval_split_key / split_tag / model_name
    samples_out = run_out / "samples"
    samples_out.mkdir(parents=True, exist_ok=True)

    max_samples = int(args.max_samples_per_run)
    rows: List[Dict] = []

    for idx, batch in enumerate(tqdm(ld, desc=f"{eval_split_key}:{split_tag}/{model_name}", leave=False)):
        if max_samples > 0 and idx >= max_samples:
            break

        frames = batch["frames"].to(device)
        bad_center = batch["bad_center"].to(device)
        good_center = batch["good_center"].to(device)

        frames_in, _ = _build_generator_input(frames, bad_center, cfg)
        geo = _prepare_model_geometry_inputs(cfg, batch, bad_center, good_center, frames_in.shape[-2:])
        pred_raw, aux = _extract_pred_and_aux(
            _forward_generator_with_geometry(model, frames_in, geometry=geo)
        )
        pred, _ = _resolve_effective_output(cfg, pred_raw, aux, bad_center)

        bad_4d = bad_center if bad_center.dim() == 4 else bad_center.unsqueeze(1)
        good_4d = good_center if good_center.dim() == 4 else good_center.unsqueeze(1)
        if bad_4d.shape[-2:] != pred.shape[-2:]:
            bad_4d = F.interpolate(bad_4d, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        if good_4d.shape[-2:] != pred.shape[-2:]:
            good_4d = F.interpolate(good_4d, size=pred.shape[-2:], mode="bilinear", align_corners=False)

        bad_img = _tensor_to_gray_numpy(bad_4d)
        enh_img = _tensor_to_gray_numpy(pred)
        good_img = _tensor_to_gray_numpy(good_4d)
        stats_mask = _extract_optional_mask(batch, shape_hw=bad_img.shape)

        sample_meta = ds.samples[idx] if hasattr(ds, "samples") and idx < len(ds.samples) else {}
        sid = _sample_id(sample_meta, idx=idx, data_root=data_root, split_name=eval_split_name)
        sample_dir = samples_out / sid
        sample_dir.mkdir(parents=True, exist_ok=True)

        bad_path = sample_dir / "bad_input.png"
        enh_path = sample_dir / "enhanced.png"
        good_path = sample_dir / "good_reference.png"
        panel_path = sample_dir / "panel_hist.png"
        hist_csv_path = sample_dir / "histogram_counts.csv"

        _write_gray_png(bad_path, bad_img)
        _write_gray_png(enh_path, enh_img)
        _write_gray_png(good_path, good_img)
        _save_panel_with_histograms(
            out_path=panel_path,
            bad_img=bad_img,
            enh_img=enh_img,
            good_img=good_img,
            bins=int(args.hist_bins),
            case_id=sid,
            mask=stats_mask,
            profile_smooth_kernel=int(args.profile_smooth_kernel),
        )
        edges = _hist_bin_edges(int(args.hist_bins))
        bad_counts, bad_rel = _compute_hist_stats(bad_img, edges=edges, mask=stats_mask)
        enh_counts, enh_rel = _compute_hist_stats(enh_img, edges=edges, mask=stats_mask)
        good_counts, good_rel = _compute_hist_stats(good_img, edges=edges, mask=stats_mask)
        _write_hist_csv(
            path=hist_csv_path,
            edges=edges,
            bad_counts=bad_counts,
            enh_counts=enh_counts,
            good_counts=good_counts,
            bad_rel=bad_rel,
            enh_rel=enh_rel,
            good_rel=good_rel,
        )

        rows.append(
            {
                "sample_index": int(idx),
                "sample_id": sid,
                "mode": str(sample_meta.get("mode", "")),
                "checkpoint": str(ckpt_path),
                "weights_source": str(source),
                "bad_input_png": _relative_to(bad_path, run_out),
                "enhanced_png": _relative_to(enh_path, run_out),
                "good_reference_png": _relative_to(good_path, run_out),
                "panel_hist_png": _relative_to(panel_path, run_out),
                "histogram_csv": _relative_to(hist_csv_path, run_out),
                "bad_seq_dir": str(sample_meta.get("bad", "")),
                "good_seq_dir": str(sample_meta.get("good", "")),
            }
        )

    manifest_csv = run_out / "manifest.csv"
    manifest_json = run_out / "manifest.json"

    with open(manifest_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "sample_index",
                "sample_id",
                "mode",
                "checkpoint",
                "weights_source",
                "bad_input_png",
                "enhanced_png",
                "good_reference_png",
                "panel_hist_png",
                "histogram_csv",
                "bad_seq_dir",
                "good_seq_dir",
            ],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "run_dir": str(run_dir),
        "split_tag": split_tag,
        "model": model_name,
        "config_used": str(cfg_path),
        "checkpoint": str(ckpt_path),
        "weights_source": source,
        "device": str(device),
        "num_samples_exported": int(len(rows)),
        "eval_split": str(eval_split_key),
        "eval_split_name": str(eval_split_name),
        "data_root": str(data_root),
        "state_dict_missing_keys": len(getattr(incompatible, "missing_keys", [])),
        "state_dict_unexpected_keys": len(getattr(incompatible, "unexpected_keys", [])),
        "manifest_csv": str(manifest_csv),
    }
    with open(manifest_json, "w", encoding="utf-8") as f_json:
        json.dump(summary, f_json, indent=2, ensure_ascii=True)

    return summary


def _read_manifest_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return [dict(row) for row in csv.DictReader(f)]


def _export_random_model_pair_folder(
    out_root: Path,
    summaries: Sequence[Dict],
    model_a: str,
    model_b: str,
    pair_count: int,
    pair_seed: int,
    folder_name: str,
) -> Dict:
    model_a_name = str(model_a or "").strip() or "default"
    model_b_name = str(model_b or "").strip() or "geogain"
    model_a_key = model_a_name.lower()
    model_b_key = model_b_name.lower()

    folder_slug = _sanitize_name(folder_name) or "evaluation_form_pairs"
    pair_root = out_root / folder_slug
    if pair_root.exists():
        shutil.rmtree(pair_root)
    pair_root.mkdir(parents=True, exist_ok=True)

    eval_order = ["train", "val", "test"]
    found_eval_splits = []
    for key in eval_order:
        if any(str(s.get("eval_split", "")).strip().lower() == key for s in summaries):
            found_eval_splits.append(key)

    combined_rows: List[Dict] = []
    per_split_summaries: List[Dict] = []
    model_a_slug = _sanitize_name(model_a_name)
    model_b_slug = _sanitize_name(model_b_name)
    max_pairs = int(pair_count)

    for split_idx, eval_split_key in enumerate(found_eval_splits):
        split_root = pair_root / eval_split_key
        split_root.mkdir(parents=True, exist_ok=True)

        best_by_split_model: Dict[Tuple[str, str], Dict] = {}
        for summary in summaries:
            summary_eval = str(summary.get("eval_split", "")).strip().lower()
            if summary_eval != eval_split_key:
                continue
            split_tag = str(summary.get("split_tag", "")).strip()
            model_key = str(summary.get("model", "")).strip().lower()
            if not split_tag or model_key not in {model_a_key, model_b_key}:
                continue
            key = (split_tag, model_key)
            prev = best_by_split_model.get(key)
            if prev is None:
                best_by_split_model[key] = summary
                continue
            prev_n = int(prev.get("num_samples_exported", 0) or 0)
            curr_n = int(summary.get("num_samples_exported", 0) or 0)
            if curr_n > prev_n:
                best_by_split_model[key] = summary

        split_tags = sorted({k[0] for k in best_by_split_model.keys()})
        candidates: List[Dict] = []
        for split_tag in split_tags:
            a_summary = best_by_split_model.get((split_tag, model_a_key))
            b_summary = best_by_split_model.get((split_tag, model_b_key))
            if a_summary is None or b_summary is None:
                continue

            manifest_a = Path(str(a_summary.get("manifest_csv", ""))).expanduser().resolve()
            manifest_b = Path(str(b_summary.get("manifest_csv", ""))).expanduser().resolve()
            rows_a = _read_manifest_rows(manifest_a)
            rows_b = _read_manifest_rows(manifest_b)
            if not rows_a or not rows_b:
                continue

            by_id_a = {str(r.get("sample_id", "")).strip(): r for r in rows_a if str(r.get("sample_id", "")).strip()}
            by_id_b = {str(r.get("sample_id", "")).strip(): r for r in rows_b if str(r.get("sample_id", "")).strip()}
            common_ids = sorted(set(by_id_a.keys()) & set(by_id_b.keys()))

            for sid in common_ids:
                row_a = by_id_a[sid]
                row_b = by_id_b[sid]
                panel_rel_a = str(row_a.get("panel_hist_png", "")).strip()
                panel_rel_b = str(row_b.get("panel_hist_png", "")).strip()
                if not panel_rel_a or not panel_rel_b:
                    continue
                panel_a = (manifest_a.parent / panel_rel_a).resolve()
                panel_b = (manifest_b.parent / panel_rel_b).resolve()
                if not panel_a.is_file() or not panel_b.is_file():
                    continue
                candidates.append(
                    {
                        "split_tag": split_tag,
                        "sample_id": sid,
                        "panel_a": panel_a,
                        "panel_b": panel_b,
                        "panel_rel_a": panel_rel_a,
                        "panel_rel_b": panel_rel_b,
                    }
                )

        rng = random.Random(int(pair_seed) + int(split_idx) * 9973)
        rng.shuffle(candidates)
        if max_pairs > 0:
            selected = candidates[: min(max_pairs, len(candidates))]
        else:
            selected = candidates

        split_rows: List[Dict] = []
        for pair_idx, cand in enumerate(selected, start=1):
            pair_id = f"pair_{pair_idx:03d}"
            split_slug = _sanitize_name(cand["split_tag"])
            sid_slug = _sanitize_name(cand["sample_id"])
            stem = f"{pair_id}_{split_slug}__{sid_slug}"
            out_a = split_root / f"{stem}_{model_a_slug}.png"
            out_b = split_root / f"{stem}_{model_b_slug}.png"
            shutil.copy2(cand["panel_a"], out_a)
            shutil.copy2(cand["panel_b"], out_b)
            row = {
                "eval_split": eval_split_key,
                "pair_index": int(pair_idx),
                "pair_id": pair_id,
                "split_tag": str(cand["split_tag"]),
                "sample_id": str(cand["sample_id"]),
                "model_a": model_a_name,
                "model_b": model_b_name,
                "model_a_panel_png": out_a.name,
                "model_b_panel_png": out_b.name,
                "source_model_a_panel_rel": str(cand["panel_rel_a"]),
                "source_model_b_panel_rel": str(cand["panel_rel_b"]),
            }
            split_rows.append(row)
            combined_rows.append(dict(row))

        split_manifest_csv = split_root / "pair_manifest.csv"
        with open(split_manifest_csv, "w", newline="", encoding="utf-8") as f_csv:
            writer = csv.DictWriter(
                f_csv,
                fieldnames=[
                    "eval_split",
                    "pair_index",
                    "pair_id",
                    "split_tag",
                    "sample_id",
                    "model_a",
                    "model_b",
                    "model_a_panel_png",
                    "model_b_panel_png",
                    "source_model_a_panel_rel",
                    "source_model_b_panel_rel",
                ],
            )
            writer.writeheader()
            for row in split_rows:
                writer.writerow(row)

        per_split_summaries.append(
            {
                "eval_split": eval_split_key,
                "pair_folder": str(split_root),
                "pair_manifest_csv": str(split_manifest_csv),
                "pair_count_requested": int(pair_count),
                "pair_count_available": int(len(candidates)),
                "pair_count_exported": int(len(split_rows)),
            }
        )

    pairs_manifest_csv = pair_root / "pair_manifest_all.csv"
    with open(pairs_manifest_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "eval_split",
                "pair_index",
                "pair_id",
                "split_tag",
                "sample_id",
                "model_a",
                "model_b",
                "model_a_panel_png",
                "model_b_panel_png",
                "source_model_a_panel_rel",
                "source_model_b_panel_rel",
            ],
        )
        writer.writeheader()
        for row in combined_rows:
            writer.writerow(row)

    summary = {
        "pair_folder": str(pair_root),
        "pair_manifest_csv": str(pairs_manifest_csv),
        "model_a": model_a_name,
        "model_b": model_b_name,
        "pair_seed": int(pair_seed),
        "pair_count_requested_per_split": int(pair_count),
        "eval_splits": found_eval_splits,
        "pair_count_exported": int(len(combined_rows)),
        "per_eval_split": per_split_summaries,
    }
    summary_json = pair_root / "pair_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f_json:
        json.dump(summary, f_json, indent=2, ensure_ascii=True)
    return summary


def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Export expert-evaluation artifacts for real multisplit checkpoints "
            "(triplet images + overlaid gray-value histogram + depth brightness profile per sample)."
        )
    )
    ap.add_argument(
        "--experiment_dir",
        type=str,
        default="runs/real_multisplit_compare/experiment",
        help="Experiment root containing /runs/split_*/<model>.",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default="runs/real_multisplit_compare/expert_eval_exports",
        help="Output root for exported artifacts.",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model names to include (for example: default geogain).",
    )
    ap.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Optional split tags to include (for example: split_11_seed_1347).",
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
        "--device",
        type=str,
        default=None,
        help="Device for inference (default: cuda if available else cpu).",
    )
    ap.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers (default: 0).",
    )
    ap.add_argument(
        "--eval_split",
        type=str,
        choices=["train", "val", "test", "all"],
        default="all",
        help="Which dataset split(s) to export and compare (default: all=train+val+test).",
    )
    ap.add_argument(
        "--hist_bins",
        type=int,
        default=256,
        help="Shared histogram bins over gray range 0-255 (default: 256).",
    )
    ap.add_argument(
        "--profile_smooth_kernel",
        type=int,
        default=9,
        help="Odd moving-average kernel for depth brightness profile smoothing.",
    )
    ap.add_argument(
        "--max_samples_per_run",
        type=int,
        default=0,
        help="0 exports all samples from the selected eval split(s); >0 limits per run.",
    )
    ap.add_argument(
        "--recreate_missing_splits",
        action="store_true",
        help="Recreate missing split datasets before export.",
    )
    ap.add_argument(
        "--keep_train_val",
        action="store_true",
        help="Keep train/val folders instead of pruning non-selected eval splits.",
    )
    ap.add_argument(
        "--experiment_cfg",
        type=str,
        default="config/experiment_real_multisplit.yaml",
        help="Controller experiment config used for split recreation.",
    )
    ap.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Override prep dataset_root when recreating splits.",
    )
    ap.add_argument(
        "--split_ratio",
        type=float,
        default=None,
        help="Optional override for split_ratio used in split recreation.",
    )
    ap.add_argument(
        "--test_ratio",
        type=float,
        default=None,
        help="Optional override for test_ratio used in split recreation.",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Print discovered runs and planned actions without exporting.",
    )
    ap.add_argument(
        "--pair_models",
        nargs=2,
        default=["default", "geogain"],
        help="Model names to pair for evaluation form folder (default: default geogain).",
    )
    ap.add_argument(
        "--pair_count",
        type=int,
        default=60,
        help=(
            "Number of random pairs to export per eval split; "
            "<=0 exports all matched pairs (default: 60)."
        ),
    )
    ap.add_argument(
        "--pair_seed",
        type=int,
        default=1234,
        help="Random seed for model-pair sampling (default: 1234).",
    )
    ap.add_argument(
        "--pair_folder_name",
        type=str,
        default="evaluation_form_pairs",
        help="Folder name under out_dir for random model-pair exports.",
    )
    ap.add_argument(
        "--delete_split_after_pair_export",
        action="store_true",
        help=(
            "After each split_tag is processed, refresh pair exports immediately and delete the "
            "recreated split data root to save disk space."
        ),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.eval_split = str(args.eval_split).strip().lower()
    args.prune_to_eval_only = not bool(args.keep_train_val)
    if args.eval_split == "all":
        eval_split_keys = ["train", "val", "test"]
    else:
        eval_split_keys = [args.eval_split]
    if len(eval_split_keys) > 1 and args.prune_to_eval_only:
        print(
            "[INFO] Multiple eval splits requested; disabling prune-to-single-split "
            "to keep train/val/test available."
        )
    prune_eval_only = bool(args.prune_to_eval_only and len(eval_split_keys) == 1)
    experiment_dir = Path(args.experiment_dir).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    run_dirs = _discover_run_dirs(
        experiment_dir=experiment_dir,
        models_filter=args.models,
        split_filter=args.splits,
    )
    if not run_dirs:
        raise RuntimeError(
            f"No matching run directories found under: {experiment_dir / 'runs'}"
        )

    prep_spec = None
    if args.recreate_missing_splits:
        exp_cfg_path = _resolve_existing_path(args.experiment_cfg, run_dir=PROJECT_ROOT)
        if not exp_cfg_path.is_file():
            raise FileNotFoundError(f"Experiment config not found: {exp_cfg_path}")
        prep_spec = _load_prep_spec(exp_cfg_path, args)

    device = _choose_device(args.device)
    prepared_split_tags: set = set()
    pruned_split_tags: set = set()
    summaries: List[Dict] = []
    pair_summary: Optional[Dict] = None

    split_to_runs: Dict[str, List[Path]] = {}
    split_order: List[str] = []
    for run_dir in run_dirs:
        split_tag = run_dir.parent.name
        if split_tag not in split_to_runs:
            split_to_runs[split_tag] = []
            split_order.append(split_tag)
        split_to_runs[split_tag].append(run_dir)

    print(f"Discovered runs: {len(run_dirs)}")
    for split_tag in split_order:
        split_run_dirs = split_to_runs.get(split_tag, [])
        split_data_roots: set = set()
        print(f"[SPLIT] {split_tag}: runs={len(split_run_dirs)}")

        for run_dir in split_run_dirs:
            cfg_path = run_dir / "config_used.yaml"
            cfg_base = _load_yaml(cfg_path)
            cfg_base = deepcopy(cfg_base)
            data_root_raw = str(cfg_base.get("data", {}).get("root", "")).strip()
            if not data_root_raw:
                raise RuntimeError(f"Missing data.root in: {cfg_path}")

            for eval_split_key in eval_split_keys:
                resolved_data_root = _ensure_data_root_for_run(
                    run_dir=run_dir,
                    cfg=cfg_base,
                    args=args,
                    eval_split_key=eval_split_key,
                    prune_eval_only=prune_eval_only,
                    prep_spec=prep_spec,
                    prepared_split_tags=prepared_split_tags,
                    pruned_split_tags=pruned_split_tags,
                )
                split_data_roots.add(str(resolved_data_root.resolve()))

                if args.dry_run:
                    ckpt_path = Path(args.checkpoint).expanduser() if args.checkpoint else _latest_checkpoint_path(run_dir)
                    model_name = run_dir.name
                    eval_split_name = _resolve_eval_split_name(cfg_base, eval_split_key)
                    print("[DRY-RUN]")
                    print(f"  run:        {run_dir}")
                    print(f"  split/model:{split_tag}/{model_name}")
                    print(f"  eval split: {eval_split_key} (data split name: {eval_split_name})")
                    print(f"  data.root:  {resolved_data_root} (exists={resolved_data_root.is_dir()})")
                    print(f"  checkpoint: {ckpt_path}")
                    continue

                summary = _extract_single_run(
                    run_dir=run_dir,
                    out_root=out_root,
                    device=device,
                    args=args,
                    resolved_data_root=resolved_data_root,
                    eval_split_key=eval_split_key,
                )
                summaries.append(summary)
                print(
                    f"[DONE] {summary['eval_split']} {summary['split_tag']}/{summary['model']} "
                    f"samples={summary['num_samples_exported']} "
                    f"-> {summary['manifest_csv']}"
                )

        if args.dry_run:
            continue

        pair_summary = _export_random_model_pair_folder(
            out_root=out_root,
            summaries=summaries,
            model_a=args.pair_models[0],
            model_b=args.pair_models[1],
            pair_count=int(args.pair_count),
            pair_seed=int(args.pair_seed),
            folder_name=str(args.pair_folder_name),
        )
        print(
            f"[PAIR] refreshed model-pair exports after split {split_tag} "
            f"(exported {pair_summary['pair_count_exported']} total)"
        )

        if not args.delete_split_after_pair_export:
            continue

        if split_tag not in prepared_split_tags:
            print(f"[CLEANUP] skip split {split_tag}: data root was not recreated in this run.")
            continue

        for data_root_txt in sorted(split_data_roots):
            _delete_split_data_root(Path(data_root_txt), dry_run=False)

    if args.dry_run:
        print("\nDry-run complete.")
        return

    summary_json = out_root / "export_summary.json"
    summary_csv = out_root / "export_summary.csv"
    with open(summary_json, "w", encoding="utf-8") as f_json:
        json.dump({"runs": summaries}, f_json, indent=2, ensure_ascii=True)
    with open(summary_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(
            f_csv,
            fieldnames=[
                "split_tag",
                "model",
                "eval_split",
                "eval_split_name",
                "run_dir",
                "checkpoint",
                "weights_source",
                "num_samples_exported",
                "data_root",
                "manifest_csv",
            ],
        )
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "split_tag": s.get("split_tag"),
                    "model": s.get("model"),
                    "eval_split": s.get("eval_split"),
                    "eval_split_name": s.get("eval_split_name"),
                    "run_dir": s.get("run_dir"),
                    "checkpoint": s.get("checkpoint"),
                    "weights_source": s.get("weights_source"),
                    "num_samples_exported": s.get("num_samples_exported"),
                    "data_root": s.get("data_root"),
                    "manifest_csv": s.get("manifest_csv"),
                }
            )

    if pair_summary is None:
        pair_summary = _export_random_model_pair_folder(
            out_root=out_root,
            summaries=summaries,
            model_a=args.pair_models[0],
            model_b=args.pair_models[1],
            pair_count=int(args.pair_count),
            pair_seed=int(args.pair_seed),
            folder_name=str(args.pair_folder_name),
        )

    print("\nExport complete.")
    print(f"Artifacts root: {out_root}")
    print(f"Run summary:    {summary_json}")
    print(f"Eval pairs:     {pair_summary['pair_folder']} (exported {pair_summary['pair_count_exported']})")
    for s in pair_summary.get("per_eval_split", []):
        print(
            f"  - {s.get('eval_split')}: exported {s.get('pair_count_exported')}/"
            f"{s.get('pair_count_available')} (requested {s.get('pair_count_requested')})"
        )


if __name__ == "__main__":
    main()
