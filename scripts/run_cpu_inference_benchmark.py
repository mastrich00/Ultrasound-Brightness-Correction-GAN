"""Run CPU-only inference benchmarks for already-trained experiments.

This script reuses each run's saved config/checkpoint, loads generator weights,
and executes the test-validation path on CPU to collect inference-time metrics.
"""

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.video_pairs import WindowDataset
from losses.losses import PerceptualLoss
from models.generator import Generator, PhysicsGainGenerator
from models.geogain import GeoGainNet
from models.pix2pix import UNetGenerator as Pix2PixGenerator
from train import (
    _build_aug_cfg,
    _resolve_gain_tgc_bias,
    _resolve_model_input_channels,
    _resolve_paired_neighbor_cfg,
    _resolve_tgc_geometry,
    _write_scalar_metrics,
    validate,
)


DEFAULT_RUNS = [
    "runs/exp26_geogain_echonet",
    "runs/exp27_default_real",
    "runs/exp28_geogain_real",
    "runs/exp29_default_echonet",
]


def _looks_like_state_dict(candidate) -> bool:
    """Heuristic check for a PyTorch state-dict-like mapping."""
    if not isinstance(candidate, dict) or not candidate:
        return False
    tensor_values = sum(torch.is_tensor(v) for v in candidate.values())
    return tensor_values >= max(5, int(0.7 * len(candidate)))


def _select_state_dict(checkpoint: Dict, prefer_ema: bool) -> Tuple[Dict, str]:
    """Pick the best generator weights source from common checkpoint layouts."""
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


def _load_config(run_dir: Path) -> Dict:
    cfg_path = run_dir / "config_used.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config_used.yaml in: {run_dir}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_data_root(run_name: str, cfg: Dict, args) -> str:
    if args.data_root:
        return args.data_root
    run_name_l = run_name.lower()
    if ("echonet" in run_name_l) and args.echonet_root:
        return args.echonet_root
    if ("real" in run_name_l) and args.real_root:
        return args.real_root
    return str(cfg.get("data", {}).get("root", ""))


def _build_generator(cfg: Dict, device: torch.device):
    """Instantiate the generator architecture requested by the run config."""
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


def _build_test_loader(cfg: Dict, num_workers: int) -> DataLoader:
    """Build the test-only dataloader used by the benchmark."""
    data_cfg = cfg.get("data", {}) or {}
    test_split = str(data_cfg.get("split_test", "") or "").strip()
    if not test_split:
        raise RuntimeError("data.split_test is empty in config; cannot run test inference benchmark.")

    te_neighbor_mode, te_bad_neighbor_prob = _resolve_paired_neighbor_cfg(cfg, "test")
    ds = WindowDataset(
        cfg["data"]["root"],
        test_split,
        cfg["data"]["win"],
        cfg["data"]["height"],
        cfg["data"]["width"],
        cfg["degrade"],
        cfg["data"]["synth_identity_prob"],
        augment_cfg=_build_aug_cfg(cfg),
        register_pairs=cfg.get("data", {}).get("register_pairs", False),
        paired_neighbor_mode=te_neighbor_mode,
        paired_bad_neighbor_prob=te_bad_neighbor_prob,
    )

    if cfg.get("data", {}).get("paired_only", False) and hasattr(ds, "samples"):
        ds.samples = [s for s in ds.samples if s.get("mode") == "paired"]

    if len(ds) == 0:
        raise RuntimeError("Test dataset resolved to zero samples after filtering.")

    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=int(num_workers))


def _build_perceptual_loss_if_enabled(cfg: Dict, device: torch.device):
    if not bool(cfg.get("loss", {}).get("use_perceptual", True)):
        return None
    p_layers = cfg.get("loss", {}).get("perceptual_layers", ["relu1_2"])
    p_weights = cfg.get("loss", {}).get("perceptual_layer_weights", None)
    return PerceptualLoss(device=device, layer_names=p_layers, layer_weights=p_weights)


def _state_dict_key_counts(incompatible) -> Tuple[int, int]:
    """Return missing/unexpected key counts from load_state_dict result."""
    missing = len(getattr(incompatible, "missing_keys", []))
    unexpected = len(getattr(incompatible, "unexpected_keys", []))
    return missing, unexpected


def _print_run_paths(ckpt_path: Path, source: str, data_root: str) -> None:
    """Shared path/weight logging used by both dry-run and full benchmark paths."""
    print(f"  checkpoint: {ckpt_path} (weights={source})")
    print(f"  data.root: {data_root}")


def _run_one(run_path: Path, out_root: Path, args) -> None:
    """Run one CPU benchmark job from a single run directory."""
    run_name = run_path.name
    cfg = _load_config(run_path)

    resolved_root = _resolve_data_root(run_name, cfg, args)
    if not resolved_root:
        raise RuntimeError(
            f"Could not resolve data root for {run_name}. Use --data_root or dataset-specific overrides."
        )
    if (not args.dry_run) and (not Path(resolved_root).exists()):
        raise FileNotFoundError(
            f"Resolved data root does not exist for {run_name}: {resolved_root}\n"
            "Use --data_root, --echonet_root, or --real_root to point to local datasets."
        )
    cfg.setdefault("data", {})["root"] = resolved_root

    out_run_dir = out_root / run_name
    out_test_dir = out_run_dir / "test"
    cfg.setdefault("save", {})["out_dir"] = str(out_run_dir)
    cfg["device"] = "cpu"
    cfg.setdefault("train", {})["num_workers"] = int(args.num_workers)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else _latest_checkpoint_path(run_path)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint format (expected dict): {ckpt_path}")

    # --prefer_ema forces EMA usage; otherwise follow the run's training config.
    prefer_ema = bool(args.prefer_ema or cfg.get("train", {}).get("use_ema", True))
    state_dict, source = _select_state_dict(checkpoint, prefer_ema=prefer_ema)

    device = torch.device("cpu")
    model = _build_generator(cfg, device)
    incompatible = model.load_state_dict(state_dict, strict=False)
    model.eval()
    missing_keys, unexpected_keys = _state_dict_key_counts(incompatible)

    # Dry-run still loads checkpoint/model so config and weight compatibility is validated.
    if args.dry_run:
        print(f"[DRY-RUN] {run_name}")
        _print_run_paths(ckpt_path, source, cfg["data"]["root"])
        print(f"  data.root exists: {Path(cfg['data']['root']).exists()}")
        print(f"  output: {out_test_dir}")
        print(
            "  state_dict: "
            f"missing={missing_keys}, "
            f"unexpected={unexpected_keys}"
        )
        return

    loader = _build_test_loader(cfg, num_workers=int(args.num_workers))
    perceptual_loss_fn = _build_perceptual_loss_if_enabled(cfg, device)

    print(f"\n[CPU BENCH] {run_name}")
    _print_run_paths(ckpt_path, source, cfg["data"]["root"])
    print(f"  test samples: {len(loader.dataset)}")
    print(f"  output dir: {out_test_dir}")
    if missing_keys:
        print(f"  [WARN] missing keys: {missing_keys}")
    if unexpected_keys:
        print(f"  [WARN] unexpected keys: {unexpected_keys}")

    metrics = validate(
        cfg=cfg,
        loader=loader,
        G=model,
        device=device,
        perceptual_loss_fn=perceptual_loss_fn,
        epoch=None,
        eval_cfg_key="test",
        eval_name="test",
        metrics_out_dir=str(out_test_dir),
        clip_epoch_tag="cpu_test",
    )
    metrics_json, metrics_csv = _write_scalar_metrics(str(out_test_dir), "test_metrics", metrics)

    print("  saved:")
    print("   ", out_test_dir / "inference_times_test.csv")
    print("   ", metrics_json)
    print("   ", metrics_csv)
    if "InferenceTimeMs" in metrics and math.isfinite(float(metrics["InferenceTimeMs"])):
        print(f"  mean inference: {float(metrics['InferenceTimeMs']):.3f} ms")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=(
            "Run CPU-only test inference benchmarks from existing experiment checkpoints "
            "(no retraining)."
        )
    )
    ap.add_argument(
        "--runs",
        nargs="+",
        default=DEFAULT_RUNS,
        help="Run directories containing config_used.yaml and checkpoints.",
    )
    ap.add_argument(
        "--out_root",
        type=str,
        default="runs_cpu",
        help="Root directory for CPU benchmark outputs.",
    )
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional explicit checkpoint path to use for all runs.",
    )
    ap.add_argument(
        "--prefer_ema",
        action="store_true",
        help="Force preference for EMA generator weights when present.",
    )
    ap.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Override data.root for all runs.",
    )
    ap.add_argument(
        "--echonet_root",
        type=str,
        default=None,
        help="Override data.root for runs whose name contains 'echonet'.",
    )
    ap.add_argument(
        "--real_root",
        type=str,
        default=None,
        help="Override data.root for runs whose name contains 'real'.",
    )
    ap.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers for CPU benchmark (default: 0).",
    )
    ap.add_argument(
        "--dry_run",
        action="store_true",
        help="Resolve checkpoints/config paths and print plan without running inference.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for run in args.runs:
        _run_one(Path(run), out_root, args)

    if args.dry_run:
        print("\nDry-run complete.")
    else:
        print("\nCPU benchmark complete.")
        print(f"Outputs written under: {out_root}")


if __name__ == "__main__":
    main()
