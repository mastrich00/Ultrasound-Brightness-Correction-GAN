"""
Evaluation script.

Computes mean L1 and SSIM on the validation split windows.
By default it loads the same dataset as training uses and predicts
the **center** frame given a window where the center has been degraded
in the dataset. Metrics compare prediction vs the clean center.

Usage:
  python scripts/eval_metrics.py --cfg config/default.yaml --data_root data/derived --ckpt runs/exp1/ckpt_e10.pt
"""

import os
import yaml
import argparse
import inspect
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets.video_pairs import WindowDataset
from models.generator import Generator, PhysicsGainGenerator
from models.geogain import GeoGainNet
from models.pix2pix import UNetGenerator as Pix2PixGenerator
from utils.ssim import ssim as ssim_fn
from utils.anatomy_metrics import anatomy_focus_mask, anatomy_gradcorr, anatomy_nmi


def _resolve_model_input_channels(cfg):
    model_cfg = cfg.get("model", {}) or {}
    in_ch = int(model_cfg.get("in_ch", 1))
    use_depth = bool(model_cfg.get("use_depth_channel", in_ch > 1))
    if use_depth:
        in_ch = max(2, in_ch)
    return max(1, in_ch)


def _normalized_depth_map(batch_size, height, width, device, dtype):
    depth = torch.linspace(0.0, 1.0, steps=height, device=device, dtype=dtype).view(1, 1, height, 1)
    return depth.expand(batch_size, 1, height, width)


def _build_generator_input(frames, bad_center, cfg):
    frames_in = frames.clone()
    if bad_center.dim() == 3:
        bad_center = bad_center.unsqueeze(1)
    if bad_center.shape[-2:] != frames_in.shape[-2:]:
        bad_center = F.interpolate(bad_center, size=frames_in.shape[-2:], mode="bilinear", align_corners=False)

    t = frames_in.shape[1]
    frames_in[:, t // 2, :1] = bad_center[:, :1]

    expected_in_ch = _resolve_model_input_channels(cfg)
    missing_channels = expected_in_ch - int(frames_in.shape[2])
    if missing_channels == 1:
        b, _, _, h, w = frames_in.shape
        depth = _normalized_depth_map(b, h, w, frames_in.device, frames_in.dtype)
        depth_seq = depth.unsqueeze(1).expand(b, t, 1, h, w)
        frames_in = torch.cat([frames_in, depth_seq], dim=2)
    elif missing_channels != 0:
        raise RuntimeError(
            f"Generator input channel mismatch: expected {expected_in_ch}, got {frames_in.shape[2]}"
        )
    return frames_in


def _extract_pred_and_aux(out):
    aux = {}
    pred = None
    if isinstance(out, (tuple, list)):
        if not out:
            raise RuntimeError("Generator returned empty tuple/list.")
        pred = out[0]
        if len(out) > 1 and isinstance(out[1], dict):
            aux = out[1]
    elif isinstance(out, dict):
        if "corrected" in out and torch.is_tensor(out["corrected"]):
            pred = out["corrected"]
        else:
            for value in out.values():
                if torch.is_tensor(value) and value.dim() >= 3:
                    pred = value
                    break
        aux = out
    elif torch.is_tensor(out):
        pred = out
    if pred is None:
        raise RuntimeError("Could not extract prediction tensor.")
    return pred, aux


def _resolve_tgc_geometry(cfg):
    mode = str(cfg.get("train", {}).get("tgc_geometry", "linear")).strip().lower()
    return "curved" if mode == "curved" else "linear"


def _extract_apex_xy(batch, device, dtype):
    apex = batch.get("degrade_gt_apex_xy")
    if not torch.is_tensor(apex):
        return None
    a = apex.to(device=device, dtype=dtype)
    if a.dim() == 1:
        if a.numel() < 2:
            return None
        return a[:2].view(1, 2)
    if a.dim() == 2:
        if a.shape[-1] < 2:
            return None
        return a[:, :2]
    a = a.reshape(a.shape[0], -1)
    if a.shape[-1] < 2:
        return None
    return a[:, :2]


def _prepare_geometry_inputs(cfg, batch, bad_center, target_hw):
    if _resolve_tgc_geometry(cfg) != "curved":
        return None
    geo = {}
    device = bad_center.device
    dtype = bad_center.dtype
    if "degrade_gt_mask" in batch and torch.is_tensor(batch["degrade_gt_mask"]):
        m = batch["degrade_gt_mask"].to(device=device, dtype=dtype)
        if m.dim() == 3:
            m = m.unsqueeze(1)
        if m.shape[-2:] != target_hw:
            m = F.interpolate(m, size=target_hw, mode="nearest")
        geo["cone_mask"] = m.clamp(0.0, 1.0)
    if "degrade_gt_depth" in batch and torch.is_tensor(batch["degrade_gt_depth"]):
        d = batch["degrade_gt_depth"].to(device=device, dtype=dtype)
        if d.dim() == 3:
            d = d.unsqueeze(1)
        if d.shape[-2:] != target_hw:
            d = F.interpolate(d, size=target_hw, mode="bilinear", align_corners=False)
        geo["depth_map"] = d.clamp(0.0, 1.0)
    apex = _extract_apex_xy(batch, device, dtype)
    if apex is not None:
        geo["apex_xy"] = apex
    return geo if geo else None


def _forward_with_geometry(model, frames_in, geometry=None):
    if geometry is None:
        return model(frames_in)
    accepts = getattr(model, "_accepts_geometry_kwarg", None)
    if accepts is None:
        try:
            accepts = "geometry" in inspect.signature(model.forward).parameters
        except Exception:
            accepts = False
        setattr(model, "_accepts_geometry_kwarg", bool(accepts))
    if accepts:
        return model(frames_in, geometry=geometry)
    return model(frames_in)


def _to_nchw(tensor):
    """Ensure image-like tensors are [B, C, H, W]."""
    if tensor.dim() == 3:
        return tensor.unsqueeze(1)
    return tensor


def _resize_to_hw(tensor, target_hw, mode):
    """Resize only when needed to avoid unnecessary interpolation work."""
    if tensor.shape[-2:] == target_hw:
        return tensor
    if mode == "nearest":
        return F.interpolate(tensor, size=target_hw, mode=mode)
    return F.interpolate(tensor, size=target_hw, mode=mode, align_corners=False)


def _build_generator(cfg, device):
    """Instantiate the configured generator family."""
    model_cfg = cfg.get("model", {}) or {}
    train_cfg = cfg.get("train", {}) or {}
    model_type = str(model_cfg.get("type", "default")).strip().lower()
    in_ch = _resolve_model_input_channels(cfg)

    if model_type == "physics_gain":
        return PhysicsGainGenerator(in_ch=in_ch, base=32).to(device)
    if model_type == "geogain":
        return GeoGainNet(
            in_ch=in_ch,
            win=model_cfg.get("win", cfg.get("data", {}).get("win", 5)),
            base_ch=model_cfg.get("base_ch", 24),
            width_mult=float(model_cfg.get("width_mult", 1.0)),
            gain_min=float(train_cfg.get("gain_min", 0.6)),
            gain_max=float(train_cfg.get("gain_max", 1.6)),
            tgc_geometry=str(train_cfg.get("tgc_geometry", "linear")),
            strict_gain_path=bool(train_cfg.get("strict_gain_path", True)),
            profile_bins=int(train_cfg.get("gain_profile_bins", 8)),
            residual_downsample=int(train_cfg.get("gain_residual_downsample", 8)),
            log_gain_min=float(train_cfg.get("gain_log_min", -0.6)),
            log_gain_max=float(train_cfg.get("gain_log_max", 0.6)),
            residual_log_gain_max=float(train_cfg.get("gain_residual_log_max", 0.20)),
            non_strict_refine=bool(train_cfg.get("gain_non_strict_refine", False)),
            refine_scale=float(train_cfg.get("gain_refine_scale", 0.02)),
            curved_mask_quantile=float(train_cfg.get("curved_mask_quantile", 0.08)),
            curved_mask_smooth_kernel=int(train_cfg.get("curved_mask_smooth_kernel", 7)),
            curved_mask_min_threshold=float(train_cfg.get("curved_mask_min_threshold", 1.0 / 255.0)),
            curved_mask_dilate_kernel=int(train_cfg.get("curved_mask_dilate_kernel", 5)),
            curved_mask_erode_kernel=int(train_cfg.get("curved_mask_erode_kernel", 3)),
        ).to(device)
    if model_type == "pix2pix":
        if Pix2PixGenerator is None:
            raise RuntimeError("pix2pix generator requested but models/pix2pix.py is unavailable.")
        pix_cfg = cfg.get("pix2pix", {}) or {}
        return Pix2PixGenerator(
            in_ch=in_ch,
            out_ch=1,
            ngf=pix_cfg.get("ngf", 64),
            bilinear=pix_cfg.get("bilinear", True),
            predict_residual=pix_cfg.get("predict_residual", True),
            residual_scale=pix_cfg.get("residual_scale", 0.2),
        ).to(device)
    return Generator(
        in_ch=in_ch,
        base=model_cfg["base_ch"],
        win=model_cfg["win"],
        heads=model_cfg["heads"],
        dim_attn=model_cfg["dim_attn"],
    ).to(device)


def _load_checkpoint_if_available(model, ckpt, device):
    if ckpt is None or not os.path.isfile(ckpt):
        return
    state = torch.load(ckpt, map_location=device)
    # Supports both {"G": state_dict, ...} and plain state_dict files.
    if isinstance(state, dict) and "G" in state:
        model.load_state_dict(state["G"], strict=False)
    else:
        model.load_state_dict(state, strict=False)


def _safe_mean(values):
    return sum(values) / max(len(values), 1)


@torch.no_grad()
def evaluate(cfg, data_root, ckpt, device):
    """
    Build dataset and model, optionally load a checkpoint, compute metrics.

    Returns a dict with mean reconstruction and anatomy metrics.
    """
    # Dataset: same WindowDataset used in training
    ds = WindowDataset(
        data_root,
        split=cfg["data"]["split_val"],
        win=cfg["data"]["win"],
        H=cfg["data"]["height"],
        W=cfg["data"]["width"],
        degrade_cfg=cfg["degrade"],
        identity_prob=cfg["data"]["synth_identity_prob"],
    )
    ld = DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=cfg["train"]["num_workers"]
    )

    # Model
    G = _build_generator(cfg, device)
    G.eval()

    # Optional checkpoint
    _load_checkpoint_if_available(G, ckpt, device)

    # Loop
    eval_cfg = cfg.get("val", {}) or {}
    anatomy_weight_edges = bool(eval_cfg.get("anatomy_weight_edges", True))
    anatomy_nmi_mode = str(eval_cfg.get("anatomy_nmi_mode", "gradient")).strip().lower()
    if anatomy_nmi_mode not in ("intensity", "gradient"):
        anatomy_nmi_mode = "gradient"
    anatomy_nmi_bins = max(8, int(eval_cfg.get("anatomy_nmi_bins", eval_cfg.get("eval_hist_bins", 64))))
    anatomy_eps = max(1e-12, float(eval_cfg.get("anatomy_eps", 1e-6)))
    anatomy_mask_mode = str(eval_cfg.get("anatomy_mask_mode", "gradient_union")).strip().lower()
    anatomy_edge_quantile = float(eval_cfg.get("anatomy_edge_quantile", 0.75))
    anatomy_mask_dilate_kernel = int(eval_cfg.get("anatomy_mask_dilate_kernel", 5))

    l1_list, ssim_list = [], []
    anatomy_gradcorr_pred_good_list, anatomy_gradcorr_pred_bad_list = [], []
    anatomy_nmi_pred_good_list, anatomy_nmi_pred_bad_list = [], []
    for batch in tqdm(ld, desc="eval"):
        frames = batch["frames"].to(device)  # [1,T,1,H,W] clean window
        bad_center = batch["bad_center"].to(device)  # [1,1,H,W] degraded center
        good_center = batch["good_center"].to(device)  # [1,1,H,W] clean center

        # Build generator input: inject degraded center
        frames_in = _build_generator_input(frames, bad_center, cfg)

        # Predict enhanced center
        geometry = _prepare_geometry_inputs(cfg, batch, bad_center, frames_in.shape[-2:])
        pred, _ = _extract_pred_and_aux(_forward_with_geometry(G, frames_in, geometry=geometry))
        pred = _to_nchw(pred)

        # Keep all references at prediction resolution for fair per-pixel comparisons.
        bad_eval = _resize_to_hw(_to_nchw(bad_center), pred.shape[-2:], mode="bilinear")
        good_eval = _resize_to_hw(_to_nchw(good_center), pred.shape[-2:], mode="bilinear")

        eval_mask = None
        if "degrade_gt_mask" in batch and torch.is_tensor(batch["degrade_gt_mask"]):
            eval_mask = batch["degrade_gt_mask"].to(device=device, dtype=pred.dtype)
            eval_mask = _resize_to_hw(_to_nchw(eval_mask), pred.shape[-2:], mode="nearest").clamp(0.0, 1.0)

        # Anatomy focus mask highlights structure-rich regions to reduce background dominance.
        anatomy_mask = anatomy_focus_mask(
            bad_eval,
            good_eval,
            mask=eval_mask,
            mode=anatomy_mask_mode,
            edge_quantile=anatomy_edge_quantile,
            dilate_kernel=anatomy_mask_dilate_kernel,
            eps=anatomy_eps,
        )

        # Metrics
        l1 = F.l1_loss(pred, good_eval).item()
        ssim = ssim_fn(pred, good_eval).item()
        anatomy_pg = float(
            anatomy_gradcorr(
                pred,
                good_eval,
                mask=anatomy_mask,
                weight_edges=anatomy_weight_edges,
                eps=anatomy_eps,
            ).item()
        )
        anatomy_pb = float(
            anatomy_gradcorr(
                pred,
                bad_eval,
                mask=anatomy_mask,
                weight_edges=anatomy_weight_edges,
                eps=anatomy_eps,
            ).item()
        )
        anatomy_nmi_pg = float(
            anatomy_nmi(
                pred,
                good_eval,
                mask=anatomy_mask,
                bins=anatomy_nmi_bins,
                mode=anatomy_nmi_mode,
                eps=anatomy_eps,
            ).item()
        )
        anatomy_nmi_pb = float(
            anatomy_nmi(
                pred,
                bad_eval,
                mask=anatomy_mask,
                bins=anatomy_nmi_bins,
                mode=anatomy_nmi_mode,
                eps=anatomy_eps,
            ).item()
        )
        l1_list.append(l1)
        ssim_list.append(ssim)
        anatomy_gradcorr_pred_good_list.append(anatomy_pg)
        anatomy_gradcorr_pred_bad_list.append(anatomy_pb)
        anatomy_nmi_pred_good_list.append(anatomy_nmi_pg)
        anatomy_nmi_pred_bad_list.append(anatomy_nmi_pb)

    # Reduce
    mean_l1 = _safe_mean(l1_list)
    mean_ssim = _safe_mean(ssim_list)
    mean_anatomy_gradcorr_good = _safe_mean(anatomy_gradcorr_pred_good_list)
    mean_anatomy_gradcorr_bad = _safe_mean(anatomy_gradcorr_pred_bad_list)
    mean_anatomy_nmi_good = _safe_mean(anatomy_nmi_pred_good_list)
    mean_anatomy_nmi_bad = _safe_mean(anatomy_nmi_pred_bad_list)
    # Keep legacy aliases to avoid breaking downstream dashboards/scripts.
    return {
        "L1": mean_l1,
        "SSIM": mean_ssim,
        "AnatomyGradCorr": mean_anatomy_gradcorr_bad,
        "AnatomyNMI": mean_anatomy_nmi_bad,
        "AnatomyGradCorr_Input": mean_anatomy_gradcorr_bad,
        "AnatomyGradCorr_Target": mean_anatomy_gradcorr_good,
        "AnatomyNMI_Input": mean_anatomy_nmi_bad,
        "AnatomyNMI_Target": mean_anatomy_nmi_good,
        "AnatomyGradCorr_PredGood": mean_anatomy_gradcorr_good,
        "AnatomyGradCorr_PredBad": mean_anatomy_gradcorr_bad,
        "AnatomyNMI_PredGood": mean_anatomy_nmi_good,
        "AnatomyNMI_PredBad": mean_anatomy_nmi_bad,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cfg",
        type=str,
        default="config/default.yaml",
        help="YAML config used for data/model settings.",
    )
    ap.add_argument(
        "--data_root", type=str, default=None, help="Override cfg.data.root."
    )
    ap.add_argument(
        "--ckpt", type=str, default=None, help="Optional generator checkpoint to load."
    )
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="cpu or cuda. Default picks automatically.",
    )
    args = ap.parse_args()

    # Load config
    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)
    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root

    # Device
    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device(
            cfg["device"]
            if torch.cuda.is_available() and cfg["device"] == "cuda"
            else "cpu"
        )

    # Evaluate
    metrics = evaluate(cfg, cfg["data"]["root"], args.ckpt, device)
    print(f"Mean L1:   {metrics['L1']:.6f}")
    print(f"Mean SSIM: {metrics['SSIM']:.6f}")
    print(f"Mean AnatomyGradCorr (pred vs good): {metrics['AnatomyGradCorr_PredGood']:.6f}")
    print(f"Mean AnatomyGradCorr (pred vs bad):  {metrics['AnatomyGradCorr_PredBad']:.6f}")
    print(f"Mean AnatomyNMI (pred vs good):      {metrics['AnatomyNMI_PredGood']:.6f}")
    print(f"Mean AnatomyNMI (pred vs bad):       {metrics['AnatomyNMI_PredBad']:.6f}")


if __name__ == "__main__":
    main()
