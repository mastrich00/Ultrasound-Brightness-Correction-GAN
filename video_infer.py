"""CLI for full-video low-flicker ultrasound enhancement."""

from __future__ import annotations

import argparse
from typing import Optional

import torch

from video_pipeline import (
    PostprocessOptions,
    StabilizationOptions,
    decode_video_to_gray_frames,
    load_model_from_checkpoint,
    process_full_video,
    save_video_summary_json,
    write_gray_video,
)


def _parse_device(device_arg: str) -> torch.device:
    """Resolve CLI device selection into a concrete torch device."""
    dev = (device_arg or "auto").strip().lower()
    if dev == "cpu":
        return torch.device("cpu")
    if dev == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the CLI argument parser."""
    ap = argparse.ArgumentParser(description="Run full-video enhancement with temporal gain stabilization.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt/.pth).")
    ap.add_argument("--input-video", type=str, required=True, help="Path to input video.")
    ap.add_argument("--output-video", type=str, required=True, help="Path to corrected output video.")

    ap.add_argument("--prefer-ema", action="store_true", help="Prefer EMA weights from checkpoint when available.")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Inference device.")
    ap.add_argument("--batch-size", type=int, default=8, help="Window batch size.")
    ap.add_argument("--win", type=int, default=5, help="Temporal window size (odd).")
    ap.add_argument("--codec", type=str, default="mp4v", help="Preferred output FOURCC codec.")
    ap.add_argument("--fps-override", type=float, default=0.0, help="Override output FPS (<=0 keeps input FPS).")

    ap.add_argument("--gain-amp", type=float, default=1.0, help="Gain amplitude postprocess factor.")
    ap.add_argument("--gain-gamma", type=float, default=1.0, help="Gain gamma postprocess factor.")
    ap.add_argument("--blend-to-gain", type=float, default=0.35, help="Blend final output toward gain-only path.")
    ap.add_argument("--suppress-residual", action="store_true", help="Suppress additive residual branch in postprocess.")

    ap.add_argument("--disable-stabilization", action="store_true", help="Disable temporal gain stabilization.")
    ap.add_argument("--alpha-min", type=float, default=0.12, help="Min adaptive EMA alpha.")
    ap.add_argument("--alpha-max", type=float, default=0.65, help="Max adaptive EMA alpha.")
    ap.add_argument("--alpha-base", type=float, default=0.30, help="Base adaptive EMA alpha.")
    ap.add_argument("--motion-sensitivity", type=float, default=8.0, help="Alpha increase per unit motion.")
    ap.add_argument("--stabilize-gain-min", type=float, default=0.25, help="Lower gain clip for stabilization.")
    ap.add_argument("--stabilize-gain-max", type=float, default=4.0, help="Upper gain clip for stabilization.")
    ap.add_argument("--profile-kernel", type=int, default=9, help="Depth-profile smoothing kernel for summary metrics.")

    ap.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to sidecar JSON summary (temporal metrics + metadata).",
    )
    return ap


def _print_progress(done: int, total: int, phase: str) -> bool:
    """Progress callback used by process_full_video."""
    total = max(1, int(total))
    pct = 100.0 * float(done) / float(total)
    print(f"\r[{phase}] {done}/{total} ({pct:5.1f}%)", end="", flush=True)
    if done >= total:
        print("")
    return True


def _build_postprocess_options(args: argparse.Namespace) -> PostprocessOptions:
    """Translate CLI args to postprocessing options."""
    return PostprocessOptions(
        gain_amp=float(args.gain_amp),
        gain_gamma=float(args.gain_gamma),
        blend_to_gain=float(args.blend_to_gain),
        suppress_residual=bool(args.suppress_residual),
    )


def _build_stabilization_options(args: argparse.Namespace) -> StabilizationOptions:
    """Translate CLI args to temporal stabilization options."""
    return StabilizationOptions(
        enabled=not bool(args.disable_stabilization),
        alpha_min=float(args.alpha_min),
        alpha_max=float(args.alpha_max),
        alpha_base=float(args.alpha_base),
        motion_sensitivity=float(args.motion_sensitivity),
        gain_min=float(args.stabilize_gain_min),
        gain_max=float(args.stabilize_gain_max),
        profile_kernel=int(args.profile_kernel),
    )


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = _parse_device(args.device)

    # 1) Load model and capture checkpoint metadata needed for inference setup/reporting.
    model, model_meta = load_model_from_checkpoint(
        args.checkpoint,
        prefer_ema=bool(args.prefer_ema),
        device=device,
    )
    model_in_ch = int(model_meta.get("in_ch", 1))
    print(
        f"Loaded model: kind={model_meta.get('model_kind')} in_ch={model_in_ch} "
        f"weights={model_meta.get('state_source')} device={device.type}"
    )

    # 2) Decode full input video into grayscale uint8 frames.
    frames_u8, input_fps = decode_video_to_gray_frames(args.input_video)
    print(f"Decoded video: frames={len(frames_u8)} fps={input_fps:.3f}")

    post = _build_postprocess_options(args)
    stab = _build_stabilization_options(args)

    # 3) Run batched temporal-window inference + optional temporal stabilization.
    output = process_full_video(
        model=model,
        frames=frames_u8,
        model_in_ch=model_in_ch,
        postprocess=post,
        stabilization=stab,
        batch_size=max(1, int(args.batch_size)),
        win=int(args.win),
        device=device,
        progress_callback=_print_progress,
    )

    # 4) Write enhanced grayscale video using input FPS unless explicitly overridden.
    fps_override = float(args.fps_override)
    out_fps = fps_override if fps_override > 0 else float(input_fps)
    codec_used = write_gray_video(
        args.output_video,
        output.prediction_stabilized,
        fps=out_fps,
        codec=args.codec,
    )

    print(f"Saved corrected video: {args.output_video} (codec={codec_used}, fps={out_fps:.3f})")
    before = output.temporal_before
    after = output.temporal_after
    print(
        "Temporal metrics: "
        f"mad {before.get('temporal_mad_mean', float('nan')):.6f} -> {after.get('temporal_mad_mean', float('nan')):.6f}, "
        f"profile {before.get('temporal_profile_l1_mean', float('nan')):.6f} -> "
        f"{after.get('temporal_profile_l1_mean', float('nan')):.6f}"
    )

    # 5) Optionally persist a sidecar summary for downstream QA/reporting.
    if args.summary_json:
        save_video_summary_json(
            args.summary_json,
            input_video=args.input_video,
            output_video=args.output_video,
            frame_count=int(output.prediction_stabilized.shape[0]),
            fps=float(out_fps),
            model_meta=model_meta,
            postprocess=post,
            stabilization=stab,
            output=output,
            codec_used=codec_used,
        )
        print(f"Saved summary JSON: {args.summary_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
