import numpy as np
import torch

from video_pipeline import (
    StabilizationOptions,
    _alpha_from_motion,
    _build_window_indices,
    _compute_motion_mean_abs_diff,
    compute_temporal_metrics,
    infer_video_frames,
    stabilize_video_predictions,
)


class _DummyNoAuxModel(torch.nn.Module):
    def forward(self, frames):
        center = frames[:, frames.shape[1] // 2, :1]
        return (center * 1.25).clamp(0.0, 1.0)


def test_window_indices_edge_padding_short_clip() -> None:
    idx = _build_window_indices(frame_count=3, win=5)
    assert idx.shape == (3, 5)
    assert idx[0].tolist() == [0, 0, 0, 1, 2]
    assert idx[1].tolist() == [0, 0, 1, 2, 2]
    assert idx[2].tolist() == [0, 1, 2, 2, 2]


def test_stabilizer_reduces_temporal_mad_for_flicker_sequence() -> None:
    rng = np.random.default_rng(12)
    n, h, w = 12, 48, 48
    base = np.clip(0.35 + 0.15 * rng.standard_normal((h, w)), 0.05, 0.9).astype(np.float32)
    input_frames = np.stack([base for _ in range(n)], axis=0)

    gains = np.array([0.75 if i % 2 == 0 else 1.25 for i in range(n)], dtype=np.float32)
    gain_raw = np.repeat(gains[:, None, None], h, axis=1)
    gain_raw = np.repeat(gain_raw, w, axis=2)
    pred_frames = np.clip(input_frames * gain_raw, 0.0, 1.0).astype(np.float32)

    before = compute_temporal_metrics(pred_frames)
    pred_stable, _, _, _ = stabilize_video_predictions(
        input_frames,
        pred_frames,
        gain_raw,
        options=StabilizationOptions(
            enabled=True,
            alpha_min=0.05,
            alpha_max=0.30,
            alpha_base=0.10,
            motion_sensitivity=1.0,
            gain_min=0.25,
            gain_max=4.0,
        ),
    )
    after = compute_temporal_metrics(pred_stable)
    assert after["temporal_mad_mean"] < before["temporal_mad_mean"]


def test_adaptive_alpha_increases_with_higher_motion() -> None:
    rng = np.random.default_rng(3)
    h, w = 32, 32
    low = np.stack([np.full((h, w), 0.4, dtype=np.float32) for _ in range(8)], axis=0)
    high = np.stack(
        [
            np.clip(0.4 + (0.2 if (i % 2 == 0) else -0.2) + 0.05 * rng.standard_normal((h, w)), 0.0, 1.0).astype(
                np.float32
            )
            for i in range(8)
        ],
        axis=0,
    )

    opts = StabilizationOptions(alpha_min=0.1, alpha_max=0.8, alpha_base=0.2, motion_sensitivity=8.0)
    low_alpha = _alpha_from_motion(_compute_motion_mean_abs_diff(low), opts)
    high_alpha = _alpha_from_motion(_compute_motion_mean_abs_diff(high), opts)
    assert float(np.mean(high_alpha)) > float(np.mean(low_alpha))


def test_infer_video_frames_fallback_gain_without_aux() -> None:
    model = _DummyNoAuxModel().eval()
    frames = []
    for idx in range(6):
        frame = np.full((24, 24), 40 + idx * 10, dtype=np.uint8)
        frames.append(frame)

    input_f, pred_raw, pred_final, gain_raw = infer_video_frames(
        model=model,
        frames=frames,
        model_in_ch=1,
        batch_size=3,
        win=5,
        device=torch.device("cpu"),
    )

    assert input_f.shape == pred_raw.shape == pred_final.shape == gain_raw.shape
    assert input_f.shape[0] == len(frames)
    assert np.isfinite(gain_raw).all()
    assert float(gain_raw.mean()) > 0.0

