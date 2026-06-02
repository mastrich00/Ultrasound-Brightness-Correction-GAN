import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from models.generator import PhysicsGainGenerator


def _write_gray_video(path: Path, frames: np.ndarray, fps: float = 15.0) -> None:
    h, w = int(frames.shape[1]), int(frames.shape[2])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), float(fps), (w, h), True)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open test writer: {path}")
    try:
        for idx in range(frames.shape[0]):
            gray = np.clip(frames[idx], 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()


def _read_frame_count_and_size(path: Path) -> tuple[int, tuple[int, int]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    count = 0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    return count, (h, w)


def test_video_infer_cli_writes_video_and_summary(tmp_path) -> None:
    n, h, w = 10, 48, 64
    yy = np.linspace(30, 180, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 20, w, dtype=np.float32)[None, :]
    base = np.clip(yy + xx, 0, 255)
    frames = []
    for i in range(n):
        flicker = 1.0 + (0.15 if i % 2 == 0 else -0.12)
        frame = np.clip(base * flicker, 0, 255).astype(np.uint8)
        frames.append(frame)
    frames_np = np.stack(frames, axis=0)

    in_video = tmp_path / "input.avi"
    out_video = tmp_path / "output.avi"
    summary_json = tmp_path / "summary.json"
    ckpt = tmp_path / "ckpt.pt"
    _write_gray_video(in_video, frames_np, fps=15.0)

    model = PhysicsGainGenerator(in_ch=1, base=32).eval()
    torch.save({"G": model.state_dict(), "generator_type": "physics_gain", "epoch": 1}, ckpt)

    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "video_infer.py"),
            "--checkpoint",
            str(ckpt),
            "--input-video",
            str(in_video),
            "--output-video",
            str(out_video),
            "--summary-json",
            str(summary_json),
            "--device",
            "cpu",
            "--batch-size",
            "2",
            "--win",
            "5",
            "--codec",
            "MJPG",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.returncode == 0
    assert out_video.exists()
    assert summary_json.exists()

    in_count, in_size = _read_frame_count_and_size(in_video)
    out_count, out_size = _read_frame_count_and_size(out_video)
    assert out_count == in_count
    assert out_size == in_size

    with summary_json.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert "temporal_before" in payload
    assert "temporal_after" in payload
    assert "temporal_improvement" in payload
    assert payload["frame_count"] == in_count

