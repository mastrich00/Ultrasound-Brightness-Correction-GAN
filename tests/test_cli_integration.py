from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import pandas as pd
import numpy as np

from tgc_metrics import REQUIRED_CSV_COLUMNS


def test_cli_integration_produces_csv_and_json(tmp_path) -> None:
    frames_dir = tmp_path / "frames"
    ref_dir = tmp_path / "ref_frames"
    frames_dir.mkdir()
    ref_dir.mkdir()

    for idx in range(10):
        base = np.linspace(40, 180, 64, dtype=np.uint8)[:, None]
        frame = np.repeat(base, 64, axis=1)
        cv2.circle(frame, (32, 18 + (idx % 5)), 8, 5, -1)
        out_path = frames_dir / f"frame_{idx:03d}.png"
        ok = cv2.imwrite(str(out_path), frame)
        assert ok
        ref_frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.5, sigmaY=1.5)
        ok_ref = cv2.imwrite(str(ref_dir / f"frame_{idx:03d}.png"), ref_frame)
        assert ok_ref

    csv_path = tmp_path / "metrics.csv"
    json_path = tmp_path / "metrics.json"
    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "tgc_eval.py"),
            "--frames-dir",
            str(frames_dir),
            "--ref-frames-dir",
            str(ref_dir),
            "--output-csv",
            str(csv_path),
            "--output-json",
            str(json_path),
            "--compute-kid",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.returncode == 0
    assert csv_path.exists()
    assert json_path.exists()

    df = pd.read_csv(csv_path)
    for col in REQUIRED_CSV_COLUMNS:
        assert col in df.columns

    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    assert "aggregate_mean" in payload
    assert "distribution_metrics" in payload
    assert "kid" in payload["distribution_metrics"]
    assert payload["clip"]["frame_count"] == 10
    assert "ref_nmi" in payload["aggregate_mean"]
    assert "ref_cwssim" in payload["aggregate_mean"]
    assert "ref_hist_wasserstein_depth_mean" in payload["aggregate_mean"]
