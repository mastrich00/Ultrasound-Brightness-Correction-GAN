from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from datasets.video_pairs import WindowDataset


def _write_seq(seq_dir: Path, values: list[int], size: int = 8) -> None:
    seq_dir.mkdir(parents=True, exist_ok=True)
    for idx, val in enumerate(values):
        img = np.full((size, size), int(val), dtype=np.uint8)
        ok = cv2.imwrite(str(seq_dir / f"f{idx:02d}.png"), img)
        assert ok


def _build_paired_dataset(tmp_path: Path, mode: str, p_bad: float, split: str = "train") -> WindowDataset:
    root = tmp_path / "derived"
    good_seq = root / "windows" / split / "good" / "scene_001" / "seq_00000"
    bad_seq = root / "windows" / split / "bad" / "scene_001" / "seq_00000"

    good_vals = [10, 20, 30, 40, 50]
    bad_vals = [110, 120, 130, 140, 150]
    _write_seq(good_seq, good_vals)
    _write_seq(bad_seq, bad_vals)

    return WindowDataset(
        data_root=str(root),
        split=split,
        win=5,
        H=8,
        W=8,
        degrade_cfg={"enabled": False},
        identity_prob=0.0,
        augment_cfg={},
        register_pairs=False,
        paired_neighbor_mode=mode,
        paired_bad_neighbor_prob=p_bad,
    )


def test_paired_neighbor_mode_good_uses_good_window(tmp_path: Path) -> None:
    ds = _build_paired_dataset(tmp_path, mode="good", p_bad=0.0, split="train")
    sample = ds[0]
    frames = sample["frames"]  # [T,1,H,W]
    bad_center = sample["bad_center"]  # [1,H,W]
    good_center = sample["good_center"]  # [1,H,W]

    assert np.isclose(float(frames[0].mean().item()), 10.0 / 255.0, atol=1e-6)
    assert np.isclose(float(frames[4].mean().item()), 50.0 / 255.0, atol=1e-6)
    assert np.isclose(float(good_center.mean().item()), 30.0 / 255.0, atol=1e-6)
    assert np.isclose(float(bad_center.mean().item()), 130.0 / 255.0, atol=1e-6)


def test_paired_neighbor_mode_bad_uses_bad_window(tmp_path: Path) -> None:
    ds = _build_paired_dataset(tmp_path, mode="bad", p_bad=1.0, split="train")
    sample = ds[0]
    frames = sample["frames"]  # [T,1,H,W]
    bad_center = sample["bad_center"]  # [1,H,W]
    good_center = sample["good_center"]  # [1,H,W]

    assert np.isclose(float(frames[0].mean().item()), 110.0 / 255.0, atol=1e-6)
    assert np.isclose(float(frames[4].mean().item()), 150.0 / 255.0, atol=1e-6)
    assert np.isclose(float(good_center.mean().item()), 30.0 / 255.0, atol=1e-6)
    assert np.isclose(float(bad_center.mean().item()), 130.0 / 255.0, atol=1e-6)


def test_paired_neighbor_mode_mixed_extremes_follow_probability(tmp_path: Path) -> None:
    ds_good = _build_paired_dataset(tmp_path / "g", mode="mixed", p_bad=0.0, split="train")
    ds_bad = _build_paired_dataset(tmp_path / "b", mode="mixed", p_bad=1.0, split="train")

    s_good = ds_good[0]
    s_bad = ds_bad[0]
    assert np.isclose(float(s_good["frames"][0].mean().item()), 10.0 / 255.0, atol=1e-6)
    assert np.isclose(float(s_bad["frames"][0].mean().item()), 110.0 / 255.0, atol=1e-6)


def test_paired_neighbor_mode_mixed_is_deterministic_for_val_split(tmp_path: Path) -> None:
    ds = _build_paired_dataset(tmp_path, mode="mixed", p_bad=0.5, split="val")
    s0 = ds[0]["frames"][0].mean().item()
    s1 = ds[0]["frames"][0].mean().item()
    assert np.isclose(float(s0), float(s1), atol=1e-8)
