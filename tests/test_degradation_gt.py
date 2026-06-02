from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import torch

import train as train_mod
from datasets.video_pairs import WindowDataset, _apply_window_augmentations
from train import (
    _compute_reconstruction_and_gain_losses,
    save_gain_gt_comparison_visuals,
    save_paired_quality_comparison_visuals,
    save_paired_quality_diff_boxplot,
)


def _write_seq(seq_dir: Path, win: int, value: int) -> None:
    seq_dir.mkdir(parents=True, exist_ok=True)
    img = np.full((16, 16), value, dtype=np.uint8)
    for i in range(win):
        ok = cv2.imwrite(str(seq_dir / f"f{i:02d}.png"), img)
        assert ok


def test_window_dataset_loads_optional_degradation_gt(tmp_path: Path) -> None:
    root = tmp_path / "data"
    win = 5
    good_seq = root / "windows" / "train" / "good" / "videoA" / "seq_00000"
    bad_seq = root / "windows" / "train" / "bad" / "videoA" / "seq_00000"
    gt_dir = root / "windows" / "train" / "degrade_gt" / "videoA" / "seq_00000"
    _write_seq(good_seq, win=win, value=120)
    _write_seq(bad_seq, win=win, value=100)
    gt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(gt_dir / "center.npz"),
        gain=np.full((16, 16), 1.2, dtype=np.float16),
        delta=np.full((16, 16), -0.08, dtype=np.float16),
        mask=np.ones((16, 16), dtype=np.float16),
    )

    ds = WindowDataset(
        data_root=str(root),
        split="train",
        win=win,
        H=16,
        W=16,
        degrade_cfg={"enabled": False},
        augment_cfg={"enabled": False},
        register_pairs=False,
    )
    sample = ds[0]
    assert "degrade_gt_gain" in sample
    assert "degrade_gt_delta" in sample
    assert "degrade_gt_mask" in sample
    assert tuple(sample["degrade_gt_gain"].shape) == (1, 16, 16)
    assert tuple(sample["degrade_gt_delta"].shape) == (1, 16, 16)
    assert tuple(sample["degrade_gt_mask"].shape) == (1, 16, 16)
    assert "degrade_gt_depth" not in sample
    assert "degrade_gt_apex_xy" not in sample


def test_window_dataset_loads_optional_curved_metadata_from_degradation_gt(tmp_path: Path) -> None:
    root = tmp_path / "data"
    win = 5
    good_seq = root / "windows" / "train" / "good" / "videoA" / "seq_00000"
    bad_seq = root / "windows" / "train" / "bad" / "videoA" / "seq_00000"
    gt_dir = root / "windows" / "train" / "degrade_gt" / "videoA" / "seq_00000"
    _write_seq(good_seq, win=win, value=120)
    _write_seq(bad_seq, win=win, value=100)
    gt_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(gt_dir / "center.npz"),
        gain=np.full((16, 16), 1.2, dtype=np.float16),
        delta=np.full((16, 16), -0.08, dtype=np.float16),
        mask=np.ones((16, 16), dtype=np.float16),
        depth=np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16),
        apex_xy=np.asarray([8.0, -3.0], dtype=np.float32),
    )

    ds = WindowDataset(
        data_root=str(root),
        split="train",
        win=win,
        H=16,
        W=16,
        degrade_cfg={"enabled": False},
        augment_cfg={"enabled": False},
        register_pairs=False,
    )
    sample = ds[0]
    assert "degrade_gt_depth" in sample
    assert "degrade_gt_apex_xy" in sample
    assert tuple(sample["degrade_gt_depth"].shape) == (1, 16, 16)
    assert tuple(sample["degrade_gt_apex_xy"].shape) == (2,)


def test_window_dataset_without_gt_keeps_backward_contract(tmp_path: Path) -> None:
    root = tmp_path / "data"
    win = 5
    good_seq = root / "windows" / "train" / "good" / "videoA" / "seq_00000"
    bad_seq = root / "windows" / "train" / "bad" / "videoA" / "seq_00000"
    _write_seq(good_seq, win=win, value=120)
    _write_seq(bad_seq, win=win, value=100)

    ds = WindowDataset(
        data_root=str(root),
        split="train",
        win=win,
        H=16,
        W=16,
        degrade_cfg={"enabled": False},
        augment_cfg={"enabled": False},
        register_pairs=False,
    )
    sample = ds[0]
    assert "degrade_gt_gain" not in sample
    assert "degrade_gt_delta" not in sample
    assert "degrade_gt_mask" not in sample


def test_gain_target_switches_to_degradation_gt_when_enabled() -> None:
    cfg = {
        "train": {
            "tgc_geometry": "linear",
            "use_degradation_gt": True,
            "l1_weight": 0.0,
            "ssim_weight": 0.0,
            "intensity_only": True,
            "gain_weight": 1.0,
            "gain_tv_weight": 0.0,
            "gain_tv_lateral_weight": 1.0,
            "gain_tv_depth_weight": 1.0,
            "gain_masked": False,
            "gain_target_depth_blend": 0.0,
            "gain_target_lowpass_kernel": 1,
            "gain_min": 0.0,
            "gain_max": 10.0,
        },
        "loss": {"patch_size": 8},
    }

    bad = torch.full((1, 1, 8, 8), 0.5)
    good = torch.full((1, 1, 8, 8), 1.0)  # ratio-derived target would be ~2.0
    enh = bad.clone()
    aux = {"gain": torch.ones_like(bad)}  # matches GT target below
    mask_norm = torch.ones_like(bad)

    degradation_gt = {
        "degrade_gt_gain": torch.ones_like(bad),
        "degrade_gt_mask": torch.ones_like(bad),
    }
    _, _, g_gain_with_gt, _ = _compute_reconstruction_and_gain_losses(
        cfg, enh, bad, good, aux, mask_norm, degradation_gt=degradation_gt
    )
    assert float(g_gain_with_gt.item()) < 1e-6

    cfg["train"]["use_degradation_gt"] = False
    _, _, g_gain_without_gt, _ = _compute_reconstruction_and_gain_losses(
        cfg, enh, bad, good, aux, mask_norm, degradation_gt=degradation_gt
    )
    assert float(g_gain_without_gt.item()) > 0.5


def test_paired_augment_disables_photometric_when_gt_present() -> None:
    frames = torch.full((5, 1, 16, 16), 0.6)
    bad_center = torch.full((1, 16, 16), 0.5)
    good_center = torch.full((1, 16, 16), 0.7)
    aux_maps = {
        "degrade_gt_gain": torch.full((1, 16, 16), 1.2),
        "degrade_gt_delta": torch.full((1, 16, 16), -0.1),
        "degrade_gt_mask": torch.ones((1, 16, 16)),
    }
    aug_cfg = {
        "enabled": True,
        "preserve_paired_good": True,
        "disable_paired_photometric_if_gt": True,
        "hflip_prob": 0.0,
        "translate_px": 0,
        "scale_min": 1.0,
        "scale_max": 1.0,
        "gain_min": 0.5,
        "gain_max": 0.5,
        "gamma_min": 1.0,
        "gamma_max": 1.0,
        "paired_per_frame_gain_std": 0.0,
        "paired_bad_gain_std": 0.0,
    }
    f2, b2, g2, aux2 = _apply_window_augmentations(
        frames,
        bad_center,
        good_center,
        aug_cfg,
        rng=42,
        sample_mode="paired",
        aux_maps=aux_maps,
    )
    assert torch.allclose(f2, frames)
    assert torch.allclose(b2, bad_center)
    assert torch.allclose(g2, good_center)
    assert torch.allclose(aux2["degrade_gt_gain"], aux_maps["degrade_gt_gain"])
    assert torch.allclose(aux2["degrade_gt_delta"], aux_maps["degrade_gt_delta"])
    assert torch.allclose(aux2["degrade_gt_mask"], aux_maps["degrade_gt_mask"])


def test_save_gain_gt_comparison_visuals_writes_maps_and_plots(tmp_path: Path) -> None:
    class _FakeGainModel:
        def eval(self):
            return self

        def __call__(self, frames_in):
            bad = frames_in[:, frames_in.shape[1] // 2]
            gain = torch.full_like(bad, 1.2)
            pred = (bad * gain).clamp(0.0, 1.0)
            return pred, {"gain": gain}

    cfg = {
        "train": {
            "tgc_geometry": "linear",
            "gain_min": 0.6,
            "gain_max": 1.6,
            "degradation_gt_vis_profile_bins": 16,
        }
    }
    H, W = 16, 16
    batch = {
        "frames": torch.full((1, 5, 1, H, W), 0.6),
        "bad_center": torch.full((1, 1, H, W), 0.5),
        "good_center": torch.full((1, 1, H, W), 0.6),
        "degrade_gt_gain": torch.full((1, 1, H, W), 1.1),
        "degrade_gt_delta": torch.full((1, 1, H, W), 0.05),
        "degrade_gt_mask": torch.ones((1, 1, H, W)),
    }
    loader = [batch]

    maps_out = tmp_path / "gain_gt_maps.png"
    plots_out = tmp_path / "gain_gt_plots.png"
    ok = save_gain_gt_comparison_visuals(
        cfg=cfg,
        epoch=1,
        loader=loader,
        G=_FakeGainModel(),
        device=torch.device("cpu"),
        maps_out_path=str(maps_out),
        plots_out_path=str(plots_out),
        num_samples=1,
        max_batches=1,
        verbose=True,
    )
    assert ok
    assert maps_out.exists()
    assert plots_out.exists()


def test_save_gain_gt_comparison_visuals_supports_test_context_epoch_none(tmp_path: Path) -> None:
    class _FakeGainModel:
        def eval(self):
            return self

        def __call__(self, frames_in):
            bad = frames_in[:, frames_in.shape[1] // 2]
            gain = torch.full_like(bad, 1.15)
            pred = (bad * gain).clamp(0.0, 1.0)
            return pred, {"gain": gain}

    cfg = {
        "train": {
            "tgc_geometry": "linear",
            "gain_min": 0.6,
            "gain_max": 1.6,
            "degradation_gt_vis_profile_bins": 16,
        }
    }
    H, W = 16, 16
    batch = {
        "frames": torch.full((1, 5, 1, H, W), 0.6),
        "bad_center": torch.full((1, 1, H, W), 0.5),
        "good_center": torch.full((1, 1, H, W), 0.6),
        "degrade_gt_gain": torch.full((1, 1, H, W), 1.1),
        "degrade_gt_delta": torch.full((1, 1, H, W), 0.05),
        "degrade_gt_mask": torch.ones((1, 1, H, W)),
    }
    loader = [batch]

    maps_out = tmp_path / "gain_gt_maps_test.png"
    plots_out = tmp_path / "gain_gt_plots_test.png"
    ok = save_gain_gt_comparison_visuals(
        cfg=cfg,
        epoch=None,
        loader=loader,
        G=_FakeGainModel(),
        device=torch.device("cpu"),
        maps_out_path=str(maps_out),
        plots_out_path=str(plots_out),
        num_samples=1,
        max_batches=1,
        verbose=True,
    )
    assert ok
    assert maps_out.exists()
    assert plots_out.exists()


def test_save_gain_gt_comparison_visuals_expands_test_grid_with_hflip_aug(tmp_path: Path) -> None:
    class _FakeGainModel:
        def eval(self):
            return self

        def __call__(self, frames_in):
            bad = frames_in[:, frames_in.shape[1] // 2]
            gain = torch.full_like(bad, 1.15)
            pred = (bad * gain).clamp(0.0, 1.0)
            return pred, {"gain": gain}

    cfg_base = {
        "train": {
            "tgc_geometry": "linear",
            "gain_min": 0.6,
            "gain_max": 1.6,
            "degradation_gt_vis_profile_bins": 16,
        }
    }
    cfg_aug = {
        "train": {
            "tgc_geometry": "linear",
            "gain_min": 0.6,
            "gain_max": 1.6,
            "degradation_gt_vis_profile_bins": 16,
            "degradation_gt_vis_test_aug_modes": ["hflip"],
        }
    }
    H, W = 16, 16
    batch = {
        "frames": torch.full((1, 5, 1, H, W), 0.6),
        "bad_center": torch.full((1, 1, H, W), 0.5),
        "good_center": torch.full((1, 1, H, W), 0.6),
        "degrade_gt_gain": torch.full((1, 1, H, W), 1.1),
        "degrade_gt_delta": torch.full((1, 1, H, W), 0.05),
        "degrade_gt_mask": torch.ones((1, 1, H, W)),
    }
    loader = [batch]

    maps_base = tmp_path / "gain_gt_maps_test_base.png"
    plots_base = tmp_path / "gain_gt_plots_test_base.png"
    maps_aug = tmp_path / "gain_gt_maps_test_aug.png"
    plots_aug = tmp_path / "gain_gt_plots_test_aug.png"

    ok_base = save_gain_gt_comparison_visuals(
        cfg=cfg_base,
        epoch=None,
        loader=loader,
        G=_FakeGainModel(),
        device=torch.device("cpu"),
        maps_out_path=str(maps_base),
        plots_out_path=str(plots_base),
        num_samples=2,
        max_batches=1,
        verbose=True,
        vis_split="test",
    )
    ok_aug = save_gain_gt_comparison_visuals(
        cfg=cfg_aug,
        epoch=None,
        loader=loader,
        G=_FakeGainModel(),
        device=torch.device("cpu"),
        maps_out_path=str(maps_aug),
        plots_out_path=str(plots_aug),
        num_samples=2,
        max_batches=1,
        verbose=True,
        vis_split="test",
    )
    assert ok_base
    assert ok_aug

    img_base = cv2.imread(str(maps_base), cv2.IMREAD_GRAYSCALE)
    img_aug = cv2.imread(str(maps_aug), cv2.IMREAD_GRAYSCALE)
    assert img_base is not None
    assert img_aug is not None
    assert img_aug.shape[1] > img_base.shape[1]


def test_resolve_degradation_gt_vis_aug_modes_supports_non_flip_aliases() -> None:
    cfg = {
        "train": {
            "degradation_gt_vis_test_aug_modes": [
                "horizontal",
                "rotate180",
                "translatex",
                "vertical_flip",
                "translatey",
            ]
        }
    }
    modes = train_mod._resolve_degradation_gt_vis_aug_modes(cfg, vis_split="test")
    assert modes == ["hflip", "rot180", "shiftx", "vflip", "shifty"]


def test_apply_degradation_gt_vis_aug_col_supports_rot180_and_shiftx() -> None:
    col = torch.arange(1 * 1 * 2 * 4, dtype=torch.float32).view(1, 1, 2, 4)

    rot_col, rot_tag = train_mod._apply_degradation_gt_vis_aug_col(col, "rot180")
    assert rot_tag == "r180"
    expected_rot = torch.tensor([[[[7.0, 6.0, 5.0, 4.0], [3.0, 2.0, 1.0, 0.0]]]])
    assert torch.equal(rot_col, expected_rot)

    shift_col, shift_tag = train_mod._apply_degradation_gt_vis_aug_col(col, "shiftx")
    assert shift_tag == "sx"
    assert shift_col.shape == col.shape
    assert not torch.equal(shift_col, col)


def test_save_paired_quality_comparison_visuals_writes_triplets_and_plots(tmp_path: Path) -> None:
    class _FakeEnhanceModel:
        def eval(self):
            return self

        def __call__(self, frames_in):
            bad = frames_in[:, frames_in.shape[1] // 2]
            pred = (bad * 1.15).clamp(0.0, 1.0)
            return pred, {}

    cfg = {
        "train": {
            "tgc_geometry": "linear",
        },
        "val": {
            "patch_eval_patches": 2,
        },
    }
    H, W = 16, 16
    batch = {
        "frames": torch.full((1, 5, 1, H, W), 0.6),
        "bad_center": torch.full((1, 1, H, W), 0.5),
        "good_center": torch.full((1, 1, H, W), 0.6),
    }
    loader = [batch]

    triplets_out = tmp_path / "paired_triplets.png"
    plots_out = tmp_path / "paired_metrics.png"
    ok = save_paired_quality_comparison_visuals(
        cfg=cfg,
        epoch=1,
        loader=loader,
        G=_FakeEnhanceModel(),
        device=torch.device("cpu"),
        triplets_out_path=str(triplets_out),
        plots_out_path=str(plots_out),
        num_samples=1,
        max_batches=1,
        verbose=True,
    )
    assert ok
    assert triplets_out.exists()
    assert plots_out.exists()


def test_save_paired_quality_diff_boxplot_writes_output(tmp_path: Path) -> None:
    class _FakeEnhanceModel:
        def eval(self):
            return self

        def __call__(self, frames_in):
            bad = frames_in[:, frames_in.shape[1] // 2]
            pred = (bad * 1.15).clamp(0.0, 1.0)
            return pred, {}

    cfg = {
        "train": {
            "tgc_geometry": "linear",
        },
        "test": {
            "patch_eval_patches": 2,
        },
    }
    H, W = 16, 16
    batch = {
        "frames": torch.full((2, 5, 1, H, W), 0.6),
        "bad_center": torch.full((2, 1, H, W), 0.5),
        "good_center": torch.full((2, 1, H, W), 0.6),
    }
    loader = [batch]

    out_path = tmp_path / "paired_metrics_diff_boxplot_test.png"
    out_path_faceted = tmp_path / "paired_metrics_diff_boxplot_test_faceted.png"
    out_path_relative = tmp_path / "paired_metrics_diff_boxplot_test_relative.png"
    out_path_relative_faceted = tmp_path / "paired_metrics_diff_boxplot_test_relative_faceted.png"
    ok = save_paired_quality_diff_boxplot(
        cfg=cfg,
        loader=loader,
        G=_FakeEnhanceModel(),
        device=torch.device("cpu"),
        out_path=str(out_path),
        out_path_faceted=str(out_path_faceted),
        out_path_relative=str(out_path_relative),
        out_path_relative_faceted=str(out_path_relative_faceted),
        eval_cfg_key="test",
        max_batches=0,
        verbose=True,
    )
    assert ok
    assert out_path.exists()
    assert out_path_faceted.exists()
    assert out_path_relative.exists()
    assert out_path_relative_faceted.exists()
    values_csv = tmp_path / "paired_metrics_diff_boxplot_test_values.csv"
    assert values_csv.exists()
    with values_csv.open("r", newline="", encoding="utf-8") as f_csv:
        reader = csv.DictReader(f_csv)
        required = {
            "split",
            "eval_cfg_key",
            "value_type",
            "metric",
            "sample_index",
            "value",
            "total_samples",
            "metric_direction",
            "bad_value",
            "enhanced_value",
            "signed_delta",
            "signed_rel_symmetric",
            "relative_formula",
        }
        assert required.issubset(set(reader.fieldnames or []))
        first = next(reader)
        assert first["metric_direction"] in {"higher", "lower"}
        assert "signed_rel =" in first["relative_formula"]
        float(first["signed_delta"])


def test_save_paired_quality_diff_boxplot_includes_fid_kid(tmp_path: Path, monkeypatch) -> None:
    class _FakeEnhanceModel:
        def eval(self):
            return self

        def __call__(self, frames_in):
            bad = frames_in[:, frames_in.shape[1] // 2]
            pred = (bad * 1.15).clamp(0.0, 1.0)
            return pred, {}

    calls = []

    def _fake_dist(generated_frames, ref_frames, compute_fid=True, compute_kid=False, **kwargs):
        calls.append((bool(compute_fid), bool(compute_kid), len(generated_frames), len(ref_frames)))
        mean_gen = float(np.mean(generated_frames[0])) if generated_frames else 0.0
        # Bad frames are darker than enhanced frames in this setup.
        if mean_gen < 140.0:
            return {"fid": 0.9, "kid": 0.3}
        return {"fid": 0.5, "kid": 0.1}

    monkeypatch.setattr(train_mod, "tgc_distribution_metrics", _fake_dist)

    from matplotlib.axes import Axes

    orig_boxplot = Axes.boxplot
    captured_labels = []

    def _spy_boxplot(self, *args, **kwargs):
        labels = kwargs.get("labels")
        if labels is not None:
            captured_labels.append(list(labels))
        return orig_boxplot(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "boxplot", _spy_boxplot)

    cfg = {
        "train": {
            "tgc_geometry": "linear",
            "paired_quality_dist_max_samples": 8,
        },
        "test": {
            "patch_eval_patches": 2,
        },
    }
    H, W = 16, 16
    batch = {
        "frames": torch.full((2, 5, 1, H, W), 0.6),
        "bad_center": torch.full((2, 1, H, W), 0.5),
        "good_center": torch.full((2, 1, H, W), 0.6),
    }
    loader = [batch]

    out_path = tmp_path / "paired_metrics_diff_boxplot_test.png"
    out_path_faceted = tmp_path / "paired_metrics_diff_boxplot_test_faceted.png"
    out_path_relative = tmp_path / "paired_metrics_diff_boxplot_test_relative.png"
    out_path_relative_faceted = tmp_path / "paired_metrics_diff_boxplot_test_relative_faceted.png"
    ok = save_paired_quality_diff_boxplot(
        cfg=cfg,
        loader=loader,
        G=_FakeEnhanceModel(),
        device=torch.device("cpu"),
        out_path=str(out_path),
        out_path_faceted=str(out_path_faceted),
        out_path_relative=str(out_path_relative),
        out_path_relative_faceted=str(out_path_relative_faceted),
        eval_cfg_key="test",
        max_batches=0,
        verbose=True,
    )

    assert ok
    assert len(calls) == 2
    assert all(fid and kid for fid, kid, _, _ in calls)
    assert any(("FID" in labels and "KID" in labels) for labels in captured_labels)
