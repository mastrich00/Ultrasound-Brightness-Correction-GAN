from __future__ import annotations

from pathlib import Path

import torch

from models.geogain import GeoGainNet
from video_pipeline import load_model_from_checkpoint


def test_video_pipeline_loads_geogain_checkpoint(tmp_path: Path) -> None:
    model = GeoGainNet(in_ch=1, win=5, base_ch=16, width_mult=0.75, profile_bins=32).eval()
    ckpt = tmp_path / "geogain_ckpt.pt"
    torch.save({"G": model.state_dict(), "generator_type": "geogain", "epoch": 3}, ckpt)

    loaded, meta = load_model_from_checkpoint(
        str(ckpt),
        prefer_ema=False,
        device=torch.device("cpu"),
    )
    assert meta.get("model_kind") == "geogain"
    assert int(meta.get("in_ch", 0)) == 1

    frames = torch.rand(1, 5, 1, 32, 32)
    pred, aux = loaded(frames)
    assert tuple(pred.shape) == (1, 1, 32, 32)
    assert "gain" in aux


def test_video_pipeline_geogain_loader_ignores_stale_width_mult_sidecar(tmp_path: Path) -> None:
    model = GeoGainNet(in_ch=2, win=5, base_ch=32, width_mult=0.75, profile_bins=32).eval()
    run_dir = tmp_path / "runs" / "expA"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "ckpt.pt"
    torch.save({"G": model.state_dict(), "generator_type": "geogain", "epoch": 3}, ckpt)

    # Deliberately stale/mismatched sidecar that would produce stem=16 if trusted directly.
    (run_dir / "config_used.yaml").write_text(
        "\n".join(
            [
                "model:",
                "  win: 5",
                "  base_ch: 24",
                "  width_mult: 0.75",
                "train:",
                "  tgc_geometry: linear",
                "  strict_gain_path: true",
            ]
        ),
        encoding="utf-8",
    )

    loaded, meta = load_model_from_checkpoint(
        str(ckpt),
        prefer_ema=False,
        device=torch.device("cpu"),
    )
    assert meta.get("model_kind") == "geogain"
    assert int(meta.get("in_ch", 0)) == 2

    frames = torch.rand(1, 5, 2, 32, 32)
    pred, aux = loaded(frames)
    assert tuple(pred.shape) == (1, 1, 32, 32)
    assert "gain" in aux


def test_video_pipeline_geogain_loader_infers_curved_from_checkpoint_path(tmp_path: Path) -> None:
    model = GeoGainNet(in_ch=2, win=5, base_ch=32, width_mult=0.75, tgc_geometry="curved").eval()
    ckpt_dir = tmp_path / "my_curved_run" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "ckpt.pt"
    torch.save({"G": model.state_dict(), "generator_type": "geogain", "epoch": 3}, ckpt)

    loaded, meta = load_model_from_checkpoint(
        str(ckpt),
        prefer_ema=False,
        device=torch.device("cpu"),
    )
    assert meta.get("model_kind") == "geogain"
    assert meta.get("tgc_geometry") == "curved"
    assert str(getattr(loaded, "tgc_geometry", "")) == "curved"


def test_video_pipeline_geogain_loader_uses_checkpoint_hparams_without_sidecar(tmp_path: Path) -> None:
    model = GeoGainNet(in_ch=2, win=5, base_ch=32, width_mult=0.75, tgc_geometry="linear").eval()
    ckpt_dir = tmp_path / "run_no_sidecar" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / "ckpt.pt"
    torch.save(
        {
            "G": model.state_dict(),
            "generator_type": "geogain",
            "epoch": 3,
            "geogain_hparams": {
                "in_ch": 2,
                "win": 5,
                "tgc_geometry": "curved",
                "strict_gain_path": True,
                "gain_min": 0.5,
                "gain_max": 2.0,
            },
        },
        ckpt,
    )

    loaded, meta = load_model_from_checkpoint(
        str(ckpt),
        prefer_ema=False,
        device=torch.device("cpu"),
    )
    assert meta.get("model_kind") == "geogain"
    assert meta.get("tgc_geometry") == "curved"
    assert abs(float(meta.get("gain_min", 0.0)) - 0.5) < 1e-6
    assert abs(float(meta.get("gain_max", 0.0)) - 2.0) < 1e-6
    assert str(getattr(loaded, "tgc_geometry", "")) == "curved"


def test_video_pipeline_geogain_loader_falls_back_from_stale_ema_bn(tmp_path: Path) -> None:
    model = GeoGainNet(in_ch=1, win=5, base_ch=16, width_mult=0.75).train()
    ema_model = GeoGainNet(in_ch=1, win=5, base_ch=16, width_mult=0.75).eval()

    with torch.no_grad():
        for idx, module in enumerate(model.modules()):
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.fill_(0.10 + 0.01 * idx)
                module.running_var.fill_(0.30 + 0.01 * idx)

    ckpt = tmp_path / "geogain_stale_ema.pt"
    torch.save(
        {
            "G": model.state_dict(),
            "ema_G": ema_model.state_dict(),
            "generator_type": "geogain",
            "epoch": 3,
        },
        ckpt,
    )

    loaded, meta = load_model_from_checkpoint(
        str(ckpt),
        prefer_ema=True,
        device=torch.device("cpu"),
    )
    assert meta.get("state_source") == "G_fallback_from_stale_ema"
    stem_bn = loaded.stem.block[1]
    assert float(stem_bn.running_mean.abs().max().item()) > 1e-3
    assert float((stem_bn.running_var - 1.0).abs().max().item()) > 1e-3
