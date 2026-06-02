import torch

from train import (
    EPOCH_LOG_FIELDS,
    _build_epoch_log_row,
    _build_temporal_output_sequence,
    _temporal_profile_consistency_loss,
    _temporal_sequence_metrics,
)


def test_temporal_sequence_builder_gain_applied_and_center_replace() -> None:
    torch.manual_seed(0)
    frames_in = torch.rand(1, 5, 1, 32, 32)
    enh_center = torch.rand(1, 1, 32, 32)
    aux = {"gain": torch.full((1, 1, 32, 32), 1.2)}

    cfg_gain = {
        "train": {
            "temporal_sequence_mode": "gain_applied",
            "use_gain_applied_output_everywhere": True,
            "gain_min": 0.5,
            "gain_max": 2.0,
        }
    }
    seq_gain = _build_temporal_output_sequence(cfg_gain, frames_in, enh_center, aux)
    assert len(seq_gain) == 5
    assert not torch.allclose(seq_gain[0], seq_gain[1])

    cfg_center = {
        "train": {
            "temporal_sequence_mode": "center_replace",
            "use_gain_applied_output_everywhere": True,
            "gain_min": 0.5,
            "gain_max": 2.0,
        }
    }
    seq_center = _build_temporal_output_sequence(cfg_center, frames_in, enh_center, aux)
    assert torch.allclose(seq_center[2], enh_center, atol=1e-6)


def test_temporal_profile_loss_and_metrics_are_finite_nonzero() -> None:
    seq = [
        torch.zeros(1, 1, 24, 24),
        torch.ones(1, 1, 24, 24) * 0.5,
        torch.ones(1, 1, 24, 24),
    ]
    loss = _temporal_profile_consistency_loss(seq, kernel=7)
    seq_mad, seq_prof = _temporal_sequence_metrics(seq, kernel=7)

    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    assert seq_mad > 0.0
    assert seq_prof > 0.0


def test_epoch_log_includes_temporal_sequence_metrics() -> None:
    assert "val_TemporalSeqMAD" in EPOCH_LOG_FIELDS
    assert "val_TemporalSeqProfileL1" in EPOCH_LOG_FIELDS
    assert "train_g_t_profile" in EPOCH_LOG_FIELDS

    row = _build_epoch_log_row(
        epoch=1,
        model_type="default",
        w_adv=0.01,
        lr_g_start=1e-4,
        lr_g_end=1e-4,
        lr_d=1e-4,
        losses_dict={"total": 1.0, "d_loss": 0.5, "g_t_profile": 0.02, "g_t": 0.04},
        metrics={"TemporalSeqMAD": 0.03, "TemporalSeqProfileL1": 0.02},
        scheduler_metric=0.02,
        scheduler_reduced=False,
    )
    assert row["val_TemporalSeqMAD"] == 0.03
    assert row["val_TemporalSeqProfileL1"] == 0.02
    assert row["train_g_t_profile"] == 0.02

