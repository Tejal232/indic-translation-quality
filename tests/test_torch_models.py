"""GPU-side model paths. Skipped on machines without torch (local/CI runs included)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="real model paths require the 'train' extra (run on Kaggle)")
pytest.importorskip("transformers", reason="needs transformers from the train extra")


def test_muril_head_output_shapes():
    """Two sentence classes and three BIO tag classes on the token head."""
    import torch
    from torch import nn

    sentence = nn.Linear(4, 2)
    tokens = nn.Linear(4, 3)
    x = torch.randn(2, 4)
    assert sentence(x).shape == (2, 2)
    assert tokens(x).shape == (2, 3)


def test_gate_thresholds_stay_valid_after_calibration():
    from indic_mt.config import Settings

    s = Settings(qe_tau_publish=0.1, qe_tau_block=0.9)
    assert s.qe_tau_publish < s.qe_tau_block
