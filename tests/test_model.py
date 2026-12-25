"""Model checks: parameter count, causality and padding invariance."""

import torch

from config import BOS_ID, D_MODEL, EXPECTED_PARAM_COUNT, VOCAB_SIZE
from model import Transformer


def _build_model():
    model = Transformer()
    model.eval()
    return model


def test_parameter_count():
    model = _build_model()
    assert model.count_parameters() == EXPECTED_PARAM_COUNT
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == EXPECTED_PARAM_COUNT


def test_no_future_leak():
    torch.manual_seed(0)
    model = _build_model()
    B, S, T = 2, 7, 10
    src = torch.randint(4, 100, (B, S))
    src[:, -1] = 3  # eos
    tgt_in = torch.randint(4, 100, (B, T))
    tgt_in[:, 0] = BOS_ID
    with torch.no_grad():
        logits = model(src, tgt_in)
        k = 5
        changed = tgt_in.clone()
        changed[:, k:] = torch.randint(4, 100, (B, T - k))
        logits_changed = model(src, changed)
    assert logits.shape == (B, T, VOCAB_SIZE)
    assert torch.allclose(logits_changed[:, :k, :], logits[:, :k, :], atol=1e-5)


def test_padding_has_no_effect():
    torch.manual_seed(1)
    model = _build_model()
    B, S, T = 2, 7, 10
    src = torch.randint(4, 100, (B, S))
    src[:, -1] = 3  # eos
    tgt_in = torch.randint(4, 100, (B, T))
    tgt_in[:, 0] = BOS_ID
    with torch.no_grad():
        logits = model(src, tgt_in)
        src_padded = torch.cat([src, torch.zeros(B, 3, dtype=torch.long)], dim=1)
        tgt_padded = torch.cat([tgt_in, torch.zeros(B, 4, dtype=torch.long)], dim=1)
        logits_padded = model(src_padded, tgt_padded)
    assert torch.allclose(logits_padded[:, :T, :], logits, atol=1e-5)
