"""Attention checks: scaled dot-product attention, masks and cross attention."""

import pytest
import torch
import torch.nn.functional as F

from attention import (
    MultiHeadAttention,
    make_cross_mask,
    make_source_mask,
    make_target_mask,
    scaled_dot_product_attention,
)
from config import BOS_ID, PAD_ID


def _random_mask_with_allowed_rows(shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    mask = torch.rand(shape, generator=gen) > 0.5
    # Guarantee at least one True in every (batch, head, query) row.
    flat = mask.view(-1, shape[-1])
    empty = ~flat.any(dim=-1)
    if empty.any():
        idx = torch.nonzero(empty, as_tuple=False).squeeze(-1)
        cols = torch.randint(0, shape[-1], (idx.numel(),), generator=gen)
        flat[idx, cols] = True
    return flat.view(shape)


def test_sdpa_matches_torch_no_mask():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 10, 64)
    k = torch.randn(2, 4, 10, 64)
    v = torch.randn(2, 4, 10, 64)
    out, _ = scaled_dot_product_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 4, 10, 64)
    assert torch.allclose(out, ref, atol=1e-5)


def test_sdpa_matches_torch_with_mask():
    torch.manual_seed(1)
    q = torch.randn(2, 4, 10, 64)
    k = torch.randn(2, 4, 10, 64)
    v = torch.randn(2, 4, 10, 64)
    mask = _random_mask_with_allowed_rows((2, 4, 10, 10), seed=1)
    assert mask.any(dim=-1).all()
    out, _ = scaled_dot_product_attention(q, k, v, mask=mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(out, ref, atol=1e-5)


def test_attention_weights_sum_to_one():
    torch.manual_seed(2)
    q = torch.randn(2, 4, 10, 64)
    k = torch.randn(2, 4, 10, 64)
    v = torch.randn(2, 4, 10, 64)
    mask = _random_mask_with_allowed_rows((2, 4, 10, 10), seed=2)
    _, weights = scaled_dot_product_attention(q, k, v, mask=mask)
    sums = weights.sum(dim=-1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-6)


def test_multihead_attention_shapes():
    torch.manual_seed(3)
    mha = MultiHeadAttention(d_model=256, num_heads=4, dropout=0.0)
    mha.eval()
    x = torch.randn(2, 10, 256)
    out, weights = mha(x, x, x)
    assert out.shape == (2, 10, 256)
    assert weights.shape == (2, 4, 10, 10)


def test_masks_helpers():
    src = torch.tensor([[5, 6, 3, 0, 0], [7, 3, 0, 0, 0]])
    src_mask = make_source_mask(src)
    cross_mask = make_cross_mask(src)
    assert src_mask.shape == (2, 1, 1, 5)
    assert torch.equal(src_mask, cross_mask)
    assert src_mask.dtype == torch.bool
    assert torch.equal(src_mask[0, 0, 0], torch.tensor([True, True, True, False, False]))
    assert torch.equal(src_mask[1, 0, 0], torch.tensor([True, True, False, False, False]))


def test_cross_attention_weights_shape():
    torch.manual_seed(4)
    B = 3
    mha = MultiHeadAttention(d_model=256, num_heads=4, dropout=0.0)
    mha.eval()
    q = torch.randn(B, 5, 256)
    src = torch.tensor([[5, 6, 7, 8, 9, 3, 0]] * B)
    mask = make_source_mask(src)
    memory = torch.randn(B, 7, 256)
    out, weights = mha(q, memory, memory, mask=mask)
    assert out.shape == (B, 5, 256)
    assert weights.shape == (B, 4, 5, 7)


def test_cross_attention_masked_positions_zero():
    torch.manual_seed(5)
    B = 2
    mha = MultiHeadAttention(d_model=256, num_heads=4, dropout=0.0)
    mha.eval()
    q = torch.randn(B, 5, 256)
    src = torch.tensor([[5, 6, 7, 3, 0, 0, 0], [8, 9, 10, 11, 12, 3, 0]])
    mask = make_source_mask(src)
    memory = torch.randn(B, 7, 256)
    _, weights = mha(q, memory, memory, mask=mask)
    blocked = ~mask.expand_as(weights)
    assert blocked.any()
    assert torch.equal(weights[blocked], torch.zeros_like(weights[blocked]))
    allowed = mask.expand_as(weights)
    assert weights[allowed].sum(dim=-1).gt(0).all()


def test_decoder_self_attention_mask_hand_written():
    # tgt_in row: [bos, 5, 6, pad, pad], shape (1, 5)
    tgt_in = torch.tensor([[BOS_ID, 5, 6, PAD_ID, PAD_ID]])
    mask = make_target_mask(tgt_in)
    expected = torch.tensor(
        [
            [
                [
                    [True, False, False, False, False],
                    [True, True, False, False, False],
                    [True, True, True, False, False],
                    [True, True, True, False, False],
                    [True, True, True, False, False],
                ]
            ]
        ],
        dtype=torch.bool,
    )
    assert mask.shape == (1, 1, 5, 5)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, expected)
