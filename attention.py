"""Scaled dot-product attention, multi-head attention and masks.

Mask convention: boolean tensors where True means "may attend".
All tensor layouts are batch first.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import PAD_ID


def scaled_dot_product_attention(q, k, v, mask=None, dropout_p=0.0, training=False):
    """Softmax(Q K^T / sqrt(d_head)) V.

    Args:
        q: (B, H, L, D)
        k: (B, H, S, D)
        v: (B, H, S, D)
        mask: broadcastable to (B, H, L, S), True means may attend
        dropout_p: dropout probability applied to the attention weights
        training: whether dropout is active
    Returns:
        output: (B, H, L, D)
        weights: (B, H, L, S) softmax weights before dropout
    """
    # q: (B, H, L, D)
    # k: (B, H, S, D)
    # v: (B, H, S, D)
    d_head = q.size(-1)  # scalar: head dimension D
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_head)  # (B, H, L, S)
    if mask is not None:  # mask broadcasts to (B, H, L, S)
        scores = scores.masked_fill(~mask, float("-inf"))  # (B, H, L, S)
    weights = torch.softmax(scores, dim=-1)  # (B, H, L, S)
    dropped_weights = F.dropout(weights, p=dropout_p, training=training)  # (B, H, L, S)
    output = torch.matmul(dropped_weights, v)  # (B, H, L, D)
    return output, weights  # (B, H, L, D), (B, H, L, S)


class MultiHeadAttention(nn.Module):
    """Multi-head attention with separate Q, K, V and output projections."""

    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        if d_model % num_heads != 0:  # validation of the head split
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model  # scalar: model width
        self.num_heads = num_heads  # scalar: number of heads H
        self.d_head = d_model // num_heads  # scalar: per-head width D
        self.q_proj = nn.Linear(d_model, d_model, bias=True)  # (B, L, d_model) -> (B, L, d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=True)  # (B, S, d_model) -> (B, S, d_model)
        self.v_proj = nn.Linear(d_model, d_model, bias=True)  # (B, S, d_model) -> (B, S, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)  # (B, L, d_model) -> (B, L, d_model)
        self.dropout = nn.Dropout(dropout)  # dropout on the attention weights

    def forward(self, q, k, v, mask=None):
        # q: (B, L, d_model)
        # k: (B, S, d_model)
        # v: (B, S, d_model)
        # mask: broadcastable to (B, H, L, S), True means may attend
        B, L, _ = q.shape  # B: batch size, L: query length
        S = k.shape[1]  # S: key/value length
        H = self.num_heads  # H: number of heads
        D = self.d_head  # D: per-head dimension
        q = self.q_proj(q)  # (B, L, d_model)
        k = self.k_proj(k)  # (B, S, d_model)
        v = self.v_proj(v)  # (B, S, d_model)
        q = q.view(B, L, H, D).transpose(1, 2)  # (B, H, L, D)
        k = k.view(B, S, H, D).transpose(1, 2)  # (B, H, S, D)
        v = v.view(B, S, H, D).transpose(1, 2)  # (B, H, S, D)
        attn_output, weights = scaled_dot_product_attention(
            q, k, v, mask=mask, dropout_p=self.dropout.p, training=self.training
        )  # attn_output: (B, H, L, D), weights: (B, H, L, S)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, L, self.d_model)  # (B, L, d_model)
        attn_output = self.out_proj(attn_output)  # (B, L, d_model)
        return attn_output, weights  # (B, L, d_model), (B, H, L, S)


def make_source_mask(src, pad_id=PAD_ID):
    """Source padding mask: True where src is not pad.

    src: (B, S) -> mask: (B, 1, 1, S)
    """
    key_not_pad = src != pad_id  # (B, S)
    return key_not_pad[:, None, None, :]  # (B, 1, 1, S)


def make_cross_mask(src, pad_id=PAD_ID):
    """Cross-attention mask: same as the source padding mask.

    src: (B, S) -> mask: (B, 1, 1, S)
    """
    return make_source_mask(src, pad_id)  # (B, 1, 1, S)


def make_target_mask(tgt, pad_id=PAD_ID):
    """Decoder self-attention mask: key is not pad and key pos <= query pos.

    tgt is the decoder input, shape (B, T) -> mask: (B, 1, T, T)
    """
    T = tgt.size(1)  # scalar: target length T
    key_not_pad = tgt != pad_id  # (B, T)
    causal = torch.tril(
        torch.ones(T, T, dtype=torch.bool, device=tgt.device)
    )  # (T, T): True where key_col <= query_row
    mask = key_not_pad[:, None, None, :] & causal[None, None, :, :]  # (B, 1, T, T)
    return mask  # (B, 1, T, T)
