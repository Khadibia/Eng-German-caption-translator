"""Embeddings, encoder/decoder layers and the full Transformer."""

import math

import torch
import torch.nn as nn

from attention import (
    MultiHeadAttention,
    make_cross_mask,
    make_source_mask,
    make_target_mask,
)
from config import (
    BOS_ID,
    D_FF,
    D_MODEL,
    DROPOUT,
    EOS_ID,
    MAX_POS_LEN,
    NUM_DECODER_LAYERS,
    NUM_ENCODER_LAYERS,
    NUM_HEADS,
    PAD_ID,
    VOCAB_SIZE,
)


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding, shape (max_len, d_model)."""

    def __init__(self, d_model, max_len=MAX_POS_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model)  # (max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (max_len, 1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )  # (ceil(d_model/2),)
        pe[:, 0::2] = torch.sin(position * div_term)  # (max_len, ceil(d_model/2))
        pe[:, 1::2] = torch.cos(position * div_term)[:, : pe[:, 1::2].shape[1]]  # (max_len, floor(d_model/2))
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, L, d_model)
        L = x.size(1)  # scalar: sequence length L
        if L > self.pe.size(1):  # sequence length guard
            raise ValueError(f"Sequence length {L} exceeds max positional length {self.pe.size(1)}")
        return x + self.pe[:, :L, :]  # (B, L, d_model)


class Embedding(nn.Module):
    """Token embedding times sqrt(d_model), plus positional encoding, then dropout."""

    def __init__(self, vocab_size, d_model, dropout, max_len=MAX_POS_LEN, pad_id=PAD_ID):
        super().__init__()
        self.d_model = d_model  # scalar: embedding width
        self.pad_id = pad_id  # scalar: padding id
        self.token_embedding = nn.Embedding(vocab_size, d_model)  # (B, L) -> (B, L, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)  # (B, L, d_model) -> (B, L, d_model)
        self.dropout = nn.Dropout(dropout)  # dropout after embedding + positional encoding

    def forward(self, tokens):
        # tokens: (B, L)
        x = self.token_embedding(tokens) * math.sqrt(self.d_model)  # (B, L, d_model)
        x = self.pos_encoder(x)  # (B, L, d_model)
        x = self.dropout(x)  # (B, L, d_model)
        return x  # (B, L, d_model)


class FeedForward(nn.Module):
    """Position-wise feed forward: Linear(d_model, d_ff) -> ReLU -> Linear(d_ff, d_model)."""

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=True)  # (B, L, d_model) -> (B, L, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model, bias=True)  # (B, L, d_ff) -> (B, L, d_model)
        self.relu = nn.ReLU()  # elementwise

    def forward(self, x):
        # x: (B, L, d_model)
        return self.fc2(self.relu(self.fc1(x)))  # (B, L, d_model)


class EncoderLayer(nn.Module):
    """Pre-norm encoder layer."""

    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)  # (B, L, d_model) -> (B, L, d_model)
        self.ff = FeedForward(d_model, d_ff)  # (B, L, d_model) -> (B, L, d_model)
        self.norm1 = nn.LayerNorm(d_model)  # (B, L, d_model) -> (B, L, d_model)
        self.norm2 = nn.LayerNorm(d_model)  # (B, L, d_model) -> (B, L, d_model)
        self.dropout = nn.Dropout(dropout)  # dropout on residual branches

    def forward(self, x, src_mask):
        # x: (B, L, d_model), src_mask: (B, 1, 1, L)
        h = self.norm1(x)  # (B, L, d_model)
        attn_out, _ = self.self_attn(h, h, h, mask=src_mask)  # (B, L, d_model)
        x = x + self.dropout(attn_out)  # (B, L, d_model)
        h = self.norm2(x)  # (B, L, d_model)
        ff_out = self.ff(h)  # (B, L, d_model)
        x = x + self.dropout(ff_out)  # (B, L, d_model)
        return x  # (B, L, d_model)


class DecoderLayer(nn.Module):
    """Pre-norm decoder layer with self attention, cross attention and feed forward."""

    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)  # (B, T, d_model) -> (B, T, d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)  # (B, T, d_model) x (B, S, d_model)
        self.ff = FeedForward(d_model, d_ff)  # (B, T, d_model) -> (B, T, d_model)
        self.norm1 = nn.LayerNorm(d_model)  # (B, T, d_model) -> (B, T, d_model)
        self.norm2 = nn.LayerNorm(d_model)  # (B, T, d_model) -> (B, T, d_model)
        self.norm3 = nn.LayerNorm(d_model)  # (B, T, d_model) -> (B, T, d_model)
        self.dropout = nn.Dropout(dropout)  # dropout on residual branches

    def forward(self, x, memory, self_mask, cross_mask):
        # x: (B, T, d_model), memory: (B, S, d_model)
        # self_mask: (B, 1, T, T), cross_mask: (B, 1, 1, S)
        h = self.norm1(x)  # (B, T, d_model)
        attn_out, _ = self.self_attn(h, h, h, mask=self_mask)  # (B, T, d_model)
        x = x + self.dropout(attn_out)  # (B, T, d_model)
        h = self.norm2(x)  # (B, T, d_model)
        cross_out, cross_weights = self.cross_attn(h, memory, memory, mask=cross_mask)  # out: (B, T, d_model), weights: (B, H, T, S)
        x = x + self.dropout(cross_out)  # (B, T, d_model)
        h = self.norm3(x)  # (B, T, d_model)
        ff_out = self.ff(h)  # (B, T, d_model)
        x = x + self.dropout(ff_out)  # (B, T, d_model)
        return x, cross_weights  # (B, T, d_model), (B, H, T, S)


class Encoder(nn.Module):
    """Token embedding -> N pre-norm encoder layers -> final LayerNorm."""

    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, dropout, max_len, pad_id):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model, dropout, max_len, pad_id)  # (B, S) -> (B, S, d_model)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )  # N layers: (B, S, d_model) -> (B, S, d_model)
        self.norm = nn.LayerNorm(d_model)  # (B, S, d_model) -> (B, S, d_model)

    def forward(self, src, src_mask):
        # src: (B, S), src_mask: (B, 1, 1, S)
        x = self.embedding(src)  # (B, S, d_model)
        for layer in self.layers:  # N layers
            x = layer(x, src_mask)  # (B, S, d_model)
        x = self.norm(x)  # (B, S, d_model)
        return x  # (B, S, d_model)


class Decoder(nn.Module):
    """Target embedding -> N pre-norm decoder layers -> final LayerNorm."""

    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, dropout, max_len, pad_id):
        super().__init__()
        self.embedding = Embedding(vocab_size, d_model, dropout, max_len, pad_id)  # (B, T) -> (B, T, d_model)
        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )  # N layers: (B, T, d_model) -> (B, T, d_model)
        self.norm = nn.LayerNorm(d_model)  # (B, T, d_model) -> (B, T, d_model)

    def forward(self, tgt_in, memory, self_mask, cross_mask):
        # tgt_in: (B, T), memory: (B, S, d_model)
        x = self.embedding(tgt_in)  # (B, T, d_model)
        cross_weights = None  # no attention captured yet
        for layer in self.layers:  # N layers
            x, cross_weights = layer(x, memory, self_mask, cross_mask)  # (B, T, d_model), (B, H, T, S)
        x = self.norm(x)  # (B, T, d_model)
        return x, cross_weights  # (B, T, d_model), (B, H, T, S) or None


class Transformer(nn.Module):
    """Encoder-decoder Transformer.

    forward(src, tgt_in) takes token ids:
        src: (B, S) source sequence ids + eos, padded with pad_id
        tgt_in: (B, T) decoder input = [bos] + target ids (target[:, :-1])
    Returns logits (B, T, vocab_size), or (logits, cross_attention) if return_attention.
    """

    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        d_ff=D_FF,
        dropout=DROPOUT,
        max_len=MAX_POS_LEN,
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
    ):
        super().__init__()
        self.vocab_size = vocab_size  # scalar: vocabulary size
        self.d_model = d_model  # scalar: model width
        self.pad_id = pad_id  # scalar: pad token id
        self.bos_id = bos_id  # scalar: bos token id
        self.eos_id = eos_id  # scalar: eos token id
        self.encoder = Encoder(
            vocab_size, d_model, num_heads, num_encoder_layers, d_ff, dropout, max_len, pad_id
        )  # (B, S) -> (B, S, d_model)
        self.decoder = Decoder(
            vocab_size, d_model, num_heads, num_decoder_layers, d_ff, dropout, max_len, pad_id
        )  # (B, T) -> (B, T, d_model)
        self.out_proj = nn.Linear(d_model, vocab_size, bias=True)  # (B, T, d_model) -> (B, T, vocab_size)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.d_model ** -0.5)

    def encode(self, src):
        # src: (B, S)
        memory = self.encoder(src, make_source_mask(src, self.pad_id))  # (B, S, d_model)
        return memory  # (B, S, d_model)

    def forward(self, src, tgt_in, return_attention=False):
        # src: (B, S), tgt_in: (B, T)
        memory = self.encode(src)  # (B, S, d_model)
        src_mask = make_source_mask(src, self.pad_id)  # (B, 1, 1, S)
        cross_mask = make_cross_mask(src, self.pad_id)  # (B, 1, 1, S)
        tgt_mask = make_target_mask(tgt_in, self.pad_id)  # (B, 1, T, T)
        hidden, cross_weights = self.decoder(tgt_in, memory, tgt_mask, cross_mask)  # (B, T, d_model), (B, H, T, S)
        logits = self.out_proj(hidden)  # (B, T, vocab_size)
        if return_attention:  # optional capture of last-layer cross attention
            return logits, cross_weights  # (B, T, vocab_size), (B, H, T, S)
        return logits  # (B, T, vocab_size)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
