"""Greedy decoding."""

import torch

from config import BOS_ID, EOS_ID


@torch.no_grad()
def greedy_decode(model, src, max_new_tokens, bos_id=BOS_ID, eos_id=EOS_ID):
    """Greedy decode a batch of source token id sequences.

    src: (B, S) already includes eos and padding.
    Returns ys: (B, 1 + up to max_new_tokens) starting with bos.
    """
    was_training = model.training
    model.eval()
    try:
        B = src.size(0)
        device = src.device
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)  # (B, 1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)  # (B,)
        for _ in range(max_new_tokens):
            logits = model(src, ys)  # (B, T, vocab_size)
            next_tokens = logits[:, -1, :].argmax(dim=-1)  # (B,)
            next_tokens = torch.where(
                finished, torch.full_like(next_tokens, eos_id), next_tokens
            )  # (B,)
            ys = torch.cat([ys, next_tokens.unsqueeze(1)], dim=1)  # (B, T + 1)
            finished = finished | (next_tokens == eos_id)  # (B,)
            if finished.all():  # all sequences reached eos
                break
        return ys  # (B, 1 + generated_len)
    finally:
        model.train(was_training)


def split_generated(ys, eos_id=EOS_ID):
    """Strip bos and everything from the first eos onwards (eos excluded)."""
    outputs = []
    for row in ys.tolist():
        gen = row[1:]
        if eos_id in gen:
            gen = gen[: gen.index(eos_id)]
        outputs.append(gen)
    return outputs


def build_source_batch(src_id_lists, device=None):
    """Build a padded source tensor from lists of source ids (without specials)."""
    seqs = [list(ids) + [EOS_ID] for ids in src_id_lists]
    max_len = max(len(s) for s in seqs)
    out = torch.zeros(len(seqs), max_len, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    if device is not None:
        out = out.to(device)
    return out
