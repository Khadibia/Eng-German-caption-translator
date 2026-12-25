"""Dataset loading, filtering and batch construction for Multi30k."""

import os
import random

import torch

from config import BOS_ID, EOS_ID, LOCAL_DATASET_PATH, MAX_SEQ_LEN, PAD_ID


def load_multi30k():
    """Load Multi30k from the project-local disk cache, saving it there on first use."""
    from datasets import load_dataset, load_from_disk

    if os.path.exists(LOCAL_DATASET_PATH):
        return load_from_disk(LOCAL_DATASET_PATH)

    dataset = load_dataset("bentrevett/multi30k")
    os.makedirs(os.path.dirname(LOCAL_DATASET_PATH), exist_ok=True)
    dataset.save_to_disk(LOCAL_DATASET_PATH)
    return dataset


def prepare_train(tokenizer, train_split):
    """Tokenize English -> German training pairs and drop pairs over MAX_SEQ_LEN on either side.

    Source is English, target is German. Returns (examples, dropped_count).
    """
    examples = []
    dropped = 0
    for en, de in zip(train_split["en"], train_split["de"]):
        src_ids = tokenizer.encode(en)
        tgt_ids = tokenizer.encode(de)
        if len(src_ids) > MAX_SEQ_LEN or len(tgt_ids) > MAX_SEQ_LEN:
            dropped += 1
            continue
        examples.append({"source": en, "target": de, "src_ids": src_ids, "tgt_ids": tgt_ids})
    return examples, dropped


def prepare_eval(tokenizer, split):
    """Tokenize English -> German eval pairs: drop nothing, truncate English source to MAX_SEQ_LEN."""
    examples = []
    for en, de in zip(split["en"], split["de"]):
        src_ids = tokenizer.encode(en)[:MAX_SEQ_LEN]
        tgt_ids = tokenizer.encode(de)
        examples.append({"source": en, "target": de, "src_ids": src_ids, "tgt_ids": tgt_ids})
    return examples


def collate(examples):
    """Pad a batch to its own longest source and target sequences.

    Source is English, target is German.
    Returns (src, tgt_in, labels):
        src: (B, max_src_len) English source ids + eos, padded with pad
        tgt_in: (B, max_tgt_len - 1) [bos] + German target ids, padded with pad
        labels: (B, max_tgt_len - 1) German target ids + [eos], padded with pad
    """
    B = len(examples)
    src_lists = [ex["src_ids"] + [EOS_ID] for ex in examples]
    tgt_lists = [[BOS_ID] + ex["tgt_ids"] + [EOS_ID] for ex in examples]
    max_src = max(len(s) for s in src_lists)
    max_tgt = max(len(t) for t in tgt_lists)

    src = torch.full((B, max_src), PAD_ID, dtype=torch.long)
    tgt = torch.full((B, max_tgt), PAD_ID, dtype=torch.long)
    for i, s in enumerate(src_lists):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    for i, t in enumerate(tgt_lists):
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)

    tgt_in = tgt[:, :-1].contiguous()  # (B, max_tgt - 1)
    labels = tgt[:, 1:].contiguous()  # (B, max_tgt - 1)
    return src, tgt_in, labels


def iterate_batches(examples, batch_size, shuffle=False, rng=None):
    indices = list(range(len(examples)))
    if shuffle:
        (rng or random).shuffle(indices)
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        yield collate([examples[i] for i in batch_idx])


def to_device(batch, device):
    return tuple(t.to(device, non_blocking=False) for t in batch)
