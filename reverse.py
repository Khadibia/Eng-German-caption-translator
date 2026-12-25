"""Digit reversal with the full Transformer."""

import torch
import torch.nn as nn

from config import (
    BOS_ID,
    EOS_ID,
    MODEL_CONFIG,
    REVERSE_BATCH_SIZE,
    REVERSE_DEV_EVERY,
    REVERSE_DEV_SEED,
    REVERSE_DEV_TARGET,
    REVERSE_EVAL_N,
    REVERSE_EVAL_SEED,
    REVERSE_LR,
    REVERSE_MAX_LEN,
    REVERSE_MAX_STEPS,
    REVERSE_MIN_LEN,
    REVERSE_VOCAB_SIZE,
    SEED,
    get_device,
    set_seed,
)
from decode import greedy_decode, split_generated
from model import Transformer


def generate_batch(batch_size, generator=None):
    """Generate (src, tgt_in, labels) for random reversal examples on CPU."""
    lengths = torch.randint(
        REVERSE_MIN_LEN, REVERSE_MAX_LEN + 1, (batch_size,), generator=generator
    )  # (B,)
    digits = torch.randint(
        0, 10, (batch_size, REVERSE_MAX_LEN), generator=generator
    )  # (B, 12)
    digit_ids = digits + 4  # (B, 12) ids 4..13

    src = torch.zeros(batch_size, REVERSE_MAX_LEN + 1, dtype=torch.long)  # (B, 13)
    tgt_digits = torch.zeros(batch_size, REVERSE_MAX_LEN, dtype=torch.long)  # (B, 12)
    for b in range(batch_size):
        L = int(lengths[b])
        src[b, :L] = digit_ids[b, :L]
        src[b, L] = EOS_ID
        tgt_digits[b, :L] = torch.flip(digit_ids[b, :L], dims=[0])

    tgt_full = torch.zeros(batch_size, REVERSE_MAX_LEN + 2, dtype=torch.long)  # (B, 14)
    tgt_full[:, 0] = BOS_ID
    for b in range(batch_size):
        L = int(lengths[b])
        tgt_full[b, 1 : 1 + L] = tgt_digits[b, :L]
        tgt_full[b, 1 + L] = EOS_ID

    tgt_in = tgt_full[:, :-1].contiguous()  # (B, 13)
    labels = tgt_full[:, 1:].contiguous()  # (B, 13)
    return src, tgt_in, labels


def reference_from_labels(labels):
    refs = []
    for row in labels.tolist():
        if EOS_ID in row:
            row = row[: row.index(EOS_ID)]
        else:
            row = [t for t in row if t != 0]
        refs.append(row)
    return refs


def exact_match_count(model, src, labels, device):
    src = src.to(device)
    ys = greedy_decode(model, src, max_new_tokens=REVERSE_MAX_LEN + 1)
    generated = split_generated(ys)
    refs = reference_from_labels(labels)
    matches = sum(g == r for g, r in zip(generated, refs))
    return matches, len(refs)


def evaluate_accuracy(model, src, labels, device, batch_size=500):
    total_match = 0
    total = 0
    for start in range(0, src.size(0), batch_size):
        m, n = exact_match_count(
            model, src[start : start + batch_size], labels[start : start + batch_size], device
        )
        total_match += m
        total += n
    return total_match / total, total_match, total


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    model = Transformer(vocab_size=REVERSE_VOCAB_SIZE).to(device)
    print(f"Model parameters: {model.count_parameters()}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=REVERSE_LR)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    dev_gen = torch.Generator().manual_seed(REVERSE_DEV_SEED)
    dev_src, dev_tgt_in, dev_labels = generate_batch(REVERSE_EVAL_N, generator=dev_gen)

    final_loss = float("nan")
    stopped_step = REVERSE_MAX_STEPS
    for step in range(1, REVERSE_MAX_STEPS + 1):
        model.train()
        src, tgt_in, labels = generate_batch(REVERSE_BATCH_SIZE)
        src, tgt_in, labels = src.to(device), tgt_in.to(device), labels.to(device)

        logits = model(src, tgt_in)  # (B, T, 14)
        loss = criterion(logits.reshape(-1, REVERSE_VOCAB_SIZE), labels.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

        if step == 1 or step % REVERSE_DEV_EVERY == 0:
            dev_acc, dev_match, dev_n = evaluate_accuracy(model, dev_src, dev_labels, device)
            print(
                f"step {step:4d} | loss {final_loss:.4f} | "
                f"dev exact {dev_match}/{dev_n} = {dev_acc * 100:.2f}%"
            )
            if dev_acc >= REVERSE_DEV_TARGET:
                stopped_step = step
                break
    else:
        dev_acc, dev_match, dev_n = evaluate_accuracy(model, dev_src, dev_labels, device)
        print(
            f"step {REVERSE_MAX_STEPS:4d} | loss {final_loss:.4f} | "
            f"dev exact {dev_match}/{dev_n} = {dev_acc * 100:.2f}%"
        )

    eval_gen = torch.Generator().manual_seed(REVERSE_EVAL_SEED)
    eval_src, eval_tgt_in, eval_labels = generate_batch(REVERSE_EVAL_N, generator=eval_gen)
    acc, match, n = evaluate_accuracy(model, eval_src, eval_labels, device)
    print(
        f"Reverse evaluation (seed {REVERSE_EVAL_SEED}, n={n}): "
        f"exact match {match}/{n} = {acc * 100:.2f}%"
    )
    print(f"Training stopped at step {stopped_step}, final batch loss {final_loss:.6f}")
    if acc < 0.99:
        raise AssertionError(f"Reverse check failed: exact match {acc * 100:.2f}% < 99%")
    print("REVERSE CHECK PASSED")


if __name__ == "__main__":
    main()
