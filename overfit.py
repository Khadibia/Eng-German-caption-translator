"""Overfit the first 32 filtered training pairs."""

import time

import torch
import torch.nn as nn

from config import (
    MAX_SEQ_LEN,
    MODEL_CONFIG,
    OVERFIT_BATCH_SIZE,
    OVERFIT_LR,
    OVERFIT_MAX_STEPS,
    OVERFIT_PAIRS,
    OVERFIT_TARGET_LOSS,
    SEED,
    get_device,
    set_seed,
)
from data import collate, load_multi30k, prepare_train, to_device
from decode import greedy_decode, split_generated
from model import Transformer
from tokenizer import load_or_train_tokenizer


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    dataset = load_multi30k()
    train_split = dataset["train"]
    tokenizer = load_or_train_tokenizer(train_split)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    examples, dropped = prepare_train(tokenizer, train_split)
    print(
        f"Training pairs: {len(examples)} kept, {dropped} dropped "
        f"(either side > {MAX_SEQ_LEN} tokens)"
    )

    overfit_examples = examples[:OVERFIT_PAIRS]
    src, tgt_in, labels = collate(overfit_examples)
    print(f"Overfit batch shape: src {tuple(src.shape)}, tgt_in {tuple(tgt_in.shape)}, labels {tuple(labels.shape)}")
    src, tgt_in, labels = to_device((src, tgt_in, labels), device)

    model_config = dict(MODEL_CONFIG)
    model_config["dropout"] = 0.0
    model = Transformer(**model_config).to(device)
    print(f"Model parameters: {model.count_parameters()}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=OVERFIT_LR, weight_decay=0.0
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    model.eval()
    with torch.no_grad():
        logits = model(src, tgt_in)
        step0_loss = criterion(logits.reshape(-1, model.vocab_size), labels.reshape(-1)).item()
    print(f"Step 0 loss: {step0_loss:.6f}")

    start = time.perf_counter()
    last_loss = step0_loss
    steps_run = 0
    model.train()
    for step in range(1, OVERFIT_MAX_STEPS + 1):
        logits = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, model.vocab_size), labels.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
        steps_run = step
        if step % 25 == 0 or step == 1:
            print(f"step {step:3d} | loss {last_loss:.6f}")
        if last_loss < 0.002:
            print(f"Early stop at step {step} with loss {last_loss:.6f}")
            break

    model.eval()
    with torch.no_grad():
        logits = model(src, tgt_in)
        final_loss = criterion(logits.reshape(-1, model.vocab_size), labels.reshape(-1)).item()
    elapsed = time.perf_counter() - start
    print(f"Final loss: {final_loss:.8f} after {steps_run} steps ({elapsed:.2f}s)")

    ys = greedy_decode(model, src, max_new_tokens=MAX_SEQ_LEN + 1)
    generated = split_generated(ys)
    matches = sum(gen == ex["tgt_ids"] for gen, ex in zip(generated, overfit_examples))
    print(f"Greedy exact token-id matches: {matches}/{len(overfit_examples)}")

    if not (8.5 <= step0_loss <= 9.5):
        raise AssertionError(f"Check failed: step 0 loss {step0_loss:.4f} not in [8.5, 9.5]")
    if final_loss >= OVERFIT_TARGET_LOSS:
        raise AssertionError(f"Check failed: final loss {final_loss:.6f} >= {OVERFIT_TARGET_LOSS}")
    if matches < 31:
        raise AssertionError(f"Check failed: greedy exact matches {matches}/32 < 31")
    print("OVERFIT CHECK PASSED")


if __name__ == "__main__":
    main()
