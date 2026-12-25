"""Full training on Multi30k."""

import csv
import math
import os
import random
import time

import torch
import torch.nn as nn

from config import (
    BATCH_SIZE,
    BETAS,
    CHECKPOINT_PATH,
    EARLY_STOPPING_PATIENCE,
    EPS,
    EVAL_BATCH_SIZE,
    GRAD_CLIP,
    LABEL_SMOOTHING,
    LEARNING_RATE,
    LOG_CSV,
    MAX_EPOCHS,
    MODEL_CONFIG,
    PAD_ID,
    SEED,
    WEIGHT_DECAY,
    ensure_dirs,
    get_device,
    set_seed,
)
from data import (
    iterate_batches,
    load_multi30k,
    prepare_eval,
    prepare_train,
    to_device,
)
from model import Transformer
from tokenizer import load_or_train_tokenizer


def evaluate_loss(model, examples, device, criterion):
    """Average cross entropy per non-pad target token."""
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    with torch.no_grad():
        for src, tgt_in, labels in iterate_batches(examples, EVAL_BATCH_SIZE, shuffle=False):
            src, tgt_in, labels = to_device((src, tgt_in, labels), device)
            logits = model(src, tgt_in)  # (B, T, V)
            loss_sum = criterion(logits.reshape(-1, model.vocab_size), labels.reshape(-1))
            if not torch.isfinite(loss_sum):
                raise RuntimeError(f"Non-finite validation loss component: {loss_sum.item()}")
            total_loss_sum += loss_sum.item()
            total_tokens += int((labels != PAD_ID).sum().item())
    if total_tokens == 0:
        raise RuntimeError("No non-pad validation tokens")
    return total_loss_sum / total_tokens


def save_checkpoint(path, model, tokenizer, epoch, val_loss, dropped):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": dict(MODEL_CONFIG),
        "training_config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "betas": list(BETAS),
            "eps": EPS,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "label_smoothing": LABEL_SMOOTHING,
        },
        "tokenizer_model": tokenizer.to_bytes(),
        "epoch": epoch,
        "val_loss": val_loss,
        "dropped_training_pairs": dropped,
    }
    tmp = path + ".tmp"
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def main():
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    print(f"Device: {device}")
    dtype = torch.float32
    print(f"Training dtype: {dtype}")

    dataset = load_multi30k()
    train_split = dataset["train"]
    val_split = dataset["validation"]
    tokenizer = load_or_train_tokenizer(train_split)
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    train_examples, dropped = prepare_train(tokenizer, train_split)
    val_examples = prepare_eval(tokenizer, val_split)
    print(f"Train examples kept: {len(train_examples)}, dropped: {dropped}")
    print(f"Validation examples: {len(val_examples)}")

    model = Transformer(**MODEL_CONFIG).to(device)
    print(f"Model parameters: {model.count_parameters()}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
    )
    train_criterion = nn.CrossEntropyLoss(
        ignore_index=PAD_ID, reduction="sum", label_smoothing=LABEL_SMOOTHING
    )
    eval_criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 0
    epoch1_val_loss = None
    total_peak_mb = 0.0
    total_tokens_seen = 0
    train_start = time.perf_counter()

    os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "time_s", "peak_gpu_mem_mb"])

        for epoch in range(1, MAX_EPOCHS + 1):
            epoch_start = time.perf_counter()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)

            model.train()
            data_rng = random.Random(SEED + epoch)
            total_loss_sum = 0.0
            total_tokens = 0

            for batch_idx, (src, tgt_in, labels) in enumerate(
                iterate_batches(train_examples, BATCH_SIZE, shuffle=True, rng=data_rng)
            ):
                src, tgt_in, labels = to_device((src, tgt_in, labels), device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(src, tgt_in)  # (B, T, V)
                loss_sum = train_criterion(logits.reshape(-1, model.vocab_size), labels.reshape(-1))
                n_tokens = int((labels != PAD_ID).sum().item())
                if n_tokens == 0:
                    raise RuntimeError(f"No target tokens in epoch {epoch} batch {batch_idx}")
                loss = loss_sum / n_tokens
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Non-finite training loss at epoch {epoch} batch {batch_idx}: {loss.item()}"
                    )
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(
                        f"Non-finite gradient norm at epoch {epoch} batch {batch_idx}: {grad_norm.item()}"
                    )
                optimizer.step()
                total_loss_sum += loss_sum.item()
                total_tokens += n_tokens

            train_loss = total_loss_sum / total_tokens
            val_loss = evaluate_loss(model, val_examples, device, eval_criterion)
            if not math.isfinite(val_loss):
                raise RuntimeError(f"Non-finite validation loss at epoch {epoch}: {val_loss}")
            epoch_time = time.perf_counter() - epoch_start
            peak_mb = (
                torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
                if torch.cuda.is_available()
                else 0.0
            )
            total_peak_mb = max(total_peak_mb, peak_mb)
            total_tokens_seen += total_tokens

            writer.writerow(
                [epoch, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{epoch_time:.2f}", f"{peak_mb:.2f}"]
            )
            log_file.flush()

            improved = val_loss < best_val_loss
            if epoch == 1:
                epoch1_val_loss = val_loss
            print(
                f"epoch {epoch:2d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                f"{epoch_time:.1f}s | peak {peak_mb:.1f} MB"
                + (" *" if improved else "")
            )

            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                patience = 0
                save_checkpoint(CHECKPOINT_PATH, model, tokenizer, epoch, val_loss, dropped)
            else:
                patience += 1
                if patience >= EARLY_STOPPING_PATIENCE:
                    print(
                        f"Early stopping: no improvement for {patience} epochs "
                        f"(best val loss {best_val_loss:.4f} at epoch {best_epoch})"
                    )
                    break

    total_time = time.perf_counter() - train_start
    print("Training finished")
    print(f"Best epoch: {best_epoch} | best val loss: {best_val_loss:.6f}")
    print(f"Epoch 1 val loss: {epoch1_val_loss:.6f}")
    print(f"Total training time: {total_time:.1f}s")
    print(f"Total peak GPU memory (max epoch): {total_peak_mb:.2f} MB")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Log: {LOG_CSV}")


if __name__ == "__main__":
    main()
