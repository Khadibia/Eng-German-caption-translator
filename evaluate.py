"""Evaluation: scores, loss curve, samples and cross-attention plots."""

import csv
import json
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sacrebleu
import torch

from config import (
    BOS_ID,
    CHECKPOINT_PATH,
    EOS_ID,
    EVAL_BATCH_SIZE,
    LOG_CSV,
    MAX_NEW_TOKENS,
    NUM_ATTENTION_PLOTS,
    NUM_SAMPLES,
    OUTPUTS_DIR,
    PAD_ID,
    RESULTS_DIR,
    TOKENIZER_MODEL,
    UNK_ID,
    ensure_dirs,
    get_device,
    set_seed,
    SEED,
)
from data import load_multi30k, prepare_eval
from decode import build_source_batch, greedy_decode, split_generated
from model import Transformer
from tokenizer import Tokenizer

LOSS_CURVE_PATH = os.path.join(OUTPUTS_DIR, "loss_curve.png")
SAMPLES_PATH = os.path.join(OUTPUTS_DIR, "samples.md")
SCORES_TXT_PATH = os.path.join(OUTPUTS_DIR, "scores.txt")
METRICS_JSON_PATH = os.path.join(OUTPUTS_DIR, "metrics.json")


def load_checkpoint(device):
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = ckpt["config"]
    if isinstance(config, dict) and isinstance(config.get("model"), dict):
        config = config["model"]
    model = Transformer(**config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tokenizer = None
    tok_bytes = ckpt.get("tokenizer_model")
    if tok_bytes is not None:
        try:
            tokenizer = Tokenizer.from_bytes(bytes(tok_bytes))
        except Exception as exc:  # fallback to the saved tokenizer file
            print(f"Could not load tokenizer from checkpoint bytes ({exc}); trying file")
    if tokenizer is None:
        tokenizer = Tokenizer.from_file(TOKENIZER_MODEL)
    return model, tokenizer, ckpt


def decode_examples(model, tokenizer, examples, device):
    model.eval()
    hypotheses = []
    for start in range(0, len(examples), EVAL_BATCH_SIZE):
        batch = examples[start : start + EVAL_BATCH_SIZE]
        src = build_source_batch([ex["src_ids"] for ex in batch], device)
        ys = greedy_decode(model, src, max_new_tokens=MAX_NEW_TOKENS)
        for gen_ids in split_generated(ys):
            hypotheses.append(tokenizer.decode(gen_ids))
    return hypotheses


def compute_scores(hypotheses, references):
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])
    return bleu, chrf


def plot_loss_curve(log_csv, out_path):
    with open(log_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError("log.csv is empty")
    epochs = [int(r["epoch"]) for r in rows]
    train_losses = [float(r["train_loss"]) for r in rows]
    val_losses = [float(r["val_loss"]) for r in rows]
    best_idx = min(range(len(val_losses)), key=val_losses.__getitem__)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, marker="o", label="Training loss")
    ax.plot(epochs, val_losses, marker="s", label="Validation loss")
    ax.scatter(
        [epochs[best_idx]],
        [val_losses[best_idx]],
        color="red",
        zorder=5,
        label=f"Best val loss {val_losses[best_idx]:.3f} (epoch {epochs[best_idx]})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross entropy loss (per non-pad token)")
    ax.set_title("Training and validation loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def format_samples(test_examples, hypotheses, n):
    lines = [
        "# Test samples\n\n",
        "Greedy decoding with the best checkpoint (max 50 new tokens).\n\n",
        "Source is English; reference and model output are German.\n\n",
    ]
    for i in range(min(n, len(test_examples))):
        ex = test_examples[i]
        lines.append(f"## Example {i + 1}\n\n")
        lines.append(f"**English:** {ex['source']}\n\n")
        lines.append(f"**Reference (German):** {ex['target']}\n\n")
        lines.append(f"**Model (German):** {hypotheses[i]}\n\n")
        lines.append("---\n\n")
    return "".join(lines)


def display_piece(tokenizer, token_id):
    if token_id == PAD_ID:
        return "<pad>"
    if token_id == UNK_ID:
        return "<unk>"
    if token_id == BOS_ID:
        return "<bos>"
    if token_id == EOS_ID:
        return "<eos>"
    piece = tokenizer.id_to_piece(token_id)
    return piece.replace("\u2581", "_")


def plot_cross_attention(model, tokenizer, example, example_index, out_path, device):
    model.eval()
    src = build_source_batch([example["src_ids"]], device)  # (1, S)
    ys = greedy_decode(model, src, max_new_tokens=MAX_NEW_TOKENS)  # (1, 1 + n)
    row = ys[0].tolist()
    if EOS_ID in row[1:]:
        eos_pos = row.index(EOS_ID, 1)
        seq = row[: eos_pos + 1]
    else:
        seq = row
    dec_in = torch.tensor([seq[:-1]], dtype=torch.long, device=device)  # (1, T)
    with torch.no_grad():
        _, weights = model(src, dec_in, return_attention=True)  # (1, H, T, S)
    avg = weights[0].mean(dim=0).cpu().numpy()  # (T, S)

    src_ids = src[0].tolist()  # (S,) no padding for a single sequence
    x_labels = [display_piece(tokenizer, i) for i in src_ids]
    y_labels = [display_piece(tokenizer, i) for i in seq[1:]]

    fig, ax = plt.subplots(
        figsize=(max(7.0, 0.45 * len(x_labels) + 2.5), max(4.5, 0.38 * len(y_labels) + 2.5))
    )
    im = ax.imshow(avg, aspect="auto", cmap="viridis", interpolation="nearest")
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("Source tokens (English)")
    ax.set_ylabel("Generated tokens (German)")
    ax.set_title(
        f"Cross attention (last decoder layer, mean over heads) - test example {example_index + 1}"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    print(f"Device: {device}")

    model, tokenizer, ckpt = load_checkpoint(device)
    print(f"Loaded checkpoint from {CHECKPOINT_PATH}")
    print(
        f"Best checkpoint epoch: {ckpt.get('epoch')} | val loss: {ckpt.get('val_loss'):.6f} | "
        f"parameters: {model.count_parameters()}"
    )

    dataset = load_multi30k()
    val_examples = prepare_eval(tokenizer, dataset["validation"])
    test_examples = prepare_eval(tokenizer, dataset["test"])
    print(f"Validation examples: {len(val_examples)} | Test examples: {len(test_examples)}")

    # Validation: greedy decode (max 50 new tokens) and score against full raw German.
    val_hyps = decode_examples(model, tokenizer, val_examples, device)
    val_refs = [ex["target"] for ex in val_examples]
    val_bleu, val_chrf = compute_scores(val_hyps, val_refs)
    print(f"Validation BLEU: {val_bleu.score:.2f} | chrF: {val_chrf.score:.2f}")
    print(f"Validation BLEU signature: {val_bleu.format()}")

    # Test: run once, after all decisions are made.
    test_hyps = decode_examples(model, tokenizer, test_examples, device)
    test_refs = [ex["target"] for ex in test_examples]
    test_bleu, test_chrf = compute_scores(test_hyps, test_refs)
    print(f"Test BLEU: {test_bleu.score:.2f} | chrF: {test_chrf.score:.2f}")
    print(f"Test BLEU signature: {test_bleu.format()}")

    plot_loss_curve(LOG_CSV, LOSS_CURVE_PATH)
    print(f"Saved loss curve: {LOSS_CURVE_PATH}")

    with open(SAMPLES_PATH, "w", encoding="utf-8") as f:
        f.write(format_samples(test_examples, test_hyps, NUM_SAMPLES))
    print(f"Saved samples: {SAMPLES_PATH}")

    for i in range(NUM_ATTENTION_PLOTS):
        out_path = os.path.join(OUTPUTS_DIR, f"attention_{i + 1}.png")
        plot_cross_attention(model, tokenizer, test_examples[i], i, out_path, device)
        print(f"Saved attention plot: {out_path}")

    metrics = {
        "best_epoch": int(ckpt.get("epoch", -1)),
        "best_val_loss": float(ckpt.get("val_loss", float("nan"))),
        "epoch1_val_loss": None,
        "validation_bleu": float(val_bleu.score),
        "validation_chrf": float(val_chrf.score),
        "test_bleu": float(test_bleu.score),
        "test_chrf": float(test_chrf.score),
        "validation_examples": len(val_examples),
        "test_examples": len(test_examples),
        "dropped_training_pairs": ckpt.get("dropped_training_pairs"),
    }

    with open(LOG_CSV, newline="", encoding="utf-8") as f:
        log_rows = list(csv.DictReader(f))
    epoch1_val_loss = float(log_rows[0]["val_loss"])
    metrics["epoch1_val_loss"] = epoch1_val_loss

    unique_outputs = len(set(test_hyps))
    metrics["unique_test_outputs"] = unique_outputs

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    attention_paths = [
        os.path.join(OUTPUTS_DIR, f"attention_{i + 1}.png")
        for i in range(NUM_ATTENTION_PLOTS)
    ]
    scores_text = (
        f"Direction: English -> German\n"
        f"Checkpoint: {CHECKPOINT_PATH}\n"
        f"Best epoch: {metrics['best_epoch']}\n"
        f"Best validation loss: {metrics['best_val_loss']:.6f}\n"
        f"Epoch 1 validation loss: {metrics['epoch1_val_loss']:.6f}\n"
        f"Validation BLEU: {metrics['validation_bleu']:.2f}\n"
        f"Validation chrF: {metrics['validation_chrf']:.2f}\n"
        f"Test BLEU: {metrics['test_bleu']:.2f}\n"
        f"Test chrF: {metrics['test_chrf']:.2f}\n"
        f"Validation examples: {metrics['validation_examples']}\n"
        f"Test examples: {metrics['test_examples']}\n"
        f"Unique test outputs (of {len(test_hyps)}): {unique_outputs}\n"
        f"Dropped training pairs: {metrics['dropped_training_pairs']}\n"
    )
    with open(SCORES_TXT_PATH, "w", encoding="utf-8") as f:
        f.write(scores_text)
    print(f"Saved scores: {SCORES_TXT_PATH}")

    # Copy a few artifacts into results/ for the final report.
    os.makedirs(RESULTS_DIR, exist_ok=True)
    shutil.copyfile(LOSS_CURVE_PATH, os.path.join(RESULTS_DIR, "loss_curve.png"))
    with open(os.path.join(RESULTS_DIR, "samples.md"), "w", encoding="utf-8") as f:
        f.write(format_samples(test_examples, test_hyps, 10))
    shutil.copyfile(SCORES_TXT_PATH, os.path.join(RESULTS_DIR, "scores.txt"))

    # Final checks.
    check1 = metrics["best_val_loss"] < metrics["epoch1_val_loss"]
    check2 = unique_outputs > 1
    required_files = [LOG_CSV, LOSS_CURVE_PATH, SAMPLES_PATH, SCORES_TXT_PATH] + attention_paths
    missing = [p for p in required_files if not os.path.exists(p)]
    check3 = len(missing) == 0

    print(
        f"Check 1: best val loss {metrics['best_val_loss']:.4f} (epoch {metrics['best_epoch']}) "
        f"vs epoch 1 val loss {metrics['epoch1_val_loss']:.4f} -> {check1}"
    )
    print(f"Check 2: unique test outputs {unique_outputs}/{len(test_hyps)} -> {check2}")
    print(f"Check 3: required files present = {check3} (missing: {missing})")
    if not check1:
        raise AssertionError("Check 1 failed: best validation loss is not below epoch 1 loss")
    if not check2:
        raise AssertionError("Check 2 failed: outputs do not differ across inputs")
    if not check3:
        raise AssertionError(f"Check 3 failed: missing outputs {missing}")
    print("EVALUATION CHECKS PASSED")


if __name__ == "__main__":
    main()
