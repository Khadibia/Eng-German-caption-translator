"""Interactive English-to-German translation from the command line."""

import torch

from config import (
    CHECKPOINT_PATH,
    EOS_ID,
    MAX_NEW_TOKENS,
    MAX_SEQ_LEN,
    SEED,
    TOKENIZER_MODEL,
    ensure_dirs,
    get_device,
    set_seed,
)
from decode import build_source_batch, greedy_decode, split_generated
from model import Transformer
from tokenizer import Tokenizer


def load_model_and_tokenizer(device):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    config = checkpoint["config"]
    if isinstance(config, dict) and isinstance(config.get("model"), dict):
        config = config["model"]
    model = Transformer(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tokenizer = None
    tokenizer_bytes = checkpoint.get("tokenizer_model")
    if tokenizer_bytes is not None:
        try:
            tokenizer = Tokenizer.from_bytes(bytes(tokenizer_bytes))
        except Exception:
            tokenizer = None
    if tokenizer is None:
        tokenizer = Tokenizer.from_file(TOKENIZER_MODEL)
    return model, tokenizer, checkpoint


def main():
    set_seed(SEED)
    ensure_dirs()
    device = get_device()
    model, tokenizer, checkpoint = load_model_and_tokenizer(device)
    print(f"Device: {device}")
    print(
        f"Loaded checkpoint epoch {checkpoint.get('epoch')} "
        f"(validation loss {checkpoint.get('val_loss'):.4f})"
    )
    print("English -> German translator. Type an English sentence and press Enter.")
    print("Empty line, 'quit' or Ctrl+C exits.\n")

    while True:
        try:
            text = input("English> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        text = text.strip()
        if not text or text.lower() in {"quit", "exit", "q"}:
            break

        source_ids = tokenizer.encode(text)[:MAX_SEQ_LEN]
        src = build_source_batch([source_ids], device)
        ys = greedy_decode(model, src, max_new_tokens=MAX_NEW_TOKENS)
        generated_ids = split_generated(ys, eos_id=EOS_ID)[0]
        translation = tokenizer.decode(generated_ids)
        print(f"German> {translation}\n")


if __name__ == "__main__":
    main()
