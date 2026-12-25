# English → German Transformer (from scratch)

An encoder-decoder Transformer implemented from scratch in PyTorch and trained on the Multi30k dataset to translate English sentences into German. No `nn.Transformer`, `nn.TransformerEncoderLayer`, `nn.TransformerDecoderLayer` or `nn.MultiheadAttention` is used: attention is written directly with matrix operations and hand-written masks.

**Path convention:** `~` denotes the project root directory (not the machine's home directory). All paths in this README, such as `~/artifacts/best_checkpoint.pt`, are relative to the project root. Commands are run from `~`.

## Model overview

| Component | Setting |
|---|---|
| Direction | English (source) → German (target) |
| Dataset | [`bentrevett/multi30k`](https://huggingface.co/datasets/bentrevett/multi30k) (`train`, `validation`, `test`) |
| Vocabulary | 8,000 SentencePiece BPE subwords, shared tokenizer for English and German |
| Special token IDs | pad 0, unk 1, bos 2, eos 3 |
| `d_model` | 512 |
| Attention heads | 8 heads × 64 dimensions |
| Encoder / decoder layers | 3 / 3, pre-norm |
| Feed-forward | 1024 hidden width, ReLU |
| Dropout | 0.1 |
| Label smoothing | 0.1 during training (validation loss is unsmoothed) |
| Positional encoding | sinusoidal, max length 512, added to token embeddings scaled by `sqrt(d_model)` |
| Weight sharing | none: separate source embedding, target embedding and output projection |
| Trainable parameters | 28,069,696 |
| Precision | FP32 |

Attention implements `softmax(Q K^T / sqrt(d_head)) V`, masks disallowed scores with `-inf`, applies dropout to the attention weights, uses separate Q/K/V/output linears, and returns attention weights as well as the output. Masks are boolean tensors where `True` means “may attend”.

## Dataset and data pipeline

**Source:** [`bentrevett/multi30k` on Hugging Face](https://huggingface.co/datasets/bentrevett/multi30k).

Multi30k is an English–German image-caption translation benchmark: each example pairs an English description of a photograph (from the Flickr30k-derived Multi30k data) with its German translation. This Hugging Face copy provides the text pairs with two fields, `en` (English caption) and `de` (German translation); images are not needed for training. In this project `en` is the source and `de` is the target.

| Split | Pairs | Usage in this project |
|---|---:|---|
| `train` | 29,000 | Training; filter pairs longer than 48 token IDs on either side and train the tokenizer on this split only |
| `validation` | 1,014 | Validation loss, early stopping, best-checkpoint selection and greedy-decoding BLEU/chrF |
| `test` | 1,000 | Final BLEU/chrF, 50 samples and 5 attention plots; decoded once after training decisions are complete |

Example pair from the dataset:

- `en`: “A group of men are loading cotton onto a truck”
- `de`: “Eine Gruppe von Männern lädt Baumwolle auf einen Lastwagen”

Loading and local caching (`data.py`):

```python
from datasets import load_dataset

ds = load_dataset("bentrevett/multi30k")
# fields: "en" (English source) and "de" (German target)
```

- On first load, the dataset is downloaded through `datasets` and saved to the project-local folder `~/data/multi30k` using `DatasetDict.save_to_disk`.
- On all later runs, `data.py` loads directly from `~/data/multi30k` via `load_from_disk`, so no Hugging Face network requests are made once the local copy exists.
- Training filters out pairs where either the English or German side has more than 48 token IDs before special tokens: **28,994 pairs kept, 6 dropped**.
- Validation and test drop nothing; the English source is truncated to 48 token IDs and scoring uses the full raw German reference.
- Batch construction pads each batch to its own longest source/target sequence.

Data conventions:

- Source sequence: `src_ids + [eos]` (English token IDs)
- Target sequence: `[bos] + tgt_ids + [eos]` (German token IDs)
- Decoder input: `target[:, :-1]`, labels: `target[:, 1:]`
- Batch first everywhere.

## Capabilities and limitations

This is a **narrow-domain image-caption translator**, not a general-purpose translator or chatbot. It was trained on Multi30k, where every training example is a short description of a photograph.

**What it can do:**

- Translate complete English image-caption sentences into German: one or two sentences in third-person present tense describing visible people, animals, objects, actions, colors and spatial relations.
- Produce fluent German for caption-style sentences such as:
  - `A black car is parked in front of a white building.` → `Ein schwarzes Auto parkt vor einem weißen Gebäude.`
  - `A white dog is running on green grass.` → `Ein weißer Hund rennt auf grünem Gras.`
  - `A group of people standing in front of an igloo.` → `Eine Gruppe von Menschen steht vor einem Iglu.`
  - `People are fixing the roof of a house.` → `Leute reparieren das Dach eines Hauses.`
- Handle source inputs up to 48 token IDs (longer English input is truncated) and generate up to 50 new German tokens with greedy decoding.
- Achieve validation BLEU/chrF **34.74 / 59.19** and test BLEU/chrF **33.27 / 59.49** on Multi30k captions.

**What it cannot do:**

- It does not translate conversational language, first-person statements, names, questions, dialogue, or arbitrary noun phrases. Those are out of domain for Multi30k.
- It has no repetition penalty, beam search, coverage control or general-domain training data; greedy decoding on short out-of-domain fragments often repeats words or invents caption relationships.
- It only translates English → German and has no pretrained multilingual knowledge.

Examples from interactive tests with `translate.py` showing the limitation:

| Input (`English>`) | Current model output (`German>`) | What happened |
|---|---|---|
| `My name is Anthony.` | `Ein Mönch ist ein Namensschild, spazieren.` | First-person conversational sentence is outside the caption domain; the model hallucinates caption-like words. |
| `an englishman with a hat` | `Ein Arbeiter mit einem Hut mit einem Hut` | A bare noun phrase; `englishman` is split into rare subword pieces (`_eng`, `l`, `ish`, `man`) and the decoder repeats `mit einem Hut`. |
| `a black car` | `Ein schwarzes Auto fährt auf einem schwarzen Auto.` | A fragment, not a caption; the model invents a vehicle relationship and repeats `Auto`. |
| `a white dog running` | `Ein weißer Hund rennt mit einem weißen Hund.` | A fragment; greedy decoding adds a second dog phrase. |

For comparison, the same checkpoint translates full caption-style sentences properly (`A black car is parked in front of a white building.` → `Ein schwarzes Auto parkt vor einem weißen Gebäude.`), confirming that the main failure mode on those short inputs is domain mismatch plus unconstrained greedy decoding. To support arbitrary English input, you would need to train on general English → German parallel data (for example conversational/OPUS/WMT-style corpora) or use a pretrained translation model. A repetition penalty or beam search could reduce repeated phrases on fragments, but it would not give the model general-world or conversational knowledge.

## Training results

Terminal run of `python train.py` on the full filtered English → German training set:

- **Epochs run:** 11 (early stopped after 3 epochs without a lower validation loss)
- **Best epoch:** 8
- **Best validation loss:** 1.8646 (unsmoothed cross entropy, averaged per non-pad German target token)
- **Epoch 1 validation loss:** 3.2852
- **Final epoch (11) validation loss:** 1.9193
- **Best-epoch training loss:** 2.1471 (includes label smoothing 0.1)
- **Final epoch (11) training loss:** 1.8601
- **Total logged training time:** 1222.02 s (~20.4 minutes)
- **Peak GPU memory:** 1300.41 MB
- **Training pairs kept / dropped:** 28,994 / 6
- **Best checkpoint:** `~/artifacts/best_checkpoint.pt` (epoch 8, validation loss 1.8646)
- **Validation BLEU / chrF:** 34.74 / 59.19
- **Test BLEU / chrF:** 33.27 / 59.49
- **Evaluation outputs:** `~/outputs/log.csv`, `~/outputs/loss_curve.png`, `~/outputs/samples.md`, `~/outputs/attention_1.png` … `~/outputs/attention_5.png`, `~/outputs/scores.txt`, `~/outputs/metrics.json`; curated copies in `~/results/`.

Per-epoch terminal log (`~/outputs/log.csv`):

| Epoch | Train loss | Validation loss | Time (s) | Peak GPU (MB) |
|---:|---:|---:|---:|---:|
| 1 | 4.917122 | 3.285152 | 89.27 | 1296.54 |
| 2 | 3.734486 | 2.608908 | 101.70 | 1298.15 |
| 3 | 3.205669 | 2.250576 | 108.55 | 1298.64 |
| 4 | 2.863897 | 2.067340 | 107.95 | 1296.73 |
| 5 | 2.619832 | 1.968890 | 116.72 | 1300.41 |
| 6 | 2.430996 | 1.917056 | 115.64 | 1298.69 |
| 7 | 2.276104 | 1.866006 | 115.84 | 1298.69 |
| 8 | 2.147076 | 1.864618 | 115.17 | 1300.41 |
| 9 | 2.035420 | 1.873317 | 119.19 | 1298.12 |
| 10 | 1.939635 | 1.888176 | 117.02 | 1298.75 |
| 11 | 1.860066 | 1.919334 | 114.97 | 1297.63 |

Training loss is the smoothed training objective; validation loss is unsmoothed. Validation loss stopped improving after epoch 8, so the checkpoint from epoch 8 is kept.

## Regularization methods

| Method | Setting | Where / notes |
|---|---|---|
| Dropout | `0.1` | embeddings, attention weights and residual branches |
| Label smoothing | `0.1` | training cross entropy only; validation loss is computed without smoothing |
| Weight decay | `0.01` | AdamW |
| Gradient clipping | max norm `1.0` | applied before each optimizer step |
| Early stopping | patience `3` epochs | stopped at epoch 11 after epochs 9–11 had no lower validation loss |
| Best-checkpoint selection | lowest validation loss | saves only when validation loss improves (`~/artifacts/best_checkpoint.pt`) |
| Weight sharing | none | separate source embedding, target embedding and output projection |
| Learning-rate schedule | none | constant `3e-4` |

The overfit sanity check (`overfit.py`) disables dropout and weight decay by design to verify the model can fit 32 pairs.

## Where are the weights?

The best checkpoint from training is saved at:

```
~/artifacts/best_checkpoint.pt
```

The checkpoint contains:

- `model_state_dict` — trained weights
- `config` — model architecture settings
- `training_config` — batch size, learning rate, betas, eps, weight decay, gradient clipping, label smoothing
- `tokenizer_model` — serialized SentencePiece model bytes
- `epoch`, `val_loss`, `dropped_training_pairs`

The tokenizer files are saved separately as `~/artifacts/spm.model` and `~/artifacts/spm.vocab`. `~/artifacts/`, `~/outputs/` and `~/results/` contents are generated files; `~/artifacts/` and `~/outputs/` are git-ignored (see `.gitignore`). To move the trained model, copy `~/artifacts/best_checkpoint.pt`.

Manual loading (run from `~`):

```python
import torch
from model import Transformer

ckpt = torch.load("artifacts/best_checkpoint.pt", map_location="cuda", weights_only=False)
model = Transformer(**ckpt["config"])
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
```

`evaluate.py` and `translate.py` load this checkpoint automatically.

## Project layout

```
config.py               settings for model, data, training, evaluation and paths
attention.py            scaled dot-product attention, multi-head attention, masks
model.py                embeddings, positional encoding, encoder/decoder layers, Transformer
tokenizer.py            SentencePiece training and tokenizer wrapper (trained on English + German)
data.py                 Multi30k local cache, filtering, tokenization helpers, batch collation
decode.py               greedy decoding and generated-sequence trimming
reverse.py              digit-reversal sanity task
overfit.py              32-pair overfit sanity check
train.py                full English → German training with early stopping and checkpointing
evaluate.py             BLEU/chrF, loss curve, samples and cross-attention plots
translate.py            interactive English → German prompt using the trained checkpoint
tests/test_attention.py attention and mask unit tests
tests/test_model.py     parameter count, causality and padding-invariance tests
~/data/                 project-local Multi30k dataset copy (created on first data load)
~/artifacts/            tokenizer files and checkpoints (generated, git-ignored)
~/outputs/              log.csv, plots, samples and scores (generated, git-ignored)
~/results/              curated copies for sharing (generated by evaluate.py)
requirements.txt   core dependencies
```

## Setup

Requirements: Python 3.10+, an NVIDIA GPU (developed on a GTX 1650 Ti, 4 GB VRAM) and a matching CUDA PyTorch build. Developed with Python 3.11 and PyTorch 2.13.0+cu126.

Install PyTorch's CUDA build first (see pytorch.org for the command matching your CUDA version), then:

```powershell
pip install datasets sentencepiece sacrebleu matplotlib pytest numpy
```

Or install the pinned direct dependencies from `requirements.txt`:

```
torch==2.13.0+cu126
datasets==4.8.4
sentencepiece==0.2.1
sacrebleu==2.6.0
matplotlib==3.10.7
pytest==9.0.1
numpy==1.26.4
```

```powershell
pip install -r requirements.txt
```

All commands are run from `~` (the project root). Data loading uses plain Python batching, so no `DataLoader` workers are needed on Windows. The Multi30k copy under `~/data/multi30k` is expected to exist locally; `train.py` and `evaluate.py` create it on first use if missing.

## How to run

### Tests

```powershell
python -m pytest -q
```

Or individual files:

```powershell
python -m pytest tests/test_attention.py -q
python -m pytest tests/test_model.py -q
```

The test suite checks scaled dot-product attention against `F.scaled_dot_product_attention`, mask shapes/values, cross-attention shape and masking, decoder causality, padding invariance, and the exact parameter count (`28,069,696`).

### Optional sanity checks

```powershell
python overfit.py
python reverse.py
```

- `overfit.py` trains on the first 32 filtered English → German pairs for up to 500 steps with dropout 0 and weight decay 0; it verifies step 0 loss is near `ln(8000)`, final loss is below 0.05, and greedy decoding reproduces at least 31/32 targets exactly.
- `reverse.py` trains on random 3–12 digit reversal batches up to 5,000 steps and checks exact match on 1,000 new sequences.

### Full training

```powershell
python train.py
```

What happens:

1. Loads Multi30k from `~/data/multi30k` (or creates the local copy once).
2. Trains a SentencePiece BPE tokenizer (vocab 8,000, `character_coverage=1.0`, pad/unk/bos/eos IDs 0–3) on both English and German training lines and saves it to `~/artifacts/spm.model`; later runs reuse it.
3. Keeps training pairs with at most 48 token IDs on both sides; reports how many were dropped.
4. Trains the Transformer in FP32 with:
   - batch size 64
   - AdamW, lr `3e-4`, betas `(0.9, 0.98)`, eps `1e-9`, weight decay `0.01`
   - gradient clipping max norm `1.0`
   - dropout `0.1`, label smoothing `0.1`, no learning-rate schedule
   - at most 30 epochs; early stopping after 3 epochs without a lower validation loss
5. Shuffles training pairs every epoch and pads each batch to its own longest source/target sequence.
6. Logs each epoch's training loss, validation loss (unsmoothed cross entropy averaged over non-pad target tokens), epoch time and peak GPU memory to `~/outputs/log.csv`.
7. Saves the checkpoint with the lowest validation loss to `~/artifacts/best_checkpoint.pt` (with config and tokenizer). Raises an error if a loss or gradient norm becomes NaN/infinite.

Training recreates `~/artifacts/` and `~/outputs/` as needed if they do not exist.

### Evaluation

```powershell
python evaluate.py
```

This loads `~/artifacts/best_checkpoint.pt` and:

1. Greedily decodes the validation set (max 50 new tokens) and reports BLEU and chrF against the full raw German references.
2. Greedily decodes the test set once and reports BLEU and chrF.
3. Writes:
   - `~/outputs/loss_curve.png` — training/validation loss curve
   - `~/outputs/samples.md` — 50 test examples with English source, German reference and model output
   - `~/outputs/attention_1.png` … `~/outputs/attention_5.png` — cross-attention from the last decoder layer, averaged over heads, with tokens on both axes for 5 test sentences
   - `~/outputs/scores.txt` and `~/outputs/metrics.json` — all metrics
4. Copies `loss_curve.png`, the first 10 samples and `scores.txt` into `~/results/`.

`BLEU` (bilingual evaluation understudy) is a corpus-level precision metric over matching n-grams (1–4 grams) between model outputs and references, with a brevity penalty for short outputs. `chrF` is a character n-gram F-score that is more tolerant of morphology and word-form differences. Both are reported by sacrebleu with default settings.

### Interactive translation

Once a checkpoint exists:

```powershell
python translate.py
```

It prompts `English>`, reads an English sentence, and prints the German translation after `German>`. Empty input, `quit`, `exit`, `q` or Ctrl+C exits. This model is intended for caption-style English; see [Capabilities and limitations](#capabilities-and-limitations) for what works and what does not.

## Implementation notes

- `attention.py` contains `scaled_dot_product_attention` and `MultiHeadAttention` plus three mask builders:
  - source padding mask `(B, 1, 1, S)`: `True` where source is not pad
  - decoder self-attention mask `(B, 1, T, T)`: target key is not pad and key position ≤ query position
  - cross-attention mask `(B, 1, 1, S)`: same as source padding
- Encoder layer: `x = x + dropout(self_attn(norm1(x)))`, then `x = x + dropout(ff(norm2(x)))`.
- Decoder layer: self-attention, cross-attention, feed-forward, each pre-norm with residual dropout.
- Final `LayerNorm` after both encoder and decoder stacks; a linear layer maps decoder outputs to vocabulary logits.
- Initialization: Xavier uniform for linear weights, zero biases, normal with std `d_model ** -0.5` for embeddings.
- Random seeds: 42 for `random`, `numpy` and `torch` via `config.set_seed`.
- `decode.py` implements greedy decoding from `bos`, stopping each sequence at `eos`, and trims generated tokens after the first `eos`.
- The tokenizer is trained from scratch on Multi30k; no pretrained models are used.
