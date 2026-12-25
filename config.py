"""Central configuration for the English -> German Transformer."""

import math
import os
import random

import numpy as np
import torch


# --- Paths ---------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LOCAL_DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "multi30k")
TOKENIZER_PREFIX = os.path.join(ARTIFACTS_DIR, "spm")
TOKENIZER_MODEL = TOKENIZER_PREFIX + ".model"
TOKENIZER_VOCAB = TOKENIZER_PREFIX + ".vocab"
CHECKPOINT_PATH = os.path.join(ARTIFACTS_DIR, "best_checkpoint.pt")
LOG_CSV = os.path.join(OUTPUTS_DIR, "log.csv")

# --- Conventions ---------------------------------------------------------
SOURCE_LANG = "en"
TARGET_LANG = "de"
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
SEED = 42

# --- Model ---------------------------------------------------------------
VOCAB_SIZE = 8000
D_MODEL = 512
NUM_HEADS = 8
D_HEAD = D_MODEL // NUM_HEADS
NUM_ENCODER_LAYERS = 3
NUM_DECODER_LAYERS = 3
D_FF = 1024
DROPOUT = 0.1
MAX_POS_LEN = 512
MAX_SEQ_LEN = 48  # max token IDs per side, before special tokens

MODEL_CONFIG = {
    "vocab_size": VOCAB_SIZE,
    "d_model": D_MODEL,
    "num_heads": NUM_HEADS,
    "num_encoder_layers": NUM_ENCODER_LAYERS,
    "num_decoder_layers": NUM_DECODER_LAYERS,
    "d_ff": D_FF,
    "dropout": DROPOUT,
    "max_len": MAX_POS_LEN,
    "pad_id": PAD_ID,
    "bos_id": BOS_ID,
    "eos_id": EOS_ID,
}

EXPECTED_PARAM_COUNT = 28_069_696

# --- Tokenizer -----------------------------------------------------------
SP_MODEL_TYPE = "bpe"
SP_CHARACTER_COVERAGE = 1.0

# --- Digit reversal task -------------------------------------------------
REVERSE_VOCAB_SIZE = 14  # 4 specials + digits 0..9 as ids 4..13
REVERSE_MIN_LEN = 3
REVERSE_MAX_LEN = 12
REVERSE_BATCH_SIZE = 64
REVERSE_LR = 3e-4
REVERSE_MAX_STEPS = 5000
REVERSE_EVAL_N = 1000
REVERSE_EVAL_SEED = 123
REVERSE_DEV_SEED = 2024
REVERSE_DEV_EVERY = 250
REVERSE_DEV_TARGET = 0.995

# --- Overfit check -------------------------------------------------------
OVERFIT_PAIRS = 32
OVERFIT_BATCH_SIZE = 32
OVERFIT_LR = 3e-4
OVERFIT_MAX_STEPS = 500
OVERFIT_TARGET_LOSS = 0.05

# --- Training ------------------------------------------------------------
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
BETAS = (0.9, 0.98)
EPS = 1e-9
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
LABEL_SMOOTHING = 0.1
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 3

# --- Evaluation ----------------------------------------------------------
EVAL_BATCH_SIZE = 64
MAX_NEW_TOKENS = 50
NUM_SAMPLES = 50
NUM_ATTENTION_PLOTS = 5


def set_seed(seed=SEED):
    """Seed random, numpy and torch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_dirs():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def load_bleu_sqrt_constant():
    return math.sqrt(D_MODEL)
