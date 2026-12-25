"""SentencePiece training and loading."""

import itertools
import os

import sentencepiece as spm

from config import (
    ARTIFACTS_DIR,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SP_CHARACTER_COVERAGE,
    SP_MODEL_TYPE,
    TOKENIZER_MODEL,
    TOKENIZER_PREFIX,
    UNK_ID,
    VOCAB_SIZE,
    ensure_dirs,
)

PAD_PIECE = "<pad>"
UNK_PIECE = "<unk>"
BOS_PIECE = "<bos>"
EOS_PIECE = "<eos>"


class Tokenizer:
    """Thin wrapper around a SentencePiece processor."""

    def __init__(self, sp):
        self.sp = sp
        self.vocab_size = sp.get_piece_size()

    @classmethod
    def from_file(cls, path=TOKENIZER_MODEL):
        return cls(spm.SentencePieceProcessor(model_file=path))

    @classmethod
    def from_bytes(cls, model_proto):
        return cls(spm.SentencePieceProcessor(model_proto=model_proto))

    def encode(self, text):
        """Text -> list of token ids (no special tokens added)."""
        return list(self.sp.encode(text, out_type=int))

    def decode(self, ids):
        """Token ids (without specials) -> text."""
        clean = [int(i) for i in ids if int(i) >= 4]
        return self.sp.decode(clean).strip()

    def id_to_piece(self, idx):
        return self.sp.id_to_piece(int(idx))

    def to_bytes(self):
        return self.sp.serialized_model_proto()


def train_tokenizer(train_split, force=False):
    """Train SentencePiece BPE on both English and German training lines."""
    ensure_dirs()
    if os.path.exists(TOKENIZER_MODEL) and not force:
        return Tokenizer.from_file(TOKENIZER_MODEL)

    sentences = itertools.chain(train_split["en"], train_split["de"])
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_prefix=TOKENIZER_PREFIX,
        vocab_size=VOCAB_SIZE,
        model_type=SP_MODEL_TYPE,
        character_coverage=SP_CHARACTER_COVERAGE,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        pad_piece=PAD_PIECE,
        unk_piece=UNK_PIECE,
        bos_piece=BOS_PIECE,
        eos_piece=EOS_PIECE,
        hard_vocab_limit=True,
        minloglevel=2,
    )
    tokenizer = Tokenizer.from_file(TOKENIZER_MODEL)
    if tokenizer.vocab_size != VOCAB_SIZE:
        raise RuntimeError(
            f"Tokenizer vocab size {tokenizer.vocab_size} != expected {VOCAB_SIZE}"
        )
    return tokenizer


def load_or_train_tokenizer(train_split=None, force=False):
    if os.path.exists(TOKENIZER_MODEL) and not force:
        return Tokenizer.from_file(TOKENIZER_MODEL)
    if train_split is None:
        raise FileNotFoundError(
            f"Tokenizer model not found at {TOKENIZER_MODEL}; provide train_split to train it"
        )
    return train_tokenizer(train_split, force=force)
