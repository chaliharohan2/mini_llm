"""Tokenizer helpers and batching over the tokenized SmolLM-corpus subset.

Usage from a training script (the project root must be on sys.path, which the model
files already do):

    from data_pipeline.data import VOCAB_SIZE, get_batch, iterate_batches, encode, decode

    x, y = get_batch("train", batch_size=64, context_length=MAX_LENGTH)   # random windows
    for x, y in iterate_batches("val", 64, MAX_LENGTH, max_batches=200):  # one pass, in order
        ...

x and y are int64 tensors of shape (batch_size, context_length); y is x shifted left by
one token, so y[:, t] is the target for x[:, :t+1]. Documents are packed back to back,
separated by EOT_TOKEN (<|endoftext|>), so windows can span document boundaries.
"""
import json

import numpy as np
import tiktoken
import torch

from .settings import SOURCES, TOKENS_DIR

tokenizer = tiktoken.get_encoding("o200k_base")
VOCAB_SIZE = tokenizer.n_vocab  # 200019: use this as the model's vocab_size
EOT_TOKEN = tokenizer.eot_token

_tokens: dict[str, np.memmap] = {}
_docs: dict[str, np.ndarray] = {}


def encode(text: str, add_eot: bool = False) -> list[int]:
    tokens = tokenizer.encode_ordinary(text)
    return tokens + [EOT_TOKEN] if add_eot else tokens


def decode(tokens) -> str:
    if isinstance(tokens, torch.Tensor):
        tokens = tokens.tolist()
    return tokenizer.decode(tokens)


def load_tokens(split: str = "train") -> np.memmap:
    """All tokens of a split as a read-only uint32 memmap (not loaded into RAM)."""
    if split not in _tokens:
        path = TOKENS_DIR / f"{split}.bin"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `python -m data_pipeline.tokenize_data`")
        _tokens[split] = np.memmap(path, dtype=np.uint32, mode="r")
    return _tokens[split]


def load_documents(split: str = "train") -> np.ndarray:
    """Per-document (offset, length, source) records; source indexes data_pipeline.settings.SOURCES."""
    if split not in _docs:
        _docs[split] = np.load(TOKENS_DIR / f"{split}_docs.npy")
    return _docs[split]


def dataset_info() -> dict:
    return json.loads((TOKENS_DIR / "meta.json").read_text())


def _to_xy(data: np.ndarray, starts: np.ndarray, context_length: int, device):
    window = data[starts[:, None] + np.arange(context_length + 1)]
    chunk = torch.from_numpy(window.astype(np.int64))
    x, y = chunk[:, :-1].contiguous(), chunk[:, 1:].contiguous()
    if device is not None:
        device = torch.device(device)
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)
    return x, y


def get_batch(split: str, batch_size: int, context_length: int, device=None,
              rng: np.random.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A batch of windows at uniformly random positions (sampling with replacement)."""
    data = load_tokens(split)
    rng = rng or np.random.default_rng()
    starts = rng.integers(0, len(data) - context_length, size=batch_size)
    return _to_xy(data, starts, context_length, device)


def num_batches(split: str, batch_size: int, context_length: int) -> int:
    """Number of batches iterate_batches yields for one full pass."""
    return ((len(load_tokens(split)) - 1) // context_length) // batch_size


def iterate_batches(split: str, batch_size: int, context_length: int, shuffle: bool = True,
                    seed: int | None = None, device=None, max_batches: int | None = None):
    """One pass over non-overlapping windows of a split, yielding (x, y) batches.

    With shuffle=True the window order is randomized (blocks of 65k windows in random
    order, each block shuffled) and the window grid gets a random offset, so each call
    gives a different epoch. The last incomplete batch is dropped.
    """
    data = load_tokens(split)
    rng = np.random.default_rng(seed)
    offset = int(rng.integers(0, context_length)) if shuffle else 0
    n_windows = (len(data) - 1 - offset) // context_length
    block = 1 << 16
    block_ids = np.arange((n_windows + block - 1) // block)
    if shuffle:
        rng.shuffle(block_ids)

    pending = np.empty(0, dtype=np.int64)
    yielded = 0
    for b in block_ids:
        windows = np.arange(b * block, min((b + 1) * block, n_windows), dtype=np.int64)
        if shuffle:
            rng.shuffle(windows)
        pending = np.concatenate([pending, offset + windows * context_length])
        while len(pending) >= batch_size:
            yield _to_xy(data, pending[:batch_size], context_length, device)
            pending = pending[batch_size:]
            yielded += 1
            if max_batches is not None and yielded >= max_batches:
                return


__all__ = ["tokenizer", "VOCAB_SIZE", "EOT_TOKEN", "SOURCES", "encode", "decode", "load_tokens",
           "load_documents", "dataset_info", "get_batch", "num_batches", "iterate_batches"]
