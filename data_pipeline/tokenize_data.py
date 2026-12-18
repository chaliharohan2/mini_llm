"""Tokenize the final shards with tiktoken o200k_base into flat token files.

    python -m data_pipeline.tokenize_data

Output (datasets/smollm_corpus/tokens/):
    train.bin, val.bin   every document's tokens followed by <|endoftext|>, concatenated,
                         stored as uint32 (o200k_base has 200k ids, too many for uint16)
    train_docs.npy, val_docs.npy
                         one row per document: (start offset, length incl. EOT, source id)
    meta.json            encoding, vocab size, EOT id, token/doc counts per split and source

A document goes to val if a hash of its id falls below VAL_FRACTION, so the split is
stable across re-runs.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from tqdm import tqdm

from .settings import FINAL_DIR, SOURCES, TOKENS_DIR, VAL_FRACTION

ENCODING = "o200k_base"
DOC_DTYPE = np.dtype([("offset", np.int64), ("length", np.int32), ("source", np.uint8)])
_enc = None


def _is_val(doc_id: str, fraction: float) -> bool:
    h = int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "little")
    return h < fraction * 2 ** 64


def _tokenize_shard(job):
    global _enc
    if _enc is None:
        _enc = tiktoken.get_encoding(ENCODING)
    path, val_fraction = job
    out = {split: {"tokens": [], "lengths": [], "sources": []} for split in ("train", "val")}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2_000, columns=["id", "source", "text"]):
        ids, sources, texts = (batch.column(i).to_pylist() for i in range(3))
        for doc_id, source, toks in zip(ids, sources, _enc.encode_ordinary_batch(texts, num_threads=1)):
            toks.append(_enc.eot_token)
            o = out["val" if _is_val(doc_id, val_fraction) else "train"]
            o["tokens"].append(np.asarray(toks, dtype=np.uint32))
            o["lengths"].append(len(toks))
            o["sources"].append(SOURCES.index(source))
    result = {}
    for split, o in out.items():
        result[split] = (
            np.concatenate(o["tokens"]) if o["tokens"] else np.empty(0, np.uint32),
            np.asarray(o["lengths"], dtype=np.int32),
            np.asarray(o["sources"], dtype=np.uint8),
        )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() - 2)))
    ap.add_argument("--val-fraction", type=float, default=VAL_FRACTION)
    args = ap.parse_args()

    shards = sorted(FINAL_DIR.glob("shard_*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {FINAL_DIR}; run data_pipeline.select_samples first")
    TOKENS_DIR.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding(ENCODING)

    files = {s: open(TOKENS_DIR / f"{s}.bin.tmp", "wb") for s in ("train", "val")}
    n_tokens = {s: 0 for s in files}
    lengths = {s: [] for s in files}
    sources = {s: [] for s in files}
    start = time.time()
    jobs = [(p, args.val_fraction) for p in shards]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        bar = tqdm(pool.imap(_tokenize_shard, jobs), total=len(jobs), desc="tokenizing shards")
        for result in bar:
            for split, (toks, lens, srcs) in result.items():
                files[split].write(toks.tobytes())
                n_tokens[split] += len(toks)
                lengths[split].append(lens)
                sources[split].append(srcs)
            bar.set_postfix(Mtok_per_s=f"{(n_tokens['train'] + n_tokens['val']) / 1e6 / (time.time() - start):.1f}")

    meta = {"encoding": ENCODING, "vocab_size": enc.n_vocab, "eot_token": enc.eot_token,
            "dtype": "uint32", "val_fraction": args.val_fraction, "sources": SOURCES, "splits": {}}
    for split, f in files.items():
        f.close()
        lens = np.concatenate(lengths[split])
        srcs = np.concatenate(sources[split])
        docs = np.empty(len(lens), dtype=DOC_DTYPE)
        docs["length"] = lens
        docs["offset"] = np.r_[0, np.cumsum(lens, dtype=np.int64)[:-1]]
        docs["source"] = srcs
        assert int(lens.sum()) == n_tokens[split]
        np.save(TOKENS_DIR / f"{split}_docs.npy", docs)
        os.replace(TOKENS_DIR / f"{split}.bin.tmp", TOKENS_DIR / f"{split}.bin")
        meta["splits"][split] = {
            "documents": int(len(lens)),
            "tokens": int(n_tokens[split]),
            "by_source": {
                s: {"documents": int((srcs == i).sum()), "tokens": int(lens[srcs == i].sum())}
                for i, s in enumerate(SOURCES)
            },
        }
    (TOKENS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta["splits"], indent=2))


if __name__ == "__main__":
    main()
