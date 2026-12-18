"""Download a random candidate pool from HuggingFaceTB/smollm-corpus.

    python -m data_pipeline.download                    # all three sources
    python -m data_pipeline.download --sources python-edu

cosmopedia-v2 / fineweb-edu-dedup: every parquet file in the subset is split into its
1000-row row groups, all row groups across all files are shuffled together, and we
download row groups from that shuffled list until we have TARGET * POOL_FACTOR rows.

python-edu: the HF dataset only has file metadata (blob ids). We take a random,
per-repo-capped set of blob ids and fetch their contents from the public Software
Heritage S3 bucket.

Both stages are resumable: re-running skips work that has already been written.
"""
import argparse
import gzip
import json
import math
import random
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

from .hf_parquet import RemoteParquet
from .settings import (
    CACHE_DIR, CANDIDATES_DIR, COSMOPEDIA, FINEWEB, HF_REPO, POOL_FACTORS, PYTHON,
    PYTHON_MAX_BYTES, PYTHON_MAX_FILES_PER_REPO_CANDIDATES, PYTHON_MIN_BYTES, SEED, SOURCES, TARGETS,
)

ROW_GROUPS_PER_CHUNK = 100
PYTHON_FILES_PER_SHARD = 25_000
SWH_URL = "https://softwareheritage.s3.amazonaws.com/content/{blob_id}"


def _write_parquet_atomic(table: pa.Table, path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.rename(path)


# ---------------------------------------------------------------- HF row groups

def _transform_cosmopedia(t: pa.Table, fi: int, rg: int) -> pa.Table:
    ids = pa.array([f"cosmo-{fi:03d}-{rg:03d}-{i:04d}" for i in range(t.num_rows)])
    return pa.table({
        "id": ids,
        "text": t["text"],
        "prompt": t["prompt"],
        "token_length": t["token_length"],
        "format": t["format"],
        "audience": t["audience"],
        "seed_data": t["seed_data"],
    })


def _transform_fineweb(t: pa.Table, fi: int, rg: int) -> pa.Table:
    meta = t["metadata"].combine_chunks()
    field = lambda name: pc.struct_field(meta, name)
    return pa.table({
        "id": t["id"],
        "text": t["text"],
        "url": field("url"),
        "dump": field("dump"),
        "language_score": field("language_score"),
        "token_count": field("token_count"),
        "score": field("score"),
        "int_score": field("int_score"),
    })


TRANSFORMS = {COSMOPEDIA: _transform_cosmopedia, FINEWEB: _transform_fineweb}


def plan_hf_source(source: str, threads: int):
    """Shuffled list of (file_index, row_group) to download, plus file handles."""
    files = sorted(
        f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset")
        if f.startswith(source + "/") and f.endswith(".parquet")
    )
    with ThreadPoolExecutor(min(threads, 16)) as ex:
        remotes = list(tqdm(ex.map(lambda f: RemoteParquet(HF_REPO, f, CACHE_DIR), files),
                            total=len(files), desc=f"{source}: reading parquet footers"))

    plan_path = CACHE_DIR / f"plan_{source}.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        assert plan["files"] == files, "file list changed since the plan was made"
        return remotes, [tuple(x) for x in plan["row_groups"]]

    all_rgs = [(fi, rg, r.metadata.row_group(rg).num_rows)
               for fi, r in enumerate(remotes) for rg in range(r.metadata.num_row_groups)]
    random.Random(SEED).shuffle(all_rgs)
    pool_rows = int(TARGETS[source] * POOL_FACTORS[source])
    chosen, rows = [], 0
    for fi, rg, n in all_rgs:
        if rows >= pool_rows:
            break
        chosen.append((fi, rg))
        rows += n
    total_rows = sum(n for _, _, n in all_rgs)
    plan = {
        "source": source, "seed": SEED, "files": files,
        "total_row_groups": len(all_rgs), "total_rows": total_rows,
        "pool_rows": rows, "row_groups": chosen,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan))
    print(f"{source}: sampling {len(chosen):,} of {len(all_rgs):,} row groups "
          f"({rows:,} of {total_rows:,} rows, {rows / total_rows:.2%}) from {len(files)} files")
    return remotes, chosen


def download_hf_source(source: str, threads: int, max_rgs: int | None) -> None:
    remotes, planned = plan_hf_source(source, threads)
    out_dir = CANDIDATES_DIR / source
    out_dir.mkdir(parents=True, exist_ok=True)

    done = set()
    for sidecar in out_dir.glob("chunk_*.json"):
        done.update(tuple(x) for x in json.loads(sidecar.read_text())["row_groups"])
    todo = [x for x in planned if x not in done]
    if max_rgs is not None:
        todo = todo[:max_rgs]
    print(f"{source}: {len(done):,} row groups already downloaded, {len(todo):,} to go")
    if not todo:
        return

    next_chunk = max((int(p.stem.split("_")[1]) for p in out_dir.glob("chunk_*.json")), default=-1) + 1
    transform = TRANSFORMS[source]
    buffer, buffer_keys = [], []
    bytes_done = 0
    lock = threading.Lock()

    def fetch(key):
        nonlocal bytes_done
        fi, rg = key
        t = remotes[fi].read_row_group(rg)
        with lock:
            bytes_done += remotes[fi].metadata.row_group(rg).total_byte_size
        return key, transform(t, fi, rg)

    def flush():
        nonlocal next_chunk, buffer, buffer_keys
        if not buffer:
            return
        path = out_dir / f"chunk_{next_chunk:05d}.parquet"
        _write_parquet_atomic(pa.concat_tables(buffer), path)
        path.with_suffix(".json").write_text(json.dumps({"row_groups": buffer_keys}))
        next_chunk += 1
        buffer, buffer_keys = [], []

    start = time.time()
    bar = tqdm(total=len(todo), desc=f"{source}: row groups", unit="rg")
    with ThreadPoolExecutor(threads) as ex:
        it = iter(todo)
        inflight = set()
        for key in it:
            inflight.add(ex.submit(fetch, key))
            if len(inflight) >= threads * 2:
                break
        while inflight:
            finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                key, table = fut.result()
                buffer.append(table)
                buffer_keys.append(key)
                bar.update(1)
                if len(buffer) >= ROW_GROUPS_PER_CHUNK:
                    flush()
                nxt = next(it, None)
                if nxt is not None:
                    inflight.add(ex.submit(fetch, nxt))
            bar.set_postfix(MBps=f"{bytes_done / 1e6 / (time.time() - start):.1f}")
    flush()
    bar.close()


# ---------------------------------------------------------------- python-edu

def python_candidates() -> pa.Table:
    path = CACHE_DIR / "python_candidates.parquet"
    if path.exists():
        return pq.read_table(path)

    files = sorted(
        f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset")
        if f.startswith(PYTHON + "/") and f.endswith(".parquet")
    )
    tables = [pq.read_table(hf_hub_download(HF_REPO, f, repo_type="dataset",
                                            local_dir=CACHE_DIR / "hf"))
              for f in files]
    meta = pa.concat_tables(tables)
    total = meta.num_rows
    size_ok = pc.and_(pc.greater_equal(meta["length_bytes"], PYTHON_MIN_BYTES),
                      pc.less_equal(meta["length_bytes"], PYTHON_MAX_BYTES))
    meta = meta.filter(size_ok)

    rng = np.random.default_rng(SEED)
    order = rng.permutation(meta.num_rows)
    repo_codes = pc.dictionary_encode(meta["repo_name"]).combine_chunks().indices.to_numpy()
    codes = repo_codes[order]
    # occurrence rank of each repo within the shuffled order
    by_repo = np.argsort(codes, kind="stable")
    sorted_codes = codes[by_repo]
    group_start = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    first_pos = np.repeat(group_start, np.diff(np.r_[group_start, len(codes)]))
    rank = np.empty_like(by_repo)
    rank[by_repo] = np.arange(len(codes)) - first_pos
    keep = order[rank < PYTHON_MAX_FILES_PER_REPO_CANDIDATES]

    n = int(TARGETS[PYTHON] * POOL_FACTORS[PYTHON])
    cand = meta.take(pa.array(keep[:n]))
    pq.write_table(cand, path, compression="zstd")
    stats = {
        "metadata_rows": total, "rows_within_size_limits": meta.num_rows,
        "rows_after_repo_cap": int(len(keep)), "candidates": cand.num_rows,
        "unique_repos_in_dataset": int(repo_codes.max() + 1),
    }
    (CACHE_DIR / "python_candidates_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"{PYTHON}: {stats}")
    return cand


def _fetch_blob(blob_id: str) -> str | None:
    from .hf_parquet import _retry_sleep, _session
    for attempt in range(6):
        try:
            r = _session().get(SWH_URL.format(blob_id=blob_id), timeout=60)
        except requests.RequestException:
            _retry_sleep(attempt)
            continue
        if r.status_code == 200:
            try:
                return gzip.decompress(r.content).decode("utf-8", errors="ignore")
            except OSError:
                return r.content.decode("utf-8", errors="ignore")
        if r.status_code in (403, 404):
            return None
        _retry_sleep(attempt, r)
    return None


def download_python(threads: int, max_shards: int | None, shard_mod: int = 1, shard_rem: int = 0) -> None:
    cand = python_candidates()
    out_dir = CANDIDATES_DIR / PYTHON
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(cand.num_rows / PYTHON_FILES_PER_SHARD)
    todo = [i for i in range(n_shards)
            if i % shard_mod == shard_rem and not (out_dir / f"chunk_{i:05d}.parquet").exists()]
    if max_shards is not None:
        todo = todo[:max_shards]
    print(f"{PYTHON}: {n_shards} shards total, {len(todo)} to fetch in this process "
          f"({PYTHON_FILES_PER_SHARD:,} files each)")

    bar = tqdm(total=len(todo) * PYTHON_FILES_PER_SHARD, desc=f"{PYTHON}: files", unit="file")
    with ThreadPoolExecutor(threads) as ex:
        for i in todo:
            shard = cand.slice(i * PYTHON_FILES_PER_SHARD, PYTHON_FILES_PER_SHARD)
            blob_ids = shard["blob_id"].to_pylist()
            texts = []
            for text in ex.map(_fetch_blob, blob_ids):
                texts.append(text)
                bar.update(1)
            ok = pa.array([t is not None for t in texts])
            table = pa.table({
                "id": shard["blob_id"],
                "text": pa.array(texts, pa.string()),
                "repo_name": shard["repo_name"],
                "path": shard["path"],
                "length_bytes": shard["length_bytes"],
                "score": shard["score"],
                "int_score": shard["int_score"],
            }).filter(ok)
            _write_parquet_atomic(table, out_dir / f"chunk_{i:05d}.parquet")
            (out_dir / f"chunk_{i:05d}.json").write_text(json.dumps(
                {"requested": len(blob_ids), "fetched": table.num_rows}))
    bar.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", default=SOURCES, choices=SOURCES)
    ap.add_argument("--hf-threads", type=int, default=48)
    ap.add_argument("--s3-threads", type=int, default=192)
    ap.add_argument("--max-rgs", type=int, default=None, help="only fetch this many more row groups (testing)")
    ap.add_argument("--max-shards", type=int, default=None, help="only fetch this many python-edu shards (testing)")
    ap.add_argument("--shard-mod", type=int, default=1,
                    help="split python-edu shards across processes: this process takes shard %% mod == rem")
    ap.add_argument("--shard-rem", type=int, default=0)
    args = ap.parse_args()

    for source in args.sources:
        if source == PYTHON:
            download_python(args.s3_threads, args.max_shards, args.shard_mod, args.shard_rem)
        else:
            download_hf_source(source, args.hf_threads, args.max_rgs)


if __name__ == "__main__":
    main()
