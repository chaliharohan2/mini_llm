"""Pick the final 10M documents from the downloaded candidate pool.

    python -m data_pipeline.select_samples

1. Annotate every candidate: topic (from the Cosmopedia prompt, else the topic
   classifier), web page type / domain / crawl year, Python domain / file kind.
2. Per source, weight each candidate by prod(p(label) ** (alpha - 1)) over the label
   columns in settings.TEMPERATURES (flattens skewed distributions), apply per-website
   and per-repo caps, and draw exactly TARGETS[source] documents by weighted sampling
   without replacement.
3. Write all selected documents, globally shuffled across sources, to
   final/shard_XXXX.parquet with one unified schema.
"""
import argparse
import json
import multiprocessing as mp
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

from . import topic_classifier
from .settings import (
    ANNOTATIONS_DIR, CANDIDATES_DIR, COSMOPEDIA, FINAL_DIR, FINEWEB, FINEWEB_MAX_DOMAIN_SHARE,
    NUM_FINAL_SHARDS, PYTHON, PYTHON_MAX_FILES_PER_REPO, SEED, SOURCES, TARGETS, TEMPERATURES,
)
from .taxonomy import (
    dump_year, page_type, python_profile, split_url, topic_from_path, topic_group, topic_path_from_prompt,
)

FINAL_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("source", pa.string()),
    ("text", pa.string()),
    ("n_chars", pa.int32()),
    ("category", pa.string()),        # topic group for text, domain for python
    ("doc_type", pa.string()),        # cosmopedia format / web page type / python file kind
    ("topic", pa.string()),           # BISAC top-level subject
    ("topic_path", pa.string()),      # full BISAC path (cosmopedia prompts that have one)
    ("topic_predicted", pa.bool_()),  # topic came from the classifier, not the prompt
    ("audience", pa.string()),
    ("seed_data", pa.string()),
    ("prompt", pa.string()),
    ("url", pa.string()),
    ("domain", pa.string()),
    ("dump", pa.string()),
    ("year", pa.int16()),
    ("edu_score", pa.float32()),
    ("edu_int_score", pa.int8()),
    ("repo_name", pa.string()),
    ("path", pa.string()),
    ("imports", pa.string()),
])

ANNOTATION_COLUMNS = {
    COSMOPEDIA: ["category", "doc_type", "topic", "topic_path", "topic_predicted", "audience", "seed_data"],
    FINEWEB: ["category", "doc_type", "page_type", "topic", "topic_predicted", "domain", "year"],
    PYTHON: ["category", "doc_type", "imports", "repo_name"],
}

AUDIENCE_TYPOS = {"college_studnets": "college_students", "high_school_studnets": "high_school_students"}

_MODEL = None


def _predict_topics(texts: list[str]) -> list[str]:
    if not texts:
        return []
    return list(_MODEL.predict([t[:topic_classifier.MAX_CHARS] for t in texts]))


def _annotate_batch(source: str, b: dict) -> dict:
    n = len(b["text"])
    out = {"n_chars": [len(t) for t in b["text"]]}
    if source == COSMOPEDIA:
        paths = [topic_path_from_prompt(p) for p in b["prompt"]]
        topics = [topic_from_path(p) if p else None for p in paths]
        need = [i for i, t in enumerate(topics) if t is None]
        predicted = _predict_topics([b["text"][i] for i in need])
        for i, t in zip(need, predicted):
            topics[i] = t
        need_set = set(need)
        out.update(
            topic=topics, topic_path=paths, topic_predicted=[i in need_set for i in range(n)],
            category=[topic_group(t) for t in topics], doc_type=b["format"],
            audience=[AUDIENCE_TYPOS.get(a, a) for a in b["audience"]], seed_data=b["seed_data"],
        )
    elif source == FINEWEB:
        topics = _predict_topics(b["text"])
        urls = [split_url(u) for u in b["url"]]
        out.update(
            topic=topics, topic_predicted=[True] * n, category=[topic_group(t) for t in topics],
            page_type=[page_type(u) for u in b["url"]], domain=[d for _, d, _ in urls],
            year=[dump_year(d) for d in b["dump"]],
        )
        out["doc_type"] = out["page_type"]
    else:
        prof = [python_profile(t, p, r) for t, p, r in zip(b["text"], b["path"], b["repo_name"])]
        out.update(
            category=[p[0] for p in prof], doc_type=[p[1] for p in prof],
            imports=[",".join(p[2][:20]) for p in prof], repo_name=b["repo_name"],
        )
    return out


def _annotate_chunk(job) -> str:
    source, chunk_path, out_path = job
    if out_path.exists():
        return str(out_path)
    cols = {
        COSMOPEDIA: ["text", "prompt", "format", "audience", "seed_data"],
        FINEWEB: ["text", "url", "dump"],
        PYTHON: ["text", "path", "repo_name"],
    }[source]
    parts = []
    for batch in pq.ParquetFile(chunk_path).iter_batches(batch_size=5_000, columns=cols):
        parts.append(pa.table(_annotate_batch(source, batch.to_pydict())))
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(pa.concat_tables(parts), tmp)
    tmp.rename(out_path)
    return str(out_path)


def annotate(workers: int) -> None:
    global _MODEL
    _MODEL = topic_classifier.load_or_train()
    jobs = []
    for source in SOURCES:
        (ANNOTATIONS_DIR / source).mkdir(parents=True, exist_ok=True)
        for chunk in sorted((CANDIDATES_DIR / source).glob("chunk_*.parquet")):
            jobs.append((source, chunk, ANNOTATIONS_DIR / source / chunk.name))
    # fork after loading the model so workers share its memory
    with mp.get_context("fork").Pool(workers) as pool:
        for _ in tqdm(pool.imap_unordered(_annotate_chunk, jobs), total=len(jobs), desc="annotating"):
            pass


# ---------------------------------------------------------------- selection

def _codes(column: pa.ChunkedArray) -> np.ndarray:
    col = pc.fill_null(column.cast(pa.string()), "Unknown")
    return pc.dictionary_encode(col).combine_chunks().indices.to_numpy()


def _cap_rank(group_codes: np.ndarray, order: np.ndarray) -> np.ndarray:
    """For each position in `order`, how many earlier positions share its group."""
    codes = group_codes[order]
    by_group = np.argsort(codes, kind="stable")
    sorted_codes = codes[by_group]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_codes)) + 1]
    first = np.repeat(starts, np.diff(np.r_[starts, len(codes)]))
    rank = np.empty(len(codes), dtype=np.int64)
    rank[by_group] = np.arange(len(codes)) - first
    return rank


def select_source(source: str, rng: np.random.Generator):
    chunks = sorted((CANDIDATES_DIR / source).glob("chunk_*.parquet"))
    ann = pa.concat_tables([pq.read_table(ANNOTATIONS_DIR / source / c.name) for c in chunks])
    sizes = [pq.ParquetFile(c).metadata.num_rows for c in chunks]
    assert sum(sizes) == ann.num_rows, f"{source}: annotations out of date, delete {ANNOTATIONS_DIR}"
    n_pool, target = ann.num_rows, TARGETS[source]
    if n_pool < target:
        raise SystemExit(f"{source}: only {n_pool:,} candidates for target {target:,}; download more")

    weights = np.ones(n_pool)
    for col, alpha in TEMPERATURES[source].items():
        codes = _codes(ann[col])
        share = np.bincount(codes) / n_pool
        weights *= share[codes] ** (alpha - 1.0)
    weights /= np.median(weights)

    # Efraimidis-Spirakis weighted sampling without replacement: top-k of log(u) / w
    keys = np.log(rng.random(n_pool)) / weights
    order = np.argsort(-keys)

    cap_col, cap = {
        FINEWEB: ("domain", max(1, int(FINEWEB_MAX_DOMAIN_SHARE * target))),
        PYTHON: ("repo_name", PYTHON_MAX_FILES_PER_REPO),
    }.get(source, (None, None))
    if cap_col:
        order = order[_cap_rank(_codes(ann[cap_col]), order) < cap]
    if len(order) < target:
        raise SystemExit(f"{source}: caps leave only {len(order):,} candidates for target {target:,}")
    chosen = np.sort(order[:target])

    stats = {"pool": n_pool, "selected": target, "cap": {"column": cap_col, "max": cap} if cap_col else None,
             "distributions": {}}
    for col in TEMPERATURES[source]:
        pool_counts = pc.value_counts(pc.fill_null(ann[col].cast(pa.string()), "Unknown")).to_pylist()
        sel_counts = pc.value_counts(
            pc.fill_null(ann[col].take(pa.array(chosen)).cast(pa.string()), "Unknown")).to_pylist()
        stats["distributions"][col] = {
            "pool": {d["values"]: d["counts"] for d in pool_counts},
            "selected": {d["values"]: d["counts"] for d in sel_counts},
        }

    offsets = np.r_[0, np.cumsum(sizes)]
    per_chunk = {c: chosen[(chosen >= offsets[i]) & (chosen < offsets[i + 1])] - offsets[i]
                 for i, c in enumerate(chunks)}
    return per_chunk, stats


def _unified(source: str, cand: pa.Table, ann: pa.Table) -> pa.Table:
    n = cand.num_rows
    cols = {"id": cand["id"], "source": pa.array([source] * n), "text": cand["text"]}
    for name in ann.column_names:
        if name in FINAL_SCHEMA.names:
            cols[name] = ann[name]
    if source == COSMOPEDIA:
        cols["prompt"] = cand["prompt"]
    elif source == FINEWEB:
        cols.update(url=cand["url"], dump=cand["dump"], edu_score=cand["score"], edu_int_score=cand["int_score"])
    else:
        cols.update(path=cand["path"], edu_score=cand["score"], edu_int_score=cand["int_score"])
    arrays = [cols[f.name].cast(f.type) if f.name in cols else pa.nulls(n, f.type) for f in FINAL_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=FINAL_SCHEMA)


def _write_final_shard(i: int) -> None:
    bucket = FINAL_DIR / "_buckets" / f"bucket_{i:04d}.parquet"
    t = pq.read_table(bucket)
    t = t.take(pa.array(np.random.default_rng(SEED + 1 + i).permutation(t.num_rows)))
    out = FINAL_DIR / f"shard_{i:04d}.parquet"
    pq.write_table(t, out.with_suffix(".parquet.tmp"), compression="zstd", row_group_size=5_000)
    out.with_suffix(".parquet.tmp").rename(out)
    bucket.unlink()


def build_final(selection: dict, workers: int) -> None:
    if FINAL_DIR.exists():
        shutil.rmtree(FINAL_DIR)
    bucket_dir = FINAL_DIR / "_buckets"
    bucket_dir.mkdir(parents=True)
    writers = [pq.ParquetWriter(bucket_dir / f"bucket_{i:04d}.parquet", FINAL_SCHEMA, compression="zstd")
               for i in range(NUM_FINAL_SHARDS)]
    rng = np.random.default_rng(SEED)
    jobs = [(s, c, rows) for s in SOURCES for c, rows in selection[s].items() if len(rows)]
    for source, chunk, rows in tqdm(jobs, desc="writing selected docs"):
        idx = pa.array(rows)
        cand = pq.read_table(chunk).take(idx)
        ann = pq.read_table(ANNOTATIONS_DIR / source / chunk.name).take(idx)
        table = _unified(source, cand, ann)
        buckets = rng.integers(0, NUM_FINAL_SHARDS, size=table.num_rows)
        order = np.argsort(buckets, kind="stable")
        bounds = np.searchsorted(buckets[order], np.arange(NUM_FINAL_SHARDS + 1))
        for b in range(NUM_FINAL_SHARDS):
            if bounds[b + 1] > bounds[b]:
                writers[b].write_table(table.take(pa.array(order[bounds[b]:bounds[b + 1]])))
        del cand, ann, table
    for w in writers:
        w.close()
    # each worker holds a whole shard (~50k docs) in memory
    with mp.get_context("spawn").Pool(min(workers, 4)) as pool:
        list(tqdm(pool.imap_unordered(_write_final_shard, range(NUM_FINAL_SHARDS)),
                  total=NUM_FINAL_SHARDS, desc="shuffling shards"))
    bucket_dir.rmdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, min(12, mp.cpu_count() - 2)))
    args = ap.parse_args()

    annotate(args.workers)
    rng = np.random.default_rng(SEED)
    selection, stats = {}, {}
    for source in SOURCES:
        selection[source], stats[source] = select_source(source, rng)
        print(f"{source}: selected {stats[source]['selected']:,} of {stats[source]['pool']:,} candidates")
    build_final(selection, args.workers)
    stats["temperatures"] = TEMPERATURES
    stats["targets"] = TARGETS
    stats["topic_classifier"] = json.loads(topic_classifier.METRICS_PATH.read_text())
    (FINAL_DIR / "selection_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote {NUM_FINAL_SHARDS} shards to {FINAL_DIR}")


if __name__ == "__main__":
    main()
