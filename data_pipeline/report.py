"""Dataset report (markdown + json) and a static HTML viewer of random samples.

    python -m data_pipeline.report

Writes datasets/smollm_corpus/report/{report.md, stats.json, samples.html}.
"""
import argparse
import html
import json
from collections import Counter
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .settings import (
    CACHE_DIR, COSMOPEDIA, FINAL_DIR, FINEWEB, POOL_FACTORS, PYTHON, REPORT_DIR, SEED, SOURCES, TARGETS,
    TOKENS_DIR,
)

META_COLUMNS = ["source", "n_chars", "category", "doc_type", "topic", "topic_predicted", "audience",
                "seed_data", "domain", "year", "edu_int_score", "repo_name", "imports"]
SAMPLE_COLUMNS = ["id", "source", "text", "n_chars", "category", "doc_type", "topic", "topic_path",
                  "topic_predicted", "audience", "seed_data", "prompt", "url", "domain", "dump", "year",
                  "edu_score", "repo_name", "path", "imports"]


def _counts(values) -> dict:
    c = Counter("Unknown" if v is None else str(v) for v in values)
    return dict(c.most_common())


def _pct(n, total) -> str:
    return f"{100 * n / total:.2f}%" if total else "-"


def _table(counts: dict, total: int | None = None, top: int | None = None, label: str = "Value") -> str:
    total = total or sum(counts.values())
    items = list(counts.items())[:top] if top else list(counts.items())
    rows = [f"| {label} | Docs | Share |", "|---|---:|---:|"]
    rows += [f"| {k} | {v:,} | {_pct(v, total)} |" for k, v in items]
    if top and len(counts) > top:
        rest = sum(v for _, v in list(counts.items())[top:])
        rows.append(f"| *{len(counts) - top:,} others* | {rest:,} | {_pct(rest, total)} |")
    return "\n".join(rows)


def _pool_vs_selected(dist: dict, label: str, top: int = 25) -> str:
    pool, sel = dist["pool"], dist["selected"]
    pt, st = sum(pool.values()), sum(sel.values())
    keys = sorted(set(pool) | set(sel), key=lambda k: -sel.get(k, 0))[:top]
    rows = [f"| {label} | Pool share | Selected share | Selected docs |", "|---|---:|---:|---:|"]
    rows += [f"| {k} | {_pct(pool.get(k, 0), pt)} | {_pct(sel.get(k, 0), st)} | {sel.get(k, 0):,} |" for k in keys]
    return "\n".join(rows)


def _percentiles(a: np.ndarray) -> dict:
    if len(a) == 0:
        return {}
    p = np.percentile(a, [10, 50, 90, 99])
    return {"mean": float(a.mean()), "p10": float(p[0]), "median": float(p[1]), "p90": float(p[2]),
            "p99": float(p[3]), "max": int(a.max())}


def _load_meta() -> pa.Table:
    shards = sorted(FINAL_DIR.glob("shard_*.parquet"))
    if not shards:
        raise SystemExit(f"no shards in {FINAL_DIR}; run data_pipeline.select_samples first")
    return pa.concat_tables([pq.read_table(s, columns=META_COLUMNS) for s in shards])


def compute_stats(meta: pa.Table) -> dict:
    stats = {"generated": datetime.now().isoformat(timespec="seconds"), "total_documents": meta.num_rows,
             "sources": {}}
    src = meta["source"].to_numpy(zero_copy_only=False)
    n_chars = meta["n_chars"].to_numpy()
    stats["category_all_sources"] = _counts(meta["category"].to_pylist())

    tokens_meta = TOKENS_DIR / "meta.json"
    tok = json.loads(tokens_meta.read_text()) if tokens_meta.exists() else None
    if tok:
        stats["tokens"] = tok
        doc_lens = {s: [] for s in SOURCES}
        for split in tok["splits"]:
            docs = np.load(TOKENS_DIR / f"{split}_docs.npy")
            for i, s in enumerate(SOURCES):
                doc_lens[s].append(docs["length"][docs["source"] == i])

    for s in SOURCES:
        mask = src == s
        sub = meta.filter(pa.array(mask))
        d = {"documents": int(mask.sum()), "chars": int(n_chars[mask].sum()),
             "chars_per_doc": _percentiles(n_chars[mask])}
        if tok:
            lens = np.concatenate(doc_lens[s])
            d["tokens"] = int(lens.sum())
            d["tokens_per_doc"] = _percentiles(lens)
        d["category"] = _counts(sub["category"].to_pylist())
        d["doc_type"] = _counts(sub["doc_type"].to_pylist())
        if s in (COSMOPEDIA, FINEWEB):
            d["topic"] = _counts(sub["topic"].to_pylist())
            d["topic_predicted_share"] = float(pc.mean(sub["topic_predicted"].cast(pa.float64())).as_py() or 0)
        if s == COSMOPEDIA:
            d["audience"] = _counts(sub["audience"].to_pylist())
            d["seed_data"] = _counts(sub["seed_data"].to_pylist())
        if s == FINEWEB:
            domains = _counts(sub["domain"].to_pylist())
            d["unique_domains"] = len(domains)
            d["top_domains"] = dict(list(domains.items())[:50])
            d["tld"] = _counts(x.rsplit(".", 1)[-1] if x else None for x in sub["domain"].to_pylist())
            d["year"] = dict(sorted(_counts(sub["year"].to_pylist()).items()))
            d["edu_int_score"] = dict(sorted(_counts(sub["edu_int_score"].to_pylist()).items()))
        if s == PYTHON:
            repos = _counts(sub["repo_name"].to_pylist())
            d["unique_repos"] = len(repos)
            d["top_repos"] = dict(list(repos.items())[:30])
            imports = Counter(m for row in sub["imports"].to_pylist() if row for m in row.split(","))
            d["files_importing"] = dict(imports.most_common(60))
            d["edu_int_score"] = dict(sorted(_counts(sub["edu_int_score"].to_pylist()).items()))
        stats["sources"][s] = d
    return stats


def _length_line(name: str, p: dict) -> str:
    return (f"| {name} | {p['mean']:,.0f} | {p['p10']:,.0f} | {p['median']:,.0f} | {p['p90']:,.0f} | "
            f"{p['p99']:,.0f} | {p['max']:,} |")


def write_markdown(stats: dict, selection: dict | None) -> str:
    total = stats["total_documents"]
    S = stats["sources"]
    tok = stats.get("tokens")
    md = ["# SmolLM-corpus subset: dataset report", "",
          f"Generated {stats['generated']}. Source: "
          f"[HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus).", ""]

    md += ["## Overview", "", "| Source | Docs | Share | Characters | Tokens | Tokens / doc (mean) |",
           "|---|---:|---:|---:|---:|---:|"]
    for s in SOURCES:
        d = S[s]
        t = f"{d['tokens']:,}" if "tokens" in d else "-"
        tpd = f"{d['tokens_per_doc']['mean']:,.0f}" if "tokens" in d else "-"
        md.append(f"| {s} | {d['documents']:,} | {_pct(d['documents'], total)} | {d['chars']:,} | {t} | {tpd} |")
    all_tokens = sum(S[s].get("tokens", 0) for s in SOURCES)
    md.append(f"| **Total** | **{total:,}** | 100% | **{sum(S[s]['chars'] for s in SOURCES):,}** | "
              f"**{all_tokens:,}** | |" if tok else f"| **Total** | **{total:,}** | 100% | | | |")
    md.append("")
    if tok:
        md += [f"Tokenizer: tiktoken `{tok['encoding']}` (vocab size {tok['vocab_size']:,}, "
               f"`<|endoftext|>` = {tok['eot_token']} appended after every document). Split by document:", "",
               "| Split | Docs | Tokens |", "|---|---:|---:|"]
        for split, d in tok["splits"].items():
            md.append(f"| {split} | {d['documents']:,} | {d['tokens']:,} |")
        md.append("")

    md += ["## How the sample was drawn", ""]
    for s in (COSMOPEDIA, FINEWEB):
        plan_path = CACHE_DIR / f"plan_{s}.json"
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
            files_hit = len({fi for fi, _ in plan["row_groups"]})
            md.append(f"- **{s}**: {len(plan['row_groups']):,} random row groups (1,000 docs each) out of "
                      f"{plan['total_row_groups']:,}, drawn from {files_hit} of {len(plan['files'])} parquet files "
                      f"(a {plan['pool_rows']:,}-doc candidate pool, {plan['pool_rows'] / plan['total_rows']:.1%} "
                      f"of the subset's {plan['total_rows']:,} docs).")
    py_stats = CACHE_DIR / "python_candidates_stats.json"
    if py_stats.exists():
        p = json.loads(py_stats.read_text())
        md.append(f"- **{PYTHON}**: of {p['metadata_rows']:,} files ({p['unique_repos_in_dataset']:,} repos), "
                  f"{p['rows_within_size_limits']:,} are 100 B–100 KB; a random order with at most 15 files per "
                  f"repo gave {p['candidates']:,} candidates, whose contents were fetched from the Software "
                  f"Heritage S3 bucket.")
    md += [
        f"- Candidate pools were {', '.join(f'{POOL_FACTORS[s]}x' for s in SOURCES)} the targets "
        f"({', '.join(f'{TARGETS[s]:,}' for s in SOURCES)}) for {', '.join(SOURCES)}. The final documents are "
        "a weighted sample without replacement from each pool: a document's weight is the product of "
        "`share(label) ** (alpha - 1)` over its labels, which pulls skewed distributions towards uniform "
        "(alpha=1 keeps the natural mix, alpha=0 makes every label equally likely).",
    ]
    if selection:
        for s in SOURCES:
            temps = ", ".join(f"`{c}` alpha={a}" for c, a in selection["temperatures"][s].items())
            cap = selection[s].get("cap")
            cap_txt = f"; at most {cap['max']:,} docs per `{cap['column']}`" if cap else ""
            md.append(f"  - {s}: {temps}{cap_txt}.")
        clf = selection.get("topic_classifier")
        if clf:
            md.append(
                f"- Topics are BISAC subjects. Cosmopedia prompts with a subject path use it directly; everything "
                f"else (all of FineWeb-Edu, the remaining Cosmopedia) is labeled by a hashed n-gram linear "
                f"classifier trained on {clf['train_documents']:,} labeled Cosmopedia documents (both the "
                f"generated text and the web extract its prompt was seeded with). On held-out generated texts it "
                f"gets {clf['test_accuracy_generated_topic']:.1%} of the {clf['n_topics']} subjects and "
                f"{clf['test_accuracy_generated_group']:.1%} of the topic groups right. On the held-out web "
                f"extracts it scores {clf['test_accuracy_web_extract_topic']:.1%} / "
                f"{clf['test_accuracy_web_extract_group']:.1%}, but those subject labels were attached by "
                f"search and are often only loosely related to the page, so that number understates accuracy "
                f"on web text. Treat predicted FineWeb topics as approximate.")
    md += ["- Web page type (FineWeb-Edu) and Python domain / file kind are rule-based "
           "(URL patterns; imports, path, and repo name). See `data_pipeline/taxonomy.py`.", "",
           f"Sampling seed: {SEED}.", ""]

    md += ["## Topic groups across all sources", "",
           "Python files are grouped by programming domain instead of topic.", "",
           _table(stats["category_all_sources"], total, label="Topic group / Python domain"), ""]

    md += ["## Document length", "", "Characters per document:", "",
           "| Source | Mean | p10 | Median | p90 | p99 | Max |", "|---|---:|---:|---:|---:|---:|---:|"]
    md += [_length_line(s, S[s]["chars_per_doc"]) for s in SOURCES]
    if tok:
        md += ["", "Tokens per document (including EOT):", "",
               "| Source | Mean | p10 | Median | p90 | p99 | Max |", "|---|---:|---:|---:|---:|---:|---:|"]
        md += [_length_line(s, S[s]["tokens_per_doc"]) for s in SOURCES]
    md.append("")

    c = S[COSMOPEDIA]
    md += [f"## {COSMOPEDIA} (synthetic textbooks, stories, guides)", "",
           f"{c['documents']:,} docs. {c['topic_predicted_share']:.1%} of topics are predicted "
           "(prompts without a subject path).", "",
           "### Format (type of generation)", "", _table(c["doc_type"], label="Format"), "",
           "### Target audience", "", _table(c["audience"], label="Audience"), "",
           "### Seed source (what the generation prompt was built from)", "", _table(c["seed_data"], label="Seed"), "",
           "### Topic group", "", _table(c["category"], label="Topic group"), "",
           "### Subject (BISAC top level)", "", _table(c["topic"], label="Subject"), ""]

    f = S[FINEWEB]
    md += [f"## {FINEWEB} (educational web pages)", "",
           f"{f['documents']:,} docs from {f['unique_domains']:,} distinct websites. All topics are predicted.", "",
           "### Topic group", "", _table(f["category"], label="Topic group"), "",
           "### Subject (BISAC top level, predicted)", "", _table(f["topic"], label="Subject"), "",
           "### Page type", "", _table(f["doc_type"], label="Page type"), "",
           "### Top websites", "", _table(f["top_domains"], f["documents"], label="Website"), "",
           "### Top-level domain", "", _table(f["tld"], top=20, label="TLD"), "",
           "### Common Crawl year", "", _table(f["year"], label="Year"), "",
           "### FineWeb-Edu educational score (int, 0-5)", "", _table(f["edu_int_score"], label="Score"), ""]

    p = S[PYTHON]
    md += [f"## {PYTHON} (educational Python files)", "",
           f"{p['documents']:,} files from {p['unique_repos']:,} distinct GitHub repos.", "",
           "### Domain", "", _table(p["category"], label="Domain"), "",
           "### File kind", "", _table(p["doc_type"], label="Kind"), "",
           "### Most imported modules (share of files importing it)", "",
           _table(p["files_importing"], p["documents"], top=40, label="Module"), "",
           "### Repos with the most files", "", _table(p["top_repos"], p["documents"], label="Repo"), "",
           "### Educational score (int, 0-5)", "", _table(p["edu_int_score"], label="Score"), ""]

    if selection:
        md += ["## Effect of diversity re-weighting (candidate pool vs selected)", ""]
        for s in SOURCES:
            for col, dist in selection[s]["distributions"].items():
                md += [f"### {s}: `{col}`", "", _pool_vs_selected(dist, col), ""]
    return "\n".join(md)


def _sample_rows(per_source: int, rng: np.random.Generator) -> list[dict]:
    files = [pq.ParquetFile(p) for p in sorted(FINAL_DIR.glob("shard_*.parquet"))]
    row_groups = [(f, rg) for f in files for rg in range(f.num_row_groups)]
    per_rg = max(1, per_source // 20)
    picked = {s: [] for s in SOURCES}
    for k in rng.permutation(len(row_groups)):
        f, rg = row_groups[k]
        rows = f.read_row_group(rg, columns=SAMPLE_COLUMNS).to_pylist()
        taken = Counter()
        for i in rng.permutation(len(rows)):
            s = rows[i]["source"]
            if taken[s] < per_rg and len(picked[s]) < per_source:
                picked[s].append(rows[i])
                taken[s] += 1
        if all(len(v) >= per_source for v in picked.values()):
            break
    out = [r for s in SOURCES for r in picked[s]]
    for r in out:
        if len(r["text"]) > 12_000:
            r["text"] = r["text"][:12_000]
            r["truncated"] = True
        if r.get("prompt") and len(r["prompt"]) > 6_000:
            r["prompt"] = r["prompt"][:6_000] + " …"
        if r.get("edu_score") is not None:
            r["edu_score"] = round(r["edu_score"], 2)
    return out


def write_html(samples: list[dict], stats: dict) -> str:
    payload = json.dumps(samples, ensure_ascii=False).replace("</", "<\\/")
    summary = " · ".join(f"{s}: {stats['sources'][s]['documents']:,}" for s in SOURCES)
    return HTML_TEMPLATE.replace("__DATA__", payload).replace("__SUMMARY__", html.escape(
        f"{stats['total_documents']:,} documents ({summary}). Showing {len(samples):,} random samples."))


HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>SmolLM-corpus subset: random samples</title>
<style>
  :root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#e3e3e0; --accent:#2f6fde; }
  @media (prefers-color-scheme: dark) { :root { --bg:#17181b; --card:#212226; --ink:#ececec; --muted:#9a9aa2; --line:#33343a; --accent:#7aa7ff; } }
  * { box-sizing: border-box; }
  body { margin:0; font:15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--ink); }
  header { position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line); padding:12px 24px; }
  h1 { font-size:18px; margin:0 0 4px; }
  .summary { color:var(--muted); font-size:13px; margin-bottom:10px; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  select, input, button { font:inherit; font-size:14px; padding:6px 10px; border:1px solid var(--line); border-radius:8px; background:var(--card); color:var(--ink); }
  input { min-width:220px; }
  button { cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  .pos { color:var(--muted); font-size:13px; margin-left:auto; }
  main { max-width:1100px; margin:20px auto; padding:0 24px 60px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px 22px; }
  .meta { display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }
  .tag { font-size:12px; padding:2px 8px; border-radius:999px; border:1px solid var(--line); color:var(--muted); white-space:nowrap; max-width:100%; overflow:hidden; text-overflow:ellipsis; }
  .tag b { color:var(--ink); font-weight:600; }
  .src-cosmopedia-v2 { border-color:#c084fc; } .src-fineweb-edu-dedup { border-color:#34d399; } .src-python-edu { border-color:#f59e0b; }
  a { color:var(--accent); }
  details { margin:6px 0 14px; } summary { cursor:pointer; color:var(--muted); font-size:13px; }
  pre { white-space:pre-wrap; word-wrap:break-word; margin:0; }
  .prompt { font-size:13px; background:var(--bg); border-radius:8px; padding:10px 12px; margin-top:6px; }
  .text { font-family:Georgia, serif; font-size:16px; line-height:1.6; }
  .code { font-family:ui-monospace, SFMono-Regular, Menlo, monospace; font-size:13px; line-height:1.45; background:var(--bg); padding:12px; border-radius:8px; }
  .note { color:var(--muted); font-size:13px; margin-top:12px; }
  .empty { color:var(--muted); text-align:center; padding:60px 0; }
</style></head>
<body>
<header>
  <h1>SmolLM-corpus subset: random samples</h1>
  <div class="summary">__SUMMARY__</div>
  <div class="controls">
    <select id="source"><option value="">All sources</option></select>
    <select id="category"><option value="">All topics / domains</option></select>
    <select id="doctype"><option value="">All types</option></select>
    <input id="q" type="search" placeholder="Search text, url, repo…">
    <button id="prev" title="Previous (←)">←</button>
    <button id="next" title="Next (→)">→</button>
    <button id="rand" class="primary" title="Random (R)">Random sample</button>
    <span class="pos" id="pos"></span>
  </div>
</header>
<main><div id="view"></div></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("data").textContent);
const $ = id => document.getElementById(id);
let filtered = DATA, idx = 0;
const uniq = (rows, key) => [...new Set(rows.map(r => r[key]).filter(Boolean))].sort();
function fill(sel, values, label) {
  const cur = sel.value;
  sel.innerHTML = `<option value="">${label}</option>` + values.map(v => `<option>${esc(v)}</option>`).join("");
  if (values.includes(cur)) sel.value = cur;
}
function esc(s) { return String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c])); }
function refreshOptions() {
  const bySrc = DATA.filter(r => !$("source").value || r.source === $("source").value);
  fill($("category"), uniq(bySrc, "category"), "All topics / domains");
  fill($("doctype"), uniq(bySrc, "doc_type"), "All types");
}
function applyFilters(randomize) {
  const s = $("source").value, c = $("category").value, d = $("doctype").value, q = $("q").value.toLowerCase();
  filtered = DATA.filter(r => (!s || r.source === s) && (!c || r.category === c) && (!d || r.doc_type === d) &&
    (!q || (r.text + " " + (r.url || "") + " " + (r.repo_name || "") + " " + (r.path || "")).toLowerCase().includes(q)));
  idx = randomize ? Math.floor(Math.random() * filtered.length) : 0;
  render();
}
function tag(label, value) { return value === null || value === undefined || value === "" ? "" : `<span class="tag">${label} <b>${esc(value)}</b></span>`; }
function render() {
  if (!filtered.length) { $("view").innerHTML = `<div class="card empty">No samples match these filters.</div>`; $("pos").textContent = "0 matches"; return; }
  const r = filtered[idx];
  $("pos").textContent = `${idx + 1} / ${filtered.length} matching`;
  const topic = r.topic ? (r.topic_path || r.topic) + (r.topic_predicted ? " (predicted)" : "") : null;
  const meta = [
    `<span class="tag src-${r.source}"><b>${esc(r.source)}</b></span>`,
    tag(r.source === "python-edu" ? "domain" : "topic group", r.category),
    tag(r.source === "cosmopedia-v2" ? "format" : r.source === "python-edu" ? "kind" : "page", r.doc_type),
    tag("subject", topic), tag("audience", r.audience), tag("seed", r.seed_data),
    tag("site", r.domain), tag("crawl", r.dump), tag("edu score", r.edu_score),
    tag("repo", r.repo_name), tag("path", r.path), tag("imports", r.imports),
    tag("chars", r.n_chars.toLocaleString()), tag("id", r.id),
  ].join("");
  const url = r.url ? `<div class="note" style="margin:0 0 10px"><a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.url)}</a></div>` : "";
  const prompt = r.prompt ? `<details><summary>Generation prompt</summary><pre class="prompt">${esc(r.prompt)}</pre></details>` : "";
  const body = `<pre class="${r.source === "python-edu" ? "code" : "text"}">${esc(r.text)}</pre>`;
  const trunc = r.truncated ? `<div class="note">Truncated to 12,000 characters for this viewer (full document: ${r.n_chars.toLocaleString()} chars).</div>` : "";
  $("view").innerHTML = `<div class="card"><div class="meta">${meta}</div>${url}${prompt}${body}${trunc}</div>`;
  window.scrollTo(0, 0);
}
fill($("source"), uniq(DATA, "source"), "All sources");
refreshOptions();
$("source").onchange = () => { refreshOptions(); applyFilters(true); };
$("category").onchange = $("doctype").onchange = () => applyFilters(true);
$("q").oninput = () => applyFilters(false);
$("rand").onclick = () => { idx = Math.floor(Math.random() * filtered.length); render(); };
$("prev").onclick = () => { idx = (idx - 1 + filtered.length) % filtered.length; render(); };
$("next").onclick = () => { idx = (idx + 1) % filtered.length; render(); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  if (e.key === "ArrowLeft") $("prev").click();
  if (e.key === "ArrowRight") $("next").click();
  if (e.key === "r" || e.key === "R") $("rand").click();
});
applyFilters(true);
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples-per-source", type=int, default=500)
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    meta = _load_meta()
    stats = compute_stats(meta)
    sel_path = FINAL_DIR / "selection_stats.json"
    selection = json.loads(sel_path.read_text()) if sel_path.exists() else None
    if selection:
        stats["selection"] = selection
    (REPORT_DIR / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    (REPORT_DIR / "report.md").write_text(write_markdown(stats, selection))
    samples = _sample_rows(args.samples_per_source, np.random.default_rng(SEED))
    (REPORT_DIR / "samples.html").write_text(write_html(samples, stats))
    print(f"wrote {REPORT_DIR / 'report.md'}, stats.json, samples.html ({len(samples)} samples)")


if __name__ == "__main__":
    main()
