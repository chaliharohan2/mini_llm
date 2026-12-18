from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Everything downloaded or generated lives here (gitignored).
DATA_ROOT = PROJECT_ROOT / "datasets" / "smollm_corpus"
CACHE_DIR = DATA_ROOT / "_cache"
CANDIDATES_DIR = DATA_ROOT / "candidates"
ANNOTATIONS_DIR = DATA_ROOT / "annotations"
FINAL_DIR = DATA_ROOT / "final"
TOKENS_DIR = DATA_ROOT / "tokens"
REPORT_DIR = DATA_ROOT / "report"

HF_REPO = "HuggingFaceTB/smollm-corpus"
SEED = 1337

COSMOPEDIA = "cosmopedia-v2"
FINEWEB = "fineweb-edu-dedup"
PYTHON = "python-edu"
SOURCES = [COSMOPEDIA, FINEWEB, PYTHON]

# Final number of documents per source (10M total).
TARGETS = {
    FINEWEB: 5_000_000,
    COSMOPEDIA: 3_500_000,
    PYTHON: 1_500_000,
}

# How many candidates to download per final document. The surplus is what the
# selection step uses to up-weight rare formats/topics/domains and cap dominant ones.
POOL_FACTORS = {
    FINEWEB: 1.6,
    COSMOPEDIA: 2.0,
    PYTHON: 1.25,
}

# Diversity re-weighting: each document gets weight prod(p(label) ** (alpha - 1)),
# so a label with pool share p ends up with share ~ p ** alpha (alpha=1 keeps the
# natural distribution, alpha=0 makes all labels equally likely).
TEMPERATURES = {
    COSMOPEDIA: {"doc_type": 0.5, "seed_data": 0.7, "category": 0.5, "audience": 0.8},
    FINEWEB: {"category": 0.5, "page_type": 0.7, "year": 0.7},
    PYTHON: {"category": 0.5, "doc_type": 0.8},
}

# No single website may exceed this share of the FineWeb-Edu selection.
FINEWEB_MAX_DOMAIN_SHARE = 0.0005
# No single GitHub repo may contribute more files than this.
PYTHON_MAX_FILES_PER_REPO_CANDIDATES = 15
PYTHON_MAX_FILES_PER_REPO = 10
PYTHON_MIN_BYTES = 100
PYTHON_MAX_BYTES = 100_000

NUM_FINAL_SHARDS = 200
VAL_FRACTION = 0.005
