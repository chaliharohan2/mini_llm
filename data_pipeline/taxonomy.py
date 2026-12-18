"""Labels used for diversity balancing and for the dataset report.

- Topics: Cosmopedia prompts carry a BISAC subject path ("HISTORY / Europe / France").
  Its top level (51 values) is the fine topic; TOPIC_GROUPS folds it into ~18 coarse
  domains. Documents without a label get one from the topic classifier.
- Web page type: rule-based, from the FineWeb URL.
- Python domain / file kind: rule-based, from imports, path, and repo name.
"""
import re
from functools import lru_cache
from urllib.parse import urlparse

import tldextract

TOPIC_GROUPS = {
    "Science & Nature": ["SCIENCE", "NATURE"],
    "Mathematics": ["MATHEMATICS"],
    "Computing & Technology": ["COMPUTERS", "TECHNOLOGY & ENGINEERING", "TRANSPORTATION"],
    "Medicine & Health": ["MEDICAL", "HEALTH & FITNESS"],
    "Psychology & Self-help": ["PSYCHOLOGY", "SELF-HELP", "FAMILY & RELATIONSHIPS", "BODY, MIND & SPIRIT"],
    "Business & Economics": ["BUSINESS & ECONOMICS"],
    "Law, Politics & Crime": ["LAW", "POLITICAL SCIENCE", "TRUE CRIME"],
    "History & Biography": ["HISTORY", "BIOGRAPHY & AUTOBIOGRAPHY"],
    "Social Science & Education": ["SOCIAL SCIENCE", "EDUCATION", "STUDY AIDS", "REFERENCE"],
    "Religion & Philosophy": ["RELIGION", "PHILOSOPHY"],
    "Visual Arts & Design": ["ART", "DESIGN", "ARCHITECTURE", "PHOTOGRAPHY", "ANTIQUES & COLLECTIBLES"],
    "Music & Performing Arts": ["MUSIC", "PERFORMING ARTS", "DRAMA"],
    "Literature & Language": ["FICTION", "POETRY", "LITERARY CRITICISM", "LITERARY COLLECTIONS",
                              "LANGUAGE ARTS & DISCIPLINES", "FOREIGN LANGUAGE STUDY",
                              "COMICS & GRAPHIC NOVELS", "HUMOR"],
    "Food & Cooking": ["COOKING"],
    "Home, Hobbies & Pets": ["CRAFTS & HOBBIES", "HOUSE & HOME", "GARDENING", "GAMES & ACTIVITIES", "PETS"],
    "Sports & Recreation": ["SPORTS & RECREATION"],
    "Travel & Places": ["TRAVEL"],
}
TOPIC_TO_GROUP = {t: g for g, topics in TOPIC_GROUPS.items() for t in topics}

# Children's / young-adult BISAC subjects encode audience, not topic, so they are mapped
# to an adult subject by their second level ("JUVENILE NONFICTION / Animals / Bears").
# Audience is kept separately in Cosmopedia's `audience` column.
_YOUTH_PREFIXES = ("JUVENILE", "YOUNG ADULT")
_YOUTH_SECOND_LEVEL = [
    ("science fiction", "FICTION"), ("animal", "NATURE"), ("pet", "PETS"), ("garden", "GARDENING"),
    ("recycl", "NATURE"), ("green living", "NATURE"), ("nature", "SCIENCE"), ("science", "SCIENCE"),
    ("sport", "SPORTS & RECREATION"), ("histor", "HISTORY"), ("relig", "RELIGION"), ("bible", "RELIGION"),
    ("biograph", "BIOGRAPHY & AUTOBIOGRAPHY"), ("comic", "COMICS & GRAPHIC NOVELS"),
    ("health", "HEALTH & FITNESS"), ("performing", "PERFORMING ARTS"), ("music", "MUSIC"),
    ("language", "LANGUAGE ARTS & DISCIPLINES"), ("readers", "LANGUAGE ARTS & DISCIPLINES"),
    ("books & libraries", "LANGUAGE ARTS & DISCIPLINES"), ("poetry", "POETRY"), ("photograph", "PHOTOGRAPHY"),
    ("architect", "ARCHITECTURE"), ("art", "ART"), ("technolog", "TECHNOLOGY & ENGINEERING"),
    ("transport", "TRANSPORTATION"), ("computer", "COMPUTERS"), ("math", "MATHEMATICS"),
    ("game", "GAMES & ACTIVITIES"), ("activit", "GAMES & ACTIVITIES"), ("study aid", "STUDY AIDS"),
    ("reference", "REFERENCE"), ("humor", "HUMOR"), ("school", "EDUCATION"), ("education", "EDUCATION"),
    ("concept", "EDUCATION"), ("craft", "CRAFTS & HOBBIES"), ("philosoph", "PHILOSOPHY"),
    ("house", "HOUSE & HOME"), ("career", "BUSINESS & ECONOMICS"), ("business", "BUSINESS & ECONOMICS"),
    ("law", "LAW"), ("crime", "TRUE CRIME"), ("cook", "COOKING"), ("food", "COOKING"), ("place", "TRAVEL"),
    ("travel", "TRAVEL"), ("social science", "SOCIAL SCIENCE"), ("media studies", "SOCIAL SCIENCE"),
    ("holiday", "SOCIAL SCIENCE"), ("indigenous", "SOCIAL SCIENCE"), ("first nations", "SOCIAL SCIENCE"),
    ("métis", "SOCIAL SCIENCE"), ("american", "SOCIAL SCIENCE"), ("latino", "SOCIAL SCIENCE"),
    ("multicultural", "SOCIAL SCIENCE"), ("multiracial", "SOCIAL SCIENCE"), ("lgbtq", "SOCIAL SCIENCE"),
    ("disabilit", "SOCIAL SCIENCE"), ("neurodivers", "SOCIAL SCIENCE"), ("activism", "POLITICAL SCIENCE"),
    ("volunteer", "SOCIAL SCIENCE"), ("social", "FAMILY & RELATIONSHIPS"), ("family", "FAMILY & RELATIONSHIPS"),
    ("girls", "FAMILY & RELATIONSHIPS"), ("boys", "FAMILY & RELATIONSHIPS"), ("lifestyle", "FAMILY & RELATIONSHIPS"),
    ("inspiration", "SELF-HELP"), ("personal growth", "SELF-HELP"), ("clothing", "DESIGN"),
    ("legend", "FICTION"), ("fairy", "FICTION"), ("adventure", "FICTION"), ("fantasy", "FICTION"),
    ("myster", "FICTION"), ("thriller", "FICTION"), ("paranormal", "FICTION"), ("superhero", "FICTION"),
    ("western", "FICTION"), ("spies", "FICTION"), ("bedtime", "FICTION"), ("media tie-in", "FICTION"),
    ("romance", "FICTION"), ("horror", "FICTION"), ("classics", "FICTION"), ("dystopian", "FICTION"),
]

_TOPIC_RE = re.compile(r'as part of "([^"]+)"')
_WEB_EXTRACT_RE = re.compile(r'extract from a webpage:\s*"(.*?)"\.?\s*\n', re.S)
_SNIPPET_RE = re.compile(r"[“\"](.{200,}?)[”\"]", re.S)


def topic_path_from_prompt(prompt: str) -> str | None:
    m = _TOPIC_RE.search(prompt)
    return m.group(1).strip() if m else None


def topic_from_path(path: str) -> str | None:
    """BISAC top-level subject for a subject path, or None if it isn't a usable topic."""
    parts = [p.strip() for p in path.split(" / ")]
    top = parts[0].upper()
    if top.startswith(_YOUTH_PREFIXES):
        second = parts[1].lower() if len(parts) > 1 else ""
        return next((t for key, t in _YOUTH_SECOND_LEVEL if key in second), None)
    return top if top in TOPIC_TO_GROUP else None


def topic_group(topic: str | None) -> str:
    return TOPIC_TO_GROUP.get(topic or "", "Other")


def seed_snippet(prompt: str) -> str | None:
    """The source text a Cosmopedia generation was conditioned on (web extract or chat snippet)."""
    m = _WEB_EXTRACT_RE.search(prompt) or _SNIPPET_RE.search(prompt)
    return m.group(1) if m else None


# ---------------------------------------------------------------- web pages

_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


@lru_cache(maxsize=500_000)
def split_url(url: str) -> tuple[str, str, str]:
    """(host, registered domain, public suffix)."""
    host = (urlparse(url).hostname or "").lower()
    ext = _extract(host)
    domain = ext.top_domain_under_public_suffix or host
    return host, domain, ext.suffix or ""


_PAGE_RULES = [
    ("Encyclopedia / wiki", re.compile(
        r"wikipedia\.|wiki\.|/wiki/|britannica\.com|encyclopedia|newworldencyclopedia|citizendium|infoplease|"
        r"wikiwand|everybodywiki|fandom\.com|ducksters|kiddle")),
    ("Dictionary / reference", re.compile(
        r"dictionary|thesaurus|merriam-webster|vocabulary\.com|wiktionary|reference\.com|thefreedictionary|"
        r"etymonline|wordnik|yourdictionary|definitions\.net")),
    ("Q&A / forum", re.compile(
        r"stackexchange|stackoverflow|quora\.com|reddit\.com|answers\.|/answers/|forum|/thread|/questions?/|"
        r"/discussion|community\.|/topic/|ask\.|brainly|chegg\.com/homework")),
    ("Research / academic publishing", re.compile(
        r"arxiv\.org|ncbi\.nlm\.nih\.gov|pubmed|researchgate|springer|sciencedirect|jstor|plos\.org|nature\.com|"
        r"frontiersin|mdpi\.com|semanticscholar|wiley\.com|tandfonline|sagepub|biomedcentral|oup\.com|"
        r"cambridge\.org|ssrn|ieee\.org|acm\.org|europepmc|scielo|hindawi|academia\.edu")),
    ("Science news", re.compile(
        r"sciencedaily|phys\.org|medicalxpress|eurekalert|livescience|scientificamerican|newscientist|"
        r"sciencenews|space\.com|popsci|nationalgeographic|smithsonianmag|innovations-report|bio-medicine")),
    ("Health information", re.compile(
        r"mayoclinic|webmd|healthline|medlineplus|nhs\.uk|clevelandclinic|medicalnewstoday|verywell|"
        r"hopkinsmedicine|everydayhealth|drugs\.com|patient\.info|kidshealth")),
    ("Courseware / homework help", re.compile(
        r"lessonplanet|teacherspayteachers|coursehero|studymode|ipl\.org|enotes|sparknotes|khanacademy|"
        r"shmoop|gradesaver|bartleby|cliffsnotes|study\.com|/lesson|worksheet|/course|quizlet|"
        r"education\.com|scholastic|readwritethink|byjus|toppr|ukessays|123helpme|antiessays|cram\.com|"
        r"bookrags|litcharts")),
    ("Books / literature archive", re.compile(
        r"gutenberg|books\.google|archive\.org|goodreads|poetryfoundation|poets\.org|biblegateway|"
        r"sacred-texts|bartleby\.com|online-literature|questia")),
    ("Blog", re.compile(r"blog|wordpress|medium\.com|tumblr|substack|typepad|livejournal|/posts?/")),
    ("News / magazine", re.compile(
        r"news|/article|nytimes|bbc\.|theguardian|washingtonpost|cnn\.com|reuters|apnews|npr\.org|"
        r"theatlantic|time\.com|forbes|huffpost|economist|independent\.co|telegraph\.co|usatoday|"
        r"latimes|wsj\.com|bloomberg|abc\.net|cbc\.ca|aljazeera|magazine")),
    ("Dated article / post", re.compile(r"/20\d\d/\d\d/")),
]


def page_type(url: str) -> str:
    host, domain, suffix = split_url(url)
    first = suffix.split(".")[0] if suffix else ""
    if first == "gov" or ".gov" in f".{suffix}" or suffix in ("mil", "int") or ".gc.ca" in host:
        return "Government"
    if first == "edu" or ".edu" in f".{suffix}" or suffix.startswith("ac.") or ".ac." in f".{suffix}." \
            or "k12" in host or "school" in domain or "universit" in domain or "college" in domain:
        return "School / university"
    low = url.lower()
    for name, pattern in _PAGE_RULES:
        if pattern.search(low):
            return name
    if suffix == "org" or suffix.endswith(".org"):
        return "Organization / non-profit"
    return "Other website"


def dump_year(dump: str | None) -> int | None:
    m = re.match(r"CC-MAIN-(\d{4})", dump or "")
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------- python files

_IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z_][\w\.]*)\s+import|import\s+([A-Za-z_][\w\.]*(?:\s*,\s*[A-Za-z_][\w\.]*)*))",
                        re.M)
_EXERCISE_RE = re.compile(
    r"leetcode|lintcode|hackerrank|codewars|codeforces|atcoder|euler|exercism|interview|codechef|"
    r"baekjoon|boj|programmers|swea|kattis|spoj|uva|algorithm|coding[-_]?(?:challenge|problem)|"
    r"daily[-_]?coding|codingbat|advent[-_]?of[-_]?code|aoc|kata|solutions?\b|/problems?/|"
    r"data[-_]?structures?", re.I)
_LEARNING_RE = re.compile(
    r"course|learn|tutorial|exercise|lesson|homework|assignment|lab\d|lab[-_]|class|bootcamp|"
    r"beginner|basics|practice|study|udemy|coursera|cs50|python[-_]?(?:crash|100|101)|100[-_]?days", re.I)

PYTHON_DOMAINS = [
    ("Machine learning", {"torch", "tensorflow", "keras", "sklearn", "xgboost", "lightgbm", "catboost",
                          "transformers", "jax", "flax", "gym", "gymnasium", "nltk", "spacy", "gensim",
                          "torchvision", "tflearn", "theano", "mxnet", "optuna", "stable_baselines3"}),
    ("Computer vision & images", {"cv2", "PIL", "skimage", "imageio", "imutils", "dlib", "mediapipe"}),
    ("Data analysis & visualization", {"pandas", "matplotlib", "seaborn", "plotly", "statsmodels", "bokeh",
                                       "altair", "dash", "openpyxl", "xlrd", "xlwt", "pyspark", "polars"}),
    ("Scientific & numerical computing", {"numpy", "scipy", "sympy", "numba", "astropy", "Bio", "networkx",
                                          "cmath", "fractions", "decimal", "statistics", "mpmath", "pymc3",
                                          "qiskit", "rdkit", "pint"}),
    ("Web development", {"django", "flask", "fastapi", "tornado", "jinja2", "werkzeug", "bottle", "pyramid",
                         "starlette", "sanic", "cherrypy", "web", "webapp2", "rest_framework", "wtforms"}),
    ("Web scraping & HTTP APIs", {"requests", "bs4", "scrapy", "selenium", "urllib", "urllib2", "httpx",
                                  "lxml", "aiohttp", "tweepy", "praw", "feedparser", "mechanize", "pyppeteer",
                                  "playwright", "boto3", "googleapiclient", "telebot", "telegram", "discord"}),
    ("Databases", {"sqlite3", "sqlalchemy", "pymongo", "psycopg2", "MySQLdb", "mysql", "pymysql", "redis",
                   "peewee", "cx_Oracle", "pyodbc", "elasticsearch", "cassandra", "neo4j"}),
    ("GUI & games", {"tkinter", "Tkinter", "pygame", "PyQt5", "PyQt4", "PyQt6", "PySide2", "PySide6", "kivy",
                     "wx", "turtle", "arcade", "curses", "pyglet", "easygui", "PySimpleGUI", "ursina"}),
    ("Networking & concurrency", {"socket", "asyncio", "threading", "multiprocessing", "paramiko", "twisted",
                                  "concurrent", "select", "ssl", "scapy", "zmq", "grpc", "serial", "queue",
                                  "socketserver", "http"}),
    ("Testing", {"unittest", "pytest", "mock", "nose", "hypothesis", "doctest"}),
    ("Scripting & automation", {"os", "sys", "subprocess", "shutil", "argparse", "pathlib", "glob", "logging",
                                "configparser", "click", "csv", "json", "smtplib", "email", "zipfile",
                                "pyautogui", "schedule", "getpass", "optparse", "platform", "yaml", "fire"}),
]


def python_imports(text: str) -> list[str]:
    mods = []
    for m in _IMPORT_RE.finditer(text):
        names = [m.group(1)] if m.group(1) else m.group(2).split(",")
        for name in names:
            top = name.strip().split(".")[0]
            if top and top not in mods:
                mods.append(top)
    return mods


def python_profile(text: str, path: str, repo: str) -> tuple[str, str, list[str]]:
    """(domain, file kind, imported top-level modules)."""
    imports = python_imports(text)
    where = f"{repo} {path}"
    low_path = path.lower()
    is_test = bool(re.search(r"(^|/)(tests?|testing)(/|_)|_test\.py$|(^|/)test_", low_path))
    is_exercise = bool(_EXERCISE_RE.search(where)) or "class Solution" in text

    imported = set(imports)
    domain = None
    if is_exercise:
        domain = "Algorithms & coding exercises"
    else:
        for name, mods in PYTHON_DOMAINS:
            if imported & mods:
                domain = name
                break
    if domain is None:
        domain = "Python basics & learning" if (_LEARNING_RE.search(where) or not imports) else "General programming"

    if is_test:
        kind = "Test file"
    elif is_exercise:
        kind = "Exercise / solution"
    elif "if __name__" in text or not re.search(r"^\s*(def|class)\s", text, re.M):
        kind = "Script"
    else:
        kind = "Module / library code"
    return domain, kind, imports
