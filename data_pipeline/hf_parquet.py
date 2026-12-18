"""Read individual row groups of parquet files hosted on the Hugging Face Hub.

Each file is resolved once to its signed CDN URL; row groups are then fetched with a
single HTTP range request each. This avoids downloading whole multi-GB files and keeps
us far below the Hub's anonymous "resolver" rate limit (3000 requests / 5 min).
"""
import io
import random
import re
import struct
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pyarrow as pa
import pyarrow.parquet as pq
import requests

RESOLVE_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

_thread_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers["User-Agent"] = "smollm-subset-downloader"
        _thread_local.session = s
    return _thread_local.session


def _retry_sleep(attempt: int, response: requests.Response | None = None) -> None:
    wait = min(60.0, 2.0 ** attempt) + random.random()
    if response is not None and response.status_code == 429:
        m = re.search(r"t=(\d+)", response.headers.get("RateLimit", ""))
        if m:
            wait = int(m.group(1)) + 1 + random.random() * 5
    time.sleep(wait)


class RemoteParquet:
    def __init__(self, repo: str, path: str, cache_dir: Path):
        self.repo = repo
        self.path = path
        self._lock = threading.Lock()
        self._url: str | None = None
        self._expires = 0.0
        self.size: int | None = None
        self._footer_cache = cache_dir / "footers" / (path.replace("/", "__") + ".footer")
        self.metadata = self._load_metadata()

    def _resolve(self) -> None:
        url = RESOLVE_URL.format(repo=self.repo, path=self.path)
        for attempt in range(10):
            try:
                r = _session().head(url, allow_redirects=False, timeout=60)
            except requests.RequestException:
                _retry_sleep(attempt)
                continue
            if r.status_code in (301, 302, 307, 308) and "Location" in r.headers:
                loc = r.headers["Location"]
                size = r.headers.get("X-Linked-Size") or r.headers.get("Content-Length")
                expires = parse_qs(urlparse(loc).query).get("Expires", [None])[0]
                self._url = loc
                self._expires = float(expires) if expires else time.time() + 3600
                if r.headers.get("X-Linked-Size"):
                    self.size = int(size)
                return
            if r.status_code == 200:
                self._url = url
                self._expires = float("inf")
                self.size = int(r.headers["Content-Length"])
                return
            _retry_sleep(attempt, r)
        raise RuntimeError(f"could not resolve {self.path}")

    def _cdn_url(self) -> str:
        with self._lock:
            if self._url is None or time.time() > self._expires - 600:
                self._resolve()
            return self._url

    def _invalidate(self) -> None:
        with self._lock:
            self._url = None

    def read_range(self, start: int, end: int) -> bytes:
        """Bytes [start, end) of the remote file."""
        for attempt in range(12):
            url = self._cdn_url()
            try:
                r = _session().get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
            except requests.RequestException:
                _retry_sleep(attempt)
                continue
            if r.status_code == 206 and len(r.content) == end - start:
                return r.content
            if r.status_code in (401, 403):
                self._invalidate()
            _retry_sleep(attempt, r)
        raise RuntimeError(f"range read failed for {self.path} [{start}, {end})")

    def _load_metadata(self) -> pq.FileMetaData:
        if self._footer_cache.exists():
            raw = self._footer_cache.read_bytes()
            self.size = struct.unpack("<Q", raw[:8])[0]
            footer = raw[8:]
        else:
            self._cdn_url()
            if self.size is None:
                raise RuntimeError(f"unknown size for {self.path}")
            tail = self.read_range(self.size - 8, self.size)
            footer_len = struct.unpack("<I", tail[:4])[0]
            footer = self.read_range(self.size - 8 - footer_len, self.size - 8)
            self._footer_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._footer_cache.with_suffix(".tmp")
            tmp.write_bytes(struct.pack("<Q", self.size) + footer)
            tmp.rename(self._footer_cache)
        buf = b"PAR1" + footer + struct.pack("<I", len(footer)) + b"PAR1"
        return pq.read_metadata(pa.BufferReader(buf))

    def read_row_group(self, rg: int, columns: list[str] | None = None) -> pa.Table:
        meta = self.metadata.row_group(rg)
        start, end = None, 0
        for c in range(meta.num_columns):
            col = meta.column(c)
            col_start = col.data_page_offset
            if col.has_dictionary_page and col.dictionary_page_offset is not None:
                col_start = min(col_start, col.dictionary_page_offset)
            start = col_start if start is None else min(start, col_start)
            end = max(end, col_start + col.total_compressed_size)
        data = self.read_range(start, end)
        f = pa.PythonFile(_SpanFile(self.size, start, data), mode="r")
        return pq.ParquetFile(f, metadata=self.metadata).read_row_group(rg, columns=columns)


class _SpanFile(io.RawIOBase):
    """A read-only file of `size` bytes where only [start, start+len(data)) is available."""

    def __init__(self, size: int, start: int, data: bytes):
        self._size = size
        self._start = start
        self._data = memoryview(data)
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        else:
            self._pos = self._size + offset
        return self._pos

    def readinto(self, b) -> int:
        lo = self._pos - self._start
        if lo < 0 or lo > len(self._data):
            raise IOError(f"read outside fetched span at offset {self._pos}")
        n = min(len(b), len(self._data) - lo, self._size - self._pos)
        b[:n] = self._data[lo:lo + n]
        self._pos += n
        return n
