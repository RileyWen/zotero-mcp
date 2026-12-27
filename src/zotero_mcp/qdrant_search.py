"""Qdrant Hybrid (Dense + jieba Sparse RRF + LiteLLM Voyage/Rerank) backend for zotero-mcp.

Designed to share the exact same Qdrant collection and payload schema with RileyWen/ZotSeek:
- Zero-quantization high-precision storage: dense.on_disk=True, hnsw_config.on_disk=True, on_disk_payload=True
- Asymmetric embeddings: DOC_EMBEDDING_MODEL (voyage/voyage-4-large) + QUERY_EMBEDDING_MODEL (voyage/voyage-4-lite)
- Reranking: RERANK_MODEL (voyage/rerank-3) with graceful fallback to Qdrant RRF order
- Low-memory indexing: metadata-first screening + 16-item batched PDF extraction + chunk_sha256 reuse + GC/malloc_trim
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from qdrant_client import QdrantClient, models

from . import client as _client
from . import config_light as _config_light
from . import utils as _utils
from .extract import PAGE_SEPARATOR
from .local_db import PERSONAL_LIBRARY_GROUP_ID, get_local_zotero_reader
from .qdrant_sparse import build_sparse_vector

logger = logging.getLogger("zotero_mcp.qdrant")

_UUID_NS = uuid.UUID("c4b1e08a-6b19-4c92-8c42-4d3e7c0a91b2")
_NON_ASCII_RE = re.compile(r"[^\x00-\x7f]")
_NON_INDEXED_TYPES = frozenset({"attachment", "note", "annotation"})


def _release_memory() -> None:
    gc.collect()
    if os.name == "posix" and "jemalloc" not in os.environ.get("LD_PRELOAD", ""):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    non_ascii = len(_NON_ASCII_RE.findall(text))
    ascii_cnt = max(0, len(text) - non_ascii)
    return int(non_ascii * 1.8 + ascii_cnt / 3.2) + 1


def make_document_key(library_key: str, item_key: str) -> str:
    """Matches ZotSeek's JSON.stringify([libraryKey, itemKey]) exactly."""
    return json.dumps([library_key, item_key], separators=(",", ":"), ensure_ascii=False)


def make_point_id(library_key: str, item_key: str, model_id: str, chunk_hash: str, occ: int = 0) -> str:
    return str(uuid.uuid5(_UUID_NS, f"{library_key}:{item_key}:{model_id}:{chunk_hash}:{occ}"))


def library_key_from_group_id(group_id: int | None) -> str | None:
    if group_id is None:
        return None
    if int(group_id) == PERSONAL_LIBRARY_GROUP_ID:
        return "user"
    return f"group:{int(group_id)}"


@dataclass(frozen=True)
class QdrantBackendConfig:
    qdrant_url: str
    qdrant_api_key: str
    collection: str
    verify_ssl: bool
    timeout_seconds: float

    litellm_base_url: str
    litellm_api_key: str
    doc_embedding_model: str
    query_embedding_model: str
    rerank_model: str
    rerank_enabled: bool
    embedding_dim: int

    state_db_path: Path
    embed_batch_size: int = 32
    embed_max_batch_tokens: int = 2800
    prefetch_limit: int = 40
    rerank_candidates: int = 20
    rerank_max_chars: int = 650
    item_batch_size: int = 16
    doc_pacing_on_429_seconds: float = 5.2

    @classmethod
    def load(cls, config_path: str | None = None) -> "QdrantBackendConfig":
        file_cfg: dict[str, Any] = {}
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, encoding="utf-8") as f:
                    file_cfg = json.load(f)
            except Exception:
                file_cfg = {}

        sem = file_cfg.get("semantic_search") or {}
        qcfg = sem.get("qdrant") or {}

        def _get(env_key: str, cfg_val: Any, default: str = "") -> str:
            v = os.environ.get(env_key)
            if v is not None and v.strip():
                return v.strip()
            if cfg_val is not None and str(cfg_val).strip():
                return str(cfg_val).strip()
            return default

        state_default = str(Path.home() / ".config" / "zotero-mcp" / "qdrant_state.sqlite")
        api_key = (
            _get("LITELLM_EMBEDDING_API_KEY", None)
            or _get("ZOTERO_EMBEDDING_API_KEY", qcfg.get("embedding_api_key"))
            or _get("LITELLM_API_KEY", qcfg.get("litellm_api_key"))
        )

        rerank_model = _get("ZOTERO_RERANK_MODEL", qcfg.get("rerank_model"), _get("RERANK_MODEL", None, "voyage/rerank-3"))
        rerank_flag = _get("ZOTERO_RERANK_ENABLED", qcfg.get("rerank_enabled"), "true").lower() not in ("0", "false", "no")

        return cls(
            qdrant_url=_get("ZOTERO_QDRANT_URL", qcfg.get("url"), _get("QDRANT_URL", None, "https://qdrant.in.rileyw.top")).rstrip("/"),
            qdrant_api_key=_get("ZOTERO_QDRANT_API_KEY", qcfg.get("api_key"), _get("QDRANT_API_KEY", None, "")),
            collection=_get("ZOTERO_QDRANT_COLLECTION", qcfg.get("collection"), "zotero_library_v4l"),
            verify_ssl=_get("QDRANT_VERIFY_SSL", qcfg.get("verify_ssl"), "true").lower() not in ("0", "false", "no"),
            timeout_seconds=float(_get("QDRANT_TIMEOUT_SECONDS", qcfg.get("timeout_seconds"), "45")),
            litellm_base_url=_get("ZOTERO_EMBEDDING_BASE_URL", qcfg.get("litellm_base_url"), _get("LITELLM_BASE_URL", None, "https://llm.in.rileyw.top/v1")).rstrip("/"),
            litellm_api_key=api_key,
            doc_embedding_model=_get("ZOTERO_DOC_EMBEDDING_MODEL", qcfg.get("doc_embedding_model"), _get("DOC_EMBEDDING_MODEL", None, "voyage/voyage-4-large")),
            query_embedding_model=_get("ZOTERO_QUERY_EMBEDDING_MODEL", qcfg.get("query_embedding_model"), _get("QUERY_EMBEDDING_MODEL", None, "voyage/voyage-4-lite")),
            rerank_model=rerank_model,
            rerank_enabled=rerank_flag and bool(rerank_model),
            embedding_dim=int(_get("ZOTERO_EMBEDDING_DIM", qcfg.get("embedding_dim"), _get("EMBEDDING_DIM", None, "1024"))),
            state_db_path=Path(_get("ZOTERO_QDRANT_STATE_DB", qcfg.get("state_db_path"), state_default)),
            doc_pacing_on_429_seconds=float(_get("DOC_PACING_ON_429_SECONDS", qcfg.get("doc_pacing_on_429_seconds"), "5.2")),
        )


class _BatchTooLargeForTpmError(RuntimeError):
    """Raised when LiteLLM rejects a single batch as exceeding deployment TPM limit."""


class _LiteLLMHttp:
    def __init__(self, cfg: QdrantBackendConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._query_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._http: httpx.Client | None = None
        self._doc_pacing: float = 0.0
        self._last_doc_ts: float = 0.0
        self._ok_doc_calls: int = 0

    def _client(self) -> httpx.Client:
        if self._http is None:
            if not self.cfg.litellm_api_key:
                raise RuntimeError("Missing LITELLM_API_KEY / LITELLM_EMBEDDING_API_KEY for Qdrant semantic search.")
            self._http = httpx.Client(
                base_url=self.cfg.litellm_base_url,
                headers={
                    "Authorization": f"Bearer {self.cfg.litellm_api_key}",
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(120.0, connect=15.0),
                trust_env=False,
            )
        return self._http

    def _post(self, path: str, payload: dict[str, Any], is_doc: bool = False) -> dict[str, Any]:
        last_err: Exception | None = None
        max_attempts = 8 if is_doc else 2
        for attempt in range(1, max_attempts + 1):
            if is_doc and self._doc_pacing > 0:
                wait = self._doc_pacing - (time.monotonic() - self._last_doc_ts)
                if wait > 0:
                    time.sleep(wait)
            try:
                if is_doc:
                    self._last_doc_ts = time.monotonic()
                resp = self._client().post(path, json=payload)
                if resp.status_code == 429:
                    body_low = resp.text.lower()
                    if "over the largest tpm limit" in body_low or "so retrying cannot help" in body_low:
                        raise _BatchTooLargeForTpmError(resp.text[:300])
                    ra = resp.headers.get("Retry-After")
                    if ra and ra.isdigit():
                        sleep_s = float(ra) + 1.0
                    elif is_doc:
                        self._doc_pacing = self.cfg.doc_pacing_on_429_seconds
                        self._ok_doc_calls = 0
                        sleep_s = max(6.0, self._doc_pacing + 1.0) if attempt == 1 else min(30.0, 6.0 * attempt)
                    else:
                        sleep_s = 3.0 * attempt
                    logger.warning("LiteLLM %s HTTP 429 (%d/%d), sleeping %.1fs", path, attempt, max_attempts, sleep_s)
                    time.sleep(sleep_s)
                    continue
                if resp.status_code >= 500:
                    time.sleep(min(30.0, 3.0 * attempt))
                    continue
                resp.raise_for_status()
                return resp.json()
            except _BatchTooLargeForTpmError:
                raise
            except Exception as e:
                last_err = e
                if attempt < max_attempts:
                    time.sleep(min(20.0, 3.0 * attempt))
        raise RuntimeError(f"LiteLLM {path} failed: {last_err}") from last_err

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            data = self._post(
                "/embeddings",
                {
                    "model": self.cfg.doc_embedding_model,
                    "input": texts,
                    "input_type": "document",
                    "output_dimension": self.cfg.embedding_dim,
                },
                is_doc=True,
            )
            items = sorted(data["data"], key=lambda x: x["index"])
            return [it["embedding"] for it in items]
        except _BatchTooLargeForTpmError:
            if len(texts) <= 1:
                raise
            mid = len(texts) // 2
            logger.warning("LiteLLM batch (%d texts) exceeded single-deployment TPM cap; bisecting into %d + %d", len(texts), mid, len(texts) - mid)
            return self.embed_documents(texts[:mid]) + self.embed_documents(texts[mid:])

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        if not queries:
            return []
        norms = [" ".join(q.strip().split()) for q in queries]
        results: dict[str, list[float]] = {}
        missing: list[str] = []
        seen: set[str] = set()
        with self._lock:
            for norm in norms:
                ck = (self.cfg.query_embedding_model, norm)
                cached = self._query_cache.get(ck)
                if cached is not None:
                    self._query_cache.move_to_end(ck)
                    results[norm] = cached
                elif norm not in seen:
                    seen.add(norm)
                    missing.append(norm)
        if missing:
            data = self._post(
                "/embeddings",
                {
                    "model": self.cfg.query_embedding_model,
                    "input": missing,
                    "input_type": "query",
                    "output_dimension": self.cfg.embedding_dim,
                },
                is_doc=False,
            )
            items = sorted(data["data"], key=lambda x: x["index"])
            with self._lock:
                for norm, it in zip(missing, items):
                    vec = it["embedding"]
                    results[norm] = vec
                    ck = (self.cfg.query_embedding_model, norm)
                    self._query_cache[ck] = vec
                    self._query_cache.move_to_end(ck)
                while len(self._query_cache) > 1000:
                    self._query_cache.popitem(last=False)
        return [results[norm] for norm in norms]

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        data = self._post(
            "/rerank",
            {
                "model": self.cfg.rerank_model,
                "query": query,
                "documents": documents,
                "top_n": min(top_n, len(documents)),
            },
            is_doc=False,
        )
        return [(int(r["index"]), float(r["relevance_score"])) for r in (data.get("results") or [])]


class _StateDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._init()

    @contextlib.contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init(self) -> None:
        with self._conn() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS synced_items (
                    doc_key TEXT PRIMARY KEY,
                    library_key TEXT NOT NULL,
                    item_key TEXT NOT NULL,
                    date_modified TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    meta_hash TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    point_ids_json TEXT NOT NULL,
                    has_fulltext INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(synced_items)").fetchall()}
            if "has_fulltext" not in cols:
                conn.execute("ALTER TABLE synced_items ADD COLUMN has_fulltext INTEGER NOT NULL DEFAULT 0")
                conn.execute("UPDATE synced_items SET has_fulltext = 1 WHERE chunk_count > 1")

    def get_all_items(self) -> dict[str, dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM synced_items").fetchall()
            return {r["doc_key"]: dict(r) for r in rows}

    def save_item(
        self,
        doc_key: str,
        library_key: str,
        item_key: str,
        date_modified: str,
        content_hash: str,
        meta_hash: str,
        point_ids: list[str],
        has_fulltext: bool = False,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO synced_items (
                    doc_key, library_key, item_key, date_modified,
                    content_hash, meta_hash, chunk_count, point_ids_json, has_fulltext, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_key) DO UPDATE SET
                    date_modified=excluded.date_modified,
                    content_hash=excluded.content_hash,
                    meta_hash=excluded.meta_hash,
                    chunk_count=excluded.chunk_count,
                    point_ids_json=excluded.point_ids_json,
                    has_fulltext=excluded.has_fulltext,
                    updated_at=excluded.updated_at
                """,
                (doc_key, library_key, item_key, date_modified, content_hash, meta_hash, len(point_ids), json.dumps(point_ids), int(has_fulltext), now_iso),
            )

    def update_date_and_meta(self, doc_key: str, date_modified: str, meta_hash: str) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE synced_items SET date_modified=?, meta_hash=?, updated_at=? WHERE doc_key=?",
                (date_modified, meta_hash, now_iso, doc_key),
            )

    def delete_item(self, doc_key: str) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM synced_items WHERE doc_key = ?", (doc_key,))

    def clear(self) -> None:
        with self._conn() as conn:
            conn.execute("DELETE FROM synced_items")

    def set_meta(self, key: str, val: str) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO sync_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, val),
            )

    def get_meta(self, key: str) -> str | None:
        with self._conn() as conn:
            row = conn.execute("SELECT value FROM sync_meta WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None


@dataclass(frozen=True)
class _PaperChunk:
    chunk_index: int
    page_number: int | None
    text_source: str
    text: str
    embed_text: str
    chunk_hash: str
    est_tokens: int


def chunk_paper_text(
    title: str,
    abstract: str,
    fulltext: str | None,
    target_tokens: int = 550,
    max_tokens: int = 750,
    metadata_fallback: str | None = None,
) -> list[_PaperChunk]:
    """Split paper abstract and paged fulltext into natural chunks carrying 1-based pageNumber."""
    chunks: list[_PaperChunk] = []
    idx = 0

    def emit(body: str, page: int | None, source: str, min_chars: int = 25) -> None:
        nonlocal idx
        cleaned = re.sub(r"[ \t]+", " ", body.replace("\r\n", "\n")).strip()
        if len(re.sub(r"\s+", "", cleaned)) < min_chars:
            return
        embed_txt = f"{title}\n\n{cleaned}".strip() if title else cleaned
        chunks.append(
            _PaperChunk(
                chunk_index=idx,
                page_number=page,
                text_source=source,
                text=cleaned,
                embed_text=embed_txt,
                chunk_hash=_sha256(embed_txt),
                est_tokens=_estimate_tokens(embed_txt),
            )
        )
        idx += 1

    if abstract and abstract.strip():
        emit(abstract, page=None, source="abstract")

    if fulltext and fulltext.strip():
        pages = fulltext.split(PAGE_SEPARATOR) if PAGE_SEPARATOR in fulltext else [fulltext]
        has_pages = PAGE_SEPARATOR in fulltext
        for p_idx, page_raw in enumerate(pages, 1):
            page_no = p_idx if has_pages else None
            paras = [p.strip() for p in re.split(r"\n\s*\n", page_raw.replace("\r\n", "\n")) if p.strip()]
            buf: list[str] = []
            buf_toks = 0
            for para in paras:
                pt = _estimate_tokens(para)
                if pt > max_tokens:
                    if buf:
                        emit("\n\n".join(buf), page_no, "fulltext")
                        buf, buf_toks = [], 0
                    # Split oversized paragraph on sentence boundaries
                    sents = [s.strip() for s in re.split(r"(?<=[。！？.!?])\s*", para) if s.strip()]
                    sbuf: list[str] = []
                    stoks = 0
                    for s in sents:
                        st = _estimate_tokens(s)
                        if sbuf and stoks + st > target_tokens:
                            emit(" ".join(sbuf), page_no, "fulltext")
                            sbuf, stoks = [s], st
                        else:
                            sbuf.append(s)
                            stoks += st
                    if sbuf:
                        emit(" ".join(sbuf), page_no, "fulltext")
                    continue
                if buf and buf_toks + pt > target_tokens:
                    emit("\n\n".join(buf), page_no, "fulltext")
                    buf, buf_toks = [para], pt
                else:
                    buf.append(para)
                    buf_toks += pt
            if buf:
                emit("\n\n".join(buf), page_no, "fulltext")

    if not chunks and (metadata_fallback or title):
        fb = (metadata_fallback or title or "").strip()
        if fb:
            emit(fb, page=None, source="metadata", min_chars=4)

    return chunks


def _extract_year(date_str: str | None) -> int | None:
    if not date_str:
        return None
    m = re.search(r"\b(19|20)\d{2}\b", str(date_str))
    return int(m.group(0)) if m else None


class QdrantSemanticSearch:
    """Drop-in Qdrant Hybrid replacement for ZoteroSemanticSearch."""

    def __init__(self, config_path: str | None = None, qdrant_client: QdrantClient | None = None, llm: _LiteLLMHttp | None = None):
        self.config_path = config_path
        self.cfg = QdrantBackendConfig.load(config_path)
        self.qdrant = qdrant_client or QdrantClient(
            url=self.cfg.qdrant_url,
            port=None,
            api_key=self.cfg.qdrant_api_key or None,
            timeout=self.cfg.timeout_seconds,
            verify=self.cfg.verify_ssl,
            prefer_grpc=False,
            check_compatibility=False,
        )
        self.llm = llm or _LiteLLMHttp(self.cfg)
        self.state = _StateDB(self.cfg.state_db_path)
        self._zotero_client = None
        self._ensured = False

    @property
    def zotero_client(self):
        if self._zotero_client is None:
            self._zotero_client = _client.get_zotero_client()
        return self._zotero_client

    def should_update_database(self) -> bool:
        return _config_light.should_update(_config_light.load_update_config(self.config_path))

    def _load_last_sync_version(self) -> int | None:
        raw = self.state.get_meta("last_sync_version")
        return int(raw) if raw and raw.isdigit() else None

    def ensure_collection(self) -> None:
        if self._ensured:
            return
        if not self.qdrant.collection_exists(self.cfg.collection):
            logger.info("Creating Qdrant collection '%s' (dim=%d, on_disk=True, zero quantization)", self.cfg.collection, self.cfg.embedding_dim)
            self.qdrant.create_collection(
                collection_name=self.cfg.collection,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.cfg.embedding_dim,
                        distance=models.Distance.COSINE,
                        on_disk=True,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
                hnsw_config=models.HnswConfigDiff(on_disk=True),
                on_disk_payload=True,
                optimizers_config=models.OptimizersConfigDiff(
                    deleted_threshold=0.2,
                    vacuum_min_vector_number=1000,
                ),
            )
        for field_name, schema in (
            ("libraryKey", models.PayloadSchemaType.KEYWORD),
            ("itemKey", models.PayloadSchemaType.KEYWORD),
            ("documentKey", models.PayloadSchemaType.KEYWORD),
            ("collectionKeys", models.PayloadSchemaType.KEYWORD),
            ("itemType", models.PayloadSchemaType.KEYWORD),
            ("tags", models.PayloadSchemaType.KEYWORD),
            ("modelId", models.PayloadSchemaType.KEYWORD),
            ("textSource", models.PayloadSchemaType.KEYWORD),
            ("published", models.PayloadSchemaType.BOOL),
            ("year", models.PayloadSchemaType.INTEGER),
        ):
            try:
                self.qdrant.create_payload_index(
                    collection_name=self.cfg.collection,
                    field_name=field_name,
                    field_schema=schema,
                )
            except Exception:
                pass
        self._ensured = True

    def _build_filter(self, filters: dict[str, Any] | None, group_id: int | None) -> models.Filter:
        must: list[models.Condition] = [
            models.FieldCondition(key="published", match=models.MatchValue(value=True)),
        ]
        lk = library_key_from_group_id(group_id)
        if lk is not None:
            must.append(models.FieldCondition(key="libraryKey", match=models.MatchValue(value=lk)))

        if filters:
            item_type = filters.get("item_type") or filters.get("itemType")
            if item_type:
                must.append(models.FieldCondition(key="itemType", match=models.MatchValue(value=str(item_type))))
            coll = filters.get("collection") or filters.get("collection_key") or filters.get("collectionKey")
            if coll:
                vals = coll if isinstance(coll, list) else [str(coll)]
                must.append(models.FieldCondition(key="collectionKeys", match=models.MatchAny(any=vals)))
            tag = filters.get("tag") or filters.get("tags")
            if tag:
                vals = tag if isinstance(tag, list) else [str(tag)]
                must.append(models.FieldCondition(key="tags", match=models.MatchAny(any=vals)))
            year = filters.get("year")
            if isinstance(year, int):
                must.append(models.FieldCondition(key="year", match=models.MatchValue(value=year)))
        return models.Filter(must=must)

    def _query_points(
        self,
        dense_vec: list[float] | None,
        sparse_idx: list[int],
        sparse_val: list[float],
        flt: models.Filter,
        mode: str,
        grouped: bool,
        limit: int,
    ) -> list[dict[str, Any]]:
        has_dense = dense_vec is not None and mode in ("hybrid", "dense")
        has_sparse = bool(sparse_idx) and mode in ("hybrid", "sparse")

        if grouped:
            if mode == "hybrid" and has_dense and has_sparse:
                resp = self.qdrant.query_points_groups(
                    collection_name=self.cfg.collection,
                    group_by="documentKey",
                    group_size=1,
                    prefetch=[
                        models.Prefetch(query=dense_vec, using="dense", filter=flt, limit=self.cfg.prefetch_limit),
                        models.Prefetch(
                            query=models.SparseVector(indices=sparse_idx, values=sparse_val),
                            using="sparse",
                            filter=flt,
                            limit=self.cfg.prefetch_limit,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                )
            elif has_sparse and not has_dense:
                resp = self.qdrant.query_points_groups(
                    collection_name=self.cfg.collection,
                    group_by="documentKey",
                    group_size=1,
                    query=models.SparseVector(indices=sparse_idx, values=sparse_val),
                    using="sparse",
                    query_filter=flt,
                    limit=limit,
                    with_payload=True,
                )
            elif has_dense:
                resp = self.qdrant.query_points_groups(
                    collection_name=self.cfg.collection,
                    group_by="documentKey",
                    group_size=1,
                    query=dense_vec,
                    using="dense",
                    query_filter=flt,
                    limit=limit,
                    with_payload=True,
                )
            else:
                return []
            hits = [g.hits[0] for g in resp.groups if g.hits]
        else:
            if mode == "hybrid" and has_dense and has_sparse:
                resp = self.qdrant.query_points(
                    collection_name=self.cfg.collection,
                    prefetch=[
                        models.Prefetch(query=dense_vec, using="dense", filter=flt, limit=self.cfg.prefetch_limit),
                        models.Prefetch(
                            query=models.SparseVector(indices=sparse_idx, values=sparse_val),
                            using="sparse",
                            filter=flt,
                            limit=self.cfg.prefetch_limit,
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=limit,
                    with_payload=True,
                )
            elif has_sparse and not has_dense:
                resp = self.qdrant.query_points(
                    collection_name=self.cfg.collection,
                    query=models.SparseVector(indices=sparse_idx, values=sparse_val),
                    using="sparse",
                    query_filter=flt,
                    limit=limit,
                    with_payload=True,
                )
            elif has_dense:
                resp = self.qdrant.query_points(
                    collection_name=self.cfg.collection,
                    query=dense_vec,
                    using="dense",
                    query_filter=flt,
                    limit=limit,
                    with_payload=True,
                )
            else:
                return []
            hits = list(resp.points)

        out: list[dict[str, Any]] = []
        for pt in hits:
            pl = dict(pt.payload or {})
            pl["_score"] = float(pt.score or 0.0)
            pl["_point_id"] = str(pt.id)
            out.append(pl)
        return out

    def _to_result_dict(self, payload: dict[str, Any], rerank_score: float | None = None) -> dict[str, Any]:
        item_key = str(payload.get("itemKey") or "")
        authors_str = str(payload.get("authors") or "")
        creators = [{"name": a.strip()} for a in authors_str.split(",") if a.strip()] if authors_str else []
        zotero_item = {
            "key": item_key,
            "data": {
                "key": item_key,
                "title": payload.get("title") or "Untitled",
                "itemType": payload.get("itemType") or "journalArticle",
                "date": str(payload.get("year")) if payload.get("year") else "",
                "creators": creators,
                "tags": [{"tag": t} for t in (payload.get("tags") or [])],
                "collections": payload.get("collectionKeys") or [],
            },
        }
        res: dict[str, Any] = {
            "item_key": item_key,
            "library_key": payload.get("libraryKey", "user"),
            "similarity_score": round(float(payload.get("_score", 0.0)), 4),
            "matched_text": payload.get("text", ""),
            "matched_passage": payload.get("text", ""),
            "page": payload.get("pageNumber"),
            "section": payload.get("textSource"),
            "chunk_index": payload.get("chunkIndex"),
            "n_chunks": payload.get("totalChunks"),
            "zotero_item": zotero_item,
        }
        if rerank_score is not None:
            res["rerank_score"] = round(float(rerank_score), 4)
        return res

    def search(
        self,
        query: str,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
        group_id: int | None = None,
        level: str | None = None,
        mode: str = "hybrid",
        rerank: bool | None = None,
    ) -> dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return {"results": [], "error": "Query cannot be empty."}
        try:
            self.ensure_collection()
        except Exception as e:
            return {"results": [], "error": f"Qdrant unreachable ({self.cfg.qdrant_url}): {e}"}

        mode = (mode or "hybrid").strip().lower()
        if mode not in ("hybrid", "dense", "sparse"):
            mode = "hybrid"
        use_rerank = self.cfg.rerank_enabled if rerank is None else bool(rerank)
        grouped = (level or "papers").strip().lower() not in ("passages", "passage", "chunks")
        cand_limit = max(limit, self.cfg.rerank_candidates if use_rerank else limit)

        dense_vec: list[float] | None = None
        if mode in ("hybrid", "dense"):
            try:
                dense_vec = self.llm.embed_queries([q])[0]
            except Exception as e:
                return {"results": [], "error": f"Embedding API failed: {e}", "embedding_api_unreachable": True}
        s_idx, s_val = build_sparse_vector(q, is_query=True) if mode in ("hybrid", "sparse") else ([], [])

        flt = self._build_filter(filters, group_id)
        candidates = self._query_points(dense_vec, s_idx, s_val, flt, mode, grouped, cand_limit)

        rerank_info: dict[str, Any] | None = None
        final_rows: list[tuple[dict[str, Any], float | None]] = [(c, None) for c in candidates[:limit]]
        if use_rerank and len(candidates) > 1:
            docs = [
                f"{c.get('title', '')}\n{str(c.get('text', ''))[: self.cfg.rerank_max_chars]}"
                for c in candidates
            ]
            try:
                ranked = self.llm.rerank(q, docs, top_n=limit)
                final_rows = [(candidates[idx], sc) for idx, sc in ranked if 0 <= idx < len(candidates)]
                rerank_info = {"applied": True, "model": self.cfg.rerank_model, "candidates": len(candidates)}
            except Exception as e:
                logger.warning("Rerank failed, falling back to Qdrant RRF: %s", e)
                rerank_info = {"applied": False, "model": self.cfg.rerank_model, "error": str(e)}

        return {
            "query": q,
            "backend": "qdrant",
            "mode": mode,
            "rerank": rerank_info,
            "results": [self._to_result_dict(pl, rsc) for pl, rsc in final_rows],
        }

    def batch_search(
        self,
        queries: list[str],
        limit_per_query: int = 5,
        filters: dict[str, Any] | None = None,
        group_id: int | None = None,
        mode: str = "hybrid",
        rerank: bool = True,
        deduplicate: bool = True,
    ) -> dict[str, Any]:
        clean_queries = [" ".join(str(q).strip().split()) for q in (queries or []) if str(q).strip()][:10]
        if not clean_queries:
            return {"error": "queries must contain at least one non-empty string", "groups": []}
        self.ensure_collection()
        mode = (mode or "hybrid").strip().lower()
        if mode not in ("hybrid", "dense", "sparse"):
            mode = "hybrid"

        dense_vecs: list[list[float] | None] = (
            list(self.llm.embed_queries(clean_queries)) if mode in ("hybrid", "dense") else [None] * len(clean_queries)
        )
        sparse_vecs = (
            [build_sparse_vector(q, is_query=True) for q in clean_queries]
            if mode in ("hybrid", "sparse")
            else [([], [])] * len(clean_queries)
        )
        flt = self._build_filter(filters, group_id)
        cand_limit = max(limit_per_query, self.cfg.rerank_candidates if rerank else limit_per_query)

        # Batch retrieve via query_batch_points (passage-level then dedup per itemKey)
        requests: list[models.QueryRequest] = []
        positions: list[int] = []
        for idx in range(len(clean_queries)):
            dv = dense_vecs[idx]
            si, sv = sparse_vecs[idx]
            if mode == "hybrid" and dv is not None and si:
                requests.append(
                    models.QueryRequest(
                        prefetch=[
                            models.Prefetch(query=dv, using="dense", filter=flt, limit=self.cfg.prefetch_limit),
                            models.Prefetch(
                                query=models.SparseVector(indices=si, values=sv),
                                using="sparse",
                                filter=flt,
                                limit=self.cfg.prefetch_limit,
                            ),
                        ],
                        query=models.FusionQuery(fusion=models.Fusion.RRF),
                        limit=cand_limit * 2,
                        with_payload=True,
                    )
                )
                positions.append(idx)
            elif mode == "sparse" and si:
                requests.append(
                    models.QueryRequest(
                        query=models.SparseVector(indices=si, values=sv),
                        using="sparse",
                        filter=flt,
                        limit=cand_limit * 2,
                        with_payload=True,
                    )
                )
                positions.append(idx)
            elif dv is not None:
                requests.append(
                    models.QueryRequest(query=dv, using="dense", filter=flt, limit=cand_limit * 2, with_payload=True)
                )
                positions.append(idx)

        raw_groups: list[list[dict[str, Any]]] = [[] for _ in clean_queries]
        if requests:
            resps = self.qdrant.query_batch_points(collection_name=self.cfg.collection, requests=requests)
            for pos, resp in zip(positions, resps):
                seen_doc: set[str] = set()
                deduped: list[dict[str, Any]] = []
                for pt in resp.points:
                    pl = dict(pt.payload or {})
                    dk = str(pl.get("documentKey") or pl.get("itemKey") or pt.id)
                    if dk in seen_doc:
                        continue
                    seen_doc.add(dk)
                    pl["_score"] = float(pt.score or 0.0)
                    deduped.append(pl)
                    if len(deduped) >= cand_limit:
                        break
                raw_groups[pos] = deduped

        seen_global: dict[tuple[str, int | None], int] = {}
        groups_out: list[dict[str, Any]] = []
        for q_idx, (q, cands) in enumerate(zip(clean_queries, raw_groups)):
            ranked_pairs: list[tuple[dict[str, Any], float | None]] = [(c, None) for c in cands[:limit_per_query]]
            if rerank and self.cfg.rerank_enabled and len(cands) > 1:
                docs = [f"{c.get('title', '')}\n{str(c.get('text', ''))[: self.cfg.rerank_max_chars]}" for c in cands]
                try:
                    ranked = self.llm.rerank(q, docs, top_n=limit_per_query)
                    ranked_pairs = [(cands[i], sc) for i, sc in ranked if 0 <= i < len(cands)]
                except Exception:
                    pass

            items_out = []
            for pl, rsc in ranked_pairs:
                key = (str(pl.get("itemKey") or ""), pl.get("chunkIndex"))
                if deduplicate and key in seen_global:
                    items_out.append(
                        {
                            "item_key": pl.get("itemKey"),
                            "title": pl.get("title"),
                            "page": pl.get("pageNumber"),
                            "score": round(float(rsc if rsc is not None else pl.get("_score", 0.0)), 4),
                            "duplicate_of_query_index": seen_global[key],
                        }
                    )
                else:
                    seen_global.setdefault(key, q_idx)
                    items_out.append(self._to_result_dict(pl, rsc))
            groups_out.append({"query_index": q_idx, "query": q, "returned": len(items_out), "results": items_out})

        return {
            "backend": "qdrant",
            "mode": mode,
            "queries_count": len(clean_queries),
            "unique_chunks": len(seen_global),
            "groups": groups_out,
        }

    def _fetch_items_metadata(self, limit: int | None = None) -> tuple[str, list[dict[str, Any]]]:
        group_id = _client.get_active_group_id()
        lib_key = library_key_from_group_id(group_id) or "user"
        try:
            zot = self.zotero_client
            items: list[dict[str, Any]] = []
            start = 0
            page_size = 100
            while True:
                batch = zot.items(start=start, limit=page_size)
                if not batch:
                    break
                for it in batch:
                    data = it.get("data") or {}
                    if data.get("itemType") in _NON_INDEXED_TYPES:
                        continue
                    items.append(it)
                    if limit and len(items) >= limit:
                        return lib_key, items
                if len(batch) < page_size:
                    break
                start += page_size
            return lib_key, items
        except Exception as e:
            reader = get_local_zotero_reader()
            if reader is None:
                raise
            logger.warning("Zotero HTTP API unavailable (%s); falling back to local zotero.sqlite reader", e)
            try:
                raw_items = reader.get_items_with_text(limit=limit, include_fulltext=False)
                out: list[dict[str, Any]] = []
                for ri in raw_items:
                    itype = getattr(ri, "item_type", "") or ""
                    if itype in _NON_INDEXED_TYPES:
                        continue
                    creators_raw = getattr(ri, "creators", None)
                    creators = [{"name": c.strip()} for c in str(creators_raw).split(";") if c.strip()] if isinstance(creators_raw, str) else (creators_raw or [])
                    out.append({
                        "key": ri.key,
                        "data": {
                            "key": ri.key,
                            "itemType": itype,
                            "title": getattr(ri, "title", "") or "",
                            "abstractNote": getattr(ri, "abstract", "") or "",
                            "creators": creators,
                            "date": getattr(ri, "date", None) or getattr(ri, "date_added", "") or "",
                            "dateModified": getattr(ri, "date_modified", "") or "",
                            "collections": list(getattr(ri, "collections", None) or []),
                            "tags": list(getattr(ri, "tags", None) or []),
                        },
                    })
                return lib_key, out
            finally:
                if hasattr(reader, "close"):
                    with contextlib.suppress(Exception):
                        reader.close()

    def _extract_fulltext_for_key(self, item_key: str, reader) -> str | None:
        if reader is None:
            return None
        try:
            items = reader.get_items_with_text(key_filter=item_key, include_fulltext=True)
            if items and getattr(items[0], "fulltext", None):
                return str(items[0].fulltext)
            return None
        except Exception as e:
            logger.debug("Fulltext extraction failed for %s: %s", item_key, e)
            return None

    def update_database(
        self,
        force_full_rebuild: bool = False,
        limit: int | None = None,
        extract_fulltext: bool = True,
        automatic: bool = False,
        priority_item_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        """Metadata-first, 16-item batched incremental sync with chunk-level vector reuse."""
        t0 = time.monotonic()
        started_iso = datetime.now(timezone.utc).isoformat()
        self.ensure_collection()

        if force_full_rebuild:
            logger.info("Force rebuild requested: recreating Qdrant collection '%s'", self.cfg.collection)
            self.qdrant.delete_collection(self.cfg.collection)
            self._ensured = False
            self.ensure_collection()
            self.state.clear()

        lib_key, live_items = self._fetch_items_metadata(limit=limit)
        prev_map = self.state.get_all_items()
        live_doc_keys: set[str] = set()

        stats: dict[str, Any] = {
            "backend": "qdrant",
            "collection": self.cfg.collection,
            "total_items": len(live_items),
            "processed_items": 0,
            "added_items": 0,
            "updated_items": 0,
            "skipped_items": 0,
            "refreshed_unchanged": 0,
            "deleted_items": 0,
            "chunks_embedded": 0,
            "chunks_reused": 0,
            "sparse_backfilled": 0,
            "errors": 0,
            "start_time": started_iso,
        }

        # Tier 0 screening: filter unchanged items without reading any PDFs
        candidates: list[dict[str, Any]] = []
        for it in live_items:
            data = it.get("data") or {}
            ikey = str(it.get("key") or data.get("key") or "")
            if not ikey:
                continue
            dkey = make_document_key(lib_key, ikey)
            live_doc_keys.add(dkey)

            date_mod = str(data.get("dateModified") or "")
            meta_obj = {
                "title": data.get("title") or "",
                "authors": _utils.format_creators(data.get("creators") or []),
                "year": _extract_year(data.get("date")),
                "itemType": data.get("itemType") or "",
                "collectionKeys": sorted(data.get("collections") or []),
                "tags": sorted(t.get("tag", "") for t in (data.get("tags") or []) if isinstance(t, dict)),
            }
            meta_hash = _sha256(json.dumps(meta_obj, sort_keys=True, ensure_ascii=False))
            prev = prev_map.get(dkey)
            prev_has_ft = int(prev.get("has_fulltext") or 0) if prev else 0
            if (
                not force_full_rebuild
                and prev
                and prev["date_modified"] == date_mod
                and prev["meta_hash"] == meta_hash
                and (not extract_fulltext or prev_has_ft == 1)
            ):
                stats["skipped_items"] += 1
                continue
            candidates.append({"item": it, "item_key": ikey, "doc_key": dkey, "date_mod": date_mod, "meta": meta_obj, "meta_hash": meta_hash, "prev": prev})

        if priority_item_keys:
            prio_rank = {k: idx for idx, k in enumerate(priority_item_keys)}
            fallback = len(prio_rank) + 1
            candidates.sort(key=lambda c: prio_rank.get(c["item_key"], fallback))

        # Delete removed items when running a full library sweep (limit is None)
        if limit is None:
            for old_dkey, old_row in prev_map.items():
                if old_row["library_key"] == lib_key and old_dkey not in live_doc_keys:
                    self.qdrant.delete(
                        collection_name=self.cfg.collection,
                        points_selector=models.FilterSelector(
                            filter=models.Filter(
                                must=[models.FieldCondition(key="documentKey", match=models.MatchValue(value=old_dkey))]
                            )
                        ),
                        wait=True,
                    )
                    self.state.delete_item(old_dkey)
                    stats["deleted_items"] += 1

        reader = get_local_zotero_reader() if extract_fulltext else None
        try:
            # Process changed candidates in 16-item batches (low-memory pattern from 6f376e5)
            batch_sz = max(1, self.cfg.item_batch_size)
            for i in range(0, len(candidates), batch_sz):
                batch = candidates[i : i + batch_sz]
                if reader is None:
                    self._process_lightweight_batch(lib_key, batch, stats)
                else:
                    for entry in batch:
                        try:
                            self._process_one_item(lib_key, entry, reader, stats)
                        except Exception as e:
                            logger.warning("Failed indexing %s: %s", entry["item_key"], e)
                            stats["errors"] += 1
                _release_memory()
        finally:
            if reader is not None and hasattr(reader, "close"):
                with contextlib.suppress(Exception):
                    reader.close()

        try:
            ver = self.zotero_client.last_modified_version()
            if isinstance(ver, int):
                self.state.set_meta("last_sync_version", str(ver))
        except Exception:
            pass

        elapsed = round(time.monotonic() - t0, 2)
        stats["duration"] = f"{elapsed}s"
        stats["end_time"] = datetime.now(timezone.utc).isoformat()
        self.state.set_meta("last_update", json.dumps(stats, ensure_ascii=False))
        return stats

    def _process_lightweight_batch(self, lib_key: str, batch: list[dict[str, Any]], stats: dict[str, Any]) -> None:
        """Pack multiple abstract/metadata-only papers into single token-budgeted Voyage API calls."""
        plans: list[dict[str, Any]] = []
        all_ids: list[str] = []
        for entry in batch:
            it = entry["item"]
            data = it.get("data") or {}
            ikey = entry["item_key"]
            dkey = entry["doc_key"]
            meta = entry["meta"]
            prev = entry["prev"]

            if prev and int(prev.get("has_fulltext") or 0) == 1:
                stats["skipped_items"] += 1
                continue

            abstract = str(data.get("abstractNote") or "")
            fb_parts = [p for p in (meta["title"], meta["authors"], " ".join(meta["tags"])) if p]
            chunks = chunk_paper_text(meta["title"], abstract, None, metadata_fallback=" | ".join(fb_parts))
            content_hash = _sha256("\n".join(c.chunk_hash for c in chunks))

            if prev and prev["content_hash"] == content_hash:
                if prev["meta_hash"] != entry["meta_hash"] and int(prev["chunk_count"]) > 0:
                    self.qdrant.set_payload(
                        collection_name=self.cfg.collection,
                        payload={
                            "title": meta["title"],
                            "authors": meta["authors"],
                            "year": meta["year"],
                            "itemType": meta["itemType"],
                            "collectionKeys": meta["collectionKeys"],
                            "tags": meta["tags"],
                            "dateModified": entry["date_mod"],
                        },
                        points=models.FilterSelector(
                            filter=models.Filter(
                                must=[models.FieldCondition(key="documentKey", match=models.MatchValue(value=dkey))]
                            )
                        ),
                        wait=True,
                    )
                self.state.update_date_and_meta(dkey, entry["date_mod"], entry["meta_hash"])
                stats["refreshed_unchanged"] += 1
                continue

            if not chunks:
                self.state.save_item(dkey, lib_key, ikey, entry["date_mod"], content_hash, entry["meta_hash"], [], has_fulltext=False)
                stats["skipped_items"] += 1
                continue

            occ_map: dict[str, int] = {}
            desired: list[tuple[str, _PaperChunk]] = []
            for ch in chunks:
                occ = occ_map.get(ch.chunk_hash, 0)
                occ_map[ch.chunk_hash] = occ + 1
                pid = make_point_id(lib_key, ikey, self.cfg.doc_embedding_model, ch.chunk_hash, occ)
                desired.append((pid, ch))
                all_ids.append(pid)

            plans.append({
                "entry": entry,
                "ikey": ikey,
                "dkey": dkey,
                "meta": meta,
                "prev": prev,
                "chunks": chunks,
                "content_hash": content_hash,
                "desired": desired,
                "desired_ids": [pid for pid, _ in desired],
            })

        if not plans:
            return

        existing_pts = self.qdrant.retrieve(
            collection_name=self.cfg.collection,
            ids=all_ids,
            with_payload=False,
            with_vectors=["sparse"],
        )
        existing_by_id = {str(p.id): p for p in existing_pts}

        to_embed: list[tuple[dict[str, Any], str, _PaperChunk]] = []
        to_backfill_sparse: list[tuple[str, _PaperChunk]] = []
        for plan in plans:
            for pid, ch in plan["desired"]:
                ex = existing_by_id.get(pid)
                if ex is None:
                    to_embed.append((plan, pid, ch))
                else:
                    stats["chunks_reused"] += 1
                    vecs = ex.vector if isinstance(ex.vector, dict) else {}
                    if not vecs.get("sparse"):
                        to_backfill_sparse.append((pid, ch))

        if to_backfill_sparse:
            upd_vecs: list[models.PointVectors] = []
            for pid, ch in to_backfill_sparse:
                si, sv = build_sparse_vector(ch.embed_text, is_query=False)
                if si:
                    upd_vecs.append(models.PointVectors(id=pid, vector={"sparse": models.SparseVector(indices=si, values=sv)}))
            if upd_vecs:
                self.qdrant.update_vectors(collection_name=self.cfg.collection, points=upd_vecs, wait=True)
                stats["sparse_backfilled"] += len(upd_vecs)

        if to_embed:
            b_items: list[tuple[dict[str, Any], str, _PaperChunk]] = []
            b_toks = 0
            for item_tup in to_embed:
                ch = item_tup[2]
                if b_items and (len(b_items) >= self.cfg.embed_batch_size or b_toks + ch.est_tokens > self.cfg.embed_max_batch_tokens):
                    self._upsert_mixed_embedded_batch(lib_key, b_items)
                    b_items, b_toks = [], 0
                b_items.append(item_tup)
                b_toks += ch.est_tokens
            if b_items:
                self._upsert_mixed_embedded_batch(lib_key, b_items)
            stats["chunks_embedded"] += len(to_embed)

        for plan in plans:
            self.qdrant.delete(
                collection_name=self.cfg.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="documentKey", match=models.MatchValue(value=plan["dkey"]))],
                        must_not=[models.HasIdCondition(has_id=plan["desired_ids"])],
                    )
                ),
                wait=True,
            )
            self.state.save_item(
                plan["dkey"],
                lib_key,
                plan["ikey"],
                plan["entry"]["date_mod"],
                plan["content_hash"],
                plan["entry"]["meta_hash"],
                plan["desired_ids"],
                has_fulltext=False,
            )
            stats["processed_items"] += 1
            if plan["prev"] is None:
                stats["added_items"] += 1
            else:
                stats["updated_items"] += 1

    def _upsert_mixed_embedded_batch(
        self,
        lib_key: str,
        batch: list[tuple[dict[str, Any], str, _PaperChunk]],
    ) -> None:
        vecs = self.llm.embed_documents([ch.embed_text for _, _, ch in batch])
        pts: list[models.PointStruct] = []
        for (plan, pid, ch), dvec in zip(batch, vecs):
            meta = plan["meta"]
            si, sv = build_sparse_vector(ch.embed_text, is_query=False)
            vec_map: dict[str, Any] = {"dense": dvec}
            if si:
                vec_map["sparse"] = models.SparseVector(indices=si, values=sv)
            pts.append(
                models.PointStruct(
                    id=pid,
                    vector=vec_map,
                    payload={
                        "libraryKey": lib_key,
                        "itemKey": plan["ikey"],
                        "documentKey": plan["dkey"],
                        "title": meta["title"],
                        "authors": meta["authors"],
                        "year": meta["year"],
                        "itemType": meta["itemType"],
                        "collectionKeys": meta["collectionKeys"],
                        "tags": meta["tags"],
                        "chunkIndex": ch.chunk_index,
                        "totalChunks": len(plan["chunks"]),
                        "pageNumber": ch.page_number,
                        "textSource": ch.text_source,
                        "text": ch.text,
                        "contentHash": plan["content_hash"],
                        "chunkHash": ch.chunk_hash,
                        "modelId": self.cfg.doc_embedding_model,
                        "dateModified": plan["entry"]["date_mod"],
                        "published": True,
                    },
                )
            )
        self.qdrant.upsert(collection_name=self.cfg.collection, points=pts, wait=True)

    def _process_one_item(self, lib_key: str, entry: dict[str, Any], reader, stats: dict[str, Any]) -> None:
        it = entry["item"]
        data = it.get("data") or {}
        ikey = entry["item_key"]
        dkey = entry["doc_key"]
        meta = entry["meta"]
        prev = entry["prev"]

        abstract = str(data.get("abstractNote") or "")
        fulltext = self._extract_fulltext_for_key(ikey, reader) if reader is not None else None
        has_ft = bool(fulltext and fulltext.strip())
        # Never downgrade an already fulltext-indexed item to abstract-only when running extract_fulltext=False
        if reader is None and prev and int(prev.get("has_fulltext") or 0) == 1:
            stats["skipped_items"] += 1
            return
        fb_parts = [p for p in (meta["title"], meta["authors"], " ".join(meta["tags"])) if p]
        chunks = chunk_paper_text(meta["title"], abstract, fulltext, metadata_fallback=" | ".join(fb_parts))
        content_hash = _sha256("\n".join(c.chunk_hash for c in chunks))

        # Tier 1: content identical, only metadata or timestamp changed -> zero Embedding calls!
        if prev and prev["content_hash"] == content_hash:
            if prev["meta_hash"] != entry["meta_hash"] and int(prev["chunk_count"]) > 0:
                self.qdrant.set_payload(
                    collection_name=self.cfg.collection,
                    payload={
                        "title": meta["title"],
                        "authors": meta["authors"],
                        "year": meta["year"],
                        "itemType": meta["itemType"],
                        "collectionKeys": meta["collectionKeys"],
                        "tags": meta["tags"],
                        "dateModified": entry["date_mod"],
                    },
                    points=models.FilterSelector(
                        filter=models.Filter(
                            must=[models.FieldCondition(key="documentKey", match=models.MatchValue(value=dkey))]
                        )
                    ),
                    wait=True,
                )
            self.state.update_date_and_meta(dkey, entry["date_mod"], entry["meta_hash"])
            stats["refreshed_unchanged"] += 1
            return

        if not chunks:
            self.state.save_item(dkey, lib_key, ikey, entry["date_mod"], content_hash, entry["meta_hash"], [], has_fulltext=has_ft)
            stats["skipped_items"] += 1
            return

        # Compute deterministic point IDs and check which ones already exist in Qdrant (reuse across machines/ZotSeek!)
        occ_map: dict[str, int] = {}
        desired: list[tuple[str, _PaperChunk]] = []
        for ch in chunks:
            occ = occ_map.get(ch.chunk_hash, 0)
            occ_map[ch.chunk_hash] = occ + 1
            pid = make_point_id(lib_key, ikey, self.cfg.doc_embedding_model, ch.chunk_hash, occ)
            desired.append((pid, ch))

        desired_ids = [pid for pid, _ in desired]
        existing_pts = self.qdrant.retrieve(
            collection_name=self.cfg.collection,
            ids=desired_ids,
            with_payload=False,
            with_vectors=["sparse"],
        )
        existing_by_id = {str(p.id): p for p in existing_pts}

        to_embed: list[tuple[str, _PaperChunk]] = []
        to_backfill_sparse: list[tuple[str, _PaperChunk]] = []
        for pid, ch in desired:
            ex = existing_by_id.get(pid)
            if ex is None:
                to_embed.append((pid, ch))
            else:
                stats["chunks_reused"] += 1
                vecs = ex.vector if isinstance(ex.vector, dict) else {}
                if not vecs.get("sparse"):
                    to_backfill_sparse.append((pid, ch))

        # Backfill missing sparse vectors (e.g., if written by another client) with ZERO Voyage API calls
        if to_backfill_sparse:
            upd_vecs: list[models.PointVectors] = []
            for pid, ch in to_backfill_sparse:
                si, sv = build_sparse_vector(ch.embed_text, is_query=False)
                if si:
                    upd_vecs.append(
                        models.PointVectors(id=pid, vector={"sparse": models.SparseVector(indices=si, values=sv)})
                    )
            if upd_vecs:
                self.qdrant.update_vectors(collection_name=self.cfg.collection, points=upd_vecs, wait=True)
                stats["sparse_backfilled"] += len(upd_vecs)

        # Embed missing chunks in token-budgeted batches
        if to_embed:
            b_items: list[tuple[str, _PaperChunk]] = []
            b_toks = 0
            for pid, ch in to_embed:
                if b_items and (len(b_items) >= self.cfg.embed_batch_size or b_toks + ch.est_tokens > self.cfg.embed_max_batch_tokens):
                    self._upsert_embedded_batch(lib_key, ikey, dkey, meta, entry["date_mod"], content_hash, len(chunks), b_items)
                    b_items, b_toks = [], 0
                b_items.append((pid, ch))
                b_toks += ch.est_tokens
            if b_items:
                self._upsert_embedded_batch(lib_key, ikey, dkey, meta, entry["date_mod"], content_hash, len(chunks), b_items)
            stats["chunks_embedded"] += len(to_embed)

        # Self-healing delete: drop stale chunks for this documentKey not in desired_ids
        self.qdrant.delete(
            collection_name=self.cfg.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="documentKey", match=models.MatchValue(value=dkey))],
                    must_not=[models.HasIdCondition(has_id=desired_ids)],
                )
            ),
            wait=True,
        )

        self.state.save_item(dkey, lib_key, ikey, entry["date_mod"], content_hash, entry["meta_hash"], desired_ids, has_fulltext=has_ft)
        stats["processed_items"] += 1
        if prev is None:
            stats["added_items"] += 1
        else:
            stats["updated_items"] += 1

    def _upsert_embedded_batch(
        self,
        lib_key: str,
        ikey: str,
        dkey: str,
        meta: dict[str, Any],
        date_mod: str,
        content_hash: str,
        total_chunks: int,
        batch: list[tuple[str, _PaperChunk]],
    ) -> None:
        vecs = self.llm.embed_documents([ch.embed_text for _, ch in batch])
        pts: list[models.PointStruct] = []
        for (pid, ch), dvec in zip(batch, vecs):
            si, sv = build_sparse_vector(ch.embed_text, is_query=False)
            vec_map: dict[str, Any] = {"dense": dvec}
            if si:
                vec_map["sparse"] = models.SparseVector(indices=si, values=sv)
            pts.append(
                models.PointStruct(
                    id=pid,
                    vector=vec_map,
                    payload={
                        "libraryKey": lib_key,
                        "itemKey": ikey,
                        "documentKey": dkey,
                        "title": meta["title"],
                        "authors": meta["authors"],
                        "year": meta["year"],
                        "itemType": meta["itemType"],
                        "collectionKeys": meta["collectionKeys"],
                        "tags": meta["tags"],
                        "chunkIndex": ch.chunk_index,
                        "totalChunks": total_chunks,
                        "pageNumber": ch.page_number,
                        "textSource": ch.text_source,
                        "text": ch.text,
                        "contentHash": content_hash,
                        "chunkHash": ch.chunk_hash,
                        "modelId": self.cfg.doc_embedding_model,
                        "dateModified": date_mod,
                        "published": True,
                    },
                )
            )
        self.qdrant.upsert(collection_name=self.cfg.collection, points=pts, wait=True)


def read_qdrant_status(config_path: str | None = None) -> dict[str, Any]:
    cfg = QdrantBackendConfig.load(config_path)
    state = _StateDB(cfg.state_db_path)
    synced = state.get_all_items()
    info: dict[str, Any] = {
        "backend": "qdrant",
        "name": cfg.collection,
        "qdrant_url": cfg.qdrant_url,
        "embedding_model": f"doc={cfg.doc_embedding_model}, query={cfg.query_embedding_model}, rerank={cfg.rerank_model if cfg.rerank_enabled else 'off'}",
        "persist_directory": str(cfg.state_db_path),
        "article_records": len(synced),
        "passage_records": sum(int(r["chunk_count"]) for r in synced.values()),
        "count": 0,
        "initialized": False,
    }
    try:
        qc = QdrantClient(
            url=cfg.qdrant_url,
            port=None,
            api_key=cfg.qdrant_api_key or None,
            timeout=10.0,
            verify=cfg.verify_ssl,
            prefer_grpc=False,
            check_compatibility=False,
        )
        if qc.collection_exists(cfg.collection):
            cnt = int(qc.count(collection_name=cfg.collection, exact=True).count)
            info["count"] = cnt
            info["passage_records"] = max(info["passage_records"], cnt)
            info["initialized"] = cnt > 0
    except Exception as e:
        info["error"] = str(e)
    return info
