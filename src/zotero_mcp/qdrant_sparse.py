"""Deterministic Chinese/English sparse vector builder using jieba.cut_for_search + CRC32.

Shared specification between RileyWen/zotero-mcp (Python) and RileyWen/ZotSeek (TypeScript)
so both ends read and write bit-for-bit identical Qdrant sparse indices.
"""

from __future__ import annotations

import math
import re
import zlib
from collections import Counter

import jieba

jieba.setLogLevel(20)

_ALNUM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/%-]{0,40}")
_CJK_SPAN_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS = frozenset(
    {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
        "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
        "自己", "这", "那", "中", "为", "以", "及", "与", "或", "之", "于", "而", "其",
        "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from",
        "is", "are", "was", "were", "be", "and", "or", "as", "it", "this", "that",
    }
)


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    tokens: list[str] = []

    for m in _ALNUM_RE.finditer(text):
        raw = m.group(0).strip("._/%-").lower()
        if not raw or raw in STOPWORDS:
            continue
        tokens.append(raw)
        if "/" in raw or "_" in raw or "-" in raw:
            for part in re.split(r"[/_-]+", raw):
                if part and part != raw and part not in STOPWORDS:
                    tokens.append(part)

    for m in _CJK_SPAN_RE.finditer(text):
        span = m.group(0)
        for tok in jieba.cut_for_search(span):
            t = tok.strip()
            if not t or t in STOPWORDS:
                continue
            tokens.append(t)

    return tokens


def hash_token(token: str) -> int:
    return zlib.crc32(token.encode("utf-8")) & 0x7FFFFFFF


def build_sparse_vector(
    text: str,
    is_query: bool = False,
    k1: float = 1.2,
    b: float = 0.75,
    avgdl: float = 220.0,
) -> tuple[list[int], list[float]]:
    """Return sorted (indices, values) for Qdrant SparseVector paired with Modifier.IDF."""
    toks = tokenize(text)
    if not toks:
        return [], []

    counts = Counter(toks)
    dl = len(toks)
    idx_weights: dict[int, float] = {}

    for tok, tf in counts.items():
        idx = hash_token(tok)
        if is_query:
            w = 1.0 + math.log(1.0 + tf)
        else:
            w = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / avgdl)))
        idx_weights[idx] = idx_weights.get(idx, 0.0) + float(w)

    items = sorted(idx_weights.items())
    return [i for i, _ in items], [v for _, v in items]
