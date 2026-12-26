from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zotero_mcp.qdrant_search import (
    QdrantBackendConfig,
    QdrantSemanticSearch,
    chunk_paper_text,
    make_document_key,
    make_point_id,
)
from zotero_mcp.qdrant_sparse import build_sparse_vector, hash_token, tokenize


class _FakeLLM:
    def __init__(self, dim: int = 8):
        self.dim = dim
        self.doc_calls = 0
        self.query_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for i, ch in enumerate(text):
            v[(ord(ch) + i) % self.dim] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls += 1
        return [self._vec(t) for t in texts]

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        self.query_calls += 1
        return [self._vec(q) for q in queries]

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        return [(i, 0.9 - 0.1 * i) for i in range(min(top_n, len(documents)))]


class _FakeQdrant:
    def __init__(self):
        self.exists = False
        self.points: dict[str, dict] = {}
        self.created_kwargs: dict | None = None

    def collection_exists(self, name: str) -> bool:
        return self.exists

    def create_collection(self, **kwargs):
        self.exists = True
        self.created_kwargs = kwargs

    def create_payload_index(self, **kwargs):
        pass

    def delete_collection(self, name: str):
        self.exists = False
        self.points.clear()

    def retrieve(self, collection_name: str, ids: list[str], with_payload=False, with_vectors=False):
        out = []
        for pid in ids:
            if pid in self.points:
                out.append(SimpleNamespace(id=pid, vector=self.points[pid]["vector"], payload=self.points[pid]["payload"]))
        return out

    def upsert(self, collection_name: str, points: list, wait=True):
        for p in points:
            self.points[str(p.id)] = {"vector": p.vector, "payload": dict(p.payload or {})}

    def update_vectors(self, collection_name: str, points: list, wait=True):
        for p in points:
            pid = str(p.id)
            if pid in self.points and isinstance(self.points[pid]["vector"], dict):
                self.points[pid]["vector"].update(p.vector)

    def set_payload(self, collection_name: str, payload: dict, points, wait=True):
        for rec in self.points.values():
            rec["payload"].update(payload)

    def delete(self, collection_name: str, points_selector, wait=True):
        pass

    def query_points_groups(self, **kwargs):
        hits = []
        for pid, rec in list(self.points.items())[: kwargs.get("limit", 5)]:
            hits.append(SimpleNamespace(hits=[SimpleNamespace(id=pid, score=0.88, payload=rec["payload"])]))
        return SimpleNamespace(groups=hits)

    def query_batch_points(self, collection_name: str, requests: list):
        out = []
        for _ in requests:
            pts = [SimpleNamespace(id=pid, score=0.85, payload=rec["payload"]) for pid, rec in self.points.items()]
            out.append(SimpleNamespace(points=pts))
        return out

    def count(self, collection_name: str, exact=True):
        return SimpleNamespace(count=len(self.points))


class TestQdrantBackend(unittest.TestCase):
    def test_sparse_deterministic(self):
        toks = tokenize("养老金替代率与灵活就业参保率 DC-EGM")
        self.assertIn("养老金", toks)
        self.assertIn("替代", toks)
        self.assertIn("灵活", toks)
        self.assertIn("dc-egm", toks)
        i1, v1 = build_sparse_vector("养老金替代率", is_query=False)
        i2, v2 = build_sparse_vector("养老金替代率", is_query=False)
        self.assertEqual(i1, i2)
        self.assertEqual(v1, v2)
        self.assertEqual(i1, sorted(i1))
        self.assertGreater(hash_token("养老金"), 0)

    def test_chunking_and_incremental_reuse(self):
        chunks = chunk_paper_text(
            title="Gig Workers and Pensions",
            abstract="This paper studies voluntary pension enrollment among gig workers in China.",
            fulltext="Page one discusses liquidity constraints and contribution floors.\x0cPage two analyzes subsidies.",
        )
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].text_source, "abstract")
        self.assertEqual(chunks[1].page_number, 1)
        self.assertEqual(chunks[2].page_number, 2)

        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "semantic_search": {
                            "backend": "qdrant",
                            "qdrant": {
                                "url": "https://qdrant.in.rileyw.top",
                                "collection": "zotero_library_v4l",
                                "embedding_dim": 8,
                                "state_db_path": str(Path(td) / "state.sqlite"),
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            fake_q = _FakeQdrant()
            fake_llm = _FakeLLM(dim=8)
            svc = QdrantSemanticSearch(str(cfg_file), qdrant_client=fake_q, llm=fake_llm)
            fake_zot = MagicMock()
            fake_zot.items.return_value = [
                {
                    "key": "ABCD1234",
                    "data": {
                        "key": "ABCD1234",
                        "itemType": "journalArticle",
                        "title": "Gig Workers and Pensions",
                        "abstractNote": "Voluntary pension enrollment under contribution floors and matching subsidies.",
                        "date": "2026",
                        "dateModified": "2026-12-27T00:00:00Z",
                        "creators": [{"firstName": "Ruilin", "lastName": "Wen"}],
                        "collections": ["COL1"],
                        "tags": [{"tag": "pension"}],
                    },
                },
                {
                    "key": "EFGH5678",
                    "data": {
                        "key": "EFGH5678",
                        "itemType": "journalArticle",
                        "title": "Platform Labor Supply",
                        "abstractNote": "Informal labor supply and precautionary saving across the life cycle.",
                        "date": "2025",
                        "dateModified": "2026-12-26T00:00:00Z",
                        "creators": [{"firstName": "Test", "lastName": "Author"}],
                        "collections": ["COL2"],
                        "tags": [{"tag": "labor"}],
                    },
                },
            ]
            fake_zot.last_modified_version.return_value = 42
            svc._zotero_client = fake_zot

            s1 = svc.update_database(extract_fulltext=False)
            self.assertEqual(s1["added_items"], 2)
            self.assertEqual(s1["chunks_embedded"], 2)
            self.assertEqual(fake_llm.doc_calls, 2)
            # Verify zero-quantization on_disk creation params
            self.assertTrue(fake_q.created_kwargs["vectors_config"]["dense"].on_disk)
            self.assertTrue(fake_q.created_kwargs["hnsw_config"].on_disk)
            self.assertTrue(fake_q.created_kwargs["on_disk_payload"])

            # Second sync with unchanged items -> 0 embedding calls
            s2 = svc.update_database(extract_fulltext=False)
            self.assertEqual(s2["skipped_items"], 2)
            self.assertEqual(s2["chunks_embedded"], 0)
            self.assertEqual(fake_llm.doc_calls, 2)

            # Metadata move (new collection) -> Tier 1 set_payload only, 0 embedding calls!
            fake_zot.items.return_value[0]["data"]["collections"] = ["COL1", "COL2"]
            fake_zot.items.return_value[0]["data"]["dateModified"] = "2026-12-27T01:00:00Z"
            s3 = svc.update_database(extract_fulltext=False)
            self.assertEqual(s3["refreshed_unchanged"], 1)
            self.assertEqual(s3["chunks_embedded"], 0)
            self.assertEqual(fake_llm.doc_calls, 2)

            # Search & batch_search (2 candidates -> reranker runs!)
            res = svc.search("pension subsidies", limit=5, filters={"collection": "COL2"})
            self.assertEqual(len(res["results"]), 2)
            self.assertTrue(res["rerank"]["applied"])

            bres = svc.batch_search(["pension subsidies", "contribution floor"], limit_per_query=3)
            self.assertEqual(bres["queries_count"], 2)
            self.assertEqual(len(bres["groups"]), 2)


if __name__ == "__main__":
    unittest.main()
