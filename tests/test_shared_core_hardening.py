"""Hardening and regression tests for shared core modules (fetch, search, db, retrieve, paper_index, ingestion)."""

import concurrent.futures
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from research_assistant.shared import db, fetch, ingestion, paper_index, retrieve, search


class TestFetchHardening(unittest.TestCase):
    def test_biorxiv_abstract_url_maps_to_clean_full_pdf(self):
        urls = fetch.candidate_pdf_urls(
            "https://www.biorxiv.org/content/10.1101/2023.01.01.522400v1.abstract"
        )
        self.assertIn("https://www.biorxiv.org/content/10.1101/2023.01.01.522400v1.full.pdf", urls)
        self.assertFalse(any(".abstract.full.pdf" in u for u in urls))

    def test_short_initial_tcp_chunks_pass_pdf_magic_check_and_create_parent_dir(self):
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.headers = {"Content-Type": "application/pdf"}
        fake_resp.iter_content.return_value = iter([b"%P", b"DF", b"-1.7\nhello pdf"])
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        with tempfile.TemporaryDirectory() as tmp:
            dest = os.path.join(tmp, "nested", "dir", "paper.pdf")
            with patch.object(fetch.requests, "get", return_value=fake_resp):
                ok, reason = fetch.download_pdf("https://example.org/paper.pdf", dest)
            self.assertTrue(ok, msg=f"Unexpected failure: {reason}")
            self.assertIsNone(reason)
            with open(dest, "rb") as fh:
                self.assertEqual(fh.read(), b"%PDF-1.7\nhello pdf")


class TestSearchHardening(unittest.TestCase):
    def test_query_embedding_cache_deduplicates_repeated_queries(self):
        search.clear_query_embed_cache()
        embed_calls = []

        class CountingEmbedder:
            def embed_query(self, q):
                embed_calls.append(q)
                return [0.1, 0.2, 0.3]

        class DummyCollection:
            is_lancedb = False

            def query(self, **kwargs):
                return {"ids": [["chunk_0"]], "documents": [["doc"]], "metadatas": [[{"document": "a.pdf"}]], "distances": [[0.1]]}

        class DummyBM25:
            tokenizer_version = "v2"

            def get_scores(self, toks):
                return [1.0, 0.5]

            def get_batch_scores(self, toks, pool):
                return [1.0 for _ in pool]

        emb = CountingEmbedder()
        col = DummyCollection()
        bm25 = DummyBM25()
        texts = ["quantum flow matching", "other text"]
        metas = [{"document": "a.pdf"}, {"document": "b.pdf"}]

        search.hybrid_search("quantum flow matching", col, bm25, texts, metas, top_k=2, embeddings_model=emb, doc_filter={"a.pdf"})
        search.hybrid_search("quantum flow matching", col, bm25, texts, metas, top_k=2, embeddings_model=emb, doc_filter={"b.pdf"})
        self.assertEqual(len(embed_calls), 1)

    def test_top_k_zero_and_empty_pool_do_not_crash_or_return_all(self):
        search.clear_query_embed_cache()

        class DummyEmbedder:
            def embed_query(self, q):
                return [0.1, 0.2]

        class DummyCollection:
            is_lancedb = False

            def query(self, **kwargs):
                return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        class StrictBM25:
            tokenizer_version = "v2"

            def get_batch_scores(self, toks, pool):
                if not pool:
                    raise ValueError("empty pool should never be passed")
                return [1.0 for _ in pool]

        texts = ["alpha", "beta"]
        metas = [{"document": "a.pdf"}, {"document": "b.pdf"}]
        self.assertEqual(
            search.hybrid_search("alpha", DummyCollection(), StrictBM25(), texts, metas, top_k=0, embeddings_model=DummyEmbedder()),
            [],
        )
        self.assertEqual(
            search.hybrid_search("alpha", DummyCollection(), StrictBM25(), texts, metas, top_k=2, doc_filter={"missing.pdf"}, embeddings_model=DummyEmbedder()),
            [],
        )


class TestPaperIndexFastLookup(unittest.TestCase):
    def test_secondary_hash_index_stays_consistent_across_add_retire_and_repoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            idx = paper_index.PaperIndex(os.path.join(tmp, "idx.json"))
            idx.add(paper_index.PaperEntry(
                document="a.pdf",
                path=os.path.join(tmp, "a.pdf"),
                title="Quantum Flow Matching",
                first_authors=("Ada Lovelace",),
                dois=("10.1103/s6zj-vzdp",),
                arxiv_ids=("2508.12413v1",),
            ))
            idx.add(paper_index.PaperEntry(
                document="b.pdf",
                path=os.path.join(tmp, "b.pdf"),
                title="Quantum Flow Matching",
                first_authors=("A. Lovelace",),
                dois=("10.48550/arxiv.2508.12413",),
            ))
            self.assertEqual(idx.find_by_ids(doi="https://doi.org/10.1103/s6zj-vzdp").document, "a.pdf")
            self.assertEqual(idx.find_by_ids(arxiv_id="arXiv:2508.12413").document, "a.pdf")
            self.assertEqual(len(idx.find_all_by_title_author("Quantum Flow Matching", ["Lovelace"])), 2)

            idx.retire("b.pdf", "a.pdf")
            self.assertEqual(len(idx.find_all_by_title_author("Quantum Flow Matching", ["Lovelace"])), 1)
            self.assertEqual(idx.find_by_ids(doi="10.48550/arxiv.2508.12413").document, "a.pdf")

            new_path = os.path.join(tmp, "processed", "a.pdf")
            idx.repoint_path(os.path.join(tmp, "a.pdf"), new_path)
            self.assertEqual(idx.find_by_ids(arxiv_id="2508.12413").path, new_path)


class TestDbAndRetrieveHardening(unittest.TestCase):
    def test_cache_key_watches_lance_table_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            table_dir = os.path.join(tmp, "custom_table.lance")
            os.makedirs(table_dir)
            with patch.object(db, "LANCEDB_PATH", tmp), \
                 patch.object(db, "COLLECTION_NAME", "other_col"), \
                 patch.object(db, "LANCE_TABLE_NAME", "custom_table"):
                key = db._cache_key()
            self.assertEqual(key[1], "custom_table")
            self.assertIsNotNone(key[3])

    def test_lance_sequence_proxy_thread_safety(self):
        rows = [{"text": f"row_{i}"} for i in range(60)]

        class FakeSearch:
            def __init__(self, start=0, lim=60):
                self._start = start
                self._lim = lim

            def offset(self, n):
                self._start = n
                return self

            def limit(self, n):
                self._lim = n
                return self

            def to_list(self):
                return rows[self._start : self._start + self._lim]

        class FakeAdapter:
            table = SimpleNamespace(search=lambda: FakeSearch())

            def count(self):
                return len(rows)

        proxy = db.LanceSequenceProxy(FakeAdapter(), "text", cache_size=8)

        def read_idx(i):
            return proxy[i]

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            got = list(ex.map(read_idx, range(len(rows))))
        self.assertEqual(got, [f"row_{i}" for i in range(len(rows))])

    def test_rank_documents_handles_empty_query_result(self):
        fake_col = MagicMock()
        fake_col.count.return_value = 3
        fake_col.query.return_value = {"documents": [], "metadatas": [], "distances": []}
        fake_client = MagicMock()
        fake_client.get_collection.return_value = fake_col

        with patch.object(retrieve, "open_store", return_value=fake_client), \
             patch.object(retrieve, "check_embedder"), \
             patch("research_assistant.shared.llm.get_embeddings", return_value=SimpleNamespace(embed_query=lambda q: [0.1])):
            self.assertEqual(retrieve.rank_documents("test query"), [])


class TestIngestionHardening(unittest.TestCase):
    def test_upsert_corpus_reports_zero_inserted_when_cancelled_before_embedding(self):
        fake_col = MagicMock()
        fake_col.is_lancedb = False
        fake_col.get.return_value = {"documents": [], "metadatas": [], "ids": []}
        fake_client = MagicMock()
        fake_client.get_or_create_collection.return_value = fake_col

        corpus = [{
            "document": "a.pdf",
            "citation": "A 2026",
            "page": 1,
            "type": "text_chunk",
            "content": "A sufficiently long scientific chunk about quantum flow matching transport.",
        }]
        with patch("research_assistant.shared.llm.get_embeddings", return_value=SimpleNamespace(embed_query=lambda q: [0.1])), \
             patch.object(ingestion, "open_store", return_value=fake_client), \
             patch.object(ingestion, "check_embedder"), \
             patch.object(ingestion, "embedder_record", return_value={"embedder": "m", "embedding_dim": 1}), \
             patch.object(ingestion, "get_max_chunk_index", return_value=0), \
             patch.object(ingestion, "upsert_summaries", return_value=0), \
             patch.object(ingestion.pipeline_status, "is_cancel_requested", return_value=True):
            inserted = ingestion.upsert_corpus(corpus)

        self.assertEqual(inserted, 0)
        fake_col.add.assert_not_called()


if __name__ == "__main__":
    unittest.main()
