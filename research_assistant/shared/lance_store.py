"""
Unified LanceDB storage and search adapter.

Replaces ChromaDB + monolithic BM25Okapi pickle with an embedded LanceDB
columnar store supporting:
- Deterministic content-addressed chunk IDs (no global sequential chunk_N)
- Fast zero-copy Arrow memory mapping
- Native Tantivy full-text search (FTS) + vector search
- Reciprocal Rank Fusion (RRF)
- Direct SQL filter pushdown (doc_filter, exclude_docs, exclude_types)
- Direct sequence-based neighbour lookup without loading the corpus into RAM
"""

import hashlib
import json
import os
import re
from typing import Any, Optional, Union

import numpy as np

try:
    import lancedb
    import lancedb.index
    import pyarrow as pa
except ImportError:
    lancedb = None
    pa = None

from research_assistant.config import (
    DEFAULT_TOP_K,
    EXCLUDED_FROM_EVIDENCE,
    LANCE_SUMMARY_TABLE_NAME,
    LANCE_TABLE_NAME,
    LANCEDB_PATH,
    QUARANTINE_TABLE_NAME,
    RRF_K,
)
from research_assistant.shared.log import get_logger

logger = get_logger("lance_store")


class RetrievalError(RuntimeError):
    """The vector index could not be searched.

    Distinct from an empty result: callers (the citation audit) must be able to
    tell "the index is broken" from "the paper has no matching passage".
    """


def compute_chunk_id(document: str, stored_form: str, seq: int, text: str) -> str:
    """Generate a deterministic content-addressed chunk identifier."""
    raw = f"{document}\x00{stored_form}\x00{seq}\x00{text}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    return f"chk_{digest[:24]}"


def compute_summary_id(document: str) -> str:
    """Deterministic ID for document summary."""
    return f"sum::{document}"


def escape_tantivy_query(query: str) -> str:
    r"""Sanitize and escape scientific query punctuation for Tantivy FTS.
    Escapes: [, ], :, (, ), ^, /, -, \, "
    """
    if not query:
        return ""
    return re.sub(r'([\\\[\]:()^/\-"])', r"\\\1", query)


def _schema_metadata_from(metadata: Optional[dict]) -> Optional[dict[bytes, bytes]]:
    """Encode embedder provenance from collection *metadata* onto a PyArrow schema."""
    if not metadata:
        return None
    encoded: dict[bytes, bytes] = {}
    for key in ("embedder", "embedder_build"):
        val = metadata.get(key)
        if val:
            encoded[key.encode("utf-8")] = str(val).encode("utf-8")
    return encoded or None


def get_papers_schema(dim: int = 768, schema_metadata: Optional[dict[bytes, bytes]] = None) -> "pa.Schema":
    """Schema for the main research papers chunk table."""
    return pa.schema([
        pa.field("chunk_id", pa.string()),
        pa.field("document", pa.string()),
        pa.field("citation_source", pa.string()),
        pa.field("stored_form", pa.string()),
        pa.field("section", pa.string()),
        pa.field("seq", pa.int32()),
        pa.field("page", pa.int32()),
        pa.field("page_first", pa.int32()),
        pa.field("page_last", pa.int32()),
        pa.field("tier", pa.string()),
        pa.field("text", pa.string()),
        pa.field("content_hash", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), dim)),
        pa.field("metadata_json", pa.string()),
    ], metadata=schema_metadata)


def get_summaries_schema(dim: int = 768, schema_metadata: Optional[dict[bytes, bytes]] = None) -> "pa.Schema":
    """Schema for document-level summaries (stage-1 retrieval)."""
    return pa.schema([
        pa.field("summary_id", pa.string()),
        pa.field("document", pa.string()),
        pa.field("citation_source", pa.string()),
        pa.field("summary", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), dim)),
        pa.field("metadata_json", pa.string()),
    ], metadata=schema_metadata)


def get_quarantine_schema() -> "pa.Schema":
    """Schema for dead-letter quarantined chunks (e.g. failed embeddings)."""
    return pa.schema([
        pa.field("chunk_id", pa.string()),
        pa.field("document", pa.string()),
        pa.field("stored_form", pa.string()),
        pa.field("seq", pa.int32()),
        pa.field("text", pa.string()),
        pa.field("error_reason", pa.string()),
        pa.field("created_at", pa.string()),
    ])


def get_lance_connection(path: Optional[str] = None):
    """Open or create a connection to the LanceDB database."""
    if lancedb is None:
        raise RuntimeError("lancedb is not installed. Please install lancedb and pyarrow.")
    target_path = path or LANCEDB_PATH
    if "://" not in str(target_path):
        os.makedirs(target_path, exist_ok=True)
    return lancedb.connect(target_path)


def list_table_names(conn) -> list[str]:
    """Return a list of table names across LanceDB API versions."""
    try:
        res = conn.list_tables()
        if hasattr(res, "tables"):
            return list(res.tables)
        if hasattr(conn, "table_names"):
            return list(conn.table_names())
        return [str(x) for x in res]
    except Exception:
        return []


def row_to_metadata(row: dict) -> dict:
    """Convert a LanceDB paper chunk row into the standard metadata dictionary."""
    meta = {
        "document": row.get("document", ""),
        "citation_source": row.get("citation_source", ""),
        "stored_form": row.get("stored_form", "text_chunk"),
        "section": row.get("section", ""),
        "seq": row.get("seq", 0),
        "page": row.get("page", 1),
        "page_first": row.get("page_first", row.get("page", 1)),
        "page_last": row.get("page_last", row.get("page", 1)),
        "type": row.get("stored_form", "text_chunk"),
        "tier": row.get("tier", "full_text"),
        "content_hash": row.get("content_hash", ""),
    }
    if row.get("metadata_json"):
        try:
            extra = json.loads(row["metadata_json"])
            if isinstance(extra, dict):
                meta.update(extra)
        except Exception:
            pass
    return meta


class LanceTableAdapter:
    """
    Adapter wrapping a LanceDB table to provide both modern native search
    and a Chroma-compatible collection facade.
    """

    def __init__(self, table, is_summary: bool = False):
        self.table = table
        self.name = table.name
        self.is_lancedb = True
        self.is_summary = is_summary
        self.metadata = {"hnsw:space": "cosine", "backend": "lancedb"}
        schema_meta = getattr(getattr(table, "schema", None), "metadata", None)
        if isinstance(schema_meta, dict):
            for key in ("embedder", "embedder_build"):
                raw_val = schema_meta.get(key.encode("utf-8"))
                if isinstance(raw_val, (bytes, bytearray)) and raw_val:
                    self.metadata[key] = bytes(raw_val).decode("utf-8")
                elif isinstance(raw_val, str) and raw_val:
                    self.metadata[key] = raw_val

    def count(self) -> int:
        try:
            return len(self.table)
        except Exception:
            return 0

    def __len__(self) -> int:
        return self.count()

    def create_fts_index(self, column: str = "text", replace: bool = True):
        """Create or replace Tantivy FTS index on target text columns.
        Indexes citation_source alongside text and summary.
        """
        try:
            target_cols = [column] if isinstance(column, str) else list(column)
            schema_names = set(self.table.schema.names) if hasattr(self.table, "schema") and hasattr(self.table.schema, "names") else set()
            if "citation_source" in schema_names and "citation_source" not in target_cols:
                target_cols.append("citation_source")
            for col in target_cols:
                if not schema_names or col in schema_names:
                    try:
                        self.table.create_index(col, config=lancedb.index.FTS(), replace=replace)
                        logger.info("Created Tantivy FTS index on table %s (column=%s)", self.name, col)
                    except Exception as e:
                        logger.warning("FTS index creation warning for %s col %s: %s", self.name, col, e)
        except Exception as e:
            logger.warning("FTS index creation warning for %s: %s", self.name, e)

    def ensure_fts_index(self, column: str = "text") -> bool:
        """Build the FTS index on any target column that lacks one; leave
        existing ones alone. Rows added after an index was built are still
        found (LanceDB searches unindexed rows) and optimize() folds them in,
        so an ingest batch needs no full rebuild. Returns whether it built."""
        target = "summary" if self.is_summary else column
        try:
            indexed = {c for i in self.table.list_indices() if i.index_type == "FTS" for c in i.columns}
        except Exception as exc:                    # noqa: BLE001 — cannot tell: build what is asked
            logger.debug("Could not list indices on %s (%s).", self.name, exc)
            indexed = set()
        schema_names = set(getattr(getattr(self.table, "schema", None), "names", []) or [])
        wanted = [target] + (["citation_source"] if "citation_source" in schema_names else [])
        missing = [c for c in wanted if c not in indexed]
        for col in missing:
            self.create_fts_index(col, replace=True)
        return bool(missing)

    def _build_where_sql(
        self,
        doc_filter: Optional[set] = None,
        exclude_types: Optional[set] = None,
        exclude_docs: Optional[set] = None,
    ) -> Optional[str]:
        clauses = []
        if doc_filter:
            quoted = ", ".join(f"'{d.replace(chr(39), chr(39)*2)}'" for d in sorted(doc_filter))
            clauses.append(f"document IN ({quoted})")
        if exclude_docs:
            quoted = ", ".join(f"'{d.replace(chr(39), chr(39)*2)}'" for d in sorted(exclude_docs))
            clauses.append(f"document NOT IN ({quoted})")
        if exclude_types:
            quoted = ", ".join(f"'{t.replace(chr(39), chr(39)*2)}'" for t in sorted(exclude_types))
            clauses.append(f"stored_form NOT IN ({quoted})")
        return " AND ".join(clauses) if clauses else None

    def search_vector(
        self,
        vector: list[float],
        top_k: int = DEFAULT_TOP_K,
        doc_filter: Optional[Union[str, set]] = None,
        exclude_types: Optional[set] = None,
        exclude_docs: Optional[set] = None,
        limit: Optional[int] = None,
    ) -> list[dict]:
        """Execute vector search with metric='cosine' and prefilter=True."""
        if limit is not None:
            top_k = limit
        doc_filter_set = {doc_filter} if isinstance(doc_filter, str) else doc_filter
        where_sql = self._build_where_sql(doc_filter_set, exclude_types, exclude_docs)
        vec_q = self.table.search(vector, query_type="vector")
        if hasattr(vec_q, "metric") and callable(getattr(vec_q, "metric")):
            try:
                vec_q = vec_q.metric("cosine")
            except Exception:
                pass
        if where_sql:
            try:
                vec_q = vec_q.where(where_sql, prefilter=True)
            except TypeError:
                vec_q = vec_q.where(where_sql)
            if hasattr(vec_q, "prefilter") and callable(getattr(vec_q, "prefilter")):
                try:
                    res = vec_q.prefilter(True)
                    if res is not None:
                        vec_q = res
                except Exception:
                    pass
        hits = vec_q.limit(top_k).to_list()
        results = []
        for h in hits:
            results.append({
                "chunk_id": h.get("chunk_id") or h.get("summary_id", ""),
                "chunk_index": int(h.get("seq", 0)),
                "text": h.get("text") or h.get("summary", ""),
                "metadata": row_to_metadata(h),
                "score": float(h.get("_distance", 0.0)),
                "_distance": float(h.get("_distance", 0.0)),
            })
        return results

    def search_hybrid(
        self,
        query: str,
        query_vector: list[float],
        top_k: int = DEFAULT_TOP_K,
        rrf_k: int = RRF_K,
        doc_filter: Optional[set] = None,
        exclude_types: Optional[set] = None,
        exclude_docs: Optional[set] = None,
        limit: Optional[int] = None,
    ) -> list[dict]:
        """
        Executes hybrid search combining dense vector search and Tantivy FTS,
        fused via Reciprocal Rank Fusion (RRF).
        """
        if limit is not None:
            top_k = limit
        where_sql = self._build_where_sql(doc_filter, exclude_types, exclude_docs)
        k_cand = max(60, top_k * 10) if (doc_filter or exclude_docs) else max(15, top_k * 3)

        # 1. Vector Search
        try:
            vec_q = self.table.search(query_vector, query_type="vector")
            if hasattr(vec_q, "metric") and callable(getattr(vec_q, "metric")):
                try:
                    vec_q = vec_q.metric("cosine")
                except Exception:
                    pass
            if where_sql:
                try:
                    vec_q = vec_q.where(where_sql, prefilter=True)
                except TypeError:
                    vec_q = vec_q.where(where_sql)
                if hasattr(vec_q, "prefilter") and callable(getattr(vec_q, "prefilter")):
                    try:
                        res = vec_q.prefilter(True)
                        if res is not None:
                            vec_q = res
                    except Exception:
                        pass
            vec_hits = vec_q.limit(k_cand).to_list()
        except Exception as e:
            # Returning [] here made a broken index indistinguishable from "no
            # evidence", so the citation judge reported "Unclear". Raise instead.
            raise RetrievalError(f"vector search failed: {e}") from e

        # 2. Tantivy Full-Text Search
        try:
            sanitized_query = escape_tantivy_query(query)
            fts_q = self.table.search(sanitized_query, query_type="fts")
            if where_sql:
                fts_q = fts_q.where(where_sql)
            fts_hits = fts_q.limit(k_cand).to_list()
        except Exception as e:
            # FTS is the lexical complement; the vector hits are still usable.
            logger.warning("LanceDB FTS search failed (continuing with vector hits): %s", e)
            fts_hits = []

        # 3. Reciprocal Rank Fusion
        fused_scores = {}
        lookup = {}

        for rank, hit in enumerate(fts_hits):
            cid = hit.get("chunk_id")
            if not cid:
                continue
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rank + 1 + rrf_k))
            lookup[cid] = hit

        for rank, hit in enumerate(vec_hits):
            cid = hit.get("chunk_id")
            if not cid:
                continue
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rank + 1 + rrf_k))
            lookup[cid] = hit

        ranked = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        results = []
        for cid, rrf_score in ranked:
            h = lookup[cid]
            results.append({
                "chunk_id": cid,
                "chunk_index": int(h.get("seq", 0)),
                "text": h.get("text", ""),
                "metadata": row_to_metadata(h),
                "rrf_score": round(rrf_score, 5),
            })

        return results

    def find_chunk_by_seq(
        self,
        document: str,
        seq: int,
        exclude_types: Optional[set] = None,
    ) -> Optional[tuple[int, str, dict]]:
        """Look up a single chunk by (document, seq) directly via SQL filter."""
        if not document:
            return None
        doc_esc = document.replace("'", "''")
        conds = [f"document = '{doc_esc}'", f"seq = {int(seq)}"]
        if exclude_types:
            quoted = ", ".join(f"'{t.replace(chr(39), chr(39)*2)}'" for t in sorted(exclude_types))
            conds.append(f"stored_form NOT IN ({quoted})")
        where_sql = " AND ".join(conds)
        try:
            rows = self.table.search().where(where_sql).limit(5).to_list()
        except Exception as e:
            logger.warning("Chunk lookup by seq failed for %s seq=%s: %s", document, seq, e)
            return None
        if not rows:
            return None
        # Captions and figure_image placeholders can share seq; prefer prose chunks.
        rows.sort(key=lambda r: 0 if r.get("stored_form") == "text_chunk" else 1)
        row = rows[0]
        return int(row.get("seq", seq)), row.get("text", ""), row_to_metadata(row)

    def find_document_chunks(
        self,
        document: str,
        exclude_types: Optional[set] = None,
    ) -> list[tuple[int, str, dict]]:
        """Fetch all matching chunks for a document ordered by seq."""
        if not document:
            return []
        where_sql = self._build_where_sql({document}, exclude_types=exclude_types)
        try:
            rows = self.table.search().where(where_sql).limit(10000).to_list()
        except Exception as e:
            logger.warning("Document chunk fetch failed for %s: %s", document, e)
            return []
        rows.sort(key=lambda r: int(r.get("seq", 0)))
        return [(int(r.get("seq", 0)), r.get("text", ""), row_to_metadata(r)) for r in rows]

    def get_linked_chunks(
        self,
        document: str,
        linked_seqs_csv: str,
        exclude_types: Optional[set] = None,
        max_links: int = 2,
    ) -> list[tuple[int, str, dict]]:
        """Fetch cross-linked companion chunks (e.g. Table 1, Figure 2, Footnote 3) across stored_forms."""
        if not document or not linked_seqs_csv:
            return []
        seq_ints: list[int] = []
        for tok in str(linked_seqs_csv).split(","):
            tok_s = tok.strip()
            if tok_s.isdigit():
                seq_ints.append(int(tok_s))
            if len(seq_ints) >= max_links:
                break
        if not seq_ints:
            return []

        doc_esc = document.replace(chr(39), chr(39) * 2)
        seq_csv = ", ".join(str(x) for x in seq_ints)
        conds = [f"document = '{doc_esc}'", f"seq IN ({seq_csv})"]
        if exclude_types:
            quoted = ", ".join(f"'{t.replace(chr(39), chr(39)*2)}'" for t in sorted(exclude_types))
            conds.append(f"stored_form NOT IN ({quoted})")
        where_sql = " AND ".join(conds)
        try:
            rows = self.table.search().where(where_sql).limit(max_links * 2).to_list()
        except Exception as e:
            logger.debug("Linked chunk fetch failed for %s (%s): %s", document, linked_seqs_csv, e)
            return []
        rows.sort(key=lambda r: int(r.get("seq", 0)))
        out: list[tuple[int, str, dict]] = []
        seen_seqs: set[int] = set()
        for r in rows:
            s_val = int(r.get("seq", 0))
            if s_val in seen_seqs:
                continue
            seen_seqs.add(s_val)
            out.append((s_val, r.get("text", ""), row_to_metadata(r)))
            if len(out) >= max_links:
                break
        return out

    def get_neighbours(
        self,
        document: str,
        stored_form: str,
        seq: int,
        window: int = 1,
        exclude_types: Optional[set] = None,
        figure_id: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Fetch adjacent chunks belonging to the same document and stored_form.
        For discrete non-contiguous artifacts (``caption``, ``table``, ``formula``,
        ``footnote``), adjacent ``seq`` rows are only returned when they share the
        same non-empty *figure_id* (e.g. multi-chunk split Markdown tables), preventing
        ``Figure 1`` or ``Table 1`` from contaminating ``Figure 2``.
        Returns (context_before, context_after).
        """
        if window <= 0:
            return "", ""

        sf_low = (stored_form or "").strip().lower()
        non_contiguous = sf_low in {"caption", "table", "formula", "footnote"}
        clean_fig_id = (figure_id or "").strip()
        if non_contiguous and not clean_fig_id:
            return "", ""

        conds = [
            f"document = '{document.replace(chr(39), chr(39)*2)}'",
            f"stored_form = '{stored_form.replace(chr(39), chr(39)*2)}'",
            f"seq >= {seq - window}",
            f"seq <= {seq + window}",
        ]
        if exclude_types:
            quoted = ", ".join(f"'{t.replace(chr(39), chr(39)*2)}'" for t in sorted(exclude_types))
            conds.append(f"stored_form NOT IN ({quoted})")

        where_sql = " AND ".join(conds)
        try:
            rows = self.table.search().where(where_sql).to_list()
        except Exception as e:
            logger.warning("Neighbour fetch failed: %s", e)
            return "", ""

        if non_contiguous:
            rows = [
                r for r in rows
                if str(row_to_metadata(r).get("figure_id") or "").strip() == clean_fig_id
            ]

        rows.sort(key=lambda r: r.get("seq", 0))
        before = [r.get("text", "") for r in rows if r.get("seq", 0) < seq]
        after = [r.get("text", "") for r in rows if r.get("seq", 0) > seq]
        return "\n".join(before), "\n".join(after)

    # ─── ChromaDB Compatibility Facade ────────────────────────────────────────

    def add(
        self,
        embeddings: Optional[list] = None,
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
        **kwargs,
    ):
        """Chroma-compatible add interface for LanceDB."""
        ids = ids or kwargs.get("ids", [])
        documents = documents or kwargs.get("documents", [])
        embeddings = embeddings or kwargs.get("embeddings", [])
        metadatas = metadatas or kwargs.get("metadatas", [])

        if not ids:
            return

        records = []
        for i, cid in enumerate(ids):
            doc_text = documents[i] if i < len(documents) else ""
            meta = metadatas[i] if i < len(metadatas) and metadatas[i] else {}
            vec = embeddings[i] if i < len(embeddings) and embeddings[i] is not None else []
            if hasattr(vec, "tolist"):
                vec = vec.tolist()
            elif hasattr(vec, "__iter__"):
                vec = [float(x) for x in vec]
            else:
                vec = []

            extra_meta = {
                k: v for k, v in meta.items()
                if k not in ("document", "citation_source", "type", "stored_form", "section", "seq", "page", "page_first", "page_last", "tier")
            }
            extra_json = json.dumps(extra_meta) if extra_meta else ""

            if self.is_summary:
                rec = {
                    "summary_id": cid,
                    "document": str(meta.get("document", "")),
                    "citation_source": str(meta.get("citation_source", "")),
                    "summary": str(doc_text),
                    "vector": vec,
                    "metadata_json": extra_json,
                }
            else:
                stored_form = str(meta.get("stored_form") or meta.get("type") or "text_chunk")
                seq = int(meta.get("seq", 0))
                content_hash = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()
                page = int(meta.get("page", 1))
                rec = {
                    "chunk_id": cid,
                    "document": str(meta.get("document", "")),
                    "citation_source": str(meta.get("citation_source", "")),
                    "stored_form": stored_form,
                    "section": str(meta.get("section", "")),
                    "seq": seq,
                    "page": page,
                    "page_first": int(meta.get("page_first", page)),
                    "page_last": int(meta.get("page_last", page)),
                    "tier": str(meta.get("tier") or meta.get("evidence_tier") or "full_text"),
                    "text": str(doc_text),
                    "content_hash": content_hash,
                    "vector": vec,
                    "metadata_json": extra_json,
                }
            records.append(rec)

        if records:
            self.table.add(records)

    def upsert(
        self,
        embeddings: Optional[list] = None,
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
        **kwargs,
    ):
        """Chroma-compatible upsert interface for LanceDB."""
        ids = ids or kwargs.get("ids", [])
        if not ids:
            return
        id_field = "summary_id" if self.is_summary else "chunk_id"
        try:
            quoted = ", ".join(f"'{c.replace(chr(39), chr(39)*2)}'" for c in ids)
            self.table.delete(f"{id_field} IN ({quoted})")
        except Exception:
            pass
        self.add(embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids, **kwargs)

    def delete(
        self,
        ids: Optional[list[str]] = None,
        where: Optional[dict] = None,
        **kwargs,
    ):
        """Chroma-compatible delete interface for LanceDB."""
        id_field = "summary_id" if self.is_summary else "chunk_id"
        conds = []
        if ids:
            quoted = ", ".join(f"'{c.replace(chr(39), chr(39)*2)}'" for c in ids)
            conds.append(f"{id_field} IN ({quoted})")
        if where:
            w_sql = self._parse_chroma_where(where)
            if w_sql:
                conds.append(w_sql)
        if not conds:
            raise ValueError("delete() requires either ids or where clause")
        where_sql = " AND ".join(conds)
        self.table.delete(where_sql)

    def rebuild_fts_index(self, column: str = "text"):
        """Rebuild FTS index on target text/summary column."""
        target_col = "summary" if self.is_summary else column
        self.create_fts_index(target_col)

    def compact_if_fragmented(self, *, min_share: float = 0.10, max_fragments: int = 256) -> bool:
        """optimize() only when compaction is worth a full rewrite.

        Every add is a new fragment, and compaction merges them into the big
        one — rewriting the whole table (~600 MB at 157k chunks) and leaving
        the old copy on disk for the 7-day version window. After every ingest
        batch that piled up ~36 dead copies (21 GB). So: compact once the rows
        outside the largest fragment reach `min_share` of the table, or the
        fragment count reaches `max_fragments` (search slows with many).
        Returns whether it optimized; unreadable stats fall back to optimizing.
        """
        try:
            stats = self.table.stats()
            frag = stats["fragment_stats"]
            n_frag = int(frag["num_fragments"])
            outside = int(stats["num_rows"]) - int(frag["lengths"]["max"])
            total = int(stats["num_rows"])
        except Exception as exc:                    # noqa: BLE001 — old behaviour when we cannot tell
            logger.debug("No fragment stats for %s (%s) — optimizing.", self.name, exc)
            self.optimize()
            return True
        if n_frag <= 1 or (n_frag < max_fragments and outside < min_share * total):
            logger.info("Skipping compaction of %s: %d fragments, %d of %d rows outside the largest.",
                        self.name, n_frag, max(outside, 0), total)
            return False
        self.optimize()
        return True

    def optimize(self, cleanup_older_than_days: int = 7):
        """Compact small files and clean up old table versions."""
        from datetime import timedelta

        older_than = timedelta(days=cleanup_older_than_days)
        if hasattr(self.table, "optimize"):
            # compact_files / cleanup_old_versions are deprecated since lancedb 0.21.
            try:
                self.table.optimize(cleanup_older_than=older_than)
                logger.info(
                    "Optimized LanceDB table %s (versions older than %d days cleaned up)",
                    self.name, cleanup_older_than_days,
                )
            except Exception as exc:
                logger.warning("Table optimize failed on %s: %s", self.name, exc)
            return

        try:
            if hasattr(self.table, "compact_files"):
                self.table.compact_files()
                logger.info("Compacted files for LanceDB table %s", self.name)
        except Exception as exc:
            logger.warning("Table compact_files failed on %s: %s", self.name, exc)

        try:
            if hasattr(self.table, "cleanup_old_versions"):
                self.table.cleanup_old_versions(older_than=older_than)
                logger.info("Cleaned up old versions older than %d days for LanceDB table %s", cleanup_older_than_days, self.name)
        except Exception as exc:
            logger.warning("Table cleanup_old_versions failed on %s: %s", self.name, exc)

    def query(
        self,
        query_embeddings: Optional[list] = None,
        n_results: int = 10,
        where: Optional[dict] = None,
        include: Optional[list] = None,
    ) -> dict:
        """Chroma-compatible query interface."""
        if not query_embeddings or not query_embeddings[0]:
            return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}

        vec = query_embeddings[0]
        q = self.table.search(vec, query_type="vector")
        if hasattr(q, "metric") and callable(getattr(q, "metric")):
            try:
                q = q.metric("cosine")
            except Exception:
                pass

        if where:
            where_sql = self._parse_chroma_where(where)
            if where_sql:
                try:
                    q = q.where(where_sql, prefilter=True)
                except TypeError:
                    q = q.where(where_sql)
                if hasattr(q, "prefilter") and callable(getattr(q, "prefilter")):
                    try:
                        q = q.prefilter(True)
                    except Exception:
                        pass

        hits = q.limit(n_results).to_list()
        ids = [h.get("chunk_id") or h.get("summary_id", "") for h in hits]
        texts = [h.get("text") or h.get("summary", "") for h in hits]
        metadatas = []
        distances = [float(h.get("_distance", 0.0)) for h in hits]

        for h in hits:
            meta = {
                "document": h.get("document", ""),
                "citation_source": h.get("citation_source", ""),
                "stored_form": h.get("stored_form", ""),
                "section": h.get("section", ""),
                "seq": h.get("seq", 0),
                "page": h.get("page", 1),
                "type": h.get("stored_form", ""),
            }
            if h.get("metadata_json"):
                try:
                    meta.update(json.loads(h["metadata_json"]))
                except Exception:
                    pass
            metadatas.append(meta)

        return {
            "ids": [ids],
            "documents": [texts],
            "metadatas": [metadatas],
            "distances": [distances],
        }

    def get(
        self,
        ids: Optional[list[str]] = None,
        where: Optional[dict] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        include: Optional[list] = None,
    ) -> dict:
        """Chroma-compatible get interface."""
        conds = []
        id_col = "summary_id" if self.is_summary else "chunk_id"
        if ids:
            quoted = ", ".join(f"'{cid.replace(chr(39), chr(39)*2)}'" for cid in ids)
            conds.append(f"{id_col} IN ({quoted})")
        if where:
            w_sql = self._parse_chroma_where(where)
            if w_sql:
                conds.append(w_sql)

        q = self.table.search()
        if conds:
            q = q.where(" AND ".join(conds))
        if offset:
            q = q.offset(offset)
        if limit is not None:
            q = q.limit(limit)
        else:
            total_rows = self.count()
            if total_rows > 0:
                q = q.limit(total_rows)

        try:
            hits = q.to_list()
        except Exception:
            hits = []

        ret_ids = [h.get(id_col, "") for h in hits]
        ret_docs = [h.get("text") or h.get("summary", "") for h in hits]
        ret_metas = []
        for h in hits:
            m = {
                "document": h.get("document", ""),
                "citation_source": h.get("citation_source", ""),
                "type": h.get("stored_form", ""),
                "section": h.get("section", ""),
                "seq": h.get("seq", 0),
            }
            if h.get("metadata_json"):
                try:
                    m.update(json.loads(h["metadata_json"]))
                except Exception:
                    pass
            ret_metas.append(m)

        return {"ids": ret_ids, "documents": ret_docs, "metadatas": ret_metas}

    def _parse_chroma_where(self, where: dict) -> Optional[str]:
        if not where:
            return None
        parts = []
        if "$and" in where:
            sub = [self._parse_chroma_where(w) for w in where["$and"]]
            return " AND ".join(s for s in sub if s)
        for k, v in where.items():
            if isinstance(v, dict):
                if "$in" in v:
                    quoted = ", ".join(f"'{x.replace(chr(39), chr(39)*2)}'" for x in v["$in"])
                    col = "stored_form" if k == "type" else k
                    parts.append(f"{col} IN ({quoted})")
                elif "$nin" in v:
                    quoted = ", ".join(f"'{x.replace(chr(39), chr(39)*2)}'" for x in v["$nin"])
                    col = "stored_form" if k == "type" else k
                    parts.append(f"{col} NOT IN ({quoted})")
            else:
                col = "stored_form" if k == "type" else k
                parts.append(f"{col} = '{str(v).replace(chr(39), chr(39)*2)}'")
        return " AND ".join(parts) if parts else None


class EmbeddingDimensionMismatch(ValueError):
    """An existing table's vector width differs from the configured embedder's."""


class LanceStoreClient:
    """Chroma-like client interface for LanceDB."""

    def __init__(self, path: Optional[str] = None):
        self.db = get_lance_connection(path)

    def heartbeat(self):
        return 1

    def list_tables(self) -> list[str]:
        return list_table_names(self.db)

    def list_collections(self) -> list[str]:
        return self.list_tables()

    def get_or_create_collection(self, name: str, metadata: Optional[dict] = None) -> LanceTableAdapter:
        """Open the table, or create it sized for the embedder.

        ``metadata["embedding_dim"]`` (from db.embedder_record) is the vector width of a
        new papers or summaries table. These tables were hard-coded to 768 dimensions, so
        any other embedder failed on its first add() with "Cannot cast to FixedSizeList(768)".
        An existing table of another width is refused here, with the fix, rather than later
        at add() or search time.
        """
        name_lower = name.lower()
        is_summary = "summar" in name_lower
        is_quarantine = "quarantine" in name_lower
        dim = (metadata or {}).get("embedding_dim")
        if dim is not None:
            dim = int(dim)
        tables = self.list_tables()
        if name in tables:
            table = self.db.open_table(name)
            if dim is not None and not is_quarantine:
                have = table.schema.field("vector").type.list_size
                if have != dim:
                    raise EmbeddingDimensionMismatch(
                        f"Table {name} holds {have}-d vectors but the embedder makes {dim}-d. "
                        "Build a new index: set CITATION_INDEX_VERSION to a new number."
                    )
            return LanceTableAdapter(table, is_summary=is_summary)

        if is_quarantine:
            return LanceTableAdapter(
                self.db.create_table(name, schema=get_quarantine_schema()), is_summary=is_summary
            )
        if dim is None:
            raise ValueError(
                f"Cannot create table {name}: metadata must carry 'embedding_dim' "
                "(see shared.db.embedder_record)."
            )
        schema_meta = _schema_metadata_from(metadata)
        schema = (
            get_summaries_schema(dim, schema_metadata=schema_meta)
            if is_summary
            else get_papers_schema(dim, schema_metadata=schema_meta)
        )
        return LanceTableAdapter(self.db.create_table(name, schema=schema), is_summary=is_summary)

    def get_collection(self, name: str) -> LanceTableAdapter:
        tables = self.list_tables()
        if name not in tables:
            raise KeyError(f"Table {name} not found in LanceDB (existing: {tables})")
        return LanceTableAdapter(self.db.open_table(name), is_summary=("summar" in name.lower()))


# Alias for backward and facade compatibility
LanceCollection = LanceTableAdapter
