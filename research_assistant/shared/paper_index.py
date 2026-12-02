"""Corpus paper index model, lookups, aliases, duplicate groups, and manifest repointing."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
import errno
import json
import logging
import os
import re
import threading
from typing import Any
import unicodedata

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore

from research_assistant.shared.atomic import atomic_write_json
from research_assistant.shared.source_key import fold_name, fold_title, normalise_doi

logger = logging.getLogger(__name__)

_EDIT_LOCK = threading.Lock()

_FLOCK_UNSUPPORTED_ERRNOS = frozenset(
    e for e in (
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOSYS", None),
        getattr(errno, "EINVAL", None),
    )
    if e is not None
)

_MANIFEST_LOCKS_MUTEX = threading.Lock()
_MANIFEST_PATH_LOCKS: dict[str, threading.RLock] = {}
_MANIFEST_PATH_DEPTHS: dict[str, int] = {}
_MANIFEST_PATH_HANDLES: dict[str, Any] = {}


def _get_manifest_path_lock(canonical_path: str) -> threading.RLock:
    with _MANIFEST_LOCKS_MUTEX:
        if canonical_path not in _MANIFEST_PATH_LOCKS:
            _MANIFEST_PATH_LOCKS[canonical_path] = threading.RLock()
        return _MANIFEST_PATH_LOCKS[canonical_path]


def _reset_manifest_locks_at_fork() -> None:
    """Reset in-process lock state in forked child processes."""
    global _EDIT_LOCK
    _EDIT_LOCK = threading.Lock()
    with _MANIFEST_LOCKS_MUTEX:
        _MANIFEST_PATH_LOCKS.clear()
        _MANIFEST_PATH_DEPTHS.clear()
        _MANIFEST_PATH_HANDLES.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_manifest_locks_at_fork)


@contextmanager
def download_manifests_lock() -> Iterator[None]:
    """Acquire per-canonical-path thread + flock lock for download manifests.

    Must only be acquired at or after L3 in the global lock order:
    L1 (_ingest_lock) -> L2 (_EDIT_LOCK) -> L3 (download_manifests_lock) -> L4 (_MANIFEST_LOCK) -> L5 (_status_lock).
    """
    from research_assistant import config

    lock_path = os.path.join(getattr(config, "DATA_DIR", "data"), "download_manifests.lock")
    canonical_lock = os.path.realpath(os.path.abspath(lock_path))
    t_lock = _get_manifest_path_lock(canonical_lock)

    with t_lock:
        with _MANIFEST_LOCKS_MUTEX:
            depth = _MANIFEST_PATH_DEPTHS.get(canonical_lock, 0)
            if depth == 0:
                os.makedirs(os.path.dirname(canonical_lock) or ".", exist_ok=True)
                if fcntl is not None:
                    handle = None
                    try:
                        handle = open(canonical_lock, "a")
                        fcntl.flock(handle, fcntl.LOCK_EX)
                        _MANIFEST_PATH_HANDLES[canonical_lock] = handle
                    except OSError as exc:
                        if handle is not None:
                            try:
                                handle.close()
                            except OSError:
                                pass
                        _MANIFEST_PATH_HANDLES.pop(canonical_lock, None)
                        if exc.errno in _FLOCK_UNSUPPORTED_ERRNOS:
                            logger.debug(
                                "flock unsupported on %s (%s); using in-process manifest lock only.",
                                canonical_lock,
                                exc,
                            )
                        else:
                            raise
                    except BaseException:
                        if handle is not None:
                            try:
                                handle.close()
                            except OSError:
                                pass
                        _MANIFEST_PATH_HANDLES.pop(canonical_lock, None)
                        raise
            _MANIFEST_PATH_DEPTHS[canonical_lock] = depth + 1

        try:
            yield
        finally:
            with _MANIFEST_LOCKS_MUTEX:
                cur_depth = _MANIFEST_PATH_DEPTHS.get(canonical_lock, 1) - 1
                if cur_depth <= 0:
                    _MANIFEST_PATH_DEPTHS.pop(canonical_lock, None)
                    handle = _MANIFEST_PATH_HANDLES.pop(canonical_lock, None)
                    if handle is not None:
                        if fcntl is not None:
                            try:
                                fcntl.flock(handle, fcntl.LOCK_UN)
                            except OSError:
                                pass
                        try:
                            handle.close()
                        except OSError:
                            pass
                else:
                    _MANIFEST_PATH_DEPTHS[canonical_lock] = cur_depth


@dataclass(frozen=True)
class PaperEntry:
    document: str                     # ingest-manifest key: pdf_key(path), e.g. "doi_10.1038_nature05180.pdf"
    path: str
    title: str | None = None          # as read; normalised only for comparison
    first_authors: tuple[str, ...] = ()   # first-author surnames as read by each extractor, GROBID's first
    dois: tuple[str, ...] = ()
    arxiv_ids: tuple[str, ...] = ()


def normalise_arxiv(arxiv_id: str | None) -> str | None:
    """Lowercase, strip 'arxiv:' prefix and trailing r'v\\d+'."""
    if not arxiv_id:
        return None
    s = arxiv_id.strip().lower()
    if s.startswith("arxiv:"):
        s = s[len("arxiv:"):].strip()
    s = re.sub(r"v\d+$", "", s)
    return s if s else None


_PLACEHOLDER_DOI_RE = re.compile(r"xx|nnnn|yyy|zzzz")


def is_placeholder_doi(doi: str | None) -> bool:
    """True when normalise_doi(doi) is not None and the part after the first '/'
    matches re.search(r"xx|nnnn|yyy|zzzz", suffix).
    """
    if not doi:
        return False
    norm = normalise_doi(doi)
    if not norm or "/" not in norm:
        return False
    _, suffix = norm.split("/", 1)
    return bool(_PLACEHOLDER_DOI_RE.search(suffix))


def surname_key(name: str | None) -> str | None:
    """NFKD; drop every char whose unicodedata.category is Mn, Sk or Lm (so 'Kulyt˙e' and 'Kulytė' agree);
    then fold_name(); return the LAST whitespace token ('Essam Ghareeb' -> 'ghareeb'); empty -> None.
    """
    if not name:
        return None
    # Drop modifier symbols (Sk, Lm) before NFKD so compatibility decompositions
    # (e.g. U+02D9 dot above -> space + combining dot) do not insert whitespace
    # into a name like "Kulyt˙e".
    cleaned = "".join(c for c in name if unicodedata.category(c) not in ("Sk", "Lm"))
    norm = unicodedata.normalize("NFKD", cleaned)
    norm_cleaned = "".join(c for c in norm if unicodedata.category(c) not in ("Mn", "Sk", "Lm"))
    folded = fold_name(norm_cleaned)
    tokens = folded.split()
    if not tokens:
        return None
    return tokens[-1]


class PaperIndex:
    def __init__(
        self,
        path: str,
        papers: dict[str, PaperEntry] | None = None,
        aliases: dict[str, str] | None = None,
    ):
        self.path = path
        self._papers: dict[str, PaperEntry] = dict(papers) if papers else {}
        self._aliases: dict[str, str] = dict(aliases) if aliases else {}
        self._lookup_dirty: bool = True
        self._by_doi: dict[str, PaperEntry] = {}
        self._by_arxiv: dict[str, PaperEntry] = {}
        self._by_title: dict[str, list[tuple[PaperEntry, frozenset[str]]]] = {}
        self._lookup_lock = threading.Lock()

    def _invalidate_lookups(self) -> None:
        self._lookup_dirty = True

    def _ensure_lookups(self) -> None:
        if not self._lookup_dirty:
            return
        with self._lookup_lock:
            if not self._lookup_dirty:
                return
            by_doi: dict[str, PaperEntry] = {}
            by_arxiv: dict[str, PaperEntry] = {}
            by_title: dict[str, list[tuple[PaperEntry, frozenset[str]]]] = defaultdict(list)
            for entry in self._papers.values():
                for d in entry.dois:
                    if not is_placeholder_doi(d):
                        nd = normalise_doi(d)
                        if nd and nd not in by_doi:
                            by_doi[nd] = entry
                for a in entry.arxiv_ids:
                    na = normalise_arxiv(a)
                    if na and na not in by_arxiv:
                        by_arxiv[na] = entry
                ft = fold_title(entry.title)
                if ft:
                    surnames = frozenset(k for a in entry.first_authors if (k := surname_key(a)) is not None)
                    if surnames:
                        by_title[ft].append((entry, surnames))
            self._by_doi = by_doi
            self._by_arxiv = by_arxiv
            self._by_title = by_title
            self._lookup_dirty = False

    @classmethod
    def load(cls, path: str) -> "PaperIndex":
        """Missing or unparseable file -> empty index, logs a warning."""
        if not os.path.exists(path):
            return cls(path=path)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning("Paper index at %s is not a dict; using empty index", path)
                return cls(path=path)
            papers_data = data.get("papers", {})
            papers: dict[str, PaperEntry] = {}
            if isinstance(papers_data, dict):
                for doc, entry_data in papers_data.items():
                    if isinstance(entry_data, dict):
                        papers[doc] = PaperEntry(
                            document=entry_data.get("document", doc),
                            path=entry_data.get("path", ""),
                            title=entry_data.get("title"),
                            first_authors=tuple(entry_data.get("first_authors") or ()),
                            dois=tuple(entry_data.get("dois") or ()),
                            arxiv_ids=tuple(entry_data.get("arxiv_ids") or ()),
                        )
            aliases = data.get("aliases", {})
            if not isinstance(aliases, dict):
                aliases = {}
            return cls(path=path, papers=papers, aliases=aliases)
        except Exception as e:
            logger.warning("Failed to load paper index from %s: %s; using empty index", path, e)
            return cls(path=path)

    def save(self) -> None:
        """Atomic write to self.path."""
        data = {
            "version": 1,
            "papers": {
                doc: {
                    "document": entry.document,
                    "path": entry.path,
                    "title": entry.title,
                    "first_authors": list(entry.first_authors),
                    "dois": list(entry.dois),
                    "arxiv_ids": list(entry.arxiv_ids),
                }
                for doc, entry in self._papers.items()
            },
            "aliases": dict(self._aliases),
        }
        atomic_write_json(self.path, data)

    def add(self, entry: PaperEntry) -> None:
        """Replaces an entry with the same document."""
        filtered_dois = tuple(d for d in entry.dois if not is_placeholder_doi(d))
        if len(filtered_dois) != len(entry.dois):
            entry = replace(entry, dois=filtered_dois)
        self._papers[entry.document] = entry
        self._invalidate_lookups()

    def get(self, document: str) -> PaperEntry | None:
        return self._papers.get(document)

    def find_by_ids(self, doi: str | None = None, arxiv_id: str | None = None) -> PaperEntry | None:
        norm_doi = normalise_doi(doi) if doi and not is_placeholder_doi(doi) else None
        norm_arxiv = normalise_arxiv(arxiv_id) if arxiv_id else None
        if not norm_doi and not norm_arxiv:
            return None
        self._ensure_lookups()
        if norm_doi:
            hit = self._by_doi.get(norm_doi)
            if hit is not None:
                return hit
        if norm_arxiv:
            hit = self._by_arxiv.get(norm_arxiv)
            if hit is not None:
                return hit
        return None

    def find_all_by_title_author(
        self,
        title: str | None,
        first_authors: Iterable[str],
        exclude: str | None = None,
    ) -> list[PaperEntry]:
        folded_title = fold_title(title)
        if not folded_title:
            return []
        query_keys = {k for a in first_authors if (k := surname_key(a)) is not None}
        if not query_keys:
            return []

        self._ensure_lookups()
        candidates = self._by_title.get(folded_title)
        if not candidates:
            return []
        matches = []
        for entry, entry_keys in candidates:
            if exclude and entry.document == exclude:
                continue
            if query_keys & entry_keys:
                matches.append(entry)
        return matches

    def find_by_title_author(
        self,
        title: str | None,
        first_authors: Iterable[str],
        exclude: str | None = None,
    ) -> PaperEntry | None:
        matches = self.find_all_by_title_author(title, first_authors, exclude=exclude)
        return matches[0] if matches else None

    def add_alias(self, alias: str, document: str) -> None:
        self._aliases[alias] = document

    def retire(self, document: str, keeper: str) -> None:
        """Union document's dois/arxiv_ids into keeper's entry (if keeper is indexed),
        delete document's entry, and add_alias(document, keeper). No-op if absent.
        keeper == "" (a --drop): delete the entry, no alias.
        """
        entry = self._papers.get(document)
        if entry is None:
            return

        del self._papers[document]

        if keeper:
            keeper_entry = self._papers.get(keeper)
            if keeper_entry is not None:
                new_dois = tuple(sorted(set(keeper_entry.dois) | set(entry.dois)))
                new_arxiv = tuple(sorted(set(keeper_entry.arxiv_ids) | set(entry.arxiv_ids)))
                new_dois = tuple(d for d in new_dois if not is_placeholder_doi(d))
                self._papers[keeper] = replace(keeper_entry, dois=new_dois, arxiv_ids=new_arxiv)
            self.add_alias(document, keeper)
        self._invalidate_lookups()

    def repoint_path(self, old_path: str, new_path: str) -> int:
        norm_old = os.path.abspath(old_path)
        count = 0
        for doc, entry in list(self._papers.items()):
            if entry.path and os.path.abspath(entry.path) == norm_old:
                self._papers[doc] = replace(entry, path=new_path)
                count += 1
        if count:
            self._invalidate_lookups()
        return count

    def resolve(self, document_or_alias: str) -> PaperEntry | None:
        curr = document_or_alias
        visited = set()
        while curr in self._aliases and curr not in visited:
            visited.add(curr)
            curr = self._aliases[curr]
        return self.get(curr)

    def duplicate_groups(self) -> list[dict]:
        groups: list[dict] = []

        # 1. DOI duplicates
        doi_map: dict[str, set[str]] = defaultdict(set)
        for entry in self._papers.values():
            for d in entry.dois:
                if is_placeholder_doi(d):
                    continue
                norm = normalise_doi(d)
                if norm and not is_placeholder_doi(norm):
                    doi_map[norm].add(entry.document)
        for key in sorted(doi_map):
            docs = doi_map[key]
            if len(docs) > 1:
                groups.append({"reason": "doi", "key": key, "documents": sorted(docs)})

        # 2. arXiv duplicates
        arxiv_map: dict[str, set[str]] = defaultdict(set)
        for entry in self._papers.values():
            for a in entry.arxiv_ids:
                norm = normalise_arxiv(a)
                if norm:
                    arxiv_map[norm].add(entry.document)
        for key in sorted(arxiv_map):
            docs = arxiv_map[key]
            if len(docs) > 1:
                groups.append({"reason": "arxiv", "key": key, "documents": sorted(docs)})

        # 3. Title + Author duplicates
        title_groups: dict[str, list[PaperEntry]] = defaultdict(list)
        for entry in self._papers.values():
            ft = fold_title(entry.title)
            if ft:
                entry_keys = {k for a in entry.first_authors if (k := surname_key(a)) is not None}
                if entry_keys:
                    title_groups[ft].append(entry)

        for ft in sorted(title_groups):
            entries = title_groups[ft]
            if len(entries) < 2:
                continue
            # Cluster entries sharing at least one surname key using connected components
            adj: dict[str, set[str]] = {e.document: set() for e in entries}
            entry_surnames = {
                e.document: {k for a in e.first_authors if (k := surname_key(a)) is not None}
                for e in entries
            }
            for i, e1 in enumerate(entries):
                for e2 in entries[i + 1:]:
                    if entry_surnames[e1.document] & entry_surnames[e2.document]:
                        adj[e1.document].add(e2.document)
                        adj[e2.document].add(e1.document)

            visited = set()
            for doc in sorted(adj):
                if doc not in visited:
                    component = []
                    q = [doc]
                    visited.add(doc)
                    while q:
                        curr = q.pop()
                        component.append(curr)
                        for neighbor in adj[curr]:
                            if neighbor not in visited:
                                visited.add(neighbor)
                                q.append(neighbor)
                    if len(component) > 1:
                        groups.append({
                            "reason": "title_author",
                            "key": ft,
                            "documents": sorted(component),
                        })

        return groups

    def __len__(self) -> int:
        return len(self._papers)


@contextmanager
def edit(path: str) -> Iterator[PaperIndex]:
    """Module-level threading.Lock held; load, yield, save on clean exit."""
    with _EDIT_LOCK:
        idx = PaperIndex.load(path)
        yield idx
        idx.save()


def repoint_manifest(manifest_path: str, old_path: str, new_path: str) -> int:
    """Rewrite downloaded.json records whose 'path' basename == basename(old_path) to new_path; returns count."""
    with download_manifests_lock():
        if not os.path.exists(manifest_path):
            return 0
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning("Could not read manifest at %s: %s", manifest_path, e)
            return 0

        if not isinstance(data, (dict, list)):
            return 0

        target_basename = os.path.basename(old_path)
        count = 0
        records = data.values() if isinstance(data, dict) else data
        for record in records:
            # Abstract-only records carry "path": null.
            if isinstance(record, dict) and os.path.basename(record.get("path") or "") == target_basename:
                record["path"] = new_path
                count += 1

        if count > 0:
            atomic_write_json(manifest_path, data)

        return count
