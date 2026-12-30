"""Unit tests for Tier 2 multi-format authoring (.bib, .tex, .docx, .md),
non-destructive draft citing, pre-existing BibTeX verification, and two-speed live audit streaming.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from lxml import etree

from research_assistant import config
from research_assistant.agents import agent8_verifier
from research_assistant.audit.manuscript_claims import (
    extract_claims_from_manuscript,
    register_manuscript_references_for_fetcher,
)
from research_assistant.shared import seed_audit
from research_assistant.shared.bib_parser import (
    entries_to_bibtex,
    parse_any_references,
    parse_bibtex,
    parse_plain_references,
    parse_thebibliography,
    resolve_bib_entries_to_corpus,
)
from research_assistant.shared.draft_input import (
    DraftInputError,
    read_draft,
    reconstruct_cited_docx,
    reconstruct_cited_tex,
    tex_to_text,
)


def _build_synthetic_docx(paragraphs: list[tuple[str | None, str]], extra_entry: tuple[str, bytes] | None = None) -> bytes:
    """Create a minimal valid OOXML .docx byte payload from ``[(style, text), ...]``."""
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    nsmap = {"w": w_ns}
    doc_el = etree.Element(f"{{{w_ns}}}document", nsmap=nsmap)
    body_el = etree.SubElement(doc_el, f"{{{w_ns}}}body")

    for style_name, text in paragraphs:
        p_el = etree.SubElement(body_el, f"{{{w_ns}}}p")
        if style_name:
            ppr = etree.SubElement(p_el, f"{{{w_ns}}}pPr")
            pstyle = etree.SubElement(ppr, f"{{{w_ns}}}pStyle")
            pstyle.set(f"{{{w_ns}}}val", style_name)
        r_el = etree.SubElement(p_el, f"{{{w_ns}}}r")
        t_el = etree.SubElement(r_el, f"{{{w_ns}}}t")
        t_el.text = text

    xml_bytes = etree.tostring(doc_el, xml_declaration=True, encoding="UTF-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml_bytes)
        zf.writestr("[Content_Types].xml", b'<?xml version="1.0" encoding="UTF-8"?><Types/>')
        if extra_entry:
            zf.writestr(extra_entry[0], extra_entry[1])
    return buf.getvalue()


class _FakeCollection:
    is_lancedb = False

    def __init__(self, docs: list[tuple[str, dict]]):
        self._texts = [d[0] for d in docs]
        self._metas = [d[1] for d in docs]

    def count(self) -> int:
        return len(self._texts)

    def get(self, where=None, include=None, limit=None):
        texts_out = []
        metas_out = []
        for txt, meta in zip(self._texts, self._metas):
            if isinstance(where, dict):
                matched = True
                for k, v in where.items():
                    if meta.get(k) != v:
                        matched = False
                        break
                if not matched:
                    continue
            texts_out.append(txt)
            metas_out.append(meta)
        return {"documents": texts_out, "metadatas": metas_out}


class TestBibParser(unittest.TestCase):
    def test_parse_bibtex_handles_macros_nested_braces_accents_and_arxiv(self):
        bib_src = r"""
        % Leading comment line
        @string{nejm = "New England Journal of Medicine"}

        @article{reck2016pembrolizumab,
          author = {Reck, Martin and Rodr{\'i}guez-Abreu, Delvys and Robinson, Andrew G.},
          title = {Pembrolizumab versus {PD-L1} Chemotherapy in {NSCLC} Patients with {\"O}rbit Metastases},
          journal = nejm,
          year = {2016},
          doi = {https://doi.org/10.1056/NEJMoa1606774}
        }

        @misc{vaswani2017attention,
          title = {Attention Is All You Need},
          author = {Vaswani, Ashish and Shazeer, Noam},
          year = {2017},
          eprint = {1706.03762},
          archivePrefix = {arXiv}
        }

        @book{nocedal2006numerical,
          title = {Numerical Optimization},
          author = {Nocedal, Jorge and Wright, Stephen J.},
          publisher = {Springer},
          year = {2006}
        }
        """
        entries = parse_bibtex(bib_src)
        self.assertEqual(len(entries), 3)

        e0 = entries[0]
        self.assertEqual(e0["cite_key"], "reck2016pembrolizumab")
        self.assertEqual(e0["venue"], "New England Journal of Medicine")
        self.assertEqual(e0["doi"], "10.1056/nejmoa1606774")
        self.assertEqual(e0["year"], 2016)
        self.assertIn("Delvys Rodríguez-Abreu", e0["authors"])
        self.assertIn("PD-L1", e0["title"])
        self.assertIn("Örbit", e0["title"])
        self.assertFalse(e0["is_monograph"])

        e1 = entries[1]
        self.assertEqual(e1["cite_key"], "vaswani2017attention")
        self.assertEqual(e1["arxiv_id"], "1706.03762")

        e2 = entries[2]
        self.assertTrue(e2["is_monograph"])

    def test_parse_thebibliography_and_plain_references(self):
        thebib = r"""
        \begin{thebibliography}{9}
        \bibitem[1]{lecun2015} Y. LeCun, Y. Bengio, and G. Hinton (2015). Deep learning. Nature, 521, 436--444. doi:10.1038/nature14539
        \bibitem[2]{he2016} K. He, X. Zhang (2016). "Deep Residual Learning for Image Recognition." CVPR. arXiv:1512.03385
        \end{thebibliography}
        """
        bib_items = parse_thebibliography(thebib)
        self.assertEqual(len(bib_items), 2)
        self.assertEqual(bib_items[0]["cite_key"], "lecun2015")
        self.assertEqual(bib_items[0]["doi"], "10.1038/nature14539")
        self.assertEqual(bib_items[1]["arxiv_id"], "1512.03385")
        self.assertEqual(bib_items[1]["title"], "Deep Residual Learning for Image Recognition")

        plain = (
            "[1] Reck M, et al. (2016). Pembrolizumab versus Chemotherapy for NSCLC. NEJM. doi:10.1056/NEJMoa1606774\n"
            "[2] Vaswani A, Shazeer N (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762\n"
        )
        plain_items = parse_plain_references(plain)
        self.assertEqual(len(plain_items), 2)
        self.assertEqual(plain_items[0]["printed_index"], 1)
        self.assertEqual(plain_items[0]["doi"], "10.1056/nejmoa1606774")
        self.assertEqual(plain_items[1]["printed_index"], 2)
        self.assertEqual(len(parse_any_references(plain)), 2)

    def test_entries_to_bibtex_and_resolve_to_corpus(self):
        mapping = {"Attention Is All You Need": "cite_1"}
        dl_manifest = {
            "arxiv:1706.03762": {
                "key": "arxiv:1706.03762",
                "title": "Attention Is All You Need",
                "authors": ["Ashish Vaswani", "Noam Shazeer"],
                "year": 2017,
                "venue": "NeurIPS",
                "arxiv_id": "1706.03762",
                "path": "/tmp/1706.03762.pdf",
                "canonical_document": "1706.03762.pdf",
            }
        }
        bib_out = entries_to_bibtex(mapping, downloaded_manifest=dl_manifest)
        reparsed = parse_bibtex(bib_out)
        self.assertEqual(len(reparsed), 1)
        self.assertEqual(reparsed[0]["cite_key"], "cite_1")
        self.assertEqual(reparsed[0]["arxiv_id"], "1706.03762")

        fake_coll = _FakeCollection([
            (
                "The Transformer relies entirely on self-attention mechanisms.",
                {"document": "1706.03762.pdf", "citation_source": "Vaswani et al. (2017) - Attention Is All You Need"},
            )
        ])
        bib_two = parse_bibtex(
            bib_out
            + "\n@article{missing2024,\n  title={Unindexed Clinical Cohort Trial},\n  author={Doe, Jane},\n  year={2024},\n  doi={10.1000/missing2024}\n}\n"
        )
        additions, unindexed = resolve_bib_entries_to_corpus(
            bib_two,
            downloaded_manifest=dl_manifest,
            collection=fake_coll,
        )
        self.assertEqual(additions, {"Vaswani et al. (2017) - Attention Is All You Need": "cite_1"})
        self.assertIn("missing2024", unindexed)


class TestManuscriptClaimsExtraction(unittest.TestCase):
    def test_tex_plus_bib_extracts_multi_locus_claims_and_registers_for_fetcher(self):
        tex_content = r"""
        \documentclass{article}
        \title{Clinical and Transformer Benchmarks}
        \begin{document}
        \section{Results}
        \subsection{3.1 Primary Survival Subgroup}
        \begin{equation}
          L(\theta) = \sum_{i=1}^{N} \ell(x_i; \theta)
        \end{equation}
        Pembrolizumab significantly prolonged median progression-free survival to 10.3 months \cite{reck2016}, whereas purely attention-based architectures eliminated recurrence entirely \cite{vaswani2017}.
        A speculative future projection remains unverified \cite{ghost2099}.
        Across 450 randomized patients, median overall survival reached 30.0 months with hazard ratio 0.63 in the experimental arm.
        \end{document}
        """
        bib_content = r"""
        @article{reck2016,
          title = {Pembrolizumab versus Chemotherapy for PD-L1-Positive Non-Small-Cell Lung Cancer},
          author = {Reck, Martin and Robinson, Andrew},
          journal = {NEJM},
          year = {2016},
          doi = {10.1056/NEJMoa1606774}
        }
        @article{vaswani2017,
          title = {Attention Is All You Need},
          author = {Vaswani, Ashish and Shazeer, Noam},
          journal = {NeurIPS},
          year = {2017},
          eprint = {1706.03762},
          archivePrefix = {arXiv}
        }
        """
        with tempfile.TemporaryDirectory() as tmp:
            tex_path = os.path.join(tmp, "study.tex")
            bib_path = os.path.join(tmp, "study.bib")
            extracted_json = os.path.join(tmp, "extracted_citations.json")
            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(tex_content)
            with open(bib_path, "w", encoding="utf-8") as fh:
                fh.write(bib_content)

            claims, bib_entries, uncited = extract_claims_from_manuscript(tex_path, bib_path=bib_path)
            self.assertEqual(len(bib_entries), 2)
            self.assertEqual(len(claims), 3)

            by_cite = {c["cite_text"]: c for c in claims}
            self.assertIn("reck2016", by_cite)
            self.assertIn("vaswani2017", by_cite)
            self.assertIn("ghost2099", by_cite)

            # Subsection "3.1 Survival and Architecture Outcomes" inherits parent "results"
            self.assertEqual(by_cite["reck2016"]["section"], "results")
            self.assertEqual(by_cite["reck2016"]["attribution_mode"], "multi_locus")
            self.assertIn("[THIS CITATION", by_cite["reck2016"]["focal_sentence"])
            self.assertTrue(by_cite["reck2016"]["resolved"])
            self.assertFalse(by_cite["ghost2099"]["resolved"])
            self.assertTrue(any("450 randomized patients" in u["sentence"] for u in uncited))

            with patch.object(config, "EXTRACTED_CITATIONS_PATH", extracted_json):
                count = register_manuscript_references_for_fetcher(tex_path, bib_entries, claims=claims)
            self.assertEqual(count, 2)
            with open(extracted_json, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertIsInstance(payload, dict)
            self.assertEqual(len(payload["references"]), 2)
            self.assertEqual(payload["references"][0]["source_file"], "study.tex")
            self.assertEqual(payload["references"][0]["doi"], "10.1056/nejmoa1606774")

    def test_docx_and_markdown_manuscript_extraction(self):
        docx_bytes = _build_synthetic_docx([
            ("Title", "Biomarker Cohort Study"),
            ("Heading1", "Methods"),
            ("Heading2", "2.1 Patient Stratification"),
            (None, "Tumor PD-L1 expression above 50% predicted durable clinical response to first-line immunotherapy [1]."),
            ("Heading1", "References"),
            (None, "[1] Reck M, et al. (2016). Pembrolizumab versus Chemotherapy for NSCLC. NEJM. doi:10.1056/NEJMoa1606774"),
        ])
        md_text = (
            "# Language Model Scaling\n\n"
            "## Results\n\n"
            "Self-attention layers achieved state-of-the-art translation quality on WMT 2014 English-to-German (Vaswani et al., 2017).\n\n"
            "## References\n\n"
            "Vaswani, A., & Shazeer, N. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            docx_path = os.path.join(tmp, "cohort.docx")
            md_path = os.path.join(tmp, "scaling.md")
            with open(docx_path, "wb") as fh:
                fh.write(docx_bytes)
            with open(md_path, "w", encoding="utf-8") as fh:
                fh.write(md_text)

            d_claims, d_bib, _ = extract_claims_from_manuscript(docx_path)
            self.assertEqual(len(d_bib), 1)
            self.assertEqual(len(d_claims), 1)
            self.assertTrue(d_claims[0]["resolved"])
            self.assertEqual(d_claims[0]["section"], "methods")
            self.assertEqual(d_claims[0]["ref"]["doi"], "10.1056/nejmoa1606774")

            m_claims, m_bib, _ = extract_claims_from_manuscript(md_path)
            self.assertEqual(len(m_bib), 1)
            self.assertEqual(len(m_claims), 1)
            self.assertTrue(m_claims[0]["resolved"])
            self.assertEqual(m_claims[0]["ref"]["arxiv_id"], "1706.03762")


class TestNonDestructiveDraftCitingAndBibVerification(unittest.TestCase):
    def test_read_draft_docx_and_reconstruct_cited_docx_and_tex(self):
        orig_docx = _build_synthetic_docx(
            [
                ("Heading1", "Introduction"),
                (None, "Transformer architectures dispense with recurrence entirely."),
            ],
            extra_entry=("word/styles.xml", b"<w:styles xmlns:w='http://schemas.openxmlformats.org/wordprocessingml/2006/main'/>"),
        )
        extracted_text = read_draft("draft.docx", orig_docx)
        self.assertIn("Transformer architectures dispense with recurrence entirely.", extracted_text)

        with self.assertRaises(DraftInputError):
            read_draft("corrupt.docx", b"not-a-zip")

        cited_docx = reconstruct_cited_docx(
            orig_docx,
            [(
                "Transformer architectures dispense with recurrence entirely.",
                r"Transformer architectures dispense with recurrence entirely \cite{cite_1}.",
            )],
        )
        self.assertIn(r"\cite{cite_1}", read_draft("draft_cited.docx", cited_docx))
        with zipfile.ZipFile(io.BytesIO(cited_docx)) as zf:
            self.assertIn("word/styles.xml", zf.namelist())

        raw_tex = (
            "\\documentclass[11pt]{article}\n"
            "\\newcommand{\\loss}{\\mathcal{L}}\n"
            "\\begin{document}\n"
            "% Author internal note that must survive\n"
            "\\section{Methodology}\n"
            "\\begin{equation}\n  E = mc^2\n\\end{equation}\n"
            "Self-attention models achieve \\emph{superior} translation quality on WMT benchmarks.\n"
            "\\begin{table}[h]\\centering\\begin{tabular}{cc}A & B\\end{tabular}\\end{table}\n"
            "\\end{document}\n"
        )
        plain_for_citer = tex_to_text(raw_tex)
        self.assertIn("Self-attention models achieve superior translation quality on WMT benchmarks.", plain_for_citer)
        reconstructed = reconstruct_cited_tex(
            raw_tex,
            [(
                "Self-attention models achieve superior translation quality on WMT benchmarks.",
                r"Self-attention models achieve superior translation quality on WMT benchmarks \cite{cite_1}.",
            )],
        )
        self.assertIn("\\documentclass[11pt]{article}", reconstructed)
        self.assertIn("% Author internal note that must survive", reconstructed)
        self.assertIn("\\begin{equation}\n  E = mc^2\n\\end{equation}", reconstructed)
        self.assertIn("\\begin{table}[h]", reconstructed)
        self.assertIn("\\emph{superior}", reconstructed)
        self.assertIn(r"\cite{cite_1}.", reconstructed)

    def test_verify_draft_resolves_preexisting_bib_keys_and_marks_unindexed_not_downloaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft_path = os.path.join(tmp, "paper_cited.txt")
            mapping_path = os.path.join(tmp, "paper_citations.json")
            bib_path = os.path.join(tmp, "refs.bib")

            with open(draft_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "The Transformer architecture relies entirely on self-attention mechanisms \\cite{vaswani2017}. "
                    "External multi-center trial enrollment reached 800 subjects \\cite{unindexed2024}. "
                    "An invented reference key appears here \\cite{hallucinated99}.\n"
                )
            with open(mapping_path, "w", encoding="utf-8") as fh:
                json.dump({}, fh)
            with open(bib_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "@article{vaswani2017,\n"
                    "  title = {Attention Is All You Need},\n"
                    "  author = {Vaswani, Ashish and Shazeer, Noam},\n"
                    "  year = {2017},\n"
                    "  eprint = {1706.03762},\n"
                    "  archivePrefix = {arXiv}\n"
                    "}\n"
                    "@article{unindexed2024,\n"
                    "  title = {Multi-Center Oncology Cohort Registry},\n"
                    "  author = {Patel, Priya},\n"
                    "  year = {2024},\n"
                    "  doi = {10.1000/unindexed2024}\n"
                    "}\n"
                )

            dl_manifest = {
                "arxiv:1706.03762": {
                    "key": "arxiv:1706.03762",
                    "title": "Attention Is All You Need",
                    "arxiv_id": "1706.03762",
                    "venue": "NeurIPS",
                    "year": 2017,
                    "path": os.path.join(tmp, "1706.03762.pdf"),
                    "canonical_document": "1706.03762.pdf",
                }
            }
            text_chunk = "The Transformer is the first transduction model relying entirely on self-attention to compute representations."
            meta_chunk = {
                "document": "1706.03762.pdf",
                "citation_source": "Vaswani et al. (2017) - Attention Is All You Need",
                "section": "results",
                "chunk_type": "prose",
                "chunk_index": 0,
            }
            fake_coll = _FakeCollection([(text_chunk, meta_chunk)])
            fake_verdict = {
                "judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "sufficient",
                "supporting_span": "relying entirely on self-attention",
                "reason": "Directly stated in the cited paper.",
                "slots": {
                    "finding": {"assertion": "relies on self-attention", "verdict": "Supports"},
                    "scope": {"assertion": "Transformer architecture", "verdict": "Supports"},
                    "strength": {"assertion": "entirely", "verdict": "Supports"},
                },
                "span_verified": True,
                "rubric_mismatch": False,
                "rubric_violations": [],
                "span_cites_others": False,
            }

            with patch.object(agent8_verifier, "_load_downloaded_manifest", return_value=dl_manifest), \
                 patch.object(agent8_verifier, "hybrid_search", return_value=[{"text": text_chunk, "metadata": meta_chunk, "chunk_index": 0}]), \
                 patch.object(agent8_verifier, "_judge_once", return_value=fake_verdict):
                report = agent8_verifier.verify_draft(
                    draft_path,
                    mapping_path,
                    bib_path=bib_path,
                    search_resources=(fake_coll, None, [text_chunk], [meta_chunk]),
                    resume=False,
                )

            by_key = {r["cite_key"]: r for r in report["results"]}
            self.assertEqual(by_key["vaswani2017"]["outcome"], "judged")
            self.assertEqual(by_key["vaswani2017"]["judgement"], "Supports")
            self.assertEqual(by_key["unindexed2024"]["outcome"], "not_downloaded")
            self.assertEqual(by_key["hallucinated99"]["outcome"], "orphaned")


class TestTwoSpeedStreamingAndOrchestratorFastPath(unittest.TestCase):
    def test_audit_seed_citations_on_tex_manuscript_emits_phase1_triage_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex_path = os.path.join(tmp, "manuscript.tex")
            bib_path = os.path.join(tmp, "manuscript.bib")
            audit_dir = os.path.join(tmp, "audits")
            dl_path = os.path.join(tmp, "downloaded.json")
            paper_pdf = os.path.join(tmp, "1706.03762.pdf")
            with open(paper_pdf, "wb") as fh:
                fh.write(b"%PDF-1.4\n%stub\n")
            with open(tex_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "\\documentclass{article}\n\\begin{document}\n"
                    "\\section{Results}\n"
                    "Self-attention eliminates recurrent sequential bottlenecks on translation tasks \\cite{vaswani2017}.\n"
                    "\\end{document}\n"
                )
            with open(bib_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "@article{vaswani2017,\n"
                    "  title = {Attention Is All You Need},\n"
                    "  author = {Vaswani, Ashish},\n"
                    "  year = {2017},\n"
                    "  eprint = {1706.03762},\n"
                    "  archivePrefix = {arXiv}\n"
                    "}\n"
                )
            with open(dl_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "arxiv:1706.03762": {
                            "key": "arxiv:1706.03762",
                            "title": "Attention Is All You Need",
                            "arxiv_id": "1706.03762",
                            "year": 2017,
                            "venue": "NeurIPS",
                            "path": paper_pdf,
                            "canonical_document": "1706.03762.pdf",
                        }
                    },
                    fh,
                )

            text_chunk = "Self-attention eliminates sequential recurrence bottlenecks across machine translation benchmarks."
            meta_chunk = {
                "document": "1706.03762.pdf",
                "citation_source": "Attention Is All You Need",
                "section": "results",
                "chunk_type": "prose",
                "chunk_index": 0,
            }
            fake_coll = _FakeCollection([(text_chunk, meta_chunk)])
            fake_bib_audit = {
                "checked": 1,
                "summary": {"Verified": 1, "Minor discrepancy": 0, "Major inconsistency": 0, "Not found in catalog": 0, "Retracted": 0},
                "entries": [{"index": 1, "xml_id": "vaswani2017", "status": "Verified", "is_retracted": False, "discrepancies": []}],
            }
            fake_verdict = {
                "judgement": "Supports",
                "confidence": "High",
                "evidence_sufficiency": "sufficient",
                "supporting_span": "Self-attention eliminates sequential recurrence bottlenecks",
                "reason": "Direct match.",
                "slots": {
                    "finding": {"assertion": "eliminates bottlenecks", "verdict": "Supports"},
                    "scope": {"assertion": "translation tasks", "verdict": "Supports"},
                    "strength": {"assertion": "eliminates", "verdict": "Supports"},
                },
                "span_verified": True,
                "rubric_mismatch": False,
                "rubric_violations": [],
                "span_cites_others": False,
            }
            snapshots: list[dict] = []

            with patch.object(seed_audit, "AUDIT_DIR", audit_dir), \
                 patch.object(seed_audit, "DOWNLOADED_JSON_PATH", dl_path), \
                 patch("research_assistant.audit.biblio_check.verify_bibliography_entries", return_value=fake_bib_audit), \
                 patch.object(seed_audit, "contextualize_citation_queries", return_value=["self-attention eliminates sequential recurrence bottlenecks"]), \
                 patch.object(seed_audit, "hybrid_search", return_value=[{"text": text_chunk, "metadata": meta_chunk, "chunk_index": 0}]), \
                 patch.object(seed_audit, "_judge_once", return_value=fake_verdict):
                report = seed_audit.audit_seed_citations(
                    tex_path,
                    search_resources=(fake_coll, None, [text_chunk], [meta_chunk]),
                    force=True,
                    verify_bibliography=True,
                    bib_path=bib_path,
                    on_progress_snapshot=lambda snap: snapshots.append(dict(snap)),
                )

            self.assertGreaterEqual(len(snapshots), 1)
            self.assertEqual(snapshots[0]["phase"], "triage")
            self.assertEqual(snapshots[0]["bibliography_audit"]["summary"]["Verified"], 1)
            self.assertEqual(report["totals"]["Supports"], 1)

    def test_stage_for_action_pairs_companion_bib_and_ingest_seed_fast_paths_pure_audit(self):
        from research_assistant.ui.audit_tab import _stage_for_action
        import orchestrate

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw")
            uploads = [
                (io.BytesIO(b"\\documentclass{article}\\begin{document}Claim \\cite{k1}.\\end{document}"), "draft.tex"),
                (io.BytesIO(b"@article{k1, title={Test Paper}, author={Lee, A.}, year={2022}}"), "refs.bib"),
            ]
            staged, mode = _stage_for_action(uploads, "audit", raw_dir=raw_dir, allow_non_pdf=True)
            self.assertEqual(mode, "audit")
            self.assertEqual(len(staged), 1)
            self.assertTrue(staged[0]["path"].endswith(".tex"))
            self.assertIn("bib_path", staged[0])
            self.assertTrue(os.path.isfile(staged[0]["bib_path"]))

            with patch.object(orchestrate, "ingest_pdfs") as mock_ingest:
                res_fast = orchestrate.ingest_seed({
                    "seed_path": staged[0]["path"],
                    "audit_citations": True,
                    "ask": False,
                })
                self.assertEqual(res_fast, {})
                mock_ingest.assert_not_called()

                orchestrate.ingest_seed({
                    "seed_path": staged[0]["path"],
                    "audit_citations": True,
                    "ask": True,
                })
                mock_ingest.assert_called_once()


if __name__ == "__main__":
    unittest.main()
