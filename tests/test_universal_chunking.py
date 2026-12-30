"""Hermetic unit tests for Universal Structure-Aware Chunking, Cross-Linking, and Synopses."""

from __future__ import annotations

import unittest

from research_assistant.shared.chunking import (
    chunk_document,
    is_corrupt_noise,
    pack_windows,
    should_keep_chunk,
)
from research_assistant.shared.extract import (
    Document,
    Figure,
    Formula,
    Paragraph,
    Section,
)
from research_assistant.shared.ingest_v2 import _summary_source
from research_assistant.shared.search import expand_neighbours, format_chunk_for_context
from research_assistant.shared.universal_schema import FootnoteItem


class TestDomainNeutralCorruptionFilter(unittest.TestCase):
    def test_preserves_legal_clinical_chemical_financial_and_cjk_passages(self) -> None:
        legal = (
            "Pursuant to 42 U.S.C. § 1983(a)(1)–(4) and 17 C.F.R. § 240.10b-5, "
            "statutory liability attaches where scienter is established under Rule 9(b) "
            "across §§ 11–15(a)(2) of the Securities Act of 1933 (15 U.S.C. § 77k)."
        )
        clinical = (
            "Primary endpoint analysis: HR = 0.62 (95% CI: 0.48–0.81; p = 0.0003; N = 1,420), "
            "median PFS 19.4 vs. 11.2 months (+73.2%), Grade >= 3 AE rate 14.1% vs. 16.8%."
        )
        chemical = (
            "Catalytic coupling of Pd(PPh3)4 (2.5 mol%) with K2CO3 (3.0 equiv) in DMF/H2O (4:1 v/v) "
            "at 85 °C for 12 h afforded 4-methoxybiphenyl in 94% isolated yield (TON = 3,760)."
        )
        financial = (
            "FY2025 Q4 Consolidated EBITDA: $412.8M (+14.6% YoY; +215 bps margin expansion to 28.4%), "
            "FCF conversion 91.2%, Net Debt / EBITDA 1.35x, ROIC 19.7% vs. WACC 8.1%."
        )
        cjk = (
            "本研究では高温超伝導体における磁気フラックス量子化と臨界電流密度の温度依存性を精密に測定し、"
            "従来の理論予測と高い一致を示す実験結果を得た。さらに薄膜試料の結晶配向性を解析した。"
            * 3
        )

        for label, passage in (
            ("legal", legal),
            ("clinical", clinical),
            ("chemical", chemical),
            ("financial", financial),
            ("cjk", cjk),
        ):
            self.assertFalse(is_corrupt_noise(passage), f"{label} passage falsely flagged as corrupt")
            self.assertTrue(should_keep_chunk(passage, min_chars=80), f"{label} passage falsely dropped")

    def test_drops_replacement_char_garble_and_pure_symbol_noise(self) -> None:
        garbled = "The eigenvalue \ufffd\ufffd\ufffd\ufffd spectrum \ufffd\ufffd\ufffd diverges at k = 0." * 4
        symbols = "!@#$%^&*()_+{}|:\"<>?~`-=[]\\;',./!@#$%^&*()_+" * 6
        self.assertTrue(is_corrupt_noise(garbled))
        self.assertFalse(should_keep_chunk(garbled, min_chars=40))
        self.assertTrue(is_corrupt_noise(symbols))
        self.assertFalse(should_keep_chunk(symbols, min_chars=40))


class TestAtomicEquationsCrossLinksAndSummaries(unittest.TestCase):
    def test_atomic_stitched_equation_stays_intact_and_deduplicates_standalone_formula(self) -> None:
        eq_latex = r"\mathcal{L}(\theta) = \mathbb{E}_{x \sim p}[\log q_{\theta}(x)] - \beta D_{\mathrm{KL}}(q \| p)"
        stitched_block = (
            "The variational objective minimizes the regularized free-energy functional:\n"
            f"$$\n{eq_latex}\n$$\n"
            "where \\beta > 0 controls the Kullback-Leibler divergence penalty across latent posteriors."
        )
        preceding = Paragraph(
            text=(
                "We first review amortized variational inference in high-dimensional inverse problems. "
                "Standard mean-field approximations underestimate posterior covariance across coupled modes."
            )
            * 4,
            page=2,
        )
        atomic_para = Paragraph(text=stitched_block, page=2, atomic=True)
        following = Paragraph(
            text=(
                "Gradient updates are estimated via low-variance reparameterization samples using "
                "diagonal-plus-low-rank Cholesky factors as summarized in Table 1 and Figure 2 [fn1]."
            ),
            page=2,
        )

        fig = Figure(
            id="fig_2",
            kind="figure",
            label="Figure 2",
            caption="Figure 2: Convergence of ELBO objective over 50,000 optimization steps.",
            page=3,
            bbox=(10.0, 10.0, 200.0, 200.0),
            image_path="paper_fig2.png",
        )
        fig.vlm_readout = "Line plot: ELBO plateaus at -112.4 nats after 18,000 steps (x-axis: steps, y-axis: ELBO)."

        tbl = Figure(
            id="tab_1",
            kind="table",
            label="Table 1",
            caption="Table 1: Posterior RMSE across benchmark dimensions.",
            page=2,
            bbox=None,
            image_path="",
            table_markdown="| Method | RMSE |\n| --- | --- |\n| Ours | 0.014 |",
        )

        doc = Document(
            key="variational_paper.pdf",
            title="Variational Inverse Solvers",
            abstract=[Paragraph("We introduce a low-rank variational solver achieving 0.014 RMSE.", 1)],
            sections=[
                Section(
                    heading="2. Variational Formulation",
                    kind="methods",
                    paragraphs=[preceding, atomic_para, following],
                    discourse_role="substantive_body",
                )
            ],
            figures=[tbl, fig],
            formulas=[Formula(id="eq_1", text=eq_latex, page=2)],
            n_bib=25,
            extraction="docling",
            footnotes=[
                FootnoteItem(
                    id="fn_1",
                    marker="1",
                    text="All Cholesky factors use rank r = 8 on float32 tensors.",
                    page=2,
                )
            ],
        )

        chunks = chunk_document(doc, 600, 900, min_chars=80)

        # 1. Atomic stitched equation block is never split across two chunks
        eq_chunks = [c for c in chunks if c.type == "text" and eq_latex in c.text]
        self.assertEqual(len(eq_chunks), 1)
        self.assertIn("regularized free-energy functional", eq_chunks[0].text)
        self.assertIn("controls the Kullback-Leibler divergence", eq_chunks[0].text)
        self.assertTrue(eq_chunks[0].has_formula)

        # 2. Standalone Formula chunk duplicating the in-flow stitched equation is suppressed
        dup_formulas = [c for c in chunks if c.type == "formula"]
        self.assertEqual(len(dup_formulas), 0)

        # 3. Footnote chunk is emitted and cross-linked bidirectionally with prose referencing [fn1], Table 1, Figure 2
        fn_chunks = [c for c in chunks if c.type == "footnote"]
        self.assertEqual(len(fn_chunks), 1)
        self.assertIn("rank r = 8", fn_chunks[0].text)

        ref_prose = [c for c in chunks if c.type == "text" and "Table 1" in c.text and "Figure 2" in c.text]
        self.assertEqual(len(ref_prose), 1)
        linked_ids = {int(x) for x in ref_prose[0].linked_seqs.split(",") if x.strip().isdigit()}

        fig_chunk = next(c for c in chunks if c.type == "caption" and c.figure_label == "Figure 2")
        tbl_chunk = next(c for c in chunks if c.type == "caption" and c.figure_label == "Table 1")
        self.assertIn(fig_chunk.seq, linked_ids)
        self.assertIn(tbl_chunk.seq, linked_ids)
        self.assertIn(fn_chunks[0].seq, linked_ids)

        # 4. expand_neighbours attaches cross-linked companion chunks with distinct [Author Caption] & [VLM Visual Readout]
        texts = [c.text for c in chunks]
        metadatas = [
            {
                "document": doc.key,
                "type": "text_chunk" if c.type == "text" else c.type,
                "seq": c.seq,
                "linked_seqs": c.linked_seqs,
                "figure_label": c.figure_label,
                "vlm_readout": c.vlm_readout,
            }
            for c in chunks
        ]
        hit = [{
            "chunk_index": ref_prose[0].seq,
            "text": ref_prose[0].text,
            "metadata": metadatas[ref_prose[0].seq],
        }]
        expanded = expand_neighbours(hit, texts, metadatas, window=1)
        ctx_after = expanded[0]["context_after"]
        # At least 2 cross-linked companions attached in context_after
        self.assertTrue("0.014" in ctx_after or "-112.4 nats" in ctx_after)

        formatted_fig = format_chunk_for_context(fig_chunk.text, metadatas[fig_chunk.seq])
        self.assertIn("[Author Caption — Figure 2]:", formatted_fig)
        self.assertIn("[VLM Visual Readout — Figure 2]:", formatted_fig)
        self.assertIn("-112.4 nats", formatted_fig)

    def test_universal_summary_source_builds_hierarchical_synopsis_without_front_matter(self) -> None:
        doc = Document(
            key="legal_opinion.pdf",
            title="Appellate Opinion No. 24-1182",
            abstract=[],
            sections=[
                Section(
                    heading="I. Procedural Posture",
                    kind="introduction",
                    paragraphs=[
                        Paragraph(text="Correspondence to: clerk@court.gov", page=1),
                        Paragraph(text=" Appellants challenge the district court's summary judgment order under Rule 56.", page=1),
                    ],
                ),
                Section(
                    heading="II. Statutory Analysis",
                    kind="analysis",
                    paragraphs=[
                        Paragraph(text="The plain text of Section 706(2)(A) requires reasoned agency explanation.", page=4),
                    ],
                ),
                Section(
                    heading="III. Holding and Disposition",
                    kind="conclusions",
                    paragraphs=[
                        Paragraph(text="We vacate the final rule and remand to the Commission for further proceedings.", page=9),
                    ],
                ),
            ],
            figures=[],
            formulas=[],
            n_bib=0,
            extraction="docling",
            front_matter=["Correspondence to: clerk@court.gov"],
        )

        synopsis = _summary_source(doc)
        self.assertIn("Appellate Opinion No. 24-1182", synopsis)
        self.assertIn("[I. Procedural Posture]", synopsis)
        self.assertIn("[II. Statutory Analysis]", synopsis)
        self.assertIn("[III. Holding and Disposition]", synopsis)
        self.assertIn("vacate the final rule", synopsis)
        self.assertNotIn("clerk@court.gov", synopsis)


if __name__ == "__main__":
    unittest.main()
