"""Domain-agnostic structural schema, discourse roles, and front-matter/math helpers.

Provides discipline-neutral abstractions so documents from STEM, medicine, law,
humanities, finance, policy, and scanned archives map to universal structural
roles without assuming IMRaD headings or an explicit 'Abstract' section.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any


class DiscourseRole(str, Enum):
    """Universal structural role of a document region across any discipline."""

    FRONT_METADATA = "front_metadata"
    EXECUTIVE_OVERVIEW = "executive_overview"
    FRAMING = "framing"
    SUBSTANTIVE_BODY = "substantive_body"
    SYNTHESIS = "synthesis"
    FOOTNOTE = "footnote"
    ARTIFACT = "artifact"
    REFERENCE_LIST = "reference_list"


PRIMARY_EVIDENCE_ROLES: frozenset[str] = frozenset({
    DiscourseRole.SUBSTANTIVE_BODY.value,
    DiscourseRole.SYNTHESIS.value,
    DiscourseRole.ARTIFACT.value,
    DiscourseRole.FOOTNOTE.value,
})

FRAMING_ROLES: frozenset[str] = frozenset({
    DiscourseRole.EXECUTIVE_OVERVIEW.value,
    DiscourseRole.FRAMING.value,
})


@dataclass
class FootnoteItem:
    """Preserved footnote or archival/legal endnote anchored to a source page."""

    id: str
    marker: str
    text: str
    page: int
    anchor_seq: int | None = None


@dataclass
class FigurePanelReadout:
    """Structured readout for an individual sub-panel or zoomed inset."""

    panel_id: str
    bbox_norm: tuple[float, float, float, float] | None
    description: str


@dataclass
class FigureVisualAnalysis:
    """Structured output of the Agentic Multi-Panel VLM Figure Extractor."""

    summary: str
    figure_type: str = "unknown"
    axes_and_units: list[str] = field(default_factory=list)
    key_findings: list[str] = field(default_factory=list)
    panels: list[FigurePanelReadout] = field(default_factory=list)
    zoomed: bool = False
    model: str = ""

    def format_readout(self) -> str:
        """Render a deterministic, human- and judge-readable visual readout block."""
        parts: list[str] = []
        if self.figure_type and self.figure_type != "unknown":
            parts.append(f"Type: {self.figure_type}.")
        if self.summary:
            parts.append(self.summary.strip())
        if self.axes_and_units:
            axes_joined = "; ".join(a.strip() for a in self.axes_and_units if a.strip())
            if axes_joined:
                parts.append(f"Axes/Units: {axes_joined}.")
        if self.key_findings:
            findings_joined = " ".join(f.strip() for f in self.key_findings if f.strip())
            if findings_joined:
                parts.append(f"Findings: {findings_joined}")
        for panel in self.panels:
            if panel.description.strip():
                lbl = panel.panel_id.strip() or "panel"
                parts.append(f"[{lbl}] {panel.description.strip()}")
        return " ".join(parts).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "figure_type": self.figure_type,
            "axes_and_units": list(self.axes_and_units),
            "key_findings": list(self.key_findings),
            "panels": [
                {
                    "panel_id": p.panel_id,
                    "bbox_norm": list(p.bbox_norm) if p.bbox_norm else None,
                    "description": p.description,
                }
                for p in self.panels
            ],
            "zoomed": self.zoomed,
            "model": self.model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FigureVisualAnalysis:
        panels_raw = data.get("panels") or []
        panels: list[FigurePanelReadout] = []
        for p in panels_raw:
            if not isinstance(p, dict):
                continue
            bb = p.get("bbox_norm")
            bbox_t = (
                (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
                if isinstance(bb, (list, tuple)) and len(bb) == 4
                else None
            )
            panels.append(
                FigurePanelReadout(
                    panel_id=str(p.get("panel_id") or ""),
                    bbox_norm=bbox_t,
                    description=str(p.get("description") or ""),
                )
            )
        return cls(
            summary=str(data.get("summary") or ""),
            figure_type=str(data.get("figure_type") or "unknown"),
            axes_and_units=[str(x) for x in (data.get("axes_and_units") or []) if x],
            key_findings=[str(x) for x in (data.get("key_findings") or []) if x],
            panels=panels,
            zoomed=bool(data.get("zoomed", False)),
            model=str(data.get("model") or ""),
        )


# ─── Heading Numbering & Discourse Inference ─────────────────────────────────

_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"(?:section|sec\.?|article|art\.?|chapter|chap\.?|part|clause)\s+[0-9IVXLCDMivxlcdmA-Za-z]+"
    r"|§+\s*[0-9A-Za-z.\-]+"
    r"|[0-9]+(?:\.[0-9]+)*\.?\s+\S"
    r"|[IVXLCDM]{1,6}\.\s+\S"
    r"|[A-Z]\.\s+[A-Z]"
    r")",
    re.IGNORECASE,
)

_INLINE_ABSTRACT_PREFIX_RE = re.compile(
    r"^\s*(?:abstract|summary|executive\s+summary|synopsis|syllabus)\s*(?:[—–\-:.]|\s{2,})\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)

_KEYWORDS_LINE_RE = re.compile(
    r"^\s*(?:keywords?|index\s+terms?|key\s+words?|pacs(?:\s+numbers?)?|jel\s+classification|subject\s+terms?)\s*[—–\-:.]",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_DATED_OR_RECEIVED_RE = re.compile(
    r"^\s*\(?\s*(?:dated|received|accepted|published|submitted|revised|communicated\s+by|correspondence(?:\s+to)?)\b",
    re.IGNORECASE,
)
_AFFILIATION_CUE_RE = re.compile(
    r"\b(?:university|universit[aäéè]|institute|institut|laboratory|laboratories|department|dept\.|"
    r"school\s+of|faculty\s+of|college|hospital|ministry\s+of|academy\s+of|center\s+for|centre\s+for|"
    r"inc\.|corp\.|llc|ltd\.|gmbh)\b",
    re.IGNORECASE,
)
_NARRATIVE_PROSE_RE = re.compile(
    r"\b(?:we|our|this\s+(?:study|paper|work|report|trial|article)|demonstrate[ds]?|show(?:s|ed|n)?|"
    r"find(?:s|ings)?|evaluate[ds]?|measure[ds]?|analy[sz]e[ds]?|investigate[ds]?|observe[ds]?|"
    r"patients?|reduction|rates?|significant(?:ly)?|however|moreover|therefore)\b",
    re.IGNORECASE,
)
_AUTHOR_SUPERSCRIPT_RE = re.compile(
    r"(?:[A-Z][A-Za-z.\-]+\s+[A-Z][A-Za-z.\-]+(?:\s*,?\s*[0-9∗*+†‡§]+)+"
    r"|(?:^|\s)(?:[1-9]|[∗*+†‡§]{1,3})\s+[A-Z][A-Za-z]+\s+(?:University|Institute|Laboratory|Division|Department|Center|Centre|School))",
)


def is_numbered_section_heading(heading: str) -> bool:
    return bool(_NUMBERED_HEADING_RE.match((heading or "").strip()))


def split_inline_abstract_prefix(text: str) -> str | None:
    """If *text* begins with an inline 'Abstract — ...' or 'Executive Summary: ...' prefix,
    return the stripped abstract body; otherwise return None."""
    if not text:
        return None
    m = _INLINE_ABSTRACT_PREFIX_RE.match(text.strip())
    if not m:
        return None
    body = m.group(1).strip()
    return body if len(body) >= 40 else None


def is_front_matter_metadata_text(text: str) -> bool:
    """True when a Page-1 block is author/affiliation/email/date/keywords front-matter chrome."""
    s = (text or "").strip()
    if not s:
        return True
    if len(s) <= 3 and s.isdigit():
        return True
    if _KEYWORDS_LINE_RE.match(s):
        return True
    if _DATED_OR_RECEIVED_RE.match(s) and len(s) < 320:
        return True
    if _EMAIL_RE.search(s) and len(s) < 400:
        return True
    if len(s) < 360 and _AFFILIATION_CUE_RE.search(s) and not _NARRATIVE_PROSE_RE.search(s):
        # Distinguish a short institutional affiliation line from a prose sentence
        # that merely mentions a hospital or university study in passing.
        period_sentences = [p for p in re.split(r"\.\s+[A-Z]", s) if p.strip()]
        if len(period_sentences) <= 2 and (
            re.match(
                r"^\s*(?:[0-9∗*+†‡§a-d]{1,3}\b|[∗*+†‡§]{1,3}\s+|(?:department|dept\.|school|faculty|division|laboratory|laboratories|institute|center|centre|university|hospital)\b)",
                s,
                re.IGNORECASE,
            )
            or ("," in s and not s.endswith("."))
        ):
            return True
    if len(s) < 260 and _AUTHOR_SUPERSCRIPT_RE.search(s) and "." not in s.rstrip("."):
        return True
    return False


def infer_discourse_role(
    heading: str,
    section_kind: str,
    section_index: int = 0,
    total_sections: int = 1,
) -> str:
    """Map (heading, section_kind, document position) to a universal DiscourseRole value."""
    kind = (section_kind or "").strip().lower()
    if kind == "abstract":
        return DiscourseRole.EXECUTIVE_OVERVIEW.value
    if kind in ("introduction", "background", "related_work"):
        return DiscourseRole.FRAMING.value
    if kind in ("methods", "results", "appendix"):
        return DiscourseRole.SUBSTANTIVE_BODY.value
    if kind in ("discussion", "conclusion", "conclusions"):
        return DiscourseRole.SYNTHESIS.value
    if kind == "acknowledgements":
        return DiscourseRole.FRONT_METADATA.value
    if kind == "caption":
        return DiscourseRole.ARTIFACT.value
    if kind == "footnote":
        return DiscourseRole.FOOTNOTE.value

    h_low = (heading or "").strip().lower()
    if re.search(r"\b(statement\s+of\s+facts|recitals?|overview|motivation|context)\b", h_low):
        return DiscourseRole.FRAMING.value
    if re.search(r"\b(holding|recommendations?|implications?|takeaways?|closing)\b", h_low):
        return DiscourseRole.SYNTHESIS.value

    # Any numbered section or body section after framing defaults to substantive_body
    # across all disciplines (physics custom headings, legal clauses, humanities chapters, essays).
    if is_numbered_section_heading(heading) or section_index >= 0 or total_sections >= 1:
        return DiscourseRole.SUBSTANTIVE_BODY.value
    return DiscourseRole.SUBSTANTIVE_BODY.value


# ─── Deterministic Math / Symbol Glyph Repair Fallback ───────────────────────

# Computer Modern (CMEX10 / CMSY10) and legacy PDF math ligature repairs used
# only when vision-to-LaTeX returns empty or fails validation.
_PUA_SYMBOL_MAP = str.maketrans({
    "\uf0b1": "±",
    "\uf0b4": "×",
    "\uf0b8": "÷",
    "\uf0a3": "≤",
    "\uf0b3": "≥",
    "\uf0b9": "≠",
    "\uf0a5": "∞",
    "\uf0ae": "→",
    "\uf0ac": "←",
    "\uf0ab": "↔",
    "\uf0d1": "∇",
    "\uf0b6": "∂",
    "\uf0e5": "∑",
    "\uf0f2": "∫",
    "\uf0d6": "√",
    "\uf0bb": "≈",
    "\uf0b5": "∝",
    "\uf044": "Δ",
    "\uf057": "Ω",
    "\uf061": "α",
    "\uf062": "β",
    "\uf067": "γ",
    "\uf064": "δ",
    "\uf065": "ε",
    "\uf06c": "λ",
    "\uf06d": "μ",
    "\uf070": "π",
    "\uf073": "σ",
    "\uf074": "τ",
    "\uf077": "ω",
})

_PDF_MATH_HEADER_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\r\n|\r"), " "),
    # Common CMEX10 summation/product glyph leaks in raw PDF text ('X' / 'Y' flanked by bounds)
    (re.compile(r"(?<=\s)X(?=\s+[A-Za-z0-9]+\s*[=≤<])"), "∑"),
    (re.compile(r"(?<=\s)Y(?=\s+[A-Za-z0-9]+\s*[=≤<])"), "∏"),
    (re.compile(r"\ufffd"), ""),
)

_EQUATION_LEAD_IN_RE = re.compile(
    r"(?:[:=]|(?:\b(?:given\s+by|reads|defined\s+as|written\s+as|expressed\s+as|follows|satisfies|obeys|equals))\s*)$",
    re.IGNORECASE,
)
_EQUATION_CONTINUATION_RE = re.compile(
    r"^\s*(?:where|with|here|in\s+which|for\s+which|and\s+[A-Za-z\\]|such\s+that|[a-z])\b"
)


def normalize_pdf_math_glyphs(raw_formula: str) -> str:
    """Clean raw PDF formula text (e.g., Docling ``item.orig``) into readable single-line math."""
    s = (raw_formula or "").translate(_PUA_SYMBOL_MAP).strip()
    if not s:
        return ""
    for pat, repl in _PDF_MATH_HEADER_SUBS:
        s = pat.sub(repl, s)
    s = " ".join(s.split())
    return s


def is_valid_decoded_formula(text: str) -> bool:
    """Sanity gate for VLM/CodeFormulaV2 LaTeX output (rejects empty strings or runaway repetition)."""
    s = (text or "").strip()
    if not s or len(s) < 2:
        return False
    if "formula-not-decoded" in s.lower():
        return False
    # Guard against degenerate VLM token-repetition loops (e.g. '\quad \quad \quad ...')
    if len(s) > 160:
        tokens = s.split()
        if len(tokens) >= 20 and len(set(tokens)) <= max(3, len(tokens) // 10):
            return False
    return True


def should_stitch_formula_with_prev(prev_text: str) -> bool:
    s = (prev_text or "").rstrip()
    if not s:
        return False
    if _EQUATION_LEAD_IN_RE.search(s):
        return True
    return s[-1] not in ".!?"


def should_stitch_formula_with_next(next_text: str) -> bool:
    s = (next_text or "").lstrip()
    if not s:
        return False
    return bool(_EQUATION_CONTINUATION_RE.match(s))
