"""Batched Contact-Sheet VLM Formula Decoder for Docling Documents.

Crops Docling-detected ``DocItemLabel.FORMULA`` bounding boxes from a PDF via
PyMuPDF, packs up to ``FORMULA_VLM_BATCH_SIZE`` equations onto temporary RGB
contact-sheet PNG strips with printed left-gutter row badges (``EQ_01``..``EQ_NN``),
transcribes them to LaTeX via Marvin's ``llm.chat`` VLM target (e.g. Vertex AI
Gemma 4 26B MaaS), and writes each decoded LaTeX string directly back onto its
original ``DoclingDocument`` ``TextItem.text`` in place so reading order and
prose stitching remain 100% intact.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import json
import os
import re
import tempfile
from typing import Any, Callable

from research_assistant import config
from research_assistant.shared.extract import _BIB_HEAD, is_running_header, normalise_section_kind
from research_assistant.shared.figure_agent import resolve_figure_vlm_target
from research_assistant.shared.log import get_logger
from research_assistant.shared.universal_schema import (
    is_numbered_section_heading,
    is_valid_decoded_formula,
)

logger = get_logger("formula_vlm")

_FENCE_STRIP_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)

FORMULA_STRIP_PROMPT = """You are a precise scientific and mathematical equation transcriber.
The attached image contains {count} numbered display equation row(s) extracted from a research paper.
Each row is labeled in the left blue column with one exact ID from: {ids_csv}.

Transcribe each labeled equation row into clean, single-line LaTeX math.

Rules:
1. Return ONLY a valid JSON object mapping each exact row ID ({ids_csv}) to its LaTeX string (no markdown fences, no commentary).
2. Do NOT wrap values in outer $$...$$, $...$, \\[...\\], or \\(...\\) delimiters.
3. Escape all JSON backslashes properly (for example "\\\\frac{{a}}{{b}}", "\\\\theta", "\\\\nabla").
4. Preserve all subscripts, superscripts, hats/tildes, operators, limits, and trailing punctuation or equation numbers visible in the row. If a row is blank or completely illegible, set its value to "".
"""


@dataclass
class FormulaTarget:
    """Reference to an in-flow Docling formula item and its source PDF coordinates."""

    item: Any
    page_0: int
    bbox: dict[str, Any]
    index: int


@dataclass
class ContactSheetStrip:
    """One temporary composite strip of labeled equation rows ready for a single VLM call."""

    entries: list[tuple[str, FormulaTarget]]
    image: Any  # PIL.Image.Image


def collect_unenriched_formula_targets(doc: Any) -> list[FormulaTarget]:
    """Collect in-flow ``DocItemLabel.FORMULA`` items from *doc* lacking valid LaTeX text.

    Holds direct references to each ``TextItem`` so writing ``target.item.text = latex``
    mutates *doc* in place without altering ``doc.body`` or ``doc.texts`` reading order.
    """
    targets: list[FormulaTarget] = []
    seen_ids: set[int] = set()
    in_bibliography = False

    def _inspect_item(item: Any) -> None:
        nonlocal in_bibliography
        if item is None or id(item) in seen_ids:
            return
        seen_ids.add(id(item))
        lbl = str(getattr(item, "label", "")).lower()

        if "section_header" in lbl or "title" in lbl:
            heading_text = (getattr(item, "text", "") or "").strip()
            if not heading_text or is_running_header(heading_text):
                return
            if _BIB_HEAD.match(heading_text):
                in_bibliography = True
                return
            h_kind = normalise_section_kind(heading_text)
            is_body_or_app = (
                h_kind != "other"
                or is_numbered_section_heading(heading_text)
                or bool(re.match(r"^\s*(?:appendix|supplement|extended\s+data)\b", heading_text, re.I))
            )
            if in_bibliography and is_body_or_app:
                in_bibliography = False
            return

        if "formula" not in lbl or in_bibliography:
            return

        existing = (getattr(item, "text", "") or "").strip()
        if is_valid_decoded_formula(existing):
            return

        prov_list = getattr(item, "prov", None)
        if not prov_list or len(prov_list) == 0:
            return
        prov = prov_list[0]
        b_obj = getattr(prov, "bbox", None)
        if b_obj is None:
            return
        try:
            b_dict = {
                "l": float(b_obj.l),
                "t": float(b_obj.t),
                "r": float(b_obj.r),
                "b": float(b_obj.b),
                "coord_origin": getattr(b_obj, "coord_origin", "BOTTOMLEFT"),
            }
            page_0 = max(0, int(getattr(prov, "page_no", 1)) - 1)
        except (AttributeError, TypeError, ValueError):
            return

        targets.append(
            FormulaTarget(
                item=item,
                page_0=page_0,
                bbox=b_dict,
                index=len(targets),
            )
        )

    if hasattr(doc, "iterate_items"):
        for it, _lvl in doc.iterate_items():
            _inspect_item(it)

    for it in getattr(doc, "texts", []) or []:
        _inspect_item(it)

    return targets


def crop_formula_bitmaps(
    pdf_path: str,
    targets: list[FormulaTarget],
    *,
    base_scale: float = 2.0,
) -> list[tuple[FormulaTarget, Any]]:
    """Render padded RGB equation crops from *pdf_path* using PyMuPDF."""
    if not targets or not pdf_path or not os.path.isfile(pdf_path):
        return []

    import fitz
    from PIL import Image

    cropped: list[tuple[FormulaTarget, Any]] = []
    pdf_doc = fitz.open(pdf_path)
    try:
        num_pages = len(pdf_doc)
        for tgt in targets:
            if not (0 <= tgt.page_0 < num_pages):
                continue
            try:
                page = pdf_doc[tgt.page_0]
                page_w, page_h = float(page.rect.width), float(page.rect.height)
                b = tgt.bbox
                is_bottom_left = "BOTTOMLEFT" in str(b.get("coord_origin", "BOTTOMLEFT")).upper()
                if is_bottom_left:
                    x0, y0 = b["l"], page_h - b["t"]
                    x1, y1 = b["r"], page_h - b["b"]
                else:
                    x0, y0 = b["l"], b["t"]
                    x1, y1 = b["r"], b["b"]

                x0, x1 = min(x0, x1), max(x0, x1)
                y0, y1 = min(y0, y1), max(y0, y1)
                bw, bh = x1 - x0, y1 - y0
                if bw < 4.0 or bh < 3.0:
                    continue

                pad_y = max(6.0, 0.18 * bh)
                pad_x = max(10.0, 0.04 * bw)
                px0 = max(0.0, x0 - pad_x)
                py0 = max(0.0, y0 - pad_y)
                px1 = min(page_w, x1 + pad_x)
                py1 = min(page_h, y1 + pad_y)

                padded_h = max(1.0, py1 - py0)
                padded_w = max(1.0, px1 - px0)
                # Ensure single-line equations render at >= 48px tall so small subscripts remain crisp,
                # while keeping wide equations bounded to <= 1600px wide.
                eff_scale = max(base_scale, min(3.5, 48.0 / padded_h))
                if padded_w * eff_scale > 1600.0:
                    eff_scale = max(1.25, 1600.0 / padded_w)

                rect = fitz.Rect(px0, py0, px1, py1)
                pix = page.get_pixmap(matrix=fitz.Matrix(eff_scale, eff_scale), clip=rect, alpha=False)
                if pix.width < 8 or pix.height < 6:
                    continue
                im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                cropped.append((tgt, im))
            except Exception as exc:
                logger.debug("Formula crop failed on %s page %d: %s", os.path.basename(pdf_path), tgt.page_0 + 1, exc)
    finally:
        pdf_doc.close()

    return cropped


def _load_badge_font():
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=15)
    except TypeError:
        return ImageFont.load_default()


def build_contact_sheet_batches(
    cropped: list[tuple[FormulaTarget, Any]],
    *,
    max_items: int | None = None,
    max_height_px: int | None = None,
) -> list[ContactSheetStrip]:
    """Pack equation crops into labeled RGB contact-sheet strips bounded by count and pixel height."""
    if not cropped:
        return []

    from PIL import Image, ImageDraw

    eff_max_items = max(1, int(max_items or getattr(config, "FORMULA_VLM_BATCH_SIZE", 10)))
    eff_max_height = max(400, int(max_height_px or getattr(config, "FORMULA_VLM_MAX_STRIP_HEIGHT", 1800)))

    gutter_w = 92
    crop_pad_l = 14
    crop_pad_r = 16
    row_pad_y = 12
    divider_h = 2

    groups: list[list[tuple[FormulaTarget, Any]]] = []
    cur_group: list[tuple[FormulaTarget, Any]] = []
    cur_h = 0

    for tgt, im in cropped:
        row_h = max(36, im.height + 2 * row_pad_y)
        added_h = row_h + (divider_h if cur_group else 0)
        if cur_group and (len(cur_group) >= eff_max_items or (cur_h + added_h) > eff_max_height):
            groups.append(cur_group)
            cur_group = [(tgt, im)]
            cur_h = row_h
        else:
            cur_group.append((tgt, im))
            cur_h += added_h
    if cur_group:
        groups.append(cur_group)

    font = _load_badge_font()
    strips: list[ContactSheetStrip] = []

    for grp in groups:
        max_crop_w = max(im.width for _, im in grp)
        canvas_w = gutter_w + crop_pad_l + max_crop_w + crop_pad_r
        row_heights = [max(36, im.height + 2 * row_pad_y) for _, im in grp]
        canvas_h = sum(row_heights) + divider_h * max(0, len(grp) - 1)

        # Pure white equation background with a soft-blue left badge gutter (R != G != B,
        # which also guarantees Vertex Gemma 4 MaaS never sees a pure grayscale PNG).
        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, gutter_w - 1, canvas_h - 1], fill=(232, 240, 254))
        draw.line([(gutter_w - 1, 0), (gutter_w - 1, canvas_h - 1)], fill=(180, 192, 212), width=1)

        entries: list[tuple[str, FormulaTarget]] = []
        y_cursor = 0
        for idx, ((tgt, im), row_h) in enumerate(zip(grp, row_heights), start=1):
            eq_id = f"EQ_{idx:02d}"
            entries.append((eq_id, tgt))

            crop_y = y_cursor + (row_h - im.height) // 2
            canvas.paste(im, (gutter_w + crop_pad_l, crop_y))

            label_y = y_cursor + max(4, (row_h - 16) // 2)
            draw.text((14, label_y), eq_id, fill=(20, 46, 94), font=font)

            y_cursor += row_h
            if idx < len(grp):
                draw.rectangle(
                    [0, y_cursor, canvas_w - 1, y_cursor + divider_h - 1],
                    fill=(185, 192, 204),
                )
                y_cursor += divider_h

        strips.append(ContactSheetStrip(entries=entries, image=canvas))

    return strips


def _repair_latex_json_escapes(raw_json: str) -> str:
    """Escape raw single-backslash LaTeX macros inside JSON strings before ``json.loads``.

    Standard ``json.loads`` silently interprets ``\\frac``, ``\\beta``, ``\\theta``,
    ``\\nabla``, and ``\\right`` as ASCII control escapes (form-feed, backspace, tab,
    newline, carriage return) instead of raising ``JSONDecodeError``.
    """
    out: list[str] = []
    in_str = False
    i = 0
    n = len(raw_json)

    while i < n:
        ch = raw_json[i]
        if not in_str:
            out.append(ch)
            if ch == '"':
                in_str = True
            i += 1
            continue

        if ch == '"':
            out.append(ch)
            in_str = False
            i += 1
            continue

        if ch == "\\":
            if i + 1 >= n:
                out.append("\\\\")
                i += 1
                continue
            nxt = raw_json[i + 1]
            if nxt in ('"', "\\", "/"):
                out.append("\\")
                out.append(nxt)
                i += 2
                continue
            if nxt == "u" and i + 6 <= n and all(c in "0123456789abcdefABCDEF" for c in raw_json[i + 2 : i + 6]):
                out.append(raw_json[i : i + 6])
                i += 6
                continue
            if nxt in ("b", "f", "n", "r", "t"):
                after = raw_json[i + 2] if (i + 2) < n else ""
                # Any \b, \f, \n, \r, \t immediately followed by an ASCII letter is a LaTeX macro
                # (\beta, \frac, \nabla, \nu, \neq, \right, \rho, \theta, \tilde, \times, \text, ...).
                if (after and after.isalpha()) or nxt in ("b", "f"):
                    out.append("\\\\")
                    out.append(nxt)
                    i += 2
                    continue
                out.append("\\")
                out.append(nxt)
                i += 2
                continue
            # Any other single-backslash LaTeX token (\alpha, \sum, \, , \{, \}, \|, etc.)
            out.append("\\\\")
            out.append(nxt)
            i += 2
            continue

        if ord(ch) < 0x20:
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def clean_decoded_latex(raw_latex: str) -> str:
    """Strip outer math fences and collapse whitespace to a clean single-line LaTeX string."""
    s = " ".join((raw_latex or "").strip().split())
    if not s:
        return ""
    if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\[") and s.endswith(r"\]") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith(r"\(") and s.endswith(r"\)") and len(s) > 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) > 2 and "$" not in s[1:-1]:
        s = s[1:-1].strip()
    return " ".join(s.split())


def parse_formula_strip_json(raw_text: str) -> dict[str, str]:
    """Parse ``{"EQ_01": "<latex>", ...}`` from a VLM reply safely preserving LaTeX backslashes."""
    txt = _FENCE_STRIP_RE.sub("", (raw_text or "").strip()).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {}
    candidate = txt[start : end + 1]
    repaired = _repair_latex_json_escapes(candidate)
    parsed = None
    for attempt in (repaired, candidate):
        try:
            obj = json.loads(attempt)
            if isinstance(obj, dict):
                parsed = obj
                break
        except json.JSONDecodeError:
            continue
    if not isinstance(parsed, dict):
        return {}

    result: dict[str, str] = {}
    for k, v in parsed.items():
        key_norm = str(k or "").strip().upper()
        # Normalize minor key formatting variants like "EQ1" or "[EQ_01]" -> "EQ_01"
        m = re.match(r"^\[?\s*EQ[_\-\s]*0*(\d+)\s*\]?$", key_norm)
        if m:
            key_norm = f"EQ_{int(m.group(1)):02d}"
        if isinstance(v, str):
            result[key_norm] = clean_decoded_latex(v)
    return result


def enrich_docling_formulas_vlm(
    doc: Any,
    pdf_path: str,
    *,
    backend: str | None = None,
    model: str | None = None,
    max_items_per_strip: int | None = None,
    max_strip_height_px: int | None = None,
    max_workers: int | None = None,
    vlm_call_fn: Callable[[str, str, str, str], str] | None = None,
) -> tuple[int, bool]:
    """Decode unenriched ``DocItemLabel.FORMULA`` items in *doc* via batched VLM contact sheets.

    Mutates ``item.text`` in place on *doc* so reading-order iteration and prose stitching
    place every decoded equation at its exact document slot.

    Returns:
        ``(enriched_count, all_strips_completed)`` where ``all_strips_completed`` is ``False``
        only if a VLM transport/rate-limit exception prevented one or more strips from
        completing (so callers avoid marking the Docling cache permanently formula-enriched
        after a transient network failure).
    """
    targets = collect_unenriched_formula_targets(doc)
    if not targets:
        return 0, True

    cropped = crop_formula_bitmaps(pdf_path, targets)
    if not cropped:
        return 0, True

    strips = build_contact_sheet_batches(
        cropped,
        max_items=max_items_per_strip,
        max_height_px=max_strip_height_px,
    )
    if not strips:
        return 0, True

    eff_backend, eff_model = resolve_figure_vlm_target(backend=backend, model=model)
    concurrency = max(
        1,
        int(max_workers if max_workers is not None else getattr(config, "FORMULA_VLM_CONCURRENCY", 2)),
    )

    def _run_strip(strip_idx: int, strip: ContactSheetStrip) -> tuple[dict[str, str], bool]:
        ids = [eq_id for eq_id, _ in strip.entries]
        prompt = FORMULA_STRIP_PROMPT.format(
            count=len(ids),
            ids_csv=", ".join(ids),
        )
        tmp_png = None
        try:
            with tempfile.NamedTemporaryFile(prefix=f"marvin_eq_strip_{strip_idx}_", suffix=".png", delete=False) as tf:
                tmp_png = tf.name
            strip.image.save(tmp_png, format="PNG")

            if vlm_call_fn is not None:
                raw_reply = str(vlm_call_fn(prompt, tmp_png, eff_backend, eff_model) or "")
            else:
                from research_assistant.shared.llm import chat

                resp = chat(
                    messages=[{"role": "user", "content": prompt}],
                    images=[tmp_png],
                    model=eff_model,
                    backend=eff_backend,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                raw_reply = resp.content or ""
            return parse_formula_strip_json(raw_reply), True
        except Exception as exc:
            logger.warning(
                "Batched VLM formula strip %d/%d (%d eqs) failed for %s: %s",
                strip_idx + 1,
                len(strips),
                len(strip.entries),
                os.path.basename(pdf_path),
                exc,
            )
            return {}, False
        finally:
            if tmp_png and os.path.exists(tmp_png):
                try:
                    os.remove(tmp_png)
                except OSError:
                    pass

    workers = min(concurrency, len(strips))
    if workers <= 1:
        strip_results = [_run_strip(idx, st) for idx, st in enumerate(strips)]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_strip, idx, st) for idx, st in enumerate(strips)]
            strip_results = [fut.result() for fut in futures]

    enriched = 0
    all_completed = True
    for strip, (mapping, ok) in zip(strips, strip_results):
        if not ok:
            all_completed = False
        for eq_id, tgt in strip.entries:
            cand = mapping.get(eq_id, "")
            if is_valid_decoded_formula(cand):
                tgt.item.text = cand
                enriched += 1

    logger.info(
        "Formula VLM enriched %d/%d equation(s) across %d strip(s) for %s via %s:%s",
        enriched,
        len(targets),
        len(strips),
        os.path.basename(pdf_path),
        eff_backend,
        eff_model,
    )
    return enriched, all_completed
