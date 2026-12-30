"""Agentic Multi-Panel VLM Figure Extractor.

Two-pass visual analysis agent for scientific and technical figures:
  - Pass 1 inspects the full figure crop alongside its verbatim author caption and
    referring body sentences, producing structured axes/units/findings and deciding
    whether embedded sub-panels or dense insets require high-resolution zooming.
  - Pass 2 (bounded to 1 zoom hop, up to 6 sub-panels) crops each flagged sub-panel
    (via VLM normalized bounding boxes or whitespace-gutter detection) and extracts
    fine-grained panel readouts.

Results are cached by image SHA-256 under ``<DATA_DIR>/figure_vlm_cache/`` so bulk
cloud bootstrap runs (e.g. Gemini Flash-Lite) and steady-state local Ollama VLM
uploads share one deterministic cache and interface.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from typing import Any

from research_assistant import config
from research_assistant.shared.atomic import atomic_write, atomic_write_json
from research_assistant.shared.log import get_logger
from research_assistant.shared.universal_schema import (
    FigurePanelReadout,
    FigureVisualAnalysis,
)

logger = get_logger("figure_agent")

FIGURE_CACHE_VERSION = 1
MAX_ZOOM_PANELS = 6
_INFLIGHT_LOCKS_GUARD = threading.Lock()
_INFLIGHT_SHA_LOCKS: dict[str, threading.Lock] = {}


def _sha_lock(sha: str) -> threading.Lock:
    with _INFLIGHT_LOCKS_GUARD:
        lock = _INFLIGHT_SHA_LOCKS.get(sha)
        if lock is None:
            if len(_INFLIGHT_SHA_LOCKS) > 2048:
                _INFLIGHT_SHA_LOCKS.clear()
            lock = threading.Lock()
            _INFLIGHT_SHA_LOCKS[sha] = lock
        return lock

PASS1_PROMPT = """You are a precise scientific and technical figure reader.
Examine the attached figure image using the author's caption and citing manuscript sentences as context.

Author Caption:
{caption}

Referring Body Sentences:
{refs}

Return ONLY a valid JSON object (no markdown fences, no commentary) with exact keys:
{{
  "figure_type": "line_plot | bar_chart | scatter_plot | heatmap | schematic | micrograph | flowchart | multi_panel | other",
  "summary": "1-2 sentence objective summary of what the figure shows.",
  "axes_and_units": ["axis or variable with units, e.g. x-axis: Gate voltage V_g (V)"],
  "key_findings": ["Concrete observable quantitative values, thresholds, curve orderings, or structural relationships visible in the figure."],
  "panels": [
    {{"panel_id": "a", "description": "Readout of panel (a) if clearly legible at full scale."}}
  ],
  "is_sufficient": true,
  "subpanels_to_zoom": [
    {{"panel_id": "b", "bbox_norm": [0.0, 0.5, 0.5, 1.0], "reason": "Dense inset or small axis ticks require zoom"}}
  ]
}}

Rules:
1. Do NOT invent numbers that are illegible. If a multi-panel figure or inset has unreadably small text/axes, set "is_sufficient": false and list up to 6 normalized bounding boxes [ymin, xmin, ymax, xmax] in [0.0, 1.0] under "subpanels_to_zoom".
2. If all panels and key numbers are clearly legible in this image, set "is_sufficient": true and "subpanels_to_zoom": [].
"""

PASS2_PANEL_PROMPT = """You are reading zoomed sub-panel [{panel_id}] of a technical figure.
Full Figure Caption: {caption}
Zoom Reason: {reason}

Return ONLY a valid JSON object (no markdown fences) with exact keys:
{{
  "panel_id": "{panel_id}",
  "axes_and_units": ["visible axes and units in this zoomed panel"],
  "description": "Exact quantitative readout of curves, labels, legends, peaks, thresholds, or diagram components visible in sub-panel [{panel_id}]."
}}
"""

_FENCE_STRIP_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_MULTIPANEL_CAPTION_RE = re.compile(r"(?:\([a-cf]\)|\b[a-c]\)\s+[A-Z])")


def figure_cache_dir() -> str:
    return os.path.join(config.DATA_DIR, "figure_vlm_cache")


def compute_image_sha256(image_path: str) -> str:
    h = hashlib.sha256()
    with open(image_path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def cache_path_for_sha(sha256_hex: str, cache_dir: str | None = None) -> str:
    cdir = cache_dir or figure_cache_dir()
    return os.path.join(cdir, f"{sha256_hex}_v{FIGURE_CACHE_VERSION}.json")


def load_cached_figure_analysis(
    image_path: str | None = None,
    *,
    image_sha256: str | None = None,
    cache_dir: str | None = None,
) -> FigureVisualAnalysis | None:
    sha = image_sha256
    if not sha:
        if not image_path or not os.path.isfile(image_path):
            return None
        try:
            sha = compute_image_sha256(image_path)
        except OSError:
            return None
    cpath = cache_path_for_sha(sha, cache_dir=cache_dir)
    if not os.path.isfile(cpath):
        return None
    try:
        with open(cpath, encoding="utf-8") as fh:
            payload = json.load(fh)
        return FigureVisualAnalysis.from_dict(payload)
    except Exception as exc:
        logger.debug("Corrupt figure VLM cache %s (%s)", cpath, exc)
        return None


def save_cached_figure_analysis(
    sha256_hex: str,
    analysis: FigureVisualAnalysis,
    cache_dir: str | None = None,
) -> str:
    cdir = cache_dir or figure_cache_dir()
    os.makedirs(cdir, exist_ok=True)
    cpath = cache_path_for_sha(sha256_hex, cache_dir=cdir)
    atomic_write_json(cpath, analysis.to_dict())
    return cpath


def resolve_figure_vlm_target(
    backend: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Return ``(llm_backend, model_name)`` for figure VLM calls."""
    raw_backend = (
        backend
        or getattr(config, "FIGURE_VLM_BACKEND", "")
        or os.environ.get("CITATION_FIGURE_VLM_BACKEND", "ollama")
    ).strip().lower()
    raw_model = (
        model
        or getattr(config, "FIGURE_VLM_MODEL", "")
        or os.environ.get("CITATION_FIGURE_VLM_MODEL", "")
    ).strip()

    if raw_backend in ("gemini", "openai", "cloud"):
        eff_backend = "openai"
        eff_model = raw_model or config.DEFAULT_GEMINI_MODEL
    elif raw_backend == "vertex":
        eff_backend = "vertex"
        eff_model = raw_model or getattr(config, "DEFAULT_VERTEX_MODEL", "") or config.LLM_MODEL
    else:
        eff_backend = "ollama"
        eff_model = raw_model or config.DEFAULT_OLLAMA_MODEL
    return eff_backend, eff_model


def parse_figure_agent_json(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from VLM reply, tolerating code fences and minor LaTeX backslash escapes."""
    txt = _FENCE_STRIP_RE.sub("", (raw_text or "").strip()).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        txt = txt[start : end + 1]
    try:
        parsed = json.loads(txt)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        # Repair unescaped single LaTeX backslashes inside JSON strings (e.g. \alpha, \mu)
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", txt)
        try:
            parsed = json.loads(repaired)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {"summary": " ".join((raw_text or "").split())[:600], "is_sufficient": True}


def _sanitize_norm_bbox(bb: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bb, (list, tuple)) or len(bb) != 4:
        return None
    try:
        y0, x0, y1, x1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
    except (TypeError, ValueError):
        return None
    # Support 0..1000 Gemini integer box convention as well as 0.0..1.0 floats
    if max(abs(y0), abs(x0), abs(y1), abs(x1)) > 1.5:
        y0, x0, y1, x1 = y0 / 1000.0, x0 / 1000.0, y1 / 1000.0, x1 / 1000.0
    y0, y1 = max(0.0, min(y0, y1)), min(1.0, max(y0, y1))
    x0, x1 = max(0.0, min(x0, x1)), min(1.0, max(x0, x1))
    if (y1 - y0) < 0.08 or (x1 - x0) < 0.08:
        return None
    if (y1 - y0) >= 0.96 and (x1 - x0) >= 0.96:
        return None
    return (round(y0, 4), round(x0, 4), round(y1, 4), round(x1, 4))


def detect_whitespace_subpanels(image_path: str) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Deterministic fallback: detect 2-panel or 2x2 sub-panel whitespace gutters in an image."""
    try:
        import numpy as np
        from PIL import Image

        with Image.open(image_path) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float32)
        h, w = gray.shape
        if h < 180 or w < 180:
            return []
        # Fraction of near-white pixels (>= 245) along central rows and columns
        white = (gray >= 245.0).astype(np.float32)
        col_white = white.mean(axis=0)
        row_white = white.mean(axis=1)

        v_mid = col_white[int(w * 0.35) : int(w * 0.65)]
        h_mid = row_white[int(h * 0.35) : int(h * 0.65)]
        has_v_split = bool(len(v_mid) > 4 and float(v_mid.max()) >= 0.96)
        has_h_split = bool(len(h_mid) > 4 and float(h_mid.max()) >= 0.96)

        v_cut = (int(w * 0.35) + int(v_mid.argmax())) / w if has_v_split else 0.5
        h_cut = (int(h * 0.35) + int(h_mid.argmax())) / h if has_h_split else 0.5

        if has_v_split and has_h_split:
            return [
                ("a", (0.0, 0.0, round(h_cut, 4), round(v_cut, 4))),
                ("b", (0.0, round(v_cut, 4), round(h_cut, 4), 1.0)),
                ("c", (round(h_cut, 4), 0.0, 1.0, round(v_cut, 4))),
                ("d", (round(h_cut, 4), round(v_cut, 4), 1.0, 1.0)),
            ]
        if has_v_split:
            return [
                ("a", (0.0, 0.0, 1.0, round(v_cut, 4))),
                ("b", (0.0, round(v_cut, 4), 1.0, 1.0)),
            ]
        if has_h_split:
            return [
                ("a", (0.0, 0.0, round(h_cut, 4), 1.0)),
                ("b", (round(h_cut, 4), 0.0, 1.0, 1.0)),
            ]
    except Exception:
        pass
    return []


def _crop_subpanel_to_temp(
    image_path: str,
    bbox_norm: tuple[float, float, float, float],
    pad: float = 0.025,
) -> str | None:
    from PIL import Image

    y0, x0, y1, x1 = bbox_norm
    y0 = max(0.0, y0 - pad)
    x0 = max(0.0, x0 - pad)
    y1 = min(1.0, y1 + pad)
    x1 = min(1.0, x1 + pad)

    with Image.open(image_path) as im:
        w, h = im.size
        box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
        if (box[2] - box[0]) < 24 or (box[3] - box[1]) < 24:
            return None
        cropped = im.crop(box)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_path = tf.name
        cropped.save(tmp_path, format="PNG")
    return tmp_path


def crop_subpanel_zoom(
    image_path: str,
    panel_id: str,
    *,
    cache_dir: str | None = None,
    images_dir: str | None = None,
    pad: float = 0.03,
) -> str | None:
    """Return a deterministic high-resolution PNG crop for sub-panel *panel_id* (e.g. ``'b'``).

    Consults cached ``FigureVisualAnalysis.panels`` normalized bounding boxes first and falls
    back to ``detect_whitespace_subpanels()`` when no VLM panel bbox is cached.
    """
    clean_pid = re.sub(r"[^a-z0-9]", "", str(panel_id or "").lower())
    if not clean_pid or not image_path or not os.path.isfile(image_path):
        return None

    try:
        sha = compute_image_sha256(image_path)
    except OSError:
        return None

    base_dir = images_dir or getattr(config, "IMAGES_DIR", "") or os.path.dirname(os.path.abspath(image_path))
    sub_dir = os.path.join(base_dir, "subpanels")
    out_path = os.path.join(sub_dir, f"{sha[:16]}_panel_{clean_pid}.png")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
        return out_path

    bbox_norm: tuple[float, float, float, float] | None = None
    cached = load_cached_figure_analysis(image_sha256=sha, cache_dir=cache_dir)
    if cached is not None and cached.panels:
        for panel in cached.panels:
            p_norm = re.sub(r"[^a-z0-9]", "", str(panel.panel_id or "").lower())
            if p_norm == clean_pid and panel.bbox_norm is not None:
                bbox_norm = _sanitize_norm_bbox(panel.bbox_norm)
                if bbox_norm is not None:
                    break

    if bbox_norm is None:
        for det_pid, det_bb in detect_whitespace_subpanels(image_path):
            if re.sub(r"[^a-z0-9]", "", det_pid.lower()) == clean_pid:
                bbox_norm = _sanitize_norm_bbox(det_bb)
                if bbox_norm is not None:
                    break

    if bbox_norm is None:
        return None

    try:
        from PIL import Image

        y0, x0, y1, x1 = bbox_norm
        y0 = max(0.0, y0 - pad)
        x0 = max(0.0, x0 - pad)
        y1 = min(1.0, y1 + pad)
        x1 = min(1.0, x1 + pad)

        with Image.open(image_path) as im:
            w, h = im.size
            box = (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h))
            if (box[2] - box[0]) < 24 or (box[3] - box[1]) < 24:
                return None
            cropped = im.crop(box)
            os.makedirs(sub_dir, exist_ok=True)
            with atomic_write(out_path, binary=True) as fh:
                cropped.save(fh, format="PNG")
        return out_path
    except Exception as exc:
        logger.debug("Sub-panel zoom crop failed for %s panel %s: %s", image_path, clean_pid, exc)
        return None


def build_pass1_prompt(caption: str, citing_sentences: list[str] | None = None) -> str:
    cap_clean = (caption or "").strip() or "(No caption text extracted)"
    refs_clean = "\n".join(f"- {s}" for s in (citing_sentences or []) if s and s.strip()) or "(None)"
    return PASS1_PROMPT.format(caption=cap_clean, refs=refs_clean)


def extract_figure_readout(
    image_path: str,
    caption: str = "",
    citing_sentences: list[str] | None = None,
    *,
    backend: str | None = None,
    model: str | None = None,
    use_cache: bool = True,
    cache_dir: str | None = None,
    allow_zoom: bool = True,
    vlm_call_fn=None,
) -> FigureVisualAnalysis | None:
    """Run the two-pass Agentic Multi-Panel VLM Figure Extractor on *image_path*."""
    if not image_path or not os.path.isfile(image_path):
        return None

    sha = compute_image_sha256(image_path)
    if use_cache:
        cached = load_cached_figure_analysis(image_sha256=sha, cache_dir=cache_dir)
        if cached is not None:
            return cached
        with _sha_lock(sha):
            cached = load_cached_figure_analysis(image_sha256=sha, cache_dir=cache_dir)
            if cached is not None:
                return cached
            return _extract_figure_readout_uncached(
                image_path,
                sha,
                caption=caption,
                citing_sentences=citing_sentences,
                backend=backend,
                model=model,
                use_cache=True,
                cache_dir=cache_dir,
                allow_zoom=allow_zoom,
                vlm_call_fn=vlm_call_fn,
            )

    return _extract_figure_readout_uncached(
        image_path,
        sha,
        caption=caption,
        citing_sentences=citing_sentences,
        backend=backend,
        model=model,
        use_cache=False,
        cache_dir=cache_dir,
        allow_zoom=allow_zoom,
        vlm_call_fn=vlm_call_fn,
    )


def _extract_figure_readout_uncached(
    image_path: str,
    sha: str,
    *,
    caption: str = "",
    citing_sentences: list[str] | None = None,
    backend: str | None = None,
    model: str | None = None,
    use_cache: bool = True,
    cache_dir: str | None = None,
    allow_zoom: bool = True,
    vlm_call_fn=None,
) -> FigureVisualAnalysis | None:
    eff_backend, eff_model = resolve_figure_vlm_target(backend=backend, model=model)

    def _invoke_vlm(prompt_text: str, img_file: str) -> str:
        if vlm_call_fn is not None:
            return str(vlm_call_fn(prompt_text, img_file, eff_backend, eff_model) or "")
        from research_assistant.shared.llm import chat

        resp = chat(
            messages=[{"role": "user", "content": prompt_text}],
            images=[img_file],
            model=eff_model,
            backend=eff_backend,
            temperature=0.0,
        )
        return resp.content or ""

    p1_prompt = build_pass1_prompt(caption, citing_sentences)
    raw_p1 = _invoke_vlm(p1_prompt, image_path)
    d1 = parse_figure_agent_json(raw_p1)

    fig_type = str(d1.get("figure_type") or "unknown").strip()
    summary = str(d1.get("summary") or "").strip()
    axes = [str(x).strip() for x in (d1.get("axes_and_units") or []) if str(x).strip()]
    findings = [str(x).strip() for x in (d1.get("key_findings") or []) if str(x).strip()]

    panels_map: dict[str, FigurePanelReadout] = {}
    for p_entry in d1.get("panels") or []:
        if isinstance(p_entry, dict) and str(p_entry.get("description") or "").strip():
            pid = str(p_entry.get("panel_id") or f"p{len(panels_map) + 1}").strip()
            panels_map[pid] = FigurePanelReadout(
                panel_id=pid,
                bbox_norm=_sanitize_norm_bbox(p_entry.get("bbox_norm")),
                description=str(p_entry["description"]).strip(),
            )

    is_sufficient = bool(d1.get("is_sufficient", True))
    zoom_requests: list[tuple[str, tuple[float, float, float, float], str]] = []
    for z in (d1.get("subpanels_to_zoom") or [])[:MAX_ZOOM_PANELS]:
        if not isinstance(z, dict):
            continue
        bb = _sanitize_norm_bbox(z.get("bbox_norm"))
        if bb is not None:
            pid = str(z.get("panel_id") or f"zoom_{len(zoom_requests) + 1}").strip()
            reason = str(z.get("reason") or "Multi-panel or inset detail check").strip()
            zoom_requests.append((pid, bb, reason))

    # Deterministic fallback: if VLM flagged insufficient (or multi-panel caption had 0 panel readouts)
    # without returning valid normalized coordinates, check whitespace sub-panel gutters.
    has_multipanel_caption = len(_MULTIPANEL_CAPTION_RE.findall(caption or "")) >= 2
    if allow_zoom and not zoom_requests and (not is_sufficient or (has_multipanel_caption and not panels_map)):
        for pid, bb in detect_whitespace_subpanels(image_path)[:MAX_ZOOM_PANELS]:
            zoom_requests.append((pid, bb, "Detected multi-panel layout gutter"))

    zoomed = False
    if allow_zoom and zoom_requests:
        for pid, bb, reason in zoom_requests[:MAX_ZOOM_PANELS]:
            tmp_crop = None
            try:
                tmp_crop = _crop_subpanel_to_temp(image_path, bb)
                if not tmp_crop:
                    continue
                p2_prompt = PASS2_PANEL_PROMPT.format(
                    panel_id=pid,
                    caption=(caption or "")[:500],
                    reason=reason,
                )
                raw_p2 = _invoke_vlm(p2_prompt, tmp_crop)
                d2 = parse_figure_agent_json(raw_p2)
                desc = str(d2.get("description") or d2.get("summary") or "").strip()
                extra_axes = [str(x).strip() for x in (d2.get("axes_and_units") or []) if str(x).strip()]
                for ax in extra_axes:
                    tagged_ax = f"[{pid}] {ax}"
                    if tagged_ax not in axes:
                        axes.append(tagged_ax)
                if desc:
                    panels_map[pid] = FigurePanelReadout(panel_id=pid, bbox_norm=bb, description=desc)
                    zoomed = True
            except Exception as exc:
                logger.warning("Pass-2 subpanel zoom failed for %s panel %s: %s", os.path.basename(image_path), pid, exc)
            finally:
                if tmp_crop and os.path.exists(tmp_crop):
                    try:
                        os.remove(tmp_crop)
                    except OSError:
                        pass

    analysis = FigureVisualAnalysis(
        summary=summary,
        figure_type=fig_type,
        axes_and_units=axes,
        key_findings=findings,
        panels=list(panels_map.values()),
        zoomed=zoomed,
        model=f"{eff_backend}:{eff_model}",
    )
    if use_cache and (analysis.summary or analysis.key_findings or analysis.panels):
        save_cached_figure_analysis(sha, analysis, cache_dir=cache_dir)
    return analysis
