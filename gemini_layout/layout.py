"""PDF -> MinerU-shaped middle.json, with Gemini finding the blocks instead of MinerU.

Each page is rendered to a PNG and sent to Gemini, which returns the page's blocks in reading
order, each with a type, a box (Gemini's native box_2d, 0-1000, [ymin, xmin, ymax, xmax]) and
its text. The blocks are written out in the shape MinerU's vlm backend produces (pdf_info ->
preproc_blocks / para_blocks / discarded_blocks, bboxes in PDF points), so margati-AI's v9
pipeline (`blocks_from_middle`) and every stage after it read them unchanged.

On a page with a text layer, a text block's box is tightened to the PDF words inside it
(GEMINI_LAYOUT_SNAP=0 turns this off). Image and table bodies keep Gemini's box.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF
from google import genai
from google.genai import types

log = logging.getLogger("gemini_layout")

VERSION = "gemini-layout-0.1"
LONG_SIDE = int(os.environ.get("GEMINI_LAYOUT_LONG_SIDE", "2000"))
_pdf_lock = threading.Lock()  # PyMuPDF isn't thread-safe

# Leaf types, named as MinerU names them. list_item becomes a MinerU "text" leaf inside a "list".
LEAF_TYPES = [
    "title", "text", "list_item", "interline_equation", "code_body",
    "image_body", "image_caption", "image_footnote",
    "table_body", "table_caption", "table_footnote",
    "header", "footer", "page_number", "page_footnote", "aside_text",
]
DISCARDED = {"header", "footer", "page_number", "page_footnote", "aside_text"}
NO_SNAP = {"image_body", "table_body"}
_CONTAINER_OF = {"image_body": "image", "table_body": "table", "code_body": "code", "list_item": "list"}

PROMPT = """You are a document layout detector. Find every layout block on this page image, the way a
layout model such as MinerU does, and return them in natural reading order (top to bottom; in
multi-column layouts finish the left column before the right).

Granularity:
- One block per paragraph or visually separate line group. Never merge two numbered questions,
  two lettered parts (a), (b)..., or two answer options into one block when they are visually
  separate on the page. A question number printed with its stem belongs to that stem's block.
- Each item of a bulleted, numbered or lettered list is its own "list_item" block.
- Instructions, directions, headings and section titles: "title" for headings, otherwise "text".
- A display (centered, own-line) equation is "interline_equation"; write it as LaTeX.
- A picture, diagram, graph, chart or figure is one "image_body" covering the whole figure
  including its axis labels and in-figure text. Its caption is "image_caption", notes under it
  "image_footnote".
- A table is one "table_body" covering the whole grid; give its contents as HTML in "html"
  (<table><tr><td>...). Captions are "table_caption", notes "table_footnote".
- Running headers, footers, page numbers, footnotes and margin notes are "header", "footer",
  "page_number", "page_footnote", "aside_text".
- Skip empty answer lines, blank boxes and decorative rules that carry no text.

Boxes: box_2d is [ymin, xmin, ymax, xmax] normalized to 0-1000. Make each box tight around the
ink of that block only, and never let two text blocks' boxes overlap.

Text: transcribe exactly as printed (keep numbering like "1." or "(a)"). Write math inline as
LaTeX between $...$. For image_body give a short description of the figure in text.

group: blocks that belong together share a positive integer: a figure with its caption and
footnotes, a table with its caption and footnotes, the consecutive items of one list. Use 0 for a
block that belongs to no group."""

BRIEF = """

IMPORTANT: for "text", give only the first six words of each block (end with "..."). The full text is
taken from elsewhere. For tables give "html" as an empty string. Boxes must still cover the whole block."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "blocks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": LEAF_TYPES},
                    "box_2d": {"type": "array", "items": {"type": "integer"}},
                    "text": {"type": "string"},
                    "html": {"type": "string"},
                    "group": {"type": "integer"},
                },
                "required": ["type", "box_2d", "text", "group"],
            },
        }
    },
    "required": ["blocks"],
}


def _env(name: str, default: str) -> str:
    return (os.environ.get(name) or "").strip() or default


def gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    path = os.environ.get("MARGATI_AI_CONFIG", "").strip()
    if path and os.path.exists(path):
        import tomllib

        with open(path, "rb") as f:
            key = str(tomllib.load(f).get("LLM", {}).get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY, or MARGATI_AI_CONFIG to margati-AI's config.toml")
    return key


# ---------------------------------------------------------------- PDF side

def ensure_pdf(data: bytes) -> bytes:
    """A photo (JPEG/PNG/WEBP) becomes a one-page PDF the size of the image, upright by its EXIF
    orientation, with no text layer, which is how a photo reaches v9. A PDF passes through."""
    if data[:4] == b"%PDF":
        return data
    import io

    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    with _pdf_lock:
        doc = fitz.open()
        page = doc.new_page(width=img.width * 72 / 150, height=img.height * 72 / 150)  # as if scanned at 150 dpi
        page.insert_image(page.rect, stream=buf.getvalue())
        return doc.tobytes()


class Page:
    def __init__(self, idx: int, width: float, height: float, png: bytes,
                 words: List[Tuple[float, float, float, float, str]]) -> None:
        self.idx, self.width, self.height, self.png, self.words = idx, width, height, png, words


def load_pages(pdf_bytes: bytes, start: int = 0, end: int = 99999) -> List[Page]:
    pages: List[Page] = []
    with _pdf_lock, fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for i in range(max(0, start), min(len(pdf), end + 1)):
            p = pdf[i]
            w, h = p.rect.width, p.rect.height
            zoom = LONG_SIDE / max(w, h)
            png = p.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png")
            # Word boxes are only trusted on unrotated pages (same frame as the rendered image).
            words = [(x0, y0, x1, y1, t) for x0, y0, x1, y1, t, *_ in p.get_text("words")] if p.rotation == 0 else []
            pages.append(Page(i, w, h, png, words))
    return pages


def _snap(box: List[float], words: List[Tuple[float, float, float, float, str]],
          width: float, height: float) -> List[float]:
    """Tighten a box to the PDF words whose centres fall inside it (slightly widened)."""
    mx, my = width * 0.006, height * 0.004
    x0, y0, x1, y1 = box[0] - mx, box[1] - my, box[2] + mx, box[3] + my
    hit = [w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1]
    if not hit:
        return box
    return [min(w[0] for w in hit), min(w[1] for w in hit), max(w[2] for w in hit), max(w[3] for w in hit)]


def _text_from_pdf(blocks: List[Dict[str, Any]], page: Page) -> None:
    """Brief-text mode: replace each block's text with the PDF words inside its box (kept as is if none)."""
    if not page.words:
        return
    for b in blocks:
        box = b.get("box_2d") or []
        if len(box) != 4 or b.get("type") == "image_body":
            continue
        ymin, xmin, ymax, xmax = (float(v) / 1000 for v in box)
        rect = [xmin * page.width, ymin * page.height, xmax * page.width, ymax * page.height]
        mx, my = page.width * 0.006, page.height * 0.004
        words = [w[4] for w in page.words
                 if rect[0] - mx <= (w[0] + w[2]) / 2 <= rect[2] + mx and rect[1] - my <= (w[1] + w[3]) / 2 <= rect[3] + my]
        if words:
            b["text"] = " ".join(words)


# ---------------------------------------------------------------- Gemini side

class GeminiLayout:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 thinking: Optional[str] = None) -> None:
        self.client = genai.Client(api_key=api_key or gemini_api_key())
        self.model = model or _env("GEMINI_LAYOUT_MODEL", _env("GEMINI_MODEL_FLASH", "gemini-3.6-flash"))
        self.page_sem = asyncio.Semaphore(int(_env("GEMINI_LAYOUT_PAGE_CONCURRENCY", "8")))
        self.retries = int(_env("GEMINI_LAYOUT_RETRIES", "3"))
        self.timeout_ms = int(_env("GEMINI_LAYOUT_TIMEOUT_MS", "180000"))
        self.snap = _env("GEMINI_LAYOUT_SNAP", "1") not in ("0", "false", "no")
        self.thinking = (thinking or _env("GEMINI_LAYOUT_THINKING", "low")).upper()

    def _config(self) -> types.GenerateContentConfig:
        kw: Dict[str, Any] = dict(
            # Temperature stays at Gemini 3's default (1.0): Google warns lower values can make it loop,
            # and at 0 it did (32k tokens of repeated blocks on a math page).
            response_mime_type="application/json",
            response_json_schema=_SCHEMA,
            max_output_tokens=int(_env("GEMINI_LAYOUT_MAX_OUTPUT_TOKENS", "16384")),
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            http_options=types.HttpOptions(timeout=self.timeout_ms),
        )
        if self.thinking != "OFF":
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=getattr(types.ThinkingLevel, self.thinking))
        return types.GenerateContentConfig(**kw)

    async def _page_blocks(self, page: Page) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """One page's blocks. Retries API errors, bad JSON, MAX_TOKENS loops and RECITATION.

        RECITATION: Gemini won't transcribe published text verbatim (MIT OCW problem sets do it every
        time). The retry asks for only each block's first words, and the text comes from the PDF.
        Stats count every attempt, since failed ones are billed too.
        """
        stats: Dict[str, Any] = {"page_idx": page.idx, "seconds": 0.0, "attempts": 0, "blocks": 0, "input_tokens": 0,
                                 "output_tokens": 0, "thinking_tokens": 0, "failures": [], "brief_text": False}
        brief = False
        last: Optional[str] = None
        for attempt in range(self.retries + 1):
            stats["attempts"] = attempt + 1
            try:
                async with self.page_sem:
                    t0 = time.perf_counter()
                    resp = await self.client.aio.models.generate_content(
                        model=self.model,
                        contents=[types.Part.from_bytes(data=page.png, mime_type="image/png"), PROMPT + (BRIEF if brief else "")],
                        config=self._config(),
                    )
                    stats["seconds"] = round(stats["seconds"] + time.perf_counter() - t0, 2)
                usage = resp.usage_metadata
                stats["input_tokens"] += getattr(usage, "prompt_token_count", None) or 0
                stats["output_tokens"] += getattr(usage, "candidates_token_count", None) or 0
                stats["thinking_tokens"] += getattr(usage, "thoughts_token_count", None) or 0
                finish = str(resp.candidates[0].finish_reason) if resp.candidates else "NO_CANDIDATE"
                if "RECITATION" in finish:
                    last, brief = "RECITATION", True
                elif "MAX_TOKENS" in finish:
                    last = "MAX_TOKENS"
                else:
                    blocks = [b for b in json.loads(resp.text or "")["blocks"] if isinstance(b, dict)]
                    if brief:
                        _text_from_pdf(blocks, page)
                    stats["blocks"], stats["brief_text"] = len(blocks), brief
                    log.info("page %d | %d blocks | %.1fs | in=%d out=%d thinking=%d | attempts=%d%s", page.idx, len(blocks),
                             stats["seconds"], stats["input_tokens"], stats["output_tokens"], stats["thinking_tokens"],
                             attempt + 1, " | brief text" if brief else "")
                    return blocks, stats
            except Exception as exc:  # noqa: BLE001 - transient API errors and bad JSON alike
                last = f"{type(exc).__name__}: {exc}"
            stats["failures"].append(last)
            log.warning("page %d | attempt %d failed: %s", page.idx, attempt + 1, last)
            if last not in ("RECITATION", "MAX_TOKENS"):
                await asyncio.sleep(2.0 ** attempt)
        raise RuntimeError(f"Gemini layout failed on page {page.idx}: {last}")

    async def middle_json(self, pdf_bytes: bytes, start: int = 0, end: int = 99999,
                          photo_prep: Optional[bool] = None) -> Dict[str, Any]:
        """A photo first goes through the upload form's own steps (photo_prep.py) unless photo_prep is
        False or GEMINI_LAYOUT_PHOTO_PREP=0."""
        prep_info = None
        if photo_prep is None:
            photo_prep = _env("GEMINI_LAYOUT_PHOTO_PREP", "1") not in ("0", "false", "no")
        if photo_prep and pdf_bytes[:4] != b"%PDF":
            from .photo_prep import prepare_photo

            pdf_bytes, prep_info = await prepare_photo(pdf_bytes)
        pdf_bytes = await asyncio.to_thread(ensure_pdf, pdf_bytes)
        pages = await asyncio.to_thread(load_pages, pdf_bytes, start, end)
        found = await asyncio.gather(*(self._page_blocks(p) for p in pages))
        return {
            "_backend": "gemini",
            "_version_name": VERSION,
            "_model": self.model,
            "_thinking": self.thinking,
            "_stats": [stats for _, stats in found],  # per page: seconds, attempts, tokens
            **({"_photo_prep": prep_info} if prep_info else {}),
            "pdf_info": [self._page_info(p, blocks) for p, (blocks, _) in zip(pages, found)],
        }

    # ---------------------------------------------------------------- MinerU shape

    def _leaf(self, raw: Dict[str, Any], page: Page, index: int) -> Optional[Dict[str, Any]]:
        kind = str(raw.get("type") or "text")
        box = raw.get("box_2d") or []
        if kind not in LEAF_TYPES or len(box) != 4:
            return None
        ymin, xmin, ymax, xmax = (min(1000.0, max(0.0, float(v))) for v in box)
        bbox = [xmin / 1000 * page.width, ymin / 1000 * page.height, xmax / 1000 * page.width, ymax / 1000 * page.height]
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None
        raw_bbox = [round(v, 2) for v in bbox]  # Gemini's own box, before fitting to the PDF words
        if self.snap and page.words and kind not in NO_SNAP:
            bbox = _snap(bbox, page.words, page.width, page.height)
        bbox = [round(v, 2) for v in bbox]
        text = str(raw.get("text") or "")
        if kind == "table_body":
            span = {"bbox": bbox, "type": "table", "html": str(raw.get("html") or ""), "content": ""}
        elif kind == "image_body":
            span = {"bbox": bbox, "type": "image", "image_path": "", "description": text}
        elif kind == "interline_equation":
            span = {"bbox": bbox, "type": "interline_equation", "content": text}
        else:
            span = {"bbox": bbox, "type": "text", "content": text}
        return {
            "bbox": bbox,
            "type": "text" if kind == "list_item" else kind,
            "angle": 0,
            "lines": [{"bbox": bbox, "spans": [span]}],
            "index": index,
            "_gemini_type": kind,
            "_raw_bbox": raw_bbox,
            "_group": int(raw.get("group") or 0),
        }

    def _page_info(self, page: Page, raw_blocks: List[Dict[str, Any]]) -> Dict[str, Any]:
        leaves = [leaf for i, raw in enumerate(raw_blocks) if (leaf := self._leaf(raw, page, i)) is not None]
        kept: List[Dict[str, Any]] = []
        discarded: List[Dict[str, Any]] = []
        groups: Dict[int, List[Dict[str, Any]]] = {}
        for leaf in leaves:
            if leaf["type"] in DISCARDED:
                discarded.append(leaf)
            elif leaf["_group"] > 0:
                groups.setdefault(leaf["_group"], []).append(leaf)
            else:
                kept.append((_container([leaf]) if leaf["_gemini_type"] in _CONTAINER_OF else None) or leaf)
        for members in groups.values():
            box = _container(members)
            kept.extend([box] if box else members)  # a group of plain blocks stays as separate blocks
        kept.sort(key=lambda b: b["index"])
        return {
            "page_idx": page.idx,
            "page_size": [round(page.width, 2), round(page.height, 2)],
            "preproc_blocks": kept,
            "para_blocks": kept,
            "discarded_blocks": discarded,
        }


def _container(members: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Wrap grouped leaves the way MinerU does: image/table/code/list -> {type, bbox, blocks, index}."""
    kinds = [m["_gemini_type"] for m in members]
    kind = next((_CONTAINER_OF[k] for k in ("image_body", "table_body", "code_body", "list_item") if k in kinds), None)
    if kind is None:
        return None
    members = sorted(members, key=lambda m: m["index"])
    if kind == "list":
        for m in members:
            m["merge_prev"] = False
    xs0, ys0, xs1, ys1 = zip(*(m["bbox"] for m in members))
    return {"type": kind, "bbox": [min(xs0), min(ys0), max(xs1), max(ys1)], "angle": 0,
            "blocks": members, "index": members[0]["index"]}
