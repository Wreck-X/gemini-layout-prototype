"""Run Gemini layout on a PDF without the server, and draw its boxes.

    python cli.py parse  doc.pdf -o out/                    # out/middle.json + out/v9_blocks.json + out/page-N.png
    python cli.py draw   doc.pdf middle.json -o out/        # draw any middle.json (Gemini's or MinerU's)
    python cli.py compare doc.pdf gemini.json mineru.json -o out/   # side by side per page

v9_blocks.json is what margati-AI's `blocks_from_middle` makes of the middle.json (exactly what v9's
identification stage sees), when margati-AI is importable (MARGATI_AI_DIR, default ../margati-AI).
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import fitz
from PIL import Image, ImageDraw, ImageFont

from gemini_layout.layout import GeminiLayout

COLOURS = {"title": "#2b59c3", "text": "#1b7f5c", "interline_equation": "#8b2fc9", "image_body": "#d7263d",
           "table_body": "#b45309", "header": "#888888", "footer": "#888888", "page_number": "#888888"}


def _middle(path: str) -> Dict[str, Any]:
    d = json.load(open(path))
    return d.get("payload", d) if "pdf_info" not in d else d  # also reads margati-AI's stage1_mineru_raw.json dumps


def _leaves(page: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for b in list(page.get("preproc_blocks") or page.get("para_blocks") or []) + list(page.get("discarded_blocks") or []):
        out += [s for s in b.get("blocks") or [] if isinstance(s, dict)] or [b]
    return sorted(out, key=lambda b: b.get("index", 1e9) if isinstance(b.get("index"), int) else 1e9)


def render(pdf_bytes: bytes, middle: Dict[str, Any], label: str = "", raw: bool = False) -> List[Image.Image]:
    from gemini_layout.layout import ensure_pdf
    pdf_bytes = ensure_pdf(pdf_bytes)
    imgs = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for page in middle["pdf_info"]:
            p = pdf[page["page_idx"]]
            zoom = 1400 / max(p.rect.width, p.rect.height)
            img = Image.open(io.BytesIO(p.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png"))).convert("RGB")
            draw = ImageDraw.Draw(img, "RGBA")
            w, h = page["page_size"]
            sx, sy = img.width / w, img.height / h
            font = ImageFont.load_default(13)
            for n, leaf in enumerate(_leaves(page), 1):
                x0, y0, x1, y1 = leaf.get("_raw_bbox", leaf["bbox"]) if raw else leaf["bbox"]
                c = COLOURS.get(leaf.get("type"), "#0e7490")
                draw.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=c, width=2)
                draw.text((x0 * sx + 2, y0 * sy - 14), f"{n}:{leaf.get('type')}", fill=c, font=font)
            if label:
                draw.text((8, 8), label, fill="#000000", font=ImageFont.load_default(20))
            imgs.append(img)
    return imgs


def v9_blocks(middle: Dict[str, Any]) -> Any:
    root = Path(os.environ.get("MARGATI_AI_DIR", Path(__file__).resolve().parent.parent / "margati-AI"))
    sys.path.insert(0, str(root))
    try:
        from src.modules.microtasks_generator.v9.layout_blocks import blocks_from_middle
    except Exception as exc:  # noqa: BLE001
        print(f"(skipping v9_blocks.json: margati-AI not importable from {root}: {exc})")
        return None
    return blocks_from_middle(middle)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse"); p.add_argument("pdf"); p.add_argument("-o", "--out", required=True)
    p.add_argument("--start", type=int, default=0); p.add_argument("--end", type=int, default=99999)
    d = sub.add_parser("draw"); d.add_argument("pdf"); d.add_argument("middle"); d.add_argument("-o", "--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("pdf"); c.add_argument("gemini"); c.add_argument("mineru")
    c.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pdf_bytes = Path(a.pdf).read_bytes()

    if a.cmd == "parse":
        import logging
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        t0 = time.perf_counter()
        middle = asyncio.run(GeminiLayout().middle_json(pdf_bytes, a.start, a.end))
        print(f"{len(middle['pdf_info'])} pages in {time.perf_counter() - t0:.1f}s")
        (out / "middle.json").write_text(json.dumps(middle, indent=1, ensure_ascii=False))
        blocks = v9_blocks(middle)
        if blocks is not None:
            (out / "v9_blocks.json").write_text(json.dumps(blocks, indent=1, ensure_ascii=False))
            print(f"v9 sees {len(blocks['blocks'])} blocks")
        for i, img in enumerate(render(pdf_bytes, middle, "gemini"), 1):
            img.save(out / f"page-{i}.png")
    elif a.cmd == "draw":
        for i, img in enumerate(render(pdf_bytes, _middle(a.middle)), 1):
            img.save(out / f"page-{i}.png")
    else:
        g, m = render(pdf_bytes, _middle(a.gemini), "gemini"), render(pdf_bytes, _middle(a.mineru), "mineru")
        for i, (gi, mi) in enumerate(zip(g, m), 1):
            both = Image.new("RGB", (gi.width + mi.width, max(gi.height, mi.height)), "white")
            both.paste(gi, (0, 0)); both.paste(mi, (gi.width, 0))
            both.save(out / f"compare-{i}.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
