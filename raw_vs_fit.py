"""Gemini's raw boxes next to the same boxes fitted to the PDF words, from one Gemini call per page.

    python raw_vs_fit.py out.pdf [--level low] pdf [pdf ...]
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from cli import render
from gemini_layout.layout import GeminiLayout


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("pdfs", nargs="+"); ap.add_argument("--level", default="low")
    a = ap.parse_args()
    font = ImageFont.load_default(30)
    middles = await asyncio.gather(*(GeminiLayout(thinking=a.level).middle_json(Path(p).read_bytes()) for p in a.pdfs))
    sheets = []
    for pdf, middle in zip(a.pdfs, middles):
        Path(a.out).with_suffix("").mkdir(exist_ok=True)
        (Path(a.out).with_suffix("") / f"{Path(pdf).stem}.middle.json").write_text(json.dumps(middle, ensure_ascii=False))
        data = Path(pdf).read_bytes()
        for raw, fit in zip(render(data, middle, raw=True), render(data, middle)):
            sheet = Image.new("RGB", (raw.width * 2 + 20, raw.height + 60), "white")
            d = ImageDraw.Draw(sheet)
            d.text((10, 12), f"RAW Gemini boxes  ({Path(pdf).name}, {a.level})", fill="#b00020", font=font)
            d.text((raw.width + 30, 12), "FITTED to PDF words (images/tables unchanged)", fill="#1b5e20", font=font)
            sheet.paste(raw, (0, 60)); sheet.paste(fit, (raw.width + 20, 60))
            sheets.append(sheet)
    sheets[0].save(a.out, save_all=True, append_images=sheets[1:], resolution=150)
    print(f"{a.out}: {len(sheets)} pages")


if __name__ == "__main__":
    asyncio.run(main())
