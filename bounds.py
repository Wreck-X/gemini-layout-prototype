"""Draw a bench run's boxes: one PDF page per source page, every thinking level side by side.

    python bounds.py bench-results/run2            # -> bench-results/run2/bounds.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import bench
from cli import render

LEVELS = ["minimal", "low", "medium", "high"]


def main(run_dir: str) -> None:
    run = Path(run_dir)
    runs = {(r["pdf"], r["level"]): r for r in map(json.loads, open(run / "runs.jsonl"))}
    sheets = []
    head, small = ImageFont.load_default(30), ImageFont.load_default(22)
    tiers = ({t: [Path(p) for p in ps] for t, ps in json.load(open(run / "tiers.json")).items()}
             if (run / "tiers.json").exists() else bench.TIERS)
    for tier, pdfs in tiers.items():
        for pdf in pdfs:
            done = [lv for lv in LEVELS if (run / tier / pdf.stem / f"{lv}.middle.json").exists()]
            if not done:
                continue
            data = pdf.read_bytes()
            per_level = {lv: render(data, json.load(open(run / tier / pdf.stem / f"{lv}.middle.json"))) for lv in done}
            for page in range(len(per_level[done[0]])):
                tiles = [per_level[lv][page] for lv in done]
                w, h = tiles[0].size
                sheet = Image.new("RGB", (len(tiles) * (w + 16), h + 110), "white")
                d = ImageDraw.Draw(sheet)
                d.text((10, 8), f"{tier}  |  {pdf.name}  |  page {page + 1}/{len(tiles[0:1]) and len(per_level[done[0]])}",
                       fill="black", font=head)
                for i, (lv, tile) in enumerate(zip(done, tiles)):
                    r = runs.get((pdf.name, lv), {})
                    x = i * (w + 16)
                    d.text((x + 10, 52), f"{lv}: {r.get('wall_s', '?')}s doc, ${r.get('cost_usd', 0):.4f}, "
                                         f"{r.get('blocks', '?')} blocks, think {r.get('thinking_tokens', 0)}",
                           fill="#b00020" if r.get("retry_reasons") or r.get("error") else "#1b5e20", font=small)
                    sheet.paste(tile, (x, 100))
                sheets.append(sheet)
    out = run / "bounds.pdf"
    sheets[0].save(out, save_all=True, append_images=sheets[1:], resolution=150)
    print(f"{out}: {len(sheets)} pages")


if __name__ == "__main__":
    main(sys.argv[1])
