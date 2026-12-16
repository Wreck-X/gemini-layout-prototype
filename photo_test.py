"""Phone photos of documents: Gemini's boxes on the raw photo and on the photo after the upload form's
own automatic steps (auto-upright, then the automatic scan; see gemini_layout/photo_prep.py).

    python photo_test.py out.pdf photo.jpg [photo.jpg ...] [--level low]

Writes out.pdf (one sheet per photo: raw | app steps), out/<stem>.{raw,app}.middle.json and
out/runs.jsonl with time and cost.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bench import cost
from cli import render
from gemini_layout.layout import GeminiLayout

from gemini_layout.photo_prep import prepare_photo  # noqa: E402


async def one(data: bytes, level: str) -> dict:
    t0 = time.perf_counter()
    try:
        middle, err = await GeminiLayout(thinking=level).middle_json(data, photo_prep=False), None
    except Exception as exc:  # noqa: BLE001
        middle, err = None, str(exc)
    stats = middle["_stats"] if middle else []
    return {"middle": middle, "wall_s": round(time.perf_counter() - t0, 2), "error": err,
            "blocks": sum(s["blocks"] for s in stats), "cost_usd": round(cost(stats), 5),
            "retries": [f for s in stats for f in s.get("failures", [])]}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("photos", nargs="+"); ap.add_argument("--level", default="low")
    a = ap.parse_args()
    out_dir = Path(a.out).with_suffix(""); out_dir.mkdir(parents=True, exist_ok=True)

    async def prep(p: str):
        raw = Path(p).read_bytes()
        t0 = time.perf_counter()
        data, info = await prepare_photo(raw, Path(p).name)
        o = info["orientation"]
        label = f"app steps: turned {o.get('quarter_turns', 0)}x{'' if o.get('applied') else ' (not applied)'}, scan {info['deskew']}"
        return Path(p), raw, data, f"{label}, {time.perf_counter() - t0:.1f}s"
    jobs = await asyncio.gather(*(prep(p) for p in a.photos))
    results = await asyncio.gather(*(one(b, a.level) for _, raw, desk, _ in jobs for b in (raw, desk or raw)))

    font, small = ImageFont.load_default(30), ImageFont.load_default(22)
    sheets = []
    with open(out_dir / "runs.jsonl", "w") as log:
        for i, (path, raw, desk, method) in enumerate(jobs):
            tiles = []
            for kind, data, r in (("raw photo", raw, results[2 * i]), (method, desk, results[2 * i + 1])):
                m = r.pop("middle")
                if m:
                    (out_dir / f"{path.stem}.{'raw' if kind == 'raw photo' else 'app'}.middle.json").write_text(json.dumps(m, ensure_ascii=False))
                log.write(json.dumps({"photo": path.name, "kind": kind, **r}) + "\n")
                img = render(data, m)[0] if m else Image.new("RGB", (900, 1200), "white")
                img.thumbnail((1100, 1400))
                tiles.append((kind, r, img))
            w = sum(t[2].width for t in tiles) + 20
            h = max(t[2].height for t in tiles) + 110
            sheet = Image.new("RGB", (w, h), "white"); d = ImageDraw.Draw(sheet)
            d.text((10, 8), f"{path.name}  (DocUNet benchmark photo, Gemini {a.level})", fill="black", font=font)
            x = 0
            for kind, r, img in tiles:
                bad = r["error"] or r["retries"]
                d.text((x + 10, 54), f"{kind}: {r['wall_s']}s, ${r['cost_usd']:.4f}, {r['blocks']} blocks"
                       + (f"  {r['error'] or ', '.join(r['retries'])}" if bad else ""),
                       fill="#b00020" if bad else "#1b5e20", font=small)
                sheet.paste(img, (x, 100)); x += img.width + 20
            sheets.append(sheet)
    sheets[0].save(a.out, save_all=True, append_images=sheets[1:], resolution=150)
    print(f"{a.out}: {len(sheets)} pages")


if __name__ == "__main__":
    asyncio.run(main())
