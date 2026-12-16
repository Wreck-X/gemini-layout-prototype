"""Time and cost of Gemini layout per thinking level, on PDFs of increasing layout difficulty.

    python bench.py [--levels minimal,low,medium,high] [--out bench-results/<stamp>]

One document at a time (its pages in parallel, as in the service), so wall times are comparable.
Writes runs.jsonl (one line per pdf x level), <tier>/<pdf>/<level>.middle.json and summary.md.
Prices: gemini_cost.py's gemini-3.6-flash list price, thinking tokens billed as output.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import fitz

from gemini_layout.layout import GeminiLayout

M = Path(__file__).resolve().parent.parent
TIERS = {
    "1-easy": [  # one page, plain text, one column
        M / "social-science-test-pdfs/general-economics-basics.pdf",
        M / "v9-test-assignments/24 River Vocabulary Word Bank.pdf",
        M / "v9-test-assignments/25 Project WET Lesson 1 Vocabulary Quiz.pdf",
    ],
    "2-medium": [  # a few pages, mixed layout, some figures or math
        M / "sheet-test-pdfs/AA-13 Topic 1 - Student Worksheet.pdf",
        M / "sheet-test-pdfs/BIO-21 Cellular Respiration Student Activity Sheet.pdf",
        M / "v9-test-assignments/10 MIT 18.01 Problem Set 1 (2006).pdf",
    ],
    "3-hard": [  # longer, dense: diagrams, graphs, tables, heavy math, multi-part questions
        M / "v9-test-assignments/12 MIT 8.01SC Problem Set 2.pdf",
        M / "v9-test-assignments/22 B1 Preliminary for Schools Reading Part 6.pdf",
        M / "v9-test-assignments/01 AP Calculus AB 2024 Free-Response.pdf",
    ],
}
# gemini-3.6-flash, USD per 1M tokens (margati-AI src/lib/gemini_cost.py; $1.50/$7.50 from 2027-01-01)
PRICE_IN, PRICE_OUT = 0.75, 3.75


def cost(stats: List[Dict[str, Any]]) -> float:
    i = sum(s["input_tokens"] for s in stats)
    o = sum(s["output_tokens"] + s["thinking_tokens"] for s in stats)
    return (i * PRICE_IN + o * PRICE_OUT) / 1e6


async def run_one(pdf: Path, level: str) -> Dict[str, Any]:
    data = pdf.read_bytes()
    t0 = time.perf_counter()
    try:
        middle = await GeminiLayout(thinking=level).middle_json(data)
        err = None
    except Exception as exc:  # noqa: BLE001
        middle, err = None, str(exc)
    wall = time.perf_counter() - t0
    stats = middle["_stats"] if middle else []
    pages = len(fitz.open(stream=data, filetype="pdf")) if data[:4] == b"%PDF" else 1
    return {
        "pdf": pdf.name, "level": level, "pages": pages, "wall_s": round(wall, 2), "error": err,
        "page_s_max": max((s["seconds"] for s in stats), default=None),
        "page_s_avg": round(sum(s["seconds"] for s in stats) / len(stats), 2) if stats else None,
        "retries": sum(s["attempts"] - 1 for s in stats),
        "blocks": sum(s["blocks"] for s in stats),
        "input_tokens": sum(s["input_tokens"] for s in stats),
        "output_tokens": sum(s["output_tokens"] for s in stats),
        "thinking_tokens": sum(s["thinking_tokens"] for s in stats),
        "cost_usd": round(cost(stats), 5),
        "retry_reasons": sorted({f.split(":")[0] for s in stats for f in s.get("failures", [])}),
        "brief_text_pages": sum(1 for s in stats if s.get("brief_text")),
        "_middle": middle,
    }


def notes(r: Dict[str, Any]) -> str:
    out = []
    if r.get("retry_reasons"):
        out.append("retried: " + ", ".join(r["retry_reasons"]))
    if r.get("brief_text_pages"):
        out.append(f"{r['brief_text_pages']} page(s) text from PDF layer")
    if r.get("error"):
        out.append("FAILED: " + r["error"])
    return "; ".join(out)


def summary(runs: List[Dict[str, Any]], levels: List[str], tiers: Dict[str, List[Path]]) -> str:
    out = ["# Gemini layout: thinking level vs time and cost", "",
           f"Model gemini-3.6-flash, prices ${PRICE_IN}/M in and ${PRICE_OUT}/M out (thinking billed as output). "
           "One document at a time, its pages in parallel. Wall = whole document, as v9 waits for it.", ""]
    out += ["## By tier", "", "| tier | level | pages | wall s (avg/doc) | s/page | thinking tok/page | blocks | $/page | $ total (3 docs) |",
            "|---|---|---|---|---|---|---|---|---|"]
    for tier in tiers:
        for lv in levels:
            rs = [r for r in runs if r["tier"] == tier and r["level"] == lv and not r["error"]]
            if not rs:
                continue
            pages = sum(r["pages"] for r in rs)
            out.append(f"| {tier} | {lv} | {pages} | {sum(r['wall_s'] for r in rs) / len(rs):.1f} | "
                       f"{sum(r['wall_s'] for r in rs) / pages:.1f} | {sum(r['thinking_tokens'] for r in rs) / pages:.0f} | "
                       f"{sum(r['blocks'] for r in rs)} | {sum(r['cost_usd'] for r in rs) / pages:.4f} | "
                       f"{sum(r['cost_usd'] for r in rs):.4f} |")
    out += ["", "## Every run", "", "| tier | pdf | pages | level | wall s | slowest page s | retries | blocks | in tok | out tok | thinking tok | $ | notes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        out.append(f"| {r['tier']} | {r['pdf']} | {r['pages']} | {r['level']} | {r['wall_s']} | {r['page_s_max']} | {r['retries']} | "
                   f"{r['blocks']} | {r['input_tokens']} | {r['output_tokens']} | {r['thinking_tokens']} | {r['cost_usd']:.4f} | {notes(r)} |")
    total = sum(r["cost_usd"] for r in runs)
    out += ["", f"Benchmark total: ${total:.4f} over {len(runs)} runs."]
    return "\n".join(out) + "\n"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="minimal,low,medium,high")
    ap.add_argument("--out", default=f"bench-results/{datetime.now():%Y%m%d-%H%M%S}")
    ap.add_argument("--dir", help="bench every PDF in this folder (one tier named after it) instead of TIERS")
    a = ap.parse_args()
    tiers = {Path(a.dir).name: sorted(p for p in Path(a.dir).iterdir() if p.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png", ".webp"))} if a.dir else TIERS
    levels = a.levels.split(",")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    runs: List[Dict[str, Any]] = []
    with open(out / "runs.jsonl", "w") as log:
        for tier, pdfs in tiers.items():
            for pdf in pdfs:
                for lv in levels:
                    r = await run_one(pdf, lv)
                    r["tier"] = tier
                    middle = r.pop("_middle")
                    if middle:
                        d = out / tier / pdf.stem; d.mkdir(parents=True, exist_ok=True)
                        (d / f"{lv}.middle.json").write_text(json.dumps(middle, ensure_ascii=False))
                    print(f"{tier} | {pdf.name} | {lv:7} | {r['pages']}p | {r['wall_s']:6.1f}s | "
                          f"think={r['thinking_tokens']} | ${r['cost_usd']:.4f} | {r['error'] or 'ok'}", flush=True)
                    log.write(json.dumps(r) + "\n"); log.flush()
                    runs.append(r)
    (out / "summary.md").write_text(summary(runs, levels, tiers))
    (out / "tiers.json").write_text(json.dumps({t: [str(p) for p in ps] for t, ps in tiers.items()}))
    print(f"wrote {out}/summary.md")


if __name__ == "__main__":
    asyncio.run(main())
