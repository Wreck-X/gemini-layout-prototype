# gemini-layout-prototype

A Gemini stand-in for **margati-mineru-service**. It serves the same API (`/tasks`, `/tasks/{id}`,
`/tasks/{id}/result`, `/file_parse`, `/health`) and returns the same `middle_json` shape, but Gemini
finds the layout blocks instead of MinerU's VLM. margati-AI needs **no code changes**: point it at this
service and v9 (and v6–v8, which use the same client) run every other stage exactly as before.

## How it works

1. Each PDF page is rendered at 2000 px (long side) with PyMuPDF.
2. Pages go to Gemini in parallel (`gemini-3.6-flash` by default). For each page it returns the
   blocks in reading order: MinerU type names, `box_2d`, text (LaTeX for math, HTML for tables)
   and a `group` id (a figure or table with its caption, or the items of one list).
3. The boxes are converted to PDF points. On pages with a text layer, each text block's box is
   **tightened to the PDF words inside it**, so the edges are exact even when Gemini's box is a
   little loose. Image and table bodies keep Gemini's box.
4. The output is written in MinerU's shape: `pdf_info[].{page_idx, page_size, preproc_blocks,
   para_blocks, discarded_blocks}`. Groups become `image`, `table`, `list` and `code` containers,
   headers and footers go into `discarded_blocks`, and `index` is the reading order.

## Run

```bash
# uses margati-AI's venv (it already has fitz, google-genai, fastapi, uvicorn)
cd gemini-layout-prototype
export MARGATI_AI_CONFIG=../margati-AI/config.toml     # or GEMINI_API_KEY=...
../margati-AI/.venv/bin/python -m uvicorn gemini_layout.server:app --port 8010
```

Then run margati-AI with:

```bash
V6_MINERU_BASE_URL=http://127.0.0.1:8010
```

If `GEMINI_LAYOUT_API_TOKEN` (or `MINERU_API_TOKEN`) is set, the service requires
`Authorization: Bearer <token>` (margati-AI already sends `MINERU_API_TOKEN`).

## CLI (no server)

```bash
P=../margati-AI/.venv/bin/python
$P cli.py parse doc.pdf -o out/                           # middle.json, v9_blocks.json, page-N.png overlays
$P cli.py draw doc.pdf some_middle.json -o out/           # overlay any middle.json (also stage1_mineru_raw.json dumps)
$P cli.py compare doc.pdf gemini.json mineru.json -o out/ # Gemini | MinerU side by side
```

`v9_blocks.json` is margati-AI's own `blocks_from_middle` output, exactly what v9's identification
stage sees.

## Settings

| Env | Default | |
|---|---|---|
| `GEMINI_LAYOUT_MODEL` | `GEMINI_MODEL_FLASH` → `gemini-3.6-flash` | model |
| `GEMINI_LAYOUT_THINKING` | `low` | `minimal` / `low` / `medium` / `high` / `off` |
| `GEMINI_LAYOUT_SNAP` | `1` | tighten text boxes to the PDF text layer |
| `GEMINI_LAYOUT_LONG_SIDE` | `2000` | render size in px |
| `GEMINI_LAYOUT_PAGE_CONCURRENCY` | `8` | Gemini calls in flight per process |
| `GEMINI_LAYOUT_MAX_CONCURRENT_DOCS` | `3` | docs parsed at once (others wait as `pending`) |
| `GEMINI_LAYOUT_RETRIES` | `3` | per-page retries (API errors and bad JSON) |
| `GEMINI_LAYOUT_TIMEOUT_MS` | `180000` | per-page request timeout |
| `GEMINI_LAYOUT_RESULT_RETENTION_S` | `1800` | how long finished tasks are kept |

## Prototype limits

- PDF input only (MinerU also takes images and Office files).
- Tasks are held in memory: one process, and tasks are lost on restart.
- Scanned PDFs have no text layer, so their boxes are Gemini's own, with no snapping.
- Snapping is skipped on rotated pages.
- `image_path` is empty: no figure crops are produced. v9 renders the pages itself, so it doesn't need them.
