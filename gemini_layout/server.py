"""Drop-in stand-in for margati-mineru-service: same routes, same response shapes, Gemini underneath.

Point margati-AI at it with  V6_MINERU_BASE_URL=http://127.0.0.1:8010  and nothing else changes.

    GET  /, /health            health + queue stats (no auth)
    POST /tasks                async parse -> 202 {task_id, status, queued_ahead, status_url, result_url}
    GET  /tasks/{id}           {task_id, status: pending|processing|completed|failed, queued_ahead, error}
    GET  /tasks/{id}/result    200 result | 202 not ready | 409 failed | 404 unknown
    POST /file_parse           sync parse, same result body

Result body: {task_id, status, backend, file_names: [stem], results: {stem: {middle_json: {...}}}}
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .layout import GeminiLayout

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
log = logging.getLogger("gemini_layout.server")

TOKEN = (os.environ.get("GEMINI_LAYOUT_API_TOKEN") or os.environ.get("MINERU_API_TOKEN") or "").strip()
MAX_DOCS = int(os.environ.get("GEMINI_LAYOUT_MAX_CONCURRENT_DOCS", "3"))
RETENTION_S = float(os.environ.get("GEMINI_LAYOUT_RESULT_RETENTION_S", "1800"))

app = FastAPI(title="Gemini layout (MinerU-compatible)", docs_url=None, redoc_url=None)
_engine: Optional[GeminiLayout] = None
_doc_sem = asyncio.Semaphore(MAX_DOCS)
_tasks: Dict[str, Dict[str, Any]] = {}


def engine() -> GeminiLayout:
    global _engine
    if _engine is None:
        _engine = GeminiLayout()
    return _engine


def auth(request: Request) -> None:
    if TOKEN and request.headers.get("authorization", "") != f"Bearer {TOKEN}":
        raise HTTPException(status_code=401, detail="Unauthorized")


def _gc() -> None:
    now = time.time()
    for tid in [t for t, v in _tasks.items() if v.get("done_at") and now - v["done_at"] > RETENTION_S]:
        _tasks.pop(tid, None)


def _queued_ahead(task_id: str) -> int:
    me = _tasks.get(task_id)
    if not me or me["status"] != "pending":
        return 0
    return sum(1 for t in _tasks.values() if t["status"] == "pending" and t["created"] < me["created"])


Doc = Tuple[str, bytes]


async def _read(files: List[UploadFile]) -> List[Doc]:
    return [(f.filename or "document.pdf", await f.read()) for f in files]


async def _parse(docs: List[Doc], start: int, end: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    names: List[str] = []
    for filename, data in docs:
        stem = Path(filename).stem or "document"
        if not data.startswith(b"%PDF") and not data[:3] == b"\xff\xd8\xff" and not data[:8] == b"\x89PNG\r\n\x1a\n" \
                and not (data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
            raise ValueError(f"{filename}: send a PDF, JPEG, PNG or WEBP")
        t0 = time.perf_counter()
        middle = await engine().middle_json(data, start, end)
        log.info("parsed %s | pages=%d | %.1fs", stem, len(middle["pdf_info"]), time.perf_counter() - t0)
        out[stem] = {"middle_json": middle}
        names.append(stem)
    return {"file_names": names, "results": out}


async def _run(task_id: str, docs: List[Doc], start: int, end: int) -> None:
    task = _tasks[task_id]
    try:
        async with _doc_sem:
            task["status"] = "processing"
            task.update(await _parse(docs, start, end))
            task["status"] = "completed"
    except Exception as exc:  # noqa: BLE001
        log.exception("task %s failed", task_id)
        task["status"], task["error"] = "failed", str(exc)
    finally:
        task["done_at"] = time.time()


def _result_body(task_id: str, task: Dict[str, Any]) -> Dict[str, Any]:
    return {"task_id": task_id, "status": task["status"], "backend": "gemini-layout",
            "file_names": task.get("file_names", []), "results": task.get("results", {})}


@app.get("/")
@app.get("/health")
async def health() -> Dict[str, Any]:
    _gc()
    return {
        "status": "healthy", "backend": "gemini-layout", "model": engine().model,
        "max_concurrent_requests": MAX_DOCS,
        "processing_tasks": sum(1 for t in _tasks.values() if t["status"] == "processing"),
        "queued_tasks": sum(1 for t in _tasks.values() if t["status"] == "pending"),
    }


@app.post("/tasks", status_code=202, dependencies=[Depends(auth)])
async def submit(request: Request, files: List[UploadFile] = File(...),
                 start_page_id: int = Form(0), end_page_id: int = Form(99999)) -> Dict[str, Any]:
    _gc()
    docs = await _read(files)  # read now: the upload is closed once this request returns
    task_id = str(uuid.uuid4())
    _tasks[task_id] = {"status": "pending", "created": time.time(), "error": None}
    _tasks[task_id]["job"] = asyncio.create_task(_run(task_id, docs, start_page_id, end_page_id))  # keep a reference
    base = str(request.base_url).rstrip("/")
    return {"task_id": task_id, "status": "pending", "queued_ahead": _queued_ahead(task_id),
            "status_url": f"{base}/tasks/{task_id}", "result_url": f"{base}/tasks/{task_id}/result",
            "message": "Task submitted successfully"}


@app.get("/tasks/{task_id}", dependencies=[Depends(auth)])
async def status(task_id: str) -> Dict[str, Any]:
    task = _tasks.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"task_id": task_id, "status": task["status"], "queued_ahead": _queued_ahead(task_id), "error": task.get("error")}


@app.get("/tasks/{task_id}/result", dependencies=[Depends(auth)])
async def result(task_id: str) -> JSONResponse:
    task = _tasks.get(task_id)
    if task is None:
        return JSONResponse({"detail": "Task not found"}, status_code=404)
    if task["status"] == "failed":
        return JSONResponse({"task_id": task_id, "status": "failed", "error": task.get("error")}, status_code=409)
    if task["status"] != "completed":
        return JSONResponse({"task_id": task_id, "status": task["status"]}, status_code=202)
    return JSONResponse(_result_body(task_id, task))


@app.post("/file_parse", dependencies=[Depends(auth)])
async def file_parse(files: List[UploadFile] = File(...),
                     start_page_id: int = Form(0), end_page_id: int = Form(99999)) -> JSONResponse:
    task_id = str(uuid.uuid4())
    try:
        async with _doc_sem:
            body = await _parse(await _read(files), start_page_id, end_page_id)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"task_id": task_id, "status": "failed", "error": str(exc)}, status_code=409)
    return JSONResponse({"task_id": task_id, "status": "completed", "backend": "gemini-layout", **body})

