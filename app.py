"""FastAPI application and lightweight web UI for the local RAG knowledge base."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import Settings, get_settings
from query_engine import RAGEngine
from rag.embeddings import Embedder
from rag.indexing import IndexManager
from rag.llm import LLMClient
from rag.loader import SUPPORTED_EXTENSIONS

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    use_llm: bool = True


class SourceOut(BaseModel):
    source_id: str
    chunk_id: str
    file_name: str
    page_number: int
    source_path: str
    citation: str
    similarity: float
    fusion_score: float
    excerpt: str


class AskResponse(BaseModel):
    question: str
    answer: str
    insufficient: bool
    mode: str
    retrieved: int
    threshold: float
    latency_ms: float
    sources: list[SourceOut]


def _engine(request: Request) -> RAGEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine is not ready")
    return engine


def _safe_filename(filename: str | None) -> str:
    raw_name = Path((filename or "").replace("\\", "/")).name.strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw_name).strip(" .")
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid file name")
    if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Allowed: {supported}",
        )
    stem = Path(name).stem.upper()
    if stem in _WINDOWS_RESERVED:
        name = f"_{name}"
    return name


def _write_upload(upload: UploadFile, destination: Path, max_bytes: int) -> int:
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.uploading"
    )
    size = 0
    try:
        with temporary.open("wb") as handle:
            while True:
                block = upload.file.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                if size > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            f"{destination.name} exceeds the "
                            f"{max_bytes // (1024 * 1024)} MB upload limit"
                        ),
                    )
                handle.write(block)
        temporary.replace(destination)
        return size
    finally:
        upload.file.close()
        temporary.unlink(missing_ok=True)


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    index: IndexManager | None = None,
    llm_client: LLMClient | None = None,
    enable_llm: bool = True,
) -> FastAPI:
    app_settings = settings or get_settings()
    app_settings.ensure_directories()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.engine = RAGEngine(
            app_settings,
            embedder=embedder,
            index=index,
            llm_client=llm_client,
            enable_llm=enable_llm,
        )
        logger.info(
            "RAG app ready (collection=%s, llm=%s)",
            app_settings.collection_name,
            app_settings.llm_provider if enable_llm else "none",
        )
        try:
            yield
        finally:
            engine = getattr(application.state, "engine", None)
            if engine is not None:
                engine.index.close()
            logger.info("RAG app shutting down")

    app = FastAPI(
        title="Local RAG Knowledge Base",
        description=(
            "Local document ingestion and citation-grounded question answering."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = app_settings

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "camera=(), microphone=(), geolocation=()"
        )
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' data:; "
            "style-src 'self'; "
            "script-src 'self'; "
            "connect-src 'self'; "
            "font-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception):
        logger.exception("Unhandled error for %s", request.url.path)
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error"}
        )

    @app.get("/", include_in_schema=False)
    async def index_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        engine = _engine(request)
        stats = await asyncio.to_thread(engine.index.stats)
        return {
            "status": "ok",
            "documents": stats["documents"],
            "chunks": stats["chunks"],
            "embedding_model": app_settings.embedding_model,
            "llm_provider": app_settings.llm_provider if enable_llm else "none",
            "min_similarity": app_settings.min_similarity,
        }

    @app.get("/api/health/llm")
    async def llm_health(request: Request) -> dict[str, Any]:
        engine = _engine(request)
        if engine.llm is None:
            return {
                "ok": True,
                "provider": "none",
                "model": None,
                "detail": "LLM disabled; cited extractive answers only",
            }
        return await asyncio.to_thread(engine.llm.health)

    @app.get("/api/stats")
    async def stats(request: Request) -> dict[str, Any]:
        engine = _engine(request)
        payload = await asyncio.to_thread(engine.index.stats)
        payload.update(
            {
                "docs_dir": str(app_settings.docs_dir),
                "min_similarity": app_settings.min_similarity,
                "top_k": app_settings.top_k,
                "llm_provider": (
                    app_settings.llm_provider if enable_llm else "none"
                ),
                "embedding_model": app_settings.embedding_model,
                "max_upload_mb": app_settings.max_upload_mb,
            }
        )
        return payload

    @app.post("/api/ask", response_model=AskResponse)
    async def ask(payload: AskRequest, request: Request) -> AskResponse:
        engine = _engine(request)
        try:
            result = await asyncio.to_thread(
                engine.answer,
                payload.question,
                top_k=payload.top_k,
                use_llm=payload.use_llm,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return AskResponse(**result.to_dict())

    @app.post("/api/upload")
    async def upload(
        request: Request,
        files: list[UploadFile] = File(...),
    ) -> dict[str, Any]:
        engine = _engine(request)
        uploads = [item for item in files if item.filename]
        if not uploads:
            raise HTTPException(status_code=400, detail="No files provided")

        names = [_safe_filename(item.filename) for item in uploads]
        if len(set(names)) != len(names):
            raise HTTPException(
                status_code=400,
                detail="Duplicate file names in one upload",
            )

        max_bytes = app_settings.max_upload_mb * 1024 * 1024
        saved: list[dict[str, Any]] = []
        for upload_file, name in zip(uploads, names):
            destination = app_settings.docs_dir / name
            size = await asyncio.to_thread(
                _write_upload, upload_file, destination, max_bytes
            )
            saved.append({"file_name": name, "size_bytes": size})

        report = await asyncio.to_thread(engine.index.sync)
        engine.refresh()
        return {"uploaded": saved, "ingest": report.to_dict()}

    @app.post("/api/reindex")
    async def reindex(request: Request, force: bool = False) -> dict[str, Any]:
        engine = _engine(request)
        report = await asyncio.to_thread(engine.index.sync, force=force)
        engine.refresh()
        return {"ingest": report.to_dict()}

    @app.delete("/api/documents/{source_path:path}")
    async def delete_document(
        source_path: str, request: Request
    ) -> dict[str, Any]:
        engine = _engine(request)
        docs_root = app_settings.docs_dir.resolve()
        candidate = (docs_root / source_path).resolve()
        try:
            candidate.relative_to(docs_root)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="Invalid document path"
            ) from exc
        if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400, detail="Unsupported document type"
            )
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="Document not found")

        candidate.unlink()
        report = await asyncio.to_thread(engine.index.sync)
        engine.refresh()
        return {
            "deleted": candidate.relative_to(docs_root).as_posix(),
            "ingest": report.to_dict(),
        }

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local RAG web app")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    host = args.host or settings.host
    port = args.port or settings.port

    if args.reload:
        uvicorn.run(
            "app:app",
            host=host,
            port=port,
            reload=True,
            log_level=settings.log_level.lower(),
        )
    else:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level=settings.log_level.lower(),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
