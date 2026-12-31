"""FastAPI application entry point. Serves the built frontend in production."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api import router as api_router
from pipeline.runner import PipelineContext, REPO_ROOT

FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"


def _load_dotenv() -> None:
    """Load simple KEY=VALUE lines from .env files without adding a new dependency.

    Real environment variables always take precedence (uses setdefault).
    """
    for env_path in (REPO_ROOT / "backend" / ".env", REPO_ROOT / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export ") :].strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)


_load_dotenv()


def create_app(context: PipelineContext | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        ctx = context or PipelineContext()
        ctx.rebuild_from_cache()
        app.state.pipeline = ctx
        yield

    app = FastAPI(
        title="Drone Security Analyst Agent",
        version="1.0.0",
        lifespan=lifespan,
    )

    # Allow split deployments (Netlify frontend + Render backend).
    raw_origins = os.getenv("CORS_ORIGINS", "").strip()
    if raw_origins:
        origins = [o.strip().rstrip("/") for o in raw_origins.split(",") if o.strip()]
    else:
        origins = ["https://sentinel-air.netlify.app"]

    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    app.include_router(api_router)

    if FRONTEND_DIST.exists():
        assets_dir = FRONTEND_DIST / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found.")
            candidate = (FRONTEND_DIST / full_path).resolve()
            if (
                full_path
                and FRONTEND_DIST.resolve() in candidate.parents
                and candidate.is_file()
            ):
                return FileResponse(str(candidate))
            index_file = FRONTEND_DIST / "index.html"
            if index_file.is_file():
                return FileResponse(str(index_file))
            raise HTTPException(status_code=404, detail="Frontend build not found.")

    return app


app = create_app()
