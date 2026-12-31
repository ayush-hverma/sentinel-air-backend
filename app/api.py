"""FastAPI routes only. No business logic lives here."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse

from app.schemas import (
    AlertResponse,
    AskRequest,
    AskResponse,
    EventResponse,
    FrameResponse,
    HealthResponse,
    JobCreatedResponse,
    JobStatusResponse,
    PoliciesResponse,
    SampleClipResponse,
    SummaryResponse,
    TextFramesRequest,
)
from pipeline.ingest import MAX_UPLOAD_SIZE_BYTES, IngestError
from pipeline.runner import PipelineContext

router = APIRouter(prefix="/api")


def _ctx(request: Request) -> PipelineContext:
    return request.app.state.pipeline


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(**_ctx(request).get_health())


@router.get("/policies", response_model=PoliciesResponse)
def policies(request: Request) -> PoliciesResponse:
    return PoliciesResponse(**_ctx(request).get_policies())


@router.get("/clips", response_model=list[SampleClipResponse])
def list_clips(request: Request) -> list[SampleClipResponse]:
    return [SampleClipResponse(**c) for c in _ctx(request).get_sample_clips()]


@router.post("/clips", response_model=JobCreatedResponse, status_code=202)
async def upload_clip(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    zone: str = Form(...),
    start_time: str = Form(...),
) -> JobCreatedResponse:
    ctx = _ctx(request)
    filename = file.filename or "upload.mp4"
    if not filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 video files are supported.")

    try:
        clean_start = ctx.validate_start_time(start_time)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid start_time ISO format: {exc}") from exc

    clip_id = f"upload_{uuid.uuid4().hex[:8]}"
    dest = ctx.uploads_dir / f"{clip_id}.mp4"
    size = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_SIZE_BYTES:
                    raise HTTPException(status_code=400, detail="Uploaded file exceeds the 20 MB limit.")
                out.write(chunk)
        ctx.validate_upload_file(dest)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except IngestError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = ctx.create_job(kind="upload", clip_id=clip_id)
    background_tasks.add_task(
        ctx.run_uploaded_clip_job,
        job.id,
        clip_id,
        Path(dest),
        zone.strip().lower(),
        clean_start,
    )
    return JobCreatedResponse(job_id=job.id, clip_id=clip_id, status=job.status)


@router.post("/clips/{clip_id}/run", response_model=JobCreatedResponse, status_code=202)
def run_sample_clip(
    clip_id: str,
    request: Request,
    background_tasks: BackgroundTasks,
    refresh: bool = Query(default=False),
) -> JobCreatedResponse:
    ctx = _ctx(request)
    if not ctx.find_sample_clip(clip_id):
        raise HTTPException(status_code=404, detail=f"Sample clip '{clip_id}' not found.")

    job = ctx.create_job(kind="sample", clip_id=clip_id)
    background_tasks.add_task(ctx.run_sample_clip_job, job.id, clip_id, refresh)
    return JobCreatedResponse(job_id=job.id, clip_id=clip_id, status=job.status)


@router.post("/text-frames", response_model=JobCreatedResponse, status_code=202)
def run_text_frames(
    body: TextFramesRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> JobCreatedResponse:
    ctx = _ctx(request)
    try:
        clean_start = ctx.validate_start_time(body.start_time)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid start_time ISO format: {exc}") from exc

    clip_id = (body.clip_id or f"text_{uuid.uuid4().hex[:8]}").strip()
    job = ctx.create_job(kind="text", clip_id=clip_id)
    background_tasks.add_task(
        ctx.run_text_frames_job,
        job.id,
        clip_id,
        body.zone.strip().lower(),
        clean_start,
        [f.model_dump() for f in body.frames],
    )
    return JobCreatedResponse(job_id=job.id, clip_id=clip_id, status=job.status)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str, request: Request) -> JobStatusResponse:
    job = _ctx(request).get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return JobStatusResponse(**job)


@router.get("/frames", response_model=list[FrameResponse])
def list_frames(
    request: Request,
    obj: str | None = Query(default=None, alias="object"),
    zone: str | None = Query(default=None),
    from_ts: str | None = Query(default=None, alias="from"),
    to_ts: str | None = Query(default=None, alias="to"),
) -> list[FrameResponse]:
    rows = _ctx(request).store.query_frames(obj=obj, zone=zone, from_ts=from_ts, to_ts=to_ts)
    return [
        FrameResponse(**row, has_image=bool(row.get("image_path") and Path(str(row["image_path"])).exists()))
        for row in rows
    ]


@router.get("/frames/{frame_id}", response_model=FrameResponse)
def get_frame(frame_id: int, request: Request) -> FrameResponse:
    row = _ctx(request).store.get_frame(frame_id)
    if not row:
        raise HTTPException(status_code=404, detail=f"Frame {frame_id} not found.")
    return FrameResponse(
        **row,
        has_image=bool(row.get("image_path") and Path(str(row["image_path"])).exists()),
    )


@router.get("/frames/{frame_id}/image")
def get_frame_image(frame_id: int, request: Request) -> FileResponse:
    path = _ctx(request).resolve_safe_image_path(frame_id)
    if not path:
        raise HTTPException(status_code=404, detail=f"Image for frame {frame_id} not found.")
    return FileResponse(str(path), media_type="image/jpeg")


@router.get("/events", response_model=list[EventResponse])
def list_events(request: Request) -> list[EventResponse]:
    rows = _ctx(request).store.list_events()
    return [
        EventResponse(
            **{k: v for k, v in e.items() if k != "image_path"},
            has_image=bool(e.get("image_path") and Path(str(e["image_path"])).exists()),
        )
        for e in rows
    ]


@router.get("/alerts", response_model=list[AlertResponse])
def list_alerts(request: Request) -> list[AlertResponse]:
    return [AlertResponse(**a) for a in _ctx(request).store.list_alerts()]


@router.get("/summary", response_model=SummaryResponse)
def get_summary(request: Request) -> SummaryResponse:
    return SummaryResponse(**_ctx(request).get_summary())


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    return AskResponse(**_ctx(request).ask(body.question))
