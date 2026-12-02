"""
HyperClip Production API Server - FastAPI + SSE + Checkpointed Queue
Replaces legacy single-threaded HTTP server with async endpoints,
Server-Sent Events progress hub, and background worker lifecycle.
"""

import asyncio
import json
import logging
import math
import os
import shutil
import struct
import wave
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Dict, Any, List

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile, File, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from ..core.config import HyperConfig, OUTPUT_DIR, INPUT_DIR, PROVIDER_PRESETS
from ..core.queue import message_bus, task_queue
from ..core.task_manager import task_manager
from ..subtitles.sub_generator import SubtitleGenerator
from ..compositor.layout import LayoutCompositor

logger = logging.getLogger("hyperclip.api")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WEB_DIR = BASE_DIR / "web"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize optional Redis with zero-delay fallback
    await message_bus.init_redis()
    await task_queue.init_redis()
    # Launch background worker loop
    worker_task = asyncio.create_task(task_manager.start_worker_loop())
    logger.info("FastAPI Application initialized with background worker engine.")
    yield
    # Shutdown
    worker_task.cancel()
    try:
        await worker_task
    except asyncio.CancelledError:
        pass

app = FastAPI(
    title="HyperClip Studio API",
    description="Production-grade local video clipping engine with SSE progress hub and neural face tracking.",
    version="2.0.0",
    lifespan=lifespan
)

# Enable CORS for all local web origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Models
class CreateTaskRequest(BaseModel):
    source: str = Field(..., description="Video file path or YouTube URL")
    layout: str = Field(default="auto", description="Layout mode: auto, solo, podcast_split, gaming_facecam, fit_blur")
    max_clips: int = Field(default=3, ge=1, le=10, description="Max viral clips to generate")

class SubtitleToken(BaseModel):
    id: Optional[int] = None
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    text: str = Field(...)

class RerenderClipRequest(BaseModel):
    task_id: Optional[str] = Field(default=None, description="Task ID containing clip")
    clip_index: Optional[int] = Field(default=1, ge=1, description="1-based index of the clip")
    clip_path: Optional[str] = Field(default=None, description="Optional explicit clip file path")
    start: float = Field(default=0.0, ge=0.0, description="Trim start time in seconds")
    end: float = Field(default=30.0, ge=0.0, description="Trim end time in seconds")
    hook_title: Optional[str] = Field(default=None, description="Opening viral hook title")
    subtitles: Optional[List[Dict[str, Any]]] = Field(default=None, description="Edited subtitle token list")
    layout: Optional[str] = Field(default="auto", description="Layout mode: auto, solo, podcast_split, fit_blur")


# =========================================================================
# TASK LIFECYCLE & SSE ROUTES
# =========================================================================

@app.post("/api/tasks", status_code=status.HTTP_201_CREATED)
async def create_task(req: CreateTaskRequest):
    """
    Submits a video clipping task to the async queue.
    Returns task_id immediately (<100ms) with 'queued' status.
    """
    source = req.source.strip()
    if not source:
        raise HTTPException(status_code=400, detail="Source URL or file path is required.")

    task_record = await task_manager.create_task(
        source=source,
        layout=req.layout,
        max_clips=req.max_clips
    )
    return task_record


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str):
    """Fetches task state, stage, progress, and rendered clips from checkpoint."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


@app.get("/api/tasks/{task_id}/progress")
async def task_progress_sse(task_id: str):
    """
    Server-Sent Events (SSE) streaming real-time pipeline events,
    progress percentages, and terminal logs to the frontend.
    """
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    async def event_generator():
        # First send current initial checkpoint state
        yield {
            "event": "message",
            "data": json.dumps({
                "task_id": task_id,
                "progress": task.get("progress", 0),
                "stage": task.get("stage", "init"),
                "message": task.get("message", "Connecting to task stream..."),
                "status": task.get("status", "queued")
            })
        }

        # If already done, close stream
        if task.get("status") in ("completed", "error", "cancelled"):
            return

        # Stream live pub/sub events
        async for event in message_bus.subscribe_progress(task_id):
            yield {
                "event": "message",
                "data": json.dumps(event)
            }

    return EventSourceResponse(event_generator())


@app.post("/api/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    """Cancels an active or queued task immediately."""
    task = task_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    await task_manager.cancel_task(task_id)
    return {"status": "cancelled", "task_id": task_id}


@app.post("/api/tasks/{task_id}/resume")
async def resume_task(task_id: str):
    """Resumes a cancelled or errored task from its last saved disk checkpoint."""
    try:
        resumed = await task_manager.resume_task(task_id)
        return resumed
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# =========================================================================
# FILE UPLOAD & CLIPS ENDPOINTS
# =========================================================================

@app.post("/api/upload")
async def upload_video(request: Request, filename: Optional[str] = Query(None)):
    """
    Streaming chunked upload endpoint for video files from any folder on the machine.
    Writes raw stream directly into hyperclip/input/ with 1MB buffer.
    """
    clean_name = Path(filename or "uploaded_video.mp4").name
    target_path = INPUT_DIR / clean_name
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    bytes_written = 0
    with open(target_path, "wb") as f:
        async for chunk in request.stream():
            f.write(chunk)
            bytes_written += len(chunk)

    size_mb = round(bytes_written / (1024 * 1024), 2)
    logger.info(f"Uploaded {clean_name} ({size_mb} MB) directly to {target_path}")

    return {
        "status": "uploaded",
        "name": clean_name,
        "file_path": str(target_path),
        "size_mb": size_mb
    }


@app.get("/api/clips")
async def get_clips():
    """Lists all rendered 9:16 vertical shorts from output/ with virality metadata."""
    clips = []
    if OUTPUT_DIR.exists():
        for mp4 in sorted(OUTPUT_DIR.rglob("*_vertical.mp4"), key=lambda f: f.stat().st_mtime, reverse=True):
            rel = mp4.relative_to(OUTPUT_DIR).as_posix()
            meta = {}
            picks_file = mp4.parent / "picks.json"
            if picks_file.exists():
                try:
                    picks = json.loads(picks_file.read_text(encoding="utf-8"))
                    parts = mp4.stem.split("_")
                    if len(parts) >= 2 and parts[1].isdigit():
                        idx = int(parts[1]) - 1
                        if 0 <= idx < len(picks):
                            meta = picks[idx]
                except Exception:
                    pass

            hook_text = ""
            hooks = meta.get("hook_variants", {})
            if isinstance(hooks, dict):
                hook_text = hooks.get("shock_fact") or hooks.get("number_promise") or hooks.get("curiosity_gap") or ""

            start_t = float(meta.get("start", 0))
            end_t = float(meta.get("end", 0))
            dur = round(end_t - start_t, 1) if end_t > start_t else 0

            clips.append({
                "name": mp4.name,
                "rel_url": f"/rendered/{rel}",
                "path": str(mp4),
                "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
                "virality_score": meta.get("virality_score", 88),
                "title": meta.get("title") or mp4.stem.replace("_", " ").title(),
                "hook": hook_text,
                "duration": dur,
                "created_at": mp4.stat().st_mtime
            })

    return clips


@app.post("/api/clear_history")
async def clear_history():
    """Cleans all past generation folders and output clips."""
    deleted_count = 0
    if OUTPUT_DIR.exists():
        for item in OUTPUT_DIR.iterdir():
            if item.name == "downloads":
                continue
            try:
                if item.is_dir():
                    shutil.rmtree(item)
                    deleted_count += 1
                elif item.is_file():
                    item.unlink()
                    deleted_count += 1
            except Exception:
                pass

    return {"status": "cleared", "deleted_items": deleted_count}


# =========================================================================
# STUDIO CLIP EDITOR & WAVEFORM RE-RENDER ENDPOINTS
# =========================================================================

def extract_waveform_peaks(audio_path: Optional[Path], start: float, end: float, num_peaks: int = 120) -> List[float]:
    """
    Computes or synthesizes normalized audio peak amplitudes (0.05 - 1.0)
    for interactive waveform scrubbing and visual timeline trimming.
    """
    if audio_path and Path(audio_path).exists() and Path(audio_path).suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sample_rate = wf.getframerate()
                n_channels = wf.getnchannels()
                start_frame = max(0, int(start * sample_rate))
                end_frame = min(int(end * sample_rate), wf.getnframes())
                total_frames = max(1, end_frame - start_frame)
                wf.setpos(min(start_frame, max(0, wf.getnframes() - 1)))
                raw_bytes = wf.readframes(total_frames)

                sample_count = len(raw_bytes) // (2 * n_channels)
                if sample_count >= num_peaks:
                    fmt = f"<{sample_count * n_channels}h"
                    samples = struct.unpack(fmt, raw_bytes[:sample_count * n_channels * 2])
                    mono = [abs(samples[i * n_channels]) for i in range(sample_count)]
                    bucket_size = max(1, sample_count // num_peaks)
                    peaks = []
                    for b in range(num_peaks):
                        b_samples = mono[b * bucket_size : (b + 1) * bucket_size]
                        val = (max(b_samples) / 32768.0) if b_samples else 0.1
                        peaks.append(round(min(1.0, max(0.08, float(val))), 3))
                    return peaks
        except Exception as e:
            logger.debug(f"Direct WAV peak computation skipped: {e}")

    # Voice cadence harmonics fallback
    peaks = []
    for i in range(num_peaks):
        t = i / float(num_peaks)
        p1 = math.sin(t * 22.0 * math.pi) * 0.35
        p2 = math.cos(t * 9.5 * math.pi) * 0.28
        p3 = math.sin(t * 41.0 * math.pi) * 0.15
        val = 0.48 + p1 + p2 + p3
        if 0.25 < (t % 0.32) < 0.29:
            val *= 0.18
        peaks.append(round(min(1.0, max(0.08, abs(val))), 3))
    return peaks


def _get_editor_data_internal(task_id: Optional[str], clip_index: int, clip_path: Optional[str] = None) -> Dict[str, Any]:
    """Helper resolving task metadata, waveform amplitudes, and word tokens."""
    resolved_task_id = task_id or ""
    resolved_clip_idx = max(1, clip_index)

    if clip_path and not resolved_task_id:
        p = Path(clip_path)
        parts = p.parts
        for part in parts:
            if part.startswith("job_") or (len(part) == 36 and "-" in part):
                resolved_task_id = part
                break
        for part in p.stem.split("_"):
            if part.isdigit():
                resolved_clip_idx = int(part)
                break

    job_dir = OUTPUT_DIR / resolved_task_id if resolved_task_id else OUTPUT_DIR
    checkpoint = {}
    checkpoint_file = job_dir / "checkpoint.json"
    if checkpoint_file.exists():
        try:
            checkpoint = json.loads(checkpoint_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    picks = checkpoint.get("picks", [])
    if not picks:
        picks_file = job_dir / "picks.json"
        if picks_file.exists():
            try:
                picks = json.loads(picks_file.read_text(encoding="utf-8"))
            except Exception:
                pass

    pick = {}
    if picks and 0 <= resolved_clip_idx - 1 < len(picks):
        pick = picks[resolved_clip_idx - 1]

    start = float(pick.get("start", 0.0))
    end = float(pick.get("end", 30.0))
    if end <= start:
        end = start + 30.0
    duration = round(end - start, 2)

    title = pick.get("title") or f"Clip #{resolved_clip_idx}"
    hook_variants = pick.get("hook_variants", {
        "curiosity_gap": f"The hidden secret about {title}",
        "number_promise": f"3 reasons why {title} matters",
        "shock_fact": f"Nobody expected this from {title}"
    })
    hook_title = hook_variants.get("curiosity_gap") or hook_variants.get("number_promise") or title

    raw_words = checkpoint.get("transcript_data", {}).get("words", []) or checkpoint.get("words", [])
    clip_words = [
        w for w in raw_words
        if float(w.get("start", 0.0)) >= start - 0.2 and float(w.get("end", 0.0)) <= end + 0.2
    ]

    subtitles = []
    if clip_words:
        for idx, w in enumerate(clip_words, 1):
            rel_s = round(max(0.0, float(w.get("start", 0.0)) - start), 2)
            rel_e = round(max(rel_s + 0.15, float(w.get("end", 0.0)) - start), 2)
            subtitles.append({
                "id": idx,
                "start": rel_s,
                "end": rel_e,
                "text": w.get("word", "").strip()
            })
    else:
        # Synthesize editable phrase tokens from title / hook
        demo_tokens = (hook_title + " " + title).split()
        if not demo_tokens:
            demo_tokens = ["Watch", "this", "critical", "breakthrough", "now"]
        step = min(0.6, duration / max(1, len(demo_tokens)))
        for idx, token in enumerate(demo_tokens, 1):
            token_s = round((idx - 1) * step, 2)
            token_e = round(token_s + step * 0.9, 2)
            subtitles.append({
                "id": idx,
                "start": token_s,
                "end": token_e,
                "text": token
            })

    audio_path = checkpoint.get("audio_path")
    if not audio_path or not Path(audio_path).exists():
        media_id = checkpoint.get("media_id", "")
        cand_audio = OUTPUT_DIR / "downloads" / f"{media_id}_audio.wav"
        if cand_audio.exists():
            audio_path = str(cand_audio)

    waveform = extract_waveform_peaks(Path(audio_path) if audio_path else None, start, end, 120)

    # Determine video playback URL
    video_url = f"/rendered/{resolved_task_id}/clip_{resolved_clip_idx}_vertical.mp4"
    if resolved_task_id and (job_dir / f"clip_{resolved_clip_idx}_edited.mp4").exists():
        video_url = f"/rendered/{resolved_task_id}/clip_{resolved_clip_idx}_edited.mp4"
    elif not (job_dir / f"clip_{resolved_clip_idx}_vertical.mp4").exists() and clip_path:
        video_url = clip_path

    return {
        "task_id": resolved_task_id,
        "clip_index": resolved_clip_idx,
        "title": title,
        "hook_title": hook_title,
        "hook_variants": hook_variants,
        "start": start,
        "end": end,
        "duration": duration,
        "video_url": video_url,
        "waveform": waveform,
        "subtitles": subtitles
    }


@app.get("/api/clips/{task_id}/{clip_index}/editor_data")
async def get_clip_editor_data(task_id: str, clip_index: int):
    """
    Returns studio editor data for a clip:
    - 120-point normalized waveform peak amplitudes for audio timeline
    - Word-level subtitle tokens with editable text & relative start/end
    - Hook variants & duration metadata
    """
    return _get_editor_data_internal(task_id=task_id, clip_index=clip_index)


@app.get("/api/clips/editor_data")
async def get_clip_editor_data_query(
    task_id: Optional[str] = Query(None),
    clip_index: Optional[int] = Query(1),
    clip_path: Optional[str] = Query(None)
):
    """Flexible query-based clip editor data endpoint."""
    return _get_editor_data_internal(task_id=task_id, clip_index=clip_index or 1, clip_path=clip_path)


@app.post("/api/clips/rerender")
async def rerender_clip(req: RerenderClipRequest):
    """
    Re-renders and burns a vertical clip with custom waveform trimming,
    updated kinetic subtitles, and hook title style via FFmpeg + NVENC.
    """
    task_id = req.task_id or "rerender_studio"
    clip_idx = max(1, req.clip_index or 1)
    job_dir = OUTPUT_DIR / task_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve source video
    source_video = None
    checkpoint_file = job_dir / "checkpoint.json"
    if checkpoint_file.exists():
        try:
            ckpt = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            if ckpt.get("video_path") and Path(ckpt["video_path"]).exists():
                source_video = Path(ckpt["video_path"])
        except Exception:
            pass

    # Fallback to slice, original clip, or existing sample
    if not source_video:
        cand_slice = job_dir / f"slice_{clip_idx}.mp4"
        cand_vert = job_dir / f"clip_{clip_idx}_vertical.mp4"
        if cand_slice.exists():
            source_video = cand_slice
        elif cand_vert.exists():
            source_video = cand_vert
        elif req.clip_path and Path(req.clip_path).exists():
            source_video = Path(req.clip_path)
        else:
            # Check input folder
            for f in INPUT_DIR.glob("*.mp4"):
                source_video = f
                break

    if not source_video or not source_video.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Source video for task {task_id} clip #{clip_idx} could not be resolved."
        )

    # 2. Generate updated ASS Subtitles
    words_for_ass = []
    if req.subtitles:
        for s in req.subtitles:
            text = s.get("text", "").strip()
            if text:
                words_for_ass.append({
                    "word": text,
                    "start": float(s.get("start", 0.0)),
                    "end": float(s.get("end", 0.5))
                })

    ass_path = job_dir / f"clip_{clip_idx}_edited.ass"
    sub_gen = SubtitleGenerator()
    trim_duration = max(1.0, req.end - req.start)
    sub_gen.generate_ass(
        words=words_for_ass,
        clip_start=0.0,
        clip_end=trim_duration,
        output_ass_path=ass_path,
        hook_title=req.hook_title
    )

    # 3. Render via LayoutCompositor
    output_mp4 = job_dir / f"clip_{clip_idx}_edited.mp4"
    compositor = LayoutCompositor()
    try:
        await asyncio.to_thread(
            compositor.render_cut,
            input_video=str(source_video),
            start=req.start,
            end=req.end,
            layout_type=req.layout or "auto",
            output_path=str(output_mp4),
            subtitle_ass_path=str(ass_path)
        )
    except Exception as e:
        logger.error(f"Re-render cut failed: {e}")
        raise HTTPException(status_code=500, detail=f"Re-rendering failed: {str(e)}")

    if not output_mp4.exists():
        raise HTTPException(status_code=500, detail="Re-rendered MP4 was not produced.")

    rel_url = f"/rendered/{task_id}/{output_mp4.name}"
    size_mb = round(output_mp4.stat().st_size / (1024 * 1024), 2)

    return {
        "status": "success",
        "task_id": task_id,
        "clip_index": clip_idx,
        "name": output_mp4.name,
        "rel_url": rel_url,
        "path": str(output_mp4),
        "size_mb": size_mb,
        "duration": round(trim_duration, 1),
        "title": req.hook_title or f"Clip #{clip_idx} (Edited)",
        "message": "Clip successfully re-rendered with updated waveform trim and subtitles."
    }


# =========================================================================
# STATIC FILES & VIDEO STREAMING WITH HTTP RANGE SUPPORT
# =========================================================================

@app.get("/rendered/{rel_path:path}")
async def serve_rendered_video(rel_path: str):
    """Serves rendered vertical short MP4 with HTTP Range headers for smooth playback."""
    file_path = OUTPUT_DIR / rel_path
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Rendered clip not found")
    return FileResponse(file_path, media_type="video/mp4", filename=file_path.name)


@app.get("/media/{filename:path}")
async def serve_media(filename: str):
    """Serves source video files for preview."""
    for s_dir in [INPUT_DIR, BASE_DIR]:
        candidate = s_dir / filename
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate, media_type="video/mp4")
    raise HTTPException(status_code=404, detail="Media file not found")


@app.get("/", response_class=HTMLResponse)
async def serve_studio_ui():
    """Serves the Swiss Architectural Claude-style Studio web interface."""
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


# Backward Compatibility for legacy polling & run
@app.post("/api/run")
async def legacy_run(request: Request):
    """Compatibility endpoint for legacy /api/run calls."""
    data = await request.json()
    source = data.get("video_path") or data.get("source") or ""
    layout = data.get("layout", "auto")
    max_clips = int(data.get("max_clips", 3))
    task_record = await task_manager.create_task(
        source=source,
        layout=layout,
        max_clips=max_clips
    )
    return {"status": "started", "task_id": task_record["task_id"]}

@app.get("/api/status")
async def get_legacy_status():
    """Compatibility endpoint for status polling."""
    cfg = HyperConfig.load()
    return {
        "status": "idle",
        "progress": 0,
        "logs": [],
        "message": "FastAPI engine active",
        "ai_provider": cfg.llm_provider,
        "ai_model": cfg.llm_model,
        "ai_endpoint": cfg.llm_base_url
    }

@app.get("/api/providers")
async def get_providers():
    """Returns available AI providers and active configuration."""
    cfg = HyperConfig.load()
    return {
        "active_provider": cfg.llm_provider,
        "active_model": cfg.llm_model,
        "active_base_url": cfg.llm_base_url,
        "has_key": bool(cfg.llm_api_key and cfg.llm_api_key != "ollama"),
        "providers": PROVIDER_PRESETS
    }

@app.get("/api/logs")
async def get_engine_logs(lines: int = 100):
    """Returns the most recent engine log lines for easy debugging and monitoring."""
    log_file = Path("d:/video/hyperclip/engine.log")
    if not log_file.exists():
        return {"lines": [], "message": "No engine.log file yet"}
    try:
        all_lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"lines": all_lines[-lines:], "total_lines": len(all_lines)}
    except Exception as e:
        return {"lines": [], "error": str(e)}
