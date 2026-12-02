"""
Production Task Manager & Checkpointed Pipeline Execution for HyperClip.
Manages:
- Task lifecycle: queued -> ingesting -> transcribing -> analyzing -> rendering -> completed
- Stage checkpointing to disk for crash recovery and resumability
- Instant task cancellation with process termination
- Real-time progress broadcasting via MessageBus
"""

import asyncio
import json
import logging
import os
import time
import uuid
import wave
from pathlib import Path
from typing import Dict, Any, List, Optional

from .config import HyperConfig, OUTPUT_DIR
from .downloader import MediaDownloader
from .hype_radar import collect_all_hype_signals
from .transcriber import LocalTranscriber
from .queue import message_bus, task_queue
from ..ai.brain import UniversalBrain
from ..compositor.layout import LayoutCompositor
from ..subtitles.caption_refiner import refine_clip_words_with_gemini
from ..subtitles.sub_generator import SubtitleGenerator

logger = logging.getLogger("hyperclip.task_manager")

class TaskCancelledException(Exception):
    """Raised when a task is cancelled by user request."""
    pass


def extract_audio_peaks(wav_path: str, top_n: int = 3, target_duration: float = 30.0) -> List[Dict[str, Any]]:
    """Detects RMS audio energy peaks for non-dialogue music, action, and reaction climax moments."""
    try:
        import numpy as np
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            total_frames = wf.getnframes()
            total_dur = total_frames / float(sr)
            if total_dur <= target_duration:
                return [{
                    "id": 1,
                    "start": 0.0,
                    "end": round(total_dur, 1),
                    "virality_score": 88,
                    "reasoning": "Peak audio momentum and action climax.",
                    "hook_variants": {
                        "number_promise": "THE #1 CRAZIEST MOMENT...",
                        "shock_fact": "THIS BEAT DROP WILL SHOCK YOU...",
                        "curiosity_gap": "Wait until you hear the drop..."
                    },
                    "recommended_layout": "fit_blur",
                    "title": "High Energy Climax",
                    "description": "High retention moment detected via audio peak radar. #shorts #viral",
                    "hashtags": ["#shorts", "#viral", "#trending"]
                }]

            raw = wf.readframes(total_frames)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if ch > 1:
                audio = audio.reshape(-1, ch).mean(axis=1)

            hop = sr
            win = sr * 2
            energies = []
            for i in range(0, len(audio) - win, hop):
                chunk = audio[i:i + win]
                rms = float(np.sqrt(np.mean(chunk**2)))
                t = i / float(sr)
                energies.append((t, rms))

            energies.sort(key=lambda x: x[1], reverse=True)
            peaks = []
            for t_peak, rms in energies:
                if any(abs(t_peak - p["peak_time"]) < 25.0 for p in peaks):
                    continue
                c_start = max(0.0, t_peak - target_duration / 2.0)
                c_end = min(total_dur, c_start + target_duration)
                if c_end - c_start < target_duration:
                    c_start = max(0.0, c_end - target_duration)
                peaks.append({
                    "id": len(peaks) + 1,
                    "peak_time": t_peak,
                    "start": round(c_start, 1),
                    "end": round(c_end, 1),
                    "virality_score": min(95, int(75 + (rms / 2000))),
                    "reasoning": f"Audio energy peak at {round(t_peak, 1)}s with massive dynamic climax.",
                    "hook_variants": {
                        "number_promise": f"3 REASONS THIS DROP HITS DIFFERENT...",
                        "shock_fact": f"NOBODY EXPECTED THIS PART AT {round(t_peak)}s...",
                        "curiosity_gap": f"Wait until the sound changes right here..."
                    },
                    "recommended_layout": "fit_blur",
                    "title": f"Energy Climax at {round(t_peak)}s",
                    "description": "High retention climax detected via multi-modal peak radar. #shorts #viral",
                    "hashtags": ["#shorts", "#viral", "#trending"]
                })
                if len(peaks) >= top_n:
                    break
            return peaks
    except Exception as e:
        logger.warning(f"Audio peak detection bypassed: {e}")
        return []


class TaskManager:
    """
    Manages task state, persistent disk checkpoints, worker loops, and cancellation tokens.
    """
    def __init__(self):
        self._active_tasks: Dict[str, Dict[str, Any]] = {}
        self._cancel_tokens: Dict[str, asyncio.Event] = {}
        self._active_subprocesses: Dict[str, Any] = {}
        self._worker_running = False

    def get_task_dir(self, task_id: str) -> Path:
        p = OUTPUT_DIR / task_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_checkpoint_path(self, task_id: str) -> Path:
        return self.get_task_dir(task_id) / "checkpoint.json"

    def load_checkpoint(self, task_id: str) -> Dict[str, Any]:
        cp_path = self.get_checkpoint_path(task_id)
        if cp_path.exists():
            try:
                return json.loads(cp_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def save_checkpoint(self, task_id: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        current = self.load_checkpoint(task_id)
        current.update(patch)
        current["updated_at"] = time.time()
        cp_path = self.get_checkpoint_path(task_id)
        try:
            cp_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning(f"Failed to write checkpoint for {task_id}: {e}")
        return current

    async def create_task(self, source: str, layout: str = "auto", max_clips: int = 3) -> Dict[str, Any]:
        """Creates a new task record, saves initial checkpoint, and pushes to queue."""
        task_id = f"job_{uuid.uuid4().hex[:10]}"
        now = time.time()

        task_record = {
            "task_id": task_id,
            "source": source,
            "layout": layout,
            "max_clips": max_clips,
            "status": "queued",
            "stage": "init",
            "progress": 0,
            "message": "Task queued in background...",
            "logs": [f"[{time.strftime('%H:%M:%S')}] Task initialized and enqueued."],
            "created_at": now,
            "updated_at": now,
            "error": None,
            "rendered_clips": []
        }

        self.save_checkpoint(task_id, task_record)
        self._active_tasks[task_id] = task_record
        self._cancel_tokens[task_id] = asyncio.Event()

        # Enqueue for worker processing
        await task_queue.enqueue({"task_id": task_id, "action": "run"})
        logger.info(f"Task {task_id} created and queued for source: {source}")
        return task_record

    async def cancel_task(self, task_id: str) -> bool:
        """Instantly signals cancellation and updates task checkpoint."""
        if task_id in self._cancel_tokens:
            self._cancel_tokens[task_id].set()

        # Terminate any child process registered
        if task_id in self._active_subprocesses:
            try:
                proc = self._active_subprocesses[task_id]
                proc.terminate()
            except Exception:
                pass

        self.save_checkpoint(task_id, {
            "status": "cancelled",
            "stage": "cancelled",
            "message": "Task cancelled by user.",
            "progress": 0
        })

        await message_bus.publish_progress(task_id, {
            "task_id": task_id,
            "status": "cancelled",
            "stage": "cancelled",
            "progress": 0,
            "message": "Task cancelled by user."
        })
        logger.info(f"Task {task_id} successfully cancelled.")
        return True

    async def resume_task(self, task_id: str) -> Dict[str, Any]:
        """Resumes an existing cancelled or errored task from its last checkpoint."""
        checkpoint = self.load_checkpoint(task_id)
        if not checkpoint:
            raise ValueError(f"Task {task_id} checkpoint not found.")

        # Reset cancel token
        self._cancel_tokens[task_id] = asyncio.Event()

        self.save_checkpoint(task_id, {
            "status": "queued",
            "error": None,
            "message": "Task resumed from checkpoint..."
        })

        await task_queue.enqueue({"task_id": task_id, "action": "resume"})
        logger.info(f"Task {task_id} resumed from stage '{checkpoint.get('stage')}'")
        return self.load_checkpoint(task_id)

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        cp = self.load_checkpoint(task_id)
        if cp:
            return cp
        return self._active_tasks.get(task_id)

    async def start_worker_loop(self):
        """Continuous background worker loop processing jobs from the TaskQueue."""
        if self._worker_running:
            return
        self._worker_running = True
        logger.info("Background Worker Engine started.")

        while True:
            try:
                job = await task_queue.dequeue()
                task_id = job.get("task_id")
                if not task_id:
                    continue

                cancel_event = self._cancel_tokens.setdefault(task_id, asyncio.Event())
                if cancel_event.is_set():
                    logger.info(f"Skipping cancelled task {task_id}")
                    continue

                await self._execute_task(task_id, cancel_event)
            except Exception as e:
                logger.error(f"Worker loop uncaught error: {e}")
                await asyncio.sleep(1.0)

    async def _execute_task(self, task_id: str, cancel_event: asyncio.Event):
        """
        Executes the 4 pipeline stages with fine-grained checkpointing and cancellation checks.
        """
        checkpoint = self.load_checkpoint(task_id)
        source = checkpoint.get("source", "")
        layout = checkpoint.get("layout", "auto")
        max_clips = checkpoint.get("max_clips", 3)
        job_dir = self.get_task_dir(task_id)
        config = HyperConfig.load()

        async def report(pct: int, stage: str, msg: str, status: str = "processing"):
            if cancel_event.is_set():
                raise TaskCancelledException("Task was cancelled")

            entry = f"[{time.strftime('%H:%M:%S')}] {msg}"
            current_logs = checkpoint.get("logs", [])
            current_logs.append(entry)

            self.save_checkpoint(task_id, {
                "progress": pct,
                "stage": stage,
                "message": msg,
                "status": status,
                "logs": current_logs[-100:]  # Keep latest 100 log lines
            })

            current_clips = checkpoint.get("rendered_clips", [])
            await message_bus.publish_progress(task_id, {
                "task_id": task_id,
                "progress": pct,
                "stage": stage,
                "message": msg,
                "status": status,
                "log": entry,
                "rendered_clips": current_clips
            })

        try:
            # -------------------------------------------------------------
            # STAGE 1: Media Ingestion (Audio-First YouTube Streaming)
            # -------------------------------------------------------------
            video_path = checkpoint.get("video_path")
            audio_path = checkpoint.get("audio_path")
            source_url = checkpoint.get("source_url")
            is_audio_only = checkpoint.get("is_audio_only", False)

            media_id = checkpoint.get("media_id")
            if not audio_path or not Path(audio_path).exists():
                await report(10, "ingest", f"Audio-first ingestion: {Path(source).name if os.path.exists(source) else source}")
                downloader = MediaDownloader(OUTPUT_DIR / "downloads")
                media = await asyncio.to_thread(downloader.ingest_audio_first, source)

                video_path = media.get("video_path")
                audio_path = str(media["audio_path"])
                source_url = media.get("source_url")
                is_audio_only = media.get("is_audio_only", False)
                media_id = media.get("id")

                self.save_checkpoint(task_id, {
                    "video_path": video_path,
                    "audio_path": audio_path,
                    "source_url": source_url,
                    "is_audio_only": is_audio_only,
                    "media_id": media_id
                })
                await report(25, "ingest", "Audio-first ingestion complete. Speech audio ready.")
            else:
                if not media_id:
                    media_id = Path(audio_path).stem.replace("_audio", "")
                await report(25, "ingest", "Using cached ingested media.")

            if cancel_event.is_set():
                raise TaskCancelledException()

            # -------------------------------------------------------------
            # STAGE 2: Local GPU Transcription + Parallel Multi-Signal Hype Radar
            # -------------------------------------------------------------
            transcript_data = checkpoint.get("transcript_data")
            transcript_file = job_dir / "transcript.json"
            hype_signals = checkpoint.get("hype_signals")
            hype_file = job_dir / "hype_signals.json"

            if not transcript_data and transcript_file.exists():
                try:
                    transcript_data = json.loads(transcript_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

            if not hype_signals and hype_file.exists():
                try:
                    hype_signals = json.loads(hype_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

            if not transcript_data and not hype_signals:
                await report(30, "transcribe", f"Transcribing speech ({config.whisper_model}) & scanning YouTube Heatmap / Live Chat / Audio Radar...")
                transcriber = LocalTranscriber(model_size=config.whisper_model, device=config.transcription_device)
                transcript_data, hype_signals = await asyncio.gather(
                    asyncio.to_thread(transcriber.transcribe, audio_path),
                    asyncio.to_thread(
                        collect_all_hype_signals,
                        source_url=source_url,
                        audio_path=audio_path,
                        cache_dir=OUTPUT_DIR / "downloads",
                        video_id=media_id or "media"
                    )
                )

                transcript_file.write_text(json.dumps(transcript_data, indent=2), encoding="utf-8")
                hype_file.write_text(json.dumps(hype_signals, indent=2), encoding="utf-8")
                self.save_checkpoint(task_id, {
                    "transcript_data": transcript_data,
                    "language": transcript_data.get("language"),
                    "hype_signals": hype_signals
                })
                await report(
                    50, "transcribe",
                    f"Transcribed {len(transcript_data.get('segments', []))} segments | "
                    f"Radar: {hype_signals.get('heatmap_count', 0)} heatmap, "
                    f"{hype_signals.get('chat_spike_count', 0)} chat spikes, "
                    f"{hype_signals.get('audio_peak_count', 0)} audio peaks."
                )
            else:
                if not transcript_data:
                    await report(30, "transcribe", f"Transcribing speech locally with Faster-Whisper GPU ({config.whisper_model})...")
                    transcriber = LocalTranscriber(model_size=config.whisper_model, device=config.transcription_device)
                    transcript_data = await asyncio.to_thread(transcriber.transcribe, audio_path)
                    transcript_file.write_text(json.dumps(transcript_data, indent=2), encoding="utf-8")
                    self.save_checkpoint(task_id, {
                        "transcript_data": transcript_data,
                        "language": transcript_data.get("language")
                    })

                if not hype_signals:
                    await report(45, "transcribe", "Scanning YouTube Most Replayed Heatmap, Live Chat Velocity & Audio Peaks...")
                    hype_signals = await asyncio.to_thread(
                        collect_all_hype_signals,
                        source_url=source_url,
                        audio_path=audio_path,
                        cache_dir=OUTPUT_DIR / "downloads",
                        video_id=media_id or "media"
                    )
                    hype_file.write_text(json.dumps(hype_signals, indent=2), encoding="utf-8")
                    self.save_checkpoint(task_id, {"hype_signals": hype_signals})

                await report(
                    50, "transcribe",
                    f"Speech & Hype Radar ready ({len(transcript_data.get('segments', []))} segments, "
                    f"{len((hype_signals or {}).get('fused_anchors', []))} hype anchors)."
                )

            if cancel_event.is_set():
                raise TaskCancelledException()

            # -------------------------------------------------------------
            # STAGE 3: AI Brain Analysis (Multi-Signal Anchored + Re-Ranking)
            # -------------------------------------------------------------
            picks = checkpoint.get("picks")
            picks_file = job_dir / "picks.json"

            if not picks and picks_file.exists():
                try:
                    picks = json.loads(picks_file.read_text(encoding="utf-8"))
                except Exception:
                    pass

            if not picks:
                await report(55, "analyze", f"Analyzing viral moments with Multi-Signal AI Brain (Model: {config.llm_model})...")
                segs = transcript_data.get("segments", [])
                total_speech = sum(float(s.get("end", 0)) - float(s.get("start", 0)) for s in segs)
                hype_anchors = (hype_signals or {}).get("fused_anchors", [])

                # Multi-Modal Peak Radar: If speech is sparse (music video, action montage, silent gameplay < 15s speech)
                if audio_path and Path(audio_path).exists() and (len(segs) < 2 or total_speech < 15.0):
                    logger.info(f"Low speech density detected ({total_speech:.1f}s speech). Using Hype Radar anchors...")
                    if hype_anchors:
                        anchor_picks = []
                        for idx, anc in enumerate(hype_anchors[:max_clips], 1):
                            w_start = float(anc.get("window_start", max(0.0, anc["timestamp"] - 18.0)))
                            w_end = float(anc.get("window_end", anc["timestamp"] + 14.0))
                            if w_end - w_start < 22.0:
                                w_end = w_start + 30.0
                            anchor_picks.append({
                                "id": idx,
                                "start": round(w_start, 1),
                                "end": round(w_end, 1),
                                "virality_score": int(min(97, max(72, anc.get("score", 85)))),
                                "reasoning": anc.get("reason") or "High-engagement multi-signal climax.",
                                "hook_variants": {
                                    "number_promise": "THE #1 CRAZIEST MOMENT...",
                                    "shock_fact": "EVERYONE REPLAYED THIS PART...",
                                    "curiosity_gap": "Wait until you see what happens right here..."
                                },
                                "recommended_layout": "fit_blur",
                                "title": f"Viral Climax at {int(anc['timestamp'])}s",
                                "description": "High retention moment detected via Multi-Signal Hype Radar. #shorts #viral",
                                "hashtags": ["#shorts", "#viral", "#trending"]
                            })
                        picks = anchor_picks
                    else:
                        audio_peaks = await asyncio.to_thread(extract_audio_peaks, audio_path, top_n=max_clips)
                        if audio_peaks:
                            picks = audio_peaks

                if not picks:
                    brain = UniversalBrain(
                        base_url=config.llm_base_url,
                        api_key=config.llm_api_key,
                        model=config.llm_model
                    )

                    picks = await asyncio.to_thread(
                        brain.analyze_transcript,
                        transcript_segments=segs,
                        words=transcript_data.get("words", []),
                        hype_anchors=hype_anchors,
                        max_clips=max_clips
                    )

                picks_file.write_text(json.dumps(picks, indent=2), encoding="utf-8")
                self.save_checkpoint(task_id, {"picks": picks})
                await report(70, "analyze", f"Identified {len(picks)} high-retention viral segments with Multi-Signal Hype Radar & re-ranking.")
            else:
                await report(70, "analyze", f"Using cached {len(picks)} viral segments.")

            if cancel_event.is_set():
                raise TaskCancelledException()

            # -------------------------------------------------------------
            # STAGE 4: Layout Compositing (YuNet Face Tracking + ASS Subtitles)
            # -------------------------------------------------------------
            compositor = LayoutCompositor(output_width=config.output_width, output_height=config.output_height)
            sub_gen = SubtitleGenerator()

            rendered_clips = checkpoint.get("rendered_clips", [])
            already_rendered_indices = {c.get("index") for c in rendered_clips if Path(c.get("path", "")).exists()}

            total_to_render = len(picks)

            for idx, pick in enumerate(picks, 1):
                if cancel_event.is_set():
                    raise TaskCancelledException()

                if idx in already_rendered_indices:
                    logger.info(f"Clip #{idx} already rendered. Skipping.")
                    continue

                start = float(pick["start"])
                end = float(pick["end"])
                dur = end - start
                chosen_layout = layout if layout != "auto" else pick.get("recommended_layout", "solo")

                # Step percent interpolates between 70% and 95%
                pct = int(70 + (idx / total_to_render) * 25)
                await report(pct, "render", f"Rendering clip #{idx}/{total_to_render}: [{start:.1f}s - {end:.1f}s] with Multi-Modal Subject Tracking...")

                # Ensure video source is available for this cut
                clip_input_video = video_path
                cut_start = start
                cut_end = end

                if not clip_input_video or not Path(clip_input_video).exists():
                    # Audio-first YouTube ingestion: Surgically download ONLY this clip's section from YouTube!
                    await report(pct, "render", f"Surgically downloading YouTube video section [{start:.1f}s - {end:.1f}s] for clip #{idx}...")
                    downloader = MediaDownloader(OUTPUT_DIR / "downloads")
                    slice_path = job_dir / f"slice_{idx}.mp4"
                    clip_input_video = await asyncio.to_thread(
                        downloader.download_video_section,
                        source_url or source,
                        start,
                        end,
                        slice_path
                    )
                    if Path(clip_input_video).exists():
                        cut_start = 0.0
                        cut_end = dur

                # Run Visual Tracking & Gemini Audio Hinglish Caption Refinement concurrently
                analysis, refined_clip_words = await asyncio.gather(
                    asyncio.to_thread(
                        compositor.tracker.analyze_clip,
                        video_path=str(clip_input_video),
                        start_time=cut_start,
                        end_time=cut_end,
                        target_aspect_ratio=config.output_width / config.output_height
                    ),
                    asyncio.to_thread(
                        refine_clip_words_with_gemini,
                        clip_start=start,
                        clip_end=end,
                        full_audio_path=audio_path,
                        clip_video_path=str(clip_input_video),
                        fallback_words=transcript_data.get("words", [])
                    )
                )

                effective_layout = compositor.resolve_layout(chosen_layout, analysis)

                # Generate ASS Subtitles matching the resolved layout safe-zone margins
                ass_path = job_dir / f"clip_{idx}_subs.ass"
                hook_variants = pick.get("hook_variants", {})
                hook_title = ""
                if isinstance(hook_variants, dict):
                    hook_title = hook_variants.get("shock_fact") or hook_variants.get("number_promise") or hook_variants.get("curiosity_gap") or ""
                if not hook_title:
                    hook_title = pick.get("title", "")

                await asyncio.to_thread(
                    sub_gen.generate_ass,
                    words=refined_clip_words,
                    clip_start=start,
                    clip_end=end,
                    output_ass_path=ass_path,
                    hook_title=hook_title,
                    layout_type=effective_layout
                )

                # Render Vertical MP4 via FFmpeg (reusing visual analysis)
                clip_mp4_path = job_dir / f"clip_{idx}_vertical.mp4"
                await asyncio.to_thread(
                    compositor.render_cut,
                    input_video=str(clip_input_video),
                    start=cut_start,
                    end=cut_end,
                    layout_type=effective_layout,
                    output_path=str(clip_mp4_path),
                    subtitle_ass_path=str(ass_path),
                    precomputed_analysis=analysis
                )

                clip_meta = {
                    "index": idx,
                    "title": pick.get("title") or f"Viral Clip #{idx}",
                    "name": clip_mp4_path.name,
                    "path": str(clip_mp4_path),
                    "rel_url": f"/rendered/{task_id}/{clip_mp4_path.name}",
                    "size_mb": round(clip_mp4_path.stat().st_size / (1024 * 1024), 2),
                    "start": start,
                    "end": end,
                    "duration": round(dur, 1),
                    "virality_score": pick.get("virality_score", 85),
                    "hook": hook_title,
                    "layout": effective_layout
                }
                rendered_clips.append(clip_meta)
                self.save_checkpoint(task_id, {"rendered_clips": rendered_clips})

            # -------------------------------------------------------------
            # STAGE 5: Complete
            # -------------------------------------------------------------
            await report(100, "done", f"All {len(rendered_clips)} vertical shorts successfully generated!", status="completed")
            logger.info(f"Task {task_id} completed successfully.")

        except TaskCancelledException:
            logger.info(f"Task {task_id} aborted due to cancellation.")
            await report(0, "cancelled", "Task was cancelled.", status="cancelled")
        except Exception as e:
            logger.error(f"Task {task_id} encountered fatal error: {e}", exc_info=True)
            await report(checkpoint.get("progress", 0), "error", f"Processing error: {str(e)}", status="error")
            self.save_checkpoint(task_id, {"error": str(e), "status": "error"})


# Global Singleton Instance
task_manager = TaskManager()
