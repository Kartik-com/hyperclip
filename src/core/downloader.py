"""
Media Ingestion module for HyperClip.
Accepts a YouTube link, stream URL, or local video path.
Uses yt-dlp to extract high-quality video and audio with progress reporting.
"""

import os
import subprocess
import shutil
from pathlib import Path
from typing import Dict, Any

"""
Media Ingestion module for HyperClip.
Supports Audio-First YouTube Streaming Ingestion:
1. Instantly extracts ONLY the 16kHz audio track from YouTube (<15-30s for a 1-hour video).
2. Transcribes and identifies viral moments before touching any video data.
3. Surgically downloads ONLY the exact 9:16 video sections identified by the AI Brain.
"""

import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger("hyperclip.downloader")

class MediaDownloader:
    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def is_url(self, source: str) -> bool:
        """Determines if the source is a remote URL."""
        s = source.strip().lower()
        return s.startswith("http://") or s.startswith("https://") or s.startswith("www.")

    def ingest(self, source: str) -> Dict[str, Any]:
        """Backward-compatible entry point delegating to audio-first ingestion."""
        return self.ingest_audio_first(source)

    def ingest_audio_first(self, source: str) -> Dict[str, Any]:
        """
        Audio-First Ingestion Pipeline:
        - For local files: registers local video and extracts 16kHz mono WAV for Whisper.
        - For YouTube/URLs: downloads ONLY the lightweight audio track (~10-25x faster),
          leaving heavy video download for surgical section retrieval in Stage 4.
        """
        source = source.strip()
        source_path = Path(source)

        if not self.is_url(source) and source_path.exists() and source_path.is_file():
            # Local Video File
            video_file = source_path.resolve()
            video_id = source_path.stem
            audio_file = self.output_dir / f"{video_id}_audio.wav"

            if not audio_file.exists():
                logger.info(f"Extracting 16kHz WAV from local video: {video_file.name}")
                ffmpeg_cmd = [
                    "ffmpeg", "-y", "-i", str(video_file),
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    str(audio_file)
                ]
                subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            return {
                "id": video_id,
                "source_type": "local",
                "source_url": None,
                "video_path": str(video_file),
                "audio_path": str(audio_file),
                "is_audio_only": False
            }

        # Remote YouTube / Stream Ingestion
        video_id = self._extract_id_or_slug(source)
        audio_file = self.output_dir / f"{video_id}_audio.wav"

        if audio_file.exists():
            logger.info(f"Using cached audio stream for: {video_id}")
            return {
                "id": video_id,
                "source_type": "youtube",
                "source_url": source,
                "video_path": None,
                "audio_path": str(audio_file),
                "is_audio_only": True
            }

        logger.info(f"Audio-First Streaming Ingestion for URL: {source}")
        raw_audio_prefix = str(self.output_dir / f"{video_id}_raw")
        raw_audio_template = f"{raw_audio_prefix}.%(ext)s"

        # Step 1: Download ONLY best audio stream using yt-dlp
        yt_cmd = [
            sys.executable, "-m", "yt_dlp",
            "--no-playlist",
            "-f", "bestaudio/ba/b",
            "-o", raw_audio_template,
            source
        ]

        logger.info("Downloading lightweight audio stream via yt-dlp...")
        subprocess.run(yt_cmd, check=True)

        # Locate the downloaded raw audio file
        candidates = list(self.output_dir.glob(f"{video_id}_raw.*"))
        if not candidates:
            raise FileNotFoundError(f"Failed to find downloaded audio stream matching {raw_audio_prefix}.*")

        downloaded_raw = candidates[0]
        hq_audio_file = self.output_dir / f"{video_id}_hq_audio{downloaded_raw.suffix}"

        # Step 2: Convert directly to 16kHz mono WAV for Whisper
        logger.info(f"Normalizing audio stream to 16kHz mono WAV: {audio_file.name}")
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-i", str(downloaded_raw),
            "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
            str(audio_file)
        ]
        subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Preserve full HQ audio stream as reliable backup against yt-dlp --download-sections audio truncation
        try:
            if not hq_audio_file.exists():
                downloaded_raw.replace(hq_audio_file)
            else:
                downloaded_raw.unlink()
        except Exception:
            pass

        return {
            "id": video_id,
            "source_type": "youtube",
            "source_url": source,
            "video_path": None,
            "audio_path": str(audio_file),
            "hq_audio_path": str(hq_audio_file) if hq_audio_file.exists() else str(audio_file),
            "is_audio_only": True
        }

    def _probe_stream_durations(self, media_path: Path) -> Dict[str, float]:
        """Returns video and audio durations in seconds using ffprobe."""
        durations = {"video": 0.0, "audio": 0.0}
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-show_entries", "stream=codec_type,duration",
                "-of", "default=noprint_wrappers=1:nokey=0",
                str(media_path)
            ]
            out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", errors="ignore")
            curr_type = None
            for line in out.splitlines():
                line = line.strip()
                if line.startswith("codec_type="):
                    curr_type = line.split("=", 1)[1].strip()
                elif line.startswith("duration=") and curr_type in ("video", "audio"):
                    try:
                        durations[curr_type] = max(durations[curr_type], float(line.split("=", 1)[1].strip()))
                    except ValueError:
                        pass
        except Exception:
            pass
        return durations

    def _ensure_complete_slice_audio(self, slice_path: Path, source: str, start: float, end: float) -> None:
        """
        Guards against yt-dlp --download-sections truncating DASH audio early
        (e.g. 11s audio in a 31s video). If slice audio is missing or shorter than
        video_duration - 0.8s, cleanly remuxes [start, end] from the full cached audio.
        """
        if not slice_path.exists():
            return
        durs = self._probe_stream_durations(slice_path)
        v_dur, a_dur = durs["video"], durs["audio"]
        if v_dur <= 0.5 or a_dur >= v_dur - 0.8:
            return

        video_id = self._extract_id_or_slug(source)
        hq_cands = sorted(self.output_dir.glob(f"{video_id}_hq_audio.*"))
        wav_cand = self.output_dir / f"{video_id}_audio.wav"
        full_audio = hq_cands[0] if hq_cands else (wav_cand if wav_cand.exists() else None)
        if not full_audio or not full_audio.exists():
            return

        logger.warning(
            f"Detected truncated slice audio in {slice_path.name} (video={v_dur:.2f}s, audio={a_dur:.2f}s). "
            f"Repairing from full cached audio ({full_audio.name})..."
        )
        repaired_tmp = slice_path.with_name(f"{slice_path.stem}_repaired.mp4")
        slice_dur = max(0.5, end - start)
        cmd = [
            "ffmpeg", "-y",
            "-i", str(slice_path),
            "-ss", f"{start:.3f}", "-t", f"{slice_dur:.3f}", "-i", str(full_audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            str(repaired_tmp)
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if repaired_tmp.exists() and repaired_tmp.stat().st_size > 10000:
                repaired_tmp.replace(slice_path)
                logger.info(f"Repaired slice audio cleanly: {slice_path.name}")
        except Exception as e:
            logger.warning(f"Slice audio repair skipped due to error: {e}")
            if repaired_tmp.exists():
                repaired_tmp.unlink()

    def download_video_section(
        self,
        source: str,
        start: float,
        end: float,
        output_path: Path,
        buffer_seconds: float = 0.0
    ) -> Path:
        """
        Surgically downloads or slices ONLY the requested [start, end] window.
        Saves 95% bandwidth by downloading only the ~30-50s clip section from YouTube.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and output_path.stat().st_size > 10000:
            if self.is_url(source):
                self._ensure_complete_slice_audio(output_path, source, start, end)
            logger.info(f"Using cached surgical slice: {output_path.name}")
            return output_path

        pad_start = max(0.0, start - buffer_seconds)
        pad_end = end + buffer_seconds

        if not self.is_url(source):
            # Local source: Slice directly with FFmpeg
            logger.info(f"Slicing local video section: [{start:.1f}s - {end:.1f}s]")
            dur = end - start
            cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", source,
                "-t", str(dur),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac",
                str(output_path)
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return output_path

        # YouTube URL: Surgical Section Download using yt-dlp Range Requests
        logger.info(f"Surgically downloading YouTube section [{pad_start:.1f}s - {pad_end:.1f}s] via range requests...")
        section_arg = f"*{pad_start:.2f}-{pad_end:.2f}"

        cmd = [
            sys.executable, "-m", "yt_dlp",
            "--no-playlist",
            "--download-sections", section_arg,
            "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080]/best",
            "--merge-output-format", "mp4",
            "--force-keyframes-at-cuts",
            "-o", str(output_path),
            source
        ]

        try:
            subprocess.run(cmd, check=True)
            if output_path.exists() and output_path.stat().st_size > 10000:
                self._ensure_complete_slice_audio(output_path, source, pad_start, pad_end)
                logger.info(f"Surgical section successfully downloaded: {output_path.name}")
                return output_path
        except Exception as e:
            logger.warning(f"Surgical section range download failed ({e}). Attempting full download fallback.")

        # Fallback: Download full video if section download was blocked by stream server
        full_template = str(self.output_dir / "full_%(id)s.%(ext)s")
        fallback_cmd = [
            sys.executable, "-m", "yt_dlp",
            "--no-playlist",
            "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080]/best",
            "--merge-output-format", "mp4",
            "-o", full_template,
            source
        ]
        subprocess.run(fallback_cmd, check=True)
        # Find downloaded full video
        full_files = list(self.output_dir.glob("full_*.*"))
        if full_files:
            full_video = full_files[0]
            dur = end - start
            cut_cmd = [
                "ffmpeg", "-y",
                "-ss", str(start),
                "-i", str(full_video),
                "-t", str(dur),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                "-c:a", "aac",
                str(output_path)
            ]
            subprocess.run(cut_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        return output_path

    def _extract_id_or_slug(self, url: str) -> str:
        # Check standard YouTube v= ID or youtu.be/ ID
        m = re.search(r"(?:v=|\/embed\/|youtu\.be\/|\/v\/|shorts\/)([a-zA-Z0-9_-]{11})", url)
        if m:
            return f"yt_{m.group(1)}"
        # Clean slug
        clean = "".join(c if c.isalnum() else "_" for c in url[-24:])
        return f"clip_{clean}"
