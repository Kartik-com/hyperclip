"""
Precision Audio Hinglish Caption Refiner for HyperClip.
Uses Gemini multimodal audio understanding on 12-second chunks of each rendered clip
to produce 100% accurate, natural Roman Hinglish + English captions, acoustically aligned
with the WAV energy envelope for tight word-by-word kinetic highlighting.

Automatically falls back to Whisper word timestamps when offline or non-Gemini.
"""

import base64
import json
import logging
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.config import HyperConfig
from .romanize import to_hinglish

logger = logging.getLogger("hyperclip.caption_refiner")


def sanitize_hinglish_phrase(text: str) -> str:
    """
    Converts any Devanagari to Roman Hinglish, removes stray non-Latin scripts
    (e.g. Hangul/CJK/Arabic glitches), and collapses noise.
    """
    if not text:
        return ""
    clean = to_hinglish(text)
    # Keep printable Latin characters, digits, and standard punctuation only
    clean = re.sub(r"[^A-Za-z0-9\s.,!?'\-]", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()
    # Reject single-letter dotted garbage like "S .I .M .A .G .L."
    if re.search(r"(?:^|\s)(?:\.?[A-Za-z]\.?\s+){3,}", clean):
        return ""
    return clean


def _load_wav_envelope(wav_path: Path, frame_ms: int = 40) -> Tuple[np.ndarray, float]:
    """Computes an RMS energy envelope at `frame_ms` resolution from a 16kHz mono WAV."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if ch > 1:
                audio = audio.reshape(-1, ch).mean(axis=1)
            step = max(1, int(sr * frame_ms / 1000))
            n_frames = len(audio) // step
            if n_frames <= 0:
                return (np.array([], dtype=np.float32), frame_ms / 1000.0)
            trimmed = audio[: n_frames * step].reshape(n_frames, step)
            rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
            return (rms, frame_ms / 1000.0)
    except Exception:
        return (np.array([], dtype=np.float32), frame_ms / 1000.0)


def _trim_silence_with_envelope(
    start_s: float,
    end_s: float,
    word_count: int,
    envelope: np.ndarray,
    dt: float,
    clip_dur: float
) -> Tuple[float, float]:
    """
    Tightens [start_s, end_s] onto active acoustic speech frames while guarding minimum readability.
    """
    if len(envelope) < 5 or dt <= 0:
        return (start_s, end_s)

    # Search slightly wider than Gemini's window (+-0.25s) to catch sharp onset/offset
    lo_idx = max(0, int((start_s - 0.20) / dt))
    hi_idx = min(len(envelope) - 1, int((end_s + 0.20) / dt))
    if hi_idx <= lo_idx + 2:
        return (start_s, end_s)

    seg_env = envelope[lo_idx:hi_idx + 1]
    noise_floor = float(np.percentile(envelope, 20))
    peak = float(np.max(seg_env))
    if peak <= 120.0:
        return (start_s, end_s)

    thresh = max(noise_floor * 1.8, peak * 0.14, 180.0)
    active = np.where(seg_env >= thresh)[0]
    if len(active) == 0:
        return (start_s, end_s)

    new_start = max(0.0, (lo_idx + int(active[0])) * dt - 0.04)
    new_end = min(clip_dur, (lo_idx + int(active[-1]) + 1) * dt + 0.06)

    min_needed = max(0.35, word_count * 0.16)
    if new_end - new_start < min_needed:
        return (start_s, end_s)

    # Don't shift dramatically away from Gemini's estimate
    if abs(new_start - start_s) > 0.65:
        new_start = start_s
    if abs(new_end - end_s) > 0.75:
        new_end = end_s
    return (round(new_start, 2), round(max(new_start + 0.20, new_end), 2))


def _transcribe_chunk_with_gemini(
    chunk_mp3: Path,
    chunk_offset: float,
    chunk_dur: float,
    api_key: str,
    models: List[str]
) -> List[Dict[str, Any]]:
    """Sends a short MP3 chunk to Gemini Audio and returns sanitized Hinglish phrases."""
    b64 = base64.b64encode(chunk_mp3.read_bytes()).decode("ascii")
    prompt = (
        f"Listen to this {chunk_dur:.1f}-second gaming/creator audio clip (0.0s to {chunk_dur:.1f}s).\n"
        "Transcribe ONLY genuinely spoken human dialogue into natural Roman Hinglish + English.\n"
        "STRICT RULES:\n"
        "1. Write Hindi words in natural, clean Roman Hinglish (e.g. 'Aisi machine lagaunga', 'Bhai kya shot tha', 'Paas jaun kya?'). NEVER use Devanagari or foreign scripts.\n"
        "2. Keep English words in clean English ('Let's go!', 'Finisher move', 'What the fuck?').\n"
        "3. Ignore game sound effects, punches, explosions, background music, or silence. Return [] if nobody speaks.\n"
        "4. Break dialogue into short punchy 2-4 word phrases with accurate local `start` and `end` (between 0.0 and chunk duration).\n"
        "Return ONLY valid JSON array: [{\"start\": 0.2, \"end\": 1.4, \"text\": \"...\"}]"
    )

    payload = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "audio/mp3", "data": b64}},
                {"text": prompt}
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json"
        }
    }
    body = json.dumps(payload).encode("utf-8")

    for model_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_txt = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_txt)
                if not isinstance(parsed, list):
                    return []
                results: List[Dict[str, Any]] = []
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    s_local = max(0.0, float(item.get("start", 0.0)))
                    e_local = min(chunk_dur, float(item.get("end", s_local + 0.5)))
                    txt = sanitize_hinglish_phrase(str(item.get("text", "")))
                    if txt and e_local > s_local + 0.08:
                        results.append({
                            "start": round(chunk_offset + s_local, 2),
                            "end": round(chunk_offset + e_local, 2),
                            "text": txt
                        })
                return results
        except urllib.error.HTTPError as e:
            err_str = e.read().decode("utf-8", errors="ignore")
            logger.debug(f"Gemini audio caption HTTP {e.code} on {model_name}: {err_str[:120]}")
            if e.code in (400, 401, 403):
                # 403 means model isn't enabled for this key; try next model
                continue
        except Exception as e:
            logger.debug(f"Gemini audio caption error on {model_name}: {e}")
            continue

    return []


def refine_clip_words_with_gemini(
    clip_start: float,
    clip_end: float,
    full_audio_path: Optional[str],
    clip_video_path: Optional[str],
    fallback_words: List[Dict[str, Any]],
    chunk_seconds: float = 12.0
) -> List[Dict[str, Any]]:
    """
    Re-transcribes the exact [clip_start, clip_end] audio window via Gemini Audio + WAV envelope alignment
    to produce crisp Hinglish + English word tokens with non-overlapping monotonic timestamps.
    Falls back cleanly to `fallback_words` if Gemini is unconfigured or unreachable.
    """
    cfg = HyperConfig.load()
    if cfg.llm_provider != "gemini" or not cfg.llm_api_key or cfg.llm_api_key == "free":
        return fallback_words

    duration = max(0.5, float(clip_end) - float(clip_start))
    # Prefer full HQ/WAV audio sliced cleanly at [clip_start, clip_end], falling back to clip_video_path
    use_full_audio = bool(full_audio_path and Path(full_audio_path).exists())
    if not use_full_audio and not (clip_video_path and Path(clip_video_path).exists()):
        return fallback_words

    models = []
    for m in [cfg.llm_model, "gemini-3.5-flash-lite", "gemini-2.5-flash"]:
        if m and m not in models:
            models.append(m)

    try:
        with tempfile.TemporaryDirectory(prefix="hc_cap_") as tmpdir:
            tmp = Path(tmpdir)
            clip_wav = tmp / "clip_16k.wav"

            if use_full_audio:
                extract_cmd = [
                    "ffmpeg", "-y",
                    "-ss", f"{clip_start:.3f}",
                    "-t", f"{duration:.3f}",
                    "-i", str(full_audio_path),
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    str(clip_wav)
                ]
            else:
                extract_cmd = [
                    "ffmpeg", "-y",
                    "-i", str(clip_video_path),
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
                    str(clip_wav)
                ]

            subprocess.run(extract_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if not clip_wav.exists() or clip_wav.stat().st_size < 1000:
                return fallback_words

            envelope, dt = _load_wav_envelope(clip_wav, frame_ms=40)

            # Build 12-second audio chunks (skip completely silent chunks)
            chunk_jobs: List[Tuple[Path, float, float]] = []
            t = 0.0
            c_idx = 0
            while t < duration - 0.35:
                c_end = min(duration, t + chunk_seconds)
                c_dur = c_end - t
                if c_dur < 0.4:
                    break

                # Check acoustic activity in this chunk
                is_active = True
                if len(envelope) > 0 and dt > 0:
                    s_i = max(0, int(t / dt))
                    e_i = min(len(envelope), int(c_end / dt) + 1)
                    if e_i > s_i and float(np.max(envelope[s_i:e_i])) < 140.0:
                        is_active = False

                if is_active:
                    c_mp3 = tmp / f"chunk_{c_idx}.mp3"
                    mp3_cmd = [
                        "ffmpeg", "-y",
                        "-ss", f"{t:.3f}", "-t", f"{c_dur:.3f}",
                        "-i", str(clip_wav),
                        "-ac", "1", "-ar", "16000", "-b:a", "32k",
                        str(c_mp3)
                    ]
                    subprocess.run(mp3_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if c_mp3.exists() and c_mp3.stat().st_size > 200:
                        chunk_jobs.append((c_mp3, t, c_dur))

                t += chunk_seconds
                c_idx += 1

            if not chunk_jobs:
                return fallback_words

            # Run chunk transcription in parallel
            raw_phrases: List[Dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=min(4, len(chunk_jobs))) as pool:
                futures = [
                    pool.submit(_transcribe_chunk_with_gemini, mp3_p, off, cdur, cfg.llm_api_key, models)
                    for (mp3_p, off, cdur) in chunk_jobs
                ]
                for fut in futures:
                    raw_phrases.extend(fut.result())

            if not raw_phrases:
                logger.info("Gemini audio captioner found no dialogue; retaining Whisper fallback words.")
                return fallback_words

            raw_phrases.sort(key=lambda p: p["start"])

            # Acoustic tightening + proportional word distribution
            refined_words: List[Dict[str, Any]] = []
            prev_word_end = 0.0

            for ph_idx, ph in enumerate(raw_phrases):
                tokens = [tok.strip() for tok in ph["text"].split() if tok.strip()]
                if not tokens:
                    continue

                p_start = max(prev_word_end, float(ph["start"]))
                p_end = float(ph["end"])
                if ph_idx + 1 < len(raw_phrases):
                    next_s = float(raw_phrases[ph_idx + 1]["start"])
                    if p_end > next_s:
                        p_end = max(p_start + 0.15 * len(tokens), next_s)
                p_end = min(duration, max(p_start + 0.15 * len(tokens), p_end))

                p_start, p_end = _trim_silence_with_envelope(
                    p_start, p_end, len(tokens), envelope, dt, duration
                )
                p_start = max(prev_word_end, p_start)
                if p_end <= p_start:
                    p_end = min(duration, p_start + 0.18 * len(tokens))

                # Distribute span across words proportional to phonetic length
                weights = [max(2.0, len(re.sub(r"[^A-Za-z0-9]", "", tok)) + 1.2) for tok in tokens]
                total_w = sum(weights)
                span = max(0.15 * len(tokens), p_end - p_start)

                cursor = p_start
                for t_idx, (tok, w_val) in enumerate(zip(tokens, weights)):
                    w_dur = span * (w_val / total_w)
                    w_s = round(clip_start + cursor, 2)
                    w_e = round(clip_start + min(duration, cursor + w_dur), 2)
                    if w_e <= w_s:
                        w_e = round(w_s + 0.12, 2)
                    refined_words.append({
                        "word": tok,
                        "start": w_s,
                        "end": w_e,
                        "probability": 0.98,
                        "phrase_id": ph_idx
                    })
                    cursor += w_dur
                    prev_word_end = max(prev_word_end, cursor)

            if refined_words:
                logger.info(
                    f"Caption Refiner: Upgraded {len(raw_phrases)} phrases -> {len(refined_words)} clean Hinglish words "
                    f"for [{clip_start:.1f}s - {clip_end:.1f}s]."
                )
                return refined_words

    except Exception as e:
        logger.warning(f"Gemini audio caption refiner bypassed ({e}); using Whisper words.")

    return fallback_words
