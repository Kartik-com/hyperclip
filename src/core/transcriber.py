"""
Local GPU-Accelerated Transcriber for HyperClip.
Uses faster-whisper with NVIDIA CUDA acceleration on the RTX 3050 (or CPU fallback).
Extracts word-level timestamps for animated captions and surgical video cuts.
"""

import os
import re
import logging
from typing import Dict, Any, List

logger = logging.getLogger("hyperclip.transcriber")

def _is_hallucinated_text(text: str) -> bool:
    """Detects repeating character loops, word repetition loops, dotted junk, or empty tokens."""
    clean = (text or "").strip()
    if not clean:
        return True
    if "\ufffd" in clean:
        return True
    # Repeating character loops: 4 or more of the same character (e.g. 'aaaa', '\u0688\u0688\u0688\u0688')
    if re.search(r"(.)\1{3,}", clean):
        return True
    # Single-letter dotted hallucinations like "S .I .M .A .G .L."
    if re.search(r"(?:^|\s)(?:\.?[A-Za-z]\.?\s+){3,}", clean):
        return True
    # Repeating word / bigram loops inside a segment (e.g. "ouch shit ouch shit ouch")
    tokens = [t.lower().strip(".,!?") for t in clean.split() if t.strip(".,!?")]
    if len(tokens) >= 6:
        unique_ratio = len(set(tokens)) / len(tokens)
        if unique_ratio <= 0.35:
            return True
    # If a long word has extremely low character diversity (e.g. 15 chars with only 2 unique chars)
    if len(clean) > 15 and len(set(clean)) <= 2:
        return True
    return False

_CAN_USE_CUDA = None
_CACHED_MODELS = {}

def probe_cuda_support() -> bool:
    """Probes whether NVIDIA CUDA and cublas64_12.dll runtime are genuinely usable."""
    global _CAN_USE_CUDA
    if _CAN_USE_CUDA is not None:
        return _CAN_USE_CUDA
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() <= 0:
            _CAN_USE_CUDA = False
            return False
        import ctypes
        ctypes.cdll.LoadLibrary("cublas64_12.dll")
        _CAN_USE_CUDA = True
        return True
    except Exception:
        _CAN_USE_CUDA = False
        return False

class LocalTranscriber:
    def __init__(self, model_size: str = "base", device: str = "auto"):
        self.model_size = model_size
        self.device = device
        self._model = None

    def _load_model(self):
        cache_key = (self.model_size, self.device)
        if cache_key in _CACHED_MODELS:
            self._model = _CACHED_MODELS[cache_key]
            return self._model
            
        from faster_whisper import WhisperModel

        if self.device == "auto":
            use_cuda = probe_cuda_support()
            selected_device = "cuda" if use_cuda else "cpu"
            compute_type = "float16" if use_cuda else "int8"
        elif self.device == "cuda":
            if not probe_cuda_support():
                logger.warning("CUDA requested but cublas64_12.dll runtime is not found. Falling back to CPU with int8 quantization.")
                selected_device = "cpu"
                compute_type = "int8"
            else:
                selected_device = "cuda"
                compute_type = "float16"
        else:
            selected_device = "cpu"
            compute_type = "int8"

        num_threads = max(4, os.cpu_count() or 4) if selected_device == "cpu" else 4
        logger.info(f"Loading faster-whisper '{self.model_size}' on {selected_device} ({compute_type}, threads={num_threads})...")
        model = WhisperModel(self.model_size, device=selected_device, compute_type=compute_type, cpu_threads=num_threads)
        _CACHED_MODELS[cache_key] = model
        self._model = model
        return self._model

    def transcribe(self, audio_path: str, language: str = None) -> Dict[str, Any]:
        """
        Transcribes the audio file and extracts word-level timing data.
        Optimized with beam_size=1 greedy decoding, condition_on_previous_text=False
        to prevent repetitive token loops, and repetition penalties.
        """
        model = self._load_model()
        segments_generator, info = model.transcribe(
            audio_path,
            language=language,
            initial_prompt="Are bhai kya shot tha! Watch this insane clutch, headshot, squad wipe, OP gameplay.",
            word_timestamps=True,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.2,
            no_speech_threshold=0.55,
            repetition_penalty=1.25,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=450)
        )
        segments = []
        all_words = []
        last_logged_time = 0.0
        for seg in segments_generator:
            seg_text = str(seg.text).strip()
            if _is_hallucinated_text(seg_text):
                continue

            words_in_seg = []
            if seg.words:
                for w in seg.words:
                    word_str = str(w.word).strip()
                    if _is_hallucinated_text(word_str):
                        continue
                    word_item = {
                        "word": word_str,
                        "start": round(float(w.start), 2),
                        "end": round(float(w.end), 2),
                        "probability": round(float(w.probability), 2)
                    }
                    words_in_seg.append(word_item)
                    all_words.append(word_item)

            if not words_in_seg and not seg_text:
                continue

            segments.append({
                "id": int(seg.id),
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": seg_text,
                "words": words_in_seg
            })

            if seg.end - last_logged_time >= 20.0 or seg.end >= info.duration:
                last_logged_time = seg.end
                pct = int((seg.end / max(1.0, info.duration)) * 100)
                logger.info(
                    f"Transcribing audio: {int(seg.end // 60):02d}:{int(seg.end % 60):02d} / "
                    f"{int(info.duration // 60):02d}:{int(info.duration % 60):02d} ({pct}%)"
                )

        return {
            "language": str(info.language),
            "language_probability": round(float(info.language_probability), 2),
            "duration": round(float(info.duration), 2),
            "segments": segments,
            "words": all_words
        }
