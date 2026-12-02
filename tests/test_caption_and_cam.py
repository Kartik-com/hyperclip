"""
Unit Tests for Universal Webcam Position Detection, Layout Routing,
Whisper Hallucination Filters, and Monotonic Hinglish ASS Caption Generation.
"""

import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.compositor.layout import LayoutCompositor, TrackingAnalysis
from src.core.transcriber import _is_hallucinated_text
from src.subtitles.caption_refiner import sanitize_hinglish_phrase
from src.subtitles.sub_generator import SubtitleGenerator, _is_valid_word


def test_whisper_hallucination_and_phrase_sanitizer():
    assert _is_hallucinated_text("S .I .M .A .G .L.") is True
    assert _is_hallucinated_text("ouch shit ouch shit ouch shit ouch shit") is True
    assert _is_hallucinated_text("Bhai kya shot mara hai!") is False

    assert _is_valid_word(".I") is False
    assert _is_valid_word("BRO") is True

    # Sanitizer converts Devanagari and strips stray Hangul/foreign glyphs
    cleaned = sanitize_hinglish_phrase("भाई a페이스 cam off karke")
    assert "bhai" in cleaned.lower()
    assert "페이스" not in cleaned


def test_subtitle_chunks_never_bridge_silence_or_overlap(tmp_path):
    sub_gen = SubtitleGenerator()
    words = [
        {"word": "Ye", "start": 0.0, "end": 0.30},
        {"word": "gun", "start": 0.30, "end": 0.40},  # short word that used to stretch past 0.41
        {"word": "hai", "start": 0.41, "end": 0.90},
        # 5-second silence gap -> MUST start a new chunk!
        {"word": "Oh", "start": 6.20, "end": 6.45},
        {"word": "bhai", "start": 6.45, "end": 6.90},
    ]

    chunks = sub_gen._chunk_words(words)
    assert len(chunks) == 2, f"Words separated by 5s gap must split into 2 chunks, got {chunks}"
    assert [w["word"] for w in chunks[0]] == ["Ye", "gun", "hai"]
    assert [w["word"] for w in chunks[1]] == ["Oh", "bhai"]

    out_ass = tmp_path / "monotonic.ass"
    sub_gen.generate_ass(words, clip_start=0.0, clip_end=8.0, output_ass_path=out_ass, layout_type="gaming_facecam")
    lines = [ln for ln in out_ass.read_text(encoding="utf-8-sig").splitlines() if ln.startswith("Dialogue: 0,")]

    def _to_sec(ts: str) -> float:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    prev_end = -1.0
    for ln in lines:
        parts = ln.split(",", 3)
        st = _to_sec(parts[1])
        en = _to_sec(parts[2])
        assert en > st, f"Zero/negative duration line: {ln}"
        assert st >= prev_end - 0.015, f"Overlapping Dialogue timestamps! prev_end={prev_end}, curr_start={st}: {ln}"
        prev_end = en


def test_universal_cam_positions_filtergraph_and_routing():
    compositor = LayoutCompositor(output_width=1080, output_height=1920)

    # Top-Center cam: gameplay must crop BELOW cam (y = fy + fh)
    tc_graph = compositor.build_filter_graph("gaming_facecam", facecam_box=(0.40, 0.02, 0.20, 0.25))
    assert "ih*0.2700" in tc_graph

    # Bottom-Center cam: gameplay must crop ABOVE cam (height = fy, y = 0)
    bc_graph = compositor.build_filter_graph("gaming_facecam", facecam_box=(0.40, 0.70, 0.20, 0.28))
    assert "ih*0.7000" in bc_graph

    # Top-Right cam: gameplay crops from left side (0:0)
    tr_graph = compositor.build_filter_graph("gaming_facecam", facecam_box=(0.72, 0.04, 0.22, 0.28))
    assert ":ih:0:0" in tr_graph

    # Full-screen presenter clip when user requested gaming_facecam -> routes cleanly to solo
    fullscreen_analysis = TrackingAnalysis(
        static_crop_box=(400, 0, 608, 1080),
        crop_expr=None,
        recommended_layout="solo",
        tracking_mode="face",
        confidence=0.93,
        detected_faces=15,
        is_multi_subject=False,
        is_wide_content=False,
        facecam_box=None
    )
    assert compositor.resolve_layout("gaming_facecam", fullscreen_analysis) == "solo"
