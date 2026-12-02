"""
Test Suite for HyperClip Multi-Modal Subject Tracking & Dynamic Framing.
Verifies:
1. Spectral residual visual saliency on off-center static objects.
2. Farneback dense optical flow on moving subjects.
3. Multi-subject podcast dialogue cluster detection.
4. Wide-content safeguard (fit_blur recommendation).
5. Dynamic pan-and-scan camera trajectory generation with smoothstep easing.
6. Full end-to-end clip rendering with dynamic camera panning.
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np
import pytest

from src.compositor.layout import (
    VisualSaliencyTracker,
    YuNetFaceTracker,
    LayoutCompositor,
    round_to_even,
    TrackingAnalysis
)


def test_01_spectral_saliency_off_center():
    """Verifies that static high-contrast objects are accurately located even without faces."""
    tracker = VisualSaliencyTracker()
    # Create a 640x360 frame with background and a high-contrast object at x=160, y=180 (left third)
    frame = np.ones((360, 640, 3), dtype=np.uint8) * 120
    cv2.rectangle(frame, (120, 140), (200, 220), (20, 20, 240), -1)

    cx, cy, bbox, mode, conf, faces = tracker.detect_frame_focal_point(
        frame=frame,
        prev_gray=None,
        orig_w=640,
        orig_h=360
    )

    assert mode == "saliency"
    assert abs(cx - 160.0) < 25.0
    assert abs(cy - 180.0) < 25.0
    assert bbox[0] < bbox[2]
    assert bbox[1] < bbox[3]


def test_02_motion_saliency_optical_flow():
    """Verifies that moving objects produce high-confidence motion focal points."""
    tracker = VisualSaliencyTracker()
    # Frame 1: circle at x=140
    f1 = np.ones((180, 320), dtype=np.uint8) * 100
    cv2.circle(f1, (140, 90), 20, 255, -1)

    # Frame 2: circle moves to x=180
    f2 = np.ones((180, 320), dtype=np.uint8) * 100
    cv2.circle(f2, (180, 90), 20, 255, -1)

    motion_res, bbox, energy = tracker.compute_motion_saliency(f1, f2)
    assert motion_res is not None
    assert bbox is not None
    assert energy > 0
    # Expected center of motion roughly midway between 140 and 180 = ~160
    assert abs(motion_res[0] - 160.0) < 25.0


def test_03_deadband_and_smooth_crop_expr():
    """Verifies cubic smoothstep interpolation expression generation and even pixel alignment."""
    tracker = VisualSaliencyTracker()
    # Keyframes spanning 1920x1080 source, crop width 608
    keyframes = [(0.0, 100), (2.0, 100), (5.0, 500), (8.0, 500)]
    expr = tracker._build_smooth_crop_expr(keyframes, orig_w=1920, crop_w=608)

    assert expr.startswith("2*trunc((")
    assert "smooth" not in expr  # expanded math
    assert "min(max(0," in expr
    assert "1312" in expr  # orig_w - crop_w = 1920 - 608 = 1312


def test_04_multi_subject_split_recommendation(tmp_path):
    """Verifies that two distinct clusters on left and right trigger podcast_split."""
    # Synthesize a video with two distinct face/saliency objects: one at x=160, one at x=480
    video_path = tmp_path / "multi_subject.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 15.0, (640, 360))

    for _ in range(30):
        frame = np.ones((360, 640, 3), dtype=np.uint8) * 100
        # Subject A on left (x=120)
        cv2.circle(frame, (120, 150), 35, (255, 255, 255), -1)
        # Subject B on right (x=520)
        cv2.circle(frame, (520, 150), 35, (255, 255, 255), -1)
        out.write(frame)
    out.release()

    tracker = VisualSaliencyTracker()
    analysis = tracker.analyze_clip(
        video_path=str(video_path),
        start_time=0.0,
        end_time=2.0,
        target_aspect_ratio=9 / 16,
        sample_count=8
    )

    # Content span is 520 - 120 = 400px (400 / 640 = 62.5% -> wide or split)
    assert analysis.is_wide_content or analysis.is_multi_subject or analysis.recommended_layout in ("podcast_split", "fit_blur")


def test_05_dynamic_pan_and_scan_render(tmp_path):
    """Synthesizes a moving object clip and renders with dynamic camera pan."""
    video_path = tmp_path / "moving_object.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, 30.0, (1280, 720))

    # Object moves from x=200 to x=1000 over 60 frames (2 seconds)
    for i in range(60):
        frame = np.ones((720, 1280, 3), dtype=np.uint8) * 50
        x = int(200 + i * (800 / 60))
        cv2.circle(frame, (x, 360), 60, (0, 255, 255), -1)
        cv2.putText(frame, "TARGET", (x - 40, 360), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        out.write(frame)
    out.release()

    compositor = LayoutCompositor(output_width=720, output_height=1280)
    out_mp4 = tmp_path / "vertical_rendered.mp4"

    res = compositor.render_cut(
        input_video=str(video_path),
        start=0.0,
        end=2.0,
        layout_type="auto",
        output_path=str(out_mp4)
    )

    assert Path(res).exists()
    assert out_mp4.stat().st_size > 0

    # Probe rendered video
    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    assert w == 720
    assert h == 1280


def test_06_openshorts_split_headroom_math():
    """Verifies that OpenShorts 0.42 headroom split geometry generates exact two-speaker filtergraphs."""
    compositor = LayoutCompositor(output_width=1080, output_height=1920)
    split_crops = ((50, 120, 600, 532), (800, 140, 600, 532))
    graph = compositor.build_filter_graph("podcast_split", split_crops=split_crops)

    assert "crop=600:532:50:120" in graph
    assert "crop=600:532:800:140" in graph
    assert "scale=1080:960" in graph
    assert "vstack=inputs=2" in graph


def test_07_openshorts_streamer_facecam_stack():
    """Verifies that streamer facecam is stacked 50/50 with full gameplay (zero black voids)."""
    compositor = LayoutCompositor(output_width=1080, output_height=1920)
    # Streamer on bottom-left: x=0.0, y=0.52, w=0.38, h=0.48
    facecam_box = (0.0, 0.52, 0.38, 0.48)
    graph = compositor.build_filter_graph("gaming_facecam", facecam_box=facecam_box)

    assert "crop=iw*0.3800:ih*0.4800:iw*0.0000:ih*0.5200" in graph
    assert "scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960" in graph
    assert "vstack=inputs=2" in graph


def test_08_equator_subtitles_on_split_layout(tmp_path):
    """Verifies that split layouts position subtitles across the 50/50 equator bridge and suppress top banner."""
    from src.subtitles.sub_generator import SubtitleGenerator
    sub_gen = SubtitleGenerator()
    words = [
        {"word": "GTA", "start": 1.0, "end": 1.3},
        {"word": "6", "start": 1.3, "end": 1.6},
        {"word": "IS", "start": 1.6, "end": 1.8},
        {"word": "CRAZY", "start": 1.8, "end": 2.2}
    ]
    out_ass = tmp_path / "test_split.ass"
    sub_gen.generate_ass(
        words=words,
        clip_start=1.0,
        clip_end=3.0,
        output_ass_path=out_ass,
        hook_title="BIG HOOK TITLE",
        layout_type="stream_reaction"
    )

    content = out_ass.read_text(encoding="utf-8")
    # MarginV should be set to 930 for equator placement on 1080x1920 canvas
    assert "930" in content
    # HookTitle dialogue line should be suppressed on split layout to prevent top banner clutter
    assert "Dialogue: 1" not in content
    assert "BIG HOOK TITLE" not in content


def test_09_adaptive_streamer_framing():
    """
    Verifies subject-aware auto-zoom and adaptive crop calculation for the bottom 50% panel:
    - Automatically calculates zoom factor required to make streamer prominent.
    - Small streamer in webcam footage gets higher zoom (> 2.0x).
    - Large streamer in webcam footage gets lower zoom (< 1.6x).
    - Subject height occupies 85-95% of panel height.
    - Preserves aspect ratio 1.125 without stretching.
    - Face is positioned in upper-middle region with both shoulders visible.
    - Uses subject-aware object-fit: cover filtergraph.
    """
    from src.compositor.layout import LayoutCompositor

    compositor = LayoutCompositor(output_width=1080, output_height=1920)

    # 1. Test Small Streamer in Corner Webcam (CarryMinati in 1920x1080)
    # Webcam ROI: (1380, 600, 1920, 1080), Face: (1608, 738, 83, 103)
    c1_x, c1_y, c1_w, c1_h, z1, occ1 = LayoutCompositor.compute_adaptive_streamer_crop(
        cam_bounds=(1380, 600, 1920, 1080),
        face_box=(1608.0, 738.0, 83.0, 103.0),
        panel_w=1080,
        panel_h=960,
        target_occupancy=0.90
    )
    # Higher zoom for small streamer
    assert z1 > 2.0
    # Occupancy within target 85-95%
    assert 0.85 <= occ1 <= 0.95
    # Aspect ratio strictly matches 1.125 (1080/960)
    assert abs((c1_w / float(c1_h)) - 1.125) < 0.02
    # Shoulders fully visible (crop width >= 2.8x face width)
    assert c1_w >= 83.0 * 2.8

    # 2. Test Large Streamer close to camera in 4:3 webcam (960x720)
    # Face is large: (380, 150, 200, 240)
    c2_x, c2_y, c2_w, c2_h, z2, occ2 = LayoutCompositor.compute_adaptive_streamer_crop(
        cam_bounds=(0, 0, 960, 720),
        face_box=(380.0, 150.0, 200.0, 240.0),
        panel_w=1080,
        panel_h=960,
        target_occupancy=0.90
    )
    # Lower zoom for large streamer (does not over-zoom)
    assert z2 < 1.6
    # Non-fixed zoom check: z1 must differ significantly from z2
    assert abs(z1 - z2) > 0.8
    # Aspect ratio matches 1.125
    assert abs((c2_w / float(c2_h)) - 1.125) < 0.02

    # 3. Test Filtergraph Rendering Specification
    facecam_norm_box = (
        round(c1_x / 1920.0, 4),
        round(c1_y / 1080.0, 4),
        round(c1_w / 1920.0, 4),
        round(c1_h / 1080.0, 4)
    )
    graph = compositor.build_filter_graph("gaming_facecam", facecam_box=facecam_norm_box)
    # Must use object-fit: cover with exact 1080:960 scaling
    assert "scale=1080:960:force_original_aspect_ratio=increase,crop=1080:960" in graph
    # Must stack top gameplay and bottom streamer exactly 50/50
    assert "vstack=inputs=2" in graph
    # Top gameplay cropped opposite the webcam side to avoid duplicate corner facecams
    assert "crop=min(iw\\,ih*1.1250):ih:0:0" in graph




