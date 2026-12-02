"""
Unit & Integration Tests for HyperClip Multi-Signal Hype Radar:
- YouTube Most Replayed Heatmap peak extraction (intro-spike suppression)
- Live Chat Velocity spike detection (typing-lag compensation & giveaway spam suppression)
- Audio Energy spike detection (local baseline z-score)
- Multi-Signal Consensus Fusion & AI Brain / Re-Ranker / Thought-Completion Snapper
"""

import json
import math
import sys
import wave
import struct
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.core.hype_radar import (
    analyze_heatmap,
    analyze_live_chat,
    analyze_audio_peaks,
    fuse_hype_signals,
)
from src.ai.brain import UniversalBrain


def test_heatmap_filters_intro_and_finds_true_peaks():
    # 100 buckets over a 1000s (16.6 min) video
    heatmap = []
    for i in range(100):
        start_t = i * 10.0
        end_t = start_t + 10.0
        val = 0.18
        if i == 0:
            val = 1.0  # Universal playback start spike at 0s -> MUST be ignored
        elif i in (34, 35):
            val = 0.94  # Real viral climax at 345s
        elif i == 72:
            val = 0.81  # Secondary peak at 725s
        heatmap.append({"start_time": start_t, "end_time": end_t, "value": val})

    peaks = analyze_heatmap(heatmap, video_duration=1000.0)
    assert len(peaks) >= 2
    # Must NOT pick the 0s intro spike
    assert all(p["timestamp"] >= 10.0 for p in peaks), f"Intro spike leaked: {peaks}"
    assert abs(peaks[0]["timestamp"] - 345.0) <= 15.0
    assert abs(peaks[1]["timestamp"] - 725.0) <= 10.0


def _make_chat_line(offset_ms: int, text: str, paid: bool = False) -> str:
    if paid:
        item = {"liveChatPaidMessageRenderer": {"message": {"runs": [{"text": text}]}}}
    else:
        item = {"liveChatTextMessageRenderer": {"message": {"runs": [{"text": text}]}}}
    return json.dumps({
        "replayChatItemAction": {
            "videoOffsetTimeMsec": str(offset_ms),
            "actions": [{"addChatItemAction": {"item": item}}]
        }
    })


def test_live_chat_velocity_and_spam_suppression(tmp_path):
    chat_file = tmp_path / "stream.live_chat.json"
    lines = []

    # 0-300s baseline: ~2 normal messages every 5s
    for sec in range(0, 300, 5):
        lines.append(_make_chat_line(sec * 1000 + 500, "nice stream bhai"))
        lines.append(_make_chat_line(sec * 1000 + 2500, "hello everyone"))

    # False positive trap at 60s-65s: 20 identical "1" giveaway poll messages
    for k in range(20):
        lines.append(_make_chat_line(60000 + k * 200, "1"))

    # True viral gaming clutch chat explosion at 185s-190s (action happened at ~180s)
    hype_msgs = [
        "W CLUTCH", "OPPPPP", "KYA SHOT THA BHAI", "HAHAHAHAHAHA",
        "NO WAY BRO", "INSANE 1V4", "GGWP", "OMG OMG", "PAGAL SHOT",
        "CLIP THAT", "LMAOOOO", "W W W", "BROOOO", "CRACKED", "GOAT"
    ]
    for k, msg in enumerate(hype_msgs):
        lines.append(_make_chat_line(185500 + k * 250, msg, paid=(k == 0)))

    chat_file.write_text("\n".join(lines), encoding="utf-8")

    spikes = analyze_live_chat(chat_file, video_duration=300.0)
    assert len(spikes) >= 1
    top = spikes[0]
    # Climax anchor shifted earlier by ~5s typing lag -> ~180-183s
    assert 175.0 <= top["timestamp"] <= 186.0, f"Unexpected top chat spike time: {top}"
    assert "live_chat_spike" in top["sources"]
    # Giveaway poll at 60s should score lower or be suppressed compared to genuine hype explosion
    assert all(abs(s["timestamp"] - 57.5) > 10.0 or s["score"] < top["score"] for s in spikes)


def test_audio_peaks_and_multi_signal_fusion(tmp_path):
    # Generate 40s 16kHz mono WAV with calm speech + loud scream burst at 24s
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    dur = 40
    samples = []
    for i in range(sr * dur):
        t = i / sr
        amp = 8000 if 23.0 <= t <= 25.5 else 600
        samples.append(int(amp * math.sin(2 * math.pi * 440 * t)))

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))

    audio_anchors = analyze_audio_peaks(str(wav_path))
    assert len(audio_anchors) >= 1
    assert 21.0 <= audio_anchors[0]["timestamp"] <= 27.0

    # Fuse Heatmap + Chat + Audio around ~24s
    fused = fuse_hype_signals(
        heatmap_anchors=[{"timestamp": 25.0, "window_start": 5.0, "window_end": 39.0, "score": 82.0, "source": "youtube_heatmap", "sources": ["youtube_heatmap"], "reason": "Heatmap peak"}],
        chat_anchors=[{"timestamp": 23.5, "window_start": 4.0, "window_end": 38.0, "score": 88.0, "source": "live_chat_spike", "sources": ["live_chat_spike"], "reason": "Chat 4.5x"}],
        audio_anchors=audio_anchors
    )
    assert len(fused) == 1
    assert fused[0]["multi_signal"] is True
    assert set(fused[0]["sources"]) == {"youtube_heatmap", "live_chat_spike", "audio_peak"}
    assert fused[0]["score"] >= 95.0


def test_brain_prompt_reranker_and_thought_completion():
    brain = UniversalBrain()

    segments = [
        {"id": 1, "start": 10.0, "end": 18.0, "text": "Okay so let us loot first and rotate slowly."},
        {"id": 2, "start": 45.0, "end": 55.0, "text": "Wait watch this guy coming from the left side."},
        {"id": 3, "start": 55.2, "end": 64.0, "text": "BOOM! Kya headshot mara hai bhai ekdum crazy clutch aur"},
        {"id": 4, "start": 64.2, "end": 72.0, "text": "pura squad wipe ho gaya maza aa gaya!"},
    ]

    hype_anchors = [{
        "timestamp": 58.0,
        "window_start": 38.0,
        "window_end": 72.0,
        "score": 96.0,
        "sources": ["youtube_heatmap", "live_chat_spike"],
        "reason": "Heatmap + Chat 5x spike"
    }]

    prompt_txt = brain._format_transcript_for_prompt(segments, hype_anchors=hype_anchors)
    assert "AUDIENCE & HYPE RADAR ANCHORS" in prompt_txt
    assert "58.0s" in prompt_txt

    # Verify Thought-Completion Snapper refuses to cut off on dangling connector "aur" at 64.0s
    # and extends forward to complete the sentence at 72.0s!
    words = []
    for s in segments:
        ws = s["text"].split()
        step = (s["end"] - s["start"]) / len(ws)
        for idx, w in enumerate(ws):
            words.append({
                "word": w,
                "start": round(s["start"] + idx * step, 2),
                "end": round(s["start"] + (idx + 0.85) * step, 2)
            })

    raw_picks = [{"id": 1, "start": 45.0, "end": 64.0, "virality_score": 88, "title": "Clutch", "hook_variants": {"shock_fact": "INSANE CLUTCH..."}}]
    snapped = brain.snap_bounds_to_speech(raw_picks, words=words, segments=segments)
    assert snapped[0]["end"] > 66.0, f"Clip should extend past dangling 'aur' to complete thought, got {snapped[0]['end']}"

    reranked = brain.comparative_rerank(snapped, total_video_duration=100.0, hype_anchors=hype_anchors, max_clips=1)
    assert len(reranked) == 1
    assert reranked[0]["metrics"]["audience_hype"] >= 90.0
    assert "youtube_heatmap" in reranked[0].get("hype_sources", [])
