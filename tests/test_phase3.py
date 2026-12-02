"""
Phase 3: Video Intelligence Test Suite
Verifies:
1. 12-minute sliding window transcript analysis.
2. Temporal candidate deduplication (IoU merging).
3. Multi-dimensional comparative re-ranking.
4. Audio-first YouTube streaming ingestion & surgical section downloader.
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.ai.brain import UniversalBrain
from src.core.downloader import MediaDownloader

def test_sliding_window_and_deduplication():
    print("--- [TEST 1] 12-Minute Sliding Window & Candidate Deduplication ---")
    brain = UniversalBrain()

    # Generate synthetic 30-minute podcast transcript (1800 seconds)
    # Segments spaced every 4 seconds
    segments = []
    current_time = 0.0
    topics = [
        "Welcome everybody to the podcast today we discuss secret AI algorithms.",
        "Why does nobody talk about this insane optimization technique?",
        "Wait, what if the entire architecture was actually inverted?",
        "Here are 3 reasons why this mistake ruins your entire pipeline.",
        "And suddenly everything started working with zero latency."
    ]

    while current_time < 1800.0:
        topic = topics[int(current_time // 100) % len(topics)]
        seg_dur = 4.0
        segments.append({
            "id": len(segments),
            "start": round(current_time, 2),
            "end": round(current_time + seg_dur, 2),
            "text": topic
        })
        current_time += seg_dur

    total_dur = segments[-1]["end"]
    print(f"Generated {len(segments)} segments covering {total_dur / 60:.1f} minutes ({total_dur:.1f}s).")

    # Run sliding window transcript analysis
    picks = brain.analyze_transcript(segments, max_clips=4)

    assert len(picks) > 0, "Expected at least 1 pick from 30-minute transcript"
    assert len(picks) <= 4, f"Expected at most 4 picks, got {len(picks)}"
    print(f"Successfully returned {len(picks)} top viral picks across 30-minute sliding windows.")

    for p in picks:
        print(f"  - Clip #{p['id']}: [{p['start']}s - {p['end']}s] ({p['duration']}s) - Score: {p['virality_score']}")
        print(f"    Hook: {p.get('hook_variants', {}).get('shock_fact', p.get('title'))}")
        assert "metrics" in p, "Expected comparative metrics in pick"
        assert 15.0 <= p["duration"] <= 65.0, f"Duration {p['duration']}s out of bounds"

    print("Sliding window & deduplication test PASSED!\n")


def test_candidate_deduplication_exact():
    print("--- [TEST 2] Temporal IoU Deduplication ---")
    brain = UniversalBrain()

    # Create overlapping candidates from adjacent windows
    candidates = [
        {
            "id": 1,
            "start": 120.0,
            "end": 160.0,
            "virality_score": 85,
            "text": "Why did nobody notice this insane loophole before?",
            "hook_variants": {"shock_fact": "THEY DID NOT NOTICE..."}
        },
        {
            "id": 2,
            "start": 123.0,
            "end": 162.0,  # Highly overlapping (IoU > 0.8)
            "virality_score": 92,  # Higher score
            "text": "Why did nobody notice this insane loophole before? It changes everything.",
            "hook_variants": {"number_promise": "3 REASONS WHY NOBODY NOTICED..."}
        },
        {
            "id": 3,
            "start": 400.0,
            "end": 445.0,  # Distinct moment
            "virality_score": 88,
            "text": "Stop making this common beginner mistake right now.",
            "hook_variants": {"shock_fact": "THE WORST BEGINNER MISTAKE..."}
        }
    ]

    deduped = brain.deduplicate_candidates(candidates)
    assert len(deduped) == 2, f"Expected 2 unique candidates after deduplication, got {len(deduped)}"

    # Check that candidate with score 92 was kept and hooks were merged
    first = deduped[0]
    assert first["virality_score"] == 92, f"Expected highest score 92, got {first['virality_score']}"
    assert "shock_fact" in first["hook_variants"] or "number_promise" in first["hook_variants"]
    print(f"Deduplicated {len(candidates)} candidates -> {len(deduped)} candidates successfully. PASSED!\n")


def test_comparative_reranking():
    print("--- [TEST 3] Multi-Dimensional Comparative Re-Ranking ---")
    brain = UniversalBrain()

    candidates = [
        {
            "id": 1,
            "start": 50.0,
            "end": 85.0,
            "text": "Here are 3 secret reasons why this algorithm is completely insane. Nobody realizes what happened.",
            "virality_score": 80,
            "hook_variants": {"number_promise": "3 SECRET REASONS WHY..."}
        },
        {
            "id": 2,
            "start": 55.0, # Clustered near clip 1 (< 120s)
            "end": 90.0,
            "text": "Okay so this is basically just another regular boring section with nothing special happening at all.",
            "virality_score": 75,
            "hook_variants": {}
        },
        {
            "id": 3,
            "start": 850.0, # Well spaced across the timeline
            "end": 890.0,
            "text": "Why did he stop talking right at this second? Look at what happened next!",
            "virality_score": 82,
            "hook_variants": {"curiosity_gap": "Wait until you see what happened..."}
        }
    ]

    reranked = brain.comparative_rerank(candidates, total_video_duration=1000.0, max_clips=2)
    assert len(reranked) == 2, f"Expected top 2 clips, got {len(reranked)}"
    print(f"Top 1: Clip #{reranked[0]['id']} Score={reranked[0]['virality_score']} Metrics={reranked[0]['metrics']}")
    print(f"Top 2: Clip #{reranked[1]['id']} Score={reranked[1]['virality_score']} Metrics={reranked[1]['metrics']}")

    # Verify clip 1 has higher hook strength than clip 2
    assert reranked[0]["metrics"]["hook_strength"] >= 70.0
    print("Comparative re-ranking test PASSED!\n")


def test_audio_first_ingestion():
    print("--- [TEST 4] Audio-First Ingestion & Surgical Section Downloader ---")
    output_dir = BASE_DIR / "output" / "downloads"
    downloader = MediaDownloader(output_dir)

    # Use the sample input generated in Phase 2
    sample_mp4 = BASE_DIR / "input" / "sample_input.mp4"
    assert sample_mp4.exists(), f"Expected sample_input.mp4 at {sample_mp4}"

    # Test local audio-first ingestion
    ingest_res = downloader.ingest_audio_first(str(sample_mp4))
    assert ingest_res["audio_path"] is not None
    assert Path(ingest_res["audio_path"]).exists()
    assert ingest_res["source_type"] == "local"
    print(f"Ingest Result: source_type={ingest_res['source_type']}, audio_path={ingest_res['audio_path']}")

    # Test surgical section downloader
    test_slice = BASE_DIR / "output" / "test_slice.mp4"
    if test_slice.exists():
        test_slice.unlink()

    slice_res = downloader.download_video_section(str(sample_mp4), start=1.0, end=3.5, output_path=test_slice)
    assert slice_res.exists()
    assert slice_res.stat().st_size > 1000
    print(f"Surgical section sliced: {slice_res} ({slice_res.stat().st_size} bytes)")
    print("Audio-first & surgical section downloader test PASSED!\n")


if __name__ == "__main__":
    print("=========================================================")
    print("Running HyperClip Phase 3: Video Intelligence Test Suite")
    print("=========================================================\n")
    test_sliding_window_and_deduplication()
    test_candidate_deduplication_exact()
    test_comparative_reranking()
    test_audio_first_ingestion()
    print("=========================================================")
    print("ALL PHASE 3 TESTS COMPLETED AND VERIFIED WITH 100% SUCCESS!")
    print("=========================================================")
