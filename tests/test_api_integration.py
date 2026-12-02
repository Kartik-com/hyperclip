"""
HyperClip API Integration Test Suite
Tests FastAPI production lifecycle, async queue, SSE endpoints,
clip editor data retrieval, re-rendering cut with ASS kinetic subtitles,
and task cancellation/resumption.
"""

import sys
from pathlib import Path
import pytest
import httpx

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

BASE_URL = "http://127.0.0.1:8484"


@pytest.fixture(scope="session")
def client():
    """HTTP client targeting the local FastAPI server."""
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as cl:
        yield cl


def test_01_api_status(client):
    """Verifies that the FastAPI engine is active and reports status."""
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert "status" in data
    assert data["message"] == "FastAPI engine active"


def test_02_studio_ui_root(client):
    """Verifies that the Swiss Architectural web studio is served at root."""
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers.get("content-type", "")
    assert "<title>HyperClip Studio</title>" in res.text
    assert "NVENC GPU Active" in res.text
    assert "Faster-Whisper GPU" in res.text


def test_03_task_creation_validation(client):
    """Verifies task submission input validation."""
    # Empty source should raise 400
    res = client.post("/api/tasks", json={"source": "", "layout": "auto", "max_clips": 3})
    assert res.status_code == 400

    # Valid task creation
    res = client.post("/api/tasks", json={
        "source": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "layout": "auto",
        "max_clips": 2
    })
    assert res.status_code == 201
    data = res.json()
    assert "task_id" in data
    assert data["status"] == "queued"
    assert data["source"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_04_task_lifecycle_and_cancellation(client):
    """Tests submitting a task, inspecting state, and cancelling it immediately."""
    create_res = client.post("/api/tasks", json={
        "source": "d:/video/hyperclip/input/sample_input.mp4",
        "layout": "solo",
        "max_clips": 1
    })
    assert create_res.status_code == 201
    task_id = create_res.json()["task_id"]

    # Check task status
    get_res = client.get(f"/api/tasks/{task_id}")
    assert get_res.status_code == 200
    task_data = get_res.json()
    assert task_data["task_id"] == task_id

    # Cancel task
    cancel_res = client.post(f"/api/tasks/{task_id}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "cancelled"

    # Verify cancelled state
    check_res = client.get(f"/api/tasks/{task_id}")
    assert check_res.json()["status"] == "cancelled"


def test_05_task_resumption(client):
    """Tests checkpoint recovery and resumption of cancelled tasks."""
    # Create and immediately cancel
    create_res = client.post("/api/tasks", json={
        "source": "d:/video/hyperclip/input/sample_input.mp4",
        "layout": "auto",
        "max_clips": 1
    })
    task_id = create_res.json()["task_id"]
    client.post(f"/api/tasks/{task_id}/cancel")

    # Resume
    resume_res = client.post(f"/api/tasks/{task_id}/resume")
    assert resume_res.status_code == 200
    resumed = resume_res.json()
    assert resumed["task_id"] == task_id
    assert resumed["status"] in ("queued", "resumed", "ingesting", "completed")

    # Clean up background queue
    client.post(f"/api/tasks/{task_id}/cancel")


def test_06_clips_list(client):
    """Verifies retrieval of rendered clips with virality scores."""
    res = client.get("/api/clips")
    assert res.status_code == 200
    clips = res.json()
    assert isinstance(clips, list)
    for c in clips:
        assert "name" in c
        assert "rel_url" in c
        assert "size_mb" in c
        assert "virality_score" in c


def test_07_clip_editor_data(client):
    """Verifies that the studio editor data endpoint returns waveform amplitudes and word tokens."""
    res = client.get("/api/clips/editor_data?task_id=job_verify&clip_index=1")
    assert res.status_code == 200
    data = res.json()
    assert "waveform" in data
    assert isinstance(data["waveform"], list)
    assert len(data["waveform"]) >= 50
    assert "subtitles" in data
    assert isinstance(data["subtitles"], list)
    assert "hook_title" in data
    assert "hook_variants" in data
    assert data["duration"] > 0


def test_08_clip_rerender_nvenc(client):
    """Verifies re-rendering a clip cut with custom trim boundaries and kinetic subtitles."""
    sample_clip = BASE_DIR / "output" / "verify_test_vertical.mp4"
    if not sample_clip.exists():
        pytest.skip("Sample test clip verify_test_vertical.mp4 not present")

    payload = {
        "task_id": "job_verify_integration",
        "clip_index": 1,
        "clip_path": str(sample_clip),
        "start": 0.0,
        "end": 2.0,
        "hook_title": "SECRET STRATEGY REVEALED",
        "subtitles": [
            {"id": 1, "start": 0.0, "end": 1.0, "text": "SECRET"},
            {"id": 2, "start": 1.0, "end": 2.0, "text": "STRATEGY"}
        ],
        "layout": "auto"
    }
    res = client.post("/api/clips/rerender", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert "clip_1_edited.mp4" in data["name"]
    assert data["duration"] == 2.0
    assert Path(data["path"]).exists()
    assert data["size_mb"] > 0
