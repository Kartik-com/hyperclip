"""
HyperClip Studio - Production FastAPI Entry Point
Spawns Uvicorn async server hosting FastAPI app, background workers, and SSE progress hub.
"""

import os
import sys
import logging
from pathlib import Path
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

# Configure logging so all application and library logs stream to stdout and engine.log
LOG_FILE = BASE_DIR / "engine.log"
log_handlers = [
    logging.StreamHandler(sys.stdout),
    logging.FileHandler(LOG_FILE, encoding="utf-8", mode="a")
]
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=log_handlers,
    force=True
)

# Ensure bin directory (with ffmpeg.exe) is in PATH
BIN_DIR = BASE_DIR / "bin"
if BIN_DIR.exists():
    os.environ["PATH"] = str(BIN_DIR) + os.pathsep + os.environ.get("PATH", "")

from src.api.app import app

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8484))
    host = os.getenv("HOST", "0.0.0.0")
    print(f"🚀 Launching HyperClip Production FastAPI Engine on http://localhost:{port}...", flush=True)
    uvicorn.run(app, host=host, port=port, log_level="info")
