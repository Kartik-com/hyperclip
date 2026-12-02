<p align="center">
  <h1 align="center">⚡ HyperClip</h1>
  <p align="center"><strong>The 100% Free, Local-First AI Video Clipper & Multi-Signal Virality Engine</strong></p>
  <p align="center">Turn long-form videos &amp; livestreams into viral 9:16 Shorts with YouTube Most Replayed Heatmaps, Live Chat Velocity Detection, Universal Webcam Auto-Zoom, and crisp Roman Hinglish captions.</p>
</p>

<p align="center">
  <a href="https://github.com/Kartik-com/hyperclip/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Hardware-GPU_NVENC_|_CPU-76B900?style=for-the-badge&logo=nvidia" alt="GPU NVENC and CPU Fallback">
  <img src="https://img.shields.io/badge/Python-3.10_|_3.11_|_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Captions-Hinglish_+_English-FFD400?style=for-the-badge" alt="Roman Hinglish and English Captions">
  <img src="https://img.shields.io/badge/Cloud_Bills-$0_Free-brightgreen?style=for-the-badge" alt="Zero Cloud Cost">
  <a href="https://github.com/Kartik-com/hyperclip/pulls"><img src="https://img.shields.io/badge/PRs-Welcome-orange.svg?style=for-the-badge" alt="PRs Welcome"></a>
</p>

---

<p align="center">
  <img src="assets/hyperclip_pipeline_hero.jpg" alt="HyperClip Multi-Signal AI Video Clipper Pipeline" width="100%">
</p>

---

## 📌 Table of Contents

- [🔥 Why HyperClip?](#-why-hyperclip)
- [✨ Key Features](#-key-features)
- [📊 HyperClip vs Commercial Clippers](#-hyperclip-vs-commercial-clippers)
- [🖥️ HyperClip Studio (Web UI)](#️-hyperclip-studio-web-ui)
- [🎮 50/50 Adaptive Gaming &amp; Reaction Engine](#-5050-adaptive-gaming--reaction-engine)
- [📐 Supported Framing Layouts](#-supported-framing-layouts)
- [🚀 Quick Start Guide](#-quick-start-guide)
  - [Prerequisites](#prerequisites)
  - [1-Click Windows Setup](#1-click-windows-setup)
  - [Manual Setup (Windows, Linux, macOS)](#manual-setup-windows-linux-macos)
  - [Docker Deployment](#docker-deployment)
  - [AI Brain Configuration](#ai-brain-configuration)
- [💻 Usage Guide](#-usage-guide)
  - [Option A: Web Studio UI (Recommended)](#option-a-web-studio-ui-recommended)
  - [Option B: Autonomous CLI](#option-b-autonomous-cli)
- [🏗️ Architecture &amp; Directory Structure](#️-architecture--directory-structure)
- [🧪 Testing](#-testing)
- [🤝 Contributing](#-contributing)
- [📄 License &amp; Author](#-license--author)

---

## 🔥 Why HyperClip?

Commercial SaaS clippers charge **$29–$49/month**, cap monthly minutes, choke on mixed Hindi-English (Hinglish) gaming slang, and miss real audience hype.

**HyperClip runs directly on your machine with full control:**
- 💸 **Zero SaaS Subscriptions**: Local `faster-whisper` + `yt-dlp` + OpenCV YuNet + FFmpeg NVENC, paired with free-tier Gemini, Groq, or offline Ollama.
- 🎯 **Multi-Signal Viral Discovery**: Doesn't just guess from text — fuses **YouTube Most Replayed Heatmaps**, **Live Chat Velocity Spikes**, and **Audio Excitement Peaks** before scoring clips.
- ✂️ **Audio-First &amp; Surgical Downloads**: Extracts lightweight audio first, identifies the top clips, and downloads *only* those exact video sections (with automatic slice-audio repair if a stream segment truncates).
- 🔒 **Zero Watermarks &amp; Full Customization**: Bundled fonts (`Anton`), safe-zone controls, and self-hosted FastAPI + SSE dashboard.

---

## ✨ Key Features

- **📡 Multi-Signal Hype Radar (`src/core/hype_radar.py`)**:
  - **YouTube Most Replayed Heatmap**: Extracts YouTube's `heatmap` replay peaks while automatically filtering out false `0:00` intro playback spikes.
  - **Live Chat Velocity &amp; Hype Tokens**: Analyzes `live_chat` replays in 5-second rolling windows, compensates `-5s` for viewer typing lag, boosts gaming reaction tokens (`W`, `OP`, `CLUTCH`, `HAHA`, `KYA`, SuperChats), and suppresses giveaway/poll spam (`"1"`, `"2"`, `"yes"`).
  - **Audio Excitement Peaks**: Computes rolling local-baseline RMS z-scores to locate screams, laughter bursts, and clutch peaks.
- **🧠 Gemini AI Brain + Thought-Completion Snapper (`src/ai/brain.py`)**:
  - Evaluates 12-minute sliding windows with 2-minute overlaps, merges duplicate candidates via temporal IoU, and injects `[AUDIENCE HYPE ANCHOR]` tags straight into the transcript.
  - **Never cuts off mid-sentence**: Looks ahead for acoustic pauses ($\ge 400\text{ms}$), penalizes dangling connectors (`aur`, `lekin`, `ki`, `and`, `so`, `because`), and preserves setup $\rightarrow$ climax $\rightarrow$ payoff arcs.
- **🗣️ Crisp Roman Hinglish + English Captions (`src/subtitles/`)**:
  - **Gemini Audio Caption Refiner (`caption_refiner.py`)**: Listens to 12-second active audio chunks to output clean natural Roman Hinglish (`"AISI MACHINE LAGAUNGA"`, `"PAAS JAUN KYA?"`) even over loud gunfire/SFX, trimmed with WAV RMS envelopes and proportional word timing.
  - **Devanagari Romanizer (`romanize.py`)**: Colloquial Hinglish dictionary + phonetic fallback ensures subtitles never render broken glyphs or Devanagari on Shorts.
  - **Monotonic Kinetic ASS (`sub_generator.py`)**: Bundled `Anton` typography with `9px` black stroke, electric neon-yellow active word pop, silence-gap chunk breaking, and zero overlapping Dialogue lines.
- **📷 Universal 7-Position Webcam + PIP Lock (`src/compositor/layout.py`)**:
  - Detects streamer cams in **any position** (top-left, top-right, bottom-left, bottom-right, top-center, bottom-center, mid-edges, or borderless green-screen overlays).
  - Uses temporal Sobel edge projection to lock cleanly inside rectangular OBS PIP frames, applies subject-aware auto-zoom (**85–95%** panel height occupancy), and automatically switches to `solo` full-screen framing when a streamer switches scenes mid-stream.

---

## 📊 HyperClip vs Commercial Clippers

| Capability | SaaS Clippers | **⚡ HyperClip** |
| :--- | :---: | :---: |
| **Pricing &amp; Quotas** | $12–$49/mo &amp; minute caps | **Free &amp; Open Source (Unlimited)** |
| **Watermarks** | Free plans watermarked | **None** |
| **YouTube Heatmap + Live Chat Radar** | Rare / Paid tier | **Built-in (`yt-dlp` + Velocity Z-Score)** |
| **Hinglish &amp; Indian Gaming Slang** | Frequent gibberish | **Gemini Audio Refiner + Romanizer** |
| **Different Webcam Positions** | Fixed corner assumptions | **Universal Clustering + PIP Border Lock** |
| **Scene-Switch Handling** | Crops empty corner | **Per-Clip `resolve_layout()` Auto-Switch** |
| **Hardware Acceleration** | Cloud queue | **Local NVIDIA NVENC + CPU Fallback** |

---

## 🖥️ HyperClip Studio (Web UI)

Launch the local FastAPI + SSE Studio interface at **`http://localhost:8484`** to queue YouTube links or local videos, monitor live pipeline stages, adjust layout presets, and preview/re-render vertical clips:

<p align="center">
  <img src="assets/studio_dashboard.png" alt="HyperClip 2.0 Web Studio UI" width="100%">
</p>

---

## 🎮 50/50 Adaptive Gaming &amp; Reaction Engine

When processing livestreams and reaction videos (`gaming_facecam` or `auto`), HyperClip isolates the streamer's webcam regardless of corner or center placement, avoids duplicating the webcam inside the gameplay crop, and stacks both panels edge-to-edge at 50/50 with **Anton Hinglish captions anchored along the equator line**:

<p align="center">
  <img src="assets/gaming_split_showcase.jpg" alt="HyperClip 50/50 Adaptive Gaming and Reaction Split Showcase" width="100%">
</p>

---

## 📐 Supported Framing Layouts

| Preset Flag | Behavior |
| :--- | :--- |
| `auto` | Auto-selects `gaming_facecam`, `podcast_split`, `solo`, or `fit_blur` per clip via YuNet face clustering and scene analysis. |
| `gaming_facecam` | 50/50 split: gameplay top (`50%`) + adaptive auto-zoomed webcam bottom (`50%`) with equator captions (`MarginV=930`). Automatically routes to `solo` on full-screen cam scenes. |
| `solo` | Dynamic smoothstep pan-and-scan crop tracking the active speaker with safe-zone bottom captions (`MarginV=320`). |
| `podcast_split` | 50/50 stacked split for two-speaker dialogues with OpenShorts headroom bias. |
| `fit_blur` | Preserves full 16:9 frame centered over a matching blurred 9:16 canvas for action/cinematic montages. |

---

## 🚀 Quick Start Guide

### Prerequisites
- **Python**: `3.10`, `3.11`, or `3.12`
- **FFmpeg &amp; FFprobe**: Automatically added from `bin/` on Windows if bundled, or install system-wide (`winget install Gyan.FFmpeg`, `apt install ffmpeg`, or `brew install ffmpeg`).
- **Git**: For cloning and updates.

### 1-Click Windows Setup
```cmd
git clone https://github.com/Kartik-com/hyperclip.git
cd hyperclip
install.bat
```

### Manual Setup (Windows, Linux, macOS)
```bash
git clone https://github.com/Kartik-com/hyperclip.git
cd hyperclip

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Docker Deployment
GPU (NVIDIA CUDA + NVENC) and CPU compose files are included:
```bash
# GPU container
docker compose up --build

# CPU-only container
docker compose -f docker-compose.cpu.yml up --build
```

### AI Brain Configuration
Copy `.env.example` to `.env` and add your preferred LLM key (never commit `.env`!):
```bash
cp .env.example .env
```

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite

# Alternatives:
# LLM_PROVIDER=groq   | GROQ_MODEL=llama-3.3-70b-versatile
# LLM_PROVIDER=ollama | OLLAMA_BASE_URL=http://localhost:11434/v1 | OLLAMA_MODEL=llama3.2

TRANSCRIPTION_DEVICE=auto
WHISPER_MODEL=base
DEFAULT_LAYOUT=auto
```

---

## 💻 Usage Guide

### Option A: Web Studio UI (Recommended)
```bash
python studio.py
# Or on Windows: studio.bat
```
Open **`http://localhost:8484`** in your browser.

### Option B: Autonomous CLI
```bash
# Auto-detect best layout from a YouTube link
python run.py "https://www.youtube.com/watch?v=VIDEO_ID" --layout auto --max-clips 3

# Force gaming facecam split on a local stream recording
python run.py "input/stream_vod.mp4" --layout gaming_facecam --max-clips 5

# Or use Windows shortcut
run.bat "https://www.youtube.com/watch?v=VIDEO_ID"
```

#### CLI Arguments (`run.py`)
| Argument / Flag | Default | Options / Description |
| :--- | :---: | :--- |
| `source` | *(required)* | YouTube URL, stream link, or local video path |
| `--layout` | `auto` | `auto`, `solo`, `podcast_split`, `gaming_facecam`, `fit_blur` |
| `--max-clips` | `3` | Maximum number of viral clips to render |

---

## 🏗️ Architecture &amp; Directory Structure

```text
[1. Audio-First Ingest] ─┬─> [2A. Faster-Whisper Speech + VAD] ────────┐
                         └─> [2B. Hype Radar (Heatmap + Chat + Audio)] ┼─> [3. Gemini AI + Thought Snapper]
                                                                       │
[5. NVENC 9:16 Render + Anton ASS Burn] <─ [4. Universal YuNet/PIP Framing + Gemini Hinglish Captions]
```

```text
hyperclip/
├── assets/
│   ├── fonts/               # Bundled Anton, Montserrat, Poppins, Bangers, TikTokSans fonts
│   ├── models/              # YuNet ONNX face detection model
│   ├── hyperclip_pipeline_hero.jpg
│   ├── gaming_split_showcase.jpg
│   └── studio_dashboard.png
├── src/
│   ├── ai/
│   │   └── brain.py         # Sliding-window LLM Brain, thought snapper, comparative reranker
│   ├── api/
│   │   └── app.py           # FastAPI backend, SSE job stream, clip re-render endpoints
│   ├── compositor/
│   │   └── layout.py        # Universal webcam clustering, PIP lock, adaptive zoom, NVENC ffmpeg
│   ├── core/
│   │   ├── config.py        # Multi-provider env config loader
│   │   ├── downloader.py    # Audio-first yt-dlp ingest + surgical slice audio repair
│   │   ├── hype_radar.py    # YouTube Heatmap, Live Chat Velocity, Audio Peaks & signal fusion
│   │   ├── queue.py         # Async event hub & task queue
│   │   ├── task_manager.py  # Checkpointed pipeline runner & parallel stage executor
│   │   └── transcriber.py   # Faster-Whisper GPU/CPU wrapper + hallucination filters
│   └── subtitles/
│       ├── caption_refiner.py # Gemini Audio Hinglish captioner + WAV RMS envelope aligner
│       ├── romanize.py      # Devanagari-to-Hinglish colloquial + phonetic transliterator
│       └── sub_generator.py # Monotonic ASS karaoke subtitle generator
├── tests/                   # Pytest unit & integration suites
├── web/index.html           # HyperClip Studio frontend
├── run.py                   # CLI entrypoint
├── studio.py                # FastAPI Studio server entrypoint
├── Dockerfile               # CUDA 12 + FFmpeg container definition
└── requirements.txt
```

---

## 🧪 Testing

Run the automated test suites with `pytest`:
```bash
pytest tests/test_caption_and_cam.py tests/test_hype_radar.py tests/test_phase3.py tests/test_tracking_layout.py tests/test_romanize.py tests/test_provider_routing.py
```

*(Note: `tests/test_api_integration.py` and `tests/test_studio_e2e.py` target a live Studio instance running on `http://127.0.0.1:8484`.)*

---

## 🤝 Contributing

1. Fork the repository on GitHub: [github.com/Kartik-com/hyperclip](https://github.com/Kartik-com/hyperclip)
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Run the regression tests above before opening a Pull Request.

---

## 📄 License &amp; Author

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

Created with ❤️ by **[Kartik Shingade](https://github.com/Kartik-com)**.
