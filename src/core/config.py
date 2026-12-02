import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = ROOT_DIR / "output"
INPUT_DIR = ROOT_DIR / "input"
BIN_DIR = ROOT_DIR / "bin"
TEMPLATES_DIR = ROOT_DIR / "templates"

# Ensure local bin directory (with ffmpeg/ffprobe) is always available in PATH
if BIN_DIR.exists():
    bin_str = str(BIN_DIR)
    current_path = os.environ.get("PATH", "")
    if bin_str not in current_path:
        os.environ["PATH"] = bin_str + os.pathsep + current_path

PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "name": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-3.5-flash-lite",
        "key_portal": "https://aistudio.google.com/app/apikey",
        "requires_key": True,
        "description": "Google's Gemini 3 generation with multimodal reasoning & 1M token context."
    },
    "groq": {
        "name": "Groq Cloud",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "key_portal": "https://console.groq.com/keys",
        "requires_key": True,
        "description": "Ultra-fast ~500 tokens/sec LLaMA 3.3 on LPU inference engines."
    },
    "ollama": {
        "name": "Local Ollama",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.2",
        "key_portal": "https://ollama.com",
        "requires_key": False,
        "description": "100% offline & private speech understanding on your local CPU/GPU."
    },
    "custom": {
        "name": "Custom / OpenAI-Compatible",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "key_portal": "",
        "requires_key": True,
        "description": "Any OpenAI-compatible server (OpenAI, DeepSeek, vLLM, LMStudio)."
    }
}


@dataclass
class HyperConfig:
    # LLM Settings
    llm_provider: str = "gemini"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"

    # Transcription Settings
    transcription_device: str = "auto"
    whisper_model: str = "base"

    # Video & Layout Settings
    output_height: int = 1920
    output_width: int = 1080
    max_clip_duration: int = 60
    min_clip_duration: int = 20
    default_layout: str = "auto"

    # Safe zones & Captions
    safe_zone_bottom_margin: int = 240
    safe_zone_top_margin: int = 180

    @classmethod
    def load(cls) -> "HyperConfig":
        raw_provider = os.getenv("LLM_PROVIDER", "").strip().lower()

        # Auto-detect provider from environment if not explicitly set
        if not raw_provider:
            if os.getenv("GEMINI_API_KEY"):
                raw_provider = "gemini"
            elif os.getenv("GROQ_API_KEY"):
                raw_provider = "groq"
            elif os.getenv("OLLAMA_MODEL") or os.getenv("OLLAMA_BASE_URL"):
                raw_provider = "ollama"
            elif os.getenv("CUSTOM_LLM_API_KEY") or os.getenv("CUSTOM_LLM_BASE_URL") or os.getenv("OPENAI_API_KEY"):
                raw_provider = "custom"
            else:
                raw_provider = "gemini"

        if raw_provider in ("openai", "custom"):
            provider_key = "custom"
        elif raw_provider in PROVIDER_PRESETS:
            provider_key = raw_provider
        else:
            provider_key = "custom"

        preset = PROVIDER_PRESETS[provider_key]

        # 1. Resolve Base URL
        base_url = (
            os.getenv("LLM_BASE_URL")
            or (os.getenv("OLLAMA_BASE_URL") if provider_key == "ollama" else None)
            or (os.getenv("CUSTOM_LLM_BASE_URL") if provider_key == "custom" else None)
            or preset["base_url"]
        ).rstrip("/")

        # 2. Resolve API Key
        if provider_key == "gemini":
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")
        elif provider_key == "groq":
            api_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY", "")
        elif provider_key == "ollama":
            api_key = "ollama"
        else:
            api_key = (
                os.getenv("CUSTOM_LLM_API_KEY")
                or os.getenv("OPENAI_API_KEY")
                or os.getenv("LLM_API_KEY", "")
            )

        # 3. Resolve Model
        if provider_key == "gemini":
            model = os.getenv("GEMINI_MODEL") or os.getenv("LLM_MODEL") or preset["default_model"]
        elif provider_key == "groq":
            model = os.getenv("GROQ_MODEL") or os.getenv("LLM_MODEL") or preset["default_model"]
        elif provider_key == "ollama":
            model = os.getenv("OLLAMA_MODEL") or os.getenv("LLM_MODEL") or preset["default_model"]
        else:
            model = os.getenv("CUSTOM_LLM_MODEL") or os.getenv("LLM_MODEL") or preset["default_model"]

        return cls(
            llm_provider=provider_key,
            llm_base_url=base_url,
            llm_api_key=api_key,
            llm_model=model,
            transcription_device=os.getenv("TRANSCRIPTION_DEVICE", "auto"),
            whisper_model=os.getenv("WHISPER_MODEL", "base"),
            max_clip_duration=int(os.getenv("MAX_CLIP_DURATION", "60")),
            min_clip_duration=int(os.getenv("MIN_CLIP_DURATION", "20")),
            default_layout=os.getenv("DEFAULT_LAYOUT", "auto"),
        )
