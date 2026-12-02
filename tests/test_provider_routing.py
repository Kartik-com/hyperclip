"""
Test Suite for HyperClip Multi-Provider AI Engine & .env Slot Routing.
Verifies:
1. Gemini slot resolution (base_url, model, key).
2. Groq slot resolution (base_url, model, key).
3. Ollama slot resolution (local offline endpoint, dummy key, model).
4. Custom/OpenAI slot resolution.
5. UniversalBrain provider initialization.
"""

import os
import pytest
from src.core.config import HyperConfig, PROVIDER_PRESETS
from src.ai.brain import UniversalBrain


def test_01_gemini_slot_resolution(monkeypatch):
    """Verifies that Gemini provider resolves official Google endpoint and model."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_key_123")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    cfg = HyperConfig.load()
    assert cfg.llm_provider == "gemini"
    assert "generativelanguage.googleapis.com" in cfg.llm_base_url
    assert cfg.llm_api_key == "test_gemini_key_123"
    assert "gemini" in cfg.llm_model

    brain = UniversalBrain()
    assert brain.provider == "gemini"
    assert "generativelanguage.googleapis.com" in brain.base_url
    assert brain.api_key == "test_gemini_key_123"


def test_02_groq_slot_resolution(monkeypatch):
    """Verifies that Groq provider resolves Groq Cloud endpoint and LLaMA model."""
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_456")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    cfg = HyperConfig.load()
    assert cfg.llm_provider == "groq"
    assert "api.groq.com" in cfg.llm_base_url
    assert cfg.llm_api_key == "gsk_test_key_456"
    assert "llama" in cfg.llm_model.lower()

    brain = UniversalBrain()
    assert brain.provider == "groq"
    assert "api.groq.com" in brain.base_url
    assert brain.api_key == "gsk_test_key_456"


def test_03_ollama_slot_resolution(monkeypatch):
    """Verifies that Ollama provider resolves localhost:11434 with zero keys."""
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    cfg = HyperConfig.load()
    assert cfg.llm_provider == "ollama"
    assert "11434" in cfg.llm_base_url
    assert cfg.llm_api_key == "ollama"
    assert "llama" in cfg.llm_model.lower()

    brain = UniversalBrain()
    assert brain.provider == "ollama"
    assert "11434" in brain.base_url


def test_04_custom_openai_slot_resolution(monkeypatch):
    """Verifies that Custom provider allows custom URLs, models, and keys."""
    monkeypatch.setenv("LLM_PROVIDER", "custom")
    monkeypatch.setenv("CUSTOM_LLM_BASE_URL", "http://my-custom-llm:8000/v1")
    monkeypatch.setenv("CUSTOM_LLM_API_KEY", "custom_secret_key")
    monkeypatch.setenv("CUSTOM_LLM_MODEL", "deepseek-coder-v2")

    cfg = HyperConfig.load()
    assert cfg.llm_provider == "custom"
    assert cfg.llm_base_url == "http://my-custom-llm:8000/v1"
    assert cfg.llm_api_key == "custom_secret_key"
    assert cfg.llm_model == "deepseek-coder-v2"

    brain = UniversalBrain()
    assert brain.provider == "custom"
    assert brain.base_url == "http://my-custom-llm:8000/v1"
    assert brain.model == "deepseek-coder-v2"
