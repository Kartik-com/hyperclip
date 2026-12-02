"""Unit tests for Hinglish Romanizer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
from src.subtitles.romanize import to_hinglish, has_devanagari

def test_has_devanagari():
    assert has_devanagari("नमस्ते") is True
    assert has_devanagari("brother") is False
    assert has_devanagari("100% OP") is False

def test_to_hinglish_common_vocab():
    assert to_hinglish("नमस्ते भाई").upper() == "NAMASTE BHAI"
    assert to_hinglish("क्या हाल है").upper() == "KYA HAAL HAI"
    assert to_hinglish("बहुत बढ़िया गेम").upper() == "BAHUT BADHIYA GAME"
    assert to_hinglish("अरे यार ये क्या हो गया").upper() == "ARE YAAR YE KYA HO GAYA"

def test_to_hinglish_english_preservation():
    assert to_hinglish("BRO LOOK AT THIS INSANE SHOT") == "BRO LOOK AT THIS INSANE SHOT"
    assert to_hinglish("100% OP CLUTCH") == "100% OP CLUTCH"

def test_to_hinglish_phonetic_fallback():
    # Words not in colloquial dictionary fall back to phonetic rules
    res = to_hinglish("धमाका")
    assert "dhamaka" in res.lower()
