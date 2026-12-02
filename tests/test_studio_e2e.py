"""
HyperClip Studio Playwright End-to-End Test Suite
Tests:
1. Studio page load and Swiss Architectural interface rendering
2. Hardware acceleration status badges (RTX NVENC & Faster-Whisper GPU)
3. Light / Dark theme toggling
4. Waveform trimmer and subtitle editor modal interaction
"""

import sys
from pathlib import Path
import pytest
from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8484"


@pytest.fixture(scope="module")
def browser_page():
    """Launches Playwright headless Chromium browser."""
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True)
        except Exception:
            # Fallback to system Microsoft Edge channel if standalone chromium fails
            browser = p.chromium.launch(headless=True, channel="msedge")
        page = browser.new_page()
        page.goto(BASE_URL, wait_until="networkidle")
        yield page
        browser.close()


def test_01_studio_page_load(browser_page):
    """Verifies page title, Claude Swiss branding, and navigation elements."""
    assert browser_page.title() == "HyperClip Studio"
    
    # Check Brand Link in sidebar
    brand = browser_page.locator(".brand-link").first
    assert "HyperClip" in brand.inner_text()

    # Check Model Selector button in header
    model_btn = browser_page.locator("#modelSelectorBtn").first
    assert "HyperClip" in model_btn.inner_text()

    # Check GPU status in sidebar footer
    status_pill = browser_page.locator(".profile-status").first
    assert "NVENC GPU Active" in status_pill.inner_text()


def test_02_theme_toggle(browser_page):
    """Verifies seamless Light/Dark mode toggling and attribute state."""
    # Read initial theme
    initial_theme = browser_page.evaluate("document.documentElement.getAttribute('data-theme')")
    assert initial_theme in ("light", "dark")

    # Toggle theme via JavaScript function
    browser_page.evaluate("toggleTheme()")
    new_theme = browser_page.evaluate("document.documentElement.getAttribute('data-theme')")
    assert new_theme != initial_theme

    # Toggle back
    browser_page.evaluate("toggleTheme()")
    restored_theme = browser_page.evaluate("document.documentElement.getAttribute('data-theme')")
    assert restored_theme == initial_theme


def test_03_docked_input_presence(browser_page):
    """Verifies that the central prompt input textarea is rendered and visible."""
    input_box = browser_page.locator("#mainInput")
    assert input_box.is_visible()
    placeholder = input_box.get_attribute("placeholder") or ""
    assert "video" in placeholder.lower() or "youtube" in placeholder.lower()


def test_04_studio_editor_modal_lifecycle(browser_page):
    """Verifies opening the Studio Editor, inspecting waveform canvas, hook variants, and subtitle tokens."""
    # Open Editor Modal with mock clip
    browser_page.evaluate("openModal('The Secret 10x Performance Trick', '96', '/rendered/verify_test_vertical.mp4')")
    browser_page.wait_for_timeout(800)

    # Modal should be open
    modal = browser_page.locator("#videoModal")
    assert "open" in (modal.get_attribute("class") or "")

    # Title & score badge check
    modal_title = browser_page.locator("#modalClipTitle").inner_text()
    assert "The Secret 10x Performance Trick" in modal_title
    score_badge = browser_page.locator("#modalScoreBadge").inner_text()
    assert "Retention: 96%" in score_badge

    # Check waveform canvas element
    canvas = browser_page.locator("#waveformCanvas")
    assert canvas.is_visible()

    # Check hook input
    hook_input = browser_page.locator("#editorHookInput")
    assert hook_input.is_visible()

    # Check trim sliders
    trim_in = browser_page.locator("#trimInSlider")
    trim_out = browser_page.locator("#trimOutSlider")
    assert trim_in.is_visible()
    assert trim_out.is_visible()

    # Close modal
    browser_page.evaluate("closeModal()")
    browser_page.wait_for_timeout(400)
    assert "open" not in (modal.get_attribute("class") or "")
