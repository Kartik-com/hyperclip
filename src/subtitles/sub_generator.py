"""
Kinetic Word-Synced Subtitle & Viral Hook Generator for HyperClip.
Generates styled ASS (Advanced SubStation Alpha) subtitles with:
- Word-level bounce and kinetic pop animation (Hormozi / MrBeast style)
- Dynamic character width measurement & balanced multi-line wrapping
- Mobile platform safe-zone clamping (clears TikTok / Shorts / Reels UI overlays)
- High-retention opening Hook Title burned in the top margin for the first 3.5s
"""

import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from .romanize import to_hinglish

# ASS Header Template (1080x1920 9:16 Canvas)
# MarginV for solo layouts = 320px (clears bottom TikTok / Reels description & buttons)
# MarginV for split / reaction layouts = 920px (The Equator Bridge: sits dead-center across the 50/50 split line)
# Ultra-bold viral styling (Hormozi / MrBeast standard): 86px Anton font, 9px thick stroke, 4px drop shadow
ASS_HEADER_TEMPLATE = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H002AFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,9,4,2,60,60,{margin_v},1
Style: HookTitle,{font_name},52,&H00FFFFFF,&H0000FFFF,&H00101015,&H002F19EB,-1,0,0,0,100,100,1,0,1,6,4,8,80,80,180,1
Style: Highlight,{font_name},{highlight_font_size},&H002AFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,9,4,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

def _is_valid_word(word: str) -> bool:
    """Filters out Whisper hallucination loops, non-speech artifacts, dotted junk, and corrupted tokens."""
    clean = (word or "").strip()
    if not clean or len(clean) > 30:
        return False
    if "\ufffd" in clean:
        return False
    # Reject isolated dotted single letters like ".I" or ".M"
    if re.fullmatch(r"\.[A-Za-z]\.?", clean):
        return False
    # Repeating character loops: 4 or more of same character (e.g. 'aaaa', '\u0688\u0688\u0688\u0688')
    if re.search(r"(.)\1{3,}", clean):
        return False
    # Long words with very low character diversity
    if len(clean) > 12 and len(set(clean)) <= 2:
        return False
    return True

class SubtitleGenerator:
    def __init__(self, font_name: str = "Anton", font_size: int = 86):
        self.font_name = font_name
        self.font_size = font_size
        # Approximate advance width per character for bold sans font at font_size
        self.char_px_ratio = 0.52

    def _estimate_text_width(self, text: str) -> float:
        """Estimates rendered pixel width of text at the base font size."""
        return len(text) * self.font_size * self.char_px_ratio

    def _chunk_words(
        self,
        words: List[Dict[str, Any]],
        max_line_width_px: float = 800.0,
        max_gap_seconds: float = 0.60
    ) -> List[List[Dict[str, Any]]]:
        """
        Groups words into punchy 2-3 word kinetic phrases for high retention.
        Breaks chunks across silence gaps (> 0.60s), sentence endings, phrase boundaries,
        or width limits so distant words are never glued together.
        """
        chunks = []
        current_chunk: List[Dict[str, Any]] = []
        current_chunk_text = ""

        for w in words:
            word_text = w.get("word", "").strip()
            if not _is_valid_word(word_text):
                continue

            if current_chunk:
                prev_w = current_chunk[-1]
                prev_end = float(prev_w.get("end", 0))
                curr_start = float(w.get("start", 0))
                gap = curr_start - prev_end
                chunk_span = curr_start - float(current_chunk[0].get("start", 0))
                prev_text = prev_w.get("word", "").strip()

                same_phrase = (
                    prev_w.get("phrase_id") is None
                    or w.get("phrase_id") is None
                    or prev_w.get("phrase_id") == w.get("phrase_id")
                )
                sentence_break = bool(re.search(r"[.!?]$", prev_text))
                test_text = (current_chunk_text + " " + word_text).strip()
                est_width = self._estimate_text_width(test_text)

                if (
                    gap > max_gap_seconds
                    or not same_phrase
                    or sentence_break
                    or chunk_span > 2.6
                    or est_width > max_line_width_px
                    or len(current_chunk) >= 3
                ):
                    chunks.append(current_chunk)
                    current_chunk = [w]
                    current_chunk_text = word_text
                else:
                    current_chunk.append(w)
                    current_chunk_text = test_text
            else:
                current_chunk = [w]
                current_chunk_text = word_text

        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def generate_ass(
        self,
        words: List[Dict[str, Any]],
        clip_start: float,
        clip_end: float,
        output_ass_path: Path,
        hook_title: Optional[str] = None,
        style_template: str = "hormozi",
        layout_type: str = "solo"
    ) -> Path:
        """
        Generates production-grade ASS subtitle file with:
        - Word-by-word kinetic pop and color highlighting
        - Safe-zone vertical margin clamping (or Equator Bridge for split layouts)
        - Opening Hook Title card (suppressed on split-screen to keep top safe-zone clean)
        """
        clip_duration = clip_end - clip_start
        norm_layout = (layout_type or "").strip().lower()
        is_split = norm_layout in (
            "gaming_facecam", "gaming", "streamer", "stream_reaction",
            "reaction", "podcast_split", "split", "split-screen", "split_stack"
        )

        # Split layouts place subtitles at the Equator Bridge across the 50/50 horizontal boundary
        if is_split:
            margin_v = 930
            active_font_size = 86
            active_highlight_size = 92
        else:
            margin_v = 320
            active_font_size = 80
            active_highlight_size = 86

        # Filter words belonging to this clip's time range, rejecting hallucinations
        clip_words = [
            w for w in words
            if float(w.get("start", 0)) >= clip_start - 0.1 and float(w.get("end", 0)) <= clip_end + 0.1
            and _is_valid_word(w.get("word", ""))
        ]

        events = []

        # 1. Opening Viral Hook Title (First 3.5s) - ONLY on solo layouts
        # Split layouts leave the top letterbox clean as a notch buffer like the Speed reference video
        if not is_split and hook_title and hook_title.strip():
            clean_title = to_hinglish(hook_title.strip()).upper()
            if len(clean_title) > 60:
                clean_title = clean_title[:57] + "..."

            hook_dur = min(3.5, max(1.5, clip_duration))
            hook_start_str = self._format_ass_time(0.0)
            hook_end_str = self._format_ass_time(hook_dur)

            # High-impact pill banner with fade in/out
            hook_line = f"{{\\fad(120,250)\\b1}}{clean_title}"
            events.append(f"Dialogue: 1,{hook_start_str},{hook_end_str},HookTitle,,0,0,0,,{hook_line}")

        # 2. Kinetic Word-Synced Subtitles (Monotonic, Zero-Overlap, Smooth Continuity)
        if clip_words:
            chunks = self._chunk_words(clip_words)
            raw_events: List[Tuple[float, float, str]] = []

            for chunk in chunks:
                if not chunk:
                    continue

                for active_idx, active_word in enumerate(chunk):
                    w_start = max(0.0, float(active_word.get("start", 0)) - clip_start)
                    w_end = max(w_start + 0.12, float(active_word.get("end", 0)) - clip_start)

                    # Bridge tiny intra-chunk micro-pauses (< 0.35s) so captions don't flicker mid-phrase
                    if active_idx + 1 < len(chunk):
                        next_start = max(0.0, float(chunk[active_idx + 1].get("start", 0)) - clip_start)
                        if w_end < next_start and (next_start - w_end) <= 0.35:
                            w_end = next_start
                        elif w_end > next_start:
                            w_end = max(w_start + 0.08, next_start)

                    # Clamp within clip bounds
                    w_end = min(clip_duration, w_end)
                    if w_end <= w_start + 0.04:
                        continue

                    # Build kinetic line
                    rendered_parts = []
                    for idx, w in enumerate(chunk):
                        raw_w = w.get("word", "").strip()
                        clean_w = re.sub(r"[^A-Za-z0-9.,!?'\-]", "", to_hinglish(raw_w).upper())
                        if not clean_w:
                            continue
                        if idx == active_idx:
                            # Active word: Kinetic pop 115% with electric neon yellow-gold highlight
                            pop_anim = "{\\t(0,50,\\fscx115\\fscy115)\\t(50,120,\\fscx100\\fscy100)}"
                            color_tag = "{\\c&H002AFFFF&}"  # Electric Neon Yellow-Gold
                            rendered_parts.append(f"{pop_anim}{color_tag}{clean_w}{{\\r}}")
                        else:
                            # Inactive words: Pure bold white with heavy contrast outline
                            rendered_parts.append(f"{{\\c&H00FFFFFF&}}{clean_w}")

                    if rendered_parts:
                        line_text = " ".join(rendered_parts)
                        raw_events.append((w_start, w_end, line_text))

            # Enforce strictly monotonic non-overlapping Dialogue intervals
            for i in range(len(raw_events)):
                s_i, e_i, txt_i = raw_events[i]
                if i + 1 < len(raw_events):
                    next_s = raw_events[i + 1][0]
                    if e_i > next_s:
                        e_i = max(s_i + 0.04, next_s)
                if e_i <= s_i + 0.03:
                    continue
                start_str = self._format_ass_time(s_i)
                end_str = self._format_ass_time(e_i)
                events.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{txt_i}")

        header = ASS_HEADER_TEMPLATE.format(
            font_name=self.font_name,
            font_size=active_font_size,
            highlight_font_size=active_highlight_size,
            margin_v=margin_v
        )
        full_ass_content = header + "\n".join(events) + "\n"

        output_ass_path = Path(output_ass_path)
        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        output_ass_path.write_text(full_ass_content, encoding="utf-8-sig")
        return output_ass_path

    def _format_ass_time(self, seconds: float) -> str:
        """Formats seconds into ASS timestamp format: H:MM:SS.cs"""
        seconds = max(0.0, seconds)
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        cs = int((secs - int(secs)) * 100)
        return f"{hours}:{minutes:02d}:{int(secs):02d}.{cs:02d}"
