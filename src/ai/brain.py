"""
Universal AI Brain for HyperClip.
Supports any OpenAI-compatible API, custom FreeLLMAPI, Ollama, Gemini, Groq, or OpenAI.
Evaluates transcripts, finds viral moments, and writes data-ranked A/B hook variants.
"""

import json
import logging
import os
import re
import urllib.request
import urllib.error
from typing import Dict, Any, List, Optional

from ..core.config import HyperConfig, PROVIDER_PRESETS

logger = logging.getLogger("hyperclip.ai")

SYSTEM_PROMPT = """You are an elite short-form video editor and viral content strategist for YouTube Shorts, TikTok, and Instagram Reels.
Your task is to analyze video transcripts, identify the top 3-5 most engaging moments, and package them into viral 9:16 clips.

RULES FOR SELECTING MOMENTS:
1. STRONG COLD OPEN: Must open on a compelling statement, question, reaction, or action beat within the first 2 seconds. Never start on boring filler ("Um", "So guys", "Yeah").
2. COMPLETE THE THOUGHT (ABSOLUTE REQUIREMENT):
   - NEVER end a clip in the middle of a sentence, thought, or dialogue exchange.
   - The clip MUST end cleanly after the speaker delivers the punchline, resolution, reaction, or final word of their sentence.
   - Align the clip end timestamp with the natural pause or completion of speech.
3. STANDALONE NARRATIVE & PAYOFF:
   - The clip must have a complete 3-part arc: Hook (first 3s) -> Conflict / Build-up -> Climax & Punchline Payoff.
   - The viewer must feel a complete story or joke without needing to watch the rest of the stream.
4. GAMING & REACTION CLIMAX PRIORITY:
   - Prioritize high-energy moments: clutch plays, 1v4 clutches, insane snipes, screaming reactions, funny fails, hilarious roasts, laughter, or shocking reveals.
   - REJECT boring segments where the streamer is quiet or just loots/runs without engaging commentary.
5. MULTI-SIGNAL HYPE ANCHOR RULE (CRITICAL WHEN ANCHORS ARE PRESENT):
   - Transcripts may include `>>> [AUDIENCE HYPE ANCHOR @ Xs | ...]` markers from YouTube "Most Replayed" graphs, Live Chat velocity spikes, and Audio Climax peaks.
   - Strongly prioritize selecting clips around the highest-scoring Hype Anchors.
   - Do NOT start right on the anchor timestamp — trace 15-30 seconds BEFORE the anchor to capture the setup/build-up, and continue AFTER the anchor until the streamer finishes their reaction/sentence!
6. DURATION: Ideal clip duration is 25 to 55 seconds (minimum 20s, maximum 60s). Extend slightly to let the speaker finish their thought rather than chopping them off early.
   - Timestamps in the transcript are given in seconds (e.g. `[124.5s - 129.0s]`). Return exact float seconds for `"start"` and `"end"`.

VIRAL HOOK MATRIX (Every clip MUST generate 3 distinct hook variations based on viral data):
- Hook A (Number Promise - 2.46x benchmark): Expresses a count or list format (e.g. "3 THINGS HE DIDN'T EXPECT...", "4 REASONS WHY...")
- Hook B (Shock Fact / Bold Claim - 1.68x benchmark): Intense statement of fact or disbelief (e.g. "THIS ACTUALLY HAPPENED...", "NOBODY REALIZED...")
- Hook C (Curiosity Gap / Question - 1.48x benchmark): Sets up a mystery that viewer must watch to resolve (e.g. "Why did he stop right here?", "Watch his face at the end...")

LAYOUT RECOMMENDATION:
- "solo": Single speaker talking head.
- "podcast_split": Two or more people interacting, interviewing, or laughing.
- "gaming_facecam": Streamer webcam overlay on top of gameplay.

OUTPUT FORMAT:
Return ONLY a valid JSON array of objects with no markdown code blocks, structured as:
[
  {
    "id": 1,
    "start": 124.5,
    "end": 168.2,
    "start_phrase": "Wait watch this right here",
    "end_phrase": "and that is how we won the game",
    "virality_score": 92,
    "reasoning": "High-energy clutch snipe followed by screaming celebration and victory speech.",
    "hook_variants": {
      "number_promise": "3 REASONS WHY THIS SHOT WAS INSANE...",
      "shock_fact": "NOBODY EXPECTED THIS CLUTCH...",
      "curiosity_gap": "Watch what happens on the last bullet..."
    },
    "recommended_layout": "gaming_facecam",
    "title": "Insane Clutch Victory",
    "description": "He actually pulled this off! #shorts #viral #gaming #trending",
    "hashtags": ["#shorts", "#viral", "#gaming", "#trending"]
  }
]
"""

class UniversalBrain:
    def __init__(
        self,
        provider: Optional[str] = None,
        base_url: str = "",
        api_key: str = "",
        model: str = ""
    ):
        cfg = HyperConfig.load()
        self.provider = provider or cfg.llm_provider
        self.base_url = (base_url or cfg.llm_base_url).rstrip("/")
        self.api_key = api_key or cfg.llm_api_key or "free"
        self.model = model or cfg.llm_model

        if not self.base_url:
            self.base_url = PROVIDER_PRESETS.get(self.provider, {}).get(
                "base_url", "https://generativelanguage.googleapis.com/v1beta/openai"
            )

        logger.info(
            f"UniversalBrain initialized: Provider={self.provider.upper()}, "
            f"Model={self.model}, Endpoint={self.base_url}"
        )

    def analyze_transcript(
        self,
        transcript_segments: List[Dict[str, Any]],
        audio_events: Optional[List[Dict[str, Any]]] = None,
        words: Optional[List[Dict[str, Any]]] = None,
        hype_anchors: Optional[List[Dict[str, Any]]] = None,
        max_clips: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Phase 3 Video Intelligence Pipeline:
        1. 12-minute sliding window transcript analysis with 2-minute overlaps.
        2. Multi-Signal Hype Anchor injection (YouTube Heatmap + Live Chat Velocity + Audio Peaks).
        3. Candidate deduplication across window boundaries (temporal IoU merging).
        4. Word & silence boundary snapping with sentence thought completion.
        5. Multi-dimensional comparative re-ranking across objective viral + audience hype criteria.
        """
        if not transcript_segments:
            return []

        # If words not explicitly passed, attempt to extract from segments
        if not words:
            extracted_words = []
            for seg in transcript_segments:
                if "words" in seg and isinstance(seg["words"], list):
                    extracted_words.extend(seg["words"])
            words = extracted_words if extracted_words else None

        total_duration = max(float(s.get("end", 0)) for s in transcript_segments)
        WINDOW_SIZE = 720.0   # 12 minutes
        OVERLAP = 120.0       # 2 minutes
        STEP = WINDOW_SIZE - OVERLAP  # 10 minutes

        raw_candidates: List[Dict[str, Any]] = []

        if total_duration <= WINDOW_SIZE:
            # Single Window Execution (< 12 minutes)
            logger.info(f"Video duration ({total_duration:.1f}s <= {WINDOW_SIZE}s): Single window analysis.")
            raw_candidates = self._analyze_window(
                transcript_segments,
                audio_events=audio_events,
                hype_anchors=hype_anchors
            )
        else:
            # Multi-Window 12-Minute Sliding Analysis
            num_windows = int(((total_duration - OVERLAP) // STEP) + 1)
            logger.info(
                f"Video duration ({total_duration / 60:.1f} min): "
                f"Partitioning into 12-min sliding windows with 2-min overlap ({num_windows} windows)..."
            )

            w_start = 0.0
            w_idx = 1
            while w_start < total_duration:
                w_end = min(total_duration, w_start + WINDOW_SIZE)
                window_segs = [
                    s for s in transcript_segments
                    if float(s.get("start", 0)) < w_end and float(s.get("end", 0)) > w_start
                ]
                window_anchors = [
                    a for a in (hype_anchors or [])
                    if w_start <= float(a.get("timestamp", 0)) <= w_end
                ]

                if len(window_segs) >= 2:
                    logger.info(
                        f"Analyzing Sliding Window #{w_idx}: "
                        f"[{w_start / 60:.1f}m - {w_end / 60:.1f}m] ({len(window_segs)} segs, {len(window_anchors)} anchors)..."
                    )
                    window_picks = self._analyze_window(
                        window_segs,
                        audio_events=audio_events,
                        hype_anchors=window_anchors
                    )
                    for wp in window_picks:
                        wp_copy = dict(wp)
                        wp_copy["window_idx"] = w_idx
                        raw_candidates.append(wp_copy)

                w_start += STEP
                w_idx += 1

        if not raw_candidates:
            raw_candidates = self._heuristic_fallback(transcript_segments, hype_anchors=hype_anchors)

        # 1. Candidate Deduplication across overlapping sliding windows
        deduped = self.deduplicate_candidates(raw_candidates)

        # 2. Word & Silence Boundary Snapping
        snapped = self.snap_bounds_to_speech(deduped, words=words, segments=transcript_segments)

        # 3. Multi-dimensional Comparative Re-ranking
        final_picks = self.comparative_rerank(
            snapped,
            total_video_duration=total_duration,
            hype_anchors=hype_anchors,
            max_clips=max_clips
        )

        return final_picks

    def _analyze_window(
        self,
        window_segments: List[Dict[str, Any]],
        audio_events: Optional[List[Dict[str, Any]]] = None,
        hype_anchors: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """Analyzes a single transcript window with LLM, falling back to heuristic scoring."""
        picks = []
        try:
            formatted_text = self._format_transcript_for_prompt(
                window_segments,
                audio_events=audio_events,
                hype_anchors=hype_anchors
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Analyze this transcript and find the top viral clips:\n\n{formatted_text}"}
            ]
            raw_response = self._call_llm(messages)
            picks = self._clean_and_parse_json(raw_response)
            if picks:
                logger.info(f"AI Brain identified {len(picks)} clips in window.")
        except Exception as e:
            logger.debug(f"Window LLM evaluation fell back to local heuristic: {e}")

        if not picks:
            picks = self._heuristic_fallback(window_segments, hype_anchors=hype_anchors)
        return picks

    def deduplicate_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Deduplicates overlapping candidate clips from adjacent sliding windows.
        Calculates temporal Intersection-over-Union (IoU) and absolute overlap ratio.
        Merges redundant picks, preserving the highest-scoring candidate and richer metadata.
        """
        if not candidates or len(candidates) <= 1:
            return candidates

        # Sort chronologically by start timestamp
        sorted_cands = sorted(candidates, key=lambda c: float(c.get("start", 0)))
        merged: List[Dict[str, Any]] = []

        for cand in sorted_cands:
            c_start = float(cand.get("start", 0))
            c_end = float(cand.get("end", 0))
            c_dur = max(0.1, c_end - c_start)

            matched_idx = -1
            for idx, existing in enumerate(merged):
                e_start = float(existing.get("start", 0))
                e_end = float(existing.get("end", 0))
                e_dur = max(0.1, e_end - e_start)

                intersection = max(0.0, min(c_end, e_end) - max(c_start, e_start))
                union = max(c_end, e_end) - min(c_start, e_start)
                iou = intersection / union if union > 0 else 0.0
                overlap_ratio = max(intersection / c_dur, intersection / e_dur)

                # Consider duplicate if IoU >= 0.30 or overlap_ratio >= 0.45 or centers are within 8s
                center_dist = abs((c_start + c_end) / 2 - (e_start + e_end) / 2)
                if iou >= 0.30 or overlap_ratio >= 0.45 or center_dist < 8.0:
                    matched_idx = idx
                    break

            if matched_idx >= 0:
                # Merge into existing pick: keep highest score & combine hook variants
                existing = merged[matched_idx]
                c_score = float(cand.get("virality_score", 70))
                e_score = float(existing.get("virality_score", 70))

                if c_score > e_score:
                    cand_hooks = cand.get("hook_variants", {})
                    exist_hooks = existing.get("hook_variants", {})
                    if isinstance(cand_hooks, dict) and isinstance(exist_hooks, dict):
                        for k, v in exist_hooks.items():
                            if k not in cand_hooks:
                                cand_hooks[k] = v
                    merged[matched_idx] = cand
                else:
                    cand_hooks = cand.get("hook_variants", {})
                    exist_hooks = existing.get("hook_variants", {})
                    if isinstance(cand_hooks, dict) and isinstance(exist_hooks, dict):
                        for k, v in cand_hooks.items():
                            if k not in exist_hooks:
                                exist_hooks[k] = v
            else:
                merged.append(cand)

        logger.info(f"Candidate Deduplicator: Merged {len(candidates)} raw candidates down to {len(merged)} unique moments.")
        return merged

    def comparative_rerank(
        self,
        candidates: List[Dict[str, Any]],
        total_video_duration: float = 0.0,
        hype_anchors: Optional[List[Dict[str, Any]]] = None,
        max_clips: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Multi-dimensional comparative re-ranking across objective viral + audience hype criteria:
        1. Hook Strength (opening curiosity, question, or bold claim)
        2. Speech Density & Pacing (140-210 WPM sweet spot)
        3. Narrative Completeness & Duration (28-50s sweet spot + clean thought resolution)
        4. Emotional / Engagement Triggers (punctuation, contrast markers)
        5. Audience & Multi-Signal Hype Alignment (YouTube Heatmap + Live Chat Velocity + Audio Peaks)
        6. Timeline Diversity (prevents cluster bias across the video)
        """
        if not candidates:
            return []

        high_hook_words = {
            "never", "secret", "why", "how", "what", "truth", "insane",
            "shocking", "stop", "mistake", "nobody", "actually", "rules",
            "exposed", "realized", "worst", "best", "biggest"
        }
        contrast_words = {"but", "however", "suddenly", "except", "instead", "although", "revealed"}

        scored_candidates = []

        for cand in candidates:
            start = float(cand.get("start", 0))
            end = float(cand.get("end", 0))
            dur = max(1.0, end - start)
            text = cand.get("grounded_text") or cand.get("text") or cand.get("title", "")
            words = text.split()
            word_count = len(words)

            # 1. Hook Strength Score (0 - 100)
            opening_words = [w.lower().strip(".,!?:;\"'") for w in words[:8]]
            hook_matches = sum(1 for w in opening_words if w in high_hook_words)
            has_question_start = bool(re.search(r"^(why|how|what|did|is|are|can|could|would)\b", text.lower().strip()))
            hook_variants = cand.get("hook_variants", {})
            has_strong_hook_variants = bool(isinstance(hook_variants, dict) and (hook_variants.get("shock_fact") or hook_variants.get("number_promise")))

            hook_score = 60.0
            if hook_matches > 0:
                hook_score += min(25.0, hook_matches * 12.0)
            if has_question_start:
                hook_score += 10.0
            if has_strong_hook_variants:
                hook_score += 5.0
            hook_score = min(100.0, hook_score)

            # 2. Speech Density & Pacing Score (0 - 100)
            wpm = (word_count / dur) * 60.0
            if 140 <= wpm <= 210:
                pacing_score = 95.0
            elif 110 <= wpm < 140:
                pacing_score = 80.0
            elif 210 < wpm <= 260:
                pacing_score = 85.0
            elif wpm < 110:
                pacing_score = max(50.0, 50.0 + (wpm / 110.0) * 30.0)
            else:
                pacing_score = max(50.0, 85.0 - (wpm - 260.0) * 0.5)

            # 3. Narrative Completeness & Duration (0 - 100)
            if 28 <= dur <= 50:
                dur_score = 95.0
            elif 20 <= dur < 28:
                dur_score = 82.0
            elif 50 < dur <= 62:
                dur_score = 85.0
            else:
                dur_score = 70.0

            ends_cleanly = bool(re.search(r"[.!?।]$", text.strip()))
            if ends_cleanly:
                dur_score = min(100.0, dur_score + 5.0)

            # 4. Emotional / Engagement Triggers (0 - 100)
            q_count = text.count("?")
            excl_count = text.count("!")
            contrast_count = sum(1 for w in [w.lower().strip(".,!?:;\"'") for w in words] if w in contrast_words)

            trigger_score = 65.0 + min(20.0, q_count * 8.0) + min(10.0, excl_count * 5.0) + min(10.0, contrast_count * 4.0)
            trigger_score = min(100.0, trigger_score)

            # 5. Audience & Multi-Signal Hype Alignment Score (0 - 100)
            audience_hype_score = 60.0
            matched_hype_sources: List[str] = []
            if hype_anchors:
                best_match = 0.0
                for anc in hype_anchors:
                    anc_t = float(anc.get("timestamp", -999.0))
                    anc_score = float(anc.get("score", 70.0))
                    # Ideal arc: setup >= 4s before peak AND payoff >= 2s after peak
                    if (start + 4.0) <= anc_t <= (end - 2.0):
                        candidate_hype = anc_score
                    elif (start - 4.0) <= anc_t <= (end + 4.0):
                        candidate_hype = anc_score * 0.85
                    else:
                        candidate_hype = 0.0

                    if candidate_hype > best_match:
                        best_match = candidate_hype
                        matched_hype_sources = list(anc.get("sources") or [])

                audience_hype_score = max(55.0, min(100.0, best_match if best_match > 0 else 55.0))

                composite = (
                    hook_score * 0.25 +
                    pacing_score * 0.20 +
                    dur_score * 0.20 +
                    trigger_score * 0.12 +
                    audience_hype_score * 0.18 +
                    float(cand.get("virality_score", 80)) * 0.05
                )
            else:
                composite = (
                    hook_score * 0.30 +
                    pacing_score * 0.25 +
                    dur_score * 0.20 +
                    trigger_score * 0.15 +
                    float(cand.get("virality_score", 80)) * 0.10
                )

            scored_candidates.append({
                "cand": cand,
                "start": start,
                "end": end,
                "dur": dur,
                "hook_score": round(hook_score, 1),
                "pacing_score": round(pacing_score, 1),
                "dur_score": round(dur_score, 1),
                "trigger_score": round(trigger_score, 1),
                "audience_hype_score": round(audience_hype_score, 1),
                "hype_sources": matched_hype_sources,
                "base_composite": round(composite, 1)
            })

        # 6. Timeline Diversity Selection Pass (Greedy selection with proximity penalty)
        scored_candidates.sort(key=lambda item: item["base_composite"], reverse=True)
        selected: List[Dict[str, Any]] = []

        for item in scored_candidates:
            cand = item["cand"]
            c_start = item["start"]

            # Calculate proximity penalty against already selected picks
            proximity_penalty = 0.0
            for sel in selected:
                s_start = float(sel.get("start", 0))
                dist = abs(c_start - s_start)
                if dist < 120.0:  # within 2 minutes of already picked clip
                    proximity_penalty = max(proximity_penalty, 8.0 * (1.0 - dist / 120.0))

            final_score = int(round(item["base_composite"] - proximity_penalty))
            final_score = max(68, min(97, final_score))

            c_copy = dict(cand)
            c_copy["virality_score"] = final_score
            c_copy["metrics"] = {
                "hook_strength": item["hook_score"],
                "pacing_wpm": item["pacing_score"],
                "narrative_duration": item["dur_score"],
                "engagement_triggers": item["trigger_score"],
                "audience_hype": item["audience_hype_score"]
            }
            if item["hype_sources"]:
                c_copy["hype_sources"] = item["hype_sources"]
            selected.append(c_copy)
            if len(selected) >= max_clips:
                break

        selected.sort(key=lambda c: c["virality_score"], reverse=True)
        for idx, s in enumerate(selected, 1):
            s["id"] = idx

        logger.info(
            f"Comparative Re-Ranker: Ranked {len(selected)} top moments "
            f"(Highest: {selected[0]['virality_score']}, Lowest: {selected[-1]['virality_score']})."
        )
        return selected

    def snap_bounds_to_speech(
        self,
        picks: List[Dict[str, Any]],
        words: Optional[List[Dict[str, Any]]] = None,
        segments: Optional[List[Dict[str, Any]]] = None,
        tolerance_seconds: float = 12.0,
        min_duration: float = 15.0,
        max_duration: float = 62.0
    ) -> List[Dict[str, Any]]:
        """
        Snaps raw clip start and end timestamps onto genuine speech and narrative boundaries:
        - Snaps start to the nearest preceding silence gap (>= 250ms) and skips leading filler words.
        - Snaps end to the natural completion of the thought/sentence (terminal punctuation or >= 400ms pause).
        - NEVER cuts off a speaker mid-sentence or on a dangling connector ('aur', 'ki', 'and', 'so', etc.).
        - Prioritizes forward extension over premature truncation to ensure the creator's point completes.
        """
        if not picks:
            return []

        # Build unified words list
        all_words: List[Dict[str, Any]] = []
        if words:
            all_words = sorted(words, key=lambda w: float(w.get("start", 0)))
        elif segments:
            for s in segments:
                if "words" in s and isinstance(s["words"], list):
                    all_words.extend(s["words"])
            all_words.sort(key=lambda w: float(w.get("start", 0)))

        # Fallback to segment-level boundaries if no word-level timestamps exist
        if not all_words:
            if not segments:
                return picks
            logger.info("Snapping clip boundaries using sentence-aware segment edges.")
            snapped = []
            for p in picks:
                raw_start = float(p.get("start", 0))
                raw_end = float(p.get("end", 0))

                # Find best start segment: prefer segment following a gap or starting a sentence
                start_candidates = [
                    s for s in segments
                    if abs(float(s.get("start", 0)) - raw_start) <= tolerance_seconds
                ]
                if start_candidates:
                    best_start_seg = min(start_candidates, key=lambda s: abs(float(s.get("start", 0)) - raw_start))
                else:
                    best_start_seg = min(segments, key=lambda s: abs(float(s.get("start", 0)) - raw_start))

                start_t = float(best_start_seg.get("start", raw_start))

                # Find best end segment: prioritize segments ending with terminal punctuation or pause
                end_candidates = [
                    s for s in segments
                    if float(s.get("end", 0)) >= start_t + min_duration
                    and abs(float(s.get("end", 0)) - raw_end) <= tolerance_seconds
                ]

                if end_candidates:
                    scored_segs = []
                    for s in end_candidates:
                        e_time = float(s.get("end", 0))
                        txt = str(s.get("text", "")).strip()
                        has_punct = bool(re.search(r"[.!?।]$", txt))
                        punct_score = 5.0 if has_punct else 0.0
                        dist_penalty = -0.4 * abs(e_time - raw_end)
                        forward_bias = 1.5 if e_time >= raw_end else 0.0
                        scored_segs.append((punct_score + dist_penalty + forward_bias, s))
                    scored_segs.sort(key=lambda item: item[0], reverse=True)
                    best_end_seg = scored_segs[0][1]
                else:
                    valid_segs = [s for s in segments if float(s.get("end", 0)) > start_t]
                    best_end_seg = min(valid_segs, key=lambda s: abs(float(s.get("end", 0)) - raw_end), default=best_start_seg)

                new_start = round(float(best_start_seg.get("start", raw_start)), 2)
                new_end = round(float(best_end_seg.get("end", raw_end)), 2)

                p_copy = dict(p)
                p_copy["start"] = new_start
                p_copy["end"] = new_end
                p_copy["duration"] = round(new_end - new_start, 2)
                snapped.append(p_copy)
            return snapped

        filler_words = {"um", "uh", "so", "like", "and", "yeah", "well", "okay", "alright"}
        # Connectors that should NEVER end a clip
        connector_words = {
            "and", "but", "or", "so", "because", "if", "then", "that", "when", "while",
            "since", "although", "like", "with", "as", "than",
            "aur", "ya", "lekin", "magar", "par", "to", "toh", "isliye", "kyunki",
            "kyun", "agar", "jab", "tab", "ki", "se", "me", "mein", "pe"
        }

        snapped_picks = []

        for p in picks:
            raw_start = float(p.get("start", 0))
            raw_end = float(p.get("end", 0))

            # 1. Snap Start: Find candidates within tolerance
            start_candidates = [
                (idx, w) for idx, w in enumerate(all_words)
                if abs(float(w.get("start", 0)) - raw_start) <= 6.0
            ]

            snapped_start = raw_start
            snapped_start_idx = 0

            if start_candidates:
                scored_starts = []
                for idx, w in start_candidates:
                    w_start = float(w.get("start", 0))
                    w_text = w.get("word", "").lower().strip(".,!?:;\"'|")
                    is_filler = w_text in filler_words

                    prev_pause = 0.0
                    if idx > 0:
                        prev_end = float(all_words[idx - 1].get("end", 0))
                        prev_pause = max(0.0, w_start - prev_end)

                    silence_bonus = 3.0 if prev_pause >= 0.25 else 0.0
                    filler_penalty = -2.5 if is_filler else 0.0
                    dist_penalty = -0.5 * abs(w_start - raw_start)

                    score = silence_bonus + filler_penalty + dist_penalty
                    scored_starts.append((score, idx, w_start))

                scored_starts.sort(key=lambda item: item[0], reverse=True)
                snapped_start_idx = scored_starts[0][1]
                snapped_start = scored_starts[0][2]
            else:
                closest_w_idx = min(range(len(all_words)), key=lambda i: abs(float(all_words[i].get("start", 0)) - raw_start))
                snapped_start_idx = closest_w_idx
                snapped_start = float(all_words[closest_w_idx].get("start", raw_start))

            # 2. Snap End: Search forward for natural sentence/thought conclusion
            # Search from min_duration up to raw_end + tolerance_seconds
            end_candidates = [
                (idx, w) for idx, w in enumerate(all_words)
                if idx >= snapped_start_idx
                and float(w.get("end", 0)) >= snapped_start + min_duration
                and float(w.get("end", 0)) <= raw_end + tolerance_seconds
            ]

            snapped_end = raw_end
            if end_candidates:
                scored_ends = []
                for idx, w in end_candidates:
                    w_end = float(w.get("end", 0))
                    w_raw = w.get("word", "").strip()
                    w_clean = w_raw.lower().strip(".,!?:;\"'|")

                    has_punct = bool(re.search(r"[.!?।]$", w_raw))
                    is_connector = w_clean in connector_words

                    # Check acoustic pause after word
                    next_pause = 0.0
                    if idx < len(all_words) - 1:
                        next_start = float(all_words[idx + 1].get("start", w_end))
                        next_pause = max(0.0, next_start - w_end)

                    punct_bonus = 6.0 if has_punct else 0.0
                    # Significant natural pause: 400ms = natural sentence breath; 700ms = clear thought completion
                    pause_bonus = 0.0
                    if next_pause >= 0.70:
                        pause_bonus = 7.0
                    elif next_pause >= 0.40:
                        pause_bonus = 4.5
                    elif next_pause >= 0.25:
                        pause_bonus = 2.0

                    # Severely penalize cutting off on an incomplete connector
                    connector_penalty = -9.0 if is_connector else 0.0

                    # Soft distance penalty so sentence endings aren't penalized for being a few seconds away
                    dist_penalty = -0.35 * abs(w_end - raw_end)

                    # Prefer extending forward to complete the point rather than cutting backward
                    forward_bonus = 2.0 if w_end >= raw_end else 0.0

                    score = punct_bonus + pause_bonus + connector_penalty + dist_penalty + forward_bonus
                    scored_ends.append((score, idx, w_end, w_clean))

                scored_ends.sort(key=lambda item: item[0], reverse=True)
                snapped_end = scored_ends[0][2]
            else:
                # Fallback to closest word after min_duration
                valid_words = [
                    (idx, float(w.get("end", 0)))
                    for idx, w in enumerate(all_words)
                    if float(w.get("end", 0)) >= snapped_start + min_duration
                ]
                if valid_words:
                    closest_end = min(valid_words, key=lambda item: abs(item[1] - raw_end))
                    snapped_end = closest_end[1]

            # 3. Guard Duration: Maintain natural clip pacing (max 65s for full thought resolution)
            dur = snapped_end - snapped_start
            if dur < min_duration:
                extended_words = [
                    float(w.get("end", 0)) for w in all_words
                    if float(w.get("end", 0)) >= snapped_start + min_duration
                ]
                if extended_words:
                    snapped_end = extended_words[0]
            elif dur > max_duration:
                # If too long, find the last natural sentence completion or pause BEFORE max_duration
                safe_ends = [
                    (idx, float(w.get("end", 0)), w.get("word", "").strip())
                    for idx, w in enumerate(all_words)
                    if snapped_start + min_duration <= float(w.get("end", 0)) <= snapped_start + max_duration
                ]
                if safe_ends:
                    # Look for punctuated or paused word inside safe window
                    punctuated_ends = [
                        item for item in safe_ends
                        if bool(re.search(r"[.!?।]$", item[2]))
                        or (item[0] < len(all_words) - 1 and float(all_words[item[0] + 1].get("start", item[1])) - item[1] >= 0.40)
                    ]
                    if punctuated_ends:
                        snapped_end = punctuated_ends[-1][1]
                    else:
                        snapped_end = safe_ends[-1][1]

            # 4. Extract grounded speech text
            clip_words = [
                w.get("word", "").strip() for w in all_words
                if float(w.get("start", 0)) >= snapped_start and float(w.get("end", 0)) <= snapped_end
            ]
            grounded_text = " ".join(clip_words)

            logger.info(
                f"Speech Snapper: Raw [{raw_start:.1f}s - {raw_end:.1f}s] -> "
                f"Thought-Complete [{snapped_start:.2f}s - {snapped_end:.2f}s] ({snapped_end - snapped_start:.1f}s). "
                f"Words: {len(clip_words)}"
            )

            p_snapped = dict(p)
            p_snapped["raw_start"] = raw_start
            p_snapped["raw_end"] = raw_end
            p_snapped["start"] = round(snapped_start, 2)
            p_snapped["end"] = round(snapped_end, 2)
            p_snapped["duration"] = round(snapped_end - snapped_start, 2)
            if grounded_text:
                p_snapped["grounded_text"] = grounded_text
            snapped_picks.append(p_snapped)

        return snapped_picks

    def _heuristic_fallback(
        self,
        segments: List[Dict[str, Any]],
        hype_anchors: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Offline algorithm: prioritizes Multi-Signal Hype Anchors (Heatmap, Live Chat, Audio)
        first when available, then evaluates transcript cadence, keywords, and clean sentence endings.
        """
        logger.info("Executing local heuristic moment analysis on transcript...")
        
        candidates = []
        n = len(segments)
        i = 0

        # Anchor-guided candidates first (if Heatmap / Live Chat / Audio Peaks detected)
        if hype_anchors and n > 0:
            min_seg_t = float(segments[0].get("start", 0))
            max_seg_t = float(segments[-1].get("end", 0))
            for anc in hype_anchors:
                anc_t = float(anc.get("timestamp", 0))
                if anc_t < min_seg_t - 10.0 or anc_t > max_seg_t + 10.0:
                    continue
                target_start = float(anc.get("window_start", max(0.0, anc_t - 22.0)))
                target_end = float(anc.get("window_end", anc_t + 15.0))

                # Snap to segments
                s_idx = min(range(n), key=lambda k: abs(float(segments[k].get("start", 0)) - target_start))
                e_candidates = [
                    k for k in range(s_idx, n)
                    if float(segments[k].get("end", 0)) >= float(segments[s_idx].get("start", 0)) + 24.0
                    and float(segments[k].get("end", 0)) <= float(segments[s_idx].get("start", 0)) + 58.0
                ]
                if e_candidates:
                    e_idx = min(e_candidates, key=lambda k: abs(float(segments[k].get("end", 0)) - target_end))
                else:
                    e_idx = min(range(s_idx, n), key=lambda k: abs(float(segments[k].get("end", 0)) - target_end), default=s_idx)

                c_start = float(segments[s_idx].get("start", target_start))
                c_end = float(segments[e_idx].get("end", target_end))
                if c_end - c_start >= 18.0:
                    txt = " ".join(str(segments[k].get("text", "")).strip() for k in range(s_idx, e_idx + 1))
                    candidates.append({
                        "start": round(c_start, 1),
                        "end": round(c_end, 1),
                        "duration": round(c_end - c_start, 1),
                        "virality_score": int(min(97, max(80, float(anc.get("score", 86))))),
                        "text": txt,
                        "reasoning": anc.get("reason") or "Anchored on Multi-Signal Hype Spike."
                    })
        
        viral_keywords = {
            "bhai", "kya", "shot", "clutch", "op", "insane", "noob", "headshot",
            "kill", "rush", "omg", "lol", "hack", "hacker", "dead", "win", "fail",
            "crazy", "secret", "never", "why", "how", "wait", "look", "watch"
        }

        while i < n:
            start_seg = segments[i]
            clip_start = float(start_seg.get("start", 0))
            clip_text_parts = [start_seg.get("text", "").strip()]
            
            best_candidate_for_start = None

            j = i + 1
            while j < n:
                curr_seg = segments[j]
                curr_end = float(curr_seg.get("end", 0))
                duration = curr_end - clip_start
                
                if duration > 58:
                    break
                    
                seg_text = curr_seg.get("text", "").strip()
                clip_text_parts.append(seg_text)
                
                if duration >= 25:
                    full_text = " ".join(clip_text_parts)
                    words = full_text.split()
                    wpm = (len(words) / max(duration, 1)) * 60

                    # Check if ending is clean: terminal punctuation or natural pause after segment
                    ends_cleanly = bool(re.search(r"[.!?।]$", seg_text))
                    has_pause_after = (j < n - 1 and float(segments[j + 1].get("start", curr_end)) - curr_end >= 0.35)

                    # Viral gaming & reaction keyword matches
                    keyword_matches = sum(1 for w in words if w.lower().strip(".,!?:;\"'") in viral_keywords)
                    keyword_bonus = min(15, keyword_matches * 3)

                    # Score based on speech density, emotional beats, keywords, and clean ending
                    score = min(96, int(
                        60 +
                        min(wpm / 10, 20) +
                        full_text.count("?") * 3 +
                        full_text.count("!") * 3 +
                        keyword_bonus +
                        (6 if ends_cleanly or has_pause_after else 0)
                    ))
                    
                    candidate_obj = {
                        "start": round(clip_start, 1),
                        "end": round(curr_end, 1),
                        "duration": round(duration, 1),
                        "virality_score": score,
                        "text": full_text
                    }

                    if not best_candidate_for_start or score > best_candidate_for_start["virality_score"]:
                        best_candidate_for_start = candidate_obj

                j += 1
                
            if best_candidate_for_start:
                candidates.append(best_candidate_for_start)

            i += max(1, (j - i) // 2)

        if not candidates:
            # Fallback for short or low-speech videos: guarantee minimum 25-45s vertical short
            raw_start = float(segments[0].get("start", 0)) if segments else 0.0
            raw_end = float(segments[-1].get("end", 30)) if segments else 30.0
            speech_dur = raw_end - raw_start
            target_duration = max(25.0, min(speech_dur, 45.0))

            if speech_dur < 25.0:
                center = (raw_start + raw_end) / 2.0
                cand_start = max(0.0, center - target_duration / 2.0)
                cand_end = cand_start + target_duration
            else:
                cand_start = raw_start
                cand_end = raw_start + target_duration

            candidates = [{
                "start": round(cand_start, 1),
                "end": round(cand_end, 1),
                "duration": round(cand_end - cand_start, 1),
                "virality_score": 85,
                "text": " ".join(s.get("text", "") for s in segments) if segments else "Viral Highlight"
            }]

        # Sort by virality score and pick non-overlapping moments
        candidates.sort(key=lambda x: x["virality_score"], reverse=True)
        selected = []
        
        for cand in candidates:
            overlap = False
            for sel in selected:
                if not (cand["end"] <= sel["start"] or cand["start"] >= sel["end"]):
                    overlap = True
                    break
            if not overlap:
                selected.append(cand)
            if len(selected) >= 3:
                break

        # Format output matching the AI Brain JSON schema
        formatted_picks = []
        for idx, pick in enumerate(selected, 1):
            sample_words = [w for w in pick["text"].split() if len(w) > 3][:6]
            teaser = " ".join(sample_words).upper() if sample_words else "KEY MOMENT"
            
            formatted_picks.append({
                "id": idx,
                "start": pick["start"],
                "end": pick["end"],
                "text": pick.get("text", ""),
                "virality_score": pick["virality_score"],
                "reasoning": pick.get("reasoning") or "High-density speech segment with continuous narrative momentum.",
                "hook_variants": {
                    "number_promise": f"3 REASONS WHY {teaser}...",
                    "shock_fact": f"THE HIDDEN TRUTH ABOUT {teaser}...",
                    "curiosity_gap": f"Notice what happens right after this moment..."
                },
                "recommended_layout": "solo",
                "title": f"The Moment {teaser.title()}",
                "description": f"High retention highlight clip generated by HyperClip. #shorts #viral #trending",
                "hashtags": ["#shorts", "#viral", "#trending", "#hyperclip"]
            })

        return formatted_picks

    def _call_llm(self, messages: List[Dict[str, str]]) -> str:
        url = f"{self.base_url}/chat/completions"
        candidate_models = [self.model]
        if self.provider == "gemini":
            for fb in ["gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-3.1-flash-lite"]:
                if fb not in candidate_models:
                    candidate_models.append(fb)

        last_err: Optional[Exception] = None
        for model_name in candidate_models:
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.3,
            }
            
            data = json.dumps(payload).encode("utf-8")
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "HyperClip/1.0"
            }
            
            req = urllib.request.Request(url, data=data, headers=headers)
            
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    content = result["choices"][0]["message"]["content"]
                    if content and len(content.strip()) > 10:
                        logger.info(f"AI Brain successfully evaluated moments via model: {model_name}")
                        return content
                    last_err = RuntimeError(f"LLM returned empty or invalid content for model '{model_name}'")
            except urllib.error.HTTPError as e:
                err_msg = e.read().decode("utf-8", errors="ignore")
                logger.warning(f"HTTP Error {e.code} for model '{model_name}': {err_msg[:120]}. Trying next fallback...")
                last_err = RuntimeError(f"LLM API Error ({e.code}): {err_msg}")
            except Exception as e:
                logger.warning(f"Network error for model '{model_name}': {e}. Trying next fallback...")
                last_err = e

        logger.error(f"All LLM candidate models failed: {last_err}")
        if last_err is not None:
            raise last_err
        raise RuntimeError("All LLM candidate models failed without returning a valid response.")

    def _format_transcript_for_prompt(
        self,
        segments: List[Dict[str, Any]],
        audio_events: Optional[List[Dict[str, Any]]] = None,
        hype_anchors: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        lines: List[str] = []

        sorted_anchors = sorted(
            [a for a in (hype_anchors or []) if isinstance(a, dict)],
            key=lambda a: float(a.get("timestamp", 0))
        )
        if sorted_anchors:
            lines.append("=== AUDIENCE & HYPE RADAR ANCHORS (High Viewer / Chat / Audio Spikes) ===")
            top_by_score = sorted(sorted_anchors, key=lambda a: float(a.get("score", 0)), reverse=True)[:8]
            for a in top_by_score:
                t = float(a.get("timestamp", 0))
                m, sec = divmod(int(t), 60)
                srcs = "+".join(s.upper() for s in (a.get("sources") or []))
                lines.append(
                    f"- @ {t:.1f}s ({m:02d}:{sec:02d}) | HypeScore={a.get('score', 80)} "
                    f"| Signals=[{srcs}] | {a.get('reason', '')}"
                )
            lines.append("NOTE: Trace 15-30s BEFORE an anchor for setup, and keep going AFTER until the thought finishes!\n")

        inserted_anchor_indices = set()
        for s in segments:
            s_start = float(s.get("start", 0))
            s_end = float(s.get("end", 0))
            start_m, start_s = divmod(int(s_start), 60)
            speaker = f"[{s.get('speaker', 'Speaker')}]: " if s.get("speaker") else ""
            lines.append(f"[{s_start:.1f}s - {s_end:.1f}s | {start_m:02d}:{start_s:02d}] {speaker}{s.get('text', '').strip()}")

            for a_idx, a in enumerate(sorted_anchors):
                if a_idx in inserted_anchor_indices:
                    continue
                a_t = float(a.get("timestamp", 0))
                if a_t <= s_end + 1.5:
                    inserted_anchor_indices.add(a_idx)
                    a_m, a_s = divmod(int(a_t), 60)
                    srcs = "+".join(src.upper() for src in (a.get("sources") or []))
                    lines.append(
                        f">>> [AUDIENCE HYPE ANCHOR @ {a_t:.1f}s ({a_m:02d}:{a_s:02d}) | Score={a.get('score', 80)} | {srcs}]: {a.get('reason', '')} <<<"
                    )

        return "\n".join(lines)

    def _clean_and_parse_json(self, raw_text: str) -> List[Dict[str, Any]]:
        cleaned = raw_text.strip()
        # Remove markdown code fences if present
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            # Fallback regex extraction of JSON array
            match = re.search(r"\[\s*\{.*\}\s*\]", cleaned, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            logger.error(f"Failed to parse LLM JSON: {cleaned}")
            raise RuntimeError(f"LLM did not return valid JSON: {e}")
