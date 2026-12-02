"""
Multi-Signal Hype Radar for HyperClip.
Detects peak audience & creator excitement timestamps across 3 independent signals:
1. YouTube "Most Replayed" Retention Heatmap (yt-dlp MARKER_TYPE_HEATMAP)
2. YouTube Live Chat Velocity & Hype Token Spikes (live_chat replay velocity + typing-lag shift)
3. Audio Energy & Excitement Peaks (rolling local-baseline RMS z-score)

Fuses overlapping signals into ranked Hype Anchors for the AI Brain & Comparative Re-Ranker.
"""

import json
import logging
import math
import re
import statistics
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("hyperclip.hype_radar")

# High-signal English + Roman Hinglish gaming/reaction hype tokens in live chat
CHAT_HYPE_TOKENS = {
    "w", "ww", "www", "l", "op", "gg", "clutch", "omg", "omgg", "lol", "lmao",
    "lmfao", "rofl", "haha", "hahaha", "ahahaha", "wtf", "bro", "bruh", "no",
    "way", "noway", "insane", "crazy", "goat", "sheesh", "fire", "rip", "dead",
    "ded", "ayo", "ayoo", "what", "whaat", "nice", "shot", "headshot", "hacker",
    "bhai", "kya", "are", "abe", "oye", "pagal", "maza", "khatam", "bawa",
    "carry", "mortal", "scout", "snax", "speed", "god", "legend", "pro", "noob",
    "clip", "clipped", "viral", "pog", "poggers", "kekw", "lul"
}

# Spam / Poll / Bot tokens that cause artificial chat speed without viral content
CHAT_POLL_SPAM_TOKENS = {
    "1", "2", "3", "4", "5", "yes", "no", "ok", "hi", "hello", "hey", "hii",
    "ha", "haan", "na", "nahi", "present", "attendance", "done", "join"
}


def _extract_runs_text(runs: List[Dict[str, Any]]) -> str:
    """Extracts plain text and emoji shortcuts from YouTube chat message runs."""
    parts = []
    for r in runs:
        if "text" in r:
            parts.append(str(r["text"]))
        elif "emoji" in r:
            emoji_obj = r["emoji"]
            shortcuts = emoji_obj.get("shortcuts") or []
            if shortcuts:
                parts.append(str(shortcuts[0]))
            elif emoji_obj.get("emojiId"):
                parts.append(str(emoji_obj["emojiId"]))
    return "".join(parts).strip()


def _parse_chat_action(action: Dict[str, Any]) -> Optional[Tuple[float, str, float]]:
    """
    Parses a single yt-dlp live_chat NDJSON line.
    Returns (offset_seconds, message_text, hype_multiplier) or None.
    """
    replay_action = action.get("replayChatItemAction")
    if replay_action:
        offset_ms_raw = replay_action.get("videoOffsetTimeMsec")
        sub_actions = replay_action.get("actions", [])
    else:
        offset_ms_raw = action.get("videoOffsetTimeMsec")
        sub_actions = [action]

    if offset_ms_raw is None:
        return None
    try:
        offset_sec = int(offset_ms_raw) / 1000.0
    except (ValueError, TypeError):
        return None

    # Skip negative offsets (pre-stream waiting room chat)
    if offset_sec < 0.0:
        return None

    for sub in sub_actions:
        item = sub.get("addChatItemAction", {}).get("item")
        if not isinstance(item, dict):
            continue

        if "liveChatTextMessageRenderer" in item:
            renderer = item["liveChatTextMessageRenderer"]
            runs = renderer.get("message", {}).get("runs", [])
            msg = _extract_runs_text(runs)
            return (offset_sec, msg, 1.0)

        if "liveChatPaidMessageRenderer" in item:
            renderer = item["liveChatPaidMessageRenderer"]
            runs = renderer.get("message", {}).get("runs", [])
            msg = _extract_runs_text(runs) or "[SuperChat]"
            return (offset_sec, msg, 3.0)

        if "liveChatPaidStickerRenderer" in item:
            return (offset_sec, "[PaidSticker]", 2.8)

        if "liveChatMembershipItemRenderer" in item:
            return (offset_sec, "[NewMember]", 1.8)

    return None


def _score_message_hype(text: str, base_mult: float) -> Tuple[float, List[str], bool]:
    """
    Computes an emotional hype weight for a single chat message.
    Returns (weight, matched_hype_tokens, is_poll_spam).
    """
    clean = (text or "").strip()
    if not clean:
        return (0.5 * base_mult, [], False)

    lower = clean.lower()
    tokens = [t.strip(".,!?:;\"'~`") for t in lower.split() if t.strip(".,!?:;\"'~`")]

    if len(tokens) == 1 and tokens[0] in CHAT_POLL_SPAM_TOKENS:
        return (0.4 * base_mult, [], True)

    matched: List[str] = []
    for tok in tokens:
        if tok in CHAT_HYPE_TOKENS:
            matched.append(tok.upper())
        # Repeated laughter or elongated hype ("hahahaha", "oooooh", "wwwwww", "oppppp")
        elif re.search(r"^(ha){2,}|^(lol)+|^(w){3,}|^(o){3,}h*|^(kya)+$", tok):
            matched.append(tok[:8].upper())

    weight = 1.0
    if matched:
        weight += min(1.2, 0.45 * len(matched))

    # Excitement signals: ALL CAPS (at least 3 alpha chars) or multiple exclamation marks
    alpha_chars = [c for c in clean if c.isalpha()]
    if len(alpha_chars) >= 3 and sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) >= 0.75:
        weight += 0.35

    if clean.count("!") >= 2 or clean.count("?") >= 2:
        weight += 0.25

    if re.search(r"(.)\1{3,}", lower):
        weight += 0.25

    return (weight * base_mult, matched, False)


def analyze_heatmap(
    heatmap: Optional[List[Dict[str, Any]]],
    video_duration: float = 0.0,
    top_n: int = 8,
    min_separation: float = 30.0
) -> List[Dict[str, Any]]:
    """
    Extracts non-overlapping viral peaks from YouTube's "Most Replayed" heatmap.
    Filters out false 0:00 intro spikes (first 8 seconds) and scores local prominence.
    """
    if not heatmap or len(heatmap) < 5:
        return []

    values = [float(b.get("value", 0.0) or 0.0) for b in heatmap]
    baseline = statistics.median(values) if values else 0.0
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.1
    stdev = max(stdev, 0.05)

    candidates: List[Dict[str, Any]] = []
    n = len(heatmap)

    for idx, bucket in enumerate(heatmap):
        b_start = float(bucket.get("start_time", 0.0))
        b_end = float(bucket.get("end_time", b_start + 5.0))
        val = float(bucket.get("value", 0.0) or 0.0)
        center = (b_start + b_end) / 2.0

        # Ignore universal start-of-video spike where viewers begin playback
        if b_start < 8.0 and idx <= 1:
            continue

        # Local neighborhood baseline (excluding immediate neighbors)
        neighbors = [
            float(heatmap[k].get("value", 0.0) or 0.0)
            for k in range(max(0, idx - 6), min(n, idx + 7))
            if abs(k - idx) > 1
        ]
        local_med = statistics.median(neighbors) if neighbors else baseline
        prominence = val - local_med
        z_score = (val - baseline) / stdev

        # Must stand meaningfully above local baseline or have high normalized intensity
        if val < 0.28 or (prominence < 0.08 and z_score < 0.8):
            continue

        norm_score = min(98.0, max(55.0, 55.0 + val * 30.0 + max(0.0, prominence) * 35.0))
        candidates.append({
            "timestamp": round(center, 2),
            "window_start": round(max(0.0, center - 20.0), 2),
            "window_end": round(min(video_duration, center + 16.0) if video_duration > 0 else center + 16.0, 2),
            "score": round(norm_score, 1),
            "raw_intensity": round(val, 3),
            "source": "youtube_heatmap",
            "sources": ["youtube_heatmap"],
            "reason": f"YouTube Most Replayed spike (intensity={val:.2f}, +{prominence:.2f} above local baseline)"
        })

    # Greedy non-overlapping selection
    candidates.sort(key=lambda c: c["score"], reverse=True)
    selected: List[Dict[str, Any]] = []
    for cand in candidates:
        if any(abs(cand["timestamp"] - s["timestamp"]) < min_separation for s in selected):
            continue
        selected.append(cand)
        if len(selected) >= top_n:
            break

    return selected


def analyze_live_chat(
    chat_json_path: Path,
    bucket_seconds: float = 5.0,
    typing_lag_seconds: float = 5.0,
    top_n: int = 8,
    min_separation: float = 35.0,
    video_duration: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Analyzes YouTube Live Chat Replay NDJSON for sudden chat velocity & hype surges.
    Compensates for viewer typing lag by shifting the climax anchor earlier (-5s).
    Suppresses giveaway/poll spam buckets with low message diversity.
    """
    chat_path = Path(chat_json_path)
    if not chat_path.exists() or chat_path.stat().st_size == 0:
        return []

    buckets: Dict[int, Dict[str, Any]] = {}
    total_msgs = 0

    try:
        with chat_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    action = json.loads(line)
                except json.JSONDecodeError:
                    continue

                parsed = _parse_chat_action(action)
                if not parsed:
                    continue

                offset_sec, msg_text, base_mult = parsed
                total_msgs += 1
                weight, matched_tokens, is_spam = _score_message_hype(msg_text, base_mult)

                b_idx = int(offset_sec // bucket_seconds)
                b = buckets.setdefault(b_idx, {
                    "count": 0,
                    "weighted_sum": 0.0,
                    "spam_count": 0,
                    "unique_msgs": set(),
                    "token_counts": {}
                })
                b["count"] += 1
                b["weighted_sum"] += weight
                if is_spam:
                    b["spam_count"] += 1
                if len(b["unique_msgs"]) < 200:
                    b["unique_msgs"].add(msg_text.lower()[:40])
                for tok in matched_tokens:
                    b["token_counts"][tok] = b["token_counts"].get(tok, 0) + 1
    except Exception as e:
        logger.warning(f"Failed parsing live chat file {chat_path}: {e}")
        return []

    if total_msgs < 15 or not buckets:
        logger.info(f"Live chat too sparse for spike detection ({total_msgs} messages).")
        return []

    max_b = max(buckets.keys())
    # Build dense bucket hype array
    hype_series = [0.0] * (max_b + 1)
    raw_counts = [0] * (max_b + 1)

    for idx, b in buckets.items():
        cnt = b["count"]
        raw_counts[idx] = cnt
        spam_ratio = b["spam_count"] / max(1, cnt)
        diversity_ratio = len(b["unique_msgs"]) / max(1, min(cnt, 200))

        # Suppress giveaway/poll spam ("Type 1 in chat")
        if cnt >= 6 and (spam_ratio > 0.55 or diversity_ratio < 0.25):
            hype_series[idx] = b["weighted_sum"] * 0.35
        else:
            hype_series[idx] = b["weighted_sum"]

    nonzero_hype = [v for v in hype_series if v > 0]
    global_median = statistics.median(nonzero_hype) if nonzero_hype else 1.0
    global_median = max(global_median, 1.0)

    candidates: List[Dict[str, Any]] = []
    # Rolling 60s baseline = +-6 buckets (excluding immediate +-1 buckets)
    half_win = max(4, int(30.0 / bucket_seconds))

    for idx in range(len(hype_series)):
        val = hype_series[idx]
        cnt = raw_counts[idx]
        if cnt < 4 or val <= global_median * 1.4:
            continue

        bg_vals = [
            hype_series[k]
            for k in range(max(0, idx - half_win), min(len(hype_series), idx + half_win + 1))
            if abs(k - idx) > 1
        ]
        local_base = statistics.median(bg_vals) if bg_vals else global_median
        local_base = max(local_base, global_median * 0.75, 1.0)

        ratio = val / local_base
        if ratio < 2.0:
            continue

        burst_time = (idx + 0.5) * bucket_seconds
        # Compensate for viewer typing lag: real action happened ~5s earlier
        climax_time = max(0.0, burst_time - typing_lag_seconds)

        # Gather top hype words in this burst + next bucket
        agg_tokens: Dict[str, int] = {}
        for k in (idx, idx + 1):
            if k in buckets:
                for tok, c in buckets[k]["token_counts"].items():
                    agg_tokens[tok] = agg_tokens.get(tok, 0) + c
        top_tokens = [t for t, _ in sorted(agg_tokens.items(), key=lambda x: x[1], reverse=True)[:4]]
        tokens_str = f" ({', '.join(top_tokens)})" if top_tokens else ""

        score = min(99.0, max(62.0, 58.0 + min(30.0, (ratio - 1.5) * 11.0) + min(11.0, len(top_tokens) * 3.0)))
        win_start = max(0.0, climax_time - 22.0)
        win_end = climax_time + 15.0
        if video_duration > 0:
            win_end = min(video_duration, win_end)

        candidates.append({
            "timestamp": round(climax_time, 2),
            "burst_timestamp": round(burst_time, 2),
            "window_start": round(win_start, 2),
            "window_end": round(win_end, 2),
            "score": round(score, 1),
            "velocity_ratio": round(ratio, 2),
            "msgs_in_window": cnt,
            "source": "live_chat_spike",
            "sources": ["live_chat_spike"],
            "reason": f"Live chat surged {ratio:.1f}x baseline ({cnt} msgs/{int(bucket_seconds)}s{tokens_str})"
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    selected: List[Dict[str, Any]] = []
    for cand in candidates:
        if any(abs(cand["timestamp"] - s["timestamp"]) < min_separation for s in selected):
            continue
        selected.append(cand)
        if len(selected) >= top_n:
            break

    logger.info(f"Live Chat Radar: Analyzed {total_msgs} chat messages -> {len(selected)} hype spikes detected.")
    return selected


def analyze_audio_peaks(
    wav_path: Optional[str],
    top_n: int = 8,
    min_separation: float = 30.0
) -> List[Dict[str, Any]]:
    """
    Detects audio energy spikes (screams, laughter bursts, clutch reactions) normalized
    against the stream's own rolling RMS baseline using z-score prominence.
    """
    if not wav_path or not Path(wav_path).exists():
        return []

    try:
        import numpy as np
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            total_frames = wf.getnframes()
            total_dur = total_frames / float(sr)
            if total_dur < 5.0:
                return []

            raw = wf.readframes(total_frames)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if ch > 1:
                audio = audio.reshape(-1, ch).mean(axis=1)

            hop = sr
            win = sr * 2
            times: List[float] = []
            energies: List[float] = []
            for i in range(0, max(1, len(audio) - win), hop):
                chunk = audio[i:i + win]
                if len(chunk) == 0:
                    continue
                rms = float(np.sqrt(np.mean(chunk ** 2)))
                times.append((i + win * 0.5) / float(sr))
                energies.append(rms)

            if len(energies) < 5:
                return []

            arr = np.array(energies, dtype=np.float32)
            global_med = float(np.median(arr))
            global_std = max(float(np.std(arr)), 1e-3)

            candidates: List[Dict[str, Any]] = []
            for idx, (t, rms) in enumerate(zip(times, energies)):
                # Local 30s baseline around idx
                bg = [
                    energies[k]
                    for k in range(max(0, idx - 15), min(len(energies), idx + 16))
                    if abs(k - idx) > 2
                ]
                local_med = float(np.median(bg)) if bg else global_med
                ratio = rms / max(local_med, 100.0)
                z = (rms - global_med) / global_std

                if ratio < 1.55 or z < 1.0:
                    continue

                score = min(94.0, max(55.0, 56.0 + min(24.0, (ratio - 1.3) * 18.0) + min(14.0, z * 4.5)))
                candidates.append({
                    "timestamp": round(t, 2),
                    "window_start": round(max(0.0, t - 20.0), 2),
                    "window_end": round(min(total_dur, t + 14.0), 2),
                    "score": round(score, 1),
                    "energy_ratio": round(ratio, 2),
                    "source": "audio_peak",
                    "sources": ["audio_peak"],
                    "reason": f"Audio excitement peak ({ratio:.1f}x local volume)"
                })

            candidates.sort(key=lambda c: c["score"], reverse=True)
            selected: List[Dict[str, Any]] = []
            for cand in candidates:
                if any(abs(cand["timestamp"] - s["timestamp"]) < min_separation for s in selected):
                    continue
                selected.append(cand)
                if len(selected) >= top_n:
                    break

            return selected
    except Exception as e:
        logger.warning(f"Audio peak analysis bypassed: {e}")
        return []


def fuse_hype_signals(
    heatmap_anchors: Optional[List[Dict[str, Any]]] = None,
    chat_anchors: Optional[List[Dict[str, Any]]] = None,
    audio_anchors: Optional[List[Dict[str, Any]]] = None,
    cluster_radius: float = 20.0,
    max_anchors: int = 12
) -> List[Dict[str, Any]]:
    """
    Merges independent hype anchors (YouTube Heatmap, Live Chat Velocity, Audio Peaks).
    Anchors confirmed by 2+ independent signals receive a Consensus Multiplier Boost.
    """
    all_raw: List[Dict[str, Any]] = []
    for lst in (heatmap_anchors or [], chat_anchors or [], audio_anchors or []):
        all_raw.extend(lst)

    if not all_raw:
        return []

    # Sort descending by individual signal score so strongest signal becomes cluster center
    all_raw.sort(key=lambda a: float(a.get("score", 0)), reverse=True)
    clusters: List[Dict[str, Any]] = []

    for anchor in all_raw:
        t = float(anchor.get("timestamp", 0.0))
        matched_cluster = None
        for cl in clusters:
            if abs(t - cl["timestamp"]) <= cluster_radius:
                matched_cluster = cl
                break

        if matched_cluster is None:
            clusters.append({
                "timestamp": round(t, 2),
                "window_start": float(anchor.get("window_start", max(0.0, t - 20.0))),
                "window_end": float(anchor.get("window_end", t + 15.0)),
                "base_score": float(anchor.get("score", 70.0)),
                "score": float(anchor.get("score", 70.0)),
                "sources": list(anchor.get("sources") or [anchor.get("source", "unknown")]),
                "reasons": [anchor.get("reason", "")] if anchor.get("reason") else []
            })
        else:
            # Merge into cluster
            src = anchor.get("source", "unknown")
            if src not in matched_cluster["sources"]:
                matched_cluster["sources"].append(src)
                # Weighted average timestamp towards higher-precision signal (chat/audio over coarse heatmap)
                if src in ("live_chat_spike", "audio_peak") and "youtube_heatmap" in matched_cluster["sources"]:
                    matched_cluster["timestamp"] = round((matched_cluster["timestamp"] * 0.35 + t * 0.65), 2)
                else:
                    matched_cluster["timestamp"] = round((matched_cluster["timestamp"] + t) / 2.0, 2)

            matched_cluster["window_start"] = min(
                matched_cluster["window_start"],
                float(anchor.get("window_start", max(0.0, t - 20.0)))
            )
            matched_cluster["window_end"] = max(
                matched_cluster["window_end"],
                float(anchor.get("window_end", t + 15.0))
            )
            matched_cluster["base_score"] = max(matched_cluster["base_score"], float(anchor.get("score", 70.0)))
            if anchor.get("reason") and anchor["reason"] not in matched_cluster["reasons"]:
                matched_cluster["reasons"].append(anchor["reason"])

            # Consensus boost when independent signals corroborate the exact same moment!
            unique_src_count = len(set(matched_cluster["sources"]))
            consensus_boost = 14.0 * (unique_src_count - 1)
            matched_cluster["score"] = min(100.0, round(matched_cluster["base_score"] + consensus_boost, 1))

    fused: List[Dict[str, Any]] = []
    for cl in clusters:
        fused.append({
            "timestamp": round(cl["timestamp"], 2),
            "window_start": round(cl["window_start"], 2),
            "window_end": round(cl["window_end"], 2),
            "score": round(cl["score"], 1),
            "sources": cl["sources"],
            "multi_signal": len(set(cl["sources"])) >= 2,
            "reason": " + ".join(cl["reasons"])
        })

    fused.sort(key=lambda x: x["score"], reverse=True)
    return fused[:max_anchors]


def fetch_youtube_engagement_signals(
    source_url: str,
    cache_dir: Path,
    video_id: str,
    chat_timeout_sec: int = 90
) -> Dict[str, Any]:
    """
    Fetches YouTube Most Replayed heatmap (instant) and Live Chat Replay NDJSON (with timeout).
    Safe against live-ongoing streams (skips infinite live chat) and network errors.
    """
    result: Dict[str, Any] = {
        "duration": 0.0,
        "heatmap": [],
        "live_chat_path": None,
        "is_live": False
    }

    if not source_url or not (source_url.startswith("http://") or source_url.startswith("https://") or source_url.startswith("www.")):
        return result

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = cache_dir / f"{video_id}_ytmeta.json"
    expected_chat_path = cache_dir / f"{video_id}.live_chat.json"

    try:
        if meta_cache.exists():
            cached_meta = json.loads(meta_cache.read_text(encoding="utf-8"))
            result["duration"] = float(cached_meta.get("duration") or 0.0)
            result["heatmap"] = cached_meta.get("heatmap") or []
            result["is_live"] = bool(cached_meta.get("is_live", False))
            has_chat_replay = bool(cached_meta.get("has_chat_replay", False))
        else:
            import yt_dlp
            ydl_opts = {"quiet": True, "skip_download": True, "noplaylist": True}
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(source_url, download=False) or {}

            result["duration"] = float(info.get("duration") or 0.0)
            result["heatmap"] = info.get("heatmap") or []
            live_status = str(info.get("live_status") or "")
            result["is_live"] = live_status in ("is_live", "is_upcoming")

            chat_subs = (info.get("subtitles") or {}).get("live_chat") or []
            has_chat_replay = any(
                isinstance(s, dict) and s.get("protocol") == "youtube_live_chat_replay"
                for s in chat_subs
            )

            meta_cache.write_text(json.dumps({
                "duration": result["duration"],
                "heatmap": result["heatmap"],
                "is_live": result["is_live"],
                "has_chat_replay": has_chat_replay
            }), encoding="utf-8")

        logger.info(
            f"YouTube Radar Metadata [{video_id}]: duration={result['duration']:.0f}s, "
            f"heatmap_buckets={len(result['heatmap'])}, has_chat_replay={has_chat_replay}"
        )

        # Download Live Chat Replay if available and not already cached
        if has_chat_replay and not result["is_live"]:
            existing_chats = sorted(cache_dir.glob(f"{video_id}*live_chat*.json"))
            if existing_chats and existing_chats[0].stat().st_size > 100:
                result["live_chat_path"] = str(existing_chats[0])
            else:
                out_template = str(cache_dir / f"{video_id}.%(ext)s")
                cmd = [
                    sys.executable, "-m", "yt_dlp",
                    "--no-playlist",
                    "--skip-download",
                    "--write-subs",
                    "--sub-langs", "live_chat",
                    "-o", out_template,
                    source_url
                ]
                logger.info(f"Fetching YouTube Live Chat Replay for velocity spike detection (timeout={chat_timeout_sec}s)...")
                try:
                    subprocess.run(cmd, timeout=chat_timeout_sec, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except subprocess.TimeoutExpired:
                    logger.warning(f"Live chat replay download hit {chat_timeout_sec}s timeout; checking partial chat file.")
                except Exception as dl_err:
                    logger.warning(f"Live chat replay download warning: {dl_err}")

                # Check finished file or partial .part file if timed out on a huge 4-hour stream
                finished = sorted(cache_dir.glob(f"{video_id}*live_chat*.json"))
                partial = sorted(cache_dir.glob(f"{video_id}*live_chat*.json.part"))
                if finished and finished[0].stat().st_size > 100:
                    result["live_chat_path"] = str(finished[0])
                elif partial and partial[0].stat().st_size > 100:
                    try:
                        partial[0].replace(expected_chat_path)
                        result["live_chat_path"] = str(expected_chat_path)
                    except Exception:
                        result["live_chat_path"] = str(partial[0])

    except Exception as e:
        logger.warning(f"YouTube engagement radar bypassed for {video_id}: {e}")

    return result


def collect_all_hype_signals(
    source_url: Optional[str],
    audio_path: Optional[str],
    cache_dir: Path,
    video_id: str,
    chat_timeout_sec: int = 90
) -> Dict[str, Any]:
    """
    Runs all available hype signal detectors (YouTube Heatmap + Live Chat Velocity + Audio Peaks)
    and fuses them into a ranked list of Hype Anchors.
    """
    yt_data = fetch_youtube_engagement_signals(
        source_url=source_url or "",
        cache_dir=cache_dir,
        video_id=video_id,
        chat_timeout_sec=chat_timeout_sec
    )

    duration = float(yt_data.get("duration") or 0.0)
    heatmap_anchors = analyze_heatmap(yt_data.get("heatmap"), video_duration=duration)
    chat_anchors = []
    if yt_data.get("live_chat_path"):
        chat_anchors = analyze_live_chat(Path(yt_data["live_chat_path"]), video_duration=duration)
    audio_anchors = analyze_audio_peaks(audio_path)

    fused = fuse_hype_signals(
        heatmap_anchors=heatmap_anchors,
        chat_anchors=chat_anchors,
        audio_anchors=audio_anchors
    )

    logger.info(
        f"Hype Radar Summary [{video_id}]: "
        f"heatmap={len(heatmap_anchors)}, chat_spikes={len(chat_anchors)}, "
        f"audio_peaks={len(audio_anchors)} -> {len(fused)} fused anchors."
    )

    return {
        "heatmap_count": len(heatmap_anchors),
        "chat_spike_count": len(chat_anchors),
        "audio_peak_count": len(audio_anchors),
        "heatmap_anchors": heatmap_anchors,
        "chat_anchors": chat_anchors,
        "audio_anchors": audio_anchors,
        "fused_anchors": fused
    }
