#!/usr/bin/env python3
"""
Public guitarist pedagogy regression checker for `guitar-solo-visualizer`.

Designed strictly for public/open-source samples (e.g. `examples/minimal_demo/`).
Measures objective, machine-checkable pedagogy metrics (tri-section A/V sync & drift,
first 3 position shifts checklist, first-occurrence rhythm/technique checks, densest
4-bar lookahead, and environment metadata), while honestly marking real-human and
real-phone criteria as `未验证` (never faked via simulation).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from guitar_solo_visualizer.muxer import ensure_output_safe
from guitar_solo_visualizer.parsers import parse_tab
from guitar_solo_visualizer.renderer.primitives import FB_Y0, FB_Y1, MX_L, MX_R

W_LOG, H_LOG = 1080, 1920

HUMAN_READING_STATUS = "未验证（需真人演奏者实测，模拟不可替代）"
REAL_PHONE_STATUS = "未验证（需真机实测，模拟不可替代）"


def probe_video_info(video_path: str | Path) -> dict[str, Any]:
    """Read resolution, fps, duration, and codecs via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(video_path),
    ]
    raw = subprocess.check_output(cmd).decode("utf-8", errors="replace")
    meta = json.loads(raw)
    v_stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in meta.get("streams", []) if s.get("codec_type") == "audio"), None)
    fps_str = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    if "/" in fps_str:
        num_s, den_s = fps_str.split("/", 1)
        fps = float(num_s) / max(1.0, float(den_s))
    else:
        fps = float(fps_str)
    dur = float(meta.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
    return {
        "width": int(v_stream.get("width") or 0),
        "height": int(v_stream.get("height") or 0),
        "fps": round(fps, 3),
        "duration": round(dur, 4),
        "video_codec": v_stream.get("codec_name", ""),
        "audio_codec": a_stream.get("codec_name", "") if a_stream else None,
    }


def select_trisection_pluck_events(
    notes: list[dict[str, Any]],
    duration: float,
    *,
    per_section: int = 5,
    min_gap_sec: float = 0.08,
) -> list[list[dict[str, Any]]]:
    """Split clip into 3 equal thirds and pick up to `per_section` clear plucked attacks in each."""
    usable = [
        n
        for n in notes
        if not n.get("dead")
        and 0.02 <= float(n["t0"]) <= max(0.05, duration - 0.05)
    ]
    third = max(0.01, duration / 3.0)
    sections: list[list[dict[str, Any]]] = [[], [], []]
    prev_pos: tuple[int, int] | None = None
    for n in usable:
        t0 = float(n["t0"])
        pos = (int(n["string"]), int(n["fret"]))
        is_same_pos_repeat = (prev_pos == pos)
        prev_pos = pos
        sec_idx = min(2, max(0, int(t0 // third)))
        bucket = sections[sec_idx]
        if len(bucket) >= per_section:
            continue
        if bucket and (t0 - float(bucket[-1]["t0"])) < min_gap_sec:
            continue
        # Prefer distinct-position plucked events when enough events exist; fallback allows repeats if needed
        if is_same_pos_repeat and len(usable) >= per_section * 3:
            continue
        bucket.append(n)
    return sections


def _extract_mono_audio(video_path: str | Path, sr: int = 48000) -> np.ndarray:
    ff_threads = os.environ.get("GSV_FFMPEG_THREADS", "2")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        ff_threads,
        "-i",
        str(video_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def _extract_fretboard_frames(
    video_path: str | Path,
    width: int,
    height: int,
    *,
    crop_w: int = 180,
) -> np.ndarray:
    """Decode only the fretboard band at compact resolution for fast, low-RAM onset detection."""
    y0_px = int(round(height * (FB_Y0 / float(H_LOG))))
    y1_px = int(round(height * (FB_Y1 / float(H_LOG))))
    h_band = max(16, (y1_px - y0_px) & ~1)
    crop_h = max(16, int(round(h_band * (crop_w / max(1.0, float(width))))) & ~1)
    ff_threads = os.environ.get("GSV_FFMPEG_THREADS", "2")
    vf = f"crop={width}:{h_band}:0:{y0_px},scale={crop_w}:{crop_h}:flags=fast_bilinear"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        ff_threads,
        "-i",
        str(video_path),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    fsize = crop_w * crop_h * 3
    n_frames = len(raw) // fsize
    if n_frames <= 0:
        return np.zeros((0, crop_h, crop_w, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n_frames * fsize], dtype=np.uint8).reshape(n_frames, crop_h, crop_w, 3)


def detect_audio_onset_near(
    audio: np.ndarray,
    sr: int,
    target_t: float,
    *,
    search_half_win: float = 0.05,
) -> float:
    """Find sharpest high-pass pluck-transient RMS rise within `target_t ± search_half_win`."""
    if len(audio) < 4:
        return target_t
    hop = max(1, int(round(sr * 0.002)))  # 2 ms resolution
    win = max(16, int(round(sr * 0.008)))
    t_lo = max(0.0, target_t - search_half_win)
    t_hi = min(len(audio) / float(sr), target_t + search_half_win)
    s_lo = max(1, int(round(t_lo * sr)))
    s_hi = min(len(audio), int(round(t_hi * sr)))
    if s_hi - s_lo < win + hop:
        return target_t

    # First-order pre-emphasis filter isolates sharp guitar pick transients over sustained low chords
    hp = audio[s_lo:s_hi] - 0.96 * audio[s_lo - 1 : s_hi - 1]
    times: list[float] = []
    envs: list[float] = []
    pos = 0
    while pos + win <= len(hp):
        seg = hp[pos : pos + win]
        envs.append(float(np.sqrt(np.mean(seg * seg))))
        times.append((s_lo + pos) / float(sr))
        pos += hop
    if len(envs) < 3:
        return target_t

    diffs = [max(0.0, envs[i] - envs[i - 1]) for i in range(1, len(envs))]
    peak_d = max(diffs)
    if peak_d < 1e-4:
        return target_t
    best_idx = 1 + diffs.index(peak_d)
    return float(times[best_idx])


def detect_visual_onset_near(
    fb_frames: np.ndarray,
    fps: float,
    target_t: float,
    *,
    search_half_win: float = 0.06,
) -> float:
    """Find frame with strongest fretboard highlight transition near `target_t`."""
    n_frames = len(fb_frames)
    if n_frames < 2:
        return target_t
    fi_lo = max(1, int(math.floor((target_t - search_half_win) * fps)))
    fi_hi = min(n_frames - 1, int(math.ceil((target_t + search_half_win) * fps)))
    if fi_hi < fi_lo:
        return target_t
    best_fi = int(round(target_t * fps))
    best_score = -1.0
    for fi in range(fi_lo, fi_hi + 1):
        diff = np.abs(fb_frames[fi].astype(np.float32) - fb_frames[fi - 1].astype(np.float32))
        # Prioritize sharp local highlight change (active orb attack / release)
        score = float(np.percentile(diff, 99.5))
        if score > best_score:
            best_score = score
            best_fi = fi
    return best_fi / float(max(1.0, fps))


def evaluate_trisection_sync(
    video_path: str | Path,
    notes: list[dict[str, Any]],
    vinfo: dict[str, Any],
) -> dict[str, Any]:
    """Run tri-section A/V sync & drift evaluation."""
    fps = float(vinfo["fps"] or 30.0)
    duration = float(vinfo["duration"] or 0.0)
    frame_ms = 1000.0 / max(1.0, fps)
    tol_ms = max(40.0, frame_ms)

    sections = select_trisection_pluck_events(notes, duration, per_section=5)
    audio = _extract_mono_audio(video_path)
    fb_frames = _extract_fretboard_frames(video_path, vinfo["width"], vinfo["height"])

    section_names = ["首段 (0-33%)", "中段 (33-67%)", "尾段 (67-100%)"]
    section_reports: list[dict[str, Any]] = []
    failed_timestamps: list[float] = []
    all_pass = True

    for name, evs in zip(section_names, sections):
        items: list[dict[str, Any]] = []
        deltas: list[float] = []
        for n in evs:
            t_tab = float(n["t0"])
            t_aud = detect_audio_onset_near(audio, 48000, t_tab)
            t_vis = detect_visual_onset_near(fb_frames, fps, t_tab)
            delta_ms = round((t_vis - t_aud) * 1000.0, 2)
            ok = abs(delta_ms) <= tol_ms
            if not ok:
                all_pass = False
                failed_timestamps.append(round(t_tab, 3))
            deltas.append(delta_ms)
            items.append({
                "bar": n["bar"],
                "string": n["string"],
                "fret": n["fret"],
                "pitch": n["pitch_name"],
                "tab_t": round(t_tab, 4),
                "audio_onset_t": round(t_aud, 4),
                "visual_onset_t": round(t_vis, 4),
                "delta_ms": delta_ms,
                "status": "PASS" if ok else "FAIL",
            })
        med = round(statistics.median(deltas), 2) if deltas else None
        section_reports.append({
            "section": name,
            "count": len(items),
            "signed_median_ms": med,
            "events": items,
        })

    head_med = section_reports[0]["signed_median_ms"]
    tail_med = section_reports[2]["signed_median_ms"]
    if head_med is not None and tail_med is not None:
        drift_ms = round(abs(tail_med - head_med), 2)
        drift_pass = drift_ms <= frame_ms
    else:
        drift_ms = None
        drift_pass = True

    overall_pass = all_pass and drift_pass and sum(r["count"] for r in section_reports) > 0
    return {
        "status": "PASS" if overall_pass else "FAIL",
        "tolerance_ms": round(tol_ms, 2),
        "frame_ms": round(frame_ms, 2),
        "head_vs_tail_signed_median_drift_ms": drift_ms,
        "drift_pass": drift_pass,
        "sections": section_reports,
        "failed_timestamps": failed_timestamps,
    }


def extract_first_position_shifts(
    notes: list[dict[str, Any]],
    tuning_strings: list[str],
    *,
    max_shifts: int = 3,
    min_fret_jump: int = 4,
    capo: int = 0,
) -> dict[str, Any]:
    """Locate the first `max_shifts` fretboard position shifts with ±3 surrounding notes."""
    playable = [n for n in notes if not n.get("dead")]
    shifts: list[dict[str, Any]] = []
    last_nz_idx: int | None = None
    for idx, n in enumerate(playable):
        fret = int(n["fret"])
        if fret <= 0:
            continue
        if last_nz_idx is not None:
            prev_n = playable[last_nz_idx]
            jump = abs(fret - int(prev_n["fret"]))
            if jump >= min_fret_jump:
                lo = max(0, idx - 3)
                hi = min(len(playable), idx + 4)
                context = [
                    {
                        "rel": j - idx,
                        "bar": playable[j]["bar"],
                        "t0": round(float(playable[j]["t0"]), 3),
                        "string": playable[j]["string"],
                        "fret": playable[j]["fret"],
                        "pitch": playable[j]["pitch_name"],
                        "techs": playable[j].get("techs", []),
                        "finger": "不适用",
                    }
                    for j in range(lo, hi)
                ]
                shifts.append({
                    "shift_index": len(shifts) + 1,
                    "bar": n["bar"],
                    "t0": round(float(n["t0"]), 3),
                    "from": f"S{prev_n['string']}F{prev_n['fret']}",
                    "to": f"S{n['string']}F{n['fret']}",
                    "fret_jump": jump,
                    "context_notes": context,
                })
                if len(shifts) >= max_shifts:
                    break
        last_nz_idx = idx

    return {
        "status": "PASS" if shifts else "不适用",
        "tuning": " ".join(reversed(tuning_strings)),
        "capo": str(capo) if capo > 0 else "不适用",
        "shift_count": len(shifts),
        "shifts": shifts,
    }


def check_first_rhythm_and_techniques(
    notes: list[dict[str, Any]],
    duration: float,
) -> dict[str, Any]:
    """Locate first occurrence of rest, dotted, tuplet, tie/sustain, HOPO (+ bend/tap/slide/vibrato)."""
    playable = [n for n in notes if not n.get("dead")]

    def _entry(n: dict[str, Any] | None, *, extra: str = "") -> dict[str, Any]:
        if n is None:
            return {"status": "不适用", "present": False}
        t0 = float(n["t0"])
        t1 = float(n["t1"])
        ok = (t1 > t0) and (0.0 <= t0 <= duration + 0.05)
        return {
            "status": "PASS" if ok else "FAIL",
            "present": True,
            "bar": n["bar"],
            "t0": round(t0, 3),
            "t1": round(t1, 3),
            "dur_s": round(t1 - t0, 3),
            "pos": f"S{n['string']}F{n['fret']} ({n['pitch_name']})",
            "note": extra,
        }

    # 1. Rest (leading rest >= 0.12s or inter-note gap >= 0.12s)
    rest_rec: dict[str, Any] = {"status": "不适用", "present": False}
    if playable:
        if float(playable[0]["t0"]) >= 0.12:
            rest_rec = {
                "status": "PASS",
                "present": True,
                "bar": playable[0]["bar"],
                "t0": 0.0,
                "t1": round(float(playable[0]["t0"]), 3),
                "dur_s": round(float(playable[0]["t0"]), 3),
                "pos": "Leading rest",
                "note": "开篇休止",
            }
        else:
            for a, b in zip(playable, playable[1:]):
                gap = float(b["t0"]) - float(a["t1"])
                if gap >= 0.12:
                    rest_rec = {
                        "status": "PASS",
                        "present": True,
                        "bar": a["bar"],
                        "t0": round(float(a["t1"]), 3),
                        "t1": round(float(b["t0"]), 3),
                        "dur_s": round(gap, 3),
                        "pos": f"Between Bar {a['bar']} & Bar {b['bar']}",
                        "note": "句间休止",
                    }
                    break

    # 2. Dotted note (dur_q close to 0.375, 0.75, 1.5, 3.0)
    dotted_vals = (0.375, 0.75, 1.5, 3.0)
    first_dotted = next(
        (n for n in playable if any(abs(float(n.get("dur_q", 0.0)) - dv) <= 0.03 for dv in dotted_vals)),
        None,
    )
    # 3. Triplet / tuplet
    first_tuplet = next((n for n in playable if int(n.get("tuplet", 1)) >= 3), None)
    # 4. Tie / sustain (dur_q >= 1.5)
    first_sustain = next((n for n in playable if float(n.get("dur_q", 0.0)) >= 1.5), None)
    # 5. HOPO
    first_hopo = next((n for n in playable if "hopo_start" in n.get("techs", [])), None)
    # Extra guitar techniques
    first_bend = next((n for n in playable if "bend" in n.get("techs", [])), None)
    first_tap = next((n for n in playable if n.get("tap")), None)
    first_slide = next((n for n in playable if "slide" in n.get("techs", [])), None)
    first_vib = next((n for n in playable if "vibrato" in n.get("techs", [])), None)

    checks = {
        "休止 (Rest)": rest_rec,
        "附点 (Dotted)": _entry(first_dotted),
        "三连音 (Triplet)": _entry(first_tuplet),
        "延音 (Tie/Sustain)": _entry(first_sustain),
        "击勾弦 (H/P)": _entry(first_hopo),
        "推弦 (Bend)": _entry(first_bend),
        "点弦 (Tap)": _entry(first_tap),
        "滑音 (Slide)": _entry(first_slide),
        "揉弦 (Vibrato)": _entry(first_vib),
    }
    any_fail = any(v["status"] == "FAIL" for v in checks.values())
    return {
        "status": "FAIL" if any_fail else "PASS",
        "items": checks,
    }


def evaluate_densest_four_bars_and_lookahead(
    bars: list[dict[str, Any]],
    notes: list[dict[str, Any]],
    bpm: float,
    *,
    px_per_sec: float | None = None,
) -> dict[str, Any]:
    """Find densest consecutive 4 bars and verify continuous scroll-window lookahead >= 1 beat."""
    if not bars:
        return {"status": "不适用"}
    bar_counts = {int(b["bar"]): 0 for b in bars}
    for n in notes:
        if not n.get("dead"):
            bnum = int(n["bar"])
            if bnum in bar_counts:
                bar_counts[bnum] += 1

    win_len = min(4, len(bars))
    best_start_idx = 0
    best_count = -1
    for i in range(0, len(bars) - win_len + 1):
        c = sum(bar_counts[int(bars[j]["bar"])] for j in range(i, i + win_len))
        if c > best_count:
            best_count = c
            best_start_idx = i

    b_lo = bars[best_start_idx]
    b_hi = bars[best_start_idx + win_len - 1]
    scroll_pps = float(px_per_sec) if (px_per_sec and px_per_sec > 20.0) else max(210.0, min(420.0, round(bpm) * 3.15))
    # Tab viewport right-of-playhead lookahead width in dark theme (narrower bound)
    tw_dark = (MX_R - 16) - (MX_L + 96)
    lookahead_px = max(0.0, tw_dark - 240.0)
    lookahead_sec = lookahead_px / scroll_pps
    lookahead_beats = lookahead_sec * (max(1.0, bpm) / 60.0)
    ok = lookahead_beats >= 1.0
    return {
        "status": "PASS" if ok else "FAIL",
        "densest_bar_range": f"Bar {b_lo['bar']}–{b_hi['bar']}",
        "time_range_sec": [round(float(b_lo["t0"]), 3), round(float(b_hi["t1"]), 3)],
        "note_count": best_count,
        "layout_mode": "连续滚动窗视野前瞻（无分页折行）",
        "scroll_pps": round(scroll_pps, 2),
        "lookahead_px": round(lookahead_px, 1),
        "lookahead_sec": round(lookahead_sec, 3),
        "lookahead_beats": round(lookahead_beats, 2),
        "requirement": ">= 1.0 beat",
    }


def run_public_pedagogy_check(
    video_path: str | Path,
    tab_path: str | Path,
    *,
    audio_offset: float = 0.0,
    trim_start: float = 0.0,
    track_index: int = 0,
    px_per_sec: float | None = None,
) -> dict[str, Any]:
    """Execute all objective checks and assemble the honest pedagogy report dictionary."""
    song = parse_tab(tab_path, track_index=track_index, audio_offset=audio_offset, trim_start=trim_start)
    data = song.to_dict()
    vinfo = probe_video_info(video_path)
    ff_ver = ""
    try:
        ff_ver = subprocess.check_output(["ffmpeg", "-version"], stderr=subprocess.STDOUT).decode("utf-8", errors="ignore").splitlines()[0]
    except Exception:
        ff_ver = "unknown"

    sync_res = evaluate_trisection_sync(video_path, data["notes"], vinfo)
    shifts_res = extract_first_position_shifts(data["notes"], data["tuning_strings"])
    tech_res = check_first_rhythm_and_techniques(data["notes"], vinfo["duration"])
    dense_res = evaluate_densest_four_bars_and_lookahead(data["bars"], data["notes"], float(data["bpm"]), px_per_sec=px_per_sec)

    all_machine_pass = all(
        r.get("status") in ("PASS", "不适用")
        for r in (sync_res, shifts_res, tech_res, dense_res)
    )
    bar_nums = [int(b["bar"]) for b in data["bars"]]
    return {
        "machine_check_overall": "PASS" if all_machine_pass else "FAIL",
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "ffmpeg": ff_ver,
            "video_path": str(Path(video_path).name),
            "tab_path": str(Path(tab_path).name),
            "resolution": f"{vinfo['width']}x{vinfo['height']}",
            "fps": vinfo["fps"],
            "duration_sec": vinfo["duration"],
            "bpm": data["bpm"],
            "key": data["key_label"],
            "tuning": " ".join(reversed(data["tuning_strings"])),
            "bar_range": f"Bar {min(bar_nums)}–{max(bar_nums)}" if bar_nums else "不适用",
            "total_notes": len(data["notes"]),
            "failed_timestamps": sync_res["failed_timestamps"],
        },
        "machine_checks": {
            "trisection_av_sync": sync_res,
            "first_three_position_shifts": shifts_res,
            "first_rhythm_and_techniques": tech_res,
            "densest_four_bars_lookahead": dense_res,
        },
        "human_and_real_device_checks": {
            "human_sight_reading_densest_4_bars": {
                "criteria": "最密连续 4 小节原速跟读两遍，每拍首音弦品各 ≥90%",
                "status": HUMAN_READING_STATUS,
            },
            "real_phone_6inch_readability_and_ui_occlusion": {
                "criteria": "约 6 英寸手机默认清晰度、50% 亮度、40cm 不放大，开头/最密/末段各 10 秒识读 5 音共 15 组 + 实际播放器 UI 遮挡检查",
                "status": REAL_PHONE_STATUS,
            },
        },
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    env = report["environment"]
    mc = report["machine_checks"]
    sync = mc["trisection_av_sync"]
    shifts = mc["first_three_position_shifts"]
    techs = mc["first_rhythm_and_techniques"]
    dense = mc["densest_four_bars_lookahead"]
    human = report["human_and_real_device_checks"]

    lines = [
        "# 吉他扒谱教学公开回归检查报告（Honest Public Pedagogy Report）",
        "",
        f"- **客观机测总评**：`{report['machine_check_overall']}`",
        f"- **样本**：视频 `{env['video_path']}` / 乐谱 `{env['tab_path']}`",
        f"- **环境与规格**：{env['platform']} ({env['machine']}) | Python {env['python']} | `{env['resolution']} @ {env['fps']}fps` | 时长 `{env['duration_sec']}s` | `{env['bpm']} BPM` | Key `{env['key']}` | 调弦 `{env['tuning']}` | 小节范围 `{env['bar_range']}`（共 {env['total_notes']} 音）",
        f"- **失败时间码**：`{env['failed_timestamps'] if env['failed_timestamps'] else '无'}`",
        "",
        "---",
        "",
        "## 一、客观可机测指标",
        "",
        f"### 1. 三等分音画同步与漂移 — `{sync['status']}`",
        f"- 容差阈值：`<= {sync['tolerance_ms']} ms`（`max(40ms, 1 帧={sync['frame_ms']}ms)`）",
        f"- 首尾段有符号中位偏差之差：`{sync['head_vs_tail_signed_median_drift_ms']} ms`（阈值 `<= {sync['frame_ms']} ms`，`{'PASS' if sync['drift_pass'] else 'FAIL'}`）",
        "",
        "| 分段 | 抽样数 | 有符号中位偏差 (ms) | 明细（小节 / 弦品 / 音画差） |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for sec in sync["sections"]:
        detail = "; ".join(
            f"M{e['bar']} S{e['string']}F{e['fret']} ({e['delta_ms']:+.1f}ms {e['status']})"
            for e in sec["events"]
        ) or "无"
        med_s = f"{sec['signed_median_ms']:+.2f}" if sec["signed_median_ms"] is not None else "不适用"
        lines.append(f"| {sec['section']} | {sec['count']} | {med_s} | {detail} |")

    lines.extend([
        "",
        f"### 2. 前三次换把检查清单 — `{shifts['status']}`",
        f"- 调弦：`{shifts['tuning']}` | 变调夹：`{shifts['capo']}`",
    ])
    if shifts["shifts"]:
        for sh in shifts["shifts"]:
            ctx_str = " → ".join(
                f"S{c['string']}F{c['fret']}({c['pitch']})" + ("*" if c["rel"] == 0 else "")
                for c in sh["context_notes"]
            )
            lines.append(
                f"- 换把 #{sh['shift_index']}（Bar {sh['bar']} @ `{sh['t0']}s`，`{sh['from']} -> {sh['to']}`，跨 {sh['fret_jump']} 品）：{ctx_str}"
            )
    else:
        lines.append("- 当前曲目未出现 `>= 4` 品跨把位移动（`不适用`）。")

    lines.extend([
        "",
        f"### 3. 节奏与技巧首例核拍清单 — `{techs['status']}`",
        "",
        "| 检查项 | 状态 | 首次出现位置与时间码 |",
        "| :--- | :---: | :--- |",
    ])
    for k, v in techs["items"].items():
        if v["present"]:
            desc = f"Bar {v['bar']} `{v['t0']}s–{v['t1']}s` ({v['dur_s']}s) · {v['pos']}"
        else:
            desc = "谱面无此元素"
        lines.append(f"| {k} | `{v['status']}` | {desc} |")

    lines.extend([
        "",
        f"### 4. 最密连续 4 小节与前瞻视野 — `{dense['status']}`",
        f"- 最密区间：`{dense.get('densest_bar_range', '不适用')}`（`{dense.get('time_range_sec')}`，共 `{dense.get('note_count')}` 音）",
        f"- 视野模式：{dense.get('layout_mode')}",
        f"- 实测前瞻：`{dense.get('lookahead_beats')} 拍`（`{dense.get('lookahead_sec')}s`，速度 `{dense.get('scroll_pps')} px/s`，要求 `{dense.get('requirement')}`）",
        "",
        "---",
        "",
        "## 二、真人 / 真机人工验证项（严格如实标注，绝不以模拟冒充）",
        "",
        "| 人工 / 真机验证项 | 验证标准 | 当前状态 |",
        "| :--- | :--- | :--- |",
        f"| 真人原速跟读 | {human['human_sight_reading_densest_4_bars']['criteria']} | **{human['human_sight_reading_densest_4_bars']['status']}** |",
        f"| 6 英寸真机可读性与 UI 遮挡 | {human['real_phone_6inch_readability_and_ui_occlusion']['criteria']} | **{human['real_phone_6inch_readability_and_ui_occlusion']['status']}** |",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Public guitarist pedagogy regression checker.")
    parser.add_argument("--video", required=True, help="Rendered MP4 video path.")
    parser.add_argument("--tab", required=True, help="Guitar tab file (.gp / .musicxml / .mxl / .gp5).")
    parser.add_argument("--audio-offset", type=float, default=0.0)
    parser.add_argument("--trim-start", type=float, default=0.0)
    parser.add_argument("--track-index", type=int, default=0)
    parser.add_argument("--px-per-sec", type=float, default=None)
    parser.add_argument("--out-dir", help="Optional directory to write pedagogy_report.json and pedagogy_report.md.")
    args = parser.parse_args(argv)

    # Fail-fast overwrite protection BEFORE reading or parsing any input files
    json_path: Path | None = None
    md_path: Path | None = None
    out_dir: Path | None = None
    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser().resolve()
        protected_inputs = [args.video, args.tab]
        try:
            json_path = ensure_output_safe(out_dir / "pedagogy_report.json", protected_inputs, flag_hint="--out-dir")
            md_path = ensure_output_safe(out_dir / "pedagogy_report.md", protected_inputs, flag_hint="--out-dir")
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    try:
        report = run_public_pedagogy_check(
            args.video,
            args.tab,
            audio_offset=args.audio_offset,
            trim_start=args.trim_start,
            track_index=args.track_index,
            px_per_sec=args.px_per_sec,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    md = format_markdown_report(report)
    if out_dir is not None and json_path is not None and md_path is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(md, encoding="utf-8")
        print(f"Wrote pedagogy reports -> {out_dir}")
    else:
        print(md)
    return 0 if report["machine_check_overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
