"""Unit tests for the public guitarist pedagogy regression checker."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from guitar_solo_visualizer.parsers import parse_tab

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "examples" / "minimal_demo"
SCRIPT_PATH = REPO_ROOT / "scripts" / "public_pedagogy_check.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("public_pedagogy_check", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_public_pedagogy_metric_helpers_and_honest_unverified_markers():
    mod = _load_checker()
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    data = song.to_dict()

    # 1) Tri-section selection covers all 3 thirds of minimal_demo
    sections = mod.select_trisection_pluck_events(data["notes"], song.clip_duration, per_section=5)
    assert len(sections) == 3
    assert all(len(s) >= 2 for s in sections)

    # 2) Position shift checklist reports tuning, capo='不适用', and >=1 fret shift
    shifts = mod.extract_first_position_shifts(data["notes"], data["tuning_strings"])
    assert shifts["capo"] == "不适用"
    assert shifts["tuning"] == "E A D G B E"
    assert shifts["shift_count"] >= 1

    # 3) First-occurrence rhythm/technique checklist marks absent items strictly as '不适用'
    techs = mod.check_first_rhythm_and_techniques(data["notes"], song.clip_duration)
    assert techs["status"] == "PASS"
    assert techs["items"]["推弦 (Bend)"]["status"] == "PASS"
    assert techs["items"]["点弦 (Tap)"]["status"] == "PASS"
    assert techs["items"]["三连音 (Triplet)"]["status"] == "不适用"

    # 4) Densest 4 bars & lookahead >= 1 beat
    dense = mod.evaluate_densest_four_bars_and_lookahead(data["bars"], data["notes"], float(data["bpm"]))
    assert dense["status"] == "PASS"
    assert dense["lookahead_beats"] >= 1.0

    # 5) Markdown report ALWAYS marks human reading & 6-inch real phone as honest '未验证'
    fake_report = {
        "machine_check_overall": "PASS",
        "environment": {
            "platform": "test", "machine": "arm64", "python": "3.12", "ffmpeg": "7.1",
            "video_path": "demo.mp4", "tab_path": "demo.gp", "resolution": "1080x1920",
            "fps": 30.0, "duration_sec": 6.0, "bpm": 160.0, "key": "G",
            "tuning": "E A D G B E", "bar_range": "Bar 1–4", "total_notes": 21,
            "failed_timestamps": [],
        },
        "machine_checks": {
            "trisection_av_sync": {
                "status": "PASS", "tolerance_ms": 40.0, "frame_ms": 33.33,
                "head_vs_tail_signed_median_drift_ms": 0.0, "drift_pass": True,
                "sections": [
                    {"section": "首段 (0-33%)", "count": 1, "signed_median_ms": 0.0, "events": []},
                    {"section": "中段 (33-67%)", "count": 1, "signed_median_ms": 0.0, "events": []},
                    {"section": "尾段 (67-100%)", "count": 1, "signed_median_ms": 0.0, "events": []},
                ],
                "failed_timestamps": [],
            },
            "first_three_position_shifts": shifts,
            "first_rhythm_and_techniques": techs,
            "densest_four_bars_lookahead": dense,
        },
        "human_and_real_device_checks": {
            "human_sight_reading_densest_4_bars": {"criteria": "c1", "status": mod.HUMAN_READING_STATUS},
            "real_phone_6inch_readability_and_ui_occlusion": {"criteria": "c2", "status": mod.REAL_PHONE_STATUS},
        },
    }
    md = mod.format_markdown_report(fake_report)
    assert mod.HUMAN_READING_STATUS in md
    assert mod.REAL_PHONE_STATUS in md


def test_public_pedagogy_report_overwrite_protection_same_symlink_hardlink(tmp_path: Path, monkeypatch):
    """public_pedagogy_check.py must block overwriting input video/tab via same path, symlink, or hardlink."""
    import os
    import shutil

    mod = _load_checker()
    # Stub heavy check to return a minimal valid report dict so we test CLI report-write guard directly
    fake_rep = {
        "machine_check_overall": "PASS",
        "environment": {
            "platform": "t", "machine": "arm64", "python": "3.12", "ffmpeg": "7.1",
            "video_path": "v.mp4", "tab_path": "t.gp", "resolution": "720x1280",
            "fps": 30.0, "duration_sec": 1.0, "bpm": 120.0, "key": "G",
            "tuning": "E A D G B E", "bar_range": "Bar 1–1", "total_notes": 1,
            "failed_timestamps": [],
        },
        "machine_checks": {
            "trisection_av_sync": {"status": "PASS", "tolerance_ms": 40.0, "frame_ms": 33.3, "head_vs_tail_signed_median_drift_ms": 0.0, "drift_pass": True, "sections": [], "failed_timestamps": []},
            "first_three_position_shifts": {"status": "PASS", "tuning": "E A D G B E", "capo": "不适用", "shift_count": 0, "shifts": []},
            "first_rhythm_and_techniques": {"status": "PASS", "items": {}},
            "densest_four_bars_lookahead": {"status": "PASS", "densest_bar_range": "Bar 1–1", "time_range_sec": [0.0, 1.0], "note_count": 1, "layout_mode": "scroll", "scroll_pps": 360.0, "lookahead_sec": 1.0, "lookahead_beats": 2.0, "requirement": ">= 1.0 beat"},
        },
        "human_and_real_device_checks": {
            "human_sight_reading_densest_4_bars": {"criteria": "c1", "status": mod.HUMAN_READING_STATUS},
            "real_phone_6inch_readability_and_ui_occlusion": {"criteria": "c2", "status": mod.REAL_PHONE_STATUS},
        },
    }
    monkeypatch.setattr(mod, "run_public_pedagogy_check", lambda *a, **kw: fake_rep)

    # 1) Same path collision (input video literally named pedagogy_report.json inside out_dir)
    d_same = tmp_path / "same"
    d_same.mkdir()
    vid_same = d_same / "pedagogy_report.json"
    vid_same.write_bytes(b"ORIGINAL_VIDEO_BYTES")
    tab_copy = tmp_path / "tab.gp"
    shutil.copy2(DEMO_DIR / "demo_solo.gp", tab_copy)
    rc_same = mod.main(["--video", str(vid_same), "--tab", str(tab_copy), "--out-dir", str(d_same)])
    assert rc_same == 1
    assert vid_same.read_bytes() == b"ORIGINAL_VIDEO_BYTES"

    # 2) Symlink collision (pedagogy_report.md -> input tab)
    d_sym = tmp_path / "sym"
    d_sym.mkdir()
    orig_tab_bytes = tab_copy.read_bytes()
    (d_sym / "pedagogy_report.md").symlink_to(tab_copy)
    rc_sym = mod.main(["--video", str(vid_same), "--tab", str(tab_copy), "--out-dir", str(d_sym)])
    assert rc_sym == 1
    assert tab_copy.read_bytes() == orig_tab_bytes

    # 3) Hardlink collision (pedagogy_report.json hardlinked to input tab)
    d_hl = tmp_path / "hl"
    d_hl.mkdir()
    os.link(tab_copy, d_hl / "pedagogy_report.json")
    rc_hl = mod.main(["--video", str(vid_same), "--tab", str(tab_copy), "--out-dir", str(d_hl)])
    assert rc_hl == 1
    assert tab_copy.read_bytes() == orig_tab_bytes

    # 4) Fail-fast BEFORE parse_tab: even with an unparseable non-tab file colliding on report path,
    #    ensure_output_safe rejects it first without touching the file or throwing a parser error!
    mod_real = _load_checker()  # un-monkeypatched real module
    d_ff = tmp_path / "fail_fast"
    d_ff.mkdir()
    bad_tab = d_ff / "pedagogy_report.md"
    bad_tab.write_bytes(b"NOT_A_TAB_BUT_PROTECTED")
    rc_ff = mod_real.main(["--video", str(vid_same), "--tab", str(bad_tab), "--out-dir", str(d_ff)])
    assert rc_ff == 1
    assert bad_tab.read_bytes() == b"NOT_A_TAB_BUT_PROTECTED"


def test_public_pedagogy_unsupported_extension_exits_cleanly_without_traceback(tmp_path: Path):
    """Unsupported tab extension must print a concise one-line error with supported formats and exit 1 without traceback."""
    import subprocess
    import sys

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a guitar tab", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--video", str(DEMO_DIR / "demo_video.mp4"), "--tab", str(bad_ext)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "Unsupported tab extension" in proc.stderr and "Supported formats" in proc.stderr
    assert "Traceback" not in proc.stderr



