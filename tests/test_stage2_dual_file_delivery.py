"""Stage 2 Delivery Tests: LLM one-time config, auto-sync, gsv ui/auto, madd9, Roman numerals, and Emotive Ballad visual parity."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import threading
import time
import urllib.request
import wave
import zipfile

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.alignment.auto_sync import (
    auto_align_audio_to_song,
    preflight_check_inputs,
)
from guitar_solo_visualizer.alignment.tempo import apply_sync_calibration_to_song
from guitar_solo_visualizer.analysis import format_tab_summary, load_analysis_for_song
from guitar_solo_visualizer.cli import main as cli_main
from guitar_solo_visualizer.config import RenderConfig
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.llm_analyzer import (
    LLMConfig,
    analyze_song_with_llm,
    clear_llm_config,
    mask_api_key,
    resolve_llm_config,
    save_llm_config,
    test_llm_connection as check_llm_connection,
)
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.renderer.fretboard_layer import (
    build_phrases_with_patterns,
    compute_fretboard_x_geometry,
    draw_fretboard,
)
from guitar_solo_visualizer.renderer.primitives import (
    FB_Y0,
    FB_Y1,
    MX_L,
    MX_R,
    ScaledDraw,
    make_glow_sprite,
)
from guitar_solo_visualizer.themes import get_theme
from guitar_solo_visualizer.theory.chords import (
    parse_chord_symbol,
    roman_numeral_for_chord,
)
from guitar_solo_visualizer.web_ui import create_ui_server

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_plucked_wav(path: Path, note_events: list[tuple[float, float, float]], total_dur: float, sr: int = 24000) -> Path:
    """Synthesize a crisp plucked-guitar WAV with exact onset times for deterministic auto-sync testing."""
    n_samples = int(round(total_dur * sr))
    buf = np.zeros(n_samples, dtype=np.float64)
    for t0, dur, freq in note_events:
        i0 = int(round(t0 * sr))
        n_len = int(round(dur * sr))
        if i0 >= n_samples or n_len <= 0:
            continue
        i1 = min(n_samples, i0 + n_len)
        t_arr = np.arange(i1 - i0, dtype=np.float64) / float(sr)
        # Sharp pick attack + harmonic decay
        env = np.minimum(1.0, t_arr / 0.004) * np.exp(-t_arr * 5.2)
        wave_n = (
            0.55 * np.sin(2.0 * math.pi * freq * t_arr)
            + 0.25 * np.sin(2.0 * math.pi * 2.0 * freq * t_arr)
            + 0.12 * np.sin(2.0 * math.pi * 3.0 * freq * t_arr)
        )
        # Tiny pick click burst for crystal-clear spectral flux onset
        click = np.exp(-t_arr * 160.0) * 0.35 * np.sin(2.0 * math.pi * 2100.0 * t_arr)
        buf[i0:i1] += (wave_n + click) * env

    peak = float(np.max(np.abs(buf)))
    if peak > 1e-6:
        buf = buf / peak * 0.85
    pcm16 = (np.clip(buf, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return path


def _make_original_musicxml(path: Path) -> Path:
    """Original 2-bar Emadd9 -> Amadd9 MusicXML @ 120 BPM (4.0s total) with a dyad and full bend."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Midnight Arpeggio</work-title></work>
  <part-list><score-part id="P1"><part-name>Electric Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths><mode>minor</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <sound tempo="120"/>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>5</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>8</fret></technical></notations></note>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>7</fret></technical></notations></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>7</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>A</root-step></root><kind>minor</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>5</fret></technical></notations></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>7</fret></technical></notations></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>5</fret><bend><bend-alter>2</bend-alter></bend></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    path.write_text(xml, encoding="utf-8")
    return path


def _start_mock_openai_server(replies: list[str]) -> tuple[ThreadingHTTPServer, str, list[dict]]:
    """Spin up an in-process local OpenAI-compatible mock server for deterministic tests."""
    calls: list[dict] = []
    idx_box = [0]

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            calls.append(json.loads(raw))
            i = min(idx_box[0], len(replies) - 1)
            idx_box[0] += 1
            content = replies[i]
            body = json.dumps({
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/v1", calls


# =============================================================================
# 1. Minor-add Chords (madd9 / madd11 / madd4 / madd2) & Roman Numerals
# =============================================================================


@pytest.mark.parametrize(
    "symbol,expected_root_pc,expected_b3_pc,expected_add_pc,expected_add_lbl",
    [
        ("Emadd9", 4, 7, 6, "9"),
        ("Amadd9", 9, 0, 11, "9"),
        ("Bmadd11", 11, 2, 4, "11"),
        ("F#madd9", 6, 9, 8, "9"),
        ("Dmadd11", 2, 5, 7, "11"),
        ("Cmadd2", 0, 3, 2, "2"),
        ("Gmadd4", 7, 10, 0, "4"),
    ],
)
def test_madd_chords_parse_as_minor_with_b3(symbol, expected_root_pc, expected_b3_pc, expected_add_pc, expected_add_lbl):
    parsed = parse_chord_symbol(symbol)
    assert parsed.mode == "min", f"{symbol} must be minor, got mode={parsed.mode}"
    assert parsed.root_pc == expected_root_pc
    assert parsed.tones.get(expected_b3_pc) == "b3", f"{symbol} missing minor 3rd b3: {parsed.tones}"
    assert (expected_root_pc + 4) % 12 not in parsed.tones, f"{symbol} must NOT contain major 3rd!"
    assert parsed.tones.get(expected_add_pc) == expected_add_lbl

    # Ensure major-7 / ma7 shortcuts remain unaffected
    assert parse_chord_symbol("Cmaj7").mode == "maj"
    assert parse_chord_symbol("Cma7").mode == "maj"
    assert parse_chord_symbol("Cmaj9").tones.get(4) == "3"


def test_roman_numeral_inference_and_zero_ai_card2_dedup(tmp_path: Path):
    # Major key G
    assert roman_numeral_for_chord("G", "G") == "I"
    assert roman_numeral_for_chord("Am7", "G") == "ii"
    assert roman_numeral_for_chord("Bm", "G") == "iii"
    assert roman_numeral_for_chord("Cadd9", "G") == "IV"
    assert roman_numeral_for_chord("D7", "G") == "V7"
    assert roman_numeral_for_chord("Emadd9", "G") == "vi"
    assert roman_numeral_for_chord("F#m7b5", "G") == "viiø7"
    # Minor key Em (minor tonic MUST be lowercase "i")
    assert roman_numeral_for_chord("Emadd9", "Em") == "i"
    assert roman_numeral_for_chord("Amadd9", "Em") == "iv"
    assert roman_numeral_for_chord("G", "Em") == "III"
    assert roman_numeral_for_chord("N.C.", "Em") == "N.C."

    xml_p = _make_original_musicxml(tmp_path / "orig.musicxml")
    song = parse_musicxml(xml_p)
    rep = load_analysis_for_song(song, None, language="en")
    assert rep.phrases[0].roman == "i"
    assert rep.phrases[1].roman == "iv"
    # Zero-AI Card 2 must NOT parrot Card 1's chord symbol
    assert rep.phrases[0].p_chord != rep.phrases[0].b_chord
    assert rep.phrases[1].p_chord == "Bend"

    # format_tab_summary groups simultaneous dyad in brackets
    summary = format_tab_summary(song)
    assert "[S1F8(C5)+S2F5(E4)]" in summary


# =============================================================================
# 2. One-Time LLM Config Persistence, Retry, and Graceful Fallback
# =============================================================================


def test_llm_config_persistence_permissions_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "private_llm.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    assert not resolve_llm_config().is_configured()
    saved = save_llm_config(preset="deepseek", api_key="sk-secret1234567890")
    assert saved.is_configured()
    assert cfg_file.is_file()
    mode = stat.S_IMODE(cfg_file.stat().st_mode)
    assert mode == 0o600, f"Expected 0600 permissions, got {oct(mode)}"
    assert mask_api_key("sk-secret1234567890") == "sk-s...7890"
    assert "secret123456" not in mask_api_key("sk-secret1234567890")

    # CLI show-llm & clear-llm
    assert cli_main(["config", "show-llm"]) == 0
    assert cli_main(["config", "clear-llm"]) == 0
    assert not cfg_file.exists()


def test_llm_analyzer_retry_and_graceful_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    xml_p = _make_original_musicxml(tmp_path / "orig.musicxml")
    song = parse_musicxml(xml_p)

    # First reply is garbage prose; second reply is valid JSON -> 1-shot retry succeeds!
    valid_reply = json.dumps({
        "title": "Midnight Arpeggio",
        "key": "Em",
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "backing_chord": "Emadd9", "played_chord": "Em9", "played_sub": "小调加九音分解", "tip_tag": "分解", "tip_text": "2弦5-8-7品勾勒Emadd9小调九音色彩。", "accent": "cyan"},
            {"bar_start": 2, "bar_end": 2, "backing_chord": "Amadd9", "played_chord": "Am9", "played_sub": "双音衔接全推", "tip_tag": "推弦", "tip_text": "1弦8品+2弦5品双音后，1弦5品全推至B4。", "accent": "gold"},
        ],
    }, ensure_ascii=False)
    srv, base_url, calls = _start_mock_openai_server(["Sorry, here is some plain prose with no JSON.", valid_reply])
    try:
        cfg = LLMConfig(base_url=base_url, model="mock-gpt", api_key="sk-test-key", source="file")
        ok, _ = check_llm_connection(LLMConfig(base_url=base_url, model="mock-gpt", api_key="sk-test-key"))
        assert ok is True
    finally:
        srv.shutdown()

    srv2, base_url2, calls2 = _start_mock_openai_server(["Not JSON at all", valid_reply])
    try:
        cfg2 = LLMConfig(base_url=base_url2, model="mock-gpt", api_key="sk-test-key", source="file")
        res = analyze_song_with_llm(song, language="zh", llm_cfg=cfg2, timeout=10.0)
        assert res.used_llm is True
        assert res.model_used == "mock-gpt"
        assert len(calls2) == 2
        assert res.analysis_json_text is not None
        assert "Emadd9" in res.analysis_json_text
    finally:
        srv2.shutdown()

    # Unconfigured LLM gracefully degrades to Zero-AI without crashing
    res_off = analyze_song_with_llm(song, language="zh", llm_cfg=LLMConfig())
    assert res_off.used_llm is False
    assert res_off.warning is not None
    assert len(res_off.report.phrases) >= 2


# =============================================================================
# 3. Auto-Sync Alignment, Low-Confidence Warning, bar_anchors & Preflight
# =============================================================================


def test_auto_sync_recovers_intro_offset_tail_trim_and_warns_on_mismatch(tmp_path: Path):
    xml_p = _make_original_musicxml(tmp_path / "sync_test.musicxml")
    song = parse_musicxml(xml_p)

    # Synthesize audio with exact 1.25s intro silence + exact tab note onsets + 2.5s trailing silence
    intro_sec = 1.25
    synth_events = []
    for n in song.notes:
        freq = 440.0 * (2.0 ** ((n.midi - 69) / 12.0))
        synth_events.append((n.t0 + intro_sec, max(0.18, n.t1 - n.t0), freq))
    wav_good = _make_plucked_wav(tmp_path / "good_sync.wav", synth_events, total_dur=intro_sec + song.clip_duration + 2.5)

    res = auto_align_audio_to_song(wav_good, song, language="zh")
    assert abs(res.audio_offset - intro_sec) <= 0.045, f"Expected offset ~1.25s, got {res.audio_offset}"
    assert res.confidence in ("high", "medium")
    assert abs(res.drift_ms) <= 60.0
    assert res.trim_end is not None and res.trim_end < (intro_sec + song.clip_duration + 2.0)

    # Low-confidence / severely mismatched duration audio (2.0s random white noise vs 4.0s song) -> MUST warn!
    rng = np.random.default_rng(42)
    noise = (rng.uniform(-0.2, 0.2, 24000 * 2) * 32767.0).astype(np.int16)
    wav_bad = tmp_path / "mismatch_noise.wav"
    with wave.open(str(wav_bad), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(noise.tobytes())
    res_bad = auto_align_audio_to_song(wav_bad, song, language="zh")
    assert res_bad.confidence == "low"
    assert len(res_bad.warnings) >= 1

    # bar_anchors + tempo_scale exact calibration
    cal = apply_sync_calibration_to_song(song, bar_anchors={1: 1.25, 2: 3.45}, tempo_scale=1.0)
    assert cal.bars[0].t0 == pytest.approx(1.25)
    assert cal.bars[1].t0 == pytest.approx(3.45)

    cal_fast = apply_sync_calibration_to_song(song, tempo_scale=2.0)
    assert cal_fast.bars[1].t0 == pytest.approx(1.0)

    # Preflight fails cleanly on missing input file
    with pytest.raises(FileNotFoundError, match="Video file not found"):
        preflight_check_inputs(video=tmp_path / "does_not_exist.mp4", tab=xml_p)


# =============================================================================
# 4. Emotive Ballad Visual Alignment (original_orb, string_label_mode, trailing dot)
# =============================================================================


def test_visual_alignment_original_orb_string_labels_and_trailing_period():
    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(90, theme[k], 1.0) for k in ("cyan", "gold", "magenta", "tap", "amber")}

    # Trailing English period stays in the Latin run (not elevated into a CJK middle dot!)
    img_txt = Image.new("RGBA", (600, 100), (0, 0, 0, 255))
    sd = ScaledDraw(img_txt, scale=1.0, font_set=fonts["__font_set__"])
    split = sd._split_mixed_runs("Two-handed taps span frets 8 to 15 on S2-S1.", fonts["tip_text"])
    if split is not None:
        runs, _ = split
        assert len(runs) == 1 and runs[0][0].endswith(".") and runs[0][4] is True

    # original_orb vs in_fret_badge bend style at S1F17 full bend (target fret 19)
    n_bend = {
        "idx": 0, "bar": 1, "t0": 0.0, "t1": 2.0, "string": 1, "fret": 17,
        "midi": 81, "pitch_name": "A5", "role": "color", "techs": ["bend"],
        "bend_val": 100, "bend_type": "bend", "tap": False, "dead": False,
    }
    data = {
        "use_flats": False,
        "tuning_by_str": {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64},
        "tuning_events": [],
        "notes": [n_bend],
    }
    phrases = build_phrases_with_patterns(
        [{"t0": 0.0, "t1": 2.0, "backing": "Am7", "b_root": "A", "b_mode": "min", "deg_sub": "ii", "accent_k": "gold", "target_fret": 17.0}],
        [n_bend], use_1=False, use_flats=False,
    )

    def _render_fb(bend_style: str, str_mode: str) -> np.ndarray:
        img = Image.new("RGBA", (1080, 1920), (14, 12, 10, 255))
        cf = np.zeros((1920, 1080, 3), dtype=np.float32)
        draw_fretboard(
            img, cf, None, glows, fonts, theme, 1.0, 0.5, 0.4,
            data, phrases, 0, phrases[0], n_bend, 1.0, 17.0, 10.0, 14.0, 20.0,
            show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
            bend_style=bend_style, string_label_mode=str_mode,
        )
        return np.asarray(img.convert("RGB"), dtype=np.int16)

    arr_badge = _render_fb("in_fret_badge", "octave")
    arr_orig = _render_fb("original_orb", "note")

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
    geom = compute_fretboard_x_geometry(fb_x0, fb_x1, 17.0, 10.0)
    cx19 = int(round(geom["frets_x0"] + (19.0 - 0.5 - geom["f_start"]) * geom["px_per_fret"]))
    cy1 = int(round(fb_y0 + 28.0))
    # original_orb draws a golden orb at Fret 19 while in_fret_badge does NOT
    diff_f19 = float(np.abs(arr_orig[cy1 - 18 : cy1 + 19, cx19 - 18 : cx19 + 19] - arr_badge[cy1 - 18 : cy1 + 19, cx19 - 18 : cx19 + 19]).mean())
    assert diff_f19 > 25.0, f"Expected original_orb to render target orb at Fret 19 (diff={diff_f19:.2f})"


# =============================================================================
# 5. End-to-End Local Web UI (`gsv ui`) & One-Shot CLI (`gsv auto`)
# =============================================================================


def _encode_multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> tuple[str, bytes]:
    boundary = "----GsvTestBoundary7MA4YWxkTrZu0gW"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
    for k, (fname, data) in files.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def test_web_ui_end_to_end_dual_file_upload_llm_preview_and_render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_file = tmp_path / "ui_llm.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    xml_p = _make_original_musicxml(tmp_path / "midnight.musicxml")
    song = parse_musicxml(xml_p)
    synth_events = [(n.t0 + 0.5, max(0.18, n.t1 - n.t0), 440.0 * (2.0 ** ((n.midi - 69) / 12.0))) for n in song.notes]
    wav_p = _make_plucked_wav(tmp_path / "midnight.wav", synth_events, total_dur=2.6)
    vid_p = tmp_path / "midnight.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-threads", "2",
            "-f", "lavfi", "-i", "color=c=#1e2b3c:s=640x360:r=15:d=2.6",
            "-i", str(wav_p),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
            str(vid_p),
        ],
        check=True,
    )

    llm_reply = json.dumps({
        "title": "Midnight Arpeggio",
        "key": "Em",
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "backing_chord": "Emadd9", "played_chord": "Em9", "played_sub": "小调加九音分解", "tip_tag": "分解", "tip_text": "2弦分解Emadd9小调色彩。", "accent": "cyan"},
            {"bar_start": 2, "bar_end": 2, "backing_chord": "Amadd9", "played_chord": "Am9", "played_sub": "双音接全推", "tip_tag": "推弦", "tip_text": "双音过渡后1弦5品全推至B4。", "accent": "gold"},
        ],
    }, ensure_ascii=False)
    mock_llm, mock_url, _ = _start_mock_openai_server(["OK", llm_reply])
    ui_srv = create_ui_server("127.0.0.1", 0, jobs_dir=tmp_path / "ui_jobs")
    ui_port = ui_srv.server_address[1]
    ui_base = f"http://127.0.0.1:{ui_port}"
    threading.Thread(target=ui_srv.serve_forever, daemon=True).start()

    try:
        # 1. Serve HTML homepage
        with urllib.request.urlopen(f"{ui_base}/", timeout=5) as r:
            html = r.read().decode("utf-8")
            assert "guitar-solo-visualizer" in html

        # 2. Save LLM config via UI API & verify masked response + connectivity test
        req_save = urllib.request.Request(
            f"{ui_base}/api/llm-config",
            data=json.dumps({"preset": "custom", "base_url": mock_url, "model": "mock-llm", "api_key": "sk-ui-test-9999"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_save, timeout=5) as r:
            saved_resp = json.loads(r.read().decode("utf-8"))
            assert saved_resp["configured"] is True
            assert "9999" in saved_resp["api_key_masked"] and "ui-test" not in saved_resp["api_key_masked"]

        req_test = urllib.request.Request(f"{ui_base}/api/llm-test", data=b"", method="POST")
        with urllib.request.urlopen(req_test, timeout=5) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True

        # 3. Upload dual files to /api/preview -> returns 3 preview URLs + sync report
        ctype, body = _encode_multipart(
            {"theme": "dark_souls", "resolution": "720p", "fps": "15", "language": "zh", "trim_end": "1.2"},
            {"video": ("midnight.mp4", vid_p.read_bytes()), "tab": ("midnight.musicxml", xml_p.read_bytes())},
        )
        req_prev = urllib.request.Request(f"{ui_base}/api/preview", data=body, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req_prev, timeout=30) as r:
            prev_resp = json.loads(r.read().decode("utf-8"))
        assert prev_resp["status"] == "preview_ready"
        assert len(prev_resp["previews"]) == 3
        assert prev_resp["song_meta"]["title"] == "Midnight Arpeggio"
        # Fetch first preview PNG
        with urllib.request.urlopen(f"{ui_base}{prev_resp['previews'][0]}", timeout=5) as r:
            png_bytes = r.read()
            assert png_bytes.startswith(b"\x89PNG")

        # 4. Trigger async /api/render reusing job_id -> poll until done -> verify MP4 downloadable
        ctype2, body2 = _encode_multipart(
            {
                "job_id": prev_resp["job_id"],
                "theme": "dark_souls",
                "resolution": "720p",
                "fps": "15",
                "language": "zh",
                "use_llm": "1",
                "trim_end": "1.0",
            },
            {},
        )
        req_ren = urllib.request.Request(f"{ui_base}/api/render", data=body2, headers={"Content-Type": ctype2}, method="POST")
        with urllib.request.urlopen(req_ren, timeout=15) as r:
            assert r.status == 202

        deadline = time.time() + 45.0
        final_job = None
        while time.time() < deadline:
            with urllib.request.urlopen(f"{ui_base}/api/jobs/{prev_resp['job_id']}", timeout=5) as r:
                cur = json.loads(r.read().decode("utf-8"))
            if cur["status"] in ("done", "error"):
                final_job = cur
                break
            time.sleep(0.4)
        assert final_job is not None and final_job["status"] == "done", f"UI render failed: {final_job}"
        assert final_job["used_llm"] is True
        assert final_job["output_url"] is not None
        with urllib.request.urlopen(f"{ui_base}{final_job['output_url']}", timeout=10) as r:
            mp4_bytes = r.read()
            assert len(mp4_bytes) > 10_000 and b"ftyp" in mp4_bytes[:64]

        # 5. CLI `gsv auto --no-llm` smoke test
        cli_out = tmp_path / "cli_auto_out.mp4"
        rc = cli_main([
            "auto",
            "--video", str(vid_p),
            "--tab", str(xml_p),
            "--no-llm",
            "--resolution", "720p",
            "--fps", "15",
            "--workers", "1",
            "--trim-end", "1.0",
            "-o", str(cli_out),
        ])
        assert rc == 0
        assert cli_out.is_file() and cli_out.stat().st_size > 10_000
    finally:
        ui_srv.shutdown()
        mock_llm.shutdown()
