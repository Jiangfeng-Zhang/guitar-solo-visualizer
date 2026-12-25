"""Public regression tests reproducing and verifying all 6 architectural root-cause fixes."""

from __future__ import annotations

import json
import math
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.analysis import format_tab_summary
from guitar_solo_visualizer.config import RenderConfig
from guitar_solo_visualizer.fonts import _search_ofl_file, load_font_bundle
from guitar_solo_visualizer.parsers.gp8 import parse_gp8
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
from guitar_solo_visualizer.renderer.engine import render_video
from guitar_solo_visualizer.renderer.fretboard_layer import (
    build_phrases_with_patterns,
    compute_fretboard_x_geometry,
    draw_fretboard,
)
from guitar_solo_visualizer.renderer.primitives import (
    CAM_X0,
    CAM_X1,
    CAM_Y0,
    CAM_Y1,
    FB_Y0,
    FB_Y1,
    MX_L,
    MX_R,
    build_ashen_fretboard_texture,
    build_background,
    make_glow_sprite,
)
from guitar_solo_visualizer.renderer.tab_layer import (
    _active_time_signature,
    _bar_beat_line_fracs,
    _beat_group_index,
)
from guitar_solo_visualizer.themes import get_theme
from guitar_solo_visualizer.theory.chords import (
    DEFAULT_TUNING_BY_STR,
    get_position_chord_tones,
    parse_chord_symbol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "examples" / "minimal_demo"


def _synth_video_and_wav(
    tmp_path: Path,
    tag: str,
    *,
    fps: int,
    n_frames: int,
    width: int = 160,
    height: int = 96,
) -> tuple[Path, Path]:
    """Create a synthetic MP4 (frames 0..N-2 CYAN, final frame N-1 BLUE) + exact-length 48kHz stereo WAV."""
    vid = tmp_path / f"{tag}_v.mp4"
    wav = tmp_path / f"{tag}_a.wav"
    f_cyan = np.zeros((height, width, 3), dtype=np.uint8)
    f_cyan[:, :, 1] = 255
    f_cyan[:, :, 2] = 255
    f_blue = np.zeros((height, width, 3), dtype=np.uint8)
    f_blue[:, :, 2] = 255
    raw = (f_cyan.tobytes() * max(0, n_frames - 1)) + f_blue.tobytes()
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-threads", "2",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            str(vid),
        ],
        input=raw,
        check=True,
    )
    dur_exact = n_frames / float(fps)
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-threads", "2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
            "-t", f"{dur_exact:.9f}",
            "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2",
            str(wav),
        ],
        check=True,
    )
    return vid, wav


def _ffprobe_streams(mp4_path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-show_entries", "stream=codec_type,nb_read_frames,duration,r_frame_rate:format=duration",
            "-of", "json",
            str(mp4_path),
        ],
        stderr=subprocess.PIPE,
    ).decode("utf-8")
    return json.loads(raw)


def _decode_last_frame_rgb(mp4_path: Path) -> np.ndarray:
    info = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(mp4_path)],
            stderr=subprocess.PIPE,
        ).decode("utf-8")
    )
    w = int(info["streams"][0]["width"])
    h = int(info["streams"][0]["height"])
    frame_bytes = w * h * 3
    raw = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-threads", "2",
            "-i", str(mp4_path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ],
        stderr=subprocess.PIPE,
    )
    assert len(raw) >= frame_bytes and len(raw) % frame_bytes == 0
    return np.frombuffer(raw[-frame_bytes:], dtype=np.uint8).reshape((h, w, 3))


# ---------------------------------------------------------------------------
# 1. Exact Frame Count & Rational Timebase Muxing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "fps,n_frames",
    [
        (12, 30),
        (24, 31),
        (30, 33),
        (60, 32),
        (60, 62),
        (60, 77),
    ],
)
def test_exact_rational_frame_count_muxing_multi_fps(tmp_path: Path, fps: int, n_frames: int):
    """Exact rational Fraction(total_frames, fps) muxing never drops the trailing frame across 12/24/30/60fps."""
    vid, wav = _synth_video_and_wav(tmp_path, f"f{fps}_{n_frames}", fps=fps, n_frames=n_frames)
    out_mp4 = tmp_path / f"out_{fps}_{n_frames}.mp4"
    cfg = RenderConfig(
        video=str(vid),
        audio=str(wav),
        tab=str(DEMO_DIR / "demo_solo.gp"),
        output=str(out_mp4),
        theme="minimal_light",
        resolution="720p",
        fps=fps,
        cam_fps=fps,
        crf=23,
        preset="ultrafast",
        workers=1,
        float_3d=False,
        intro_3d=False,
        outro_3d=False,
        live_badge="DEMO",
    )
    render_video(cfg, verbose=False)

    info = _ffprobe_streams(out_mp4)
    v_s = next(s for s in info["streams"] if s["codec_type"] == "video")
    a_s = next(s for s in info["streams"] if s["codec_type"] == "audio")
    nb_read = int(v_s["nb_read_frames"])
    assert nb_read == n_frames, f"fps={fps} expected {n_frames} frames, got {nb_read}"

    expected_dur = n_frames / float(fps)
    v_dur = float(v_s["duration"])
    a_dur = float(a_s["duration"])
    assert abs(v_dur - expected_dur) < 0.002, f"Video duration {v_dur:.6f} != {expected_dur:.6f}"
    # AAC encoder frame quantum is 1024/48000 ≈ 21.3ms
    assert abs(a_dur - expected_dur) < 0.045, f"Audio duration {a_dur:.6f} drifted from {expected_dur:.6f}"

    # Final decoded frame camera center must show BLUE (final source frame N-1), NOT CYAN (N-2)!
    last_rgb = _decode_last_frame_rgb(out_mp4)
    s720 = 720.0 / 1080.0
    cy = int(round(0.5 * (CAM_Y0 + CAM_Y1) * s720))
    cx = int(round(0.5 * (CAM_X0 + CAM_X1) * s720))
    patch = last_rgb[cy - 12 : cy + 12, cx - 12 : cx + 12]
    r_m, g_m, b_m = float(patch[:, :, 0].mean()), float(patch[:, :, 1].mean()), float(patch[:, :, 2].mean())
    assert b_m > 160.0 and g_m < 75.0 and r_m < 75.0, (
        f"fps={fps} n={n_frames}: final frame expected BLUE camera, got RGB=({r_m:.1f},{g_m:.1f},{b_m:.1f})"
    )


def test_exact_rational_muxing_positive_offset_and_trim_start_past_eof(tmp_path: Path):
    """Positive video_offset past EOF and trim_start past audio EOF both render exact frame count and hold BLUE last frame."""
    vid, wav = _synth_video_and_wav(tmp_path, "eof60", fps=60, n_frames=32)

    # Case A: positive video_offset past video EOF -> holds BLUE final frame for all 32 frames
    out_off = tmp_path / "out_pos_offset.mp4"
    render_video(
        RenderConfig(
            video=str(vid),
            audio=str(wav),
            tab=str(DEMO_DIR / "demo_solo.gp"),
            output=str(out_off),
            theme="minimal_light",
            resolution="720p",
            fps=60,
            cam_fps=60,
            video_offset=5.0,
            crf=23,
            preset="ultrafast",
            workers=1,
            float_3d=False,
            intro_3d=False,
            outro_3d=False,
            live_badge="DEMO",
        ),
        verbose=False,
    )
    info_off = _ffprobe_streams(out_off)
    v_off = next(s for s in info_off["streams"] if s["codec_type"] == "video")
    assert int(v_off["nb_read_frames"]) == 32
    last_off = _decode_last_frame_rgb(out_off)
    s720 = 720.0 / 1080.0
    cy, cx = int(round(0.5 * (CAM_Y0 + CAM_Y1) * s720)), int(round(0.5 * (CAM_X0 + CAM_X1) * s720))
    p_off = last_off[cy - 12 : cy + 12, cx - 12 : cx + 12]
    assert float(p_off[:, :, 2].mean()) > 160.0 and float(p_off[:, :, 1].mean()) < 75.0

    # Case B: trim_start past audio/video EOF with explicit trim_end giving exact 32/60s clip
    out_trim = tmp_path / "out_trim_past_eof.mp4"
    render_video(
        RenderConfig(
            video=str(vid),
            audio=str(wav),
            tab=str(DEMO_DIR / "demo_solo.gp"),
            output=str(out_trim),
            theme="minimal_light",
            resolution="720p",
            fps=60,
            cam_fps=60,
            trim_start=5.0,
            trim_end=5.0 + (32.0 / 60.0),
            crf=23,
            preset="ultrafast",
            workers=1,
            float_3d=False,
            intro_3d=False,
            outro_3d=False,
            live_badge="DEMO",
        ),
        verbose=False,
    )
    info_tr = _ffprobe_streams(out_trim)
    v_tr = next(s for s in info_tr["streams"] if s["codec_type"] == "video")
    assert int(v_tr["nb_read_frames"]) == 32
    last_tr = _decode_last_frame_rgb(out_trim)
    p_tr = last_tr[cy - 12 : cy + 12, cx - 12 : cx + 12]
    assert float(p_tr[:, :, 2].mean()) > 160.0 and float(p_tr[:, :, 1].mean()) < 75.0


# ---------------------------------------------------------------------------
# 2. MusicXML Multi-Pair Compound <time> Signatures
# ---------------------------------------------------------------------------
def _make_time_sig_xml(time_inner: str, bar1_dur_divs: int, divisions: int = 2) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>{divisions}</divisions>
        <time>{time_inner}</time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>{bar1_dur_divs}</duration>
        <notations><technical><string>1</string><fret>0</fret></technical></notations>
      </note>
    </measure>
    <measure number="2">
      <attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>{divisions * 4}</duration>
        <notations><technical><string>1</string><fret>5</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""


def test_musicxml_compound_multi_pair_time_signatures_end_to_end(tmp_path: Path):
    """Multi-pair <time> elements (3/4+2/4, 2/4+3/8, 3/8+2/4+3/8) compute exact bar lengths, timestamps, summary, and TAB beat grids."""
    # 1) 3/4 + 2/4 vs 3+2/4 (both 5.0q = 2.500s @ 120 BPM)
    p_34_24 = tmp_path / "m_34_24.musicxml"
    p_34_24.write_text(
        _make_time_sig_xml("<beats>3</beats><beat-type>4</beat-type><beats>2</beats><beat-type>4</beat-type>", 10),
        encoding="utf-8",
    )
    p_3p2_4 = tmp_path / "m_3p2_4.musicxml"
    p_3p2_4.write_text(_make_time_sig_xml("<beats>3+2</beats><beat-type>4</beat-type>", 10), encoding="utf-8")

    s_a = parse_musicxml(p_34_24)
    s_b = parse_musicxml(p_3p2_4)
    assert s_a.bars[0].time_sig == "3/4+2/4"
    assert abs((s_a.bars[0].q1 - s_a.bars[0].q0) - 5.0) < 1e-9
    assert abs(s_a.bars[1].t0 - s_b.bars[1].t0) < 1e-9
    assert abs(s_a.notes[1].t0 - 2.5) < 1e-9
    assert "(3/4+2/4," in format_tab_summary(s_a)
    assert _bar_beat_line_fracs(s_a.bars[0].to_dict()) == pytest.approx(_bar_beat_line_fracs(s_b.bars[0].to_dict()))
    assert _active_time_signature([b.to_dict() for b in s_a.bars], 0.1) == ("5", "4")

    # 2) 2/4 + 3/8 vs 7/8 (both 3.5q = 1.750s @ 120 BPM)
    p_24_38 = tmp_path / "m_24_38.musicxml"
    p_24_38.write_text(
        _make_time_sig_xml("<beats>2</beats><beat-type>4</beat-type><beats>3</beats><beat-type>8</beat-type>", 7),
        encoding="utf-8",
    )
    p_78 = tmp_path / "m_78.musicxml"
    p_78.write_text(_make_time_sig_xml("<beats>7</beats><beat-type>8</beat-type>", 7), encoding="utf-8")

    s_c = parse_musicxml(p_24_38)
    s_d = parse_musicxml(p_78)
    assert s_c.bars[0].time_sig == "2/4+3/8"
    assert abs((s_c.bars[0].q1 - s_c.bars[0].q0) - 3.5) < 1e-9
    assert abs(s_c.bars[1].t0 - s_d.bars[1].t0) < 1e-9
    assert abs(s_c.notes[1].t0 - 1.75) < 1e-9
    assert "(2/4+3/8," in format_tab_summary(s_c)
    assert _bar_beat_line_fracs(s_c.bars[0].to_dict()) == pytest.approx([2.0 / 3.5])
    assert _active_time_signature([b.to_dict() for b in s_c.bars], 0.1) == ("7", "8")
    b0_dict = s_c.bars[0].to_dict()
    assert _beat_group_index({"q0": 0.5, "pos_in_bar": 0.5 / 3.5}, b0_dict) == 0
    assert _beat_group_index({"q0": 2.5, "pos_in_bar": 2.5 / 3.5}, b0_dict) == 1

    # 3) 3/8 + 2/4 + 3/8 (1.5 + 2.0 + 1.5 = 5.0q = 2.500s @ 120 BPM)
    p_3way = tmp_path / "m_38_24_38.musicxml"
    p_3way.write_text(
        _make_time_sig_xml(
            "<beats>3</beats><beat-type>8</beat-type>"
            "<beats>2</beats><beat-type>4</beat-type>"
            "<beats>3</beats><beat-type>8</beat-type>",
            10,
        ),
        encoding="utf-8",
    )
    s_e = parse_musicxml(p_3way)
    assert s_e.bars[0].time_sig == "3/8+2/4+3/8"
    assert abs((s_e.bars[0].q1 - s_e.bars[0].q0) - 5.0) < 1e-9
    assert abs(s_e.bars[1].t0 - 2.5) < 1e-9
    assert abs(s_e.notes[1].t0 - 2.5) < 1e-9
    assert "(3/8+2/4+3/8," in format_tab_summary(s_e)
    assert _bar_beat_line_fracs(s_e.bars[0].to_dict()) == pytest.approx([1.5 / 5.0, 3.5 / 5.0])
    be_dict = s_e.bars[0].to_dict()
    assert _beat_group_index({"q0": 0.5, "pos_in_bar": 0.1}, be_dict) == 0
    assert _beat_group_index({"q0": 2.0, "pos_in_bar": 0.4}, be_dict) == 1
    assert _beat_group_index({"q0": 4.0, "pos_in_bar": 0.8}, be_dict) == 2


# ---------------------------------------------------------------------------
# 3. Slot-Based Chord Model & MusicXML <degree> Semantics
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "root_step,root_alter,kind_val,degrees,expected_sym,expected_pcs",
    [
        # Power chords + add (MUST NOT add major 3rd!)
        ("C", 0, "power", [(9, 0, "add")], "C5add9", {0, 2, 7}),
        ("F", 0, "power", [(9, 0, "add")], "F5add9", {5, 7, 0}),
        ("C", 0, "power", [(4, 0, "add")], "C5add4", {0, 5, 7}),
        ("F", 0, "power", [(4, 0, "add")], "F5add4", {5, 10, 0}),
        # Sus + add (MUST NOT add major 3rd!)
        ("C", 0, "suspended-fourth", [(9, 0, "add")], "Csus4add9", {0, 2, 5, 7}),
        # Minor-ninth / minor-11th + subtract 9 (MUST PRESERVE minor 3rd!)
        ("C", 0, "minor-ninth", [(9, 0, "subtract")], "Cm9no9", {0, 3, 7, 10}),
        ("F", 0, "minor-ninth", [(9, 0, "subtract")], "Fm9no9", {5, 8, 0, 3}),
        ("D", 0, "minor-11th", [(9, 0, "subtract")], "Dm11no9", {2, 5, 7, 9, 0}),
        # Minor-7th + subtract 5
        ("B", 0, "minor-seventh", [(5, 0, "subtract")], "Bm7no5", {11, 2, 9}),
        # Altered 5ths & dual altered 9ths
        ("C", 0, "major", [(5, -1, "alter")], "C(b5)", {0, 4, 6}),
        ("D", 0, "major", [(5, -1, "alter")], "D(b5)", {2, 6, 8}),
        ("C", 0, "dominant", [(5, -1, "alter")], "C7b5", {0, 4, 6, 10}),
        ("F", 0, "dominant", [(5, 1, "alter")], "F7#5", {5, 9, 1, 3}),
        ("C", 0, "dominant", [(9, -1, "alter"), (9, 1, "alter")], "C7b9#9", {0, 4, 7, 10, 1, 3}),
        # Explicit No-Chord
        ("", 0, "none", [], "N.C.", set()),
    ],
)
def test_slot_based_chord_model_and_musicxml_degrees_end_to_end(
    tmp_path: Path,
    root_step: str,
    root_alter: int,
    kind_val: str,
    degrees: list[tuple[int, int, str]],
    expected_sym: str,
    expected_pcs: set[int],
):
    """End-to-end verification from MusicXML <harmony> -> chord slots -> fretboard tones -> Card 3."""
    root_xml = ""
    if root_step:
        alt_xml = f"<root-alter>{root_alter}</root-alter>" if root_alter else ""
        root_xml = f"<root><root-step>{root_step}</root-step>{alt_xml}</root>"
    deg_xml = "".join(
        f"<degree><degree-value>{dv}</degree-value><degree-alter>{da}</degree-alter><degree-type>{dt}</degree-type></degree>"
        for dv, da, dt in degrees
    )
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <harmony>{root_xml}<kind>{kind_val}</kind>{deg_xml}</harmony>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration>
        <notations><technical><string>3</string><fret>5</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / f"h_{expected_sym.replace('/', '_').replace('#', 's')}.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)
    assert song.bars[0].chord_hint == expected_sym
    assert f"[Chord: {expected_sym}]" in format_tab_summary(song)

    parsed = parse_chord_symbol(expected_sym)
    assert set(parsed.tones.keys()) == expected_pcs, (
        f"{expected_sym}: got PCs {set(parsed.tones.keys())} ({parsed.tones}), expected {expected_pcs}"
    )

    # Fretboard position chord tones must contain ONLY pitch classes in expected_pcs
    fb_tones = get_position_chord_tones(expected_sym, DEFAULT_TUNING_BY_STR, 1, 12)
    fb_pcs = {(DEFAULT_TUNING_BY_STR[s] + f) % 12 for s, f, _, _ in fb_tones}
    assert fb_pcs == expected_pcs

    # Card 3 check for N.C. vs valid chord
    theme = get_theme("dark_souls")
    n0 = song.notes[0].to_dict()
    ph_list = [{"t0": 0.0, "t1": 2.0, "backing": parsed.symbol, "b_root": parsed.root, "b_mode": parsed.mode}]
    ld = get_realtime_landing_display(0.2, {"notes": [n0], "bars": [song.bars[0].to_dict()], "use_flats": False}, ph_list, n0, 1.0, None, theme)
    assert ld is not None
    if expected_sym == "N.C.":
        assert ld[0] in ("—", "--")
    else:
        assert ld[0] != ""


# ---------------------------------------------------------------------------
# 4. Exact Tuplet Ratio actual:normal (MusicXML + GP8 + extract-tab-summary)
# ---------------------------------------------------------------------------
def test_exact_tuplet_ratio_musicxml_gp8_and_summary(tmp_path: Path):
    """Preserve real actual:normal tuplet ratios (2:3, 3:2, 5:4) and never guess denominator when normal-notes is absent."""
    mxml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>60</divisions><time><beats>6</beats><beat-type>8</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch><duration>45</duration>
        <time-modification><actual-notes>2</actual-notes><normal-notes>3</normal-notes></time-modification>
        <notations><technical><string>1</string><fret>0</fret></technical></notations>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch><duration>20</duration>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><technical><string>1</string><fret>3</fret></technical></notations>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch><duration>24</duration>
        <time-modification><actual-notes>5</actual-notes><normal-notes>4</normal-notes></time-modification>
        <notations><technical><string>1</string><fret>5</fret></technical></notations>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch><duration>30</duration>
        <time-modification><actual-notes>3</actual-notes></time-modification>
        <notations><technical><string>1</string><fret>7</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p_xml = tmp_path / "tuplets.musicxml"
    p_xml.write_text(mxml, encoding="utf-8")
    song_xml = parse_musicxml(p_xml)
    assert (song_xml.notes[0].tuplet, song_xml.notes[0].tuplet_normal) == (2, 3)
    assert (song_xml.notes[1].tuplet, song_xml.notes[1].tuplet_normal) == (3, 2)
    assert (song_xml.notes[2].tuplet, song_xml.notes[2].tuplet_normal) == (5, 4)
    assert (song_xml.notes[3].tuplet, song_xml.notes[3].tuplet_normal) == (3, None)

    summary_xml = format_tab_summary(song_xml)
    assert "S1F0(E4)[tuplet2:3]" in summary_xml
    assert "tuplet2:2" not in summary_xml
    assert "S1F3(G4)[tuplet3:2]" in summary_xml
    assert "S1F5(A4)[tuplet5:4]" in summary_xml
    assert "S1F7(B4)[tuplet3]" in summary_xml

    # GP8 PrimaryTuplet num=2 den=3 and num=5 den=4
    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>TupletGP</Title></Score>
  <MasterTrack><Automations><Automation><Type>Tempo</Type><Bar>0</Bar><Position>0</Position><Value>120 2</Value></Automation></Automations></MasterTrack>
  <Tracks><Track id="0"><Name>Lead</Name><Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property></Properties></Track></Tracks>
  <MasterBars><MasterBar><Time>6/8</Time><Bars>0</Bars></MasterBar></MasterBars>
  <Bars><Bar id="0"><Voices>0</Voices></Bar></Bars>
  <Voices><Voice id="0"><Beats>0 1</Beats></Voice></Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="1"/><Notes>1</Notes></Beat>
  </Beats>
  <Rhythms>
    <Rhythm id="0"><NoteValue>Eighth</NoteValue><PrimaryTuplet num="2" den="3"/></Rhythm>
    <Rhythm id="1"><NoteValue>16th</NoteValue><PrimaryTuplet num="5" den="4"/></Rhythm>
  </Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>5</Fret></Property></Properties></Note>
    <Note id="1"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>7</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp_path = tmp_path / "tuplets.gp"
    with zipfile.ZipFile(gp_path, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)
    song_gp = parse_gp8(gp_path)
    assert (song_gp.notes[0].tuplet, song_gp.notes[0].tuplet_normal) == (2, 3)
    assert (song_gp.notes[1].tuplet, song_gp.notes[1].tuplet_normal) == (5, 4)
    summary_gp = format_tab_summary(song_gp)
    assert "[tuplet2:3]" in summary_gp and "[tuplet5:4]" in summary_gp


# ---------------------------------------------------------------------------
# 5. Fretboard Phrase-Transition Frame-0 Secondary Degree Label WCAG >= 4.5:1
# ---------------------------------------------------------------------------
def _rel_lum(rgb: tuple[int, int, int]) -> float:
    def _ch(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
    return 0.2126 * _ch(rgb[0]) + 0.7152 * _ch(rgb[1]) + 0.0722 * _ch(rgb[2])


def _contrast(c1: tuple[int, int, int], c2: tuple[int, int, int]) -> float:
    l1, l2 = _rel_lum(c1), _rel_lum(c2)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


@pytest.mark.parametrize("theme_name", ["dark_souls", "minimal_light"])
def test_fretboard_phrase_transition_frame0_secondary_wcag_contrast(theme_name: str):
    """At phrase-switch frame 0 and throughout the 140ms fade-in (including audio_offset=-0.04 boundary),
    any visible fretboard degree text (R/1, b3, 5) on both dark_souls and minimal_light MUST have >= 4.5:1 WCAG contrast."""
    theme = get_theme(theme_name)
    is_l = bool(theme["is_light"])
    fonts = load_font_bundle(1.0, is_light=is_l)
    glows = {k: make_glow_sprite(80, theme["cyan"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}

    # Phrase 1 (Em, t in [0, 1.96]) -> Phrase 2 (Am, t in [1.96, 4.0], mimicking audio_offset=-0.04 at 2.0s barline)
    # Notes in Phrase 2 sit at S3F5 (C4 = b3 of Am), S4F7 (A3 = R/1 of Am), S2F5 (E4 = 5 of Am) —
    # at t_test near 1.96s, S4F7 is active while S3F5 (b3) & S2F5 (5) are non-active pattern constellation dots!
    t_switch = 1.96
    notes = [
        {"idx": 0, "bar": 1, "t0": 0.2, "t1": 1.8, "string": 3, "fret": 9, "midi": 64, "pitch_name": "E4", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
        {"idx": 1, "bar": 2, "t0": t_switch, "t1": 2.4, "string": 4, "fret": 7, "midi": 57, "pitch_name": "A3", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
        {"idx": 2, "bar": 2, "t0": 2.4, "t1": 3.0, "string": 3, "fret": 5, "midi": 60, "pitch_name": "C4", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
        {"idx": 3, "bar": 2, "t0": 3.0, "t1": 3.6, "string": 2, "fret": 5, "midi": 64, "pitch_name": "E4", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
    ]
    raw_ph = [
        {"t0": 0.0, "t1": t_switch, "backing": "Em", "deg_sub": "v", "b_root": "E", "b_mode": "min", "target_fret": 7.0, "accent_k": "cyan", "edge_mode": "seq"},
        {"t0": t_switch, "t1": 4.0, "backing": "Am", "deg_sub": "i", "b_root": "A", "b_mode": "min", "target_fret": 6.0, "accent_k": "cyan", "edge_mode": "seq"},
    ]
    phrases = build_phrases_with_patterns(raw_ph, notes, use_1=theme["use_root_1"])
    data = {"notes": notes, "use_flats": False}

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
    fb_w, fb_h = fb_x1 - fb_x0, fb_y1 - fb_y0
    str_gap = ((fb_y1 - fb_y0) - 56.0) / 5.0
    g = compute_fretboard_x_geometry(fb_x0, fb_x1, 6.0, 10.0)
    bg_f32 = build_background(1080, 1920, theme)
    ebony = build_ashen_fretboard_texture(fb_w, fb_h, 1.0, theme) if not is_l else None

    # Probe exact frame 0 & early frames throughout 140ms fade-in (including audio_offset=-0.04 boundary)
    # and steady state (dt=0.20s) using exact render_frame alpha compositing!
    # UNCONDITIONALLY assert BOTH label presence (no disappearing gap) AND WCAG >= 4.5:1 contrast!
    for dt in (0.0, 0.0067, 0.0167, 0.0333, 0.0500, 0.0750, 0.2000):
        t_cur = t_switch + dt
        img_rgba = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        canvas_f32 = bg_f32.copy()
        draw_fretboard(
            img_rgba, canvas_f32, ebony, glows, fonts, theme, 1.0,
            t_cur, 0.5, data, phrases, 1, phrases[1], notes[1], 1.0,
            6.0, 10.0, 4.0, 8.0,
            show_chord_tones=True, show_pattern_constellation=True, intro_enabled=False,
        )
        ui_arr = np.asarray(img_rgba, dtype=np.float32) / 255.0
        a = ui_arr[:, :, 3:4]
        arr = (np.clip(canvas_f32 * (1.0 - a) + ui_arr[:, :, :3] * a, 0.0, 1.0) * 255.0).astype(np.uint8)

        # Check secondary pattern dots S3F5 (b3) & S2F5 (5) + Layer-1 chord tone dot S1F5 (A4 = R/1)
        for s_num, f_num, lbl in ((3, 5, "b3"), (2, 5, "5"), (1, 5, "R/1")):
            px = int(round(g["frets_x0"] + (f_num - 0.5 - g["f_start"]) * g["px_per_fret"]))
            py = int(round(fb_y0 + 28.0 + (s_num - 1) * str_gap))
            bg_dot = tuple(int(v) for v in np.median(arr[py - 14 : py - 9, px - 5 : px + 6].reshape(-1, 3), axis=0))
            bg_l = _rel_lum(bg_dot)
            # Sample upper glyph stroke band (strictly above horizontal string center so string pixels never interfere)
            non_str = arr[py - 7 : py - 2, px - 8 : px + 9].reshape(-1, 3)
            non_str_lums = np.array([_rel_lum((int(r), int(gg), int(bb))) for r, gg, bb in non_str])
            if is_l:
                min_off_lum = float(np.min(non_str_lums))
                assert bg_l - min_off_lum > 0.05, (
                    f"{theme_name} dt={dt:.4f}s S{s_num}F{f_num} ({lbl}) label disappeared on phrase switch!"
                )
                fg_off = tuple(int(v) for v in non_str[int(np.argmin(non_str_lums))])
                cr = _contrast(fg_off, bg_dot)
                assert cr >= 4.5, (
                    f"{theme_name} dt={dt:.4f}s S{s_num}F{f_num} ({lbl}) visible text contrast={cr:.2f}:1 < 4.5:1 "
                    f"(fg={fg_off}, bg={bg_dot})"
                )
            else:
                max_off_lum = float(np.max(non_str_lums))
                assert max_off_lum - bg_l > 0.04, (
                    f"{theme_name} dt={dt:.4f}s S{s_num}F{f_num} ({lbl}) label disappeared on phrase switch!"
                )
                fg_off = tuple(int(v) for v in non_str[int(np.argmax(non_str_lums))])
                cr = _contrast(fg_off, bg_dot)
                assert cr >= 4.5, (
                    f"{theme_name} dt={dt:.4f}s S{s_num}F{f_num} ({lbl}) visible text contrast={cr:.2f}:1 < 4.5:1 "
                    f"(fg={fg_off}, bg={bg_dot})"
                )


# ---------------------------------------------------------------------------
# 6. Hygiene: _search_ofl_file max_depth=4 Enforcement
# ---------------------------------------------------------------------------
def test_ofl_font_search_enforces_max_depth_4(tmp_path: Path, monkeypatch):
    """_search_ofl_file discovers fonts up to depth 4 and skips files nested at depth >= 5."""
    # Mock _can_load_font so this test is 100% portable even in headless containers without host fonts
    monkeypatch.setattr("guitar_solo_visualizer.fonts._can_load_font", lambda p, idx=0: Path(p).is_file())

    root_deep = tmp_path / "deep_only"
    f_depth5 = root_deep / "d1" / "d2" / "d3" / "d4" / "d5" / "Inter-Bold.ttf"
    f_depth5.parent.mkdir(parents=True)
    f_depth5.write_bytes(b"fake-ttf")

    assert _search_ofl_file([("Inter-Bold.ttf", 0)], [root_deep]) is None, (
        "Depth-5 font should be pruned by max_depth=4 walk"
    )

    root_ok = tmp_path / "depth4_ok"
    f_depth4 = root_ok / "d1" / "d2" / "d3" / "d4" / "Inter-Bold.ttf"
    f_depth4.parent.mkdir(parents=True)
    f_depth4.write_bytes(b"fake-ttf")

    hit = _search_ofl_file([("Inter-Bold.ttf", 0)], [root_ok])
    assert hit is not None and Path(hit.path) == f_depth4


# ---------------------------------------------------------------------------
# 7. MusicXML Multi-<technical> Merging & Partial Explicit <string>/<fret>
# ---------------------------------------------------------------------------
def test_musicxml_multi_technical_blocks_and_partial_explicit_string(tmp_path: Path):
    """Merge all <technical> blocks within a note and honor explicit <string> even when <fret> is omitted."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <!-- Note 0: explicit string=1 WITHOUT fret on E4 (must stay String 1 Fret 0, NOT jump to S2F5!) -->
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations><technical><string>1</string></technical></notations>
      </note>
      <!-- Note 1: explicit string=1 WITHOUT fret on F4 (must stay String 1 Fret 1, NOT jump to S2F6!) -->
      <note>
        <pitch><step>F</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations><technical><string>1</string></technical></notations>
      </note>
      <!-- Note 2: string and fret split across TWO separate <technical> blocks in the same <notations> -->
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations>
          <technical><string>2</string></technical>
          <technical><fret>10</fret><bend><bend-alter>2</bend-alter></bend></technical>
        </notations>
      </note>
      <!-- Note 3: explicit fret=5 WITHOUT string on A4 (only String 1 Fret 5 = 64+5 = 69 = A4!) -->
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations><technical><fret>5</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "partial_and_multi_tech.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)
    assert len(song.notes) == 4
    assert (song.notes[0].string, song.notes[0].fret) == (1, 0), f"E4 expected S1F0, got S{song.notes[0].string}F{song.notes[0].fret}"
    assert (song.notes[1].string, song.notes[1].fret) == (1, 1), f"F4 expected S1F1, got S{song.notes[1].string}F{song.notes[1].fret}"
    assert (song.notes[2].string, song.notes[2].fret) == (2, 10), f"Split technical expected S2F10, got S{song.notes[2].string}F{song.notes[2].fret}"
    assert "bend" in song.notes[2].techs and song.notes[2].bend_val == 100
    assert (song.notes[3].string, song.notes[3].fret) == (1, 5), f"A4 fret=5 expected S1F5, got S{song.notes[3].string}F{song.notes[3].fret}"


# ---------------------------------------------------------------------------
# 8. MusicXML <harmony> Structured <kind> Takes Precedence Over Display @text
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "root_step,kind_val,kind_text,expected_pcs",
    [
        ("C", "power", "Power", {0, 7}),
        ("D", "power", "Power", {2, 9}),
        ("C", "power", "no3", {0, 7}),
        ("C", "major-seventh", "Major7", {0, 4, 7, 11}),
        ("B", "half-diminished", "m7(b5)", {11, 2, 5, 9}),
    ],
)
def test_musicxml_harmony_kind_text_display_never_corrupts_chord_theory(
    tmp_path: Path,
    root_step: str,
    kind_val: str,
    kind_text: str,
    expected_pcs: set[int],
):
    """Display attribute <kind text='...'> must never override structured <kind> chord pitch classes."""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <harmony>
        <root><root-step>{root_step}</root-step></root>
        <kind text="{kind_text}">{kind_val}</kind>
      </harmony>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration>
        <notations><technical><string>3</string><fret>5</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / f"kind_text_{root_step}_{kind_val}.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)
    sym = song.bars[0].chord_hint
    parsed = parse_chord_symbol(sym)
    assert set(parsed.tones.keys()) == expected_pcs, (
        f"kind={kind_val} text={kind_text!r} -> sym={sym!r} yielded {parsed.tones}, expected PCs {expected_pcs}"
    )
    fb_tones = get_position_chord_tones(sym, DEFAULT_TUNING_BY_STR, 1, 12)
    fb_pcs = {(DEFAULT_TUNING_BY_STR[s] + f) % 12 for s, f, _, _ in fb_tones}
    assert fb_pcs == expected_pcs


def test_chord_parser_power_text_aliases_and_disable_system_fonts_excludes_shared_dirs(monkeypatch):
    """Dual safeguard: CPower/Dpow parse as power chords without 3rd; GSV_DISABLE_SYSTEM_FONTS=1 excludes system shared dirs."""
    from guitar_solo_visualizer.fonts import _ofl_search_dirs

    assert set(parse_chord_symbol("CPower").tones.keys()) == {0, 7}
    assert set(parse_chord_symbol("DPower").tones.keys()) == {2, 9}
    assert set(parse_chord_symbol("Cpowadd9").tones.keys()) == {0, 2, 7}

    monkeypatch.delenv("GSV_FONT_DIR", raising=False)
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    dirs_disabled = _ofl_search_dirs(allow_system=False)
    assert dirs_disabled == [], f"Expected empty search dirs when allow_system=False and GSV_FONT_DIR unset, got {dirs_disabled}"

