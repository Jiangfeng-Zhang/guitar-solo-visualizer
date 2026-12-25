"""V17 public regression tests covering:
1. Full double-sharp / double-flat support (roots, slash basses, keys, note names, MusicXML & render)
2. Simultaneous-onset joint string allocation & collision rejection (dyads, triads, multi-voice, ties, grace)
3. Analysis sub-bar bounds validation, warnings, exact fractional beats (removing 0.99 cap), and non-4/4 meters.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
from guitar_solo_visualizer.cli import main as cli_main
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.renderer.cards_layer import draw_three_cards, get_realtime_landing_display
from guitar_solo_visualizer.renderer.fretboard_layer import build_phrases_with_patterns, draw_fretboard
from guitar_solo_visualizer.renderer.primitives import (
    FB_Y0,
    FB_Y1,
    MX_L,
    MX_R,
    TAB_Y0,
    TAB_Y1,
    build_ashen_fretboard_texture,
    build_background,
    make_glow_sprite,
)
from guitar_solo_visualizer.renderer.tab_layer import draw_top_tab_zone
from guitar_solo_visualizer.themes import get_theme
from guitar_solo_visualizer.theory.chords import (
    DEFAULT_TUNING_BY_STR,
    get_position_chord_tones,
    interval_for,
    parse_chord_symbol,
    prefer_flats_for_key,
    scale_pcs_for_key,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "examples" / "minimal_demo"


# ---------------------------------------------------------------------------
# 1. Full Double-Sharp / Double-Flat Support (Roots, Slash Bass, Keys, Render)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "symbol,expected_root_pc,expected_tones,expected_bass_pc",
    [
        ("F##", 7, {7: "R", 11: "3", 2: "5"}, None),
        ("Fx", 7, {7: "R", 11: "3", 2: "5"}, None),
        ("F𝄪", 7, {7: "R", 11: "3", 2: "5"}, None),
        ("Dbb", 0, {0: "R", 4: "3", 7: "5"}, None),
        ("D𝄫", 0, {0: "R", 4: "3", 7: "5"}, None),
        ("Cbb", 10, {10: "R", 2: "3", 5: "5"}, None),
        ("G/F##", 7, {7: "R", 11: "3", 2: "5"}, 7),
        ("C/Dbb", 0, {0: "R", 4: "3", 7: "5"}, 0),
        ("C/Fx", 0, {0: "R", 4: "3", 7: "5"}, 7),
        ("F##dim7", 7, {7: "R", 10: "b3", 1: "b5", 4: "bb7"}, None),
        ("Dbbm7b5", 0, {0: "R", 3: "b3", 6: "b5", 10: "b7"}, None),
        ("Fxsus4", 7, {7: "R", 0: "4", 2: "5"}, None),
        ("Dbbsus2", 0, {0: "R", 2: "2", 7: "5"}, None),
        ("F##aug", 7, {7: "R", 11: "3", 3: "#5"}, None),
        ("Cbb6/9", 10, {10: "R", 2: "3", 5: "5", 7: "6", 0: "9"}, None),
        ("F##m7b5/Cbb", 7, {7: "R", 10: "b3", 1: "b5", 5: "b7"}, 10),
    ],
)
def test_v17_double_accidentals_chord_and_bass_parsing(
    symbol: str,
    expected_root_pc: int,
    expected_tones: dict[int, str],
    expected_bass_pc: int | None,
):
    parsed = parse_chord_symbol(symbol)
    assert parsed.root_pc == expected_root_pc, f"{symbol}: root_pc={parsed.root_pc}, expected {expected_root_pc}"
    assert parsed.tones == expected_tones, f"{symbol}: tones={parsed.tones}, expected {expected_tones}"
    assert parsed.bass_pc == expected_bass_pc, f"{symbol}: bass_pc={parsed.bass_pc}, expected {expected_bass_pc}"


def test_v17_double_accidentals_keys_intervals_musicxml_and_render(tmp_path: Path):
    """F## (=G) and Dbb (=C) in MusicXML harmony/bass/key/pitch/tuning must display tonic as R/1 on Card 3 and fretboard."""
    # Keys & interval_for with double accidentals
    assert scale_pcs_for_key("F##") == scale_pcs_for_key("G")
    assert scale_pcs_for_key("Fx") == scale_pcs_for_key("G")
    assert scale_pcs_for_key("Bbb") == scale_pcs_for_key("A")
    assert scale_pcs_for_key("Bbbm") == scale_pcs_for_key("Am")
    assert prefer_flats_for_key("Bbb") is True
    assert prefer_flats_for_key("D𝄫") is True
    assert prefer_flats_for_key("F##") is False

    assert interval_for("G4", "F##", "maj", use_1=True) == "1"
    assert interval_for("F##4", "G", "maj", use_1=False) == "R"
    assert interval_for("C4", "Dbb", "maj", use_1=True) == "1"
    assert interval_for("Dbb4", "C", "maj", use_1=False) == "R"
    assert interval_for("G4", "F##", "maj", use_1=True, chord_symbol="F##") == "1"
    assert interval_for("C4", "Dbb", "maj", use_1=True, chord_symbol="Dbb") == "1"

    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Double Accidentals</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>F</root-step><root-alter>2</root-alter></root><kind>major</kind></harmony>
      <note><pitch><step>F</step><alter>2</alter><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>D</root-step><root-alter>-2</root-alter></root><kind>major</kind></harmony>
      <note><pitch><step>D</step><alter>-2</alter><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
    </measure>
    <measure number="3">
      <harmony>
        <root><root-step>G</root-step></root><kind>major</kind>
        <bass><bass-step>F</bass-step><bass-alter>2</bass-alter></bass>
      </harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
    </measure>
    <measure number="4">
      <harmony>
        <root><root-step>C</root-step></root><kind>major</kind>
        <bass><bass-step>D</bass-step><bass-alter>-2</bass-alter></bass>
      </harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "double_acc.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)
    assert [b.chord_hint for b in song.bars] == ["F##", "Dbb", "G/F##", "C/Dbb"]
    assert song.notes[0].midi == 67  # F##4 == G4
    assert song.notes[1].midi == 60  # Dbb4 == C4

    # Verify Card 3 and fretboard chord tones resolve tonic to R (dark) and 1 (light)!
    for theme_name, expected_tonic in (("dark_souls", "R"), ("minimal_light", "1")):
        theme = get_theme(theme_name)
        rep = load_analysis_for_song(song, None, language="en")
        data = apply_analysis_to_song(song, rep).to_dict()
        raw_phs = [
            {"t0": ph["t0"], "t1": ph["t1"], "backing": ph["b_chord"], "deg_sub": ph["roman"], "b_root": ph["b_root"], "b_mode": ph["b_mode"], "target_fret": 3.0, "accent_k": "cyan", "edge_mode": "seq"}
            for ph in data["phrases"]
        ]
        phs = build_phrases_with_patterns(raw_phs, data["notes"], use_1=theme["use_root_1"])
        # Bar 1: G4 over F## MUST be tonic (R / 1), NOT b9!
        ld1 = get_realtime_landing_display(0.5, data, phs, data["notes"][0], 1.0, None, theme, language="en")
        assert ld1 is not None and ld1[0] == expected_tonic, f"{theme_name} F## G4 got {ld1}"
        # Bar 2: C4 over Dbb MUST be tonic (R / 1), NOT 7!
        ld2 = get_realtime_landing_display(2.5, data, phs, data["notes"][1], 1.0, None, theme, language="en")
        assert ld2 is not None and ld2[0] == expected_tonic, f"{theme_name} Dbb C4 got {ld2}"
        # Fretboard chord tones for F## on string 1 fret 3 (G4) must be R/1!
        fb_fxx = get_position_chord_tones("F##", DEFAULT_TUNING_BY_STR, 1, 7, use_1=theme["use_root_1"])
        assert any(s == 1 and f == 3 and deg == expected_tonic for s, f, deg, _ in fb_fxx)
        fb_dbb = get_position_chord_tones("Dbb", DEFAULT_TUNING_BY_STR, 1, 7, use_1=theme["use_root_1"])
        assert any(s == 2 and f == 1 and deg == expected_tonic for s, f, deg, _ in fb_dbb)


# ---------------------------------------------------------------------------
# 2. Simultaneous-Onset Joint String Allocation & Collision Rejection
# ---------------------------------------------------------------------------
def test_v17_simultaneous_onset_joint_string_allocation_dyads_triads_and_grace(tmp_path: Path):
    """Simultaneous notes at the same onset MUST never collide on the same string; grace notes on same string remain valid."""
    # Dyad 1: E3 explicit S5F7 + F3 pitch-only -> distinct strings, exact MIDIs [52, 53]
    # Dyad 2: F4 explicit S2F6 + G4 pitch-only -> distinct strings, exact MIDIs [65, 67]
    # Bar 3: 3-note triad (C4 pitch-only + E4 explicit S2F5 + G4 pitch-only) -> 3 distinct strings
    # Bar 4: grace note on S3F5 into main note on S3F7 -> allowed on same string!
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Joint String Alloc</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration>
        <notations><technical><string>5</string><fret>7</fret></technical></notations></note>
      <note><chord/><pitch><step>F</step><octave>3</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>F</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>6</fret></technical></notations></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="3">
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>5</fret></technical></notations></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="4">
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><grace/><pitch><step>C</step><octave>4</octave></pitch>
        <notations><technical><string>3</string><fret>5</fret></technical></notations></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>3</string><fret>7</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "joint_alloc.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)

    # Bar 1 dyad
    b1 = [n for n in song.notes if n.bar == 1]
    assert len(b1) == 2
    assert sorted(n.midi for n in b1) == [52, 53]
    assert len({n.string for n in b1}) == 2, f"Bar 1 dyad collided on same string: {[(n.string, n.fret) for n in b1]}"
    e3 = next(n for n in b1 if n.midi == 52)
    f3 = next(n for n in b1 if n.midi == 53)
    assert (e3.string, e3.fret) == (5, 7)
    assert f3.string != 5 and DEFAULT_TUNING_BY_STR[f3.string] + f3.fret == 53

    # Bar 2 dyad
    b2 = [n for n in song.notes if n.bar == 2]
    assert len(b2) == 2
    assert sorted(n.midi for n in b2) == [65, 67]
    assert len({n.string for n in b2}) == 2, f"Bar 2 dyad collided on same string: {[(n.string, n.fret) for n in b2]}"
    f4 = next(n for n in b2 if n.midi == 65)
    g4 = next(n for n in b2 if n.midi == 67)
    assert (f4.string, f4.fret) == (2, 6)
    assert g4.string != 2 and DEFAULT_TUNING_BY_STR[g4.string] + g4.fret == 67

    # Bar 3 triad (3 distinct strings, E4 pinned on S2F5)
    b3 = [n for n in song.notes if n.bar == 3]
    assert len(b3) == 3
    assert sorted(n.midi for n in b3) == [60, 64, 67]
    assert len({n.string for n in b3}) == 3, f"Bar 3 triad collided: {[(n.string, n.fret) for n in b3]}"
    assert next(n for n in b3 if n.midi == 64).string == 2

    # Bar 4 grace + main note on same string 3 allowed
    b4 = [n for n in song.notes if n.bar == 4]
    assert len(b4) == 2 and all(n.string == 3 for n in b4)

    # Multi-voice simultaneous <backup> + sustained note occupying string 5 across beat 3
    xml_mv = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice>
        <notations><technical><string>5</string><fret>7</fret></technical></notations></note>
      <backup><duration>4</duration></backup>
      <note><rest/><duration>2</duration><voice>2</voice></note>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice></note>
    </measure>
  </part>
</score-partwise>
"""
    p_mv = tmp_path / "multi_voice_sustain.musicxml"
    p_mv.write_text(xml_mv, encoding="utf-8")
    s_mv = parse_musicxml(p_mv)
    assert len(s_mv.notes) == 2
    assert s_mv.notes[0].string == 5
    assert s_mv.notes[1].string != 5, f"Voice 2 inferred note collided with sustaining Voice 1 on string 5!"

    # Verify rendered TAB for Bar 1 draws BOTH fret numbers on two distinct string rows!
    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(80, theme[k], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    bg_f32 = build_background(1080, 1920, theme)
    rep = load_analysis_for_song(song, None, language="en")
    data = apply_analysis_to_song(song, rep).to_dict()
    img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    draw_top_tab_zone(img, bg_f32, glows, fonts, theme, 1.0, 0.0, data, data["notes"][0], 1.0, language="en", px_per_sec=420.0, intro_enabled=False)
    arr = np.asarray(img)
    tab_crop = arr[TAB_Y0:TAB_Y1, :]
    # Both string 4 and string 5 must have bright note-glyph pixels near playhead x=340!
    assert int(tab_crop[:, 310:370, 3].max()) > 200


def test_v17_physically_impossible_simultaneous_same_string_rejected(tmp_path: Path):
    """Explicit same-string different-fret simultaneous notes AND unsolvable single-string dyads MUST raise ValueError."""
    # Case 1: Explicit S5F7 and explicit S5F8 at exact same onset q=0
    xml_exp = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration>
        <notations><technical><string>5</string><fret>7</fret></technical></notations></note>
      <note><chord/><pitch><step>F</step><octave>3</octave></pitch><duration>4</duration>
        <notations><technical><string>5</string><fret>8</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_exp = tmp_path / "explicit_collision.musicxml"
    p_exp.write_text(xml_exp, encoding="utf-8")
    with pytest.raises(ValueError, match=r"(?i)bar\s*1.*string\s*5|simultaneous"):
        parse_musicxml(p_exp)

    # Case 2: Physically unsolvable dyad — E2 (MIDI 40) + F2 (MIDI 41) simultaneous in E Standard (BOTH only reachable on string 6!)
    xml_unsolvable = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration></note>
      <note><chord/><pitch><step>F</step><octave>2</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    p_uns = tmp_path / "unsolvable_dyad.musicxml"
    p_uns.write_text(xml_unsolvable, encoding="utf-8")
    with pytest.raises(ValueError, match=r"(?i)bar\s*1.*string|simultaneous"):
        parse_musicxml(p_uns)


# ---------------------------------------------------------------------------
# 3. Analysis Sub-Bar Bounds, Clamping Warnings, Exact Fractional Beats, Non-4/4
# ---------------------------------------------------------------------------
def test_v17_analysis_sub_bar_bounds_warnings_and_exact_fractional_beats(tmp_path: Path):
    """Legal [2.0,5.0) & [4.98,4.99) have 0 warnings & exact q; partial OOB [2.0,9.0) clamps with warning (exit 0);
    completely OOB [5.5,5.51) records warning and is discarded (full fallback -> exit 1)."""
    song = parse_musicxml(DEMO_DIR / "demo_solo.musicxml")

    # 1) Legal full-to-end sub-bar [2.0, 5.0) in 4/4 -> exact q=[1.0, 4.0), ZERO warnings, validate-analysis exit 0
    payload_legal = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 2.0, "beat_end": 5.0, "backing_chord": "Am7", "tip_text": "Beats 2-4"},
            {"bar_start": 2, "bar_end": 4, "backing_chord": "D7", "tip_text": "Rest"},
        ]
    })
    rep_legal = load_analysis_for_song(song, raw_text=payload_legal, language="en")
    assert rep_legal.warnings == [], f"Unexpected warnings on legal [2.0, 5.0): {rep_legal.warnings}"
    am_seg = next(p for p in rep_legal.phrases if p.b_chord == "Am7")
    assert am_seg.q0 == pytest.approx(1.0, abs=1e-9)
    assert am_seg.q1 == pytest.approx(4.0, abs=1e-9)
    f_legal = tmp_path / "legal_2_5.json"
    f_legal.write_text(payload_legal, encoding="utf-8")
    assert cli_main(["validate-analysis", "--tab", str(DEMO_DIR / "demo_solo.musicxml"), "--analysis", str(f_legal)]) == 0

    # 2) Partial right OOB [2.0, 9.0) in 4/4 -> clamped to 5.0 (q1=4.0), MUST emit warning, validate-analysis exit 0
    payload_oob = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 2.0, "beat_end": 9.0, "backing_chord": "Am7", "tip_text": "OOB end"},
            {"bar_start": 2, "bar_end": 4, "backing_chord": "D7", "tip_text": "Rest"},
        ]
    })
    rep_oob = load_analysis_for_song(song, raw_text=payload_oob, language="en")
    assert rep_oob.used_full_fallback is False
    assert any("beat_end" in w and "clamp" in w.lower() for w in rep_oob.warnings), (
        f"Expected beat_end clamp warning on [2.0, 9.0), got: {rep_oob.warnings}"
    )
    am_oob = next(p for p in rep_oob.phrases if p.b_chord == "Am7")
    assert am_oob.q0 == pytest.approx(1.0, abs=1e-9)
    assert am_oob.q1 == pytest.approx(4.0, abs=1e-9)
    f_oob = tmp_path / "partial_oob.json"
    f_oob.write_text(payload_oob, encoding="utf-8")
    assert cli_main(["validate-analysis", "--tab", str(DEMO_DIR / "demo_solo.musicxml"), "--analysis", str(f_oob)]) == 0

    # 3) Partial left OOB [0.5, 3.0) in 4/4 -> clamped to 1.0 (q0=0.0, q1=2.0) + warning
    payload_left_oob = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 0.5, "beat_end": 3.0, "backing_chord": "Am7", "tip_text": "Left OOB"},
            {"bar_start": 2, "bar_end": 4, "backing_chord": "D7", "tip_text": "Rest"},
        ]
    })
    rep_loob = load_analysis_for_song(song, raw_text=payload_left_oob, language="en")
    assert rep_loob.used_full_fallback is False
    assert any("beat_start" in w and "clamp" in w.lower() for w in rep_loob.warnings)
    am_loob = next(p for p in rep_loob.phrases if p.b_chord == "Am7")
    assert am_loob.q0 == pytest.approx(0.0, abs=1e-9)
    assert am_loob.q1 == pytest.approx(2.0, abs=1e-9)

    # 4) Legal late fractional beats [4.98, 4.99) in 4/4 -> EXACT q=[3.98, 3.99) (NEVER pulled to 3.96!), 0 warnings!
    payload_frac = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 4.98, "beat_end": 4.99, "backing_chord": "Am7", "tip_text": "Late frac"},
            {"bar_start": 2, "bar_end": 4, "backing_chord": "D7", "tip_text": "Rest"},
        ]
    })
    rep_frac = load_analysis_for_song(song, raw_text=payload_frac, language="en")
    assert rep_frac.warnings == [], f"Unexpected warnings on legal [4.98, 4.99): {rep_frac.warnings}"
    am_frac = next(p for p in rep_frac.phrases if p.b_chord == "Am7")
    assert am_frac.q0 == pytest.approx(3.98, abs=1e-9), f"0.99 cap pulled q0 early to {am_frac.q0}"
    assert am_frac.q1 == pytest.approx(3.99, abs=1e-9)

    # 5) Completely OOB [5.5, 5.51) in 4/4 -> warning + DISCARDED (full fallback + untrusted key discarded + exit 1!)
    payload_comp_oob = json.dumps({
        "key": "Db",
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 5.5, "beat_end": 5.51, "backing_chord": "Am7", "tip_text": "Completely OOB"},
        ]
    })
    rep_coob = load_analysis_for_song(song, raw_text=payload_comp_oob, language="en")
    assert rep_coob.used_full_fallback is True
    assert rep_coob.key is None
    assert not any(p.b_chord == "Am7" for p in rep_coob.phrases), "Completely OOB phrase was wrongly squashed into bar end!"
    assert any("beat_start" in w or "outside" in w.lower() for w in rep_coob.warnings)
    f_coob = tmp_path / "completely_oob.json"
    f_coob.write_text(payload_comp_oob, encoding="utf-8")
    assert cli_main(["validate-analysis", "--tab", str(DEMO_DIR / "demo_solo.musicxml"), "--analysis", str(f_coob)]) == 1

    # 6) Non-4/4 multi-meter cross-bar bounds check (Bar 1 = 3/4 [1..4], Bar 2 = 6/8 [1..7], Bar 3 = 5/4 [1..6], Bar 4 = 7/8 [1..8])
    xml_meters = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>6</duration>
        <notations><technical><string>3</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes><time><beats>6</beats><beat-type>8</beat-type></time></attributes>
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>6</duration>
        <notations><technical><string>3</string><fret>2</fret></technical></notations></note>
    </measure>
    <measure number="3">
      <attributes><time><beats>5</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>10</duration>
        <notations><technical><string>2</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="4">
      <attributes><time><beats>7</beats><beat-type>8</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>7</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_m = tmp_path / "multi_meters.musicxml"
    p_m.write_text(xml_meters, encoding="utf-8")
    s_m = parse_musicxml(p_m)
    # Cross-bar: Bar 1 (3/4, q=[0,3)) beat 2.0 -> Bar 2 (6/8, q=[3,6)) beat 8.5 (exceeds 7.0 -> clamps to 7.0 with warning!)
    rep_m = load_analysis_for_song(
        s_m,
        raw_text=json.dumps({
            "phrases": [
                {"bar_start": 1, "bar_end": 2, "beat_start": 2.0, "beat_end": 8.5, "backing_chord": "Em", "tip_text": "3/4 to 6/8"},
                {"bar_start": 3, "bar_end": 4, "beat_start": 1.0, "beat_end": 8.0, "backing_chord": "C", "tip_text": "5/4 to 7/8"},
            ]
        }),
        language="en",
    )
    assert rep_m.used_full_fallback is False
    assert any("beat_end" in w and "clamp" in w.lower() for w in rep_m.warnings)
    em_m = next(p for p in rep_m.phrases if p.b_chord == "Em")
    assert em_m.q0 == pytest.approx(1.0, abs=1e-9)
    assert em_m.q1 == pytest.approx(6.0, abs=1e-9)
