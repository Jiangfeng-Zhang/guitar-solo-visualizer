"""V18 Root-Cause Regression Tests (all 6 deep audit items)."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.analysis import (
    apply_analysis_to_song,
    format_tab_summary,
    load_analysis_for_song,
)
from guitar_solo_visualizer.config import RenderConfig
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.models import BarEvent, NoteEvent, SongData
from guitar_solo_visualizer.parsers.gp8 import parse_gp8
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.renderer.cards_layer import (
    draw_three_cards,
    get_realtime_landing_display,
)
from guitar_solo_visualizer.renderer.engine import (
    find_active_note,
    prepare_render_state,
    render_frame,
)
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
    TAB_Y0,
    TAB_Y1,
    make_glow_sprite,
)
from guitar_solo_visualizer.renderer.tab_layer import draw_top_tab_zone
from guitar_solo_visualizer.themes import get_theme

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_glow_sprites(theme: dict) -> dict[str, np.ndarray]:
    return {
        "cyan": make_glow_sprite(110, theme["cyan"], 1.0),
        "gold": make_glow_sprite(110, theme["gold"], 1.0),
        "magenta": make_glow_sprite(110, theme["magenta"], 1.0),
        "tap": make_glow_sprite(110, theme["tap"], 1.0),
        "amber": make_glow_sprite(110, theme["amber"], 1.0),
    }


def _make_polyphonic_musicxml(tmp_path: Path) -> Path:
    """
    Create a MusicXML file containing:
    - 8 dyads (4 fully explicit <string>/<fret>, 4 partially explicit where only 1 note specifies <string>/<fret>)
    - 1 three-note triad (C major: S1F8 C5, S2F8 G4, S3F9 E4)
    """
    # 8 dyads across bars 1-2 (4 quarter notes per bar, 120 BPM => 0.5s each) + 1 triad in bar 3 (whole note, 2.0s)
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <!-- Dyad 1 (explicit): S2F8 (G4) + S4F9 (B3) -->
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>B</step><octave>3</octave></pitch><duration>4</duration><notations><technical><string>4</string><fret>9</fret></technical></notations></note>
      <!-- Dyad 2 (explicit): S1F7 (B4) + S3F7 (D4) -->
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>7</fret></technical></notations></note>
      <note><chord/><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>3</string><fret>7</fret></technical></notations></note>
      <!-- Dyad 3 (explicit): S1F8 (C5) + S2F8 (G4) -->
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>8</fret></technical></notations></note>
      <!-- Dyad 4 (explicit): S2F10 (A4) + S3F9 (E4) -->
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>10</fret></technical></notations></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>3</string><fret>9</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <!-- Dyad 5 (partial explicit): S2F8 explicit + E4 inferred -->
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note>
      <!-- Dyad 6 (partial explicit): S1F8 explicit + E4 inferred -->
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note>
      <!-- Dyad 7 (partial explicit): S2F10 explicit + D4 inferred -->
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>10</fret></technical></notations></note>
      <note><chord/><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration></note>
      <!-- Dyad 8 (partial explicit): S3F9 explicit + C4 inferred -->
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>3</string><fret>9</fret></technical></notations></note>
      <note><chord/><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>
    </measure>
    <measure number="3">
      <!-- Triad (explicit): S1F8 (C5) + S2F8 (G4) + S3F9 (E4) -->
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><notations><technical><string>1</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><notations><technical><string>2</string><fret>8</fret></technical></notations></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><notations><technical><string>3</string><fret>9</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "polyphonic_8dyads_triad.musicxml"
    p.write_text(xml, encoding="utf-8")
    return p


# =============================================================================
# 1. Polyphonic Simultaneous Active Notes (Fretboard / TAB / Cards)
# =============================================================================


def test_polyphonic_find_active_notes_all_8_dyads_and_triad(tmp_path: Path):
    from guitar_solo_visualizer.renderer.engine import find_active_notes
    xml_path = _make_polyphonic_musicxml(tmp_path)
    song = parse_musicxml(xml_path)
    data = song.to_dict()
    notes = data["notes"]

    # Verify all 8 dyads (at t = 0.25, 0.75, ..., 3.75) return 2 distinct active strings
    for i in range(8):
        t_mid = 0.25 + i * 0.5
        act_list = find_active_notes(notes, t_mid)
        assert len(act_list) == 2, f"Dyad #{i + 1} at t={t_mid} should have 2 active notes, got {len(act_list)}"
        strings = {n["string"] for n, _ in act_list}
        assert len(strings) == 2, f"Dyad #{i + 1} must occupy 2 distinct strings, got {strings}"
        assert all(env >= 0.99 for _, env in act_list)

        # Backward-compatible single-note wrapper still returns the primary note
        primary_n, primary_env = find_active_note(notes, t_mid)
        assert primary_n is act_list[0][0]
        assert primary_env == pytest.approx(act_list[0][1])

    # Verify 3-note triad in bar 3 (t = 4.5s) returns all 3 distinct strings
    triad_list = find_active_notes(notes, 4.5)
    assert len(triad_list) == 3
    assert {n["string"] for n, _ in triad_list} == {1, 2, 3}
    assert {n["fret"] for n, _ in triad_list} == {8, 9}


@pytest.mark.parametrize("theme_name", ["dark_souls", "minimal_light"])
@pytest.mark.parametrize("show_constellation", [False, True])
def test_polyphonic_fretboard_lights_all_simultaneous_orbs_and_strings(
    tmp_path: Path, theme_name: str, show_constellation: bool
):
    from guitar_solo_visualizer.renderer.engine import find_active_notes
    xml_path = _make_polyphonic_musicxml(tmp_path)
    song = parse_musicxml(xml_path)
    rep = load_analysis_for_song(song, None, language="en")
    song = apply_analysis_to_song(song, rep)
    data = song.to_dict()

    theme = get_theme(theme_name)
    fonts = load_font_bundle(1.0, is_light=theme["is_light"])
    glows = _make_glow_sprites(theme)
    raw_ph = [{
        "t0": 0.0, "t1": 6.0, "bar_start": 1, "bar_end": 3,
        "backing": "C", "b_root": "C", "b_mode": "maj", "deg_sub": "I",
        "accent_k": "cyan", "target_fret": 8.0,
    }]
    phrases = build_phrases_with_patterns(raw_ph, data["notes"], use_1=theme["use_root_1"], use_flats=False)

    # Test Dyad #1 (S2F8 + S4F9) at t=0.25 and Triad (S1F8 + S2F8 + S3F9) at t=4.5
    for t_eval, expected_positions in [(0.25, [(2, 8), (4, 9)]), (4.5, [(1, 8), (2, 8), (3, 9)])]:
        active_list = find_active_notes(data["notes"], t_eval)
        assert len(active_list) == len(expected_positions)

        # Render with NO active notes (baseline) vs ALL active notes
        img_base = Image.new("RGBA", (1080, 1920), (14, 12, 10, 255) if not theme["is_light"] else (246, 248, 252, 255))
        c_base = np.zeros((1920, 1080, 3), dtype=np.float32)
        draw_fretboard(
            img_base, c_base, None, glows, fonts, theme, 1.0, t_eval, 0.4,
            data, phrases, 0, phrases[0], None, 0.0, 8.0, 10.0, 6.0, 11.0,
            show_chord_tones=False, show_pattern_constellation=show_constellation,
            intro_enabled=False, active_notes=[],
        )

        img_poly = Image.new("RGBA", (1080, 1920), (14, 12, 10, 255) if not theme["is_light"] else (246, 248, 252, 255))
        c_poly = np.zeros((1920, 1080, 3), dtype=np.float32)
        draw_fretboard(
            img_poly, c_poly, None, glows, fonts, theme, 1.0, t_eval, 0.4,
            data, phrases, 0, phrases[0], active_list[0][0], active_list[0][1], 8.0, 10.0, 6.0, 11.0,
            show_chord_tones=False, show_pattern_constellation=show_constellation,
            intro_enabled=False, active_notes=active_list,
        )

        arr_base = np.asarray(img_base.convert("RGB"), dtype=np.int16)
        arr_poly = np.asarray(img_poly.convert("RGB"), dtype=np.int16)

        fb_x0, fb_x1 = MX_L + 46, MX_R - 14
        fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
        str_gap = (fb_y1 - fb_y0 - 56.0) / 5.0
        geom = compute_fretboard_x_geometry(fb_x0, fb_x1, 8.0, 10.0)

        for s_num, f_num in expected_positions:
            cx = int(round(geom["frets_x0"] + (f_num - 0.5 - geom["f_start"]) * geom["px_per_fret"]))
            cy = int(round(fb_y0 + 28.0 + (s_num - 1.0) * str_gap))
            patch_diff = np.abs(arr_poly[cy - 22 : cy + 23, cx - 22 : cx + 23] - arr_base[cy - 22 : cy + 23, cx - 22 : cx + 23])
            mean_diff = float(patch_diff.mean())
            assert mean_diff > 18.0, (
                f"[{theme_name}, const={show_constellation}] Active orb missing at S{s_num}F{f_num} "
                f"(mean RGB diff vs idle = {mean_diff:.2f})"
            )


@pytest.mark.parametrize("theme_name", ["dark_souls", "minimal_light"])
def test_polyphonic_tab_and_cards_render_all_simultaneous_notes(tmp_path: Path, theme_name: str):
    from guitar_solo_visualizer.renderer.engine import find_active_notes
    xml_path = _make_polyphonic_musicxml(tmp_path)
    song = parse_musicxml(xml_path)
    rep = load_analysis_for_song(song, None, language="en")
    song = apply_analysis_to_song(song, rep)
    data = song.to_dict()

    theme = get_theme(theme_name)
    fonts = load_font_bundle(1.0, is_light=theme["is_light"])
    glows = _make_glow_sprites(theme)
    raw_ph = [{
        "t0": 0.0, "t1": 6.0, "bar_start": 1, "bar_end": 3,
        "backing": "C", "b_root": "C", "b_mode": "maj", "deg_sub": "I",
        "accent_k": "cyan", "target_fret": 8.0,
    }]
    phrases = build_phrases_with_patterns(raw_ph, data["notes"], use_1=theme["use_root_1"], use_flats=False)

    # Dyad #1 at t=0.25: S2F8 (G4, degree 5) + S4F9 (B3, degree 7)
    t_eval = 0.25
    active_list = find_active_notes(data["notes"], t_eval)
    assert len(active_list) == 2

    # TAB layer: compare single-active (note 0 only) vs full polyphonic active_notes -> S4 row must change!
    bg = (14, 12, 10, 255) if not theme["is_light"] else (246, 248, 252, 255)
    img_single = Image.new("RGBA", (1080, 1920), bg)
    c_single = np.zeros((1920, 1080, 3), dtype=np.float32)
    draw_top_tab_zone(
        img_single, c_single, glows, fonts, theme, 1.0, t_eval, data,
        active_list[0][0], active_list[0][1], intro_enabled=False, active_notes=[active_list[0]],
    )
    img_poly = Image.new("RGBA", (1080, 1920), bg)
    c_poly = np.zeros((1920, 1080, 3), dtype=np.float32)
    draw_top_tab_zone(
        img_poly, c_poly, glows, fonts, theme, 1.0, t_eval, data,
        active_list[0][0], active_list[0][1], intro_enabled=False, active_notes=active_list,
    )
    tab_diff = np.abs(
        np.asarray(img_poly.convert("RGB"), dtype=np.int16)[TAB_Y0:TAB_Y1, MX_L:MX_R]
        - np.asarray(img_single.convert("RGB"), dtype=np.int16)[TAB_Y0:TAB_Y1, MX_L:MX_R]
    )
    assert int((tab_diff.max(axis=2) > 25).sum()) >= 40, (
        f"[{theme_name}] Second simultaneous note in TAB was not highlighted!"
    )

    # Cards layer: get_realtime_landing_display must report BOTH simultaneously sounding tones
    for lang in ("en", "zh"):
        ld = get_realtime_landing_display(
            t_eval, data, phrases, active_list[0][0], active_list[0][1], None, theme,
            language=lang, active_notes=active_list,
        )
        assert ld is not None
        hero_txt, sub_txt, _, _, _ = ld
        assert "5" in hero_txt and "7" in hero_txt, f"Expected both chord degrees (5, 7) in hero_txt={hero_txt!r}"
        assert "G4" in sub_txt and "B3" in sub_txt, f"Expected both pitches (G4, B3) in sub_txt={sub_txt!r}"

    # Triad at t=4.5: C5 (R/1), G4 (5), E4 (3)
    triad_list = find_active_notes(data["notes"], 4.5)
    ld_triad = get_realtime_landing_display(
        4.5, data, phrases, triad_list[0][0], triad_list[0][1], None, theme,
        language="en", active_notes=triad_list,
    )
    assert ld_triad is not None
    assert "C5" in ld_triad[1] and "G4" in ld_triad[1] and "E4" in ld_triad[1]

    # Full render_frame smoke test to confirm engine passes active_notes cleanly
    import shutil
    demo_vid = REPO_ROOT / "examples" / "minimal_demo" / "demo_video.mp4"
    cfg = RenderConfig(
        video=str(demo_vid), tab=str(xml_path), theme=theme_name,
        resolution="1080p", fps=30, intro_3d=False, float_3d=False, outro_3d=False, trim_end=1.0,
    )
    state = prepare_render_state(cfg)
    try:
        frame_rgb = render_frame(7, state, fonts, None, 30)  # t = 7/30 = 0.233s (inside Dyad #1)
        assert frame_rgb.shape == (1920, 1080, 3)
    finally:
        if state.temp_dir and state.temp_dir.exists():
            shutil.rmtree(state.temp_dir, ignore_errors=True)


# =============================================================================
# 2. MusicXML <sound><offset> 4-Way Equivalence + sound="no" Visual-Only Check
# =============================================================================


def _build_3bar_tempo_switch_xml(variant: str) -> str:
    """
    3-bar 4/4 score at divisions=4, bar 1 = 120 BPM (0.5s/beat -> bar 1 = [0.0, 2.0s]).
    Tempo switches to 60 BPM (1.0s/beat) at bar 2 beat 3 (q = 6.0 -> t = 3.0s).
    Expected bar boundaries when switch happens at q=6.0:
      Bar 1: q=[0, 4],  t=[0.0, 2.0]
      Bar 2: q=[4, 8],  t=[2.0, 5.0]  (first 2 beats @120=1.0s, last 2 beats @60=2.0s)
      Bar 3: q=[8, 12], t=[5.0, 9.0]  (4 beats @60=4.0s)
    """
    if variant == "standalone_sound_offset_yes":
        bar2_body = """
      <sound tempo="60"><offset sound="yes">8</offset></sound>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>3</fret></technical></notations></note>
"""
    elif variant == "standalone_sound_offset_default":
        bar2_body = """
      <sound tempo="60"><offset>8</offset></sound>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>3</fret></technical></notations></note>
"""
    elif variant == "direction_sound_offset_yes":
        bar2_body = """
      <direction><sound tempo="60"><offset sound="yes">8</offset></sound></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>3</fret></technical></notations></note>
"""
    elif variant == "direction_offset_yes_sound":
        bar2_body = """
      <direction><offset sound="yes">8</offset><sound tempo="60"/></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>3</fret></technical></notations></note>
"""
    elif variant == "direct_q6_sound":
        bar2_body = """
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <sound tempo="60"/>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>3</fret></technical></notations></note>
"""
    elif variant == "standalone_sound_offset_no":
        bar2_body = """
      <sound tempo="60"><offset sound="no">8</offset></sound>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><notations><technical><string>1</string><fret>3</fret></technical></notations></note>
"""
    else:
        raise AssertionError(f"Unknown variant {variant}")

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <sound tempo="120"/>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">{bar2_body}</measure>
    <measure number="3">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration><notations><technical><string>1</string><fret>5</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""


def test_musicxml_sound_nested_offset_4way_equivalence_and_sound_no(tmp_path: Path):
    variants = [
        "standalone_sound_offset_yes",
        "standalone_sound_offset_default",
        "direction_sound_offset_yes",
        "direction_offset_yes_sound",
        "direct_q6_sound",
    ]
    parsed = {}
    for v in variants:
        p = tmp_path / f"{v}.musicxml"
        p.write_text(_build_3bar_tempo_switch_xml(v), encoding="utf-8")
        parsed[v] = parse_musicxml(p)

    ref = parsed["direct_q6_sound"]
    assert ref.tempo_events == [(0.0, 120.0), (6.0, 60.0)]
    assert ref.bars[1].t0 == pytest.approx(2.0)
    assert ref.bars[1].t1 == pytest.approx(5.0)
    assert ref.bars[2].t0 == pytest.approx(5.0)
    assert ref.bars[2].t1 == pytest.approx(9.0)
    assert ref.notes[2].t0 == pytest.approx(3.0)  # Bar 2 beat 3 note G4

    for v in variants:
        s = parsed[v]
        assert s.tempo_events == ref.tempo_events, f"{v}: tempo_events={s.tempo_events} != {ref.tempo_events}"
        for b_ref, b_cur in zip(ref.bars, s.bars):
            assert b_cur.t0 == pytest.approx(b_ref.t0), f"{v} bar {b_cur.bar} t0 mismatch"
            assert b_cur.t1 == pytest.approx(b_ref.t1), f"{v} bar {b_cur.bar} t1 mismatch"
        for n_ref, n_cur in zip(ref.notes, s.notes):
            assert n_cur.t0 == pytest.approx(n_ref.t0), f"{v} note {n_cur.idx} t0 mismatch"
            assert n_cur.t1 == pytest.approx(n_ref.t1), f"{v} note {n_cur.idx} t1 mismatch"

    # Explicit sound="no" inside <sound><offset sound="no"> MUST NOT shift playback timing (switches at q=4.0!)
    p_no = tmp_path / "standalone_sound_offset_no.musicxml"
    p_no.write_text(_build_3bar_tempo_switch_xml("standalone_sound_offset_no"), encoding="utf-8")
    s_no = parse_musicxml(p_no)
    assert s_no.tempo_events == [(0.0, 120.0), (4.0, 60.0)]
    assert s_no.bars[1].t0 == pytest.approx(2.0)
    assert s_no.bars[1].t1 == pytest.approx(6.0)
    assert s_no.bars[2].t1 == pytest.approx(10.0)


# =============================================================================
# 3. Unified Bend Engine (0.25-3.0 Steps / 1-6 Semitones + Fail-Fast Limits)
# =============================================================================


def test_unified_bend_engine_constants_labels_and_validation():
    from guitar_solo_visualizer.theory.chords import (
        MAX_BEND_SEMITONES,
        MAX_BEND_VAL,
        bend_card_label,
        bend_semitones,
        bend_steps,
        bend_tab_label,
        validate_bend_semitones,
        validate_bend_val,
    )
    assert MAX_BEND_SEMITONES == 6
    assert MAX_BEND_VAL == 300

    cases = [
        (25, 0.25, 0, "¼", "1/4-Step Bend", "1/4音推弦"),
        (50, 0.5, 1, "½", "Half Bend", "半推落点"),
        (100, 1.0, 2, "full", "Full Bend", "全推落点"),
        (150, 1.5, 3, "1½", "1.5-Step Bend", "1.5音巨推"),
        (200, 2.0, 4, "2", "2-Step Bend", "2音巨推"),
        (250, 2.5, 5, "2½", "2.5-Step Bend", "2.5音巨推"),
        (300, 3.0, 6, "3", "3-Step Bend", "3音巨推"),
    ]
    for bv, exp_steps, exp_semi, exp_tab, exp_en, exp_zh in cases:
        assert validate_bend_val(bv) == bv
        assert bend_steps(bv) == pytest.approx(exp_steps)
        assert bend_semitones(bv) == exp_semi
        assert bend_tab_label(bv) == exp_tab
        assert bend_card_label(bv, language="en") == exp_en
        assert bend_card_label(bv, language="zh") == exp_zh

    for bad_bv in (-1, -50, 301, 350, 650):
        with pytest.raises(ValueError):
            validate_bend_val(bad_bv)
    for bad_semi in (-0.5, -2.0, 6.5, 7.0, 12.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate_bend_semitones(bad_semi)


def test_bend_3_and_4_semitone_unity_across_cards_tab_fretboard(tmp_path: Path):
    from guitar_solo_visualizer.theory.chords import bend_tab_label
    """
    A4 (S1F5) + 3-semitone (1.5-step -> C5), A4 + 4-semitone (2-step -> C#5),
    B4 (S1F7) + 4-semitone (2-step -> D#5), and A4 + 6-semitone (3-step -> D#5):
    Card 3, TAB, Fretboard, and tab summary MUST be 100% consistent.
    """
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <sound tempo="120"/>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>5</fret><bend><bend-alter>3</bend-alter></bend></technical></notations>
      </note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>5</fret><bend><bend-alter>4</bend-alter></bend></technical></notations>
      </note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>7</fret><bend><bend-alter>4</bend-alter></bend></technical></notations>
      </note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>5</fret><bend><bend-alter>6</bend-alter></bend></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "big_bends.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)
    assert [n.bend_val for n in song.notes] == [150, 200, 200, 300]

    summary = format_tab_summary(song)
    assert "bend+3st" in summary and "bend+4st" in summary and "bend+6st" in summary

    data = song.to_dict()
    theme = get_theme("dark_souls")
    phrases = [{
        "t0": 0.0, "t1": 2.0, "bar_start": 1, "bar_end": 1,
        "backing": "A", "b_root": "A", "b_mode": "maj", "deg_sub": "I",
        "accent_k": "gold", "target_fret": 6.0,
    }]

    expected = [
        (0, 0.15, "b3", "A4→C5", "1.5-Step Bend", "1½"),
        (1, 0.65, "3", "A4→C#5", "2-Step Bend", "2"),
        (2, 1.15, "#11", "B4→D#5", "2-Step Bend", "2"),
        (3, 1.65, "#11", "A4→D#5", "3-Step Bend", "3"),
    ]
    for idx, t_eval, exp_deg, exp_arrow, exp_lbl_en, exp_tab_lbl in expected:
        n = data["notes"][idx]
        ld = get_realtime_landing_display(
            t_eval, data, phrases, n, 1.0, None, theme, language="en", use_ascii_arrow=False,
        )
        assert ld is not None
        assert ld[0] == exp_deg, f"Note {idx}: Card 3 degree {ld[0]!r} != {exp_deg!r}"
        assert exp_arrow in ld[1], f"Note {idx}: Card 3 arrow {exp_arrow!r} missing from {ld[1]!r}"
        assert exp_lbl_en in ld[1], f"Note {idx}: Card 3 label {exp_lbl_en!r} missing from {ld[1]!r}"
        assert bend_tab_label(n["bend_val"]) == exp_tab_lbl


def test_illegal_bend_values_fail_fast_in_musicxml_and_gp8(tmp_path: Path):
    # MusicXML negative bend-alter
    xml_neg = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>
<part id="P1"><measure number="1"><attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>16</duration>
<notations><technical><string>1</string><fret>5</fret><bend><bend-alter>-2</bend-alter></bend></technical></notations></note>
</measure></part></score-partwise>"""
    p_neg = tmp_path / "neg_bend.musicxml"
    p_neg.write_text(xml_neg, encoding="utf-8")
    with pytest.raises(ValueError, match="bend"):
        parse_musicxml(p_neg)

    # MusicXML > 6 semitones (> 3 steps)
    xml_big = xml_neg.replace("<bend-alter>-2</bend-alter>", "<bend-alter>7</bend-alter>")
    p_big = tmp_path / "huge_bend.musicxml"
    p_big.write_text(xml_big, encoding="utf-8")
    with pytest.raises(ValueError, match="bend"):
        parse_musicxml(p_big)

    # GP8 BendDestinationValue > 300 (e.g. 650) or negative (-50)
    for bad_val in ("-50", "350", "650"):
        gpif = f"""<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>BadBend</Title><Artist>Test</Artist></Score>
  <MasterTrack><Tracks>0</Tracks></MasterTrack>
  <Tracks><Track id="0"><Name>Guitar</Name><Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property></Properties></Track></Tracks>
  <MasterBars><MasterBar><Time>4/4</Time><Bars>0</Bars></MasterBar></MasterBars>
  <Bars><Bar id="0"><Voices>0</Voices></Bar></Bars>
  <Voices><Voice id="0"><Beats>0</Beats></Voice></Voices>
  <Beats><Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat></Beats>
  <Rhythms><Rhythm id="0"><NoteValue>Whole</NoteValue></Rhythm></Rhythms>
  <Notes><Note id="0"><Properties>
    <Property name="String"><String>5</String></Property>
    <Property name="Fret"><Fret>5</Fret></Property>
    <Property name="Bended"><Enable/></Property>
    <Property name="BendDestinationValue"><Float>{bad_val}</Float></Property>
  </Properties></Note></Notes>
</GPIF>"""
        gp_path = tmp_path / f"bad_bend_{bad_val}.gp"
        with zipfile.ZipFile(gp_path, "w") as zf:
            zf.writestr("Content/score.gpif", gpif)
        with pytest.raises(ValueError, match="bend|Bend"):
            parse_gp8(gp_path)


# =============================================================================
# 4. analysis.py True Beat-Unit Conversion (Pickup Bars & Compound Meters)
# =============================================================================


def _make_song_with_bars(bars: list[BarEvent], bpm: float = 120.0) -> SongData:
    from guitar_solo_visualizer.alignment.tempo import TempoMap

    tmap = TempoMap(default_bpm=bpm)
    hydrated: list[BarEvent] = []
    for b in bars:
        hydrated.append(
            BarEvent(
                bar=b.bar,
                time_sig=b.time_sig,
                q0=b.q0,
                q1=b.q1,
                t0=float(tmap.q_to_clip_t(b.q0)),
                t1=float(tmap.q_to_clip_t(b.q1)),
                chord_hint=b.chord_hint,
                chord_events=b.chord_events,
            )
        )
    return SongData(
        title="MeterTest",
        artist="Test",
        key_label="C",
        bpm=bpm,
        tuning_name="E Standard",
        tuning_strings=["E", "B", "G", "D", "A", "E"],
        tuning_by_str={6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64},
        clip_duration=hydrated[-1].t1,
        bars=hydrated,
        notes=[],
        tempo_map=tmap,
    )


def test_analysis_beat_units_on_4_4_pickup_6_8_12_8_and_full_bars():
    # Bar 1: 4/4 half-beat pickup (0.5 quarter notes => actual_beats = 0.5, legal range [1.0, 1.5])
    # Bar 2: 4/4 full bar (4.0 quarter notes => actual_beats = 4.0, legal range [1.0, 5.0])
    # Bar 3: 6/8 full bar (3.0 quarter notes => unit_q=0.5, actual_beats = 6.0, legal range [1.0, 7.0])
    # Bar 4: 12/8 full bar (6.0 quarter notes => unit_q=0.5, actual_beats = 12.0, legal range [1.0, 13.0])
    song = _make_song_with_bars([
        BarEvent(bar=1, time_sig="4/4", q0=0.0, q1=0.5, t0=0.0, t1=0.25, chord_hint="C"),
        BarEvent(bar=2, time_sig="4/4", q0=0.5, q1=4.5, t0=0.25, t1=2.25, chord_hint="G"),
        BarEvent(bar=3, time_sig="6/8", q0=4.5, q1=7.5, t0=2.25, t1=3.75, chord_hint="Am"),
        BarEvent(bar=4, time_sig="12/8", q0=7.5, q1=13.5, t0=3.75, t1=6.75, chord_hint="F"),
    ])

    payload = {
        "phrases": [
            # Exact sub-beat inside 0.5q pickup bar: [1.0, 1.25) -> MUST map to q=[0.0, 0.25), NOT 0.03125!
            {"bar_start": 1, "bar_end": 1, "beat_start": 1.0, "beat_end": 1.25, "backing_chord": "Em"},
            # Full 4/4 bar beats [3.0, 5.0) -> q=[2.5, 4.5)
            {"bar_start": 2, "bar_end": 2, "beat_start": 3.0, "beat_end": 5.0, "backing_chord": "D"},
            # 6/8 beats [4.0, 7.0) (unit_q=0.5) -> q=[4.5 + 1.5, 4.5 + 3.0) = [6.0, 7.5)
            {"bar_start": 3, "bar_end": 3, "beat_start": 4.0, "beat_end": 7.0, "backing_chord": "C"},
            # 12/8 beats [7.0, 13.0) (unit_q=0.5) -> q=[7.5 + 3.0, 7.5 + 6.0) = [10.5, 13.5)
            {"bar_start": 4, "bar_end": 4, "beat_start": 7.0, "beat_end": 13.0, "backing_chord": "G7"},
        ]
    }
    rep = load_analysis_for_song(song, raw_text=json.dumps(payload), language="en")
    assert not rep.used_full_fallback
    assert rep.warnings == []

    by_chord = {p.b_chord: p for p in rep.phrases if p.b_chord in {"Em", "D", "G7"}}
    assert by_chord["Em"].q0 == pytest.approx(0.0)
    assert by_chord["Em"].q1 == pytest.approx(0.25)
    assert by_chord["Em"].t0 == pytest.approx(0.0)
    assert by_chord["Em"].t1 == pytest.approx(0.125)

    assert by_chord["D"].q0 == pytest.approx(2.5)
    assert by_chord["D"].q1 == pytest.approx(4.5)

    bar3_c = [p for p in rep.phrases if p.bar_start == 3 and p.b_chord == "C"][0]
    assert bar3_c.q0 == pytest.approx(6.0)
    assert bar3_c.q1 == pytest.approx(7.5)

    assert by_chord["G7"].q0 == pytest.approx(10.5)
    assert by_chord["G7"].q1 == pytest.approx(13.5)

    # Partial clamp on 0.5q pickup bar: beat_end=2.0 exceeds actual max 1.5 -> clamped to 1.5 WITH warning!
    rep_clamp = load_analysis_for_song(
        song,
        raw_text=json.dumps({"phrases": [{"bar_start": 1, "bar_end": 1, "beat_start": 1.0, "beat_end": 2.0, "backing_chord": "Em"}]}),
        language="en",
    )
    assert any("1.5" in w and "clamped" in w.lower() for w in rep_clamp.warnings)
    em_clamped = [p for p in rep_clamp.phrases if p.b_chord == "Em"][0]
    assert em_clamped.q0 == pytest.approx(0.0)
    assert em_clamped.q1 == pytest.approx(0.5)

    # Completely out-of-bounds on 0.5q pickup bar: beat_start=1.6 >= 1.5 -> discarded with warning!
    rep_oob = load_analysis_for_song(
        song,
        raw_text=json.dumps({
            "phrases": [
                {"bar_start": 1, "bar_end": 1, "beat_start": 1.6, "beat_end": 2.0, "backing_chord": "Em"},
                {"bar_start": 2, "bar_end": 2, "backing_chord": "G"},
            ]
        }),
        language="en",
    )
    assert any("discarded" in w.lower() and "1.5" in w for w in rep_oob.warnings)
    assert not any(p.b_chord == "Em" for p in rep_oob.phrases)


# =============================================================================
# 5. apply_analysis_to_song Refreshes NoteEvent.pitch_name & Fretboard/Card Spelling
# =============================================================================


def test_apply_analysis_key_override_refreshes_pitch_name_and_ui_spelling(tmp_path: Path):
    # G major score (use_flats=False) containing MIDI 70 (A#4 -> Bb4) and MIDI 58 (A#3 -> Bb3)
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <sound tempo="120"/>
      <note><pitch><step>A</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>1</string><fret>6</fret></technical></notations>
      </note>
      <note><pitch><step>A</step><alter>1</alter><octave>3</octave></pitch><duration>8</duration>
        <notations><technical><string>3</string><fret>3</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "g_to_ab.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)
    assert song.key_label == "G"
    assert song.use_flats is False
    assert [n.pitch_name for n in song.notes] == ["A#4", "A#3"]

    # Override key to Ab (flat key) via analysis.json
    analysis_json = json.dumps({
        "key": "Ab",
        "phrases": [{"bar_start": 1, "bar_end": 1, "backing_chord": "Ab"}],
    })
    rep = load_analysis_for_song(song, raw_text=analysis_json, language="en")
    enriched = apply_analysis_to_song(song, rep)

    assert enriched.key_label == "Ab"
    assert enriched.use_flats is True
    assert [n.pitch_name for n in enriched.notes] == ["Bb4", "Bb3"]

    # Card 3 must display Bb4 (never A#4!)
    data = enriched.to_dict()
    theme = get_theme("dark_souls")
    phrases = [{
        "t0": 0.0, "t1": 2.0, "bar_start": 1, "bar_end": 1,
        "backing": "Ab", "b_root": "Ab", "b_mode": "maj", "deg_sub": "I",
        "accent_k": "cyan", "target_fret": 5.0,
    }]
    ld = get_realtime_landing_display(
        0.2, data, phrases, data["notes"][0], 1.0, None, theme, language="en",
    )
    assert ld is not None
    assert "Bb4" in ld[1] and "A#4" not in ld[1]

    # Reverse direction: override flat song to sharp key "A"
    rep_sharp = load_analysis_for_song(
        enriched,
        raw_text=json.dumps({"key": "A", "phrases": [{"bar_start": 1, "bar_end": 1, "backing_chord": "A"}]}),
        language="en",
    )
    back_sharp = apply_analysis_to_song(enriched, rep_sharp)
    assert back_sharp.use_flats is False
    assert [n.pitch_name for n in back_sharp.notes] == ["A#4", "A#3"]


# =============================================================================
# 6. Font Open-Source License Attribution & Beat-Unit Documentation Accuracy
# =============================================================================


def test_font_license_attribution_and_beat_unit_docs():
    readme_en = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (REPO_ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    arch_md = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    schema_txt = (REPO_ROOT / "configs" / "analysis.schema.json").read_text(encoding="utf-8")
    prompt_txt = (REPO_ROOT / "prompts" / "analysis_prompt.md").read_text(encoding="utf-8")

    # DejaVu MUST NOT be lumped inside a SIL OFL parenthetical
    for name, txt in [("README.md", readme_en), ("README.zh-CN.md", readme_zh)]:
        assert not re.search(r"SIL OFL[^.\n。()（）]*[（(][^)\n）]*DejaVu", txt), (
            f"{name} incorrectly lists DejaVu under SIL OFL!"
        )
        assert "Bitstream Vera" in txt, f"{name} must attribute DejaVu to Bitstream Vera / Arev / Public Domain"
        assert "DejaVu" in txt

    # Explicitly document that no font binaries are bundled
    assert re.search(r"no font binaries|does not bundle.*font", readme_en, flags=re.IGNORECASE)
    assert re.search(r"不内置.*字体|不包含.*字体二进制|未随仓分发字体", readme_zh)
    assert "Bitstream Vera" in arch_md

    # Schema & prompt must document beat_start/beat_end units explicitly
    assert "denominator" in schema_txt.lower() or "time signature" in schema_txt.lower()
    assert "pickup" in schema_txt.lower() or "anacrusis" in schema_txt.lower()
    assert "beat_start" in prompt_txt and "beat_end" in prompt_txt
