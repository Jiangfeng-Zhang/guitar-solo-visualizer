"""V14 public regression tests covering all 6 structural root causes."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.analysis import apply_analysis_to_song, format_tab_summary, load_analysis_for_song
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.parsers.gp8 import parse_gp8
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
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
    build_ashen_fretboard_texture,
    build_background,
    make_glow_sprite,
)
from guitar_solo_visualizer.themes import get_theme
from guitar_solo_visualizer.theory.chords import (
    DEFAULT_TUNING_BY_STR,
    get_position_chord_tones,
    interval_for,
    parse_chord_symbol,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "examples" / "minimal_demo"


# ---------------------------------------------------------------------------
# 1. Exact Rational MusicXML <divisions> & Duration Equivalence
# ---------------------------------------------------------------------------
def _make_divisions_equiv_xml(div_str: str, q_dur_units: list[str], bar2_offset_units: str) -> str:
    """Build a 2-bar 4/4 @ 120 BPM score parameterized by exact division units."""
    # Bar 1: four equal notes summing to 4.0q (each 1.0q) + harmony offset at beat 3 (2.0q) + backup/forward
    d1, d2, d3, d4 = q_dur_units
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Fractional Divisions Equiv</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>{div_str}</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>G</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>{d1}</duration>
        <notations><technical><string>3</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>{d2}</duration>
        <notations><technical><string>2</string><fret>0</fret></technical></notations></note>
      <harmony><root><root-step>D</root-step></root><kind>dominant</kind></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>{d3}</duration>
        <notations><technical><string>2</string><fret>3</fret></technical></notations></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>{d4}</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <harmony><root><root-step>G</root-step></root><kind>major</kind><offset>{bar2_offset_units}</offset></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>{d1}</duration>
        <notations><technical><string>1</string><fret>0</fret></technical></notations></note>
      <backup><duration>{d1}</duration></backup>
      <forward><duration>{d1}</duration></forward>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>{d2}</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>{d3}</duration>
        <notations><technical><string>1</string><fret>7</fret></technical></notations></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>{d4}</duration>
        <notations><technical><string>1</string><fret>10</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""


def test_musicxml_fractional_divisions_exact_rational_equivalence(tmp_path: Path):
    """Fractional <divisions> (1.5, 2.5) must produce bit-for-bit identical barlines, note timings, chord offsets, and rendered frames as integer divisions (2, 4)."""
    specs = {
        "div_2": ("2", ["2", "2", "2", "2"], "4"),
        "div_4": ("4", ["4", "4", "4", "4"], "8"),
        "div_1_5": ("1.5", ["1.5", "1.5", "1.5", "1.5"], "3"),
        "div_2_5": ("2.5", ["2.5", "2.5", "2.5", "2.5"], "5"),
    }
    songs = {}
    for key, (d_str, durs, off_s) in specs.items():
        p = tmp_path / f"{key}.musicxml"
        p.write_text(_make_divisions_equiv_xml(d_str, durs, off_s), encoding="utf-8")
        songs[key] = parse_musicxml(p)

    ref = songs["div_4"]
    assert len(ref.bars) == 2 and len(ref.notes) == 8
    assert ref.bars[0].q1 == pytest.approx(4.0, abs=1e-12)
    assert ref.bars[1].t0 == pytest.approx(2.0, abs=1e-12)
    assert ref.bars[1].chord_events[1]["q"] == pytest.approx(6.0, abs=1e-12)

    for key in ("div_2", "div_1_5", "div_2_5"):
        s = songs[key]
        assert len(s.bars) == len(ref.bars)
        assert len(s.notes) == len(ref.notes)
        for b_ref, b_cur in zip(ref.bars, s.bars):
            assert b_cur.q0 == pytest.approx(b_ref.q0, abs=1e-12), f"{key} bar {b_cur.bar} q0 mismatch"
            assert b_cur.q1 == pytest.approx(b_ref.q1, abs=1e-12), f"{key} bar {b_cur.bar} q1 mismatch"
            assert b_cur.t0 == pytest.approx(b_ref.t0, abs=1e-12), f"{key} bar {b_cur.bar} t0 mismatch"
            assert b_cur.t1 == pytest.approx(b_ref.t1, abs=1e-12), f"{key} bar {b_cur.bar} t1 mismatch"
            assert b_cur.chord_events == b_ref.chord_events, f"{key} bar {b_cur.bar} chords mismatch"
        for n_ref, n_cur in zip(ref.notes, s.notes):
            assert n_cur.q0 == pytest.approx(n_ref.q0, abs=1e-12), f"{key} note {n_cur.idx} q0 mismatch"
            assert n_cur.q1 == pytest.approx(n_ref.q1, abs=1e-12), f"{key} note {n_cur.idx} q1 mismatch"
            assert n_cur.t0 == pytest.approx(n_ref.t0, abs=1e-12), f"{key} note {n_cur.idx} t0 mismatch"
            assert n_cur.t1 == pytest.approx(n_ref.t1, abs=1e-12), f"{key} note {n_cur.idx} t1 mismatch"

    # Also verify rendered preview frame pixels are 100% identical between divisions=1.5 and divisions=4!
    from guitar_solo_visualizer.config import RenderConfig
    from guitar_solo_visualizer.renderer.engine import prepare_render_state, render_frame

    rendered_frames = {}
    for key in ("div_4", "div_1_5", "div_2_5"):
        cfg = RenderConfig(
            video=str(DEMO_DIR / "demo_video.mp4"),
            tab=str(tmp_path / f"{key}.musicxml"),
            theme="dark_souls",
            resolution="720p",
            fps=30,
            workers=1,
            float_3d=False,
            intro_3d=False,
            outro_3d=False,
            live_badge="DEMO",
        )
        st = prepare_render_state(cfg)
        try:
            fnt = load_font_bundle(st.scale, is_light=False)
            rendered_frames[key] = render_frame(45, st, fnt, None, 30)  # t = 1.5s (inside Bar 1 beat 4)
        finally:
            if st.temp_dir and st.temp_dir.exists():
                import shutil
                shutil.rmtree(st.temp_dir, ignore_errors=True)
    assert np.array_equal(rendered_frames["div_1_5"], rendered_frames["div_4"]), "Rendered frame diverged for divisions=1.5 vs 4"
    assert np.array_equal(rendered_frames["div_2_5"], rendered_frames["div_4"]), "Rendered frame diverged for divisions=2.5 vs 4"

    # Also verify exact non-integer note duration under divisions=1.5 (duration=3 -> 2.0q, duration=6 -> 4.0q, NO false pickup!)
    xml_6 = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1.5</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>6</duration>
        <notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>6</duration>
        <notations><technical><string>1</string><fret>5</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p6 = tmp_path / "div15_whole.musicxml"
    p6.write_text(xml_6, encoding="utf-8")
    s6 = parse_musicxml(p6)
    assert s6.bars[0].q1 == pytest.approx(4.0, abs=1e-12)
    assert s6.bars[1].t0 == pytest.approx(2.0, abs=1e-12)
    assert s6.notes[1].t0 == pytest.approx(2.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Dynamic Mid-Song Tuning Changes & Multi-Staff Tuning Isolation
# ---------------------------------------------------------------------------
def _staff_details_xml(low6_step: str, low6_oct: int = 2, staff_attr: str = "") -> str:
    return f"""<staff-details{staff_attr}>
      <staff-lines>6</staff-lines>
      <staff-tuning line="1"><tuning-step>{low6_step}</tuning-step><tuning-octave>{low6_oct}</tuning-octave></staff-tuning>
      <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
      <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
      <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
      <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
      <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
    </staff-details>"""


def _make_retune_xml(bar1_low6: str, bar2_low6: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Mid-Song Retune</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        {_staff_details_xml(bar1_low6)}
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{bar1_low6}</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes>
        {_staff_details_xml(bar2_low6)}
      </attributes>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{bar2_low6}</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""


def test_musicxml_dynamic_mid_song_tuning_and_multi_staff_isolation(tmp_path: Path):
    """Mid-song retuning (E->Drop D, Drop D->E, constant Drop D) updates note MIDI/pitch, SongData timeline, and rendered fretboard labels + chord tones; multi-staff tunings stay isolated."""
    p_e_to_d = tmp_path / "e_to_drop_d.musicxml"
    p_e_to_d.write_text(_make_retune_xml("E", "D"), encoding="utf-8")
    p_d_to_e = tmp_path / "drop_d_to_e.musicxml"
    p_d_to_e.write_text(_make_retune_xml("D", "E"), encoding="utf-8")
    p_const_d = tmp_path / "const_drop_d.musicxml"
    p_const_d.write_text(_make_retune_xml("D", "D"), encoding="utf-8")

    s_ed = parse_musicxml(p_e_to_d)
    s_de = parse_musicxml(p_d_to_e)
    s_dd = parse_musicxml(p_const_d)

    # 1) E Standard -> Drop D
    assert (s_ed.notes[0].midi, s_ed.notes[0].pitch_name) == (40, "E2")
    assert (s_ed.notes[1].midi, s_ed.notes[1].pitch_name) == (38, "D2")
    assert s_ed.tuning_by_str[6] == 40
    assert s_ed.tuning_at_quarter(0.5)[6] == 40
    assert s_ed.tuning_at_quarter(4.5)[6] == 38
    assert s_ed.tuning_at_time(0.5)[6] == 40
    assert s_ed.tuning_at_time(2.5)[6] == 38
    assert len(s_ed.tuning_events) == 2
    assert "[Tuning: Drop D (D A D G B E)]" in format_tab_summary(s_ed)

    # 2) Drop D -> E Standard
    assert (s_de.notes[0].midi, s_de.notes[0].pitch_name) == (38, "D2")
    assert (s_de.notes[1].midi, s_de.notes[1].pitch_name) == (40, "E2")
    assert s_de.tuning_at_time(0.5)[6] == 38
    assert s_de.tuning_at_time(2.5)[6] == 40

    # 3) Rendered fretboard at Bar 2 (t=2.5s) in E->Drop D matches constant Drop D (both string-6 label AND chord-tone positions!)
    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(80, theme["cyan"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    bg_f32 = build_background(1080, 1920, theme)
    fb_w = (MX_R - 14) - (MX_L + 46)
    fb_h = (FB_Y1 - 54) - (FB_Y0 + 16)
    ebony = build_ashen_fretboard_texture(fb_w, fb_h, 1.0, theme)

    def _render_fb(song_obj, t_sec: float) -> np.ndarray:
        rep = load_analysis_for_song(song_obj, None, language="en")
        data = apply_analysis_to_song(song_obj, rep).to_dict()
        raw_phs = [
            {"t0": p["t0"], "t1": p["t1"], "backing": p["b_chord"], "deg_sub": p["roman"], "b_root": p["b_root"], "b_mode": p["b_mode"], "target_fret": 4.0, "accent_k": "cyan", "edge_mode": "seq"}
            for p in data["phrases"]
        ]
        phs = build_phrases_with_patterns(raw_phs, data["notes"], use_1=False, use_flats=False)
        ph_i = 0 if t_sec < 2.0 else 1
        img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
        c = bg_f32.copy()
        draw_fretboard(
            img, c, ebony, glows, fonts, theme, 1.0, t_sec, 0.2, data, phs, ph_i, phs[ph_i],
            None, 0.0, 5.0, 10.0, 1.0, 7.0, show_chord_tones=True, show_pattern_constellation=False, intro_enabled=False,
        )
        u = np.asarray(img, dtype=np.float32) / 255.0
        a = u[:, :, 3:4]
        return (np.clip(c * (1.0 - a) + u[:, :, :3] * a, 0.0, 1.0) * 255.0).astype(np.uint8)

    arr_ed_b1 = _render_fb(s_ed, 0.5)
    arr_ed_b2 = _render_fb(s_ed, 2.5)
    arr_dd_b2 = _render_fb(s_dd, 2.5)
    # Bar 2 of E->Drop D MUST differ from Bar 1 (E Standard) on string-6 tuning label AND string-6 chord tones,
    # and MUST match Bar 2 of constant Drop D!
    y_s6 = int(round((FB_Y0 + 16) + 28.0 + 5.0 * ((fb_h - 56.0) / 5.0)))
    lbl_b1 = arr_ed_b1[y_s6 - 14 : y_s6 + 14, MX_L : MX_L + 44]
    lbl_b2 = arr_ed_b2[y_s6 - 14 : y_s6 + 14, MX_L : MX_L + 44]
    lbl_dd = arr_dd_b2[y_s6 - 14 : y_s6 + 14, MX_L : MX_L + 44]
    assert int(np.max(np.abs(lbl_b2.astype(np.int16) - lbl_b1.astype(np.int16)))) > 30, "String-6 tuning label did not switch from E2 to D2!"
    assert int(np.max(np.abs(lbl_b2.astype(np.int16) - lbl_dd.astype(np.int16)))) == 0, "Retuned Bar 2 label differs from constant Drop D!"

    # String-6 chord tone region (frets 1..7) must match constant Drop D identically
    fb_x0 = MX_L + 46
    s6_row_b1 = arr_ed_b1[y_s6 - 16 : y_s6 + 16, fb_x0 + 20 : fb_x0 + 500]
    s6_row_b2 = arr_ed_b2[y_s6 - 16 : y_s6 + 16, fb_x0 + 20 : fb_x0 + 500]
    s6_row_dd = arr_dd_b2[y_s6 - 16 : y_s6 + 16, fb_x0 + 20 : fb_x0 + 500]
    assert int(np.max(np.abs(s6_row_b2.astype(np.int16) - s6_row_b1.astype(np.int16)))) > 30
    assert int(np.max(np.abs(s6_row_b2.astype(np.int16) - s6_row_dd.astype(np.int16)))) == 0

    # 4) Multi-staff tuning isolation (sequential non-overlapping bars): Staff 1 = E Standard (Bar 1), Staff 2 = Drop D (Bar 2)
    xml_multi_staff = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>DualStaff</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        {_staff_details_xml("E", 2, ' number="1"')}
        {_staff_details_xml("D", 2, ' number="2"')}
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_ms = tmp_path / "multi_staff.musicxml"
    p_ms.write_text(xml_multi_staff, encoding="utf-8")
    s_ms = parse_musicxml(p_ms)
    midis = sorted(n.midi for n in s_ms.notes)
    assert midis == [38, 40], f"Expected isolated staff tunings [38 (D2), 40 (E2)], got {midis}"
    assert s_ms.tuning_at_quarter(0.5)[6] == 40
    assert s_ms.tuning_at_quarter(4.5)[6] == 38


# ---------------------------------------------------------------------------
# 3. Local Sub-Bar Explicit Harmony Override Preserves Uncovered Beats
# ---------------------------------------------------------------------------
def test_analysis_local_sub_bar_override_preserves_uncovered_beats():
    """Explicit sub-bar analysis overrides carve ONLY their exact [beat_start, beat_end) interval, keeping score harmony on uncovered beats."""
    song = parse_musicxml(DEMO_DIR / "demo_solo.musicxml")
    # Bar 1 = G [0, 4q), Bar 2 = Em7 [4, 8q), Bar 3 = Cadd9 [8, 12q), Bar 4 = D7 [12, 16q)

    # Case A: Single-bar mid-bar override (Bar 1 beat 3..4 -> Am7)
    ov_a = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 3, "beat_end": 4, "backing_chord": "Am7", "tip_text": "Beat 3 substitute"}
        ]
    })
    rep_a = load_analysis_for_song(song, raw_text=ov_a, language="en")
    assert rep_a.used_full_fallback is False
    b1_segs = [p for p in rep_a.phrases if p.q0 < 4.0 - 1e-6]
    assert [(p.b_chord, round(p.q0, 3), round(p.q1, 3)) for p in b1_segs] == [
        ("G", 0.0, 2.0),
        ("Am7", 2.0, 3.0),
        ("G", 3.0, 4.0),
    ]
    # Uncovered Bars 2-4 retain original score chords
    rest_chords = [p.b_chord for p in rep_a.phrases if p.q0 >= 4.0 - 1e-6]
    assert rest_chords == ["Em7", "Cadd9", "D7"]

    # Case B: Multiple local overrides inside Bar 1 ([1, 2) -> D, [3, 4) -> Em)
    ov_b = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 1, "beat_end": 2, "backing_chord": "D", "tip_text": "Beat 1"},
            {"bar_start": 1, "bar_end": 1, "beat_start": 3, "beat_end": 4, "backing_chord": "Em", "tip_text": "Beat 3"},
        ]
    })
    rep_b = load_analysis_for_song(song, raw_text=ov_b, language="en")
    b1_segs_b = [p for p in rep_b.phrases if p.q0 < 4.0 - 1e-6]
    assert [(p.b_chord, round(p.q0, 3), round(p.q1, 3)) for p in b1_segs_b] == [
        ("D", 0.0, 1.0),
        ("G", 1.0, 2.0),
        ("Em", 2.0, 3.0),
        ("G", 3.0, 4.0),
    ]

    # Case C: Cross-barline override (Bar 1 beat 3 -> Bar 2 beat 3 -> Am7)
    ov_c = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 2, "beat_start": 3, "beat_end": 3, "backing_chord": "Am7", "tip_text": "Cross barline"}
        ]
    })
    rep_c = load_analysis_for_song(song, raw_text=ov_c, language="en")
    b12_segs = [p for p in rep_c.phrases if p.q0 < 8.0 - 1e-6]
    assert [(p.b_chord, round(p.q0, 3), round(p.q1, 3)) for p in b12_segs] == [
        ("G", 0.0, 2.0),
        ("Am7", 2.0, 6.0),
        ("Em7", 6.0, 8.0),
    ]


# ---------------------------------------------------------------------------
# 4. Complete Fallback Metadata Contract (Empty phrases / Empty dict objects)
# ---------------------------------------------------------------------------
def test_analysis_full_fallback_discards_untrusted_key_and_metadata():
    """On full fallback (0 valid phrases), untrusted top-level key/title/artist MUST be discarded; valid phrases keep explicit key."""
    song = parse_musicxml(DEMO_DIR / "demo_solo.musicxml")
    assert song.key_label == "G"

    for payload_str in (
        '{"key": "Db", "title": "WrongTitle", "phrases": []}',
        '{"key": "Db", "title": "WrongTitle", "phrases": [{}]}',
    ):
        rep = load_analysis_for_song(song, raw_text=payload_str, language="en")
        assert rep.used_full_fallback is True
        assert rep.key is None, f"Untrusted key leaked on full fallback: {rep.key}"
        assert rep.title is None, f"Untrusted title leaked on full fallback: {rep.title}"
        assert rep.warnings
        enriched = apply_analysis_to_song(song, rep)
        assert enriched.key_label == "G"
        assert enriched.title == song.title

    # Valid phrases preserve explicit key
    valid_payload = '{"key": "Eb", "phrases": [{"bar_start": 1, "bar_end": 4, "backing_chord": "Eb", "tip_text": "Valid"}]}'
    rep_ok = load_analysis_for_song(song, raw_text=valid_payload, language="en")
    assert rep_ok.used_full_fallback is False
    assert rep_ok.key == "Eb"
    assert apply_analysis_to_song(song, rep_ok).key_label == "Eb"


# ---------------------------------------------------------------------------
# 5. Unified Altered Degree Labels Across Card 3 & Fretboard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "chord_sym,pitch_name,midi,expected_deg",
    [
        ("B(b5)", "F4", 65, "b5"),
        ("C(b5)", "F#4", 66, "b5"),
        ("C(#5)", "G#4", 68, "#5"),
        ("G7(b9)", "Ab4", 68, "b9"),
        ("G7(#9)", "A#4", 70, "#9"),
        ("Cmaj7(#11)", "F#4", 66, "#11"),
        ("G7(b13)", "Eb4", 63, "b13"),
        ("Cadd2", "D4", 62, "2"),
        ("Cadd4", "F4", 65, "4"),
        ("Cadd6", "A4", 69, "6"),
    ],
)
def test_unified_altered_degree_labels_cards_and_fretboard(
    chord_sym: str,
    pitch_name: str,
    midi: int,
    expected_deg: str,
):
    """Card 3, fretboard chord tones, active orb, and pattern dots must share parse_chord_symbol(chord).tones as single source of truth."""
    parsed = parse_chord_symbol(chord_sym)
    assert parsed.tones[midi % 12] == expected_deg

    # 1) Direct interval_for with chord_symbol
    assert interval_for(pitch_name, parsed.root, parsed.mode, chord_symbol=chord_sym) == expected_deg

    # 2) Fretboard chord-tone layer
    fb_tones = get_position_chord_tones(chord_sym, DEFAULT_TUNING_BY_STR, 1, 12, use_1=False)
    matched_degs = {deg for s, f, deg, _ in fb_tones if (DEFAULT_TUNING_BY_STR[s] + f) % 12 == midi % 12}
    assert matched_degs == {expected_deg}

    # 3) Card 3 realtime landing display
    theme = get_theme("dark_souls")
    note = {
        "idx": 0, "bar": 1, "t0": 0.0, "t1": 2.0, "string": 1, "fret": max(0, midi - 64),
        "midi": midi, "pitch_name": pitch_name, "role": "chord", "techs": [], "bend_val": 0, "dead": False,
    }
    raw_ph = [{"t0": 0.0, "t1": 2.0, "backing": chord_sym, "deg_sub": "I", "b_root": parsed.root, "b_mode": parsed.mode, "target_fret": 5.0, "accent_k": "cyan", "edge_mode": "seq"}]
    phs = build_phrases_with_patterns(raw_ph, [note], use_1=False)
    assert phs[0]["pattern_dots"][0]["deg"] == expected_deg, (
        f"Pattern dot degree mismatch for {chord_sym} {pitch_name}: got {phs[0]['pattern_dots'][0]['deg']}, expected {expected_deg}"
    )

    data = {"notes": [note], "bars": [{"bar": 1, "t0": 0.0, "t1": 2.0, "q0": 0.0, "q1": 4.0, "time_sig": "4/4"}], "use_flats": False}
    ld = get_realtime_landing_display(0.2, data, phs, note, 1.0, None, theme, language="en")
    assert ld is not None and ld[0] == expected_deg, (
        f"Card 3 degree mismatch for {chord_sym} {pitch_name}: got {ld[0] if ld else None}, expected {expected_deg}"
    )


# ---------------------------------------------------------------------------
# 6. Fail-Fast Rejection of Unrepresentable Inputs
# ---------------------------------------------------------------------------
def test_fail_fast_rejects_unrepresentable_musicxml_gp8_and_analysis_inputs(tmp_path: Path):
    """Unrepresentable inputs raise clear ValueError with location/field info instead of silently guessing or truncating."""
    def _write_mxml(name: str, body: str) -> Path:
        p = tmp_path / name
        p.write_text(
            f'<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f'<part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>'
            f'<part id="P1">{body}</part></score-partwise>',
            encoding="utf-8",
        )
        return p

    # 1) Non-positive or non-numeric <divisions>
    for bad_div in ("0", "-2", "abc"):
        p = _write_mxml(
            f"bad_div_{bad_div}.musicxml",
            f'<measure number="1"><attributes><divisions>{bad_div}</divisions></attributes>'
            f'<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note></measure>',
        )
        with pytest.raises(ValueError, match="divisions"):
            parse_musicxml(p)

    # 2) Negative <duration> on note / backup / forward
    for elem_xml, label in (
        ('<note><pitch><step>E</step><octave>4</octave></pitch><duration>-1</duration></note>', "neg_note"),
        ('<backup><duration>-2</duration></backup>', "neg_backup"),
        ('<forward><duration>-2</duration></forward>', "neg_forward"),
    ):
        p = _write_mxml(
            f"{label}.musicxml",
            f'<measure number="1"><attributes><divisions>1</divisions></attributes>{elem_xml}</measure>',
        )
        with pytest.raises(ValueError, match="duration"):
            parse_musicxml(p)

    # 3) Incomplete or out-of-range <staff-tuning>
    for bad_st, label in (
        ('<staff-tuning line="1"><tuning-octave>2</tuning-octave></staff-tuning>', "missing_step"),
        ('<staff-tuning line="1"><tuning-step>E</tuning-step></staff-tuning>', "missing_oct"),
        ('<staff-tuning line="0"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>', "bad_line"),
    ):
        p = _write_mxml(
            f"st_{label}.musicxml",
            f'<measure number="1"><attributes><divisions>1</divisions><staff-details><staff-lines>6</staff-lines>{bad_st}</staff-details></attributes>'
            f'<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note></measure>',
        )
        with pytest.raises(ValueError, match="staff-tuning"):
            parse_musicxml(p)

    # 4) Non-positive time signature in MusicXML and GP8
    p_bad_ts = _write_mxml(
        "bad_ts.musicxml",
        '<measure number="1"><attributes><divisions>1</divisions><time><beats>0</beats><beat-type>4</beat-type></time></attributes>'
        '<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration></note></measure>',
    )
    with pytest.raises(ValueError, match="time"):
        parse_musicxml(p_bad_ts)

    gp_bad = tmp_path / "bad_ts.gp"
    gpif = """<?xml version="1.0" encoding="utf-8"?><GPIF><Score><Title>BadTS</Title></Score>
    <Tracks><Track id="0"><Name>Lead</Name></Track></Tracks>
    <MasterBars><MasterBar><Time>4/0</Time><Bars>0</Bars></MasterBar></MasterBars>
    <Bars><Bar id="0"><Voices>0</Voices></Bar></Bars>
    <Voices><Voice id="0"><Beats></Beats></Voice></Voices></GPIF>"""
    with zipfile.ZipFile(gp_bad, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)
    with pytest.raises(ValueError, match="Time"):
        parse_gp8(gp_bad)

    # 5) Invalid sub-bar beat range (beat_end <= beat_start in same bar)
    song = parse_musicxml(DEMO_DIR / "demo_solo.musicxml")
    bad_span_json = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 3, "beat_end": 2, "backing_chord": "Em7", "tip_text": "Reversed"}
        ]
    })
    with pytest.raises(ValueError, match="beat_end"):
        load_analysis_for_song(song, raw_text=bad_span_json, language="en")
