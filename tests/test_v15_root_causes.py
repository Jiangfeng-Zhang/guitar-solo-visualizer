"""V15 public regression tests covering all 5 targeted root causes."""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.models import BarEvent, NoteEvent, SongData, resolve_tuning_at_time
from guitar_solo_visualizer.parsers.gp8 import parse_gp8
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.renderer.fretboard_layer import (
    build_phrases_with_patterns,
    compute_fretboard_x_geometry,
    compute_smooth_camera_frets,
    compute_smooth_chord_windows,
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
    parse_chord_symbol,
)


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


def _rel_lum(rgb: tuple[int, int, int] | np.ndarray) -> float:
    def _ch(v: float) -> float:
        s = float(v) / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * _ch(rgb[0]) + 0.7152 * _ch(rgb[1]) + 0.0722 * _ch(rgb[2])


def _contrast(c1: tuple[int, int, int] | np.ndarray, c2: tuple[int, int, int] | np.ndarray) -> float:
    l1, l2 = _rel_lum(c1), _rel_lum(c2)
    return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)


def _render_fretboard_rgb(
    song_obj: SongData,
    t_sec: float,
    *,
    theme_name: str = "dark_souls",
    cam_fret: float = 5.0,
    cam_span: float = 10.0,
    ct_lo: float = 1.0,
    ct_hi: float = 7.0,
    active_note_idx: int | None = None,
    show_pattern: bool = False,
) -> np.ndarray:
    theme = get_theme(theme_name)
    is_l = bool(theme["is_light"])
    fonts = load_font_bundle(1.0, is_light=is_l)
    glows = {
        k: make_glow_sprite(80, theme[k], 1.0)
        for k in ("cyan", "gold", "magenta", "tap")
    }
    bg_f32 = build_background(1080, 1920, theme)
    fb_w = (MX_R - 14) - (MX_L + 46)
    fb_h = (FB_Y1 - 54) - (FB_Y0 + 16)
    ebony = build_ashen_fretboard_texture(fb_w, fb_h, 1.0, theme) if not is_l else None

    rep = load_analysis_for_song(song_obj, None, language="en")
    data = apply_analysis_to_song(song_obj, rep).to_dict()
    raw_phs = [
        {
            "t0": p["t0"],
            "t1": p["t1"],
            "backing": p["b_chord"],
            "deg_sub": p["roman"],
            "b_root": p["b_root"],
            "b_mode": p["b_mode"],
            "target_fret": cam_fret,
            "accent_k": "cyan",
            "edge_mode": "seq",
        }
        for p in data["phrases"]
    ]
    phs = build_phrases_with_patterns(raw_phs, data["notes"], use_1=theme["use_root_1"], use_flats=bool(data.get("use_flats")))
    ph_i = 0
    for idx, ph in enumerate(phs):
        if ph["t0"] <= t_sec + 1e-6:
            ph_i = idx
    active_n = data["notes"][active_note_idx] if active_note_idx is not None else None
    active_env = 1.0 if active_n is not None else 0.0

    img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    c = bg_f32.copy()
    draw_fretboard(
        img,
        c,
        ebony,
        glows,
        fonts,
        theme,
        1.0,
        t_sec,
        0.2,
        data,
        phs,
        ph_i,
        phs[ph_i],
        active_n,
        active_env,
        cam_fret,
        cam_span,
        ct_lo,
        ct_hi,
        show_chord_tones=True,
        show_pattern_constellation=show_pattern,
        intro_enabled=False,
    )
    u = np.asarray(img, dtype=np.float32) / 255.0
    a = u[:, :, 3:4]
    return (np.clip(c * (1.0 - a) + u[:, :, :3] * a, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Dual-Staff Active Tuning Attribution & Simultaneous Conflict Rejection
# ---------------------------------------------------------------------------
def _make_dual_staff_xml(
    s1_b1: str,
    s1_b2: str,
    s2_b1: str,
    s2_b2: str,
    *,
    include_s1_note: bool = False,
) -> str:
    s1_note_b1 = (
        f'<note><pitch><step>{s1_b1}</step><octave>2</octave></pitch><duration>4</duration>'
        f'<voice>1</voice><staff>1</staff>'
        f'<notations><technical><string>6</string><fret>0</fret></technical></notations></note>'
        f'<backup><duration>4</duration></backup>'
        if include_s1_note
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Dual Staff Binding</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <staves>2</staves>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        {_staff_details_xml(s1_b1, 2, ' number="1"')}
        {_staff_details_xml(s2_b1, 2, ' number="2"')}
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      {s1_note_b1}
      <note><pitch><step>{s2_b1}</step><octave>2</octave></pitch><duration>4</duration>
        <voice>2</voice><staff>2</staff>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes>
        {_staff_details_xml(s1_b2, 2, ' number="1"')}
        {_staff_details_xml(s2_b2, 2, ' number="2"')}
      </attributes>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{s2_b2}</step><octave>2</octave></pitch><duration>4</duration>
        <voice>2</voice><staff>2</staff>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""


def _make_single_staff_xml(b1_low6: str, b2_low6: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Single Staff Control</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        {_staff_details_xml(b1_low6)}
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{b1_low6}</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes>
        {_staff_details_xml(b2_low6)}
      </attributes>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{b2_low6}</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""


def test_v15_dual_staff_active_tuning_binding_and_simultaneous_conflict(tmp_path: Path):
    """When all active notes reside on staff 2, song.tuning / tuning_events and rendered fretboard MUST bind strictly to staff 2; simultaneous conflicting active staffs MUST raise ValueError."""
    # Direction A: Staff 1 = E -> Drop D, Staff 2 (active) = Drop D -> E
    p_a = tmp_path / "dual_s2_dropd_to_e.musicxml"
    p_a.write_text(_make_dual_staff_xml("E", "D", "D", "E"), encoding="utf-8")
    p_ctrl_a = tmp_path / "ctrl_dropd_to_e.musicxml"
    p_ctrl_a.write_text(_make_single_staff_xml("D", "E"), encoding="utf-8")

    s_a = parse_musicxml(p_a)
    s_ctrl_a = parse_musicxml(p_ctrl_a)

    assert (s_a.notes[0].midi, s_a.notes[0].pitch_name) == (38, "D2")
    assert (s_a.notes[1].midi, s_a.notes[1].pitch_name) == (40, "E2")
    assert s_a.tuning[6] == 38, f"Expected active staff 2 Drop D (38), got {s_a.tuning[6]}"
    assert s_a.tuning_at_quarter(0.5)[6] == 38
    assert s_a.tuning_at_quarter(4.5)[6] == 40
    assert s_a.tuning_at_time(0.5)[6] == 38
    assert s_a.tuning_at_time(2.5)[6] == 40

    # Rendered fretboard pixels at Bar 1 and Bar 2 must match single-staff Drop D -> E control pixel-for-pixel!
    arr_a_b1 = _render_fretboard_rgb(s_a, 0.5, active_note_idx=0)
    arr_c_b1 = _render_fretboard_rgb(s_ctrl_a, 0.5, active_note_idx=0)
    assert np.array_equal(arr_a_b1, arr_c_b1), "Dual-staff Bar 1 rendered fretboard drifted from active staff 2 tuning!"

    arr_a_b2 = _render_fretboard_rgb(s_a, 2.5, active_note_idx=1)
    arr_c_b2 = _render_fretboard_rgb(s_ctrl_a, 2.5, active_note_idx=1)
    assert np.array_equal(arr_a_b2, arr_c_b2), "Dual-staff Bar 2 rendered fretboard drifted from active staff 2 tuning!"

    # Direction B (reversed): Staff 1 = Drop D -> E, Staff 2 (active) = E -> Drop D
    p_b = tmp_path / "dual_s2_e_to_dropd.musicxml"
    p_b.write_text(_make_dual_staff_xml("D", "E", "E", "D"), encoding="utf-8")
    p_ctrl_b = tmp_path / "ctrl_e_to_dropd.musicxml"
    p_ctrl_b.write_text(_make_single_staff_xml("E", "D"), encoding="utf-8")

    s_b = parse_musicxml(p_b)
    s_ctrl_b = parse_musicxml(p_ctrl_b)
    assert s_b.tuning[6] == 40
    assert s_b.tuning_at_quarter(0.5)[6] == 40
    assert s_b.tuning_at_quarter(4.5)[6] == 38
    assert np.array_equal(
        _render_fretboard_rgb(s_b, 0.5, active_note_idx=0),
        _render_fretboard_rgb(s_ctrl_b, 0.5, active_note_idx=0),
    )
    assert np.array_equal(
        _render_fretboard_rgb(s_b, 2.5, active_note_idx=1),
        _render_fretboard_rgb(s_ctrl_b, 2.5, active_note_idx=1),
    )

    # Simultaneous conflicting active staffs in Bar 1 MUST fail fast with clear ValueError!
    p_conflict = tmp_path / "dual_simultaneous_conflict.musicxml"
    p_conflict.write_text(_make_dual_staff_xml("E", "E", "D", "D", include_s1_note=True), encoding="utf-8")
    with pytest.raises(ValueError, match=r"(?i)bar\s*1.*staff.*tuning|conflicting.*tuning"):
        parse_musicxml(p_conflict)


# ---------------------------------------------------------------------------
# 2. Late First <staff-tuning> Preserves Initial Bar 1 Standard Tuning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bar2_step,bar2_midi", [("D", 38), ("F", 41)])
def test_v15_late_first_staff_tuning_preserves_initial_bar1_tuning(tmp_path: Path, bar2_step: str, bar2_midi: int):
    """When Bar 1 omits <staff-tuning> and Bar 2 (q > 0) introduces the first <staff-tuning>, Bar 1 MUST retain E Standard in song.tuning, tuning_events[0], queries, and rendered frames."""
    xml_late = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Late First Tuning</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>2</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>F</step><alter>1</alter><octave>2</octave></pitch><duration>2</duration>
        <notations><technical><string>6</string><fret>2</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes>
        {_staff_details_xml(bar2_step, 2)}
      </attributes>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>{bar2_step}</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_explicit = xml_late.replace(
        "<time><beats>4</beats><beat-type>4</beat-type></time>",
        f"<time><beats>4</beats><beat-type>4</beat-type></time>\n        {_staff_details_xml('E', 2)}",
        1,
    )

    p_late = tmp_path / f"late_{bar2_step}.musicxml"
    p_late.write_text(xml_late, encoding="utf-8")
    p_exp = tmp_path / f"explicit_{bar2_step}.musicxml"
    p_exp.write_text(xml_explicit, encoding="utf-8")

    s_late = parse_musicxml(p_late)
    s_exp = parse_musicxml(p_exp)

    assert s_late.tuning[6] == 40
    assert len(s_late.tuning_events) == 2
    assert s_late.tuning_events[0]["q"] == pytest.approx(0.0)
    assert s_late.tuning_events[0]["t"] == pytest.approx(0.0)
    assert s_late.tuning_events[0]["tuning_by_str"][6] == 40
    assert s_late.tuning_events[1]["q"] == pytest.approx(4.0)
    assert s_late.tuning_events[1]["tuning_by_str"][6] == bar2_midi

    for t_b1 in (0.0, 0.5, 1.5):
        assert s_late.tuning_at_time(t_b1)[6] == 40
    assert s_late.tuning_at_time(2.0)[6] == bar2_midi
    assert s_late.tuning_at_time(2.5)[6] == bar2_midi

    # Rendered frames at t=0.5s, t=1.5s, and t=2.5s must match explicit-Bar-1 control pixel-for-pixel!
    assert np.array_equal(_render_fretboard_rgb(s_late, 0.5, active_note_idx=0), _render_fretboard_rgb(s_exp, 0.5, active_note_idx=0))
    assert np.array_equal(_render_fretboard_rgb(s_late, 1.5, active_note_idx=1), _render_fretboard_rgb(s_exp, 1.5, active_note_idx=1))
    assert np.array_equal(_render_fretboard_rgb(s_late, 2.5, active_note_idx=2), _render_fretboard_rgb(s_exp, 2.5, active_note_idx=2))


def test_v15_songdata_tuning_lookup_before_first_event_falls_back_to_initial_tuning():
    """Models lookup before tuning_events[0] MUST return initial song.tuning_by_str, never pre-fetching future events."""
    drop_d = dict(DEFAULT_TUNING_BY_STR)
    drop_d[6] = 38
    sd = SongData(
        title="ManualLateEvent",
        artist="",
        key_label="E",
        bpm=120.0,
        tuning_name="E Standard",
        tuning_strings=["E", "B", "G", "D", "A", "E"],
        tuning_by_str=dict(DEFAULT_TUNING_BY_STR),
        clip_duration=4.0,
        bars=[BarEvent(bar=1, time_sig="4/4", q0=0.0, q1=4.0, t0=0.0, t1=2.0)],
        notes=[],
        tuning_events=[
            {
                "q": 4.0,
                "t": 2.0,
                "tuning_by_str": drop_d,
                "tuning_name": "Drop D",
                "tuning_strings": ["E", "B", "G", "D", "A", "D"],
            }
        ],
    )
    assert sd.tuning_at_quarter(0.0)[6] == 40
    assert sd.tuning_at_quarter(3.5)[6] == 40
    assert sd.tuning_at_quarter(4.0)[6] == 38
    assert sd.tuning_at_time(0.0)[6] == 40
    assert sd.tuning_at_time(1.5)[6] == 40
    assert sd.tuning_at_time(2.0)[6] == 38
    d = sd.to_dict()
    assert resolve_tuning_at_time(d, 0.5)[6] == 40
    assert resolve_tuning_at_time(d, 1.5)[6] == 40
    assert resolve_tuning_at_time(d, 2.0)[6] == 38


# ---------------------------------------------------------------------------
# 3. High Frets (25–30) Preserved Without Silent Clamping; <0 or >30 Rejected
# ---------------------------------------------------------------------------
def test_v15_high_frets_25_to_30_preserved_and_rendered_without_clamping(tmp_path: Path):
    """Explicit frets 25–30 MUST preserve real fret & MIDI pitch in MusicXML and GP8, auto-expand fretboard up to 30 frets, and reject <0 or >30 with clear ValueError."""
    xml_hi = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>High Frets 23-26</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>F</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>D</step><alter>1</alter><octave>6</octave></pitch><duration>1</duration>
        <notations><technical><string>1</string><fret>23</fret></technical></notations></note>
      <note><pitch><step>E</step><octave>6</octave></pitch><duration>1</duration>
        <notations><technical><string>1</string><fret>24</fret></technical></notations></note>
      <note><pitch><step>F</step><octave>6</octave></pitch><duration>1</duration>
        <notations><technical><string>1</string><fret>25</fret></technical></notations></note>
      <note><pitch><step>F</step><alter>1</alter><octave>6</octave></pitch><duration>1</duration>
        <notations><technical><string>1</string><fret>26</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>2</duration>
        <notations><technical><string>2</string><fret>25</fret></technical></notations></note>
      <note><pitch><step>C</step><alter>1</alter><octave>6</octave></pitch><duration>2</duration>
        <notations><technical><string>2</string><fret>26</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_hi = tmp_path / "high_frets.musicxml"
    p_hi.write_text(xml_hi, encoding="utf-8")
    song = parse_musicxml(p_hi)

    expected = [
        (1, 23, 87),
        (1, 24, 88),
        (1, 25, 89),
        (1, 26, 90),
        (2, 25, 84),
        (2, 26, 85),
    ]
    actual = [(n.string, n.fret, n.midi) for n in song.notes]
    assert actual == expected, f"High frets corrupted/clamped: got {actual}, expected {expected}"
    assert song.notes[2].pitch_name in ("F6",)
    assert song.notes[3].pitch_name in ("F#6", "Gb6")
    assert song.notes[4].pitch_name == "C6"
    assert song.notes[5].pitch_name in ("C#6", "Db6")

    # Chord-tone helper must also support frets up to 30
    ct_hi = get_position_chord_tones("F", DEFAULT_TUNING_BY_STR, 22, 26, use_1=False)
    assert any(s == 1 and f == 25 and deg == "R" for s, f, deg, _ in ct_hi), "Missing fret 25 chord tone!"

    # Camera & fretboard rendering MUST frame fret 26 completely inside [fb_x0, fb_x1] without clipping!
    rep = load_analysis_for_song(song, None, language="en")
    data = apply_analysis_to_song(song, rep).to_dict()
    raw_phs = [
        {
            "t0": p["t0"], "t1": p["t1"], "backing": p["b_chord"], "deg_sub": p["roman"],
            "b_root": p["b_root"], "b_mode": p["b_mode"], "target_fret": 25.0,
            "accent_k": "cyan", "edge_mode": "seq",
        }
        for p in data["phrases"]
    ]
    phs = build_phrases_with_patterns(raw_phs, data["notes"], use_1=False)
    centers, spans = compute_smooth_camera_frets(120, 30, data["notes"], phs)
    win_lo, win_hi = compute_smooth_chord_windows(120, 30, data["notes"], phs)
    # At t=1.6s (note 3: string 1 fret 26 active), fret 26 orb & wire must fit strictly inside [fb_x0, fb_x1]
    fi = 48
    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    geom = compute_fretboard_x_geometry(fb_x0, fb_x1, float(centers[fi]), float(spans[fi]))
    f26_x = geom["frets_x0"] + (26.0 - 0.5 - geom["f_start"]) * geom["px_per_fret"]
    w26_x = geom["frets_x0"] + (26.0 - geom["f_start"]) * geom["px_per_fret"]
    assert fb_x0 + 30.0 <= f26_x <= fb_x1 - 30.0, f"Fret 26 orb center {f26_x:.1f} clipped against [{fb_x0}, {fb_x1}]"
    assert w26_x <= fb_x1 - 2.0, f"Fret 26 wire {w26_x:.1f} clipped against {fb_x1}"
    assert float(win_hi[fi]) >= 25.5, f"Chord-tone window capped below fret 26: {win_hi[fi]}"

    # Render frame at fret 26 and verify the fret-26 label pixels are visibly drawn in the fret-number band!
    arr_26 = _render_fretboard_rgb(
        song, 1.6, cam_fret=float(centers[fi]), cam_span=float(spans[fi]),
        ct_lo=float(win_lo[fi]), ct_hi=float(win_hi[fi]), active_note_idx=3,
    )
    fret_num_y = FB_Y1 - 24
    lbl_patch = arr_26[fret_num_y - 12 : fret_num_y + 12, int(round(f26_x)) - 18 : int(round(f26_x)) + 18]
    assert int(lbl_patch.max()) > 170, "Fret 26 number label was not rendered!"

    # GP8 high fret 26 preserved
    gp_hi = tmp_path / "high_26.gp"
    gpif_hi = """<?xml version="1.0" encoding="utf-8"?><GPIF><Score><Title>Hi26</Title></Score>
    <Tracks><Track id="0"><Name>Lead</Name></Track></Tracks>
    <MasterBars><MasterBar><Time>4/4</Time><Bars>0</Bars></MasterBar></MasterBars>
    <Bars><Bar id="0"><Voices>0</Voices></Bar></Bars>
    <Voices><Voice id="0"><Beats>0</Beats></Voice></Voices>
    <Beats><Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat></Beats>
    <Rhythms><Rhythm id="0"><NoteValue>Whole</NoteValue></Rhythm></Rhythms>
    <Notes><Note id="0"><Properties>
      <Property name="String"><String>5</String></Property>
      <Property name="Fret"><Fret>26</Fret></Property>
    </Properties></Note></Notes></GPIF>"""
    with zipfile.ZipFile(gp_hi, "w") as zf:
        zf.writestr("Content/score.gpif", gpif_hi)
    s_gp = parse_gp8(gp_hi)
    assert (s_gp.notes[0].string, s_gp.notes[0].fret, s_gp.notes[0].midi) == (1, 26, 90)

    # Out-of-range frets (<0 or >30) MUST raise ValueError with bar/fret location in both MusicXML and GP8!
    for bad_f in (-1, 31):
        p_bad = tmp_path / f"bad_fret_{bad_f}.musicxml"
        p_bad.write_text(
            f'<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f'<part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>'
            f'<part id="P1"><measure number="1"><attributes><divisions>1</divisions></attributes>'
            f'<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration>'
            f'<notations><technical><string>1</string><fret>{bad_f}</fret></technical></notations></note>'
            f'</measure></part></score-partwise>',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"(?i)fret"):
            parse_musicxml(p_bad)

        gp_bad = tmp_path / f"bad_fret_{bad_f}.gp"
        with zipfile.ZipFile(gp_bad, "w") as zf:
            zf.writestr("Content/score.gpif", gpif_hi.replace("<Fret>26</Fret>", f"<Fret>{bad_f}</Fret>"))
        with pytest.raises(ValueError, match=r"(?i)fret"):
            parse_gp8(gp_bad)


# ---------------------------------------------------------------------------
# 4. Fretboard Trail Must Never Occlude Secondary Chord-Tone Degree WCAG >= 4.5:1
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("theme_name", ["dark_souls", "minimal_light"])
def test_v15_fretboard_trail_preserves_secondary_chord_tone_wcag_contrast(theme_name: str):
    """When a comet/slide trail crosses a secondary chord-tone dot, the trail MUST stay underneath the opaque dot disc so the degree glyph keeps >= 4.5:1 sRGB contrast on both themes."""
    theme = get_theme(theme_name)
    is_l = bool(theme["is_light"])
    fonts = load_font_bundle(1.0, is_light=is_l)
    glows = {k: make_glow_sprite(80, theme[k], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    bg_f32 = build_background(1080, 1920, theme)
    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
    fb_w, fb_h = fb_x1 - fb_x0, fb_y1 - fb_y0
    ebony = build_ashen_fretboard_texture(fb_w, fb_h, 1.0, theme) if not is_l else None

    # Backing chord: Cmaj7 (C=R, E=3, G=5, B=7).
    # On string 3 fret 4 is B3 ("7"), a secondary chord-tone dot!
    # Construct a comet trail from note 0 (string 4 fret 2, E3) -> note 1 (string 2 fret 6, F4, color/gold or cyan)
    # Wait: let's compute the exact quadratic Bezier midpoint so the trail passes DIRECTLY over string 3 fret 4 (B3, degree "7")!
    # Midpoint control point in fretboard_layer.py:
    #   mx = 0.5*(p0.x + p2.x), my = 0.5*(p0.y + p2.y) - 22.0 (when p0.y >= p2.y)
    #   At u=0.5: x = mx, y = 0.5*(p0.y + p2.y) - 11.0.
    # For p0 = (s=4, f=2), p2 = (s=3, f=6):
    #   0.5*(y(4)+y(3)) - 11.0 = y(3) + 0.5*str_gap - 11.0 (~y(3)+18, near s=3.5).
    # For p0 = (s=4, f=2), p2 = (s=2, f=6):
    #   0.5*(y(4)+y(2)) - 11.0 = y(3) - 11.0 (right through the top half of string 3 fret 4 dot radius 16.5px!).
    # Even better: p0 = (s=5, f=2) -> p2 = (s=2, f=6) or p0 = (s=4, f=2) -> p2 = (s=2, f=6) — let's verify exact (x, y)!
    str_gap = (fb_h - 56.0) / 5.0
    cam_fret, cam_span = 5.0, 10.0
    geom = compute_fretboard_x_geometry(fb_x0, fb_x1, cam_fret, cam_span)

    def _fx(f: float) -> float:
        return geom["frets_x0"] + (f - 0.5 - geom["f_start"]) * geom["px_per_fret"]

    def _sy(s: float) -> float:
        return fb_y0 + 28.0 + (s - 1.0) * str_gap

    # Target secondary chord-tone dot: String 3, Fret 4 -> B3 -> degree "7" of Cmaj7
    tgt_s, tgt_f = 3, 4
    cx, cy = _fx(tgt_f), _sy(tgt_s)

    # Note 0 at S4 F2 -> Note 1 at S2 F6 (role="color" gives bright gold trail in dark / warm amber in light;
    # let's test BOTH role="chord" (cyan) and role="color" (gold) so high-luminance trails are strictly checked!)
    for trail_role in ("chord", "color"):
        notes = [
            {
                "idx": 0, "bar": 1, "q0": 0.0, "q1": 0.5, "t0": 0.0, "t1": 0.25, "dur_q": 0.5,
                "pos_in_bar": 0.0, "dur_bar": 0.125, "string": 4, "fret": 2, "midi": 52, "pitch_name": "E3",
                "techs": ["slide"], "bend_val": 0, "bend_type": "", "hp_orig": False, "hp_dest": False,
                "slide_flag": 2, "tap": False, "dead": False, "grace": False, "tuplet": 1, "role": trail_role, "whammy": None,
            },
            {
                "idx": 1, "bar": 1, "q0": 0.5, "q1": 2.0, "t0": 0.25, "t1": 1.0, "dur_q": 1.5,
                "pos_in_bar": 0.125, "dur_bar": 0.375, "string": 2, "fret": 6, "midi": 65, "pitch_name": "F4",
                "techs": [], "bend_val": 0, "bend_type": "", "hp_orig": False, "hp_dest": False,
                "slide_flag": 0, "tap": False, "dead": False, "grace": False, "tuplet": 1, "role": trail_role, "whammy": None,
            },
        ]
        # Verify Bezier curve genuinely intersects the interior of the S3F4 dot!
        p0 = (_fx(2), _sy(4))
        p2 = (_fx(6), _sy(2))
        mx, my = 0.5 * (p0[0] + p2[0]), 0.5 * (p0[1] + p2[1]) - 22.0
        min_d = min(
            math.hypot(
                ((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * mx + u ** 2 * p2[0]) - cx,
                ((1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * my + u ** 2 * p2[1]) - cy,
            )
            for u in (k / 40.0 for k in range(41))
        )
        assert min_d <= 12.0, f"Test setup error: trail missed target dot center (min_d={min_d:.1f}px)"

        data = {
            "title": "TrailTest", "artist": "", "key_label": "C", "bpm": 120,
            "tuning_name": "E Standard", "tuning_strings": ["E", "B", "G", "D", "A", "E"],
            "tuning_by_str": {str(k): v for k, v in DEFAULT_TUNING_BY_STR.items()},
            "tuning_events": [{"q": 0.0, "t": 0.0, "tuning_by_str": {str(k): v for k, v in DEFAULT_TUNING_BY_STR.items()}}],
            "clip_duration": 2.0, "use_flats": False, "bars": [], "phrases": [], "notes": notes,
        }
        raw_phs = [
            {
                "t0": 0.0, "t1": 2.0, "backing": "Cmaj7", "deg_sub": "I · Key C",
                "b_root": "C", "b_mode": "maj", "target_fret": 5.0, "accent_k": "cyan", "edge_mode": "seq",
            }
        ]
        phs = build_phrases_with_patterns(raw_phs, notes, use_1=theme["use_root_1"])

        # Render BOTH with trail (at t=0.28s, peak trail alpha) and without trail (single note 1 only, reference clean dot)
        def _render_once(notes_list):
            d_copy = dict(data, notes=notes_list)
            img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
            c = bg_f32.copy()
            draw_fretboard(
                img, c, ebony, glows, fonts, theme, 1.0, 0.28, 0.2, d_copy, phs, 0, phs[0],
                notes_list[-1], 1.0, cam_fret, cam_span, 1.0, 8.0,
                show_chord_tones=True, show_pattern_constellation=False, intro_enabled=False,
            )
            u_arr = np.asarray(img, dtype=np.float32) / 255.0
            a_arr = u_arr[:, :, 3:4]
            return (np.clip(c * (1.0 - a_arr) + u_arr[:, :, :3] * a_arr, 0.0, 1.0) * 255.0).astype(np.uint8)

        arr_trail = _render_once(notes)
        arr_clean = _render_once([notes[1]])

        # Extract the interior of the S3F4 dot (radius 13px inside the 16.5px dot)
        icx, icy = int(round(cx)), int(round(cy))
        rad = 13
        ys, xs = np.ogrid[-rad : rad + 1, -rad : rad + 1]
        disk_mask = (xs * xs + ys * ys) <= (rad - 1) ** 2
        patch_trail = arr_trail[icy - rad : icy + rad + 1, icx - rad : icx + rad + 1]
        patch_clean = arr_clean[icy - rad : icy + rad + 1, icx - rad : icx + rad + 1]

        # 1) The trail MUST NOT contaminate pixels inside the opaque chord-tone dot disc!
        max_interior_diff = int(np.max(np.abs(patch_trail[disk_mask].astype(np.int16) - patch_clean[disk_mask].astype(np.int16))))
        assert max_interior_diff <= 6, (
            f"{theme_name} ({trail_role}) trail leaked into secondary chord-tone dot interior (max_diff={max_interior_diff})!"
        )

        # 2) Direct pixel sRGB WCAG contrast between degree glyph stroke and worst-case adjacent background inside dot >= 4.5:1
        px_disk = patch_trail[disk_mask]
        lums = np.array([_rel_lum(px) for px in px_disk])
        if is_l:
            fg_px = px_disk[int(np.argmin(lums))]
            # Worst-case background inside dot excluding the glyph stroke itself (lowest-luminance non-glyph background)
            # In a clean light dot, 15th percentile excludes dark glyph stroke while catching any dark trail streak!
            bg_worst = px_disk[int(np.argsort(lums)[int(0.25 * len(lums))])]
        else:
            fg_px = px_disk[int(np.argmax(lums))]
            # In a clean dark dot, 75th percentile excludes bright glyph stroke while catching any bright trail streak!
            bg_worst = px_disk[int(np.argsort(lums)[int(0.75 * len(lums))])]
        ratio = _contrast(fg_px, bg_worst)
        assert ratio >= 4.5, (
            f"{theme_name} ({trail_role}) secondary chord-tone '7' contrast under trail dropped to {ratio:.2f}:1 "
            f"(fg={tuple(int(v) for v in fg_px)}, bg_worst={tuple(int(v) for v in bg_worst)})"
        )


# ---------------------------------------------------------------------------
# 5. MusicXML <kind>pedal</kind> Harmonic Semantics (Root-Only + Explicit <degree>)
# ---------------------------------------------------------------------------
def test_v15_musicxml_pedal_harmony_root_only_and_degree_additions(tmp_path: Path):
    """W3C MusicXML 4.0 <kind>pedal</kind> MUST contain ONLY root {pc_root: 'R'} unless explicit <degree> tones are added."""
    p_c = parse_chord_symbol("C(pedal)")
    assert p_c.root == "C"
    assert p_c.tones == {0: "R"}, f"C(pedal) invented non-root tones: {p_c.tones}"

    p_d = parse_chord_symbol("D(pedal)")
    assert p_d.root == "D"
    assert p_d.tones == {2: "R"}, f"D(pedal) invented non-root tones: {p_d.tones}"

    p_c_add5 = parse_chord_symbol("C(pedal)add5")
    assert p_c_add5.tones == {0: "R", 7: "5"}

    p_d_add9 = parse_chord_symbol("D(pedal)add9")
    assert p_d_add9.tones == {2: "R", 4: "9"}

    xml_pedal = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Pedal Harmony Test</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>C</root-step></root><kind>pedal</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>D</root-step></root><kind>pedal</kind></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>3</fret></technical></notations></note>
    </measure>
    <measure number="3">
      <harmony>
        <root><root-step>C</root-step></root>
        <kind>pedal</kind>
        <degree><degree-value>5</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>
      </harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_xml = tmp_path / "pedal_harmony.musicxml"
    p_xml.write_text(xml_pedal, encoding="utf-8")
    song = parse_musicxml(p_xml)
    assert song.bars[0].chord_hint == "C(pedal)"
    assert song.bars[1].chord_hint == "D(pedal)"
    assert song.bars[2].chord_hint == "C(pedal)add5"
    assert set(parse_chord_symbol(song.bars[0].chord_hint).tones.keys()) == {0}
    assert set(parse_chord_symbol(song.bars[1].chord_hint).tones.keys()) == {2}
    assert parse_chord_symbol(song.bars[2].chord_hint).tones == {0: "R", 7: "5"}
