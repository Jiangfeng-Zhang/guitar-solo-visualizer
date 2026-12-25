"""V16 public regression tests covering mixed numbered/unnumbered staff-details/transpose/capo,
all 33 W3C MusicXML 4.0 harmony kinds (classical augmented-sixth / Tristan / Neapolitan / other),
and examples/minimal_demo/generate_demo.py consistency."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.parsers.musicxml import KIND_TO_SUFFIX, parse_musicxml
from guitar_solo_visualizer.renderer.cards_layer import draw_three_cards, get_realtime_landing_display
from guitar_solo_visualizer.renderer.fretboard_layer import build_phrases_with_patterns, draw_fretboard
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


def _sd_xml(
    *,
    low6: tuple[str, int] = ("E", 2),
    high1: tuple[str, int] = ("E", 4),
    staff_attr: str = "",
) -> str:
    return f"""<staff-details{staff_attr}>
      <staff-lines>6</staff-lines>
      <staff-tuning line="1"><tuning-step>{low6[0]}</tuning-step><tuning-octave>{low6[1]}</tuning-octave></staff-tuning>
      <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
      <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
      <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
      <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
      <staff-tuning line="6"><tuning-step>{high1[0]}</tuning-step><tuning-octave>{high1[1]}</tuning-octave></staff-tuning>
    </staff-details>"""


def _render_cards_and_fb(song_obj, t_sec: float, active_idx: int) -> np.ndarray:
    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(80, theme[k], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    bg_f32 = build_background(1080, 1920, theme)
    fb_w = (MX_R - 14) - (MX_L + 46)
    fb_h = (FB_Y1 - 54) - (FB_Y0 + 16)
    ebony = build_ashen_fretboard_texture(fb_w, fb_h, 1.0, theme)
    rep = load_analysis_for_song(song_obj, None, language="en")
    data = apply_analysis_to_song(song_obj, rep).to_dict()
    raw_phs = [
        {
            "t0": p["t0"], "t1": p["t1"], "backing": p["b_chord"], "deg_sub": p["roman"],
            "b_root": p["b_root"], "b_mode": p["b_mode"], "target_fret": 4.0,
            "accent_k": "cyan", "edge_mode": "seq",
        }
        for p in data["phrases"]
    ]
    phs = build_phrases_with_patterns(raw_phs, data["notes"], use_1=False, use_flats=bool(data.get("use_flats")))
    played_blocks = [
        {"t0": p["t0"], "t1": p["t1"], "chord": p["p_chord"], "sub": p["p_sub"], "accent_k": "cyan"}
        for p in data["phrases"]
    ]
    ph_i = 0 if t_sec < 2.0 else min(1, len(phs) - 1)
    active_n = data["notes"][active_idx]
    img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    c = bg_f32.copy()
    draw_three_cards(img, fonts, theme, 1.0, t_sec, data, phs, phs[ph_i], played_blocks, active_n, 1.0, None, language="en")
    draw_fretboard(
        img, c, ebony, glows, fonts, theme, 1.0, t_sec, 0.2, data, phs, ph_i, phs[ph_i],
        active_n, 1.0, 5.0, 10.0, 1.0, 7.0, show_chord_tones=True, show_pattern_constellation=False, intro_enabled=False,
    )
    u = np.asarray(img, dtype=np.float32) / 255.0
    a = u[:, :, 3:4]
    return (np.clip(c * (1.0 - a) + u[:, :, :3] * a, 0.0, 1.0) * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Mixed Numbered & Unnumbered <staff-details> / <capo> / <transpose>
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "case_name,target_str,bar1_note,bar2_note,b1_midi,b2_midi,b1_pitch,b2_pitch",
    [
        ("low6_E2_to_D2", 6, ("E", 2), ("D", 2), 40, 38, "E2", "D2"),
        ("high1_E4_to_D4", 1, ("E", 4), ("D", 4), 64, 62, "E4", "D4"),
    ],
)
def test_v16_mixed_numbered_and_unnumbered_staff_details_four_way_equivalence(
    tmp_path: Path,
    case_name: str,
    target_str: int,
    bar1_note: tuple[str, int],
    bar2_note: tuple[str, int],
    b1_midi: int,
    b2_midi: int,
    b1_pitch: str,
    b2_pitch: str,
):
    """mixed (number='1'->unnumbered), reverse_mixed (unnumbered->number='1'), all_numbered, and all_unnumbered
    MUST yield 100% identical parsed MIDI/pitch/tuning_events and rendered preview frames."""
    variants = {
        "mixed": (' number="1"', ""),
        "reverse_mixed": ("", ' number="1"'),
        "all_numbered": (' number="1"', ' number="1"'),
        "all_unnumbered": ("", ""),
    }

    songs = {}
    frames_b1 = {}
    frames_b2 = {}
    for v_name, (a1, a2) in variants.items():
        if target_str == 6:
            sd1 = _sd_xml(low6=bar1_note, staff_attr=a1)
            sd2 = _sd_xml(low6=bar2_note, staff_attr=a2)
        else:
            sd1 = _sd_xml(high1=bar1_note, staff_attr=a1)
            sd2 = _sd_xml(high1=bar2_note, staff_attr=a2)
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <work><work-title>Mixed {case_name}</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        {sd1}
      </attributes>
      <direction><sound tempo="120"/></direction>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{bar1_note[0]}</step><octave>{bar1_note[1]}</octave></pitch><duration>4</duration>
        <notations><technical><string>{target_str}</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes>{sd2}</attributes>
      <harmony><root><root-step>D</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>{bar2_note[0]}</step><octave>{bar2_note[1]}</octave></pitch><duration>4</duration>
        <notations><technical><string>{target_str}</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
        p = tmp_path / f"{case_name}_{v_name}.musicxml"
        p.write_text(xml, encoding="utf-8")
        s = parse_musicxml(p)
        songs[v_name] = s

        assert (s.notes[0].midi, s.notes[0].pitch_name) == (b1_midi, b1_pitch), f"{case_name}/{v_name} Bar 1 mismatch"
        assert (s.notes[1].midi, s.notes[1].pitch_name) == (b2_midi, b2_pitch), f"{case_name}/{v_name} Bar 2 mismatch"
        assert s.tuning[target_str] == b1_midi
        assert len(s.tuning_events) == 2, f"{case_name}/{v_name} dropped retune event: {s.tuning_events}"
        assert s.tuning_at_quarter(0.5)[target_str] == b1_midi
        assert s.tuning_at_quarter(4.5)[target_str] == b2_midi
        assert s.tuning_at_time(0.5)[target_str] == b1_midi
        assert s.tuning_at_time(2.5)[target_str] == b2_midi

        frames_b1[v_name] = _render_cards_and_fb(s, 0.5, active_idx=0)
        frames_b2[v_name] = _render_cards_and_fb(s, 2.5, active_idx=1)

    ref_s = songs["all_unnumbered"]
    for v_name in ("mixed", "reverse_mixed", "all_numbered"):
        cur_s = songs[v_name]
        assert cur_s.tuning_events == ref_s.tuning_events
        assert [(n.midi, n.pitch_name, n.string, n.fret) for n in cur_s.notes] == [
            (n.midi, n.pitch_name, n.string, n.fret) for n in ref_s.notes
        ]
        assert np.array_equal(frames_b1[v_name], frames_b1["all_unnumbered"]), f"{case_name}/{v_name} Bar 1 frame diverged!"
        assert np.array_equal(frames_b2[v_name], frames_b2["all_unnumbered"]), f"{case_name}/{v_name} Bar 2 frame diverged!"


def test_v16_mixed_numbered_unnumbered_capo_and_transpose(tmp_path: Path):
    """Unnumbered <capo> and <transpose> in Bar 2 MUST override prior numbered='1' declarations cleanly."""
    # Capo mixed: Bar 1 number="1" Drop D -> Bar 2 unnumbered <capo>2</capo> => Drop D + 2 semitones (string 6 = E2=40, string 1 = F#4=66)
    xml_capo = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
        {_sd_xml(low6=("D", 2), staff_attr=' number="1"')}
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>D</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes>
        <staff-details><capo>2</capo></staff-details>
      </attributes>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_capo = tmp_path / "mixed_capo.musicxml"
    p_capo.write_text(xml_capo, encoding="utf-8")
    s_capo = parse_musicxml(p_capo)
    assert s_capo.notes[0].midi == 38
    assert s_capo.notes[1].midi == 40
    assert s_capo.tuning_at_quarter(0.5)[6] == 38
    assert s_capo.tuning_at_quarter(4.5)[6] == 40
    assert s_capo.tuning_at_quarter(4.5)[1] == 66

    # Transpose mixed: Bar 1 <transpose number="1"><chromatic>-2</chromatic> -> Bar 2 unnumbered <transpose><chromatic>0</chromatic>
    xml_tr = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose number="1"><chromatic>-2</chromatic></transpose>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
    </measure>
    <measure number="2">
      <attributes>
        <transpose><chromatic>0</chromatic></transpose>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    p_tr = tmp_path / "mixed_transpose.musicxml"
    p_tr.write_text(xml_tr, encoding="utf-8")
    s_tr = parse_musicxml(p_tr)
    assert s_tr.notes[0].midi == 62  # E4 - 2 = D4
    assert s_tr.notes[1].midi == 64  # E4 + 0 = E4 (unnumbered Bar 2 override!)


# ---------------------------------------------------------------------------
# 2. All 33 W3C MusicXML 4.0 <kind> Semantics (Classical Chords + other)
# ---------------------------------------------------------------------------
ALL_33_EXPECTED_PCS: dict[str, set[int]] = {
    "major": {0, 4, 7},
    "minor": {0, 3, 7},
    "augmented": {0, 4, 8},
    "diminished": {0, 3, 6},
    "dominant": {0, 4, 7, 10},
    "major-seventh": {0, 4, 7, 11},
    "minor-seventh": {0, 3, 7, 10},
    "diminished-seventh": {0, 3, 6, 9},
    "augmented-seventh": {0, 4, 8, 10},
    "half-diminished": {0, 3, 6, 10},
    "major-minor": {0, 3, 7, 11},
    "major-sixth": {0, 4, 7, 9},
    "minor-sixth": {0, 3, 7, 9},
    "dominant-ninth": {0, 2, 4, 7, 10},
    "major-ninth": {0, 2, 4, 7, 11},
    "minor-ninth": {0, 2, 3, 7, 10},
    "dominant-11th": {0, 2, 4, 5, 7, 10},
    "major-11th": {0, 2, 4, 5, 7, 11},
    "minor-11th": {0, 2, 3, 5, 7, 10},
    "dominant-13th": {0, 2, 4, 7, 9, 10},
    "major-13th": {0, 2, 4, 7, 9, 11},
    "minor-13th": {0, 2, 3, 7, 9, 10},
    "suspended-second": {0, 2, 7},
    "suspended-fourth": {0, 5, 7},
    "neapolitan": {0, 4, 7},
    "italian": {0, 4, 10},
    "french": {0, 4, 6, 10},
    "german": {0, 4, 7, 10},
    "pedal": {0},
    "power": {0, 7},
    "tristan": {0, 3, 6, 10},
    "other": {0},
    "none": set(),
}


def test_v16_all_33_w3c_musicxml_kinds_and_classical_harmony_semantics(tmp_path: Path):
    """All 33 W3C MusicXML 4.0 <kind> values must parse into exact distinct tone sets via both MusicXML and chord symbols,
    with unified Card 3 / fretboard degree labels."""
    assert set(ALL_33_EXPECTED_PCS.keys()) == set(KIND_TO_SUFFIX.keys())
    assert len(ALL_33_EXPECTED_PCS) == 33

    # Build a 33-measure MusicXML file containing every single W3C <kind> on root C
    measures = []
    ordered_kinds = list(ALL_33_EXPECTED_PCS.keys())
    for idx, kind in enumerate(ordered_kinds, start=1):
        attrs = (
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            "<direction><sound tempo='120'/></direction>"
            if idx == 1
            else ""
        )
        measures.append(
            f"<measure number='{idx}'>{attrs}"
            f"<harmony><root><root-step>C</root-step></root><kind>{kind}</kind></harmony>"
            f"<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>"
            f"<notations><technical><string>2</string><fret>1</fret></technical></notations></note>"
            f"</measure>"
        )
    xml = (
        "<?xml version='1.0' encoding='UTF-8'?><score-partwise version='4.0'>"
        "<part-list><score-part id='P1'><part-name>G</part-name></score-part></part-list>"
        f"<part id='P1'>{''.join(measures)}</part></score-partwise>"
    )
    p = tmp_path / "all_33_kinds.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_musicxml(p)

    for bar, kind in zip(song.bars, ordered_kinds):
        parsed = parse_chord_symbol(bar.chord_hint)
        assert set(parsed.tones.keys()) == ALL_33_EXPECTED_PCS[kind], (
            f"W3C kind '{kind}' (symbol={bar.chord_hint!r}) produced {parsed.tones}, "
            f"expected pcs {ALL_33_EXPECTED_PCS[kind]}"
        )

    # Exact degree label assertions for the 6 special classical/other kinds
    assert parse_chord_symbol("CIt+6").tones == {0: "R", 4: "3", 10: "#6"}
    assert parse_chord_symbol("CFr+6").tones == {0: "R", 4: "3", 6: "#4", 10: "#6"}
    assert parse_chord_symbol("CGer+6").tones == {0: "R", 4: "3", 7: "5", 10: "#6"}
    assert parse_chord_symbol("CTristan").tones == {0: "R", 6: "#4", 10: "#6", 3: "#9"}
    assert parse_chord_symbol("CN6").tones == {0: "R", 4: "3", 7: "5"}
    assert parse_chord_symbol("C(other)").tones == {0: "R"}

    # <degree> additions on special kinds (other, italian, neapolitan)
    xml_deg = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>G</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <harmony>
        <root><root-step>C</root-step></root><kind>other</kind>
        <degree><degree-value>5</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>
      </harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
    </measure>
    <measure number="2">
      <harmony>
        <root><root-step>C</root-step></root><kind>italian</kind>
        <degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>
      </harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>3</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_deg = tmp_path / "classical_degrees.musicxml"
    p_deg.write_text(xml_deg, encoding="utf-8")
    s_deg = parse_musicxml(p_deg)
    assert parse_chord_symbol(s_deg.bars[0].chord_hint).tones == {0: "R", 7: "5"}
    assert parse_chord_symbol(s_deg.bars[1].chord_hint).tones == {0: "R", 4: "3", 10: "#6", 2: "9"}

    # Unified Card 3 & fretboard degree labels on classical chords
    theme = get_theme("dark_souls")
    for sym, pitch_name, midi, exp_deg in (
        ("CIt+6", "Bb4", 70, "#6"),
        ("CFr+6", "F#4", 66, "#4"),
        ("CGer+6", "G4", 67, "5"),
        ("CTristan", "D#4", 63, "#9"),
        ("CTristan", "F#4", 66, "#4"),
        ("CN6", "G4", 67, "5"),
    ):
        parsed = parse_chord_symbol(sym)
        assert interval_for(pitch_name, parsed.root, parsed.mode, chord_symbol=sym) == exp_deg
        fb_tones = get_position_chord_tones(sym, DEFAULT_TUNING_BY_STR, 1, 12, use_1=False)
        matched = {deg for s, f, deg, _ in fb_tones if (DEFAULT_TUNING_BY_STR[s] + f) % 12 == midi % 12}
        assert matched == {exp_deg}, f"Fretboard tones for {sym} {pitch_name} = {matched}, expected {{{exp_deg}}}"
        note = {
            "idx": 0, "bar": 1, "t0": 0.0, "t1": 2.0, "string": 1, "fret": max(0, midi - 64),
            "midi": midi, "pitch_name": pitch_name, "role": "chord", "techs": [], "bend_val": 0, "dead": False,
        }
        phs = build_phrases_with_patterns(
            [{"t0": 0.0, "t1": 2.0, "backing": sym, "deg_sub": "I", "b_root": parsed.root, "b_mode": parsed.mode, "target_fret": 5.0, "accent_k": "cyan", "edge_mode": "seq"}],
            [note],
            use_1=False,
        )
        assert phs[0]["pattern_dots"][0]["deg"] == exp_deg
        data = {"notes": [note], "bars": [{"bar": 1, "t0": 0.0, "t1": 2.0, "q0": 0.0, "q1": 4.0, "time_sig": "4/4"}], "use_flats": False}
        ld = get_realtime_landing_display(0.2, data, phs, note, 1.0, None, theme, language="en")
        assert ld is not None and ld[0] == exp_deg


# ---------------------------------------------------------------------------
# 3. examples/minimal_demo/generate_demo.py Consistency Check
# ---------------------------------------------------------------------------
def test_v16_generate_demo_matches_committed_musicxml_and_gp8(tmp_path: Path):
    """Re-running generate_demo.py builders MUST reproduce examples/minimal_demo/demo_solo.musicxml and demo_solo.gp exactly."""
    spec = importlib.util.spec_from_file_location("gsv_gen_demo", DEMO_DIR / "generate_demo.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    gen_xml = tmp_path / "demo_solo.musicxml"
    gen_gp = tmp_path / "demo_solo.gp"
    mod.build_musicxml(gen_xml)
    mod.build_gp8(gen_gp)

    committed_xml = (DEMO_DIR / "demo_solo.musicxml").read_text(encoding="utf-8")
    assert gen_xml.read_text(encoding="utf-8") == committed_xml, (
        "generate_demo.py build_musicxml() drifted from committed examples/minimal_demo/demo_solo.musicxml!"
    )
    with zipfile.ZipFile(DEMO_DIR / "demo_solo.gp") as z_ref, zipfile.ZipFile(gen_gp) as z_gen:
        assert z_gen.read("Content/score.gpif") == z_ref.read("Content/score.gpif"), (
            "generate_demo.py build_gp8() drifted from committed examples/minimal_demo/demo_solo.gp!"
        )
