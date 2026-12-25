"""Tests for universal chord theory, alternate tunings, and cross-platform font fallback."""

from __future__ import annotations

from guitar_solo_visualizer.fonts import load_font_bundle, resolve_font_set
from guitar_solo_visualizer.theory.chords import (
    DEFAULT_TUNING_BY_STR,
    get_chord_tones,
    get_position_chord_tones,
    parse_chord_symbol,
)


def test_universal_chord_parser_diverse_symbols():
    # Major triad
    g = parse_chord_symbol("G")
    assert g.root == "G" and g.mode == "maj"
    assert g.tones == {7: "R", 11: "3", 2: "5"}

    # Minor 7th
    bm7 = parse_chord_symbol("Bm7")
    assert bm7.root == "B" and bm7.mode == "min"
    assert bm7.tones == {11: "R", 2: "b3", 6: "5", 9: "b7"}

    # Slash dominant C/D -> D11sus (root D, 11=G, b7=C, 9=E)
    cd = parse_chord_symbol("C/D")
    assert cd.root == "D" and cd.mode == "dom"
    assert 2 in cd.tones and 7 in cd.tones and 0 in cd.tones and 4 in cd.tones

    # Altered dominant Bb7b9
    bb = parse_chord_symbol("Bb7b9")
    assert bb.root == "Bb" and bb.mode == "dom"
    assert bb.tones[11] == "b9" and bb.tones[8] == "b7"

    # Root-1 notation
    c_add9_1 = get_chord_tones("Cadd9", use_1=True)
    assert c_add9_1[0] == "1" and c_add9_1[2] == "9"

    # Half-diminished & sus4
    dm7b5 = parse_chord_symbol("Dm7b5")
    assert dm7b5.tones[8] == "b5"
    asus4 = parse_chord_symbol("Asus4")
    assert 2 in asus4.tones


def test_chord_parser_case_sensitive_maj7_and_c7add9():
    """P1-5: Distinguish CM7 from Cm7 and preserve both b7 & 9 in C7add9."""
    cmaj7_upper = parse_chord_symbol("CM7")
    assert cmaj7_upper.mode == "maj"
    assert set(cmaj7_upper.tones.keys()) == {0, 4, 7, 11}

    cmin7 = parse_chord_symbol("Cm7")
    assert cmin7.mode == "min"
    assert set(cmin7.tones.keys()) == {0, 3, 7, 10}

    cmaj7_word = parse_chord_symbol("Cmaj7")
    assert set(cmaj7_word.tones.keys()) == {0, 4, 7, 11}

    c7add9 = parse_chord_symbol("C7add9")
    assert c7add9.mode == "dom"
    assert {0, 4, 7, 10, 2}.issubset(set(c7add9.tones.keys()))

    cm7b5 = parse_chord_symbol("Cm7b5")
    assert set(cm7b5.tones.keys()) == {0, 3, 6, 10}

    c_over_g = parse_chord_symbol("C/G")
    assert c_over_g.root == "C" and c_over_g.bass == "G"
    assert set(c_over_g.tones.keys()) == {0, 4, 7}

    # P2-1: Cadd#11 must NOT add b7 (10); C7(b9,#9) must retain BOTH b9 (1) and #9 (3)
    cadd_sharp11 = parse_chord_symbol("Cadd#11")
    assert set(cadd_sharp11.tones.keys()) == {0, 4, 7, 6}
    assert 10 not in cadd_sharp11.tones

    c7_b9_s9 = parse_chord_symbol("C7(b9,#9)")
    assert {0, 4, 7, 10, 1, 3}.issubset(set(c7_b9_s9.tones.keys()))


def test_add2_add4_add6_and_parenthesized_add_chords():
    """Complete added-tone chord parsing: Cadd2, Cadd4, Cm(add4), Cadd6, Cadd9, Cadd11, Cadd13, Cadd#4, Caddb2, C(add2)."""
    assert set(parse_chord_symbol("Cadd2").tones.keys()) == {0, 2, 4, 7}
    assert set(parse_chord_symbol("C(add2)").tones.keys()) == {0, 2, 4, 7}
    assert set(parse_chord_symbol("Cadd4").tones.keys()) == {0, 4, 5, 7}
    cm_add4 = parse_chord_symbol("Cm(add4)")
    assert cm_add4.mode == "min" and set(cm_add4.tones.keys()) == {0, 3, 5, 7}
    assert set(parse_chord_symbol("Cadd6").tones.keys()) == {0, 4, 7, 9}
    assert set(parse_chord_symbol("Cadd9").tones.keys()) == {0, 2, 4, 7}
    assert set(parse_chord_symbol("Cadd11").tones.keys()) == {0, 4, 5, 7}
    assert set(parse_chord_symbol("Cadd13").tones.keys()) == {0, 4, 7, 9}
    assert set(parse_chord_symbol("Cadd#4").tones.keys()) == {0, 4, 6, 7}
    assert set(parse_chord_symbol("Caddb2").tones.keys()) == {0, 1, 4, 7}
    assert set(parse_chord_symbol("Cadd#2").tones.keys()) == {0, 3, 4, 7}


def test_position_chord_tones_arbitrary_tuning():
    # DADGAD tuning: D2=38, A2=45, D3=50, G3=55, A3=57, D4=62
    dadgad = {6: 38, 5: 45, 4: 50, 3: 55, 2: 57, 1: 62}
    tones = get_position_chord_tones("D", dadgad, 1, 5, use_1=False)
    assert len(tones) > 0
    # String 1 fret 4 in DADGAD = 62 + 4 = 66 (F# = major 3rd of D!)
    assert any(s == 1 and f == 4 and deg == "3" for s, f, deg, _ in tones)
    # Standard tuning also works
    std_tones = get_position_chord_tones("F#m7", DEFAULT_TUNING_BY_STR, 2, 6, use_1=False)
    assert len(std_tones) > 0


def test_fonts_fallback_without_system_fonts(monkeypatch):
    """Ensure disabling OS system fonts never crashes and still loads scalable Pillow fonts."""
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    fset = resolve_font_set(is_light=False)
    # No path should ever point to /System/Library/Fonts when system fonts are disabled
    for slot in ("cjk_bold", "cjk_regular", "latin_bold", "latin_regular", "serif_bold", "mono_bold"):
        rf = getattr(fset, slot)
        if rf.path is not None:
            assert "/System/Library/Fonts" not in rf.path

    bundle = load_font_bundle(scale=1.0, is_light=False)
    assert bundle["card_chord_lg"] is not None
    assert bundle["tab_num_2x"] is not None

    # P1-6: Pure Latin fonts (including Pillow default and system Latin TTF/TTC) report supports_cjk=False
    from guitar_solo_visualizer.fonts import font_supports_cjk
    from PIL import ImageFont

    assert font_supports_cjk(ImageFont.load_default(size=20)) is False
    latin_sys = resolve_font_set(is_light=False, allow_system=True).mono_bold
    if latin_sys.path is not None:
        # Monospace Latin font (e.g. Menlo/DejaVuSansMono) lacks CJK glyphs
        assert latin_sys.supports_cjk is False
