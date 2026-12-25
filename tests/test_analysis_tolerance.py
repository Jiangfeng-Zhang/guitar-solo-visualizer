"""Tests for lightweight LLM / DeepSeek fault-tolerant JSON recovery and zero-AI fallback."""

from __future__ import annotations

from pathlib import Path

from guitar_solo_visualizer.analysis import apply_analysis_to_song, format_tab_summary, load_analysis_for_song
from guitar_solo_visualizer.cli import main as cli_main
from guitar_solo_visualizer.parsers import parse_tab

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "minimal_demo"


def test_zero_ai_fallback_phrases():
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    report = load_analysis_for_song(song, analysis_path=None, language="en")
    assert report.used_fallback is True
    assert len(report.phrases) == 4
    assert report.phrases[0].t0 == 0.0
    assert report.phrases[-1].t1 >= song.clip_duration
    # Score chord hints preserved automatically even without AI!
    assert [p.b_chord for p in report.phrases] == ["G", "Em7", "Cadd9", "D7"]


def test_dirty_weak_llm_markdown_fence_missing_fields_and_bad_bars():
    """Simulate a noisy DeepSeek / lightweight LLM output with prose, fences, missing fields, trailing commas, and bad bar numbers."""
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    dirty_output = """
Sure! Here is the guitar solo analysis JSON you asked for:

```json
{
  "key": "G",
  "phrases": [
    {
      "start_bar": 2,
      "end_bar": 2,
      "chord": "Em7",
      "accent": "unknown_neon_purple",
    },
    {
      "bar_start": 3,
      "bar_end": 99,
      "backing_chord": "Cadd9",
      "tip": "Tapping climax across frets 8-15",
    },
  ]
}
```

Hope this helps!
"""
    report = load_analysis_for_song(song, raw_text=dirty_output, language="en")
    assert report.used_fallback is False
    # Leading missing Bar 1 was auto-filled, out-of-range bar 99 was clamped to bar 4, invalid accent reset to cyan
    assert len(report.phrases) == 3
    assert report.phrases[0].bar_start == 1
    assert report.phrases[1].b_chord == "Em7"
    assert report.phrases[1].accent_k == "cyan"
    assert report.phrases[-1].bar_end == 4
    assert report.phrases[0].t0 == 0.0
    assert report.phrases[-1].t1 >= song.clip_duration
    assert len(report.warnings) >= 3


def test_extract_tab_summary_format():
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    summary = format_tab_summary(song)
    assert "Minimal Demo Solo" in summary
    assert "Bar 01" in summary
    assert "Bar 04" in summary
    assert "bend+2st" in summary
    assert "bend+3st" in summary
    assert "tap" in summary


def test_analysis_prose_braces_non_finite_numbers_and_middle_gap_autofill():
    """P1-4: Survive prose braces `{bar_start}`, non-finite `1e309`, and auto-fill missing middle bars with warning."""
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    tricky_text = """
Note: each phrase uses fields like {bar_start} and {backing_chord}.
Here is the JSON output:
{
  "key": "G",
  "phrases": [
    {
      "bar_start": 1,
      "bar_end": 1,
      "beat_start": 1e309,
      "backing_chord": "G",
      "tip_text": "Opening bend"
    },
    {
      "bar_start": 4,
      "bar_end": 4,
      "backing_chord": "D7",
      "tip_text": "Climax bend"
    }
  ]
}
"""
    report = load_analysis_for_song(song, raw_text=tricky_text, language="en")
    assert report.used_fallback is False
    assert report.used_full_fallback is False
    # P1-1: Bars 2 and 3 have distinct chords (Em7 and Cadd9), so middle gap fills PER BAR (total 4 phrases)!
    assert len(report.phrases) == 4
    assert report.phrases[0].bar_start == 1 and report.phrases[0].b_chord == "G"
    assert report.phrases[1].bar_start == 2 and report.phrases[1].bar_end == 2 and report.phrases[1].b_chord == "Em7"
    assert report.phrases[2].bar_start == 3 and report.phrases[2].bar_end == 3 and report.phrases[2].b_chord == "Cadd9"
    assert report.phrases[3].bar_start == 4 and report.phrases[3].b_chord == "D7"
    assert any("non-finite" in w for w in report.warnings)
    assert any("Middle bars 2..3" in w for w in report.warnings)


def test_empty_fence_before_valid_json_and_full_fallback_exit_code_and_non_mutating_apply(tmp_path: Path):
    """P1-1, P1-2, P2-4: Skip leading `{}`, fail validate-analysis on full fallback, truncate >24/48, non-mutating apply."""
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    orig_title = song.title
    orig_phrases_len = len(song.phrases)

    # Leading empty `{}` fence must NOT shadow later valid phrases fence
    two_fences = """
Empty template:
```json
{}
```
Actual analysis:
```json
{
  "title": "Custom Title",
  "phrases": [
    {
      "bar_start": 1,
      "bar_end": 4,
      "backing_chord": "G",
      "played_sub": "This subtitle is deliberately way longer than twenty-four chars",
      "tip_text": "This commentary text is deliberately way longer than forty-eight characters total"
    }
  ]
}
```
"""
    report = load_analysis_for_song(song, raw_text=two_fences, language="en")
    assert report.used_full_fallback is False
    assert len(report.phrases[0].p_sub) <= 24
    assert len(report.phrases[0].tip_text) <= 48
    assert any("played_sub exceeded 24" in w for w in report.warnings)
    assert any("tip_text exceeded 48" in w for w in report.warnings)

    # P2-4: apply_analysis_to_song does NOT mutate caller's SongData
    enriched = apply_analysis_to_song(song, report)
    assert enriched is not song
    assert enriched.title == "Custom Title"
    assert song.title == orig_title
    assert len(song.phrases) == orig_phrases_len

    # P1-1: validate-analysis exits non-zero (1) when full fallback occurs
    empty_json = tmp_path / "empty_phrases.json"
    empty_json.write_text('{"phrases": []}', encoding="utf-8")
    rc = cli_main([
        "validate-analysis",
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(empty_json),
    ])
    assert rc == 1


def test_empty_dict_phrase_rejected_and_inter_phrase_micro_gap_no_tail_jump(tmp_path: Path):
    """Phase 2: `{"phrases": [{}]}` must trigger full fallback (exit 1) and micro-gaps never jump to final chord."""
    from guitar_solo_visualizer.renderer.primitives import get_by_time

    song = parse_tab(DEMO_DIR / "demo_solo.gp")

    # 1) `{"phrases": [{}]}` has zero meaningful phrases -> full fallback & validate-analysis exits 1
    empty_item_file = tmp_path / "empty_dict_phrase.json"
    empty_item_file.write_text('{"phrases": [{}]}', encoding="utf-8")
    rep = load_analysis_for_song(song, analysis_path=empty_item_file, language="en")
    assert rep.used_full_fallback is True
    assert rep.warnings and any(("empty" in w.lower() or "placeholder" in w.lower() or "no valid" in w.lower()) for w in rep.warnings)
    assert cli_main([
        "validate-analysis",
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(empty_item_file),
    ]) == 1

    # 2) Leading `{"phrases": [{}]}` must NOT shadow a subsequent valid JSON block
    dual_text = """
Placeholder:
```json
{"phrases": [{}]}
```
Real output:
```json
{
  "phrases": [
    {"bar_start": 1, "bar_end": 2, "backing_chord": "G", "tip_text": "Bars 1-2"},
    {"bar_start": 3, "bar_end": 4, "backing_chord": "D7", "tip_text": "Bars 3-4"}
  ]
}
```
"""
    rep2 = load_analysis_for_song(song, raw_text=dual_text, language="en")
    assert rep2.used_full_fallback is False
    assert [p.b_chord for p in rep2.phrases] == ["G", "D7"]
    # Seamless boundary: phrase 0 t1 == phrase 1 t0 (zero inter-phrase micro-gap!)
    assert rep2.phrases[0].t1 == rep2.phrases[1].t0

    # 3) Direct `get_by_time` micro-gap guard: a 37.5ms gap between phrase 0 and phrase 1 resolves to phrase 0, NOT tail!
    items = [
        {"t0": 0.0, "t1": 1.4625, "backing": "G"},
        {"t0": 1.5000, "t1": 3.0000, "backing": "Em7"},
        {"t0": 3.0000, "t1": 6.0000, "backing": "D7"},
    ]
    idx, chosen = get_by_time(items, 1.480)
    assert idx == 0 and chosen["backing"] == "G"


def test_broken_analysis_contract_trimmed_filter_and_synced_q_t_boundaries(tmp_path: Path):
    """Cat 3: Corrupt text returns structured full fallback (no ValueError), trimmed phrases never reverse, q/t stay synced."""
    import json

    song = parse_tab(DEMO_DIR / "demo_solo.gp")

    # 1) Corrupt non-JSON text returns structured AnalysisLoadReport(used_full_fallback=True) instead of raising
    rep_bad = load_analysis_for_song(song, raw_text="THIS IS NOT JSON {{{", language="en")
    assert rep_bad.used_fallback is True
    assert rep_bad.used_full_fallback is True
    assert rep_bad.warnings and any("Invalid analysis JSON" in w for w in rep_bad.warnings)
    assert len(rep_bad.phrases) >= 1

    bad_file = tmp_path / "corrupt.json"
    bad_file.write_text("THIS IS NOT JSON {{{", encoding="utf-8")
    assert cli_main([
        "validate-analysis",
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(bad_file),
    ]) == 1

    # 2) Trimmed song: phrases completely outside [0, clip_duration] are dropped cleanly (zero reversed t0 > t1!)
    trimmed_song = parse_tab(DEMO_DIR / "demo_solo.gp", trim_start=3.0)
    trimmed_song.clip_duration = 1.5  # covers only Bar 3 (0.0s..1.5s)
    rep_trim = load_analysis_for_song(trimmed_song, analysis_path=DEMO_DIR / "analysis.sample.json", language="en")
    assert len(rep_trim.phrases) == 1
    assert rep_trim.phrases[0].bar_start == 3
    assert all(p.t1 > p.t0 for p in rep_trim.phrases)

    # 3) Sub-bar beat_end keeps BOTH (q1, t1) strictly synchronized with next phrase's (q0, t0)
    sub_bar_json = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 1, "beat_end": 1.1, "backing_chord": "G", "tip_text": "Part A"},
            {"bar_start": 1, "bar_end": 1, "beat_start": 1.1, "beat_end": 5, "backing_chord": "G", "tip_text": "Part B"},
            {"bar_start": 2, "bar_end": 4, "backing_chord": "D7", "tip_text": "Rest"},
        ]
    })
    rep_sub = load_analysis_for_song(song, raw_text=sub_bar_json, language="en")
    for a, b in zip(rep_sub.phrases, rep_sub.phrases[1:]):
        assert a.t1 == b.t0
        assert a.q1 == b.q0
        assert a.q1 >= a.q0

    # 4) Schema tip_tag description matches minLength: 2 & maxLength: 12
    schema = json.loads((Path(__file__).resolve().parents[1] / "configs" / "analysis.schema.json").read_text(encoding="utf-8"))
    tip_tag_prop = schema["properties"]["phrases"]["items"]["properties"]["tip_tag"]
    assert tip_tag_prop["minLength"] == 2
    assert tip_tag_prop["maxLength"] == 12
    assert "2-12" in tip_tag_prop["description"]


def test_all_out_of_range_wrong_song_full_fallback_tip_tag_rules_and_tuplet_summary(tmp_path: Path):
    """Fix 5: 100% out-of-range wrong-song analysis triggers full fallback (discarding foreign key), tip_tag 2-12 warnings, tuplet3:2."""
    import json
    from dataclasses import replace

    song = parse_tab(DEMO_DIR / "demo_solo.gp")

    # 1) Wrong-song analysis (100% phrases bar_start > 4) discards foreign key/chords and triggers full fallback
    wrong_song = {
        "title": "Wrong Song",
        "key": "F#m",
        "phrases": [
            {"bar_start": 10, "bar_end": 12, "backing_chord": "F#m7", "tip_tag": "Intro", "tip_text": "Wrong song phrase"},
            {"bar_start": 13, "bar_end": 16, "backing_chord": "Bm7", "tip_tag": "Solo", "tip_text": "Wrong song bar 13"},
        ],
    }
    wrong_path = tmp_path / "wrong_song.json"
    wrong_path.write_text(json.dumps(wrong_song), encoding="utf-8")
    rep_wrong = load_analysis_for_song(song, analysis_path=wrong_path, language="en")
    assert rep_wrong.used_full_fallback is True
    assert rep_wrong.key is None
    assert [p.b_chord for p in rep_wrong.phrases] == ["G", "Em7", "Cadd9", "D7"]
    assert any("completely outside" in w for w in rep_wrong.warnings)
    assert cli_main([
        "validate-analysis",
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(wrong_path),
    ]) == 1

    # 2) tip_tag < 2 chars and > 12 chars emit warnings and normalize cleanly into 2..12 chars
    tag_json = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 2, "backing_chord": "G", "tip_tag": "B", "tip_text": "Too short tag"},
            {"bar_start": 3, "bar_end": 4, "backing_chord": "D7", "tip_tag": "SuperLongTagName123", "tip_text": "Too long tag"},
        ]
    })
    rep_tag = load_analysis_for_song(song, raw_text=tag_json, language="en")
    assert rep_tag.used_full_fallback is False
    assert 2 <= len(rep_tag.phrases[0].tip_tag) <= 12
    assert 2 <= len(rep_tag.phrases[1].tip_tag) <= 12
    assert any("shorter than 2" in w for w in rep_tag.warnings)
    assert any("tip_tag exceeded 12" in w for w in rep_tag.warnings)

    # 3) format_tab_summary emits exact tuplet actual:normal when both are present, and tuplet<actual> when normal is unknown
    tup_notes = [replace(song.notes[0], tuplet=3, tuplet_normal=2), *song.notes[1:]]
    tup_song = replace(song, notes=tup_notes)
    summary = format_tab_summary(tup_song)
    assert "tuplet3:2" in summary

    tup_unknown_notes = [replace(song.notes[0], tuplet=3, tuplet_normal=None), *song.notes[1:]]
    summary_unknown = format_tab_summary(replace(song, notes=tup_unknown_notes))
    assert "[sl,tuplet3]" in summary_unknown and "tuplet3:2" not in summary_unknown


def test_sub_bar_phrase_split_inside_ritardando_uses_exact_tempo_map_integral():
    """Sub-bar beat_start/beat_end inside a ritardando bar uses TempoMap integration (< 1ms error, not linear lerp)."""
    import json
    import math
    from guitar_solo_visualizer.config import RitardandoSegment

    rit = [RitardandoSegment(q_start=0.0, q_end=4.0, bpm_start=160.0, bpm_end=60.0, curve="log")]
    song = parse_tab(DEMO_DIR / "demo_solo.gp", ritardando=rit)
    assert song.tempo_map is not None

    # Exact closed-form time at beat 3 (q = 2.0, where BPM(2.0) = 110.0)
    expected_t_q2 = (60.0 * 4.0 / (60.0 - 160.0)) * math.log(110.0 / 160.0)
    linear_t_q2 = 0.5 * (song.bars[0].t0 + song.bars[0].t1)
    assert abs(expected_t_q2 - linear_t_q2) > 0.10  # confirm bar is strongly non-linear!

    split_json = json.dumps({
        "phrases": [
            {"bar_start": 1, "bar_end": 1, "beat_start": 1, "beat_end": 3, "backing_chord": "G", "tip_text": "Beats 1-2"},
            {"bar_start": 1, "bar_end": 1, "beat_start": 3, "beat_end": 5, "backing_chord": "D7", "tip_text": "Beats 3-4"},
            {"bar_start": 2, "bar_end": 4, "backing_chord": "Em7", "tip_text": "Bars 2-4"},
        ]
    })
    rep = load_analysis_for_song(song, raw_text=split_json, language="en")
    assert abs(rep.phrases[0].t1 - expected_t_q2) < 0.001
    assert abs(rep.phrases[1].t0 - expected_t_q2) < 0.001


def test_single_non_downbeat_chord_carries_previous_chord_and_singular_fret_text(tmp_path: Path):
    """A bar whose ONLY chord event occurs on beat 3 or beat 4 must carry the previous bar's chord until that exact beat; singular note & single-fret labels stay clean."""
    import pytest
    from guitar_solo_visualizer.analysis import apply_analysis_to_song
    from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
    from guitar_solo_visualizer.renderer.engine import _build_ui_timelines
    from guitar_solo_visualizer.themes import get_theme

    # Case A: 4/4 @ 120 BPM — Bar 1 beat 1 = C; Bar 2 has ONLY ONE chord change on beat 3 (q=6.0, t=3.0s) -> G
    xml_b3 = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Mid-Bar Beat 3 Single Change</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
    </measure>
    <measure number='2'>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
      <harmony><root><root-step>G</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_b3 = tmp_path / "beat3_single.musicxml"
    p_b3.write_text(xml_b3, encoding="utf-8")
    song_b3 = parse_tab(p_b3)
    rep_b3 = load_analysis_for_song(song_b3, None, language="en")
    assert len(rep_b3.phrases) == 3
    # Bar 1: C [0.0, 2.0)
    assert rep_b3.phrases[0].b_chord == "C" and rep_b3.phrases[0].t1 == pytest.approx(2.0, abs=1e-6)
    # Bar 2 beats 1-2: carries C [2.0, 3.0)
    assert rep_b3.phrases[1].b_chord == "C" and rep_b3.phrases[1].t0 == pytest.approx(2.0, abs=1e-6) and rep_b3.phrases[1].t1 == pytest.approx(3.0, abs=1e-6)
    # Bar 2 beats 3-4: switches to G at exact 3.0s [3.0, 4.0)
    assert rep_b3.phrases[2].b_chord == "G" and rep_b3.phrases[2].t0 == pytest.approx(3.0, abs=1e-6) and rep_b3.phrases[2].t1 == pytest.approx(4.0, abs=1e-6)

    # Verify landing degrees: Bar 2 beat 1 C4 is root "R" over C (not "4" over G!), beat 3 G4 is "R" over G
    theme = get_theme("dark_souls")
    data_b3 = apply_analysis_to_song(song_b3, rep_b3).to_dict()
    phs_b3, _, _ = _build_ui_timelines(data_b3, theme)
    ld_bar2_b1 = get_realtime_landing_display(2.2, data_b3, phs_b3, data_b3["notes"][1], 1.0, None, theme, language="en")
    ld_bar2_b3 = get_realtime_landing_display(3.2, data_b3, phs_b3, data_b3["notes"][2], 1.0, None, theme, language="en")
    assert ld_bar2_b1 is not None and ld_bar2_b1[0] == "R"
    assert ld_bar2_b3 is not None and ld_bar2_b3[0] == "R"

    # Case B: 4/4 @ 120 BPM — Bar 1 beat 1 = G; Bar 2 has ONLY ONE chord change on beat 4 (q=7.0, t=3.5s) -> F (single note at Fret 2)
    xml_b4 = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Mid-Bar Beat 4 Single Change</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>G</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration>
        <notations><technical><string>3</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number='2'>
      <note><pitch><step>B</step><octave>3</octave></pitch><duration>3</duration>
        <notations><technical><string>2</string><fret>0</fret></technical></notations></note>
      <harmony><root><root-step>F</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>1</duration>
        <notations><technical><string>3</string><fret>2</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p_b4 = tmp_path / "beat4_single.musicxml"
    p_b4.write_text(xml_b4, encoding="utf-8")
    song_b4 = parse_tab(p_b4)
    rep_b4_en = load_analysis_for_song(song_b4, None, language="en")
    assert len(rep_b4_en.phrases) == 3
    assert rep_b4_en.phrases[1].b_chord == "G" and rep_b4_en.phrases[1].t0 == pytest.approx(2.0, abs=1e-6) and rep_b4_en.phrases[1].t1 == pytest.approx(3.5, abs=1e-6)
    assert rep_b4_en.phrases[2].b_chord == "F" and rep_b4_en.phrases[2].t0 == pytest.approx(3.5, abs=1e-6) and rep_b4_en.phrases[2].t1 == pytest.approx(4.0, abs=1e-6)

    # Singular English note wording & single-fret wording (never "1 notes" or "Fret 2-2")
    assert rep_b4_en.phrases[2].p_sub == "Fret 2 · 1 note"
    assert "Fret 2-2" not in rep_b4_en.phrases[2].tip_text
    assert "1 notes" not in rep_b4_en.phrases[2].p_sub

    rep_b4_zh = load_analysis_for_song(song_b4, None, language="zh")
    assert rep_b4_zh.phrases[2].p_sub == "2品 · 1音"
    assert "2-2品" not in rep_b4_zh.phrases[2].tip_text

    # Compact tab summary annotates carry-over chord + exact switch beat for mid-bar changes
    assert "[Chords: C(b1) -> G(b3)]" in format_tab_summary(song_b3)
    assert "[Chords: G(b1) -> F(b4)]" in format_tab_summary(song_b4)


def test_empty_zero_note_bar_uses_rest_copy_not_open(tmp_path: Path):
    """A rest-only bar (0 notes) must display 'Rest · 0 notes' / 'Rest / accompaniment' rather than misleading 'Open'."""
    xml = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Rest vs Open Bar</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>A</root-step></root><kind>minor-seventh</kind></harmony>
      <note><rest/><duration>4</duration></note>
    </measure>
    <measure number='2'>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>4</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "rest_vs_open.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_tab(p)

    rep_en = load_analysis_for_song(song, None, language="en")
    assert rep_en.phrases[0].p_sub == "Rest · 0 notes"
    assert "Rest / accompaniment" in rep_en.phrases[0].tip_text
    assert "Open" not in rep_en.phrases[0].p_sub and "Open" not in rep_en.phrases[0].tip_text
    assert rep_en.phrases[1].p_sub == "Open · 1 note"

    rep_zh = load_analysis_for_song(song, None, language="zh")
    assert rep_zh.phrases[0].p_sub == "休止/伴奏 · 0音"
    assert "休止/伴奏" in rep_zh.phrases[0].tip_text
    assert "空弦" not in rep_zh.phrases[0].p_sub
    assert rep_zh.phrases[1].p_sub == "空弦区 · 1音"








