"""Tests for GP8 (including -FramePadding SyncPoint subtraction), MusicXML, and dynamic time signatures."""

from __future__ import annotations

import warnings
import zipfile
from pathlib import Path

import pytest

from guitar_solo_visualizer.alignment.tempo import TempoMap
from guitar_solo_visualizer.config import RitardandoSegment
from guitar_solo_visualizer.parsers import UnsupportedTabFormatError, parse_tab

DEMO_DIR = Path(__file__).resolve().parents[1] / "examples" / "minimal_demo"


def test_gp8_parser_syncpoint_frame_padding_subtraction():
    """Verify GP8 SyncPoint timestamps subtract BackingTrack/FramePadding accurately."""
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    assert song.title == "Minimal Demo Solo"
    assert song.key_label == "G"
    assert song.bpm == pytest.approx(160.0, abs=0.1)
    assert song.frame_padding == 4410
    assert len(song.bars) == 4
    assert len(song.notes) == 21
    # Bar 1 must start at exact 0.000s (because sp0_offset == frame_padding == 4410 -> (4410 - 4410)/44100 == 0.0)
    assert song.bars[0].t0 == pytest.approx(0.0, abs=1e-3)
    # Bar 2 starts at 1.500s (4 beats at 160 BPM)
    assert song.bars[1].t0 == pytest.approx(1.5, abs=1e-2)
    # Verify techniques preserved (bend 100 & 150, tap, slide, vibrato, hopo)
    bends = [n.bend_val for n in song.notes if "bend" in n.techs]
    assert 100 in bends and 150 in bends
    assert any(n.tap for n in song.notes)
    assert any("vibrato" in n.techs for n in song.notes)
    assert any("slide" in n.techs for n in song.notes)


def test_musicxml_parser_and_harmony_hints():
    song = parse_tab(DEMO_DIR / "demo_solo.musicxml")
    assert song.title == "Minimal Demo Solo"
    assert song.key_label == "G"
    assert len(song.bars) == 4
    assert len(song.notes) == 21
    assert [b.chord_hint for b in song.bars] == ["G", "Em7", "Cadd9", "D7"]
    assert song.bars[0].time_sig == "4/4"


def test_gp8_dynamic_time_signature_and_custom_tuning(tmp_path: Path):
    """Verify non-4/4 dynamic time signatures (3/4, 7/8) and Drop D tuning parse accurately."""
    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>Odd Meter Drop D</Title><Artist>Test</Artist></Score>
  <MasterTrack>
    <Automations>
      <Automation><Type>Tempo</Type><Bar>0</Bar><Position>0</Position><Value>120 2</Value></Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Properties><Property name="Tuning"><Pitches>38 45 50 55 59 64</Pitches></Property></Properties>
    </Track>
  </Tracks>
  <MasterBars>
    <MasterBar><Time>3/4</Time><Bars>0</Bars></MasterBar>
    <MasterBar><Time>7/8</Time><Bars>1</Bars></MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar>
    <Bar id="1"><Voices>1 -1 -1 -1</Voices></Bar>
  </Bars>
  <Voices>
    <Voice id="0"><Beats>0</Beats></Voice>
    <Voice id="1"><Beats>1</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>
  </Beats>
  <Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm></Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>0</String></Property><Property name="Fret"><Fret>0</Fret></Property></Properties></Note>
    <Note id="1"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>12</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp_file = tmp_path / "odd_meter.gp"
    with zipfile.ZipFile(gp_file, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)

    song = parse_tab(gp_file)
    assert song.tuning_name == "Drop D"
    assert song.tuning_by_str[6] == 38
    assert song.tuning_strings[-1] == "D"
    assert [b.time_sig for b in song.bars] == ["3/4", "7/8"]
    # Bar 1 (3/4 at 120 BPM) = 1.5s; Bar 2 (7/8 = 3.5 quarter notes at 120 BPM) = 1.75s
    assert song.bars[0].t1 == pytest.approx(1.5, abs=1e-3)
    assert song.bars[1].t0 == pytest.approx(1.5, abs=1e-3)
    assert song.bars[1].t1 == pytest.approx(3.25, abs=1e-3)
    # Low string open note in Drop D = D2 (MIDI 38)
    assert song.notes[0].midi == 38
    assert song.notes[0].pitch_name == "D2"


def test_gpx_reports_helpful_conversion_error(tmp_path: Path):
    fake_gpx = tmp_path / "legacy.gpx"
    fake_gpx.write_bytes(b"BCFZ")
    with pytest.raises(UnsupportedTabFormatError, match="MusicXML"):
        parse_tab(fake_gpx)


def test_gp8_seven_string_multi_voice_track_scoped_chords_and_weighted_bpm(tmp_path: Path):
    """P1-1: 7-string mapping, track-scoped chords, multi-voice merge, and duration-weighted primary BPM."""
    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>Seven String Test</Title><Artist>Tester</Artist></Score>
  <MasterTrack>
    <Automations>
      <Automation><Type>SyncPoint</Type><Value><BarIndex>0</BarIndex><FrameOffset>0</FrameOffset><ModifiedTempo>140.0</ModifiedTempo></Value></Automation>
      <Automation><Type>SyncPoint</Type><Value><BarIndex>1</BarIndex><FrameOffset>75600</FrameOffset><ModifiedTempo>140.0</ModifiedTempo></Value></Automation>
      <Automation><Type>SyncPoint</Type><Value><BarIndex>2</BarIndex><FrameOffset>151200</FrameOffset><ModifiedTempo>60.0</ModifiedTempo></Value></Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Properties>
        <Property name="Tuning"><Pitches>35 40 45 50 55 59 64</Pitches></Property>
        <Property name="DiagramCollection"><Items><Item id="0" name="Em7"/></Items></Property>
      </Properties>
    </Track>
    <Track id="1">
      <Properties>
        <Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>
        <Property name="DiagramCollection"><Items><Item id="0" name="WrongTrackChord"/></Items></Property>
      </Properties>
    </Track>
  </Tracks>
  <MasterBars>
    <MasterBar><Time>4/4</Time><Bars>0 3</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>1 4</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>2 5</Bars></MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="0"><Voices>0 1 -1 -1</Voices></Bar>
    <Bar id="1"><Voices>2 -1 -1 -1</Voices></Bar>
    <Bar id="2"><Voices>3 -1 -1 -1</Voices></Bar>
    <Bar id="3"><Voices>-1 -1 -1 -1</Voices></Bar>
    <Bar id="4"><Voices>-1 -1 -1 -1</Voices></Bar>
    <Bar id="5"><Voices>-1 -1 -1 -1</Voices></Bar>
  </Bars>
  <Voices>
    <Voice id="0"><Beats>0 1</Beats></Voice>
    <Voice id="1"><Beats>2</Beats></Voice>
    <Voice id="2"><Beats>3</Beats></Voice>
    <Voice id="3"><Beats>4</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Chord>0</Chord><Notes>0 1</Notes></Beat>
    <Beat id="1"><Rhythm ref="0"/><Notes>2</Notes></Beat>
    <Beat id="2"><Rhythm ref="1"/><Notes>3</Notes></Beat>
    <Beat id="3"><Rhythm ref="0"/><Notes>2</Notes></Beat>
    <Beat id="4"><Rhythm ref="0"/><Notes>2</Notes></Beat>
  </Beats>
  <Rhythms>
    <Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm>
    <Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm>
  </Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>0</String></Property><Property name="Fret"><Fret>2</Fret></Property></Properties></Note>
    <Note id="1"><Properties><Property name="String"><String>6</String></Property><Property name="Fret"><Fret>12</Fret></Property></Properties></Note>
    <Note id="2"><Properties><Property name="String"><String>1</String></Property><Property name="Fret"><Fret>0</Fret></Property></Properties></Note>
    <Note id="3"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>5</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp_file = tmp_path / "seven_str.gp"
    with zipfile.ZipFile(gp_file, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        song = parse_tab(gp_file, track_index=0)
    # 7th string note (String=0 -> str_num=7) is safely skipped with UserWarning, never aliased onto str 1 or 6
    assert any(issubclass(w.category, UserWarning) and "6-string" in str(w.message) for w in caught)
    assert all(1 <= n.string <= 6 for n in song.notes)
    # High E on 7-string (String=6 -> str_num=1, fret 12 -> E5 = MIDI 76)
    assert any(n.string == 1 and n.fret == 12 and n.midi == 76 for n in song.notes)
    # Voice 1 note (String=5 -> str_num=2, fret 5 -> E4) was merged!
    assert any(n.string == 2 and n.fret == 5 for n in song.notes)
    # Track-scoped chord (Em7, NOT WrongTrackChord)
    assert song.bars[0].chord_hint == "Em7"
    # Duration-weighted primary BPM ignores short ending rit. (60 BPM)
    assert song.bpm == pytest.approx(140.0, abs=0.1)
    # Notes sorted monotonically by q0
    assert [n.q0 for n in song.notes] == sorted(n.q0 for n in song.notes)

    # P1-4: Out-of-range track_index raises ValueError (never silently falls back to track 0)
    with pytest.raises(ValueError, match="Invalid track_index"):
        parse_tab(gp_file, track_index=999)


def test_musicxml_additive_meter_pickup_bar_and_backup_sorting(tmp_path: Path):
    """P1-2: Additive <beats>3+2</beats>, implicit pickup measure, and <backup> multi-voice sorting."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Pickup Additive Test</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>2</divisions>
        <time><beats>3+2</beats><beat-type>4</beat-type></time>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>2</duration>
        <notations><technical><string>1</string><fret>0</fret></technical></notations>
      </note>
    </measure>
    <measure number="1">
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration>
        <notations><technical><string>1</string><fret>3</fret></technical></notations>
      </note>
      <backup><duration>4</duration></backup>
      <note>
        <pitch><step>E</step><octave>2</octave></pitch>
        <duration>2</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "pickup.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    song = parse_tab(xml_path)
    # Preserves raw additive grouping '3+2/4' while numerator sums to 5
    assert song.bars[0].time_sig == "3+2/4"
    assert song.bars[0].numerator == 5
    assert song.bars[0].beat_groups == [3, 2]
    # Pickup measure had only 1 quarter note (0.5s at 120 BPM), NOT 5 quarter notes!
    assert song.bars[0].q1 == pytest.approx(1.0, abs=1e-3)
    assert song.bars[1].q0 == pytest.approx(1.0, abs=1e-3)
    assert song.bars[1].t0 == pytest.approx(0.5, abs=1e-3)
    # Multi-voice <backup> notes are stably sorted by (q0, string)
    assert [(n.q0, n.string) for n in song.notes] == sorted((n.q0, n.string) for n in song.notes)

    # P1-4: Out-of-range track_index raises ValueError
    with pytest.raises(ValueError, match="Invalid track_index"):
        parse_tab(xml_path, track_index=999)


def test_musicxml_dotted_metronome_7string_warning_and_chained_hopo(tmp_path: Path):
    """P1-3a, P1-4, P2-3: <beat-unit-dot/> tempo, 7-string warning, chained HOPO, and tied-stop pickup length."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Dotted Compound Test</work-title></work>
  <part-list><score-part id="P1"><part-name>7-String Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>6</beats><beat-type>8</beat-type></time>
      </attributes>
      <direction>
        <direction-type>
          <metronome>
            <beat-unit>quarter</beat-unit>
            <beat-unit-dot/>
            <per-minute>60</per-minute>
          </metronome>
        </direction-type>
      </direction>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>1</duration>
        <notations><technical><string>1</string><fret>0</fret><hammer-on type="start"/></technical></notations>
      </note>
      <note>
        <pitch><step>F</step><alter>1</alter><octave>4</octave></pitch>
        <duration>1</duration>
        <notations><technical><string>1</string><fret>2</fret><hammer-on type="stop"/><hammer-on type="start"/></technical></notations>
      </note>
      <note>
        <pitch><step>B</step><octave>1</octave></pitch>
        <duration>4</duration>
        <notations><technical><string>7</string><fret>0</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "dotted_6_8.musicxml"
    xml_path.write_text(xml, encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        song = parse_tab(xml_path)

    # Dotted-quarter = 60 -> quarter-note BPM = 90 -> 6/8 bar (3 quarter notes) == exactly 2.0s!
    assert song.bpm == pytest.approx(90.0, abs=1e-3)
    assert song.bars[0].t1 == pytest.approx(2.0, abs=1e-3)
    # 7th string note skipped with UserWarning
    assert any(issubclass(w.category, UserWarning) and "6-string" in str(w.message) for w in caught)
    assert all(1 <= n.string <= 6 for n in song.notes)
    # Chained HOPO note captures BOTH stop and start
    assert song.notes[1].hp_dest is True
    assert song.notes[1].hp_orig is True


def test_tempo_map_ritardando_no_double_slowdown_after_explicit_tempo_event():
    """P1-3b: Ritardando 0..4 (120->60) followed by explicit 60 BPM at beat 4 yields exact 3.7726s at beat 5."""
    tmap = TempoMap(
        tempo_events=[(0.0, 120.0), (4.0, 60.0)],
        default_bpm=120.0,
        ritardando=[RitardandoSegment(q_start=0.0, q_end=4.0, bpm_start=120.0, bpm_end=60.0, curve="log")],
    )
    # Exact integral 0..4 = 4 * ln(2) = 2.7725887s; beat 4..5 at 60 BPM = 1.0000s -> 3.7725887s
    assert tmap.q_to_clip_t(4.0) == pytest.approx(2.7725887, abs=1e-4)
    assert tmap.q_to_clip_t(5.0) == pytest.approx(3.7725887, abs=1e-4)


def test_tempo_map_multi_segment_symmetric_ramps():
    """Phase 2: Consecutive multi-segment ramps 0..4 (120->60), 4..8 (60), 8..12 (60->120) integrate symmetrically."""
    import math

    tmap = TempoMap(
        tempo_events=[(0.0, 120.0)],
        default_bpm=120.0,
        ritardando=[
            RitardandoSegment(q_start=0.0, q_end=4.0, bpm_start=120.0, bpm_end=60.0, curve="log"),
            RitardandoSegment(q_start=8.0, q_end=12.0, bpm_start=60.0, bpm_end=120.0, curve="log"),
        ],
    )
    ramp = 4.0 * math.log(2.0)  # 2.7725887s
    assert tmap.q_to_clip_t(4.0) == pytest.approx(ramp, abs=1e-4)
    assert tmap.q_to_clip_t(8.0) == pytest.approx(ramp + 4.0, abs=1e-4)
    assert tmap.q_to_clip_t(12.0) == pytest.approx(2.0 * ramp + 4.0, abs=1e-4)
    # After beat 12, tempo resumes at 120 BPM (0.5s per beat)
    assert tmap.q_to_clip_t(14.0) == pytest.approx(2.0 * ramp + 5.0, abs=1e-4)


def test_musicxml_repeated_drop_d_tuning_and_cross_voice_same_string_ties(tmp_path: Path):
    """Phase 2: Repeated Drop D <staff-tuning> preserves Drop D; cross-voice same-string ties never cross-bind."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Drop D Cross-Voice Ties</work-title></work>
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staff-details>
          <staff-lines>6</staff-lines>
          <staff-tuning line="1"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <!-- Voice 1: S1F5 on [0, 1] (untied!) -->
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice>
        <notations><technical><string>1</string><fret>5</fret></technical></notations>
      </note>
      <note><rest/><duration>3</duration><voice>1</voice></note>
      <backup><duration>4</duration></backup>
      <!-- Voice 2: rest [0, 3], then tied S1F5 starting at beat 3 -> beat 4 -->
      <note><rest/><duration>3</duration><voice>2</voice></note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>1</duration><voice>2</voice>
        <tie type="start"/>
        <notations><tied type="start"/><technical><string>1</string><fret>5</fret></technical></notations>
      </note>
    </measure>
    <measure number="2">
      <attributes>
        <staff-details>
          <staff-lines>6</staff-lines>
          <staff-tuning line="1"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <!-- Voice 2 tie stop at [4, 5] -->
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>1</duration><voice>2</voice>
        <tie type="stop"/>
        <notations><tied type="stop"/><technical><string>1</string><fret>5</fret></technical></notations>
      </note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "drop_d_voices.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_tab(p)
    assert song.tuning_name == "Drop D"
    assert song.tuning_by_str[6] == 38
    assert len(song.notes) == 2
    assert (song.notes[0].q0, song.notes[0].q1) == (pytest.approx(0.0), pytest.approx(1.0))
    assert (song.notes[1].q0, song.notes[1].q1) == (pytest.approx(3.0), pytest.approx(5.0))


def test_gp8_target_track_missing_bar_does_not_leak_track0(tmp_path: Path):
    """Phase 2: Multi-track GP8 where target track lacks a Bar entry must rest instead of reading Bars[0]."""
    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>Missing Bar Isolation</Title><Artist>Tester</Artist></Score>
  <MasterTrack>
    <Automations>
      <Automation><Type>Tempo</Type><Bar>0</Bar><Position>0</Position><Value>120 2</Value></Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0"><Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property></Properties></Track>
    <Track id="1"><Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property></Properties></Track>
  </Tracks>
  <MasterBars>
    <MasterBar><Time>4/4</Time><Bars>0</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>1 2</Bars></MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar>
    <Bar id="1"><Voices>0 -1 -1 -1</Voices></Bar>
    <Bar id="2"><Voices>1 -1 -1 -1</Voices></Bar>
  </Bars>
  <Voices>
    <Voice id="0"><Beats>0</Beats></Voice>
    <Voice id="1"><Beats>1</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="0"/><Notes>1</Notes></Beat>
  </Beats>
  <Rhythms><Rhythm id="0"><NoteValue>Quarter</NoteValue></Rhythm></Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>0</String></Property><Property name="Fret"><Fret>3</Fret></Property></Properties></Note>
    <Note id="1"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>15</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp = tmp_path / "missing_bar.gp"
    with zipfile.ZipFile(gp, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)

    song = parse_tab(gp, track_index=1)
    # Bar 1 had only track 0 -> track 1 must have NO note in Bar 1, only fret 15 in Bar 2!
    assert len(song.notes) == 1
    assert song.notes[0].bar == 2
    assert song.notes[0].fret == 15


def test_gp5_parser_contract_parity_mock(tmp_path: Path, monkeypatch):
    """Phase 2: GP5 adapter raises on out-of-range track_index, merges all voices, and warns on 7-string low notes."""
    import sys
    from types import SimpleNamespace
    from guitar_solo_visualizer.parsers.gp5 import parse_gp5

    def _mk_note(string: int, value: int):
        return SimpleNamespace(
            string=string,
            value=value,
            type="normal",
            effect=SimpleNamespace(
                bend=None, vibrato=False, slides=[], hammer=False,
                ghostNote=False, harmonic=None, palmMute=False,
            ),
        )

    def _mk_beat(notes, dur_val=4):
        return SimpleNamespace(
            notes=notes,
            duration=SimpleNamespace(value=dur_val, isDotted=False, tuplet=SimpleNamespace(enters=1, times=1)),
            effect=SimpleNamespace(chord=None, tapping=False),
        )

    # 7-string guitar track with 2 voices: voice 0 has string 7 (low B) + string 1 fret 12; voice 1 has string 2 fret 5
    tuning_7 = [SimpleNamespace(number=i + 1, value=v) for i, v in enumerate((64, 59, 55, 50, 45, 40, 35))]
    meas = SimpleNamespace(
        header=SimpleNamespace(timeSignature=SimpleNamespace(numerator=4, denominator=SimpleNamespace(value=4))),
        voices=[
            SimpleNamespace(beats=[_mk_beat([_mk_note(7, 2), _mk_note(1, 12)])]),
            SimpleNamespace(beats=[_mk_beat([_mk_note(2, 5)])]),
        ],
    )
    track = SimpleNamespace(strings=tuning_7, measures=[meas])
    fake_song = SimpleNamespace(title="Mock GP5", artist="Tester", tempo=120, tracks=[track])
    fake_gp = SimpleNamespace(
        parse=lambda _p: fake_song,
        NoteType=SimpleNamespace(normal="normal", tie="tie", dead="dead"),
        SlapEffect=SimpleNamespace(tapping="tapping"),
    )
    monkeypatch.setitem(sys.modules, "guitarpro", fake_gp)

    dummy = tmp_path / "mock.gp5"
    dummy.write_bytes(b"GP5")

    with pytest.raises(ValueError, match="Invalid track_index"):
        parse_gp5(dummy, track_index=5)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        song = parse_gp5(dummy, track_index=0)

    assert any(issubclass(w.category, UserWarning) and "6-string" in str(w.message) for w in caught)
    assert all(1 <= n.string <= 6 for n in song.notes)
    assert {(n.string, n.fret) for n in song.notes} == {(1, 12), (2, 5)}


def test_gp8_post_syncpoint_tempo_automations_linear_rit_accel_and_additive_time(tmp_path: Path):
    """Cat 1 & GP8 Endpoint <Linear>: GP7/GP8 endpoint <Linear>true</Linear> accel.+rit. + step change + additive Time."""
    import math
    from guitar_solo_visualizer.config import RenderConfig
    from guitar_solo_visualizer.renderer.engine import prepare_render_state

    # 1) Closed-form linear BPM integral check (`curve="linear"` must match exact 60*dq*ln(b1/b0)/(b1-b0) to < 1e-4s)
    tmap_lin = TempoMap(
        tempo_events=[(0.0, 120.0)],
        default_bpm=120.0,
        ritardando=[RitardandoSegment(q_start=0.0, q_end=4.0, bpm_start=120.0, bpm_end=60.0, curve="linear")],
    )
    assert tmap_lin.q_to_clip_t(4.0) == pytest.approx(4.0 * math.log(2.0), abs=1e-4)

    # 2) GP7/GP8 official endpoint <Linear>true</Linear> convention:
    #    - SyncPoints on Bars 0..1 (q=0..4 at 105 BPM -> t_last = 4 * 60/105 = 2.285714s, FrameOffset=100800)
    #    - Bar 0 (q=0): 105 BPM, Linear=false
    #    - Bar 1 (q=4): 105 BPM, Linear=false (anchor start of ramp)
    #    - Bar 2 (q=8): 168 BPM, Linear=true  -> linear ACCEL 105 -> 168 over q=4..8!
    #    - Bar 3 (q=12): 78 BPM, Linear=true  -> linear RIT   168 -> 78  over q=8..12!
    #    - Bar 3.5 (q=14): 180 BPM, Linear=false -> constant 78 over q=12..14, then step jump to 180 over q=14..16!
    #    - Bar 4 uses additive meter <Time>3+2/4</Time>
    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>Post-Sync Endpoint Linear Ramps</Title><Artist>Tester</Artist></Score>
  <MasterTrack>
    <Automations>
      <Automation><Type>SyncPoint</Type><Value><BarIndex>0</BarIndex><FrameOffset>0</FrameOffset><ModifiedTempo>105.0</ModifiedTempo></Value></Automation>
      <Automation><Type>SyncPoint</Type><Value><BarIndex>1</BarIndex><FrameOffset>100800</FrameOffset><ModifiedTempo>105.0</ModifiedTempo></Value></Automation>
      <Automation><Type>Tempo</Type><Linear>false</Linear><Bar>0</Bar><Position>0</Position><Value>105 2</Value></Automation>
      <Automation><Type>Tempo</Type><Linear>false</Linear><Bar>1</Bar><Position>0</Position><Value>105 2</Value></Automation>
      <Automation><Type>Tempo</Type><Linear>true</Linear><Bar>2</Bar><Position>0</Position><Value>168 2</Value></Automation>
      <Automation><Type>Tempo</Type><Linear>true</Linear><Bar>3</Bar><Position>0</Position><Value>78 2</Value></Automation>
      <Automation><Type>Tempo</Type><Linear>false</Linear><Bar>3</Bar><Position>0.5</Position><Value>180 2</Value></Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0"><Properties><Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property></Properties></Track>
  </Tracks>
  <MasterBars>
    <MasterBar><Time>4/4</Time><Bars>0</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>1</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>2</Bars></MasterBar>
    <MasterBar><Time>4/4</Time><Bars>3</Bars></MasterBar>
    <MasterBar><Time>3+2/4</Time><Bars>4</Bars></MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar>
    <Bar id="1"><Voices>1 -1 -1 -1</Voices></Bar>
    <Bar id="2"><Voices>2 -1 -1 -1</Voices></Bar>
    <Bar id="3"><Voices>3 -1 -1 -1</Voices></Bar>
    <Bar id="4"><Voices>4 -1 -1 -1</Voices></Bar>
  </Bars>
  <Voices>
    <Voice id="0"><Beats>0</Beats></Voice>
    <Voice id="1"><Beats>1</Beats></Voice>
    <Voice id="2"><Beats>2</Beats></Voice>
    <Voice id="3"><Beats>3 4</Beats></Voice>
    <Voice id="4"><Beats>5</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="2"><Rhythm ref="0"/><Notes>0</Notes></Beat>
    <Beat id="3"><Rhythm ref="1"/><Notes>0</Notes></Beat>
    <Beat id="4"><Rhythm ref="1"/><Notes>0</Notes></Beat>
    <Beat id="5"><Rhythm ref="0"/><Notes>0</Notes></Beat>
  </Beats>
  <Rhythms>
    <Rhythm id="0"><NoteValue>Whole</NoteValue></Rhythm>
    <Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm>
  </Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>12</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp_path = tmp_path / "post_sync_ramps.gp"
    with zipfile.ZipFile(gp_path, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)

    song = parse_tab(gp_path)
    assert len(song.tempo_ramps) == 2
    assert (song.tempo_ramps[0].bpm_start, song.tempo_ramps[0].bpm_end) == (105.0, 168.0)
    assert (song.tempo_ramps[1].bpm_start, song.tempo_ramps[1].bpm_end) == (168.0, 78.0)
    assert song.bars[4].time_sig == "3+2/4"
    assert song.bars[4].beat_groups == [3, 2]

    t_sync1 = 100800 / 44100.0  # 2.2857143s
    dt_accel = (60.0 * 4.0 / (168.0 - 105.0)) * math.log(168.0 / 105.0)
    dt_rit = (60.0 * 4.0 / (78.0 - 168.0)) * math.log(78.0 / 168.0)
    dt_const78 = 2.0 * (60.0 / 78.0)
    dt_step180 = 2.0 * (60.0 / 180.0)
    expected_note_t0s = [
        0.0,
        t_sync1,
        t_sync1 + dt_accel,
        t_sync1 + dt_accel + dt_rit,
        t_sync1 + dt_accel + dt_rit + dt_const78,
        t_sync1 + dt_accel + dt_rit + dt_const78 + dt_step180,
    ]
    assert len(song.notes) == len(expected_note_t0s)
    for idx, (note, exp_t) in enumerate(zip(song.notes, expected_note_t0s)):
        assert abs(note.t0 - exp_t) < 0.001, f"Note #{idx} drifted: got {note.t0:.4f}s vs expected {exp_t:.4f}s"

    # Verify default render pipeline preserves these exact post-SyncPoint timestamps
    state = prepare_render_state(
        RenderConfig(
            video=str(DEMO_DIR / "demo_video.mp4"),
            tab=str(gp_path),
            resolution="720p",
            fps=15,
            workers=1,
        )
    )
    try:
        for idx, exp_t in enumerate(expected_note_t0s):
            assert abs(state.data["notes"][idx]["t0"] - exp_t) < 0.001
    finally:
        import shutil
        if state.temp_dir and state.temp_dir.exists():
            shutil.rmtree(state.temp_dir, ignore_errors=True)


def test_gp5_mid_song_instant_and_gradual_mixtable_tempo_changes(tmp_path: Path, monkeypatch):
    """GP5 mid-song beat.effect.mixTableChange.tempo: instant 120->60 BPM AND gradual ramp integration."""
    import math
    import sys
    from types import SimpleNamespace
    from guitar_solo_visualizer.parsers.gp5 import parse_gp5

    def _mk_note(fret: int):
        return SimpleNamespace(
            string=1,
            value=fret,
            type="normal",
            effect=SimpleNamespace(
                bend=None, vibrato=False, slides=[], hammer=False,
                ghostNote=False, harmonic=None, palmMute=False,
            ),
        )

    def _mk_beat(fret: int, dur_val: int = 8, tempo_val: int | None = None, tempo_dur: int = 0):
        mtc = (
            SimpleNamespace(tempo=SimpleNamespace(value=tempo_val, duration=tempo_dur))
            if tempo_val is not None
            else None
        )
        return SimpleNamespace(
            notes=[_mk_note(fret)],
            duration=SimpleNamespace(value=dur_val, isDotted=False, tuplet=SimpleNamespace(enters=1, times=1)),
            effect=SimpleNamespace(chord=None, slapEffect=None, mixTableChange=mtc),
        )

    tuning_6 = [SimpleNamespace(number=i + 1, value=v) for i, v in enumerate((64, 59, 55, 50, 45, 40))]
    dummy = tmp_path / "tempo_change.gp5"
    dummy.write_bytes(b"GP5")

    # 1) Constant 120 BPM baseline (8 eighth notes = 2.00s)
    beats_const = [_mk_beat(i, dur_val=8) for i in range(8)]
    m_const = SimpleNamespace(
        header=SimpleNamespace(timeSignature=SimpleNamespace(numerator=4, denominator=SimpleNamespace(value=4))),
        voices=[SimpleNamespace(beats=beats_const)],
    )
    fake_const = SimpleNamespace(title="Const GP5", artist="T", tempo=120, tracks=[SimpleNamespace(strings=tuning_6, measures=[m_const])])
    monkeypatch.setitem(
        sys.modules,
        "guitarpro",
        SimpleNamespace(
            parse=lambda _p: fake_const,
            NoteType=SimpleNamespace(normal="normal", tie="tie", dead="dead"),
            SlapEffect=SimpleNamespace(tapping="tapping"),
        ),
    )
    s_const = parse_gp5(dummy)
    assert [round(n.t0, 4) for n in s_const.notes] == [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
    assert s_const.clip_duration == pytest.approx(2.0, abs=1e-4)

    # 2) Instant 120 -> 60 BPM on 4th eighth note (Wait: 4 eighth notes @ 120 = 0.0, 0.25, 0.50, 0.75; then at q=2.0 -> 60 BPM!)
    #    Let's test instant 120 -> 60 BPM on note #3 (index 2, q=1.0 -> 0.50s) or index 4 (q=2.0 -> 1.00s):
    #    Notes 0..3 @ 120 BPM (eighths: 0.00, 0.25, 0.50, 0.75s), then at note 4 (q=2.0 -> t=1.00s) switch 120->60 BPM:
    #    5 subsequent eighth notes (0.50s each) land at exact 1.00, 1.50, 2.00, 2.50, 3.00s; total length 3.50s!
    m1 = SimpleNamespace(
        header=SimpleNamespace(timeSignature=SimpleNamespace(numerator=4, denominator=SimpleNamespace(value=4))),
        voices=[SimpleNamespace(beats=[
            _mk_beat(0, 8), _mk_beat(1, 8), _mk_beat(2, 8), _mk_beat(3, 8),
            _mk_beat(4, 8, tempo_val=60, tempo_dur=0), _mk_beat(5, 8), _mk_beat(6, 8), _mk_beat(7, 8),
        ])],
    )
    m2 = SimpleNamespace(
        header=SimpleNamespace(timeSignature=SimpleNamespace(numerator=1, denominator=SimpleNamespace(value=8))),
        voices=[SimpleNamespace(beats=[_mk_beat(8, 8)])],
    )
    fake_step = SimpleNamespace(title="Step GP5", artist="T", tempo=120, tracks=[SimpleNamespace(strings=tuning_6, measures=[m1, m2])])
    monkeypatch.setitem(
        sys.modules,
        "guitarpro",
        SimpleNamespace(
            parse=lambda _p: fake_step,
            NoteType=SimpleNamespace(normal="normal", tie="tie", dead="dead"),
            SlapEffect=SimpleNamespace(tapping="tapping"),
        ),
    )
    s_step = parse_gp5(dummy)
    expected_step = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert len(s_step.notes) == len(expected_step)
    for n, exp_t in zip(s_step.notes, expected_step):
        assert n.t0 == pytest.approx(exp_t, abs=1e-4)
    assert s_step.clip_duration == pytest.approx(3.5, abs=1e-4)

    # 3) Gradual ramp (duration=2 beats: 120 -> 60 BPM over q=0..2, then 60 BPM over q=2..4)
    m_grad = SimpleNamespace(
        header=SimpleNamespace(timeSignature=SimpleNamespace(numerator=4, denominator=SimpleNamespace(value=4))),
        voices=[SimpleNamespace(beats=[
            _mk_beat(0, 2, tempo_val=60, tempo_dur=2),  # half note q=0..2 with 2-beat ramp 120->60
            _mk_beat(2, 2),                             # half note q=2..4 at 60 BPM (= 2.0s)
        ])],
    )
    fake_grad = SimpleNamespace(title="Grad GP5", artist="T", tempo=120, tracks=[SimpleNamespace(strings=tuning_6, measures=[m_grad])])
    monkeypatch.setitem(
        sys.modules,
        "guitarpro",
        SimpleNamespace(
            parse=lambda _p: fake_grad,
            NoteType=SimpleNamespace(normal="normal", tie="tie", dead="dead"),
            SlapEffect=SimpleNamespace(tapping="tapping"),
        ),
    )
    s_grad = parse_gp5(dummy)
    dt_ramp = 2.0 * math.log(2.0)  # 60 * 2 / (-60) * ln(60/120) = 2*ln(2)
    assert s_grad.notes[0].t0 == pytest.approx(0.0, abs=1e-4)
    assert s_grad.notes[1].t0 == pytest.approx(dt_ramp, abs=1e-4)
    assert s_grad.notes[1].t1 == pytest.approx(dt_ramp + 2.0, abs=1e-4)


def test_musicxml_all_33_w3c_harmony_kinds_and_unknown_kind_warning(tmp_path: Path):
    """W3C MusicXML 4.0 <harmony><kind> full 33-kind table, accurate minor modes without text attr, and unknown kind warning."""
    from guitar_solo_visualizer.analysis import format_tab_summary, load_analysis_for_song
    from guitar_solo_visualizer.parsers.musicxml import KIND_TO_SUFFIX
    from guitar_solo_visualizer.theory.chords import parse_chord_symbol

    # Verify full 33 W3C MusicXML 4.0 <kind-value> enumeration is present
    required_33 = {
        "major", "minor", "augmented", "diminished",
        "dominant", "major-seventh", "minor-seventh", "diminished-seventh",
        "augmented-seventh", "half-diminished", "major-minor",
        "major-sixth", "minor-sixth",
        "dominant-ninth", "major-ninth", "minor-ninth",
        "dominant-11th", "major-11th", "minor-11th",
        "dominant-13th", "major-13th", "minor-13th",
        "suspended-second", "suspended-fourth", "power",
        "neapolitan", "italian", "french", "german", "pedal", "tristan", "other", "none",
    }
    assert required_33.issubset(set(KIND_TO_SUFFIX.keys()))

    # MusicXML WITHOUT text="..." attribute across extended minor/major/dom/half-dim + unknown kind
    chord_specs = [
        ("C", "minor-11th"),
        ("D", "minor-13th"),
        ("F", "major-11th"),
        ("G", "dominant-13th"),
        ("A", "minor-ninth"),
        ("B", "half-diminished"),
        ("E", "major-minor"),
        ("E", "augmented-seventh"),
        ("C", "none"),
        ("G", "custom-mystery"),
    ]
    meas_xml = []
    for idx, (step, kind) in enumerate(chord_specs, start=1):
        attrs = "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes><direction><sound tempo='120'/></direction>" if idx == 1 else ""
        meas_xml.append(
            f"<measure number='{idx}'>{attrs}"
            f"<harmony><root><root-step>{step}</root-step></root><kind>{kind}</kind></harmony>"
            f"<note><pitch><step>{step}</step><octave>4</octave></pitch><duration>4</duration>"
            f"<notations><technical><string>1</string><fret>0</fret></technical></notations></note>"
            f"</measure>"
        )
    xml = (
        "<?xml version='1.0' encoding='UTF-8'?>"
        "<score-partwise version='4.0'>"
        "<work><work-title>W3C Kinds Test</work-title></work>"
        "<part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>"
        f"<part id='P1'>{''.join(meas_xml)}</part></score-partwise>"
    )
    xml_path = tmp_path / "w3c_kinds.musicxml"
    xml_path.write_text(xml, encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        song = parse_tab(xml_path)

    assert any(issubclass(w.category, UserWarning) and "custom-mystery" in str(w.message) for w in caught)
    hints = [b.chord_hint for b in song.bars]
    assert hints[:9] == ["Cm11", "Dm13", "Fmaj11", "G13", "Am9", "Bm7b5", "EmMaj7", "Eaug7", "N.C."]
    assert "custom-mystery" in hints[9] and hints[9] != "G"

    # Downstream chord theory, zero-AI phrases, and tab summary preserve minor mode accurately
    assert parse_chord_symbol("Cm11").mode == "min"
    assert parse_chord_symbol("Dm13").mode == "min"
    assert parse_chord_symbol("Am9").mode == "min"
    assert parse_chord_symbol("Bm7b5").mode == "min"
    assert parse_chord_symbol("Fmaj11").mode == "maj"
    assert parse_chord_symbol("G13").mode == "dom"

    summary = format_tab_summary(song)
    assert "[Chord: Cm11]" in summary and "[Chord: Dm13]" in summary
    rep = load_analysis_for_song(song, None, language="en")
    assert rep.phrases[0].b_chord == "Cm11" and rep.phrases[0].b_mode == "min"
    assert rep.phrases[1].b_chord == "Dm13" and rep.phrases[1].b_mode == "min"


def test_intra_bar_multi_chord_changes_gp8_musicxml_gp5_and_zero_ai_fallback(tmp_path: Path, monkeypatch):
    """Zero-AI intra-measure multi-chord support across GP8, MusicXML, and GP5 + real-time Card3 & fretboard chord switch."""
    import sys
    from types import SimpleNamespace
    from guitar_solo_visualizer.analysis import apply_analysis_to_song, format_tab_summary, load_analysis_for_song
    from guitar_solo_visualizer.parsers.gp5 import parse_gp5
    from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
    from guitar_solo_visualizer.renderer.engine import _build_ui_timelines
    from guitar_solo_visualizer.themes import get_theme
    from guitar_solo_visualizer.theory.chords import DEFAULT_TUNING_BY_STR, get_position_chord_tones

    # 1) GP8 with Bar 1 having Beat 1 = Ebm9 (q=0.0, t=0.0s) and Beat 3 = Gbmaj7 (q=2.0, t=1.0s @ 120 BPM)
    #    Note 0 (q=0.0, t=0.0s) and Note 1 (q=2.0, t=1.0s) both play Bb3 (String 3 Fret 3, MIDI 58):
    #    Over Ebm9 -> Bb is 5th ("5"); over Gbmaj7 -> Bb is major 3rd ("3")!
    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>Intra-Bar Dual Chords</Title><Artist>Tester</Artist></Score>
  <MasterTrack>
    <Automations>
      <Automation><Type>Tempo</Type><Linear>false</Linear><Bar>0</Bar><Position>0</Position><Value>120 2</Value></Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Properties>
        <Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>
        <Property name="DiagramCollection">
          <Items>
            <Item id="10" name="Ebm9"/>
            <Item id="11" name="Gbmaj7"/>
          </Items>
        </Property>
      </Properties>
    </Track>
  </Tracks>
  <MasterBars><MasterBar><Time>4/4</Time><Bars>0</Bars></MasterBar></MasterBars>
  <Bars><Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar></Bars>
  <Voices><Voice id="0"><Beats>0 1</Beats></Voice></Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Chord>10</Chord><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="0"/><Chord>11</Chord><Notes>0</Notes></Beat>
  </Beats>
  <Rhythms><Rhythm id="0"><NoteValue>Half</NoteValue></Rhythm></Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>3</String></Property><Property name="Fret"><Fret>3</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp_path = tmp_path / "dual_chords.gp"
    with zipfile.ZipFile(gp_path, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)

    # 2) Equivalent MusicXML with two <harmony> elements inside Measure 1 (beat 1 Ebm9, beat 3 Gbmaj7)
    xml = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Intra-Bar Dual Chords XML</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>E</root-step><root-alter>-1</root-alter></root><kind>minor-ninth</kind></harmony>
      <note><pitch><step>B</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration>
        <notations><technical><string>3</string><fret>3</fret></technical></notations></note>
      <harmony><root><root-step>G</root-step><root-alter>-1</root-alter></root><kind>major-seventh</kind></harmony>
      <note><pitch><step>B</step><alter>-1</alter><octave>3</octave></pitch><duration>2</duration>
        <notations><technical><string>3</string><fret>3</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_path = tmp_path / "dual_chords.musicxml"
    xml_path.write_text(xml, encoding="utf-8")

    # 3) Equivalent GP5 mock with beat 1 Ebm9 and beat 3 Gbmaj7
    def _mk_gp5_beat(chord_name: str):
        n = SimpleNamespace(
            string=3, value=3, type="normal",
            effect=SimpleNamespace(bend=None, vibrato=False, slides=[], hammer=False, ghostNote=False, harmonic=None, palmMute=False),
        )
        return SimpleNamespace(
            notes=[n],
            duration=SimpleNamespace(value=2, isDotted=False, tuplet=SimpleNamespace(enters=1, times=1)),
            effect=SimpleNamespace(chord=SimpleNamespace(name=chord_name), slapEffect=None, mixTableChange=None),
        )

    tuning_6 = [SimpleNamespace(number=i + 1, value=v) for i, v in enumerate((64, 59, 55, 50, 45, 40))]
    meas_gp5 = SimpleNamespace(
        header=SimpleNamespace(timeSignature=SimpleNamespace(numerator=4, denominator=SimpleNamespace(value=4))),
        voices=[SimpleNamespace(beats=[_mk_gp5_beat("Ebm9"), _mk_gp5_beat("Gbmaj7")])],
    )
    fake_gp5_song = SimpleNamespace(title="Dual GP5", artist="T", tempo=120, tracks=[SimpleNamespace(strings=tuning_6, measures=[meas_gp5])])
    monkeypatch.setitem(
        sys.modules,
        "guitarpro",
        SimpleNamespace(
            parse=lambda _p: fake_gp5_song,
            NoteType=SimpleNamespace(normal="normal", tie="tie", dead="dead"),
            SlapEffect=SimpleNamespace(tapping="tapping"),
        ),
    )
    gp5_path = tmp_path / "dual_chords.gp5"
    gp5_path.write_bytes(b"GP5")

    theme = get_theme("dark_souls")
    for label, song in [
        ("gp8", parse_tab(gp_path)),
        ("musicxml", parse_tab(xml_path)),
        ("gp5", parse_gp5(gp5_path)),
    ]:
        assert song.bars[0].chord_hint == "Ebm9", label
        assert len(song.bars[0].chord_events) == 2, label
        assert song.bars[0].chord_events[0]["chord"] == "Ebm9"
        assert song.bars[0].chord_events[0]["q"] == pytest.approx(0.0, abs=1e-6)
        assert song.bars[0].chord_events[1]["chord"] == "Gbmaj7"
        assert song.bars[0].chord_events[1]["q"] == pytest.approx(2.0, abs=1e-6)

        summary = format_tab_summary(song)
        assert "[Chords: Ebm9(b1) -> Gbmaj7(b3)]" in summary, label

        rep = load_analysis_for_song(song, None, language="en")
        assert len(rep.phrases) == 2, label
        assert rep.phrases[0].b_chord == "Ebm9" and rep.phrases[0].t0 == pytest.approx(0.0, abs=1e-6) and rep.phrases[0].t1 == pytest.approx(1.0, abs=1e-6)
        assert rep.phrases[1].b_chord == "Gbmaj7" and rep.phrases[1].t0 == pytest.approx(1.0, abs=1e-6) and rep.phrases[1].t1 == pytest.approx(2.0, abs=1e-6)

        applied = apply_analysis_to_song(song, rep)
        data = applied.to_dict()
        phrases, _, _ = _build_ui_timelines(data, theme)
        # Card 3 landing degree over Ebm9 (t=0.2s) vs Gbmaj7 (t=1.2s) for the SAME pitch Bb3!
        ld_beat1 = get_realtime_landing_display(0.2, data, phrases, data["notes"][0], 1.0, None, theme, language="en")
        ld_beat3 = get_realtime_landing_display(1.2, data, phrases, data["notes"][1], 1.0, None, theme, language="en")
        assert ld_beat1 is not None and ld_beat1[0] == "5", (label, ld_beat1)
        assert ld_beat3 is not None and ld_beat3[0] == "3", (label, ld_beat3)

        # Fretboard chord-tone sets differ cleanly between beat 1 (Ebm9) and beat 3 (Gbmaj7)
        ct1 = {(s, f, d) for s, f, d, _ in get_position_chord_tones(phrases[0]["backing"], DEFAULT_TUNING_BY_STR, 1, 6)}
        ct2 = {(s, f, d) for s, f, d, _ in get_position_chord_tones(phrases[1]["backing"], DEFAULT_TUNING_BY_STR, 1, 6)}
        assert ct1 != ct2


def test_musicxml_transpose_octave_change_inferred_vs_explicit_technical(tmp_path: Path):
    """MusicXML <transpose><octave-change>-1</octave-change> must apply before inferring string/fret, never double-transpose explicit technical."""
    from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
    from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
    from guitar_solo_visualizer.renderer.engine import _build_ui_timelines
    from guitar_solo_visualizer.themes import get_theme

    # A) Transposing guitar clef (<octave-change>-1</octave-change>): written E3 & A4 -> sounding E2 (40, S6F0) & A3 (57, S4F7)
    xml_transposed = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Transposed Guitar</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>2</duration></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    # B) Untransposed concert-pitch reference: sounding E2 & A3 without <transpose>
    xml_concert = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Concert Guitar</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>E</root-step></root><kind>minor</kind></harmony>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>2</duration></note>
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>2</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    # C) Transposing guitar clef WITH explicit <technical><string>/<fret> (must NOT double-transpose!)
    xml_explicit = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Explicit Tech Transposed</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <direction><sound tempo='120'/></direction>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>2</duration>
        <notations><technical><string>6</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>2</duration>
        <notations><technical><string>4</string><fret>7</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    # D) Chromatic + octave transpose (-2 chromatic, -1 octave = -14 semitones): written F#3 (54) -> sounding E2 (40)
    xml_chrom = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Chromatic Transposed</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose><chromatic>-2</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <direction><sound tempo='120'/></direction>
      <note><pitch><step>F</step><alter>1</alter><octave>3</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>
"""
    p_tr = tmp_path / "tr.musicxml"
    p_cc = tmp_path / "cc.musicxml"
    p_ex = tmp_path / "ex.musicxml"
    p_ch = tmp_path / "ch.musicxml"
    p_tr.write_text(xml_transposed, encoding="utf-8")
    p_cc.write_text(xml_concert, encoding="utf-8")
    p_ex.write_text(xml_explicit, encoding="utf-8")
    p_ch.write_text(xml_chrom, encoding="utf-8")

    s_tr = parse_tab(p_tr)
    s_cc = parse_tab(p_cc)
    s_ex = parse_tab(p_ex)
    s_ch = parse_tab(p_ch)

    assert [(n.midi, n.string, n.fret, n.pitch_name) for n in s_tr.notes] == [
        (40, 6, 0, "E2"),
        (57, 3, 2, "A3"),
    ]
    assert [(n.midi, n.string, n.fret, n.pitch_name) for n in s_tr.notes] == [
        (n.midi, n.string, n.fret, n.pitch_name) for n in s_cc.notes
    ]
    assert [(n.midi, n.string, n.fret, n.pitch_name) for n in s_ex.notes] == [
        (40, 6, 0, "E2"),
        (57, 4, 7, "A3"),
    ]
    assert [(n.midi, n.string, n.fret, n.pitch_name) for n in s_ch.notes] == [(40, 6, 0, "E2")]

    # Card 3 landing display matches identically between transposed and concert-pitch scores
    theme = get_theme("dark_souls")
    d_tr = apply_analysis_to_song(s_tr, load_analysis_for_song(s_tr, None, language="en")).to_dict()
    d_cc = apply_analysis_to_song(s_cc, load_analysis_for_song(s_cc, None, language="en")).to_dict()
    ph_tr, _, _ = _build_ui_timelines(d_tr, theme)
    ph_cc, _, _ = _build_ui_timelines(d_cc, theme)
    assert get_realtime_landing_display(0.2, d_tr, ph_tr, d_tr["notes"][0], 1.0, None, theme, language="en") == (
        get_realtime_landing_display(0.2, d_cc, ph_cc, d_cc["notes"][0], 1.0, None, theme, language="en")
    )
    assert get_realtime_landing_display(1.2, d_tr, ph_tr, d_tr["notes"][1], 1.0, None, theme, language="en") == (
        get_realtime_landing_display(1.2, d_cc, ph_cc, d_cc["notes"][1], 1.0, None, theme, language="en")
    )


def test_musicxml_harmony_offset_equivalence_4_4_and_3_4(tmp_path: Path):
    """MusicXML <harmony><offset> (in divisions) must produce identical chord_events, zero-AI phrases, and Card 3 degrees as inline <harmony> placement."""
    from guitar_solo_visualizer.analysis import apply_analysis_to_song, generate_fallback_phrases, load_analysis_for_song
    from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
    from guitar_solo_visualizer.renderer.engine import _build_ui_timelines
    from guitar_solo_visualizer.themes import get_theme

    # Pair 1: 4/4 @ 120 BPM (divisions=4): C at beat 1 (q=0), F at beat 3 (q=2 -> offset=8)
    # Note 0: C4 (t=0.0s, R over C); Note 1: F4 (t=1.0s, R over F, would be 4 if F were dropped!)
    xml_44_offset = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Offset 4/4</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <harmony><root><root-step>F</root-step></root><kind>major</kind><offset>8</offset></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>1</string><fret>1</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_44_inline = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Inline 4/4</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>2</string><fret>1</fret></technical></notations></note>
      <harmony><root><root-step>F</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>1</string><fret>1</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""

    # Pair 2: 3/4 @ 90 BPM (divisions=4): G7 at beat 1 (q=0), C at beat 2 (q=1 -> offset=4)
    xml_34_offset = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Offset 3/4</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>4</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='90'/></direction>
      <harmony><root><root-step>G</root-step></root><kind>dominant</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind>major</kind><offset>4</offset></harmony>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration>
        <notations><technical><string>3</string><fret>0</fret></technical></notations></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    xml_34_inline = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Inline 3/4</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>4</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='90'/></direction>
      <harmony><root><root-step>G</root-step></root><kind>dominant</kind></harmony>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration>
        <notations><technical><string>3</string><fret>0</fret></technical></notations></note>
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration>
        <notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""

    theme = get_theme("dark_souls")
    for name, txt_off, txt_inl, exp_chords, exp_deg0, exp_deg1 in [
        ("4_4_120", xml_44_offset, xml_44_inline, ["C", "F"], "R", "R"),
        ("3_4_90", xml_34_offset, xml_34_inline, ["G7", "C"], "R", "3"),
    ]:
        p_off = tmp_path / f"{name}_off.musicxml"
        p_inl = tmp_path / f"{name}_inl.musicxml"
        p_off.write_text(txt_off, encoding="utf-8")
        p_inl.write_text(txt_inl, encoding="utf-8")

        s_off = parse_tab(p_off)
        s_inl = parse_tab(p_inl)
        assert s_off.bars[0].chord_events == s_inl.bars[0].chord_events, name
        assert [ev["chord"] for ev in s_off.bars[0].chord_events] == exp_chords, name

        fb_off = generate_fallback_phrases(s_off, language="en")
        fb_inl = generate_fallback_phrases(s_inl, language="en")
        assert [(p.b_chord, round(p.t0, 6), round(p.t1, 6)) for p in fb_off] == [
            (p.b_chord, round(p.t0, 6), round(p.t1, 6)) for p in fb_inl
        ], name

        d_off = apply_analysis_to_song(s_off, load_analysis_for_song(s_off, None, language="en")).to_dict()
        d_inl = apply_analysis_to_song(s_inl, load_analysis_for_song(s_inl, None, language="en")).to_dict()
        ph_off, _, _ = _build_ui_timelines(d_off, theme)
        ph_inl, _, _ = _build_ui_timelines(d_inl, theme)
        t_eval0 = d_off["notes"][0]["t0"] + 0.05
        t_eval1 = d_off["notes"][1]["t0"] + 0.05
        ld0_off = get_realtime_landing_display(t_eval0, d_off, ph_off, d_off["notes"][0], 1.0, None, theme, language="en")
        ld0_inl = get_realtime_landing_display(t_eval0, d_inl, ph_inl, d_inl["notes"][0], 1.0, None, theme, language="en")
        ld1_off = get_realtime_landing_display(t_eval1, d_off, ph_off, d_off["notes"][1], 1.0, None, theme, language="en")
        ld1_inl = get_realtime_landing_display(t_eval1, d_inl, ph_inl, d_inl["notes"][1], 1.0, None, theme, language="en")
        assert ld0_off == ld0_inl and ld0_off is not None and ld0_off[0] == exp_deg0
        assert ld1_off == ld1_inl and ld1_off is not None and ld1_off[0] == exp_deg1


def test_musicxml_direction_offset_sound_yes_negative_and_layout_only(tmp_path: Path):
    """W3C MusicXML 4.0 <direction><offset sound='yes'> shifts tempo timing (+ and -); sound='no' or default stays layout-only."""
    def _wrap_m1(body: str) -> str:
        return (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<score-partwise version='4.0'>"
            "<work><work-title>Direction Offset</work-title></work>"
            "<part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>"
            f"<part id='P1'><measure number='1'>"
            "<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            f"{body}</measure></part></score-partwise>"
        )

    note_q = "<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>"

    # 1) Positive <offset sound="yes">4</offset> (4/2 = +2 quarter notes -> q=2.0: 120 BPM -> 60 BPM)
    xml_pos_off = _wrap_m1(
        "<direction><sound tempo='120'/></direction>"
        "<direction><offset sound='yes'>4</offset><sound tempo='60'/></direction>"
        + note_q * 4
    )
    xml_pos_ref = _wrap_m1(
        "<direction><sound tempo='120'/></direction>"
        + note_q * 2
        + "<direction><sound tempo='60'/></direction>"
        + note_q * 2
    )

    # 2) Negative <offset sound="yes">-2</offset> at cur_q=2.0 (-2/2 = -1 -> q=1.0: 120 BPM -> 60 BPM)
    xml_neg_off = _wrap_m1(
        "<direction><sound tempo='120'/></direction>"
        + note_q * 2
        + "<direction><offset sound='yes'>-2</offset><sound tempo='60'/></direction>"
        + note_q * 2
    )
    xml_neg_ref = _wrap_m1(
        "<direction><sound tempo='120'/></direction>"
        + note_q
        + "<direction><sound tempo='60'/></direction>"
        + note_q * 3
    )

    # 3) Layout-only <offset sound="no">4</offset> and default <offset>4</offset> (must NOT shift playback time!)
    xml_no_snd = _wrap_m1(
        "<direction><sound tempo='120'/></direction>"
        "<direction><offset sound='no'>4</offset><sound tempo='60'/></direction>"
        + note_q * 4
    )
    xml_def_off = _wrap_m1(
        "<direction><sound tempo='120'/></direction>"
        "<direction><offset>4</offset><sound tempo='60'/></direction>"
        + note_q * 4
    )

    for label, a_xml, b_xml, exp_t0s in [
        ("pos_sound_yes", xml_pos_off, xml_pos_ref, [0.0, 0.5, 1.0, 2.0]),
        ("neg_sound_yes", xml_neg_off, xml_neg_ref, [0.0, 0.5, 1.5, 2.5]),
        ("sound_no_layout", xml_no_snd, xml_def_off, [0.0, 1.0, 2.0, 3.0]),
    ]:
        pa = tmp_path / f"{label}_a.musicxml"
        pb = tmp_path / f"{label}_b.musicxml"
        pa.write_text(a_xml, encoding="utf-8")
        pb.write_text(b_xml, encoding="utf-8")
        sa, sb = parse_tab(pa), parse_tab(pb)
        assert len(sa.notes) == len(sb.notes) == len(exp_t0s), label
        for idx, (na, nb, exp_t) in enumerate(zip(sa.notes, sb.notes, exp_t0s)):
            assert abs(na.t0 - nb.t0) < 1e-9, f"{label} note #{idx}: {na.t0} != {nb.t0}"
            assert abs(na.t0 - exp_t) < 1e-9, f"{label} note #{idx}: {na.t0} != {exp_t}"


def test_musicxml_metronome_non_numeric_fallback_to_sound_tempo(tmp_path: Path):
    """Non-numeric <metronome><per-minute> (e.g. 'ca. 60', '60-64') must fall back to sibling <sound tempo='60'/> with 0.000ms error."""
    def _mk_xml(direction_inner: str) -> str:
        note_q = "<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>"
        return (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<score-partwise version='4.0'>"
            "<work><work-title>Metronome Fallback</work-title></work>"
            "<part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>"
            f"<part id='P1'><measure number='1'>"
            "<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            f"<direction>{direction_inner}</direction>"
            f"{note_q * 4}</measure></part></score-partwise>"
        )

    xml_ref = _mk_xml("<direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60</per-minute></metronome></direction-type>")
    xml_ca = _mk_xml("<direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>ca. 60</per-minute></metronome></direction-type><sound tempo='60'/>")
    xml_rng = _mk_xml("<direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60-64</per-minute></metronome></direction-type><sound tempo='60'/>")

    p_ref = tmp_path / "ref.musicxml"
    p_ca = tmp_path / "ca.musicxml"
    p_rng = tmp_path / "rng.musicxml"
    p_ref.write_text(xml_ref, encoding="utf-8")
    p_ca.write_text(xml_ca, encoding="utf-8")
    p_rng.write_text(xml_rng, encoding="utf-8")

    s_ref, s_ca, s_rng = parse_tab(p_ref), parse_tab(p_ca), parse_tab(p_rng)
    assert s_ca.bpm == pytest.approx(60.0) and s_rng.bpm == pytest.approx(60.0)
    for idx in range(4):
        assert abs(s_ca.notes[idx].t0 - s_ref.notes[idx].t0) < 1e-9
        assert abs(s_rng.notes[idx].t0 - s_ref.notes[idx].t0) < 1e-9
        assert abs(s_ca.notes[idx].t0 - float(idx)) < 1e-9


def test_musicxml_harmony_degree_alter_add_subtract_full_pipeline(tmp_path: Path):
    """MusicXML <harmony><degree> (alter/add/subtract) propagates through chord symbol, summary, phrases, and fretboard chord tones."""
    from guitar_solo_visualizer.analysis import format_tab_summary, load_analysis_for_song
    from guitar_solo_visualizer.theory.chords import DEFAULT_TUNING_BY_STR, get_position_chord_tones, parse_chord_symbol

    xml = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Harmony Degrees</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony>
        <root><root-step>C</root-step></root><kind>dominant</kind>
        <degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>
      </harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>1</fret></technical></notations></note>
    </measure>
    <measure number='2'>
      <harmony>
        <root><root-step>F</root-step></root><kind>dominant</kind>
        <degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree>
      </harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>1</fret></technical></notations></note>
    </measure>
    <measure number='3'>
      <harmony>
        <root><root-step>C</root-step></root><kind>major</kind>
        <degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>
      </harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>2</string><fret>3</fret></technical></notations></note>
    </measure>
    <measure number='4'>
      <harmony>
        <root><root-step>C</root-step></root><kind>dominant</kind>
        <degree><degree-value>5</degree-value><degree-alter>0</degree-alter><degree-type>subtract</degree-type></degree>
      </harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "degrees.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_tab(p)

    assert [b.chord_hint for b in song.bars] == ["C7b5", "F7#5", "Cadd9", "C7no5"]
    summary = format_tab_summary(song)
    for tok in ("[Chord: C7b5]", "[Chord: F7#5]", "[Chord: Cadd9]", "[Chord: C7no5]"):
        assert tok in summary

    rep = load_analysis_for_song(song, None, language="en")
    assert [ph.b_chord for ph in rep.phrases] == ["C7b5", "F7#5", "Cadd9", "C7no5"]

    # Exact pitch-class verification (no stray perfect 5th in C7b5 / F7#5 / C7no5!)
    assert set(parse_chord_symbol("C7b5").tones.keys()) == {0, 4, 6, 10}
    assert set(parse_chord_symbol("F7#5").tones.keys()) == {1, 3, 5, 9}
    assert set(parse_chord_symbol("Cadd9").tones.keys()) == {0, 2, 4, 7}
    assert set(parse_chord_symbol("C7no5").tones.keys()) == {0, 4, 10}

    # Fretboard chord-tone layer omits G (pc=7) for C7b5 & C7no5, and omits C (pc=0) for F7#5
    ct_c7b5 = {pc_s for _, _, _, pc_s in get_position_chord_tones("C7b5", DEFAULT_TUNING_BY_STR, 1, 8)}
    assert "G" not in ct_c7b5 and "F#" in ct_c7b5
    ct_f7s5 = {pc_s for _, _, _, pc_s in get_position_chord_tones("F7#5", DEFAULT_TUNING_BY_STR, 1, 8)}
    assert "C" not in ct_f7s5 and "C#" in ct_f7s5
    ct_no5 = {pc_s for _, _, _, pc_s in get_position_chord_tones("C7no5", DEFAULT_TUNING_BY_STR, 1, 8)}
    assert "G" not in ct_no5


def test_musicxml_major_degree_b5_parenthesized_and_explicit_kind_none_no_chord(tmp_path: Path):
    """Major + degree b5/#5 must format as C(b5)/D(b5)/C(#5) (never Cb5!); explicit <kind>none</kind> stays 'N.C.' with zero fake tones/degrees."""
    from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
    from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
    from guitar_solo_visualizer.renderer.engine import _build_ui_timelines
    from guitar_solo_visualizer.themes import get_theme
    from guitar_solo_visualizer.theory.chords import DEFAULT_TUNING_BY_STR, get_position_chord_tones, parse_chord_symbol

    xml = """<?xml version='1.0' encoding='UTF-8'?>
<score-partwise version='4.0'>
  <work><work-title>Parenthesized b5 and NC</work-title></work>
  <part-list><score-part id='P1'><part-name>Guitar</part-name></score-part></part-list>
  <part id='P1'>
    <measure number='1'>
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo='120'/></direction>
      <harmony>
        <root><root-step>C</root-step></root><kind>major</kind>
        <degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>
      </harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number='2'>
      <harmony>
        <root><root-step>D</root-step></root><kind>major</kind>
        <degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>
      </harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>2</fret></technical></notations></note>
    </measure>
    <measure number='3'>
      <harmony>
        <root><root-step>C</root-step></root><kind>major</kind>
        <degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree>
      </harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number='4'>
      <harmony><root><root-step>C</root-step></root><kind>none</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>
"""
    p = tmp_path / "b5_and_nc.musicxml"
    p.write_text(xml, encoding="utf-8")
    song = parse_tab(p)

    assert [b.chord_hint for b in song.bars] == ["C(b5)", "D(b5)", "C(#5)", "N.C."]
    assert set(parse_chord_symbol("C(b5)").tones.keys()) == {0, 4, 6}
    assert set(parse_chord_symbol("D(b5)").tones.keys()) == {2, 6, 8}
    assert set(parse_chord_symbol("C(#5)").tones.keys()) == {0, 4, 8}
    nc_parsed = parse_chord_symbol("N.C.")
    assert nc_parsed.symbol == "N.C." and nc_parsed.mode == "nc" and nc_parsed.tones == {}
    assert get_position_chord_tones("N.C.", DEFAULT_TUNING_BY_STR, 1, 12) == []

    rep = load_analysis_for_song(song, None, language="en")
    assert [ph.b_chord for ph in rep.phrases] == ["C(b5)", "D(b5)", "C(#5)", "N.C."]
    assert rep.phrases[3].b_mode == "nc" and rep.phrases[3].b_root == ""

    theme = get_theme("dark_souls")
    data = apply_analysis_to_song(song, rep).to_dict()
    phrases, _, _ = _build_ui_timelines(data, theme)
    # Bar 1 E4 over C(b5) -> "3"; Bar 2 F#4 over D(b5) -> "3"; Bar 4 E4 over N.C. -> "—" (no fake degree!)
    ld1 = get_realtime_landing_display(0.2, data, phrases, data["notes"][0], 1.0, None, theme, language="en")
    ld2 = get_realtime_landing_display(2.2, data, phrases, data["notes"][1], 1.0, None, theme, language="en")
    ld4 = get_realtime_landing_display(6.2, data, phrases, data["notes"][3], 1.0, None, theme, language="en")
    assert ld1 is not None and ld1[0] == "3"
    assert ld2 is not None and ld2[0] == "3"
    assert ld4 is not None and ld4[0] == "—" and "E4" in ld4[1]











