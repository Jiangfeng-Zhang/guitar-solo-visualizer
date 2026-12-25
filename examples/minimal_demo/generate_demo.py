#!/usr/bin/env python3
"""
Generate a 100% original, zero-copyright, ultra-lightweight 4-bar demo pack:
  - demo_solo.gp        (valid Guitar Pro 8 zip/score.gpif with bends, vibrato, H/P, slide, tap, SyncPoints)
  - demo_solo.musicxml  (matching valid MusicXML 3.1 guitar TAB score)
  - demo_video.mp4      (compact 6.0s synthesized studio camera video + plucked guitar audio, < 250 KB)
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import wave
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent
BPM = 160.0  # 4 bars of 4/4 = 16 quarter notes = exactly 6.00 seconds
SR = 48000

# Original 4-bar G Major melodic solo (E Standard: E2=40, A2=45, D3=50, G3=55, B3=59, E4=64)
# Each tuple: (bar, q_start, dur_q, string_1_to_6, fret, techs, bend_val, bend_type, tap)
DEMO_NOTES = [
    # Bar 1 (G): ascending motif + full bend on B-string fret 10 (A4 -> B4)
    (1, 0.0, 0.5, 4, 9, ["slide"], 0, "", False),
    (1, 0.5, 0.5, 3, 7, [], 0, "", False),
    (1, 1.0, 0.5, 3, 9, ["hopo_start"], 0, "", False),
    (1, 1.5, 0.5, 3, 11, ["hopo_end"], 0, "", False),
    (1, 2.0, 2.0, 2, 10, ["bend", "vibrato"], 100, "bend", False),
    # Bar 2 (Em7): lyrical descent + vibrato landing
    (2, 4.0, 0.5, 1, 10, [], 0, "", False),
    (2, 4.5, 0.5, 1, 12, ["hopo_start"], 0, "", False),
    (2, 5.0, 0.5, 1, 10, ["hopo_end"], 0, "", False),
    (2, 5.5, 0.5, 2, 12, [], 0, "", False),
    (2, 6.0, 2.0, 2, 8, ["vibrato"], 0, "", False),
    # Bar 3 (Cadd9): tapping flourish across high strings
    (3, 8.0, 0.5, 2, 8, ["hopo_start"], 0, "", False),
    (3, 8.5, 0.5, 2, 12, ["hopo_end", "hopo_start"], 0, "", False),
    (3, 9.0, 0.5, 2, 15, ["tap"], 0, "", True),
    (3, 9.5, 0.5, 2, 12, [], 0, "", False),
    (3, 10.0, 0.5, 1, 12, ["hopo_start"], 0, "", False),
    (3, 10.5, 0.5, 1, 15, ["tap"], 0, "", True),
    (3, 11.0, 1.0, 1, 15, ["vibrato"], 0, "", False),
    # Bar 4 (D7 -> G): chromatic blues passing tone + 1.5-step climax bend
    (4, 12.0, 0.5, 1, 14, [], 0, "", False),
    (4, 12.5, 0.5, 1, 13, [], 0, "", False),  # F natural chromatic passing tone
    (4, 13.0, 1.0, 1, 12, ["slide"], 0, "", False),
    (4, 14.0, 2.0, 1, 12, ["bend", "vibrato"], 150, "bend", False),
]

TUNING_BY_STR = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
BAR_CHORDS = {1: "G", 2: "Em7", 3: "Cadd9", 4: "D7"}
STEP_MAP = {
    0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("D", 1),
    4: ("E", 0), 5: ("F", 0), 6: ("F", 1), 7: ("G", 0),
    8: ("G", 1), 9: ("A", 0), 10: ("A", 1), 11: ("B", 0),
}


def _dur_to_gp_val(dur_q: float) -> str:
    if dur_q >= 3.5:
        return "Whole"
    if dur_q >= 1.75:
        return "Half"
    if dur_q >= 0.85:
        return "Quarter"
    if dur_q >= 0.4:
        return "Eighth"
    return "16th"


def build_gp8(path: Path) -> None:
    """Create a minimal, spec-compliant Guitar Pro 8 (.gp) archive."""
    bars_xml = []
    voices_xml = []
    beats_xml = []
    rhythms_xml = []
    notes_xml = []
    master_bars_xml = []

    rhythm_ids: dict[str, int] = {}
    beat_id = 0
    note_id = 0

    for b_idx in range(4):
        bar_num = b_idx + 1
        b_notes = [n for n in DEMO_NOTES if n[0] == bar_num]
        voice_beat_ids = []
        for idx_n, n in enumerate(b_notes):
            _, _, dur_q, s_num, fret, techs, bend_val, bend_type, is_tap = n
            nv = _dur_to_gp_val(dur_q)
            if nv not in rhythm_ids:
                rid = len(rhythm_ids)
                rhythm_ids[nv] = rid
                rhythms_xml.append(f'    <Rhythm id="{rid}"><NoteValue>{nv}</NoteValue></Rhythm>')
            rid = rhythm_ids[nv]

            gp_str = 6 - s_num
            props_lines = [
                f'<Property name="String"><String>{gp_str}</String></Property>',
                f'<Property name="Fret"><Fret>{fret}</Fret></Property>',
            ]
            if "bend" in techs and bend_val > 0:
                props_lines.append('<Property name="Bended"><Enable/></Property>')
                props_lines.append('<Property name="BendOriginValue"><Float>0</Float></Property>')
                props_lines.append(f'<Property name="BendDestinationValue"><Float>{bend_val}</Float></Property>')
            if "slide" in techs:
                props_lines.append('<Property name="Slide"><Flags>2</Flags></Property>')
            if "hopo_start" in techs:
                props_lines.append('<Property name="HopoOrigin"><Enable/></Property>')
            if "hopo_end" in techs:
                props_lines.append('<Property name="HopoDestination"><Enable/></Property>')
            if is_tap:
                props_lines.append('<Property name="Tapped"><Enable/></Property>')

            vib_tag = "<Vibrato>Slight</Vibrato>" if "vibrato" in techs else ""
            notes_xml.append(
                f'    <Note id="{note_id}">{vib_tag}<Properties>{"".join(props_lines)}</Properties></Note>'
            )
            chord_tag = f"<Chord>{b_idx}</Chord>" if idx_n == 0 else ""
            tap_tag = "<Tapped/>" if is_tap else ""
            beats_xml.append(
                f'    <Beat id="{beat_id}"><Rhythm ref="{rid}"/>{chord_tag}{tap_tag}<Notes>{note_id}</Notes></Beat>'
            )
            voice_beat_ids.append(str(beat_id))
            note_id += 1
            beat_id += 1

        voices_xml.append(f'    <Voice id="{b_idx}"><Beats>{" ".join(voice_beat_ids)}</Beats></Voice>')
        bars_xml.append(f'    <Bar id="{b_idx}"><Voices>{b_idx} -1 -1 -1</Voices></Bar>')
        key_block = "<Key><AccidentalCount>1</AccidentalCount><Mode>Major</Mode></Key>" if b_idx == 0 else ""
        master_bars_xml.append(f"    <MasterBar>{key_block}<Time>4/4</Time><Bars>{b_idx}</Bars></MasterBar>")

    diagram_items = "".join(
        f'<Item id="{i}" name="{BAR_CHORDS[i + 1]}"/>' for i in range(4)
    )
    frame_padding = 4410  # 0.10s deliberate FramePadding to exercise GP8 SyncPoint -FramePadding subtraction
    sp0_offset = frame_padding
    sp1_offset = frame_padding + int(round((4.0 * 60.0 / BPM) * 44100))

    gpif = f"""<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score>
    <Title>Minimal Demo Solo</Title>
    <Artist>Open Source Example</Artist>
  </Score>
  <BackingTrack>
    <FramePadding>{frame_padding}</FramePadding>
  </BackingTrack>
  <MasterTrack>
    <Automations>
      <Automation>
        <Type>Tempo</Type>
        <Bar>0</Bar>
        <Position>0</Position>
        <Value>{int(BPM)} 2</Value>
      </Automation>
      <Automation>
        <Type>SyncPoint</Type>
        <Value>
          <BarIndex>0</BarIndex>
          <FrameOffset>{sp0_offset}</FrameOffset>
          <ModifiedTempo>{BPM:.2f}</ModifiedTempo>
        </Value>
      </Automation>
      <Automation>
        <Type>SyncPoint</Type>
        <Value>
          <BarIndex>1</BarIndex>
          <FrameOffset>{sp1_offset}</FrameOffset>
          <ModifiedTempo>{BPM:.2f}</ModifiedTempo>
        </Value>
      </Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Name>Lead Guitar</Name>
      <Properties>
        <Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>
        <Property name="DiagramCollection"><Items>{diagram_items}</Items></Property>
      </Properties>
    </Track>
  </Tracks>
  <MasterBars>
{chr(10).join(master_bars_xml)}
  </MasterBars>
  <Bars>
{chr(10).join(bars_xml)}
  </Bars>
  <Voices>
{chr(10).join(voices_xml)}
  </Voices>
  <Beats>
{chr(10).join(beats_xml)}
  </Beats>
  <Rhythms>
{chr(10).join(rhythms_xml)}
  </Rhythms>
  <Notes>
{chr(10).join(notes_xml)}
  </Notes>
</GPIF>
"""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Content/score.gpif", gpif.encode("utf-8"))


def build_musicxml(path: Path) -> None:
    """Create a matching MusicXML 3.1 guitar TAB score."""
    divisions = 4  # 1 quarter note = 4 divisions
    measures_xml = []

    harmony_specs = {
        1: ("G", "major", "", ""),
        2: ("E", "minor-seventh", "m7", ""),
        3: ("C", "major", "add9", "<degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>"),
        4: ("D", "dominant", "7", ""),
    }

    for bar_num in range(1, 5):
        b_notes = [n for n in DEMO_NOTES if n[0] == bar_num]
        body = []
        if bar_num == 1:
            body.append(
                """      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths><mode>major</mode></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>TAB</sign><line>5</line></clef>
        <staff-details>
          <staff-lines>6</staff-lines>
          <staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <direction><sound tempo="160"/></direction>"""
            )
        h_root, h_kind, h_text, h_deg = harmony_specs[bar_num]
        body.append(
            f'      <harmony><root><root-step>{h_root}</root-step></root><kind text="{h_text}">{h_kind}</kind>{h_deg}</harmony>'
        )

        for _, _, dur_q, s_num, fret, techs, bend_val, _, is_tap in b_notes:
            midi = TUNING_BY_STR[s_num] + fret
            step, alter = STEP_MAP[midi % 12]
            octave = midi // 12 - 1
            dur_div = max(1, int(round(dur_q * divisions)))
            alter_xml = f"<alter>{alter}</alter>" if alter else ""
            tech_tags = [f"<string>{s_num}</string>", f"<fret>{fret}</fret>"]
            if "bend" in techs and bend_val > 0:
                tech_tags.append(f"<bend><bend-alter>{bend_val / 50.0:.1f}</bend-alter></bend>")
            if "hopo_start" in techs:
                tech_tags.append('<hammer-on type="start"/>')
            if "hopo_end" in techs:
                tech_tags.append('<hammer-on type="stop"/>')
            if is_tap:
                tech_tags.append("<tap/>")

            extra_notations = []
            if "slide" in techs:
                extra_notations.append('<slide type="start"/>')
            if "vibrato" in techs:
                extra_notations.append('<ornaments><wavy-line type="start"/></ornaments>')

            body.append(
                f"""      <note>
        <pitch><step>{step}</step>{alter_xml}<octave>{octave}</octave></pitch>
        <duration>{dur_div}</duration>
        <notations>
          <technical>{"".join(tech_tags)}</technical>
          {"".join(extra_notations)}
        </notations>
      </note>"""
            )
        measures_xml.append(f'    <measure number="{bar_num}">\n' + "\n".join(body) + "\n    </measure>")

    xml_str = f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Minimal Demo Solo</work-title></work>
  <identification><creator type="composer">Open Source Example</creator></identification>
  <part-list>
    <score-part id="P1"><part-name>Lead Guitar</part-name></score-part>
  </part-list>
  <part id="P1">
{chr(10).join(measures_xml)}
  </part>
</score-partwise>
"""
    path.write_text(xml_str, encoding="utf-8")


def synthesize_audio_wav(wav_path: Path) -> None:
    """Synthesize a warm, clean 6.0s guitar-like plucked solo + gentle backing pad."""
    total_dur = 16.0 * 60.0 / BPM  # 6.00s
    n_samples = int(round(total_dur * SR))
    t_arr = np.arange(n_samples, dtype=np.float32) / SR
    mix = np.zeros(n_samples, dtype=np.float32)

    # Soft backing chord pad per bar
    bar_pads = [
        (0.0, 1.5, [43, 55, 59, 62]),  # G
        (1.5, 3.0, [40, 52, 55, 59]),  # Em7
        (3.0, 4.5, [48, 55, 60, 62]),  # Cadd9
        (4.5, 6.0, [50, 54, 57, 60]),  # D7
    ]
    for t0, t1, mids in bar_pads:
        i0, i1 = int(t0 * SR), min(n_samples, int(t1 * SR))
        lt = t_arr[i0:i1] - t0
        env = np.minimum(1.0, lt / 0.08) * np.minimum(1.0, np.maximum(0.0, (t1 - t0 - lt) / 0.12))
        chord_sig = np.zeros_like(lt)
        for m in mids:
            freq = 440.0 * (2.0 ** ((m - 69) / 12.0))
            chord_sig += np.sin(2.0 * np.pi * freq * lt) * 0.055
        mix[i0:i1] += chord_sig * env

    # Expressive lead guitar notes with harmonic overtones, bend pitch glide, and vibrato
    for _, q0, dur_q, s_num, fret, techs, bend_val, _, _ in DEMO_NOTES:
        t0 = q0 * (60.0 / BPM)
        dur = dur_q * (60.0 / BPM)
        i0, i1 = int(t0 * SR), min(n_samples, int((t0 + dur + 0.08) * SR))
        if i1 <= i0:
            continue
        lt = t_arr[i0:i1] - t0
        midi = TUNING_BY_STR[s_num] + fret
        f0 = 440.0 * (2.0 ** ((midi - 69) / 12.0))

        semi_shift = np.zeros_like(lt)
        if "bend" in techs and bend_val > 0:
            semi = bend_val / 50.0
            semi_shift += semi * np.clip(lt / 0.14, 0.0, 1.0)
        if "vibrato" in techs:
            vib_env = np.clip((lt - 0.16) / 0.16, 0.0, 1.0)
            semi_shift += 0.18 * vib_env * np.sin(2.0 * np.pi * 5.4 * lt)

        inst_freq = f0 * (2.0 ** (semi_shift / 12.0))
        phase = np.cumsum(2.0 * np.pi * inst_freq / SR)
        wave_sig = (
            0.55 * np.sin(phase)
            + 0.28 * np.sin(2.0 * phase)
            + 0.12 * np.sin(3.0 * phase)
            + 0.05 * np.sin(4.0 * phase)
        )
        # Soft tube saturation + realistic pluck decay
        wave_sig = np.tanh(wave_sig * 1.65) * 0.28
        env = np.minimum(1.0, lt / 0.012) * np.exp(-lt * 1.45)
        rel = np.clip((dur + 0.06 - lt) / 0.06, 0.0, 1.0)
        mix[i0:i1] += wave_sig * env * rel

    peak = float(np.max(np.abs(mix))) or 1.0
    mix = np.clip(mix / max(1.0, peak) * 0.85, -1.0, 1.0)
    pcm = (mix * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm, pcm]).ravel()

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(stereo.tobytes())


def build_demo_video(mp4_path: Path, wav_path: Path) -> None:
    """Render an ultra-compact (< 250 KB) 6.0s 960x540 animated studio mock camera video."""
    vw, vh, fps = 960, 540, 24
    total_dur = 6.0
    total_frames = int(round(total_dur * fps))

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{vw}x{vh}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k",
        "-movflags", "+faststart",
        "-shortest",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    # Precompute warm studio backdrop
    yy = np.linspace(0.0, 1.0, vh, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, vw, dtype=np.float32)[None, :]
    bg = np.zeros((vh, vw, 3), dtype=np.float32)
    bg[:, :, 0] = 24 + 28 * np.exp(-((xx - 0.35) ** 2 / 0.18 + (yy - 0.35) ** 2 / 0.25))
    bg[:, :, 1] = 20 + 18 * np.exp(-((xx - 0.65) ** 2 / 0.22 + (yy - 0.45) ** 2 / 0.28))
    bg[:, :, 2] = 22 + 24 * np.exp(-((xx - 0.72) ** 2 / 0.20 + (yy - 0.30) ** 2 / 0.25))
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)

    for fi in range(total_frames):
        t = fi / float(fps)
        im = Image.fromarray(bg_u8.copy(), mode="RGB")
        d = ImageDraw.Draw(im)

        # Stylized guitar neck silhouette in studio lighting
        neck_y0, neck_y1 = 220, 355
        d.rectangle((70, neck_y0, vw - 70, neck_y1), fill=(44, 31, 23), outline=(142, 112, 78), width=2)
        for k in range(1, 13):
            fx = 70 + int((vw - 140) * (k / 13.0))
            d.line([(fx, neck_y0 + 2), (fx, neck_y1 - 2)], fill=(158, 138, 108), width=2)
        for s in range(6):
            sy = neck_y0 + 16 + int(s * (neck_y1 - neck_y0 - 32) / 5.0)
            d.line([(70, sy), (vw - 70, sy)], fill=(204, 198, 186), width=1 + (s // 3))

        # Active picking glow indicator synced to demo notes
        for _, q0, dur_q, s_num, fret, techs, _, _, _ in DEMO_NOTES:
            nt0 = q0 * (60.0 / BPM)
            nt1 = (q0 + dur_q) * (60.0 / BPM)
            if nt0 <= t <= nt1:
                fx = 70 + int((vw - 140) * max(0.05, min(0.95, (fret - 6) / 12.0)))
                sy = neck_y0 + 16 + int((s_num - 1) * (neck_y1 - neck_y0 - 32) / 5.0)
                col = (244, 188, 88) if "bend" in techs else (104, 216, 232)
                r = 16 + int(4 * math.sin(t * 20.0))
                d.ellipse((fx - r, sy - r, fx + r, sy + r), fill=col, outline=(255, 255, 255), width=2)
                break

        # Subtle stage light pulse bar at bottom
        bar_w = int((vw - 200) * (t / total_dur))
        d.rectangle((100, vh - 56, 100 + bar_w, vh - 50), fill=(214, 162, 92))
        proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg demo video encode failed: {err}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gp_path = OUT_DIR / "demo_solo.gp"
    xml_path = OUT_DIR / "demo_solo.musicxml"
    mp4_path = OUT_DIR / "demo_video.mp4"

    build_gp8(gp_path)
    build_musicxml(xml_path)
    with tempfile.TemporaryDirectory(prefix="gsv_demo_") as td:
        wav_path = Path(td) / "demo_audio.wav"
        synthesize_audio_wav(wav_path)
        build_demo_video(mp4_path, wav_path)

    print(f"Generated zero-copyright demo pack in {OUT_DIR}:")
    for p in (gp_path, xml_path, mp4_path):
        print(f"  - {p.name:<20} {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
