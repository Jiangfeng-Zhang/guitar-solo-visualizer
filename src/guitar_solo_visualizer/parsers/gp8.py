"""Zero-dependency Guitar Pro 7/8 (.gp / score.gpif) parser using Python stdlib."""

from __future__ import annotations

from fractions import Fraction
import warnings
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from guitar_solo_visualizer.alignment.tempo import TempoMap
from guitar_solo_visualizer.config import RitardandoSegment
from guitar_solo_visualizer.models import BarEvent, NoteEvent, SongData
from guitar_solo_visualizer.theory.chords import (
    DEFAULT_TUNING_BY_STR,
    MAX_SUPPORTED_FRET,
    MIN_BEND_VAL,
    detect_key_from_notes,
    infer_tuning_name,
    midi_to_pitch_name,
    prefer_flats_for_key,
    scale_pcs_for_key,
    tuning_string_labels,
    validate_bend_val,
)

NOTE_VAL_BEATS: dict[str, Fraction] = {
    "Whole": Fraction(4, 1),
    "Half": Fraction(2, 1),
    "Quarter": Fraction(1, 1),
    "Eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
}

# GP8 Tempo automation reference-note denominator multiplier relative to quarter notes
TEMPO_REF_MULT: dict[int, float] = {
    1: 0.5,   # eighth
    2: 1.0,   # quarter
    3: 1.5,   # dotted quarter
    4: 2.0,   # half
    5: 3.0,   # dotted half
}

FIFTHS_TO_MAJOR = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}
FIFTHS_TO_MINOR = {
    -7: "Abm", -6: "Ebm", -5: "Bbm", -4: "Fm", -3: "Cm", -2: "Gm", -1: "Dm",
    0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
}


def _parse_tuning(root: ET.Element, track_index: int) -> tuple[dict[int, int], int, int, ET.Element | None]:
    """Read guitar tuning from the chosen track, returning (tuning_6str, chosen_idx, original_n_strings, track_el)."""
    tracks = root.findall("./Tracks/Track")
    if tracks:
        if track_index < 0 or track_index >= len(tracks):
            names = [f"{i}: {(t.findtext('Name') or 'Track').strip()}" for i, t in enumerate(tracks)]
            raise ValueError(
                f"Invalid track_index={track_index}. Valid range is 0..{len(tracks) - 1} ({', '.join(names)})."
            )
        chosen_idx = track_index
        track_el = tracks[chosen_idx]
    else:
        if track_index != 0:
            raise ValueError(f"Invalid track_index={track_index}: score has no explicit Tracks.")
        chosen_idx = 0
        track_el = None
    tuning_el = track_el.find(".//Property[@name='Tuning']/Pitches") if track_el is not None else None
    if tuning_el is None:
        tuning_el = root.find(".//Property[@name='Tuning']/Pitches")

    if tuning_el is None or not (tuning_el.text or "").strip():
        return dict(DEFAULT_TUNING_BY_STR), chosen_idx, 6, track_el

    pitches = [int(x) for x in tuning_el.text.strip().split()]
    n_str = len(pitches)
    if n_str >= 6:
        # GP8 stores pitches from lowest string (index 0) to highest string (index n_str - 1).
        # The top 6 strings (indices n_str-6 .. n_str-1) correspond to guitar strings 6 .. 1.
        top6 = pitches[-6:]
        return {6 - i: top6[i] for i in range(6)}, chosen_idx, n_str, track_el

    tuning = dict(DEFAULT_TUNING_BY_STR)
    for i, p in enumerate(pitches):
        s_num = n_str - i
        if 1 <= s_num <= 6:
            tuning[s_num] = p
    return tuning, chosen_idx, max(1, n_str), track_el


def _parse_diagram_names(track_el: ET.Element | None, root: ET.Element) -> dict[str, str]:
    """Collect chord diagram ID -> chord name strictly from the selected track (avoiding cross-track leakage)."""
    out: dict[str, str] = {}
    scope = track_el if track_el is not None else root
    for item in scope.findall(".//Property[@name='DiagramCollection']/Items/Item"):
        cid = item.attrib.get("id")
        cname = item.attrib.get("name")
        if cid and cname:
            out[cid] = cname.strip()
    return out


def _parse_key_signature(master_bars: list[ET.Element]) -> str | None:
    if not master_bars:
        return None
    key_el = master_bars[0].find("Key")
    if key_el is None:
        return None
    acc_txt = key_el.findtext("AccidentalCount")
    if acc_txt is None:
        return None
    try:
        acc = int(acc_txt.strip())
    except ValueError:
        return None
    mode = (key_el.findtext("Mode") or "Major").strip().lower()
    if "min" in mode:
        return FIFTHS_TO_MINOR.get(acc)
    return FIFTHS_TO_MAJOR.get(acc)


def parse_gp8(
    gp_path: str | Path,
    *,
    track_index: int = 0,
    audio_offset: float = 0.0,
    trim_start: float = 0.0,
    ritardando: list[RitardandoSegment] | None = None,
    key_override: str | None = None,
) -> SongData:
    """Parse Guitar Pro 7/8 (.gp) XML into a time-aligned SongData object."""
    path = Path(gp_path)
    with zipfile.ZipFile(path, "r") as zf:
        gpif_name = "Content/score.gpif"
        if gpif_name not in zf.namelist():
            candidates = [n for n in zf.namelist() if n.endswith(".gpif")]
            if not candidates:
                raise ValueError(f"No score.gpif found inside GP8 archive: {path}")
            gpif_name = candidates[0]
        root = ET.fromstring(zf.read(gpif_name))

    title = (root.findtext("./Score/Title") or path.stem).strip() or path.stem
    artist = (root.findtext("./Score/Artist") or "").strip()

    tuning_by_str, chosen_track, orig_n_str, track_el = _parse_tuning(root, track_index)
    diagram_names = _parse_diagram_names(track_el, root)

    bars_map = {el.attrib["id"]: el for el in root.findall("./Bars/Bar")}
    voices_map = {el.attrib["id"]: el for el in root.findall("./Voices/Voice")}
    beats_map = {el.attrib["id"]: el for el in root.findall("./Beats/Beat")}
    rhythms_map = {el.attrib["id"]: el for el in root.findall("./Rhythms/Rhythm")}
    notes_map = {el.attrib["id"]: el for el in root.findall("./Notes/Note")}
    master_bars = root.findall("./MasterBars/MasterBar")

    if not master_bars:
        raise ValueError(f"No MasterBars found in GP8 score: {path}")

    # First pass over MasterBars to compute exact rational cumulative quarter-note offset per bar (supports dynamic & additive time sigs!)
    bar_meta: list[tuple[str, int, int, Fraction, Fraction]] = []  # (time_sig_str, num, den, q0, q_len)
    cum_q = Fraction(0, 1)
    for mb_idx, mb in enumerate(master_bars):
        time_el = mb.find("Time")
        time_txt = (time_el.text or "4/4").strip() if time_el is not None else "4/4"
        parts = time_txt.split("/")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(f"{path.name} bar {mb_idx + 1}: invalid <Time>={time_txt!r}.")
        raw_num = parts[0].strip()
        raw_den = parts[1].strip()
        try:
            den = int(raw_den)
        except ValueError as exc:
            raise ValueError(f"{path.name} bar {mb_idx + 1}: non-integer denominator in <Time>={time_txt!r}.") from exc
        if den <= 0:
            raise ValueError(f"{path.name} bar {mb_idx + 1}: non-positive denominator in <Time>={time_txt!r}.")
        if "+" in raw_num:
            nums: list[int] = []
            for tok in raw_num.split("+"):
                try:
                    v = int(tok.strip())
                except ValueError as exc:
                    raise ValueError(f"{path.name} bar {mb_idx + 1}: invalid numerator in <Time>={time_txt!r}.") from exc
                if v <= 0:
                    raise ValueError(f"{path.name} bar {mb_idx + 1}: non-positive numerator in <Time>={time_txt!r}.")
                nums.append(v)
            num = sum(nums)
            ts_label = f"{'+'.join(str(x) for x in nums)}/{den}"
        else:
            try:
                num = int(raw_num)
            except ValueError as exc:
                raise ValueError(f"{path.name} bar {mb_idx + 1}: non-integer numerator in <Time>={time_txt!r}.") from exc
            if num <= 0:
                raise ValueError(f"{path.name} bar {mb_idx + 1}: non-positive numerator in <Time>={time_txt!r}.")
            ts_label = f"{num}/{den}"
        q_len = Fraction(num * 4, den)
        bar_meta.append((ts_label, num, den, cum_q, q_len))
        cum_q += q_len

    def bar_index_to_q(bar_idx: int, pos_frac: float = 0.0) -> float:
        if bar_idx < 0:
            return 0.0
        if bar_idx < len(bar_meta):
            _, _, _, q0, q_len = bar_meta[bar_idx]
            return float(q0) + pos_frac * float(q_len)
        _, last_num, last_den, last_q0, last_q_len = bar_meta[-1]
        return float(last_q0 + last_q_len) + (bar_idx - len(bar_meta)) * float(Fraction(last_num * 4, last_den))

    # Parse GP8 BackingTrack FramePadding & SyncPoints (CRITICAL: subtract FramePadding from FrameOffset!)
    frame_padding_txt = root.findtext(".//BackingTrack/FramePadding")
    frame_padding = int(frame_padding_txt.strip()) if (frame_padding_txt and frame_padding_txt.strip().lstrip("-").isdigit()) else 0

    sync_points: list[dict[str, Any]] = []
    raw_tempo_autos: list[tuple[float, float, bool]] = []  # (q, q_bpm, is_linear)

    for au in root.findall(".//MasterTrack/Automations/Automation"):
        au_type = (au.findtext("Type") or "").strip()
        if au_type == "SyncPoint":
            val = au.find("Value")
            if val is None:
                continue
            b_idx = int(val.findtext("BarIndex") or "0")
            f_off = int(val.findtext("FrameOffset") or "0")
            mod_bpm = float(val.findtext("ModifiedTempo") or "120.0")
            sync_points.append({
                "bar": b_idx,
                "q": bar_index_to_q(b_idx),
                "t_sec": (f_off - frame_padding) / 44100.0,
                "mod_bpm": mod_bpm,
            })
        elif au_type == "Tempo":
            b_idx = int(au.findtext("Bar") or "0")
            pos_frac = float(au.findtext("Position") or "0.0")
            val_txt = (au.findtext("Value") or "120 2").strip().split()
            bpm_raw = float(val_txt[0]) if val_txt else 120.0
            ref_code = int(val_txt[1]) if len(val_txt) >= 2 and val_txt[1].isdigit() else 2
            q_bpm = bpm_raw * TEMPO_REF_MULT.get(ref_code, 1.0)
            is_linear = (au.findtext("Linear") or "").strip().lower() == "true"
            raw_tempo_autos.append((bar_index_to_q(b_idx, pos_frac), q_bpm, is_linear))

    sync_points.sort(key=lambda x: x["q"])
    raw_tempo_autos.sort(key=lambda x: x[0])
    tempo_events: list[tuple[float, float]] = [(q, bpm) for q, bpm, _ in raw_tempo_autos]

    # In Guitar Pro 7/8 GPIF, <Linear>true</Linear> is attached to the ENDPOINT automation node,
    # denoting a linear tempo ramp FROM the preceding point (q_a, bpm_a) TO (q_b, bpm_b).
    score_ramps: list[RitardandoSegment] = []
    for i in range(len(raw_tempo_autos) - 1):
        q_a, bpm_a, _ = raw_tempo_autos[i]
        q_b, bpm_b, is_lin_end = raw_tempo_autos[i + 1]
        if is_lin_end and q_b > q_a + 1e-6 and abs(bpm_b - bpm_a) > 1e-6:
            score_ramps.append(
                RitardandoSegment(
                    q_start=q_a,
                    q_end=q_b,
                    bpm_start=bpm_a,
                    bpm_end=bpm_b,
                    curve="linear",
                )
            )

    def _select_primary_bpm() -> float:
        """Pick duration-weighted primary BPM (avoids distortion from ending ritardando sync points)."""
        total_q = float(cum_q)
        if sync_points:
            weights: dict[int, float] = {}
            for i, sp in enumerate(sync_points):
                q_a = float(sp["q"])
                q_b = float(sync_points[i + 1]["q"]) if i + 1 < len(sync_points) else max(total_q, q_a + 4.0)
                w = max(0.25, q_b - q_a)
                bpm_key = int(round(float(sp["mod_bpm"])))
                weights[bpm_key] = weights.get(bpm_key, 0.0) + w
            if weights:
                best_bpm_key = max(weights.items(), key=lambda kv: kv[1])[0]
                for sp in sync_points:
                    if int(round(float(sp["mod_bpm"]))) == best_bpm_key:
                        return float(sp["mod_bpm"])
            return float(sync_points[0]["mod_bpm"])
        if tempo_events:
            weights_t: dict[int, float] = {}
            for i, (q_a, bpm_v) in enumerate(tempo_events):
                q_b = tempo_events[i + 1][0] if i + 1 < len(tempo_events) else max(total_q, q_a + 4.0)
                w = max(0.25, q_b - q_a)
                k = int(round(bpm_v))
                weights_t[k] = weights_t.get(k, 0.0) + w
            if weights_t:
                best_k = max(weights_t.items(), key=lambda kv: kv[1])[0]
                for _, bpm_v in tempo_events:
                    if int(round(bpm_v)) == best_k:
                        return float(bpm_v)
            return float(tempo_events[0][1])
        return 120.0

    display_bpm = _select_primary_bpm()

    tempo_map = TempoMap(
        sync_points=sync_points,
        tempo_events=tempo_events,
        tempo_ramps=score_ramps,
        default_bpm=display_bpm,
        audio_offset=audio_offset,
        trim_start=trim_start,
        ritardando=ritardando,
    )

    # Parse notes & bars
    bar_records: list[BarEvent] = []
    raw_notes: list[dict[str, Any]] = []
    skipped_extra_strings = 0

    for b_idx, mb in enumerate(master_bars):
        ts_label, num, den, q0_bar, q_len = bar_meta[b_idx]
        t0_bar = float(tempo_map.q_to_clip_t(float(q0_bar)))
        t1_bar = float(tempo_map.q_to_clip_t(float(q0_bar + q_len)))

        bar_ids = (mb.findtext("Bars") or "").split()
        raw_bar_chords: list[tuple[float, str]] = []
        if chosen_track < len(bar_ids):
            b_id = bar_ids[chosen_track]
            bar_el = bars_map.get(b_id) if b_id != "-1" else None
            if bar_el is not None:
                v_ids = [vid for vid in (bar_el.findtext("Voices") or "").split() if vid != "-1"]
                for vid in v_ids:
                    voice_el = voices_map.get(vid)
                    if voice_el is None:
                        continue
                    cur_q = q0_bar
                    for beat_id in (voice_el.findtext("Beats") or "").split():
                        beat_el = beats_map.get(beat_id)
                        if beat_el is None:
                            continue

                        cid = (beat_el.findtext("Chord") or "").strip()
                        if cid and cid in diagram_names:
                            raw_bar_chords.append((float(cur_q), diagram_names[cid]))

                        r_ref = beat_el.find("Rhythm")
                        r_el = rhythms_map.get(r_ref.attrib["ref"]) if r_ref is not None else None
                        nv = r_el.findtext("NoteValue") if r_el is not None else "Quarter"
                        dur_q = NOTE_VAL_BEATS.get(nv or "Quarter", Fraction(1, 1))
                        tuplet_n = 1
                        tuplet_normal: int | None = None
                        if r_el is not None:
                            dots = r_el.find("AugmentationDot")
                            if dots is not None:
                                cnt = int(dots.attrib.get("count", "1"))
                                dur_q *= Fraction(3, 2) if cnt == 1 else Fraction(7, 4)
                            pt = r_el.find("PrimaryTuplet")
                            if pt is None:
                                pt = r_el.find("Tuplet")
                            if pt is not None:
                                num_raw = (pt.attrib.get("num") or pt.findtext("Actual") or "").strip()
                                den_raw = (pt.attrib.get("den") or pt.findtext("Normal") or "").strip()
                                if num_raw.isdigit() and int(num_raw) > 1:
                                    tuplet_n = int(num_raw)
                                    if den_raw.isdigit() and int(den_raw) > 0:
                                        tuplet_normal = int(den_raw)
                                        dur_q *= Fraction(tuplet_normal, tuplet_n)

                        is_grace = beat_el.find("GraceNotes") is not None
                        dur_q_adv = Fraction(0, 1) if is_grace else dur_q
                        dur_q_vis = Fraction(9, 100) if is_grace else dur_q

                        # Optional beat-level whammy bar automation
                        beat_whammy_dest = None
                        for bpr in beat_el.findall("./Properties/Property"):
                            if bpr.attrib.get("name") == "WhammyBarDestinationValue":
                                fl = bpr.find("Float")
                                if fl is not None and fl.text:
                                    beat_whammy_dest = float(fl.text) / 50.0  # GP8 units -> semitones

                        for nid in (beat_el.findtext("Notes") or "").split():
                            nel = notes_map.get(nid)
                            if nel is None:
                                continue
                            tie_el = nel.find("Tie")
                            is_tie_dest = tie_el is not None and tie_el.attrib.get("destination") == "true"

                            props: dict[str, str] = {}
                            for pr in nel.findall("./Properties/Property"):
                                pname = pr.attrib.get("name", "")
                                for child in pr:
                                    if child.tag in ("String", "Fret", "Float", "Flags", "Enable", "Number", "HType", "HFret"):
                                        props[pname] = child.text if child.text is not None else "true"

                            raw_str = int(props.get("String", "0"))
                            # Map using the track's true string count (e.g. 7-string: 6->str1 .. 1->str6, 0->str7 skipped with warning)
                            str_num = orig_n_str - raw_str
                            if str_num < 1 or str_num > 6:
                                skipped_extra_strings += 1
                                continue
                            raw_fret_txt = (props.get("Fret", "0") or "0").strip()
                            try:
                                raw_fret = int(raw_fret_txt)
                            except ValueError as exc:
                                raise ValueError(
                                    f"{path.name} bar {b_idx + 1}: invalid non-integer Fret={raw_fret_txt!r} on string {str_num}."
                                ) from exc
                            if raw_fret < 0 or raw_fret > MAX_SUPPORTED_FRET:
                                raise ValueError(
                                    f"{path.name} bar {b_idx + 1}: out-of-range Fret={raw_fret} on string {str_num} "
                                    f"(supported range is 0..{MAX_SUPPORTED_FRET})."
                                )
                            fret = raw_fret
                            midi = tuning_by_str.get(str_num, DEFAULT_TUNING_BY_STR[str_num]) + fret

                            if is_tie_dest:
                                for prev in reversed(raw_notes):
                                    if prev["string"] == str_num:
                                        new_q1 = max(prev["q1"], float(cur_q + dur_q_vis))
                                        prev["q1"] = new_q1
                                        prev["t1"] = float(tempo_map.q_to_clip_t(new_q1))
                                        prev["dur_q"] = new_q1 - prev["q0"]
                                        break
                                continue

                            q0_n = float(cur_q)
                            q1_n = float(cur_q + dur_q_vis)
                            t0_n = float(tempo_map.q_to_clip_t(q0_n))
                            t1_n = float(tempo_map.q_to_clip_t(q1_n))

                            is_bend = ("Bended" in props) or ("BendDestinationValue" in props)
                            b_ctx = f"{path.name} bar {b_idx + 1} (string {str_num}, fret {fret})"
                            if is_bend:
                                b_orig = float(validate_bend_val(props.get("BendOriginValue", "0"), context=b_ctx))
                                b_mid = (
                                    float(validate_bend_val(props["BendMiddleValue"], context=b_ctx))
                                    if "BendMiddleValue" in props
                                    else None
                                )
                                b_dest = float(validate_bend_val(props.get("BendDestinationValue", "0"), context=b_ctx))
                            else:
                                b_orig = 0.0
                                b_mid = None
                                b_dest = 0.0
                            b_peak = max(b_orig, b_dest, b_mid or 0.0)
                            bend_type = ""
                            if is_bend:
                                if b_mid is not None and b_mid > b_dest + 15:
                                    bend_type = "bend_release"
                                elif b_orig > 15 and b_dest <= b_orig:
                                    bend_type = "prebend"
                                else:
                                    bend_type = "bend"

                            techs: list[str] = []
                            if is_bend and b_peak >= MIN_BEND_VAL:
                                techs.append("bend")
                            if nel.find("Vibrato") is not None:
                                techs.append("vibrato")
                            if "Slide" in props:
                                techs.append("slide")
                            if "HopoOrigin" in props:
                                techs.append("hopo_start")
                            if "HopoDestination" in props:
                                techs.append("hopo_end")
                            if "Tapped" in props or (beat_el.find("Tapped") is not None):
                                techs.append("tap")

                            whammy_dict = None
                            if beat_whammy_dest is not None and abs(beat_whammy_dest) >= 0.5:
                                dur_t = max(0.20, t1_n - t0_n)
                                whammy_dict = {
                                    "t_start": round(t0_n + 0.15 * dur_t, 4),
                                    "t_end": round(t1_n, 4),
                                    "orig_semi": 0.0,
                                    "dest_semi": round(beat_whammy_dest, 2),
                                }

                            raw_notes.append({
                                "bar": b_idx + 1,
                                "q0": q0_n,
                                "q1": q1_n,
                                "t0": t0_n,
                                "t1": t1_n,
                                "dur_q": float(dur_q_vis),
                                "pos_in_bar": float((cur_q - q0_bar) / q_len) if q_len > 0 else 0.0,
                                "dur_bar": float(dur_q_vis / q_len) if q_len > 0 else 0.0,
                                "string": str_num,
                                "fret": fret,
                                "midi": midi,
                                "techs": techs,
                                "bend_val": int(round(b_peak)) if is_bend else 0,
                                "bend_type": bend_type,
                                "hp_orig": "HopoOrigin" in props,
                                "hp_dest": "HopoDestination" in props,
                                "slide_flag": int(props.get("Slide", "0")) if "Slide" in props else 0,
                                "tap": "tap" in techs,
                                "dead": "Muted" in props,
                                "grace": is_grace,
                                "tuplet": tuplet_n,
                                "tuplet_normal": tuplet_normal,
                                "whammy": whammy_dict,
                            })
                        cur_q += dur_q_adv

        raw_bar_chords.sort(key=lambda x: x[0])
        chord_events: list[dict[str, Any]] = []
        for cq, csym in raw_bar_chords:
            if not chord_events:
                chord_events.append({"q": float(cq), "chord": csym})
            elif abs(cq - chord_events[-1]["q"]) < 1e-6:
                continue
            elif csym != chord_events[-1]["chord"]:
                chord_events.append({"q": float(cq), "chord": csym})
        chord_hint = chord_events[0]["chord"] if chord_events else ""

        bar_records.append(
            BarEvent(
                bar=b_idx + 1,
                time_sig=ts_label,
                q0=float(q0_bar),
                q1=float(q0_bar + q_len),
                t0=t0_bar,
                t1=t1_bar,
                chord_hint=chord_hint,
                chord_events=chord_events,
            )
        )

    if skipped_extra_strings > 0:
        warnings.warn(
            f"Fretboard rendering currently supports 6-string guitars; skipped {skipped_extra_strings} note(s) outside strings 1-6.",
            UserWarning,
            stacklevel=2,
        )

    # Stable chronological ordering across multi-voice merges
    raw_notes.sort(key=lambda rn: (rn["q0"], rn["string"]))

    # Guard against physically impossible simultaneous different-fret notes on the same string
    seen_onset_str: dict[tuple[int, int], dict[str, Any]] = {}
    for rn in raw_notes:
        if rn.get("grace"):
            continue
        okey = (int(round(rn["q0"] * 10000)), rn["string"])
        prev_n = seen_onset_str.get(okey)
        if prev_n is not None and prev_n["fret"] != rn["fret"]:
            raise ValueError(
                f"{path.name} bar {rn['bar']} (q={rn['q0']:.3g}): conflicting simultaneous notes on "
                f"string {rn['string']} (fret {prev_n['fret']} vs fret {rn['fret']})."
            )
        seen_onset_str[okey] = rn

    # Determine key & sharp/flat spelling
    key_from_score = _parse_key_signature(master_bars)
    if key_override:
        key_label = key_override.strip()
        use_flats = prefer_flats_for_key(key_label)
    elif key_from_score:
        key_label = key_from_score
        use_flats = prefer_flats_for_key(key_label)
    else:
        key_label, use_flats = detect_key_from_notes(raw_notes)

    diatonic_pcs = scale_pcs_for_key(key_label)

    notes: list[NoteEvent] = []
    for idx, rn in enumerate(raw_notes):
        midi = rn["midi"]
        pc = midi % 12
        if "bend" in rn["techs"] and rn["bend_val"] >= MIN_BEND_VAL:
            role = "color"
        elif pc not in diatonic_pcs:
            role = "chromatic"
        else:
            role = "chord"

        notes.append(
            NoteEvent(
                idx=idx,
                bar=rn["bar"],
                q0=rn["q0"],
                q1=rn["q1"],
                t0=rn["t0"],
                t1=rn["t1"],
                dur_q=rn["dur_q"],
                pos_in_bar=rn["pos_in_bar"],
                dur_bar=rn["dur_bar"],
                string=rn["string"],
                fret=rn["fret"],
                midi=midi,
                pitch_name=midi_to_pitch_name(midi, use_flats=use_flats),
                techs=rn["techs"],
                bend_val=rn["bend_val"],
                bend_type=rn["bend_type"],
                hp_orig=rn["hp_orig"],
                hp_dest=rn["hp_dest"],
                slide_flag=rn["slide_flag"],
                tap=rn["tap"],
                dead=rn["dead"],
                grace=rn["grace"],
                tuplet=rn["tuplet"],
                tuplet_normal=rn.get("tuplet_normal"),
                role=role,
                whammy=rn["whammy"],
            )
        )

    clip_duration = max(
        (bar_records[-1].t1 if bar_records else 0.0),
        max((n.t1 for n in notes), default=0.0),
    )

    return SongData(
        title=title,
        artist=artist,
        key_label=key_label,
        bpm=display_bpm,
        tuning_name=infer_tuning_name(tuning_by_str),
        tuning_strings=tuning_string_labels(tuning_by_str, use_flats=use_flats),
        tuning_by_str=tuning_by_str,
        tuning_events=[
            {
                "q": 0.0,
                "t": float(tempo_map.q_to_clip_t(0.0)),
                "tuning_by_str": dict(tuning_by_str),
                "tuning_name": infer_tuning_name(tuning_by_str),
                "tuning_strings": tuning_string_labels(tuning_by_str, use_flats=use_flats),
            }
        ],
        clip_duration=max(0.05, float(clip_duration)),
        bars=bar_records,
        notes=notes,
        use_flats=use_flats,
        sync_points=sync_points,
        tempo_events=tempo_events,
        tempo_ramps=score_ramps,
        tempo_map=tempo_map,
        frame_padding=frame_padding,
    )
