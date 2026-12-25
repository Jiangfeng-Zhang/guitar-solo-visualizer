"""Optional Guitar Pro 3/4/5 (.gp3 / .gp4 / .gp5) parser backed by PyGuitarPro."""

from __future__ import annotations

from fractions import Fraction
import warnings
from pathlib import Path
from typing import Any

from guitar_solo_visualizer.alignment.tempo import TempoMap
from guitar_solo_visualizer.config import RitardandoSegment
from guitar_solo_visualizer.models import BarEvent, NoteEvent, SongData
from guitar_solo_visualizer.parsers import MissingDependencyError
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


def parse_gp5(
    gp_path: str | Path,
    *,
    track_index: int = 0,
    audio_offset: float = 0.0,
    trim_start: float = 0.0,
    ritardando: list[RitardandoSegment] | None = None,
    key_override: str | None = None,
) -> SongData:
    """Parse .gp3/.gp4/.gp5 files using optional PyGuitarPro."""
    try:
        import guitarpro  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingDependencyError(
            "Parsing .gp3/.gp4/.gp5 files requires the optional 'PyGuitarPro' package. "
            "Install it with: pip install 'guitar-solo-visualizer[gp5]' "
            "(or export your tab to .gp / .musicxml, which work with zero extra dependencies)."
        ) from exc

    path = Path(gp_path)
    gp_song = guitarpro.parse(str(path))
    if not gp_song.tracks:
        raise ValueError(f"No tracks found in Guitar Pro file: {path}")
    if track_index < 0 or track_index >= len(gp_song.tracks):
        names = [f"{i}: {(getattr(t, 'name', '') or f'Track {i}').strip()}" for i, t in enumerate(gp_song.tracks)]
        raise ValueError(
            f"Invalid track_index={track_index}. Valid range is 0..{len(gp_song.tracks) - 1} ({', '.join(names)})."
        )

    track = gp_song.tracks[track_index]
    tuning_by_str = dict(DEFAULT_TUNING_BY_STR)
    if getattr(track, "strings", None):
        for s_obj in track.strings:
            if 1 <= int(s_obj.number) <= 6:
                tuning_by_str[int(s_obj.number)] = int(s_obj.value)

    bpm = float(getattr(gp_song, "tempo", 120) or 120)
    raw_tempo_changes: list[tuple[float, float, float]] = []  # (q_pos, target_bpm, ramp_q_len)
    seen_tempo_keys: set[tuple[float, float]] = set()

    def _collect_track_tempo_changes(t_obj) -> None:
        c_q = 0.0
        for meas in (getattr(t_obj, "measures", None) or []):
            ts_m = meas.header.timeSignature
            m_num = int(ts_m.numerator)
            m_den = int(ts_m.denominator.value)
            m_q_len = m_num * (4.0 / max(1, m_den))
            beat_unit_q = 4.0 / max(1, m_den)
            for v_obj in (getattr(meas, "voices", None) or []):
                vq = c_q
                for b_obj in (getattr(v_obj, "beats", None) or []):
                    mtc = getattr(getattr(b_obj, "effect", None), "mixTableChange", None)
                    t_item = getattr(mtc, "tempo", None) if mtc is not None else None
                    if t_item is not None:
                        val = float(getattr(t_item, "value", 0) or 0)
                        if val > 0.0:
                            t_dur_beats = max(0, int(getattr(t_item, "duration", 0) or 0))
                            ramp_q = float(t_dur_beats) * beat_unit_q
                            dedup_k = (round(vq, 4), round(val, 4))
                            if dedup_k not in seen_tempo_keys:
                                seen_tempo_keys.add(dedup_k)
                                raw_tempo_changes.append((vq, val, ramp_q))
                    bd = 4.0 / max(1, int(b_obj.duration.value))
                    if b_obj.duration.isDotted:
                        bd *= 1.5
                    tn = int(getattr(b_obj.duration.tuplet, "enters", 1) or 1)
                    tt = int(getattr(b_obj.duration.tuplet, "times", 1) or 1)
                    if tn > 1:
                        bd *= tt / float(tn)
                    vq += bd
            c_q += m_q_len

    _collect_track_tempo_changes(track)
    if not raw_tempo_changes and track_index != 0 and gp_song.tracks:
        _collect_track_tempo_changes(gp_song.tracks[0])

    raw_tempo_changes.sort(key=lambda x: x[0])
    tempo_events: list[tuple[float, float]] = [(0.0, bpm)]
    score_ramps: list[RitardandoSegment] = []
    running_bpm = bpm
    for q_pos, tgt_bpm, ramp_q in raw_tempo_changes:
        if ramp_q <= 1e-6:
            if q_pos <= 1e-6:
                tempo_events[0] = (0.0, tgt_bpm)
            else:
                tempo_events.append((q_pos, tgt_bpm))
            running_bpm = tgt_bpm
        else:
            if abs(tgt_bpm - running_bpm) > 1e-6:
                score_ramps.append(
                    RitardandoSegment(
                        q_start=q_pos,
                        q_end=q_pos + ramp_q,
                        bpm_start=running_bpm,
                        bpm_end=tgt_bpm,
                        curve="linear",
                    )
                )
            tempo_events.append((q_pos + ramp_q, tgt_bpm))
            running_bpm = tgt_bpm

    raw_bars: list[dict[str, Any]] = []
    raw_notes: list[dict[str, Any]] = []
    cum_q = Fraction(0, 1)
    skipped_extra_strings = 0

    for m_idx, measure in enumerate(track.measures):
        header = measure.header
        ts = header.timeSignature
        num = int(ts.numerator)
        den = int(ts.denominator.value)
        if num <= 0 or den <= 0:
            raise ValueError(f"{path.name} bar {m_idx + 1}: non-positive time signature {num}/{den}.")
        q_len = Fraction(num * 4, den)
        raw_bar_chords: list[tuple[float, str]] = []

        for voice in (measure.voices or []):
            cur_q = cum_q
            for beat in (getattr(voice, "beats", None) or []):
                if getattr(beat.effect, "chord", None) and beat.effect.chord.name:
                    raw_bar_chords.append((float(cur_q), beat.effect.chord.name.strip()))

                dur_q = Fraction(4, max(1, int(beat.duration.value)))
                if beat.duration.isDotted:
                    dur_q *= Fraction(3, 2)
                tuplet_n = int(getattr(beat.duration.tuplet, "enters", 1) or 1)
                tuplet_times = int(getattr(beat.duration.tuplet, "times", 1) or 1)
                if tuplet_n > 1:
                    dur_q *= Fraction(tuplet_times, tuplet_n)

                for note in (getattr(beat, "notes", None) or []):
                    raw_s = int(note.string)
                    if raw_s < 1 or raw_s > 6:
                        skipped_extra_strings += 1
                        continue
                    str_num = raw_s
                    raw_fret = int(note.value)
                    if raw_fret < 0 or raw_fret > MAX_SUPPORTED_FRET:
                        raise ValueError(
                            f"{path.name} bar {m_idx + 1}: out-of-range fret={raw_fret} on string {str_num} "
                            f"(supported range is 0..{MAX_SUPPORTED_FRET})."
                        )
                    fret = raw_fret
                    midi = tuning_by_str.get(str_num, DEFAULT_TUNING_BY_STR[str_num]) + fret
                    is_tie = note.type == guitarpro.NoteType.tie
                    if is_tie:
                        for prev in reversed(raw_notes):
                            if prev["string"] == str_num:
                                prev["q1"] = max(prev["q1"], cur_q + dur_q)
                                prev["dur_q"] = prev["q1"] - prev["q0"]
                                break
                        continue

                    eff = note.effect
                    techs: list[str] = []
                    bend_val = 0
                    bend_type = ""
                    if getattr(eff, "isBend", False) and eff.bend is not None:
                        b_ctx = f"{path.name} bar {m_idx + 1} (string {str_num}, fret {fret})"
                        pts = [
                            validate_bend_val(p.value * 25, context=b_ctx)
                            for p in (eff.bend.points or [])
                        ]
                        peak = max(pts) if pts else 0
                        # PyGuitarPro uses 25 units per quarter-tone -> 50 per semitone (matches GP8!)
                        bend_val = peak
                        if bend_val >= MIN_BEND_VAL:
                            techs.append("bend")
                            bend_type = "bend_release" if (len(pts) >= 3 and pts[-1] < peak) else "bend"
                    if getattr(eff, "vibrato", False):
                        techs.append("vibrato")
                    if getattr(eff, "slides", None):
                        techs.append("slide")
                    hp_orig = bool(getattr(eff, "hammer", False))
                    if hp_orig:
                        techs.append("hopo_start")
                    is_tap = getattr(beat.effect, "slapEffect", None) == guitarpro.SlapEffect.tapping
                    if is_tap:
                        techs.append("tap")

                    raw_notes.append({
                        "bar": m_idx + 1,
                        "q0": float(cur_q),
                        "q1": float(cur_q + dur_q),
                        "dur_q": float(dur_q),
                        "pos_in_bar": float((cur_q - cum_q) / q_len),
                        "dur_bar": float(dur_q / q_len),
                        "string": str_num,
                        "fret": fret,
                        "midi": midi,
                        "techs": techs,
                        "bend_val": bend_val,
                        "bend_type": bend_type,
                        "hp_orig": hp_orig,
                        "hp_dest": False,
                        "slide_flag": 2 if "slide" in techs else 0,
                        "tap": is_tap,
                        "dead": note.type == guitarpro.NoteType.dead,
                        "grace": bool(getattr(eff, "isGrace", False)),
                        "tuplet": tuplet_n,
                        "tuplet_normal": tuplet_times if (tuplet_n > 1 and tuplet_times > 0) else None,
                        "whammy": None,
                    })
                cur_q += dur_q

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

        raw_bars.append({
            "bar": m_idx + 1,
            "time_sig": f"{num}/{den}",
            "q0": cum_q,
            "q1": cum_q + q_len,
            "chord_hint": chord_hint,
            "chord_events": chord_events,
        })
        cum_q += q_len

    if skipped_extra_strings > 0:
        warnings.warn(
            f"Fretboard rendering currently supports 6-string guitars; skipped {skipped_extra_strings} note(s) outside strings 1-6.",
            UserWarning,
            stacklevel=2,
        )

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

    tempo_map = TempoMap(
        tempo_events=tempo_events,
        tempo_ramps=score_ramps,
        default_bpm=bpm,
        audio_offset=audio_offset,
        trim_start=trim_start,
        ritardando=ritardando,
    )

    if key_override:
        key_label = key_override.strip()
        use_flats = prefer_flats_for_key(key_label)
    else:
        key_label, use_flats = detect_key_from_notes(raw_notes)
    diatonic_pcs = scale_pcs_for_key(key_label)

    bar_records = [
        BarEvent(
            bar=b["bar"],
            time_sig=b["time_sig"],
            q0=float(b["q0"]),
            q1=float(b["q1"]),
            t0=float(tempo_map.q_to_clip_t(b["q0"])),
            t1=float(tempo_map.q_to_clip_t(b["q1"])),
            chord_hint=b["chord_hint"],
            chord_events=b["chord_events"],
        )
        for b in raw_bars
    ]

    notes = [
        NoteEvent(
            idx=idx,
            bar=rn["bar"],
            q0=float(rn["q0"]),
            q1=float(rn["q1"]),
            t0=float(tempo_map.q_to_clip_t(rn["q0"])),
            t1=float(tempo_map.q_to_clip_t(rn["q1"])),
            dur_q=float(rn["dur_q"]),
            pos_in_bar=float(rn["pos_in_bar"]),
            dur_bar=float(rn["dur_bar"]),
            string=rn["string"],
            fret=rn["fret"],
            midi=rn["midi"],
            pitch_name=midi_to_pitch_name(rn["midi"], use_flats=use_flats),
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
            role="color" if ("bend" in rn["techs"] and rn["bend_val"] >= MIN_BEND_VAL) else ("chromatic" if rn["midi"] % 12 not in diatonic_pcs else "chord"),
            whammy=None,
        )
        for idx, rn in enumerate(raw_notes)
    ]

    clip_duration = max(
        (bar_records[-1].t1 if bar_records else 0.0),
        max((n.t1 for n in notes), default=0.0),
    )

    return SongData(
        title=(getattr(gp_song, "title", "") or path.stem).strip() or path.stem,
        artist=(getattr(gp_song, "artist", "") or "").strip(),
        key_label=key_label,
        bpm=bpm,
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
        tempo_events=tempo_events,
        tempo_ramps=score_ramps,
        tempo_map=tempo_map,
    )
