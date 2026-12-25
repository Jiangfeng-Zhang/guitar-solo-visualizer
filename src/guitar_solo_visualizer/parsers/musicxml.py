"""Zero-dependency MusicXML (.musicxml / .xml / .mxl) parser using Python stdlib."""

from __future__ import annotations

from fractions import Fraction
import math
import re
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
    NOTE_TO_PC,
    detect_key_from_notes,
    infer_tuning_name,
    midi_to_pitch_name,
    prefer_flats_for_key,
    scale_pcs_for_key,
    tuning_string_labels,
    validate_bend_semitones,
    validate_bend_val,
)

FIFTHS_MAJOR = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}
FIFTHS_MINOR = {
    -7: "Abm", -6: "Ebm", -5: "Bbm", -4: "Fm", -3: "Cm", -2: "Gm", -1: "Dm",
    0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
}

# Complete W3C MusicXML 4.0 <kind-value> enumeration (all 33 standard harmony kinds)
KIND_TO_SUFFIX: dict[str, str] = {
    # Triads
    "major": "",
    "minor": "m",
    "augmented": "aug",
    "diminished": "dim",
    # Sevenths
    "dominant": "7",
    "major-seventh": "maj7",
    "minor-seventh": "m7",
    "diminished-seventh": "dim7",
    "augmented-seventh": "aug7",
    "half-diminished": "m7b5",
    "major-minor": "mMaj7",
    # Sixths
    "major-sixth": "6",
    "minor-sixth": "m6",
    # Ninths
    "dominant-ninth": "9",
    "major-ninth": "maj9",
    "minor-ninth": "m9",
    # Elevenths
    "dominant-11th": "11",
    "major-11th": "maj11",
    "minor-11th": "m11",
    # Thirteenths
    "dominant-13th": "13",
    "major-13th": "maj13",
    "minor-13th": "m13",
    # Suspended
    "suspended-second": "sus2",
    "suspended-fourth": "sus4",
    # Functional / Classical / Other
    "neapolitan": "N6",
    "italian": "It+6",
    "french": "Fr+6",
    "german": "Ger+6",
    "pedal": "(pedal)",
    "power": "5",
    "tristan": "Tristan",
    "other": "(other)",
    "none": "",
}


def _strip_ns(root: ET.Element) -> ET.Element:
    """Remove XML namespaces in-place for clean tag lookup."""
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def _load_musicxml_root(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            xml_member = None
            if "META-INF/container.xml" in zf.namelist():
                c_root = _strip_ns(ET.fromstring(zf.read("META-INF/container.xml")))
                rf = c_root.find(".//rootfile")
                if rf is not None and rf.attrib.get("full-path"):
                    xml_member = rf.attrib["full-path"]
            if not xml_member:
                candidates = [
                    n for n in zf.namelist()
                    if (n.endswith(".xml") or n.endswith(".musicxml")) and not n.startswith("META-INF/")
                ]
                if not candidates:
                    raise ValueError(f"No MusicXML score found inside .mxl archive: {path}")
                xml_member = candidates[0]
            root = ET.fromstring(zf.read(xml_member))
    else:
        root = ET.parse(path).getroot()
    return _strip_ns(root)


BEAT_UNIT_QUARTERS: dict[str, float] = {
    "whole": 4.0,
    "half": 2.0,
    "quarter": 1.0,
    "eighth": 0.5,
    "16th": 0.25,
    "32nd": 0.125,
}


_VALID_STEP_LETTERS = {"A", "B", "C", "D", "E", "F", "G"}


def _parse_exact_fraction(
    raw: str | None,
    *,
    field_name: str,
    bar_num: int,
    path: Path,
    allow_zero: bool = True,
    allow_negative: bool = False,
) -> Fraction:
    """Parse a MusicXML numeric string directly into an exact `Fraction` (never lossy int/float truncation)."""
    txt = (raw or "").strip()
    if not txt:
        raise ValueError(f"{path.name} bar {bar_num}: missing or empty <{field_name}>.")
    try:
        val = Fraction(txt)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{path.name} bar {bar_num}: invalid non-numeric <{field_name}>={raw!r}.") from exc
    if not allow_negative and val < 0:
        raise ValueError(f"{path.name} bar {bar_num}: negative <{field_name}>={raw!r} is not representable.")
    if not allow_zero and val <= 0:
        raise ValueError(f"{path.name} bar {bar_num}: non-positive <{field_name}>={raw!r} must be > 0.")
    return val


def _parse_beats_value(beats_txt: str, *, field_name: str = "beats", bar_num: int = 1, path: Path | None = None) -> tuple[int, str]:
    """Parse standard ('4', '7') and additive ('3+2', '2+2+3') MusicXML <beats>/<beat-type> values; reject non-positive/invalid specs."""
    loc = f"{path.name} bar {bar_num}" if path is not None else f"bar {bar_num}"
    raw_txt = (beats_txt or "").strip()
    if not raw_txt:
        raise ValueError(f"{loc}: empty <{field_name}> in <time>.")
    raw_parts = [p.strip() for p in raw_txt.split("+") if p.strip()]
    nums: list[int] = []
    for p in raw_parts:
        try:
            v = int(p)
        except ValueError as exc:
            raise ValueError(f"{loc}: invalid non-integer <{field_name}>={beats_txt!r} in <time>.") from exc
        if v <= 0:
            raise ValueError(f"{loc}: non-positive <{field_name}>={beats_txt!r} in <time>.")
        nums.append(v)
    if not nums:
        raise ValueError(f"{loc}: invalid <{field_name}>={beats_txt!r} in <time>.")
    return sum(nums), "+".join(str(v) for v in nums)


def _parse_musicxml_time_element(time_el: ET.Element, *, bar_num: int = 1, path: Path | None = None) -> tuple[str, Fraction]:
    """
    Parse ALL (<beats>, <beat-type>) pairs inside a MusicXML <time> element in document order.
    Supports simple ('4/4'), additive ('3+2/4'), and multi-pair compound meters ('3/4+2/4',
    '2/4+3/8', '3/8+2/4+3/8'), returning `(canonical_time_sig, exact_quarter_length_fraction)`.
    """
    pairs: list[tuple[int, str, int]] = []
    pending_beats: tuple[int, str] | None = None
    for ch in time_el:
        if ch.tag == "beats":
            pending_beats = _parse_beats_value(ch.text or "", field_name="beats", bar_num=bar_num, path=path)
        elif ch.tag == "beat-type":
            bt_val, _ = _parse_beats_value(ch.text or "", field_name="beat-type", bar_num=bar_num, path=path)
            b_sum, b_spec = pending_beats if pending_beats is not None else (4, "4")
            pairs.append((b_sum, b_spec, bt_val))
            pending_beats = None
    if not pairs:
        b_txt = time_el.findtext("beats")
        bt_txt = time_el.findtext("beat-type")
        if b_txt is not None or bt_txt is not None:
            b_sum, b_spec = _parse_beats_value(b_txt or "", field_name="beats", bar_num=bar_num, path=path)
            bt_val, _ = _parse_beats_value(bt_txt or "", field_name="beat-type", bar_num=bar_num, path=path)
            pairs.append((b_sum, b_spec, bt_val))
    if not pairs:
        return "4/4", Fraction(4, 1)

    total_q = sum((Fraction(b_sum * 4, bt_val) for b_sum, _, bt_val in pairs), Fraction(0, 1))
    if len(pairs) == 1:
        _, b_spec, bt_val = pairs[0]
        return f"{b_spec}/{bt_val}", total_q
    return "+".join(f"{b_spec}/{bt_val}" for _, b_spec, bt_val in pairs), total_q


def _parse_staff_details_block(
    sd: ET.Element,
    prev_tuning: dict[int, int],
    prev_n_lines: int,
    prev_capo: int,
    *,
    bar_num: int,
    path: Path,
) -> tuple[dict[int, int], int, int, bool]:
    """
    Validate and parse a `<staff-details>` block (supporting both full 6-string declarations and
    partial mid-song single-string retuning or `<capo>` updates).
    Raises a clear `ValueError` on malformed/incomplete `<staff-tuning>` definitions.
    """
    sl_txt = (sd.findtext("staff-lines") or "").strip()
    block_tunings = sd.findall("staff-tuning")
    capo_txt = (sd.findtext("capo") or "").strip()

    n_lines = prev_n_lines
    if sl_txt:
        if not sl_txt.isdigit() or int(sl_txt) <= 0:
            raise ValueError(f"{path.name} bar {bar_num}: invalid <staff-lines>={sl_txt!r} in <staff-details>.")
        n_lines = int(sl_txt)
    elif block_tunings and prev_n_lines <= 0:
        n_lines = max(6, len(block_tunings))

    capo = prev_capo
    if capo_txt:
        try:
            capo = int(capo_txt)
        except ValueError as exc:
            raise ValueError(f"{path.name} bar {bar_num}: invalid <capo>={capo_txt!r} in <staff-details>.") from exc
        if capo < 0 or capo > 24:
            raise ValueError(f"{path.name} bar {bar_num}: out-of-range <capo>={capo} in <staff-details>.")

    if not block_tunings and not capo_txt:
        return dict(prev_tuning), n_lines, capo, False

    if block_tunings and not sl_txt:
        # Ensure n_lines covers explicit line attributes when <staff-lines> was omitted
        parsed_lines: list[int] = []
        for st in block_tunings:
            lt = (st.attrib.get("line") or "").strip()
            if not lt.isdigit() or int(lt) < 1:
                raise ValueError(f"{path.name} bar {bar_num}: invalid <staff-tuning line={lt!r}> (must be >= 1).")
            parsed_lines.append(int(lt))
        n_lines = max(n_lines, len(block_tunings), max(parsed_lines))

    updated = dict(prev_tuning)
    for st in block_tunings:
        lt = (st.attrib.get("line") or "").strip()
        if not lt.isdigit():
            raise ValueError(f"{path.name} bar {bar_num}: missing or non-integer <staff-tuning line={lt!r}>.")
        line = int(lt)
        if line < 1 or line > max(1, n_lines):
            raise ValueError(
                f"{path.name} bar {bar_num}: out-of-range <staff-tuning line='{line}'> for staff-lines={n_lines}."
            )
        t_step = (st.findtext("tuning-step") or "").strip().upper()
        if t_step not in _VALID_STEP_LETTERS:
            raise ValueError(
                f"{path.name} bar {bar_num}: missing or invalid <tuning-step>={t_step!r} in <staff-tuning line='{line}'>."
            )
        oct_raw = (st.findtext("tuning-octave") or "").strip()
        try:
            t_oct = int(oct_raw)
        except ValueError as exc:
            raise ValueError(
                f"{path.name} bar {bar_num}: missing or invalid <tuning-octave>={oct_raw!r} in <staff-tuning line='{line}'>."
            ) from exc
        if t_oct < -1 or t_oct > 9:
            raise ValueError(
                f"{path.name} bar {bar_num}: out-of-range <tuning-octave>={t_oct} in <staff-tuning line='{line}'>."
            )
        alt_raw = (st.findtext("tuning-alter") or "0").strip()
        try:
            t_alter_f = float(alt_raw)
            if not math.isfinite(t_alter_f):
                raise ValueError("non-finite")
            t_alter = int(round(t_alter_f))
        except ValueError as exc:
            raise ValueError(
                f"{path.name} bar {bar_num}: invalid <tuning-alter>={alt_raw!r} in <staff-tuning line='{line}'>."
            ) from exc

        # In MusicXML TAB, line 1 is lowest string (n_lines) and line N is highest string (1)
        str_num = n_lines + 1 - line
        if 1 <= str_num <= 6:
            updated[str_num] = _step_alter_octave_to_midi(t_step, t_alter, t_oct)

    return updated, n_lines, capo, True


def _sound_offset_quarters(
    sound_el: ET.Element | None,
    parent_dir_el: ET.Element | None,
    divisions: Fraction,
    *,
    bar_num: int,
    path: Path,
) -> Fraction:
    """
    Resolve playback timing offset in quarter notes for a MusicXML `<sound>` or `<direction>` element:
    1. `<sound><offset>` (nested inside `<sound>`): shifts playback by `offset / divisions` unless
       explicitly marked `sound="no"` (visual-only).
    2. `<direction><offset sound="yes">` (direct child of `<direction>`): shifts playback by
       `offset / divisions`; omitted or `sound="no"` affects visual layout only.
    """
    if sound_el is not None:
        snd_off = sound_el.find("offset")
        if snd_off is not None:
            snd_attr = (snd_off.attrib.get("sound") or "").strip().lower()
            if snd_attr == "no":
                return Fraction(0, 1)
            off_txt = (snd_off.text or "").strip()
            if off_txt:
                off_val = _parse_exact_fraction(
                    off_txt,
                    field_name="offset",
                    bar_num=bar_num,
                    path=path,
                    allow_zero=True,
                    allow_negative=True,
                )
                return off_val / divisions
            return Fraction(0, 1)

    if parent_dir_el is not None:
        dir_off = parent_dir_el.find("offset")
        if dir_off is not None and (dir_off.attrib.get("sound") or "").strip().lower() == "yes":
            off_txt = (dir_off.text or "").strip()
            if off_txt:
                off_val = _parse_exact_fraction(
                    off_txt,
                    field_name="offset",
                    bar_num=bar_num,
                    path=path,
                    allow_zero=True,
                    allow_negative=True,
                )
                return off_val / divisions
    return Fraction(0, 1)


def _step_alter_octave_to_midi(step: str, alter: int, octave: int) -> int:
    pc = NOTE_TO_PC.get(step.upper(), 0)
    return (octave + 1) * 12 + pc + alter


def _solve_simultaneous_strings(
    group: list[dict[str, Any]],
    *,
    sustaining_strings: set[int],
    prev_fret: int,
    bar_num: int,
    q0: Fraction,
    path: Path,
) -> int:
    """
    Jointly allocate distinct guitar strings (1..6) for all simultaneous non-grace notes at exact onset `q0`:
    1. Lock notes with explicit `<string>` (rejecting explicit same-string different-fret collisions with ValueError);
    2. Jointly assign remaining unpinned notes onto unoccupied legal strings (0..MAX_SUPPORTED_FRET), minimizing
       hand fret span + distance from `prev_fret` while strongly avoiding strings occupied by sustaining voices;
    3. Fail fast with clear ValueError when simultaneous multi-note pitches have no valid distinct-string assignment.
    Returns updated `prev_fret`.
    """
    locked_by_str: dict[int, dict[str, Any]] = {}
    unpinned: list[dict[str, Any]] = []

    for item in group:
        tuning = item["tuning_snapshot"]
        exp_s = item["explicit_str"]
        exp_f = item["explicit_fret"]
        midi = item["midi"]
        assigned_s: int | None = None
        assigned_f: int | None = None

        if exp_s is not None and exp_f is not None:
            assigned_s, assigned_f = exp_s, exp_f
        elif exp_s is not None:
            cand_f = midi - tuning.get(exp_s, DEFAULT_TUNING_BY_STR[exp_s])
            if 0 <= cand_f <= MAX_SUPPORTED_FRET:
                assigned_s, assigned_f = exp_s, cand_f

        if assigned_s is not None and assigned_f is not None:
            if assigned_s in locked_by_str:
                prev_item = locked_by_str[assigned_s]
                if prev_item["staff"] != item["staff"] and prev_item["tuning_snapshot"] != item["tuning_snapshot"]:
                    name_a = infer_tuning_name(prev_item["tuning_snapshot"])
                    name_b = infer_tuning_name(item["tuning_snapshot"])
                    raise ValueError(
                        f"{path.name} bar {bar_num}: simultaneous active notes on staff {prev_item['staff']} "
                        f"({name_a}) and staff {item['staff']} ({name_b}) have conflicting tunings that cannot "
                        "be represented simultaneously on a single 6-string fretboard."
                    )
                if prev_item["fret"] != assigned_f or prev_item["midi"] != midi:
                    raise ValueError(
                        f"{path.name} bar {bar_num} (q={float(q0):.3g}): conflicting simultaneous notes on "
                        f"string {assigned_s} (fret {prev_item['fret']} vs fret {assigned_f}) cannot be played "
                        "simultaneously on a single guitar string."
                    )
            item["string"] = assigned_s
            item["fret"] = assigned_f
            locked_by_str[assigned_s] = item
        else:
            unpinned.append(item)

    if not unpinned:
        nz = [it["fret"] for it in group if it["fret"] > 0]
        return int(round(sum(nz) / len(nz))) if nz else group[-1]["fret"]

    locked_strs = set(locked_by_str.keys())
    if len(locked_strs) + len(unpinned) > 6:
        raise ValueError(
            f"{path.name} bar {bar_num} (q={float(q0):.3g}): {len(locked_strs) + len(unpinned)} simultaneous "
            "notes exceed 6-string guitar capacity."
        )

    # Single-note onset: fast path preserving legacy out-of-range fallback while avoiding sustaining strings
    if len(group) == 1:
        item = unpinned[0]
        tuning = item["tuning_snapshot"]
        midi = item["midi"]
        exp_f = item["explicit_fret"]
        cands: list[tuple[int, int]] = []
        for s in range(1, 7):
            f = midi - tuning.get(s, DEFAULT_TUNING_BY_STR[s])
            if 0 <= f <= MAX_SUPPORTED_FRET:
                cands.append((s, f))
        if exp_f is not None:
            exact_f = [sf for sf in cands if sf[1] == exp_f]
            if exact_f:
                cands = exact_f
        if cands:
            best_s, best_f = min(
                cands,
                key=lambda sf: (
                    abs(sf[1] - prev_fret)
                    + (0.4 if sf[1] == 0 else 0.0)
                    + (40.0 if sf[1] > 24 else 0.0)
                    + (12.0 if sf[0] in sustaining_strings else 0.0)
                ),
            )
            item["string"], item["fret"] = best_s, best_f
        else:
            s_fb, f_fb = _infer_string_fret(midi, tuning, prev_fret=prev_fret)
            item["string"], item["fret"] = s_fb, f_fb
        return item["fret"]

    # Simultaneous multi-note onset (>= 2 notes): joint distinct-string backtracking optimization
    cand_lists: list[list[tuple[int, int]]] = []
    for item in unpinned:
        tuning = item["tuning_snapshot"]
        midi = item["midi"]
        exp_f = item["explicit_fret"]
        cands = []
        for s in range(1, 7):
            if s in locked_strs:
                continue
            f = midi - tuning.get(s, DEFAULT_TUNING_BY_STR[s])
            if 0 <= f <= MAX_SUPPORTED_FRET:
                cands.append((s, f))
        if exp_f is not None:
            exact_f = [sf for sf in cands if sf[1] == exp_f]
            if exact_f:
                cands = exact_f
        if not cands:
            raise ValueError(
                f"{path.name} bar {bar_num} (q={float(q0):.3g}): simultaneous note (MIDI {midi}) has no "
                f"available string outside occupied strings {sorted(locked_strs)}."
            )
        cand_lists.append(cands)

    locked_nz_frets = [it["fret"] for it in locked_by_str.values() if it["fret"] > 0]
    best_cost = float("inf")
    best_assign: list[tuple[int, int]] | None = None
    cur_assign: list[tuple[int, int]] = []
    used_strs = set(locked_strs)

    def _search(idx_u: int, partial_cost: float) -> None:
        nonlocal best_cost, best_assign
        if partial_cost >= best_cost:
            return
        if idx_u == len(unpinned):
            nz = locked_nz_frets + [f for _, f in cur_assign if f > 0]
            span_pen = 1.5 * (max(nz) - min(nz)) if len(nz) >= 2 else 0.0
            total = partial_cost + span_pen
            if total < best_cost:
                best_cost = total
                best_assign = list(cur_assign)
            return
        for s, f in cand_lists[idx_u]:
            if s in used_strs:
                continue
            step_cost = (
                abs(f - prev_fret)
                + (0.4 if f == 0 else 0.0)
                + (40.0 if f > 24 else 0.0)
                + (12.0 if s in sustaining_strings else 0.0)
            )
            used_strs.add(s)
            cur_assign.append((s, f))
            _search(idx_u + 1, partial_cost + step_cost)
            cur_assign.pop()
            used_strs.remove(s)

    _search(0, 0.0)
    if best_assign is None:
        raise ValueError(
            f"{path.name} bar {bar_num} (q={float(q0):.3g}): simultaneous notes "
            f"(MIDIs {[it['midi'] for it in group]}) cannot be assigned to distinct strings on a 6-string guitar."
        )

    for item, (s, f) in zip(unpinned, best_assign):
        item["string"] = s
        item["fret"] = f

    nz_all = [it["fret"] for it in group if it["fret"] > 0]
    return int(round(sum(nz_all) / len(nz_all))) if nz_all else group[-1]["fret"]


def _infer_string_fret(midi: int, tuning_by_str: dict[int, int], prev_fret: int = 7) -> tuple[int, int]:
    """Fallback string/fret chooser when a MusicXML score lacks explicit <technical> TAB tags."""
    for max_f in (24, MAX_SUPPORTED_FRET):
        best: tuple[float, int, int] | None = None
        for s in range(1, 7):
            open_m = tuning_by_str.get(s, DEFAULT_TUNING_BY_STR[s])
            fret = midi - open_m
            if 0 <= fret <= max_f:
                cost = abs(fret - prev_fret) + (0.4 if fret == 0 else 0.0)
                if best is None or cost < best[0]:
                    best = (cost, s, fret)
        if best is not None:
            return best[1], best[2]
    # Clamp to nearest reachable string within supported fret range
    if midi < tuning_by_str[6]:
        return 6, 0
    return 1, min(MAX_SUPPORTED_FRET, max(0, midi - tuning_by_str[1]))


def _parse_harmony_symbol(harmony_el: ET.Element) -> str:
    kind_el = harmony_el.find("kind")
    kind_text = kind_el.attrib.get("text") if kind_el is not None else None
    raw_kind = (kind_el.text or "major").strip() if kind_el is not None else "major"
    kind_val = raw_kind.lower()
    if kind_val == "none":
        return "N.C."

    root_el = harmony_el.find("root")
    if root_el is None:
        return ""
    step = (root_el.findtext("root-step") or "").strip()
    if not step:
        return ""
    alter = int(round(float(root_el.findtext("root-alter") or "0")))
    acc = "#" * alter if alter > 0 else ("b" * (-alter) if alter < 0 else "")
    # Always derive chord harmony from structured W3C MusicXML <kind> + <degree>;
    # never let free-form display attribute `kind/@text` (e.g. text="Power" or text="Major7")
    # override standard structured chord theory! Only accept pure additive modifier text
    # (e.g. legacy `<kind text="add9">major</kind>` without <degree>) or fallback for kind="other"/unrecognized.
    has_degrees = bool(harmony_el.findall("degree"))
    if kind_val in KIND_TO_SUFFIX and kind_val != "other":
        suffix = KIND_TO_SUFFIX[kind_val]
        if (
            not has_degrees
            and kind_text is not None
            and kind_val in ("major", "minor")
            and re.fullmatch(r"(?:add[#b]?\d+|6/9)", kind_text.strip(), flags=re.IGNORECASE)
        ):
            suffix += kind_text.strip()
    elif kind_val == "other":
        if not has_degrees and kind_text is not None and kind_text.strip() != "":
            suffix = kind_text.strip()
        else:
            suffix = "(other)"
    else:
        warnings.warn(
            f"Unrecognized MusicXML harmony <kind> '{raw_kind}'; preserving raw kind suffix instead of defaulting to major triad.",
            UserWarning,
            stacklevel=2,
        )
        suffix = kind_text.strip() if (kind_text is not None and kind_text.strip() != "") else f"({raw_kind})"

    # Structured <degree> modifications (alter / add / subtract, e.g. b5, #5, add9, no5)
    for deg_el in harmony_el.findall("degree"):
        d_val = (deg_el.findtext("degree-value") or "").strip()
        if not d_val.isdigit():
            continue
        try:
            d_alt = int(round(float(deg_el.findtext("degree-alter") or "0")))
        except ValueError:
            d_alt = 0
        d_type = (deg_el.findtext("degree-type") or "").strip().lower()
        d_acc = "#" * d_alt if d_alt > 0 else ("b" * (-d_alt) if d_alt < 0 else "")
        mod_tok = ""
        if d_type == "alter":
            mod_tok = f"{d_acc}{d_val}"
        elif d_type == "add":
            mod_tok = f"add{d_acc}{d_val}"
        elif d_type == "subtract":
            mod_tok = f"no{d_acc}{d_val}" if d_alt != 0 else f"no{d_val}"
        if mod_tok and mod_tok.lower() not in suffix.lower():
            # Wrap leading b/# modifiers in parentheses when suffix is empty (e.g. C(b5), D(b5), C(#5))
            # so root-accidental parsing never misreads C(b5) as Cb5!
            if not suffix and mod_tok[0] in ("b", "#"):
                suffix += f"({mod_tok})"
            else:
                suffix += mod_tok

    bass_el = harmony_el.find("bass")
    slash = ""
    if bass_el is not None:
        bstep = (bass_el.findtext("bass-step") or "").strip()
        if bstep:
            balter = int(round(float(bass_el.findtext("bass-alter") or "0")))
            bacc = "#" * balter if balter > 0 else ("b" * (-balter) if balter < 0 else "")
            slash = f"/{bstep}{bacc}"
    return f"{step}{acc}{suffix}{slash}"


def parse_musicxml(
    xml_path: str | Path,
    *,
    track_index: int = 0,
    audio_offset: float = 0.0,
    trim_start: float = 0.0,
    ritardando: list[RitardandoSegment] | None = None,
    key_override: str | None = None,
) -> SongData:
    """Parse MusicXML (.musicxml / .xml / .mxl) into a normalized SongData object."""
    path = Path(xml_path)
    root = _load_musicxml_root(path)

    title = (
        root.findtext("./work/work-title")
        or root.findtext("./movement-title")
        or path.stem
    ).strip() or path.stem
    artist = (root.findtext("./identification/creator") or "").strip()

    parts = root.findall("./part")
    if not parts:
        raise ValueError(f"No <part> elements found in MusicXML: {path}")
    if track_index < 0 or track_index >= len(parts):
        part_names = [
            f"{i}: {(p.attrib.get('id') or f'P{i+1}')}"
            for i, p in enumerate(parts)
        ]
        raise ValueError(
            f"Invalid track_index={track_index}. Valid range is 0..{len(parts) - 1} ({', '.join(part_names)})."
        )
    part = parts[track_index]

    measures = part.findall("./measure")
    if not measures:
        raise ValueError(f"No <measure> elements found in MusicXML: {path}")

    # Pre-scan all known staff IDs and explicitly numbered tuning-bearing staffs across the part
    known_staffs: set[str] = {"1"}
    explicit_tuning_staffs: set[str] = set()
    for meas in measures:
        for st_el in meas.findall("./attributes/staves"):
            st_txt = (st_el.text or "").strip()
            if st_txt.isdigit():
                for si in range(1, int(st_txt) + 1):
                    known_staffs.add(str(si))
        for sd in meas.findall("./attributes/staff-details"):
            sd_num = (sd.attrib.get("number") or "").strip()
            if sd_num:
                known_staffs.add(sd_num)
                if sd.findall("staff-tuning") or (sd.findtext("capo") or "").strip():
                    explicit_tuning_staffs.add(sd_num)
        for tr_el in meas.findall("./attributes/transpose"):
            tr_num = (tr_el.attrib.get("number") or "").strip()
            if tr_num:
                known_staffs.add(tr_num)
        for n_el in meas.findall("./note"):
            st_n = (n_el.findtext("staff") or "").strip()
            if st_n:
                known_staffs.add(st_n)

    # Unified chronological per-staff tuning, capo, and transpose state (zero shadowing between numbered & unnumbered)
    default_raw_tuning: dict[int, int] = dict(DEFAULT_TUNING_BY_STR)
    default_n_lines: int = 6
    default_capo: int = 0
    raw_tuning_by_staff: dict[str, dict[int, int]] = {}
    n_lines_by_staff: dict[str, int] = {}
    capo_by_staff: dict[str, int] = {}
    transpose_by_staff: dict[str, int] = {}
    default_transpose = 0
    staff_tuning_events: dict[str, list[tuple[Fraction, dict[int, int]]]] = {}

    def _record_tuning_event(
        ev_list: list[tuple[Fraction, dict[int, int]]],
        ev_q: Fraction,
        prev_eff: dict[int, int],
        new_eff: dict[int, int],
    ) -> None:
        if not ev_list:
            if ev_q > Fraction(0, 1):
                ev_list.append((Fraction(0, 1), dict(prev_eff)))
                if new_eff != prev_eff:
                    ev_list.append((ev_q, dict(new_eff)))
            else:
                ev_list.append((Fraction(0, 1), dict(new_eff)))
        elif ev_list[-1][0] == ev_q:
            ev_list[-1] = (ev_q, dict(new_eff))
        elif ev_list[-1][1] != new_eff:
            ev_list.append((ev_q, dict(new_eff)))

    def _effective_staff_tuning(staff_id: str) -> dict[int, int]:
        if staff_id in raw_tuning_by_staff:
            base = raw_tuning_by_staff[staff_id]
            capo = capo_by_staff.get(staff_id, 0)
        elif staff_id in explicit_tuning_staffs:
            # This staff owns its own numbered <staff-details> later in the score:
            # before its first explicit declaration, retain default tuning (never borrow another staff!).
            base = default_raw_tuning
            capo = default_capo
        elif len(explicit_tuning_staffs) == 1:
            sole_staff = next(iter(explicit_tuning_staffs))
            base = raw_tuning_by_staff.get(sole_staff, default_raw_tuning)
            capo = capo_by_staff.get(sole_staff, default_capo)
        else:
            base = default_raw_tuning
            capo = default_capo
        return {s: base.get(s, DEFAULT_TUNING_BY_STR[s]) + capo for s in range(1, 7)}

    def _effective_staff_transpose(staff_id: str) -> int:
        return transpose_by_staff.get(staff_id, default_transpose)

    divisions = Fraction(1, 1)
    time_sig_str = "4/4"
    nominal_q_len = Fraction(4, 1)
    tempo_events: list[tuple[float, float]] = []
    key_from_score: str | None = None
    cum_q = Fraction(0, 1)

    raw_bars: list[dict[str, Any]] = []
    pending_notes: list[dict[str, Any]] = []
    skipped_extra_strings = 0

    for m_idx, meas in enumerate(measures):
        bar_num = m_idx + 1
        cur_q = cum_q
        max_q_in_meas = cum_q
        raw_bar_chords: list[tuple[Fraction, str]] = []
        last_note_q0 = cur_q
        is_implicit = (meas.attrib.get("implicit", "").strip().lower() == "yes")

        for child in meas:
            tag = child.tag
            if tag == "attributes":
                div_el = child.find("divisions")
                if div_el is not None:
                    divisions = _parse_exact_fraction(
                        div_el.text,
                        field_name="divisions",
                        bar_num=bar_num,
                        path=path,
                        allow_zero=False,
                        allow_negative=False,
                    )
                time_el = child.find("time")
                if time_el is not None:
                    time_sig_str, nominal_q_len = _parse_musicxml_time_element(time_el, bar_num=bar_num, path=path)
                for sd in child.findall("staff-details"):
                    raw_sd_num = (sd.attrib.get("number") or "").strip()
                    if raw_sd_num:
                        known_staffs.add(raw_sd_num)
                        target_staffs = [raw_sd_num]
                    else:
                        # Per W3C MusicXML 4.0, unnumbered <staff-details> applies chronologically to the
                        # default staff and every tracked staff (eliminating number="1" vs unnumbered shadowing).
                        new_dt, new_dnl, new_dcp, d_changed = _parse_staff_details_block(
                            sd, default_raw_tuning, default_n_lines, default_capo, bar_num=bar_num, path=path,
                        )
                        default_n_lines = new_dnl
                        if d_changed:
                            default_raw_tuning = new_dt
                            default_capo = new_dcp
                        target_staffs = sorted(known_staffs)

                    for sd_key in target_staffs:
                        prev_t = raw_tuning_by_staff.get(sd_key, dict(default_raw_tuning if raw_sd_num else DEFAULT_TUNING_BY_STR))
                        prev_nl = n_lines_by_staff.get(sd_key, default_n_lines)
                        prev_cp = capo_by_staff.get(sd_key, default_capo if raw_sd_num else 0)
                        prev_eff = {s: prev_t.get(s, DEFAULT_TUNING_BY_STR[s]) + prev_cp for s in range(1, 7)}
                        new_t, new_nl, new_cp, changed = _parse_staff_details_block(
                            sd, prev_t, prev_nl, prev_cp, bar_num=bar_num, path=path,
                        )
                        n_lines_by_staff[sd_key] = new_nl
                        if changed:
                            raw_tuning_by_staff[sd_key] = new_t
                            capo_by_staff[sd_key] = new_cp
                            eff_t = {s: new_t.get(s, DEFAULT_TUNING_BY_STR[s]) + new_cp for s in range(1, 7)}
                            ev_list = staff_tuning_events.setdefault(sd_key, [])
                            _record_tuning_event(ev_list, cur_q, prev_eff, eff_t)
                for tr_el in child.findall("transpose"):
                    tr_chrom = int(round(float(tr_el.findtext("chromatic") or "0")))
                    tr_oct = int(round(float(tr_el.findtext("octave-change") or "0")))
                    tr_val = tr_chrom + 12 * tr_oct
                    tr_num = (tr_el.attrib.get("number") or "").strip()
                    if tr_num:
                        known_staffs.add(tr_num)
                        transpose_by_staff[tr_num] = tr_val
                    else:
                        default_transpose = tr_val
                        for k_st in known_staffs:
                            transpose_by_staff[k_st] = tr_val
                if key_from_score is None:
                    key_el = child.find("key")
                    if key_el is not None and key_el.findtext("fifths") is not None:
                        fifths = int(key_el.findtext("fifths") or "0")
                        mode = (key_el.findtext("mode") or "major").strip().lower()
                        key_from_score = (FIFTHS_MINOR if "min" in mode else FIFTHS_MAJOR).get(fifths)

            elif tag == "direction":
                met = child.find(".//metronome")
                snd = child.find("sound")
                dir_offset_q = _sound_offset_quarters(
                    snd, child, divisions, bar_num=bar_num, path=path,
                )
                dir_q = max(Fraction(0, 1), cur_q + dir_offset_q)

                parsed_bpm: float | None = None
                if met is not None and met.findtext("per-minute"):
                    try:
                        pm_val = float((met.findtext("per-minute") or "").strip())
                        if math.isfinite(pm_val) and pm_val > 0.0:
                            unit_txt = (met.findtext("beat-unit") or "quarter").strip().lower()
                            unit_q = BEAT_UNIT_QUARTERS.get(unit_txt, 1.0)
                            dots = len(met.findall("beat-unit-dot"))
                            dot_mult = 1.75 if dots >= 2 else (1.5 if dots == 1 else 1.0)
                            parsed_bpm = pm_val * unit_q * dot_mult
                    except ValueError:
                        parsed_bpm = None
                if parsed_bpm is None and snd is not None and snd.attrib.get("tempo"):
                    try:
                        snd_val = float(snd.attrib["tempo"])
                        if math.isfinite(snd_val) and snd_val > 0.0:
                            parsed_bpm = snd_val
                    except ValueError:
                        parsed_bpm = None
                if parsed_bpm is not None:
                    tempo_events.append((float(dir_q), parsed_bpm))

            elif tag == "sound":
                if child.attrib.get("tempo"):
                    try:
                        snd_val = float(child.attrib["tempo"])
                    except ValueError:
                        snd_val = 0.0
                    if math.isfinite(snd_val) and snd_val > 0.0:
                        snd_offset_q = _sound_offset_quarters(
                            child, None, divisions, bar_num=bar_num, path=path,
                        )
                        snd_q = max(Fraction(0, 1), cur_q + snd_offset_q)
                        tempo_events.append((float(snd_q), snd_val))

            elif tag == "harmony":
                sym = _parse_harmony_symbol(child)
                if sym:
                    offset_q = Fraction(0, 1)
                    off_txt = child.findtext("offset")
                    if off_txt is not None and off_txt.strip():
                        off_val = _parse_exact_fraction(
                            off_txt,
                            field_name="offset",
                            bar_num=bar_num,
                            path=path,
                            allow_zero=True,
                            allow_negative=True,
                        )
                        offset_q = off_val / divisions
                    ev_q = max(Fraction(0, 1), cur_q + offset_q)
                    raw_bar_chords.append((ev_q, sym))

            elif tag == "backup":
                dur_raw = _parse_exact_fraction(
                    child.findtext("duration") or "0",
                    field_name="duration",
                    bar_num=bar_num,
                    path=path,
                    allow_zero=True,
                    allow_negative=False,
                )
                dur = dur_raw / divisions
                cur_q = max(cum_q, cur_q - dur)

            elif tag == "forward":
                dur_raw = _parse_exact_fraction(
                    child.findtext("duration") or "0",
                    field_name="duration",
                    bar_num=bar_num,
                    path=path,
                    allow_zero=True,
                    allow_negative=False,
                )
                dur = dur_raw / divisions
                cur_q += dur
                max_q_in_meas = max(max_q_in_meas, cur_q)

            elif tag == "note":
                is_chord_tone = child.find("chord") is not None
                is_grace = child.find("grace") is not None
                is_rest = child.find("rest") is not None
                if is_grace:
                    dur_q = Fraction(9, 100)
                else:
                    dur_el = child.find("duration")
                    dur_raw = (
                        _parse_exact_fraction(
                            dur_el.text,
                            field_name="duration",
                            bar_num=bar_num,
                            path=path,
                            allow_zero=True,
                            allow_negative=False,
                        )
                        if dur_el is not None
                        else Fraction(0, 1)
                    )
                    dur_q = dur_raw / divisions
                note_q0 = last_note_q0 if is_chord_tone else cur_q

                if not is_rest:
                    note_staff = (child.findtext("staff") or "1").strip() or "1"
                    cur_tuning = _effective_staff_tuning(note_staff)
                    cur_transpose = _effective_staff_transpose(note_staff)

                    # Pitch
                    pitch_el = child.find("pitch")
                    pitch_midi: int | None = None
                    if pitch_el is not None:
                        step = (pitch_el.findtext("step") or "E").strip()
                        alter = int(round(float(pitch_el.findtext("alter") or "0")))
                        octave = int(pitch_el.findtext("octave") or "4")
                        pitch_midi = _step_alter_octave_to_midi(step, alter, octave)

                    notations_list = child.findall("notations")
                    tech_els = [t_el for n_el in notations_list for t_el in n_el.findall("technical")]

                    str_num: int | None = None
                    fret: int | None = None
                    out_of_6str = False
                    for t_el in tech_els:
                        if str_num is None and not out_of_6str:
                            s_txt = t_el.findtext("string")
                            if s_txt and s_txt.strip().isdigit():
                                raw_s = int(s_txt.strip())
                                if raw_s < 1 or raw_s > 6:
                                    out_of_6str = True
                                else:
                                    str_num = raw_s
                    for t_el in tech_els:
                        if fret is None:
                            f_txt = t_el.findtext("fret")
                            if f_txt is not None and f_txt.strip() != "":
                                raw_f_txt = f_txt.strip()
                                try:
                                    raw_f = int(raw_f_txt)
                                except ValueError as exc:
                                    raise ValueError(
                                        f"{path.name} bar {bar_num}: invalid non-integer <fret>={f_txt!r} on string {str_num or '?'}."
                                    ) from exc
                                if raw_f < 0 or raw_f > MAX_SUPPORTED_FRET:
                                    raise ValueError(
                                        f"{path.name} bar {bar_num}: out-of-range <fret>={raw_f} on string {str_num or '?'} "
                                        f"(supported range is 0..{MAX_SUPPORTED_FRET})."
                                    )
                                fret = raw_f

                    if out_of_6str:
                        skipped_extra_strings += 1
                        if not is_chord_tone and not is_grace:
                            last_note_q0 = cur_q
                            cur_q += dur_q
                            max_q_in_meas = max(max_q_in_meas, cur_q)
                        continue

                    if str_num is not None and fret is not None:
                        # Explicit <string>/<fret> yields exact sounding pitch via active staff tuning + fret
                        midi = cur_tuning.get(str_num, DEFAULT_TUNING_BY_STR[str_num]) + fret
                    elif pitch_midi is not None:
                        # Apply active staff <transpose> (chromatic + 12*octave-change) to written pitch
                        midi = pitch_midi + cur_transpose
                    else:
                        str_num = str_num if str_num is not None else 3
                        fret = fret if fret is not None else 0
                        midi = cur_tuning.get(str_num, DEFAULT_TUNING_BY_STR[str_num]) + fret

                    # Ties metadata (resolved in chronological Phase 2 so simultaneous joint string allocation
                    # and sustaining-voice tie tracking stay 100% consistent across multi-voice <backup>!)
                    voice_id = (child.findtext("voice") or "1").strip() or "1"
                    tie_els = child.findall("tie") + [t_el for n_el in notations_list for t_el in n_el.findall("tied")]
                    tied_stop = any(t_el.attrib.get("type") == "stop" for t_el in tie_els)
                    tied_start = any(t_el.attrib.get("type") == "start" for t_el in tie_els)

                    # Techniques (merged across ALL <technical> and <notations> blocks on this note)
                    techs: list[str] = []
                    bend_val = 0
                    bend_type = ""
                    hp_orig = False
                    hp_dest = False
                    slide_flag = 0
                    is_tap = False

                    for t_el in tech_els:
                        bend_el = t_el.find("bend")
                        if bend_el is not None:
                            alter_txt = bend_el.findtext("bend-alter")
                            b_ctx = (
                                f"{path.name} bar {bar_num} "
                                f"(string {str_num or '?'}, fret {fret if fret is not None else '?'})"
                            )
                            if alter_txt is not None and alter_txt.strip() != "":
                                semi = validate_bend_semitones(alter_txt.strip(), context=b_ctx)
                            else:
                                semi = 2.0
                            cand_bv = validate_bend_val(int(round(semi * 50.0)), context=b_ctx)
                            if cand_bv >= MIN_BEND_VAL and cand_bv >= bend_val:
                                bend_val = cand_bv
                                if "bend" not in techs:
                                    techs.append("bend")
                                if bend_el.find("release") is not None:
                                    bend_type = "bend_release"
                                elif bend_el.find("pre-bend") is not None:
                                    bend_type = "prebend"
                                else:
                                    bend_type = "bend"

                        for hp_tag in ("hammer-on", "pull-off"):
                            for hp_el in t_el.findall(hp_tag):
                                htype = hp_el.attrib.get("type", "start")
                                if htype == "start":
                                    hp_orig = True
                                    if "hopo_start" not in techs:
                                        techs.append("hopo_start")
                                elif htype == "stop":
                                    hp_dest = True
                                    if "hopo_end" not in techs:
                                        techs.append("hopo_end")

                        if t_el.find("tap") is not None:
                            is_tap = True
                            if "tap" not in techs:
                                techs.append("tap")

                    for n_el in notations_list:
                        sl = n_el.find("slide")
                        if sl is None:
                            sl = n_el.find("glissando")
                        if sl is not None and sl.attrib.get("type", "start") == "start":
                            if "slide" not in techs:
                                techs.append("slide")
                            slide_flag = 2
                        if n_el.find(".//wavy-line") is not None or n_el.find(".//vibrato") is not None:
                            if "vibrato" not in techs:
                                techs.append("vibrato")

                    nh = child.find("notehead")
                    is_dead = nh is not None and (nh.text or "").strip().lower() == "x"

                    tm = child.find("time-modification")
                    tuplet_n = 1
                    tuplet_normal: int | None = None
                    if tm is not None:
                        act_txt = (tm.findtext("actual-notes") or "").strip()
                        norm_txt = (tm.findtext("normal-notes") or "").strip()
                        if act_txt.isdigit() and int(act_txt) > 1:
                            tuplet_n = int(act_txt)
                            if norm_txt.isdigit() and int(norm_txt) > 0:
                                tuplet_normal = int(norm_txt)

                    q_len_bar = nominal_q_len
                    note_rec = {
                        "bar": bar_num,
                        "bar_q0": cum_q,
                        "bar_q_len": q_len_bar,
                        "staff": note_staff,
                        "tuning_snapshot": dict(cur_tuning),
                        "voice": voice_id,
                        "q0": note_q0,
                        "q1": note_q0 + dur_q,
                        "dur_q": dur_q,
                        "pos_in_bar": float((note_q0 - cum_q) / q_len_bar) if q_len_bar > 0 else 0.0,
                        "dur_bar": float(dur_q / q_len_bar) if q_len_bar > 0 else 0.0,
                        "explicit_str": str_num,
                        "explicit_fret": fret,
                        "string": str_num if str_num is not None else 0,
                        "fret": fret if fret is not None else 0,
                        "midi": midi,
                        "tied_start": tied_start,
                        "tied_stop": tied_stop,
                        "techs": techs,
                        "bend_val": bend_val,
                        "bend_type": bend_type,
                        "hp_orig": hp_orig,
                        "hp_dest": hp_dest,
                        "slide_flag": slide_flag,
                        "tap": is_tap,
                        "dead": is_dead,
                        "grace": is_grace,
                        "tuplet": tuplet_n,
                        "tuplet_normal": tuplet_normal,
                        "whammy": None,
                        "order": len(pending_notes),
                    }
                    pending_notes.append(note_rec)

                if not is_chord_tone and not is_grace:
                    last_note_q0 = cur_q
                    cur_q += dur_q
                    max_q_in_meas = max(max_q_in_meas, cur_q)

        actual_q_len = max_q_in_meas - cum_q
        # Support pickup / anacrusis measures (implicit="yes" or short opening measure) using exact Fraction comparison!
        if (is_implicit or m_idx == 0) and Fraction(0, 1) < actual_q_len < nominal_q_len:
            q_len_bar = actual_q_len
            for rn in pending_notes:
                if rn["bar"] == bar_num:
                    rn["bar_q_len"] = q_len_bar
                    rn["pos_in_bar"] = float((rn["q0"] - cum_q) / q_len_bar)
                    rn["dur_bar"] = float(rn["dur_q"] / q_len_bar)
        else:
            q_len_bar = nominal_q_len

        raw_bar_chords.sort(key=lambda x: x[0])
        chord_events: list[dict[str, Any]] = []
        for cq, csym in raw_bar_chords:
            cq_f = float(cq)
            if not chord_events:
                chord_events.append({"q": cq_f, "chord": csym})
            elif abs(cq_f - chord_events[-1]["q"]) < 1e-9:
                continue
            elif csym != chord_events[-1]["chord"]:
                chord_events.append({"q": cq_f, "chord": csym})
        chord_hint = chord_events[0]["chord"] if chord_events else ""

        raw_bars.append({
            "bar": bar_num,
            "time_sig": time_sig_str,
            "q0": cum_q,
            "q1": cum_q + q_len_bar,
            "chord_hint": chord_hint,
            "chord_events": chord_events,
        })
        cum_q += q_len_bar

    if skipped_extra_strings > 0:
        warnings.warn(
            f"Fretboard rendering currently supports 6-string guitars; skipped {skipped_extra_strings} note(s) outside strings 1-6.",
            UserWarning,
            stacklevel=2,
        )

    # Phase 2: Chronological tie resolution + simultaneous-onset joint string allocation
    # (prevents two simultaneous notes or multi-voice sustaining notes from colliding on the same string!)
    pending_notes.sort(key=lambda rn: (rn["q0"], rn["order"]))
    raw_notes: list[dict[str, Any]] = []
    open_ties_sf: dict[tuple[str, int, int], dict[str, Any]] = {}
    open_ties_midi: dict[tuple[str, int], dict[str, Any]] = {}
    prev_fret = 7

    onset_groups: list[tuple[Fraction, list[dict[str, Any]]]] = []
    for item in pending_notes:
        if onset_groups and onset_groups[-1][0] == item["q0"]:
            onset_groups[-1][1].append(item)
        else:
            onset_groups.append((item["q0"], [item]))

    for q0_ev, items_at_q0 in onset_groups:
        # 1) Extend tied continuations first so sustaining string occupancy is accurate at q0_ev
        non_tie_stops: list[dict[str, Any]] = []
        for item in items_at_q0:
            if item["tied_stop"]:
                v_id = item["voice"]
                exp_s = item["explicit_str"]
                exp_f = item["explicit_fret"]
                prev_tied = None
                if exp_s is not None and exp_f is not None:
                    prev_tied = open_ties_sf.get((v_id, exp_s, exp_f))
                if prev_tied is None:
                    prev_tied = open_ties_midi.get((v_id, item["midi"]))
                if prev_tied is None:
                    for prev in reversed(raw_notes):
                        if prev["voice"] == v_id and (
                            (exp_s is not None and exp_f is not None and prev["string"] == exp_s and prev["fret"] == exp_f)
                            or (exp_s is None and prev["midi"] == item["midi"])
                        ):
                            prev_tied = prev
                            break
                if prev_tied is not None:
                    prev_tied["q1"] = max(prev_tied["q1"], item["q1"])
                    prev_tied["dur_q"] = prev_tied["q1"] - prev_tied["q0"]
                    if prev_tied["bar_q_len"] > 0:
                        prev_tied["dur_bar"] = float(prev_tied["dur_q"] / prev_tied["bar_q_len"])
                    if not item["tied_start"]:
                        open_ties_sf.pop((v_id, prev_tied["string"], prev_tied["fret"]), None)
                        open_ties_midi.pop((v_id, prev_tied["midi"]), None)
                continue
            non_tie_stops.append(item)

        # 2) Identify strings currently ringing from earlier sustaining/tied voices across q0_ev
        sustaining_strs = {
            rn["string"]
            for rn in raw_notes
            if (not rn["grace"]) and rn["q0"] < q0_ev < rn["q1"]
        }

        # 3) Jointly allocate distinct strings for all simultaneous non-grace notes at q0_ev
        main_notes = [it for it in non_tie_stops if not it["grace"]]
        grace_notes = [it for it in non_tie_stops if it["grace"]]

        if main_notes:
            prev_fret = _solve_simultaneous_strings(
                main_notes,
                sustaining_strings=sustaining_strs,
                prev_fret=prev_fret,
                bar_num=main_notes[0]["bar"],
                q0=q0_ev,
                path=path,
            )
            for item in main_notes:
                raw_notes.append(item)
                if item["tied_start"]:
                    open_ties_sf[(item["voice"], item["string"], item["fret"])] = item
                    open_ties_midi[(item["voice"], item["midi"])] = item

        # 4) Resolve grace notes individually (pre-beat ornamentals idiomatically share a string with main notes)
        for item in grace_notes:
            tuning = item["tuning_snapshot"]
            exp_s = item["explicit_str"]
            exp_f = item["explicit_fret"]
            if exp_s is not None and exp_f is not None:
                item["string"], item["fret"] = exp_s, exp_f
            elif exp_s is not None:
                cand_f = item["midi"] - tuning.get(exp_s, DEFAULT_TUNING_BY_STR[exp_s])
                if 0 <= cand_f <= MAX_SUPPORTED_FRET:
                    item["string"], item["fret"] = exp_s, cand_f
                else:
                    item["string"], item["fret"] = _infer_string_fret(item["midi"], tuning, prev_fret=prev_fret)
            else:
                item["string"], item["fret"] = _infer_string_fret(item["midi"], tuning, prev_fret=prev_fret)
            raw_notes.append(item)

    # Stable chronological sort across <backup> multi-voice measures and <direction><offset sound="yes">
    raw_notes.sort(key=lambda rn: (rn["q0"], rn["string"]))
    tempo_events.sort(key=lambda ev: ev[0])

    display_bpm = float(tempo_events[0][1]) if tempo_events else 120.0
    tempo_map = TempoMap(
        sync_points=[],
        tempo_events=tempo_events or [(0.0, display_bpm)],
        default_bpm=display_bpm,
        audio_offset=audio_offset,
        trim_start=trim_start,
        ritardando=ritardando,
    )

    if key_override:
        key_label = key_override.strip()
        use_flats = prefer_flats_for_key(key_label)
    elif key_from_score:
        key_label = key_from_score
        use_flats = prefer_flats_for_key(key_label)
    else:
        key_label, use_flats = detect_key_from_notes(raw_notes)

    diatonic_pcs = scale_pcs_for_key(key_label)

    # Bind exported tuning timeline strictly to active staff(s), rejecting physically impossible
    # simultaneous multi-staff conflicting tunings on a single 6-string fretboard.
    active_staffs = sorted({rn["staff"] for rn in raw_notes})
    raw_tuning_events: list[tuple[Fraction, dict[int, int]]] = []

    if len(active_staffs) == 1:
        active_s = active_staffs[0]
        if active_s in staff_tuning_events:
            raw_tuning_events = list(staff_tuning_events[active_s])
        elif len(explicit_tuning_staffs) == 1:
            sole_s = next(iter(explicit_tuning_staffs))
            raw_tuning_events = list(staff_tuning_events.get(sole_s, []))
    elif len(active_staffs) > 1:
        # Check for simultaneous overlapping notes across distinct staffs with conflicting effective tunings
        for i in range(len(raw_notes)):
            na = raw_notes[i]
            for j in range(i + 1, len(raw_notes)):
                nb = raw_notes[j]
                if nb["q0"] >= na["q1"] and nb["q0"] > na["q0"]:
                    break
                if na["staff"] != nb["staff"] and na["tuning_snapshot"] != nb["tuning_snapshot"]:
                    if (na["q0"] < nb["q1"] and nb["q0"] < na["q1"]) or (na["q0"] == nb["q0"]):
                        conflict_bar = min(na["bar"], nb["bar"])
                        name_a = infer_tuning_name(na["tuning_snapshot"])
                        name_b = infer_tuning_name(nb["tuning_snapshot"])
                        raise ValueError(
                            f"{path.name} bar {conflict_bar}: simultaneous active notes on staff {na['staff']} "
                            f"({name_a}) and staff {nb['staff']} ({name_b}) have conflicting tunings that cannot "
                            "be represented simultaneously on a single 6-string fretboard."
                        )
        # No simultaneous conflict: synthesize exact chronological timeline from active notes
        first_t = (
            dict(raw_notes[0]["tuning_snapshot"])
            if raw_notes[0]["q0"] == Fraction(0, 1)
            else dict(DEFAULT_TUNING_BY_STR)
        )
        raw_tuning_events = [(Fraction(0, 1), first_t)]
        for rn in raw_notes:
            snap = dict(rn["tuning_snapshot"])
            if raw_tuning_events[-1][1] != snap:
                if raw_tuning_events[-1][0] == rn["q0"]:
                    raw_tuning_events[-1] = (rn["q0"], snap)
                else:
                    raw_tuning_events.append((rn["q0"], snap))
    else:
        if "1" in staff_tuning_events:
            raw_tuning_events = list(staff_tuning_events["1"])
        elif staff_tuning_events:
            first_key = sorted(staff_tuning_events.keys())[0]
            raw_tuning_events = list(staff_tuning_events[first_key])

    if not raw_tuning_events:
        raw_tuning_events = [(Fraction(0, 1), dict(DEFAULT_TUNING_BY_STR))]
    else:
        raw_tuning_events.sort(key=lambda x: x[0])
        if raw_tuning_events[0][0] > Fraction(0, 1):
            raw_tuning_events.insert(0, (Fraction(0, 1), dict(DEFAULT_TUNING_BY_STR)))
    init_tuning = dict(raw_tuning_events[0][1])

    tuning_events = [
        {
            "q": float(tq),
            "t": float(tempo_map.q_to_clip_t(float(tq))),
            "tuning_by_str": dict(tmap),
            "tuning_name": infer_tuning_name(tmap),
            "tuning_strings": tuning_string_labels(tmap, use_flats=use_flats),
        }
        for tq, tmap in raw_tuning_events
    ]

    bar_records = [
        BarEvent(
            bar=b["bar"],
            time_sig=b["time_sig"],
            q0=float(b["q0"]),
            q1=float(b["q1"]),
            t0=float(tempo_map.q_to_clip_t(float(b["q0"]))),
            t1=float(tempo_map.q_to_clip_t(float(b["q1"]))),
            chord_hint=b["chord_hint"],
            chord_events=b["chord_events"],
        )
        for b in raw_bars
    ]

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

        q0_f = float(rn["q0"])
        q1_f = float(rn["q1"])
        notes.append(
            NoteEvent(
                idx=idx,
                bar=rn["bar"],
                q0=q0_f,
                q1=q1_f,
                t0=float(tempo_map.q_to_clip_t(q0_f)),
                t1=float(tempo_map.q_to_clip_t(q1_f)),
                dur_q=float(rn["dur_q"]),
                pos_in_bar=float(rn["pos_in_bar"]),
                dur_bar=float(rn["dur_bar"]),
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
        tuning_name=infer_tuning_name(init_tuning),
        tuning_strings=tuning_string_labels(init_tuning, use_flats=use_flats),
        tuning_by_str=init_tuning,
        tuning_events=tuning_events,
        clip_duration=max(0.05, float(clip_duration)),
        bars=bar_records,
        notes=notes,
        use_flats=use_flats,
        tempo_events=tempo_events,
        tempo_map=tempo_map,
    )
