"""General music theory engine: chord symbol parser, intervals, key inference, and 6-string tunings."""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass

PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

_BASE_LETTER_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_ACC_PATTERN = r"(?:##|bb|♯♯|♭♭|𝄪|𝄫|[#b♯♭x])"
_NOTE_NAME_RE = re.compile(rf"^\s*([A-Ga-g])({_ACC_PATTERN})?\s*$")


def _normalize_accidental(acc: str | None) -> tuple[str, int]:
    """Parse single or double accidentals (#, ##, b, bb, ♯, ♯♯, ♭, ♭♭, x, 𝄪, 𝄫) into (canonical_str, semitone_delta)."""
    if not acc:
        return "", 0
    delta = 0
    for ch in acc:
        if ch in ("#", "♯"):
            delta += 1
        elif ch in ("b", "♭"):
            delta -= 1
        elif ch in ("x", "𝄪"):
            delta += 2
        elif ch == "𝄫":
            delta -= 2
    canon = ("#" * delta) if delta > 0 else (("b" * (-delta)) if delta < 0 else "")
    return canon, delta


def note_name_to_pc(note: str) -> int | None:
    """Resolve any natural, single-, or double-accidental note name (e.g. F##, Fx, F𝄪, Dbb, D𝄫, Cbb) to pitch class 0..11."""
    m = _NOTE_NAME_RE.match(note or "")
    if not m:
        return None
    base = _BASE_LETTER_PC.get(m.group(1).upper())
    if base is None:
        return None
    _, delta = _normalize_accidental(m.group(2))
    return (base + delta) % 12


NOTE_TO_PC: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}
# Populate all double-sharp (##, x) and double-flat (bb) note spellings for direct dict lookups too
for _ltr, _bpc in _BASE_LETTER_PC.items():
    NOTE_TO_PC[f"{_ltr}##"] = (_bpc + 2) % 12
    NOTE_TO_PC[f"{_ltr}x"] = (_bpc + 2) % 12
    NOTE_TO_PC[f"{_ltr}bb"] = (_bpc - 2) % 12

# Standard 6-string guitar tuning: string 1 = high E (E4=64) .. string 6 = low E (E2=40)
DEFAULT_TUNING_BY_STR: dict[int, int] = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
DEFAULT_MAX_FRET: int = 24
MAX_SUPPORTED_FRET: int = 30

KNOWN_TUNINGS: dict[tuple[int, ...], str] = {
    (40, 45, 50, 55, 59, 64): "E Standard",
    (38, 45, 50, 55, 59, 64): "Drop D",
    (39, 44, 49, 54, 58, 63): "Eb Standard",
    (37, 44, 49, 54, 58, 63): "Drop Db",
    (38, 43, 48, 53, 57, 62): "D Standard",
    (36, 43, 48, 53, 57, 62): "Drop C",
    (38, 45, 50, 55, 57, 62): "DADGAD",
    (38, 43, 50, 55, 59, 62): "Open G",
    (38, 45, 50, 54, 57, 62): "Open D",
    (40, 47, 52, 56, 59, 64): "Open E",
}

FLAT_KEYS = {
    "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb",
    "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm",
}

INT_MAJ_R = {0: "R", 1: "b9", 2: "9", 3: "b3", 4: "3", 5: "11", 6: "#11", 7: "5", 8: "b13", 9: "13", 10: "b7", 11: "7"}
INT_MIN_R = {0: "R", 1: "b2", 2: "9", 3: "b3", 4: "3", 5: "11", 6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "M7"}
INT_DOM_R = {0: "R", 1: "b9", 2: "9", 3: "#9", 4: "3", 5: "11", 6: "#11", 7: "5", 8: "b13", 9: "13", 10: "b7", 11: "M7"}

INT_MAJ_1 = {0: "1", 1: "b9", 2: "9", 3: "b3", 4: "3", 5: "11", 6: "#11", 7: "5", 8: "b13", 9: "13", 10: "b7", 11: "7"}
INT_MIN_1 = {0: "1", 1: "b2", 2: "9", 3: "b3", 4: "3", 5: "11", 6: "b5", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"}
INT_DOM_1 = {0: "1", 1: "b9", 2: "9", 3: "#9", 4: "3", 5: "11", 6: "#11", 7: "5", 8: "b13", 9: "13", 10: "b7", 11: "7"}

_CHORD_ROOT_RE = re.compile(rf"^\s*([A-Ga-g])({_ACC_PATTERN})?(.*)$")
_SLASH_BASS_RE = re.compile(rf"^(.*)/([A-Ga-g](?:{_ACC_PATTERN})?)$")


@dataclass
class ParsedChord:
    """Structured harmonic interpretation of any standard chord symbol."""

    symbol: str
    root: str
    root_pc: int
    mode: str  # "maj" | "min" | "dom"
    bass: str | None
    bass_pc: int | None
    tones: dict[int, str]  # pitch_class -> interval label (R-based)


def prefer_flats_for_key(key_label: str) -> bool:
    clean = (
        (key_label or "")
        .strip()
        .replace("𝄫", "bb")
        .replace("𝄪", "##")
        .replace("♭", "b")
        .replace("♯", "#")
    )
    if not clean:
        return False
    if clean in FLAT_KEYS:
        return True
    return "b" in clean


def strip_octave(pitch_name: str) -> str:
    return re.sub(r"-?\d+$", "", pitch_name.strip())


def midi_to_pitch_name(midi: int, use_flats: bool = False) -> str:
    names = PC_FLAT if use_flats else PC_SHARP
    return f"{names[midi % 12]}{midi // 12 - 1}"


def pc_name(pc: int, use_flats: bool = False) -> str:
    names = PC_FLAT if use_flats else PC_SHARP
    return names[pc % 12]


def infer_tuning_name(tuning_by_str: dict[int, int]) -> str:
    key = tuple(tuning_by_str.get(s, DEFAULT_TUNING_BY_STR[s]) for s in (6, 5, 4, 3, 2, 1))
    return KNOWN_TUNINGS.get(key, "Custom Tuning")


def tuning_string_labels(tuning_by_str: dict[int, int], use_flats: bool = False) -> list[str]:
    """Return 6 string labels from String 1 (high) down to String 6 (low)."""
    names = PC_FLAT if use_flats else PC_SHARP
    return [names[tuning_by_str.get(s, DEFAULT_TUNING_BY_STR[s]) % 12] for s in range(1, 7)]


def is_no_chord(symbol: str | None) -> bool:
    """Return True for explicit No-Chord symbols (`N.C.`, `NC`, `none`, `no chord`)."""
    s = (symbol or "").strip().lower().replace(" ", "")
    return s in ("n.c.", "nc", "n.c", "nochord", "no-chord", "none")


def interval_for(
    pitch_name: str,
    root: str,
    mode: str,
    use_1: bool = False,
    *,
    chord_symbol: str | None = None,
) -> str:
    """
    Compute the chord-relative degree label for `pitch_name`.
    When `chord_symbol` is provided, `parse_chord_symbol(chord_symbol).tones` acts as the single
    source of truth so cards and fretboard always display identical labels for altered/added tones
    (e.g. `b5` on `B(b5)`, `#5` on `C(#5)`, `b9`/`#9`/`b13`, `2`/`4`/`6` on `add2/add4/add6`),
    falling back to the generic chromatic interval table only for non-chord tones.
    """
    if chord_symbol is not None and chord_symbol.strip():
        parsed = _parse_chord_symbol_cached(chord_symbol)
        if parsed.mode == "nc":
            return ""
        pc = note_name_to_pc(strip_octave(pitch_name))
        pc = 0 if pc is None else pc
        if pc in parsed.tones:
            lbl = parsed.tones[pc]
            return "1" if (use_1 and lbl == "R") else lbl
        root = parsed.root
        mode = parsed.mode

    if not root or mode == "nc" or is_no_chord(root):
        return ""
    pc_val = note_name_to_pc(strip_octave(pitch_name))
    rpc_val = note_name_to_pc(root)
    pc = 0 if pc_val is None else pc_val
    rpc = 0 if rpc_val is None else rpc_val
    diff = (pc - rpc) % 12
    if use_1:
        tbl = INT_DOM_1 if mode == "dom" else (INT_MAJ_1 if mode == "maj" else INT_MIN_1)
    else:
        tbl = INT_DOM_R if mode == "dom" else (INT_MAJ_R if mode == "maj" else INT_MIN_R)
    return tbl[diff]


_DEGREE_MAJOR_SEMI: dict[int, int] = {
    1: 0,
    2: 2,
    3: 4,
    4: 5,
    5: 7,
    6: 9,
    7: 11,
    9: 2,
    11: 5,
    13: 9,
}

_MOD_TOKEN_RE = re.compile(
    r"(?:"
    r"(?P<add>add(?P<add_acc>[#b+-]*)(?P<add_deg>\d+))"
    r"|(?P<sub_op>(?:no|omit)(?P<sub_acc>[#b+-]*)(?P<sub_deg>\d+))"
    r"|(?P<sus>sus(?P<sus_deg>[24])?)"
    r"|(?P<alt_kw>alt\b)"
    r"|(?P<maj_ext>(?:maj|ma)(?P<maj_deg>13|11|9|7))"
    r"|(?P<six_nine>6/9)"
    r"|(?P<alter>(?P<alt_acc>[#b+-]+)(?P<alt_deg>13|11|9|7|6|5|4|3|2))"
    r"|(?P<bare_ext>13|11|9|7|6)"
    r")",
    re.IGNORECASE,
)


def _accidental_to_semitones(acc: str) -> int:
    total = 0
    for ch in acc:
        if ch in ("#", "+"):
            total += 1
        elif ch in ("b", "-"):
            total -= 1
    return total


def _degree_label(deg: int, alter: int) -> str:
    if deg == 1 and alter == 0:
        return "R"
    if alter > 0:
        return ("#" * alter) + str(deg)
    if alter < 0:
        return ("b" * (-alter)) + str(deg)
    return str(deg)


def _apply_extension_degree(slots: dict[int, dict[int, str]], ext: int, *, is_maj_7: bool, is_minor: bool) -> None:
    """Populate standard tertian extension degree slots (6, 7, 9, 11, 13)."""
    if ext == 6:
        slots[6] = {9: "6"}
        return
    if ext in (7, 9, 11, 13):
        if is_maj_7:
            slots[7] = {11: "M7" if is_minor else "7"}
        else:
            slots[7] = {10: "b7"}
    if ext in (9, 11, 13):
        slots[9] = {2: "9"}
    if ext == 11:
        slots[11] = {5: "11"}
    elif ext == 13:
        slots[13] = {9: "13"}


def parse_chord_symbol(symbol: str) -> ParsedChord:
    """
    Parse any standard chord symbol into root, mode, optional slash bass, and pitch-class tone map
    using an explicit scale-degree slot model (`slots: dict[degree, dict[semi, label]]`).
    Base qualities (power/5, sus2, sus4, minor, major, dim, aug, maj7/m7/dom/ext) initialize only
    their true degree slots; subsequent `add`, `alter`, and `subtract`/`no`/`omit` modifiers operate
    strictly on their target degree slot without cross-degree collisions (e.g. `C5add9` never invents
    a major 3rd, and `Cm9no9`/`Dm11no9` never deletes the minor 3rd).
    """
    if is_no_chord(symbol):
        return ParsedChord(symbol="N.C.", root="", root_pc=-1, mode="nc", bass=None, bass_pc=None, tones={})
    raw = (symbol or "C").strip()
    norm = (
        raw.replace("𝄪", "##")
        .replace("𝄫", "bb")
        .replace("♯", "#")
        .replace("♭", "b")
        .replace("Δ", "maj")
        .replace("°", "dim")
        .replace("ø", "m7b5")
    )

    # Separate slash bass if present (avoid splitting "6/9")
    bass: str | None = None
    bass_pc: int | None = None
    main_part = norm
    slash_match = _SLASH_BASS_RE.match(norm)
    if slash_match:
        main_part = slash_match.group(1)
        b_raw = slash_match.group(2)
        b_acc_canon, _ = _normalize_accidental(b_raw[1:])
        bass = b_raw[0].upper() + b_acc_canon
        bass_pc = note_name_to_pc(bass)

    m = _CHORD_ROOT_RE.match(main_part)
    if not m:
        return ParsedChord(symbol=raw, root="C", root_pc=0, mode="maj", bass=None, bass_pc=None, tones={0: "R", 4: "3", 7: "5"})

    r_acc_canon, _ = _normalize_accidental(m.group(2))
    root = m.group(1).upper() + r_acc_canon
    root_pc_val = note_name_to_pc(root)
    root_pc = 0 if root_pc_val is None else root_pc_val
    qual = m.group(3).strip()

    # Special common slash-dominant voicing: e.g. C/D (major triad over bass a whole step above = D11sus / IV/V)
    if bass is not None and bass_pc is not None and qual == "" and (root_pc - bass_pc) % 12 == 10:
        tones_slash = {
            bass_pc: "R",
            (bass_pc + 5) % 12: "11",
            (bass_pc + 10) % 12: "b7",
            (bass_pc + 2) % 12: "9",
        }
        return ParsedChord(symbol=raw, root=bass, root_pc=bass_pc, mode="dom", bass=bass, bass_pc=bass_pc, tones=tones_slash)

    # Normalize case-sensitive uppercase 'M' major-7th markers (e.g. CM7, CmM7, CM9) before lowercasing
    q_norm = re.sub(r"M(13|11|9|7)", r"maj\1", qual)
    q_low = q_norm.lower().strip()

    # Step 1: Parse base chord structure into explicit scale-degree slots
    slots: dict[int, dict[int, str]] = {1: {0: "R"}}
    is_minor = False
    is_maj_7 = False
    is_dim = False
    rest = q_low

    m_pedal = re.match(r"^(?:\(\s*pedal\s*\)|pedal(?=$|[^a-z]))", rest)
    m_other = re.match(r"^(?:\(\s*other\s*\)|other(?=$|[^a-z]))", rest)
    m_italian = re.match(r"^(?:it\+6|\(\s*italian\s*\)|italian(?=$|[^a-z]))", rest)
    m_french = re.match(r"^(?:fr\+6|\(\s*french\s*\)|french(?=$|[^a-z]))", rest)
    m_german = re.match(r"^(?:ger\+6|\(\s*german\s*\)|german(?=$|[^a-z]))", rest)
    m_tristan = re.match(r"^(?:\(\s*tristan\s*\)|tristan(?=$|[^a-z]))", rest)
    m_neapolitan = re.match(r"^(?:n6|\(\s*neapolitan\s*\)|neapolitan(?=$|[^a-z]))", rest)
    m_pow = re.match(r"^(?:5|power|pow)(?=$|[^0-9/])", rest)
    m_mmaj = re.match(r"^(?:min|m|-)(?:maj)(13|11|9|7)?", rest)
    m_dim = re.match(r"^dim(7)?", rest)
    m_aug = re.match(r"^(?:aug|\+(?!5))(maj7|7)?", rest)
    m_maj_ext = re.match(r"^(?:maj|ma)(13|11|9|7)", rest)
    m_maj_tri = re.match(r"^maj(?:or)?(?=$|[^0-9])", rest)
    m_min = re.match(r"^(?:min|m|-)(?!aj|a(?:13|11|9|7|$))", rest)

    if m_pedal:
        # W3C MusicXML 4.0 <kind>pedal</kind>: sustained bass/pedal tone — ONLY root {0: "R"}
        # unless explicit <degree> additions/alterations are attached!
        rest = rest[m_pedal.end() :]
    elif m_other:
        # W3C MusicXML 4.0 <kind>other</kind>: root-only {0: "R"} plus any explicit <degree> tones
        rest = rest[m_other.end() :]
    elif m_italian:
        # W3C MusicXML 4.0 <kind>italian</kind> (It+6): major 3rd + augmented 6th (3 tones, no 5th)
        slots[3] = {4: "3"}
        slots[6] = {10: "#6"}
        rest = rest[m_italian.end() :]
    elif m_french:
        # W3C MusicXML 4.0 <kind>french</kind> (Fr+6): major 3rd + augmented 4th + augmented 6th
        slots[3] = {4: "3"}
        slots[4] = {6: "#4"}
        slots[6] = {10: "#6"}
        rest = rest[m_french.end() :]
    elif m_german:
        # W3C MusicXML 4.0 <kind>german</kind> (Ger+6): major 3rd + perfect 5th + augmented 6th
        slots[3] = {4: "3"}
        slots[5] = {7: "5"}
        slots[6] = {10: "#6"}
        rest = rest[m_german.end() :]
    elif m_tristan:
        # W3C MusicXML 4.0 <kind>Tristan</kind>: augmented 4th + augmented 6th + augmented 9th
        slots[4] = {6: "#4"}
        slots[6] = {10: "#6"}
        slots[9] = {3: "#9"}
        rest = rest[m_tristan.end() :]
    elif m_neapolitan:
        # W3C MusicXML 4.0 <kind>neapolitan</kind> (N6): major triad relative to <root> (never C6!)
        slots[3] = {4: "3"}
        slots[5] = {7: "5"}
        rest = rest[m_neapolitan.end() :]
    elif m_pow:
        # Power chord: explicitly NO 3rd degree slot!
        slots[5] = {7: "5"}
        rest = rest[m_pow.end() :]
    elif m_mmaj:
        is_minor = True
        is_maj_7 = True
        slots[3] = {3: "b3"}
        slots[5] = {7: "5"}
        ext = int(m_mmaj.group(1) or "7")
        _apply_extension_degree(slots, ext, is_maj_7=True, is_minor=True)
        rest = rest[m_mmaj.end() :]
    elif m_dim:
        is_dim = True
        is_minor = True
        slots[3] = {3: "b3"}
        slots[5] = {6: "b5"}
        if m_dim.group(1) == "7":
            slots[7] = {9: "bb7"}
        rest = rest[m_dim.end() :]
    elif m_aug:
        slots[3] = {4: "3"}
        slots[5] = {8: "#5"}
        ext_tok = m_aug.group(1)
        if ext_tok == "maj7":
            is_maj_7 = True
            slots[7] = {11: "7"}
        elif ext_tok == "7":
            slots[7] = {10: "b7"}
        rest = rest[m_aug.end() :]
    elif m_maj_ext:
        is_maj_7 = True
        slots[3] = {4: "3"}
        slots[5] = {7: "5"}
        _apply_extension_degree(slots, int(m_maj_ext.group(1)), is_maj_7=True, is_minor=False)
        rest = rest[m_maj_ext.end() :]
    elif m_min:
        is_minor = True
        slots[3] = {3: "b3"}
        slots[5] = {7: "5"}
        rest = rest[m_min.end() :]
    else:
        slots[3] = {4: "3"}
        slots[5] = {7: "5"}
        if m_maj_tri:
            rest = rest[m_maj_tri.end() :]

    # Handle legacy m7+ (minor-major 7) syntax
    if is_minor and rest.startswith("7+"):
        is_maj_7 = True
        slots[7] = {11: "M7"}
        rest = rest[2:]

    # Step 2: Parse all remaining extension & degree-modification tokens strictly in order
    altered_degs: set[int] = set()
    for tok_m in _MOD_TOKEN_RE.finditer(rest):
        if tok_m.group("add"):
            deg = int(tok_m.group("add_deg"))
            if deg in _DEGREE_MAJOR_SEMI:
                alt = _accidental_to_semitones(tok_m.group("add_acc") or "")
                semi = (_DEGREE_MAJOR_SEMI[deg] + alt) % 12
                slots.setdefault(deg, {})[semi] = _degree_label(deg, alt)
        elif tok_m.group("sub_op"):
            deg = int(tok_m.group("sub_deg"))
            acc_s = tok_m.group("sub_acc") or ""
            if acc_s and deg in _DEGREE_MAJOR_SEMI:
                alt = _accidental_to_semitones(acc_s)
                semi = (_DEGREE_MAJOR_SEMI[deg] + alt) % 12
                if deg in slots:
                    slots[deg].pop(semi, None)
                    if not slots[deg]:
                        slots.pop(deg, None)
            else:
                # Removes ONLY this scale degree slot — never touches degree 3 (b3)!
                slots.pop(deg, None)
        elif tok_m.group("sus"):
            s_deg = tok_m.group("sus_deg") or "4"
            slots.pop(3, None)
            if s_deg == "2":
                slots[2] = {2: "2"}
            else:
                slots[4] = {5: "4"}
        elif tok_m.group("alt_kw"):
            slots.pop(5, None)
            slots[7] = {10: "b7"}
            slots[9] = {1: "b9", 3: "#9"}
            slots[11] = {6: "#11"}
            slots[13] = {8: "b13"}
        elif tok_m.group("maj_ext"):
            is_maj_7 = True
            _apply_extension_degree(slots, int(tok_m.group("maj_deg")), is_maj_7=True, is_minor=is_minor)
        elif tok_m.group("six_nine"):
            slots[6] = {9: "6"}
            slots[9] = {2: "9"}
        elif tok_m.group("alter"):
            deg = int(tok_m.group("alt_deg"))
            alt = _accidental_to_semitones(tok_m.group("alt_acc") or "")
            if deg in _DEGREE_MAJOR_SEMI:
                # Treat b6 as b13 when a 7th is already present, else b6
                target_deg = 13 if (deg == 6 and alt < 0 and 7 in slots) else deg
                semi = (_DEGREE_MAJOR_SEMI[target_deg] + alt) % 12
                lbl = _degree_label(target_deg, alt)
                if target_deg not in altered_degs:
                    slots[target_deg] = {semi: lbl}
                    altered_degs.add(target_deg)
                else:
                    # Preserve simultaneous alterations on the same degree (e.g. C7(b9,#9))
                    slots[target_deg][semi] = lbl
        elif tok_m.group("bare_ext"):
            ext = int(tok_m.group("bare_ext"))
            if is_dim and ext == 7:
                slots[7] = {9: "bb7"}
            else:
                _apply_extension_degree(slots, ext, is_maj_7=is_maj_7, is_minor=is_minor)

    # Step 3: Flatten explicit degree slots into semitone map (core chord tones first)
    rel: dict[int, str] = {}
    for deg_key in (1, 3, 2, 4, 5, 6, 7, 9, 11, 13):
        for semi, lbl in slots.get(deg_key, {}).items():
            if semi not in rel:
                rel[semi] = lbl

    # Step 4: Mode classification for interval table
    if is_minor:
        mode = "min"
    elif 7 in slots and 10 in slots[7] and not is_maj_7:
        mode = "dom"
    else:
        mode = "maj"

    tones = {(root_pc + iv) % 12: lbl for iv, lbl in rel.items()}
    return ParsedChord(
        symbol=raw,
        root=root,
        root_pc=root_pc,
        mode=mode,
        bass=bass,
        bass_pc=bass_pc,
        tones=tones,
    )


@functools.lru_cache(maxsize=512)
def _parse_chord_symbol_cached(symbol: str) -> ParsedChord:
    return parse_chord_symbol(symbol)


def get_chord_tones(chord_symbol: str, use_1: bool = False) -> dict[int, str]:
    parsed = parse_chord_symbol(chord_symbol)
    if not use_1:
        return dict(parsed.tones)
    return {pc: ("1" if lbl == "R" else lbl) for pc, lbl in parsed.tones.items()}


def get_position_chord_tones(
    backing_chord: str,
    tuning_by_str: dict[int, int],
    f_lo: int,
    f_hi: int,
    use_1: bool = False,
    use_flats: bool = False,
    *,
    max_fret: int = MAX_SUPPORTED_FRET,
) -> list[tuple[int, int, str, str]]:
    """Return visible chord tones [(string, fret, degree_label, pitch_pc_name), ...] within [f_lo, f_hi]."""
    ct_map = get_chord_tones(backing_chord, use_1=use_1)
    if not ct_map:
        return []
    lo = max(1, int(f_lo))
    hi = min(int(max_fret), int(f_hi))
    names = PC_FLAT if use_flats else PC_SHARP
    out: list[tuple[int, int, str, str]] = []
    for s in range(1, 7):
        open_midi = tuning_by_str.get(s, DEFAULT_TUNING_BY_STR[s])
        for f in range(lo, hi + 1):
            pc = (open_midi + f) % 12
            if pc in ct_map:
                out.append((s, f, ct_map[pc], names[pc]))
    return out


def scale_pcs_for_key(key_label: str) -> set[int]:
    """Return the 7 diatonic pitch classes for a major or natural minor key label (including double accidentals)."""
    clean = (
        (key_label or "C")
        .strip()
        .replace("𝄪", "##")
        .replace("𝄫", "bb")
        .replace("♯", "#")
        .replace("♭", "b")
    )
    is_min = clean.lower().endswith("m") and not clean.lower().endswith("maj")
    root_s = clean[:-1] if is_min else clean
    rpc = note_name_to_pc(root_s)
    root_pc = 0 if rpc is None else rpc
    intervals = (0, 2, 3, 5, 7, 8, 10) if is_min else (0, 2, 4, 5, 7, 9, 11)
    return {(root_pc + iv) % 12 for iv in intervals}


def detect_key_from_notes(notes: list[dict]) -> tuple[str, bool]:
    """
    Lightweight Krumhansl-style key estimator from note pitch-class durations.
    Used only when neither tab metadata nor analysis.json specifies a key.
    """
    if not notes:
        return "C", False

    weights = [0.0] * 12
    for n in notes:
        if n.get("dead"):
            continue
        dur = max(0.05, float(n.get("dur_q", 0.25)))
        weights[int(n["midi"]) % 12] += dur

    # Emphasize final sustained note slightly as tonic clue
    last_live = next((n for n in reversed(notes) if not n.get("dead")), None)
    if last_live is not None:
        weights[int(last_live["midi"]) % 12] += 1.5

    maj_profile = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    min_profile = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

    best_score = -1e9
    best_key = "C"
    # Preferred canonical spellings for the 12 roots
    maj_names = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    min_names = ["Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "G#m", "Am", "Bbm", "Bm"]

    for pc in range(12):
        s_maj = sum(weights[(pc + i) % 12] * maj_profile[i] for i in range(12))
        if s_maj > best_score:
            best_score = s_maj
            best_key = maj_names[pc]
        s_min = sum(weights[(pc + i) % 12] * min_profile[i] for i in range(12))
        if s_min > best_score:
            best_score = s_min
            best_key = min_names[pc]

    return best_key, prefer_flats_for_key(best_key)


_MAJOR_KEY_ROMAN = {
    0: "I",
    1: "bII",
    2: "II",
    3: "bIII",
    4: "III",
    5: "IV",
    6: "#IV",
    7: "V",
    8: "bVI",
    9: "VI",
    10: "bVII",
    11: "VII",
}

_MINOR_KEY_ROMAN = {
    0: "I",
    1: "bII",
    2: "II",
    3: "III",
    4: "#III",
    5: "IV",
    6: "#IV",
    7: "V",
    8: "VI",
    9: "#VI",
    10: "VII",
    11: "#VII",
}


def roman_numeral_for_chord(chord_symbol: str, key_label: str) -> str:
    """
    Infer canonical Roman numeral function (e.g. `I`, `ii`, `iii`, `IV`, `V7`, `vi`, `vii°`,
    and lowercase `i` for minor tonics) from a chord symbol and key signature.
    """
    if is_no_chord(chord_symbol):
        return "N.C."
    parsed = parse_chord_symbol(chord_symbol)
    if parsed.mode == "nc" or not parsed.root:
        return "N.C."

    clean_key = (
        (key_label or "C")
        .strip()
        .replace("𝄫", "bb")
        .replace("𝄪", "##")
        .replace("♭", "b")
        .replace("♯", "#")
    )
    key_is_minor = clean_key.lower().endswith("m") and not clean_key.lower().endswith("maj")
    key_root_s = clean_key[:-1] if key_is_minor else clean_key
    key_pc_val = note_name_to_pc(key_root_s)
    key_pc = 0 if key_pc_val is None else key_pc_val

    diff = (parsed.root_pc - key_pc) % 12
    tbl = _MINOR_KEY_ROMAN if key_is_minor else _MAJOR_KEY_ROMAN
    base = tbl[diff]

    sym_low = parsed.symbol.lower()
    is_dim = ("dim" in sym_low) or ("°" in parsed.symbol)
    is_half_dim = ("m7b5" in sym_low) or ("ø" in parsed.symbol)
    is_aug = ("aug" in sym_low) or ("+" in parsed.symbol and "add" not in sym_low)

    if is_half_dim:
        return base.lower() + "ø7"
    if is_dim:
        return base.lower() + "°"
    if parsed.mode == "min":
        return base.lower()
    if parsed.mode == "dom":
        return base + "7"
    if is_aug:
        return base + "+"
    return base


# =============================================================================
# Unified Bend Engine (Single Source of Truth: 0.25–3.0 Steps / 0.5–6 Semitones)
# =============================================================================

MIN_BEND_VAL: int = 25          # 0.25 whole step = 0.5 semitone (quarter-tone micro-bend)
MAX_BEND_SEMITONES: int = 6     # 3.0 whole steps (physical string-bend ceiling)
MAX_BEND_VAL: int = 300         # GP8 units: 50 per semitone -> 300 = 6 semitones / 3 whole steps

_BEND_TAB_LABELS: dict[float, str] = {
    0.25: "¼",
    0.5: "½",
    0.75: "¾",
    1.0: "full",
    1.25: "1¼",
    1.5: "1½",
    1.75: "1¾",
    2.0: "2",
    2.25: "2¼",
    2.5: "2½",
    2.75: "2¾",
    3.0: "3",
}

_BEND_CARD_LABELS_EN: dict[float, str] = {
    0.25: "1/4-Step Bend",
    0.5: "Half Bend",
    0.75: "3/4-Step Bend",
    1.0: "Full Bend",
    1.25: "1.25-Step Bend",
    1.5: "1.5-Step Bend",
    1.75: "1.75-Step Bend",
    2.0: "2-Step Bend",
    2.25: "2.25-Step Bend",
    2.5: "2.5-Step Bend",
    2.75: "2.75-Step Bend",
    3.0: "3-Step Bend",
}

_BEND_CARD_LABELS_ZH: dict[float, str] = {
    0.25: "1/4音推弦",
    0.5: "半推落点",
    0.75: "3/4音推弦",
    1.0: "全推落点",
    1.25: "1.25音推弦",
    1.5: "1.5音巨推",
    1.75: "1.75音巨推",
    2.0: "2音巨推",
    2.25: "2.25音巨推",
    2.5: "2.5音巨推",
    2.75: "2.75音巨推",
    3.0: "3音巨推",
}


def validate_bend_semitones(semi: float, *, context: str = "") -> float:
    """Validate bend amount in semitones against physical guitar limits [0, 6] (0..3 whole steps)."""
    prefix = f"{context}: " if context else ""
    try:
        val = float(semi)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{prefix}invalid non-numeric bend semitones {semi!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{prefix}non-finite bend semitones {semi!r}.")
    if val < 0.0 or val > float(MAX_BEND_SEMITONES) + 1e-9:
        raise ValueError(
            f"{prefix}out-of-range bend amount {val:g} semitones "
            f"(supported physical range is 0..{MAX_BEND_SEMITONES} semitones / 0..3 whole steps)."
        )
    return val


def validate_bend_val(bend_val: int | float, *, context: str = "") -> int:
    """Validate bend value in GP8 units (50/semitone, 100/whole step) against [0, 300] (0..6 semitones)."""
    prefix = f"{context}: " if context else ""
    try:
        val_f = float(bend_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{prefix}invalid non-numeric bend_val {bend_val!r}.") from exc
    if not math.isfinite(val_f):
        raise ValueError(f"{prefix}non-finite bend_val {bend_val!r}.")
    if val_f < 0.0 or val_f > float(MAX_BEND_VAL) + 1e-6:
        raise ValueError(
            f"{prefix}out-of-range bend_val={val_f:g} "
            f"(supported physical range is 0..{MAX_BEND_VAL} GP8 units = 0..{MAX_BEND_SEMITONES} semitones / 0..3 whole steps)."
        )
    return int(round(val_f))


def bend_steps(bend_val: int | float) -> float:
    """Convert GP8 bend units (100 = 1 full step) to quantized quarter-step resolution (0.25..3.0)."""
    bv = float(bend_val or 0)
    if bv < float(MIN_BEND_VAL):
        return 0.0
    clamped = min(float(MAX_BEND_VAL), bv)
    return round(clamped / 25.0) * 0.25


def bend_semitones(bend_val: int | float) -> int:
    """Convert GP8 bend units (50 = 1 semitone) to nearest integer semitones (0 for quarter-tone micro-bends < 40, else 1..6)."""
    bv = float(bend_val or 0)
    if bv < 40.0:
        return 0
    clamped = min(float(MAX_BEND_VAL), bv)
    return min(MAX_BEND_SEMITONES, max(1, int(math.floor(clamped / 50.0 + 0.5))))


def bend_tab_label(bend_val: int | float) -> str:
    """Return canonical TAB bend arrow label for 0.25–3.0 steps (¼, ½, full, 1½, 2, 2½, 3)."""
    st = bend_steps(bend_val)
    if st <= 0.0:
        return ""
    if st in _BEND_TAB_LABELS:
        return _BEND_TAB_LABELS[st]
    return f"{st:g}"


def bend_card_label(bend_val: int | float, language: str = "en") -> str:
    """Return canonical Card 3 bend descriptor for 0.25–3.0 steps in EN or ZH."""
    st = bend_steps(bend_val)
    if st <= 0.0:
        return ""
    if language == "zh":
        return _BEND_CARD_LABELS_ZH.get(st, f"{st:g}音巨推")
    return _BEND_CARD_LABELS_EN.get(st, f"{st:g}-Step Bend")
