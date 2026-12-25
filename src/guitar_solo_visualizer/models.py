"""Normalized data models for tabs, bars, notes, phrases, and song timelines."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any


_TIME_SIG_TERM_RE = re.compile(r"(\d+(?:\+\d+)*)\s*/\s*(\d+)")


def parse_time_signature(time_sig: str) -> list[tuple[list[int], int]]:
    """
    Parse simple ('4/4'), additive ('3+2/4'), and multi-pair compound ('3/4+2/4', '2/4+3/8',
    '3/8+2/4+3/8') time signatures into an ordered list of `(beats_list, denominator)` terms.
    """
    raw = (time_sig or "4/4").strip()
    terms: list[tuple[list[int], int]] = []
    for m in _TIME_SIG_TERM_RE.finditer(raw):
        beats = [int(x) for x in m.group(1).split("+") if x.isdigit() and int(x) > 0]
        den = int(m.group(2)) if m.group(2).isdigit() and int(m.group(2)) > 0 else 4
        if beats:
            terms.append((beats, den))
    return terms or [([4], 4)]


def time_signature_beat_group_qs(time_sig: str) -> list[float] | None:
    """
    Return exact quarter-note durations for explicit additive or multi-pair compound beat groups
    (e.g. '3+2/4' -> [3.0, 2.0], '3/4+2/4' -> [3.0, 2.0], '2/4+3/8' -> [2.0, 1.5],
    '3/8+2/4+3/8' -> [1.5, 2.0, 1.5]), or None for single simple meters like '4/4' / '7/8'.
    """
    terms = parse_time_signature(time_sig)
    groups: list[float] = []
    for beats, den in terms:
        unit_q = 4.0 / max(1, den)
        for b in beats:
            groups.append(b * unit_q)
    return groups if len(groups) >= 2 else None


def time_signature_equivalent_fraction(time_sig: str) -> tuple[int, int]:
    """Return equivalent `(numerator, denominator)` using the LCM denominator across all compound pairs."""
    terms = parse_time_signature(time_sig)
    common_den = 1
    for _, den in terms:
        common_den = math.lcm(common_den, max(1, den))
    total_num = sum(sum(beats) * (common_den // max(1, den)) for beats, den in terms)
    return max(1, total_num), max(1, common_den)


@dataclass
class WhammyEvent:
    """Whammy / tremolo bar pitch dive envelope attached to a sustained note."""

    t_start: float
    t_end: float
    orig_semi: float = 0.0
    dest_semi: float = -2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_start": round(self.t_start, 4),
            "t_end": round(self.t_end, 4),
            "orig_semi": float(self.orig_semi),
            "dest_semi": float(self.dest_semi),
        }


@dataclass
class NoteEvent:
    """Single guitar note event with musical timing, string/fret position, and techniques."""

    idx: int
    bar: int
    q0: float
    q1: float
    t0: float
    t1: float
    dur_q: float
    pos_in_bar: float
    dur_bar: float
    string: int  # 1 = high E, 6 = low E
    fret: int
    midi: int
    pitch_name: str
    techs: list[str] = field(default_factory=list)
    bend_val: int = 0  # GP8 units: 50=half step, 100=full step, 150=1.5 steps
    bend_type: str = ""  # "", "bend", "bend_release", "prebend"
    hp_orig: bool = False
    hp_dest: bool = False
    slide_flag: int = 0
    tap: bool = False
    dead: bool = False
    grace: bool = False
    tuplet: int = 1
    tuplet_normal: int | None = None
    role: str = "chord"  # "chord" | "color" | "chromatic"
    whammy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "idx": self.idx,
            "bar": self.bar,
            "q0": float(self.q0),
            "q1": float(self.q1),
            "t0": float(self.t0),
            "t1": float(self.t1),
            "dur_q": float(self.dur_q),
            "pos_in_bar": float(self.pos_in_bar),
            "dur_bar": float(self.dur_bar),
            "string": self.string,
            "fret": self.fret,
            "midi": self.midi,
            "pitch_name": self.pitch_name,
            "techs": list(self.techs),
            "bend_val": self.bend_val,
            "bend_type": self.bend_type,
            "hp_orig": self.hp_orig,
            "hp_dest": self.hp_dest,
            "slide_flag": self.slide_flag,
            "tap": self.tap,
            "dead": self.dead,
            "grace": self.grace,
            "tuplet": self.tuplet,
            "tuplet_normal": self.tuplet_normal,
            "role": self.role,
        }
        if self.whammy is not None:
            d["whammy"] = self.whammy
        return d


@dataclass
class BarEvent:
    """Measure timing, dynamic time-signature, and per-beat chord-event record."""

    bar: int
    time_sig: str  # e.g. "4/4", "3/4", "6/8", "7/8"
    q0: float
    q1: float
    t0: float
    t1: float
    chord_hint: str = ""
    chord_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def numerator(self) -> int:
        return time_signature_equivalent_fraction(self.time_sig)[0]

    @property
    def beat_groups(self) -> list[int] | None:
        """Return explicit additive beat groupings (e.g. [3, 2] for '3+2/4'), or None for standard meters."""
        terms = parse_time_signature(self.time_sig)
        if len(terms) == 1 and len(terms[0][0]) >= 2:
            return list(terms[0][0])
        if len(terms) >= 2:
            common_den = self.denominator
            return [b * (common_den // max(1, den)) for beats, den in terms for b in beats]
        return None

    @property
    def beat_group_qs(self) -> list[float] | None:
        """Return quarter-note durations for each additive/compound beat group, or None for simple meters."""
        return time_signature_beat_group_qs(self.time_sig)

    @property
    def denominator(self) -> int:
        return time_signature_equivalent_fraction(self.time_sig)[1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bar": self.bar,
            "time_sig": self.time_sig,
            "q0": float(self.q0),
            "q1": float(self.q1),
            "t0": float(self.t0),
            "t1": float(self.t1),
            "chord_hint": self.chord_hint,
            "chord_events": list(self.chord_events),
        }


@dataclass
class PhraseInfo:
    """Harmonized phrase / commentary block aligned to clip timestamps."""

    t0: float
    t1: float
    q0: float
    q1: float
    bar_start: int
    bar_end: int
    b_chord: str
    b_root: str
    b_mode: str  # "maj" | "min" | "dom"
    roman: str
    p_chord: str
    p_sub: str
    tip_tag: str
    tip_text: str
    accent_k: str = "cyan"

    def to_dict(self) -> dict[str, Any]:
        return {
            "t0": float(self.t0),
            "t1": float(self.t1),
            "q0": float(self.q0),
            "q1": float(self.q1),
            "bar_start": self.bar_start,
            "bar_end": self.bar_end,
            "b_chord": self.b_chord,
            "b_root": self.b_root,
            "b_mode": self.b_mode,
            "roman": self.roman,
            "p_chord": self.p_chord,
            "p_sub": self.p_sub,
            "tip_tag": self.tip_tag,
            "tip_text": self.tip_text,
            "accent_k": self.accent_k,
        }


def resolve_tuning_at_time(data: dict[str, Any], t: float) -> dict[int, int]:
    """Resolve the active 6-string MIDI tuning map at clip timestamp `t` from `SongData.to_dict()`.
    If `t` precedes `tuning_events[0]`, fall back to initial `tuning_by_str` (never pre-fetching future events)."""
    events = data.get("tuning_events") or []
    if events:
        chosen = None
        eps = 1e-6
        for ev in events:
            if float(ev.get("t", 0.0)) <= t + eps:
                chosen = ev
            else:
                break
        if chosen is not None:
            raw_map = chosen.get("tuning_by_str") or {}
            if raw_map:
                return {int(k): int(v) for k, v in raw_map.items()}
    base = data.get("tuning_by_str") or {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
    return {int(k): int(v) for k, v in base.items()}


@dataclass
class SongData:
    """Complete parsed and time-aligned representation of a guitar solo."""

    title: str
    artist: str
    key_label: str
    bpm: float
    tuning_name: str
    tuning_strings: list[str]  # String 1 (high) to String 6 (low)
    tuning_by_str: dict[int, int]  # {1: 64, ..., 6: 40}
    clip_duration: float
    bars: list[BarEvent]
    notes: list[NoteEvent]
    phrases: list[PhraseInfo] = field(default_factory=list)
    use_flats: bool = False
    sync_points: list[dict[str, Any]] = field(default_factory=list)
    tempo_events: list[tuple[float, float]] = field(default_factory=list)
    tempo_ramps: list[Any] = field(default_factory=list)
    tempo_map: Any = None
    frame_padding: int = 0
    tuning_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def tuning(self) -> dict[int, int]:
        """Backward-compatible alias pointing to the initial 6-string tuning map."""
        return self.tuning_by_str

    def tuning_at_quarter(self, q: float) -> dict[int, int]:
        """Return the active 6-string MIDI tuning map at musical quarter-note position `q`.
        Queries earlier than `tuning_events[0]` fall back to initial `self.tuning_by_str`."""
        if not self.tuning_events:
            return dict(self.tuning_by_str)
        chosen = None
        eps = 1e-9
        for ev in self.tuning_events:
            if float(ev.get("q", 0.0)) <= float(q) + eps:
                chosen = ev
            else:
                break
        if chosen is None:
            return dict(self.tuning_by_str)
        raw_map = chosen.get("tuning_by_str") or self.tuning_by_str
        return {int(k): int(v) for k, v in raw_map.items()}

    def tuning_at_time(self, t: float) -> dict[int, int]:
        """Return the active 6-string MIDI tuning map at clip timestamp `t` (seconds).
        Queries earlier than `tuning_events[0]` fall back to initial `self.tuning_by_str`."""
        if not self.tuning_events:
            return dict(self.tuning_by_str)
        chosen = None
        eps = 1e-6
        for ev in self.tuning_events:
            if float(ev.get("t", 0.0)) <= float(t) + eps:
                chosen = ev
            else:
                break
        if chosen is None:
            return dict(self.tuning_by_str)
        raw_map = chosen.get("tuning_by_str") or self.tuning_by_str
        return {int(k): int(v) for k, v in raw_map.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "artist": self.artist,
            "key_label": self.key_label,
            "bpm": int(round(self.bpm)),
            "tuning_name": self.tuning_name,
            "tuning_strings": list(self.tuning_strings),
            "tuning_by_str": {str(k): v for k, v in self.tuning_by_str.items()},
            "tuning_events": [
                {
                    "q": float(ev.get("q", 0.0)),
                    "t": float(ev.get("t", 0.0)),
                    "tuning_name": str(ev.get("tuning_name", self.tuning_name)),
                    "tuning_strings": list(ev.get("tuning_strings", self.tuning_strings)),
                    "tuning_by_str": {str(k): int(v) for k, v in (ev.get("tuning_by_str") or self.tuning_by_str).items()},
                }
                for ev in self.tuning_events
            ],
            "clip_duration": float(self.clip_duration),
            "use_flats": self.use_flats,
            "bars": [b.to_dict() for b in self.bars],
            "phrases": [p.to_dict() for p in self.phrases],
            "notes": [n.to_dict() for n in self.notes],
        }
