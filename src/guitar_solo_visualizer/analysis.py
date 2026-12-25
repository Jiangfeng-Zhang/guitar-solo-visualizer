"""Fault-tolerant LLM analysis.json loader, zero-AI phrase fallback generator, and tab summary extractor."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from guitar_solo_visualizer.models import BarEvent, NoteEvent, PhraseInfo, SongData
from guitar_solo_visualizer.theory.chords import (
    MIN_BEND_VAL,
    bend_semitones,
    bend_steps,
    midi_to_pitch_name,
    parse_chord_symbol,
    prefer_flats_for_key,
    roman_numeral_for_chord,
    scale_pcs_for_key,
    tuning_string_labels,
)

VALID_ACCENTS = {"cyan", "gold", "magenta", "tap", "amber"}
MAX_PLAYED_SUB_CHARS = 24
MAX_TIP_TEXT_CHARS = 48
MIN_TIP_TAG_CHARS = 2
MAX_TIP_TAG_CHARS = 12

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


@dataclass
class AnalysisLoadReport:
    """Validation & normalization outcome for an analysis file."""

    phrases: list[PhraseInfo]
    title: str | None = None
    artist: str | None = None
    key: str | None = None
    warnings: list[str] = field(default_factory=list)
    used_fallback: bool = False
    used_full_fallback: bool = False


_MEANINGFUL_PHRASE_KEYS = {
    "bar_start",
    "start_bar",
    "from_bar",
    "bar",
    "bar_end",
    "end_bar",
    "to_bar",
    "backing_chord",
    "b_chord",
    "chord",
    "played_chord",
    "p_chord",
    "tip_text",
    "tip",
    "comment",
    "summary",
}


def _is_meaningful_phrase_item(item: Any) -> bool:
    if not isinstance(item, dict) or not item:
        return False
    for k in _MEANINGFUL_PHRASE_KEYS:
        v = item.get(k)
        if v is not None and str(v).strip() != "":
            return True
    return False


def _score_candidate(cand: Any) -> tuple[int, int]:
    """Rank JSON candidates so non-empty structured phrase payloads always outrank `{}` or `{"phrases": [{}]}`."""
    if isinstance(cand, dict):
        for k in ("phrases", "sections", "bars"):
            val = cand.get(k)
            if isinstance(val, list):
                valid_cnt = sum(1 for it in val if _is_meaningful_phrase_item(it))
                if valid_cnt > 0:
                    return (4, valid_cnt)
        if any(k in cand for k in ("phrases", "sections", "bars")):
            return (2, len(cand))
        return (1 if len(cand) > 0 else 0, len(cand))
    if isinstance(cand, list):
        valid_cnt = sum(1 for it in cand if _is_meaningful_phrase_item(it))
        if valid_cnt > 0:
            return (3, valid_cnt)
        return (1 if len(cand) > 0 else 0, len(cand))
    return (0, 0)


def _collect_candidates(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    candidates: list[Any] = []
    idx = 0
    n = len(cleaned)
    while idx < n:
        ch = cleaned[idx]
        if ch in ("{", "["):
            try:
                obj, end = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, (dict, list)):
                    candidates.append(obj)
                    idx = end
                    continue
            except json.JSONDecodeError:
                pass
        idx += 1
    return candidates


def extract_json_payload(raw_text: str) -> Any:
    """
    Fault-tolerant JSON extraction designed for lightweight LLMs (e.g. DeepSeek):
    - Strips UTF-8 BOM and Markdown code fences (```json ... ```)
    - Skips empty example blocks `{}` when a later valid non-empty phrases payload exists
    - Ignores conversational prose containing braces like `{bar_start}` outside the JSON payload
    - Tolerates trailing commas before `}` or `]`
    """
    txt = (raw_text or "").lstrip("\ufeff").strip()
    if not txt:
        raise ValueError("Analysis input is empty.")

    candidates: list[Any] = []
    # 1) Direct parse candidate (if entire document is valid JSON)
    try:
        direct = json.loads(txt)
        if isinstance(direct, (dict, list)):
            candidates.append(direct)
    except json.JSONDecodeError:
        pass

    # 2) Scan ALL fenced code blocks
    for m in _FENCE_RE.finditer(txt):
        candidates.extend(_collect_candidates(m.group(1).strip()))

    # 3) Scan full text (handles unfenced JSON + prose braces like "{bar_start}")
    candidates.extend(_collect_candidates(txt))

    if not candidates:
        raise ValueError("No valid JSON object or array found in analysis text.")

    return max(candidates, key=_score_candidate)


def _bar_beat_unit_q(bar: BarEvent) -> float:
    """Duration of 1 beat unit in quarter notes for `bar` (`4 / denominator`, e.g. 1.0 for 4/4, 0.5 for 6/8 & 12/8)."""
    return 4.0 / max(1.0, float(bar.denominator))


def _bar_actual_beats(bar: BarEvent) -> float:
    """Actual number of denominator beat units contained in `bar` (handles short pickup/anacrusis measures accurately)."""
    span_q = max(0.0, float(bar.q1) - float(bar.q0))
    if span_q <= 1e-9:
        return max(1.0, float(bar.numerator))
    return span_q / _bar_beat_unit_q(bar)


def _bar_time_bounds(
    bars: list[BarEvent],
    bar_start: int,
    bar_end: int,
    beat_start: float | None = None,
    beat_end: float | None = None,
    tempo_map: Any = None,
) -> tuple[float, float, float, float]:
    """Compute (t0, t1, q0, q1) for a 1-indexed inclusive bar span with optional sub-bar beats.
    Beats are measured in true denominator beat units (`unit_q = 4.0 / bar.denominator`), so pickup/anacrusis
    measures never compress beat units by `actual_q / nominal_q`. Uses exact `tempo_map.q_to_clip_t(q)` when
    available so sub-bar chord splits stay millisecond-accurate inside ritardando / accelerando bars.
    """
    n_bars = len(bars)
    bs = max(1, min(n_bars, bar_start))
    be = max(bs, min(n_bars, bar_end))
    b0 = bars[bs - 1]
    b1 = bars[be - 1]

    q0, t0 = b0.q0, b0.t0
    q1, t1 = b1.q1, b1.t1

    if beat_start is not None and beat_start > 1.0:
        unit_q0 = _bar_beat_unit_q(b0)
        q0 = max(b0.q0, min(b0.q1, b0.q0 + (beat_start - 1.0) * unit_q0))
        if tempo_map is not None:
            t0 = float(tempo_map.q_to_clip_t(q0))
        else:
            frac0 = (q0 - b0.q0) / max(1e-9, b0.q1 - b0.q0)
            t0 = b0.t0 + frac0 * (b0.t1 - b0.t0)

    if beat_end is not None and beat_end >= 1.0:
        unit_q1 = _bar_beat_unit_q(b1)
        q1 = max(b1.q0, min(b1.q1, b1.q0 + (beat_end - 1.0) * unit_q1))
        if tempo_map is not None:
            t1 = float(tempo_map.q_to_clip_t(q1))
        else:
            frac1 = (q1 - b1.q0) / max(1e-9, b1.q1 - b1.q0)
            t1 = b1.t0 + frac1 * (b1.t1 - b1.t0)

    if q1 <= q0 or t1 <= t0:
        q1 = max(b1.q1, q0 + 0.25)
        t1 = float(tempo_map.q_to_clip_t(q1)) if tempo_map is not None else max(b1.t1, t0 + 0.05)
    return t0, t1, q0, q1


def _build_auto_phrase_segment(
    song: SongData,
    bar_start: int,
    bar_end: int,
    q0: float,
    q1: float,
    t0: float,
    t1: float,
    chord_sym: str,
    language: str = "en",
) -> PhraseInfo:
    """Build a deterministic zero-AI PhraseInfo for an exact `(q0, q1) / (t0, t1)` segment."""
    sub_notes = [
        n for n in song.notes
        if not n.dead and bar_start <= n.bar <= bar_end and (q0 - 1e-4 <= n.q0 < q1 - 1e-4)
    ]
    parsed = parse_chord_symbol(chord_sym or song.key_label or "C")

    has_tap = any(n.tap for n in sub_notes)
    has_bend = any("bend" in n.techs for n in sub_notes)
    has_vib = any("vibrato" in n.techs for n in sub_notes)
    has_slide = any("slide" in n.techs for n in sub_notes)
    has_hopo = any(n.hp_orig or n.hp_dest for n in sub_notes)
    has_chrom = any(n.role == "chromatic" for n in sub_notes)

    n_cnt = len(sub_notes)
    nz_frets = [n.fret for n in sub_notes if n.fret > 0]
    if n_cnt == 0:
        f_span = "Rest"
        f_span_zh = "休止/伴奏"
    elif nz_frets:
        lo_f, hi_f = min(nz_frets), max(nz_frets)
        f_span = f"Fret {lo_f}" if lo_f == hi_f else f"Fret {lo_f}-{hi_f}"
        f_span_zh = f"{lo_f}品" if lo_f == hi_f else f"{lo_f}-{hi_f}品"
    else:
        f_span = "Open"
        f_span_zh = "空弦区"

    if has_tap:
        accent = "tap"
        tag = "点弦" if language == "zh" else "Tap"
        p_focus = "点弦" if language == "zh" else "Tapping"
        tip = f"M{bar_start}: {f_span_zh} 点弦乐句" if language == "zh" else f"Bar {bar_start}: Tapping phrase ({f_span})"
    elif has_bend:
        accent = "gold"
        tag = "推弦" if language == "zh" else "Bend"
        p_focus = "推弦" if language == "zh" else "Bend"
        tip = f"M{bar_start}: {f_span_zh} 推弦表达" if language == "zh" else f"Bar {bar_start}: Expressive bends ({f_span})"
    elif has_chrom:
        accent = "magenta"
        tag = "色彩" if language == "zh" else "Color"
        p_focus = "色彩" if language == "zh" else "Color"
        tip = f"M{bar_start}: {f_span_zh} 半音色彩经过" if language == "zh" else f"Bar {bar_start}: Chromatic color tones ({f_span})"
    elif has_slide:
        accent = "cyan"
        tag = "滑音" if language == "zh" else "Slide"
        p_focus = "滑音" if language == "zh" else "Slide"
        tip = f"M{bar_start}: {f_span_zh} 滑音连接" if language == "zh" else f"Bar {bar_start}: Melodic slides ({f_span})"
    elif has_hopo:
        accent = "cyan"
        tag = "连音" if language == "zh" else "Legato"
        p_focus = "连音" if language == "zh" else "Legato"
        tip = f"M{bar_start}: {f_span_zh} 击勾连音" if language == "zh" else f"Bar {bar_start}: Legato hammer/pull-off ({f_span})"
    elif has_vib:
        accent = "cyan"
        tag = "揉弦" if language == "zh" else "Vibrato"
        p_focus = "揉弦" if language == "zh" else "Vibrato"
        tip = f"M{bar_start}: {f_span_zh} 歌唱揉弦" if language == "zh" else f"Bar {bar_start}: Sustained vibrato ({f_span})"
    elif n_cnt == 0:
        accent = "cyan"
        tag = f"M{bar_start}" if bar_start == bar_end else f"M{bar_start}-{bar_end}"
        p_focus = "休止" if language == "zh" else "Rest"
        tip = f"第 {bar_start} 小节 · 休止/伴奏" if language == "zh" else f"Bar {bar_start} · Rest / accompaniment"
    else:
        accent = "cyan"
        tag = f"M{bar_start}" if bar_start == bar_end else f"M{bar_start}-{bar_end}"
        p_focus = f_span_zh if language == "zh" else f_span
        tip = f"第 {bar_start} 小节 · {f_span_zh} 旋律推进" if language == "zh" else f"Bar {bar_start} · {f_span} melodic line"

    note_lbl = "1 note" if n_cnt == 1 else f"{n_cnt} notes"
    sub = f"{f_span_zh} · {n_cnt}音" if language == "zh" else f"{f_span} · {note_lbl}"
    roman = roman_numeral_for_chord(parsed.symbol, song.key_label or "C")

    clip_dur = float(song.clip_duration) if song.clip_duration > 0 else t1
    t0_clamped = max(0.0, t0)
    t1_clamped = min(clip_dur, t1)

    return PhraseInfo(
        t0=t0_clamped,
        t1=t1_clamped,
        q0=q0,
        q1=q1,
        bar_start=bar_start,
        bar_end=bar_end,
        b_chord=parsed.symbol,
        b_root=parsed.root,
        b_mode=parsed.mode,
        roman=roman,
        p_chord=p_focus,
        p_sub=sub,
        tip_tag=tag,
        tip_text=tip,
        accent_k=accent,
    )


def _infer_auto_phrases_for_bar(
    song: SongData,
    bar_num: int,
    language: str = "en",
    prev_chord: str | None = None,
) -> list[PhraseInfo]:
    """
    Generate deterministic zero-AI phrases for a single bar, splitting cleanly on EVERY intra-bar
    chord change (`BarEvent.chord_events`) using exact `TempoMap` timestamps.
    """
    bar = song.bars[bar_num - 1]
    events = [ev for ev in (bar.chord_events or []) if ev.get("chord") and float(ev.get("q", bar.q0)) < bar.q1 - 1e-6]
    events.sort(key=lambda e: float(e["q"]))
    if not events:
        chord_sym = bar.chord_hint or prev_chord or song.key_label or "C"
        return [_build_auto_phrase_segment(song, bar_num, bar_num, bar.q0, bar.q1, bar.t0, bar.t1, chord_sym, language=language)]

    # Cover the entire bar only when there is a single chord event AND it starts on the downbeat (q <= bar.q0 + 1e-4).
    # If the first chord event starts after beat 1 (even when it is the bar's only chord event), carry the previous
    # active chord across [bar.q0, first_q) before switching at exact `first_q`!
    first_q = float(events[0]["q"])
    if len(events) == 1 and first_q <= bar.q0 + 1e-4:
        chord_sym = str(events[0]["chord"])
        return [_build_auto_phrase_segment(song, bar_num, bar_num, bar.q0, bar.q1, bar.t0, bar.t1, chord_sym, language=language)]

    segments: list[tuple[float, float, str]] = []
    if first_q > bar.q0 + 1e-4:
        lead_chord = prev_chord or song.key_label or "C"
        segments.append((bar.q0, first_q, lead_chord))
    for i, ev in enumerate(events):
        qa = max(bar.q0, float(ev["q"]))
        qb = min(bar.q1, float(events[i + 1]["q"])) if i + 1 < len(events) else bar.q1
        if qb > qa + 1e-6:
            segments.append((qa, qb, str(ev["chord"])))

    def _q_to_t(qv: float) -> float:
        if song.tempo_map is not None:
            return float(song.tempo_map.q_to_clip_t(qv))
        span_q = max(1e-6, bar.q1 - bar.q0)
        return bar.t0 + ((qv - bar.q0) / span_q) * (bar.t1 - bar.t0)

    out: list[PhraseInfo] = []
    for qa, qb, csym in segments:
        out.append(_build_auto_phrase_segment(song, bar_num, bar_num, qa, qb, _q_to_t(qa), _q_to_t(qb), csym, language=language))
    return out


def _infer_auto_phrase_for_bars(
    song: SongData,
    bar_start: int,
    bar_end: int,
    language: str = "en",
) -> PhraseInfo:
    """Deterministic zero-AI phrase generator for a bar range."""
    t0, t1, q0, q1 = _bar_time_bounds(song.bars, bar_start, bar_end, tempo_map=song.tempo_map)
    chord_sym = ""
    for b in song.bars[bar_start - 1 : bar_end]:
        if b.chord_hint:
            chord_sym = b.chord_hint
            break
    if not chord_sym:
        chord_sym = song.key_label or "C"
    return _build_auto_phrase_segment(song, bar_start, bar_end, q0, q1, t0, t1, chord_sym, language=language)


def generate_fallback_phrases(song: SongData, language: str = "en") -> list[PhraseInfo]:
    """Generate clean deterministic phrases across the visible clip span (supporting intra-bar chord changes) with ZERO AI dependency."""
    if not song.bars:
        parsed = parse_chord_symbol(song.key_label or "C")
        return [
            PhraseInfo(
                t0=0.0,
                t1=max(0.05, song.clip_duration),
                q0=0.0,
                q1=4.0,
                bar_start=1,
                bar_end=1,
                b_chord=parsed.symbol,
                b_root=parsed.root,
                b_mode=parsed.mode,
                roman="I",
                p_chord=parsed.symbol,
                p_sub="Solo",
                tip_tag="Solo",
                tip_text="Guitar solo playback",
                accent_k="cyan",
            )
        ]

    all_phrases: list[PhraseInfo] = []
    last_chord: str | None = None
    for b in song.bars:
        bar_phs = _infer_auto_phrases_for_bar(song, b.bar, language=language, prev_chord=last_chord)
        if bar_phs:
            last_chord = bar_phs[-1].b_chord
            all_phrases.extend(bar_phs)
    phrases = [p for p in all_phrases if p.t1 > p.t0 + 1e-6]
    if not phrases:
        nearest = min(all_phrases, key=lambda p: abs(p.t0))
        nearest.t0 = 0.0
        nearest.t1 = max(0.05, song.clip_duration)
        phrases = [nearest]
    else:
        phrases[0].t0 = 0.0
        for i in range(len(phrases) - 1):
            phrases[i].t1 = phrases[i + 1].t0
            phrases[i].q1 = phrases[i + 1].q0
        phrases[-1].t1 = max(phrases[-1].t1, song.clip_duration)
    return phrases


def _coerce_int(val: Any, default: int, warnings: list[str] | None = None, label: str = "") -> int:
    try:
        f = float(val)
        if not math.isfinite(f):
            if warnings is not None and label:
                warnings.append(f"{label} had non-finite value '{val}'; reset to {default}.")
            return default
        return int(round(f))
    except (TypeError, ValueError, OverflowError):
        return default


def _coerce_opt_float(val: Any, warnings: list[str] | None = None, label: str = "") -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        if not math.isfinite(f):
            if warnings is not None and label:
                warnings.append(f"{label} had non-finite value '{val}'; ignored.")
            return None
        return f
    except (TypeError, ValueError, OverflowError):
        return None


def load_analysis_for_song(
    song: SongData,
    analysis_path: str | Path | None = None,
    *,
    raw_text: str | None = None,
    language: str = "en",
) -> AnalysisLoadReport:
    """
    Load and normalize an optional LLM analysis JSON file against a parsed SongData.
    If no analysis is given (zero-AI mode), generates deterministic fallback phrases.
    """
    if analysis_path is None and raw_text is None:
        return AnalysisLoadReport(
            phrases=generate_fallback_phrases(song, language=language),
            used_fallback=True,
            used_full_fallback=True,
        )

    if raw_text is None:
        apath = Path(analysis_path).expanduser().resolve()  # type: ignore[arg-type]
        if not apath.is_file():
            raise FileNotFoundError(f"Analysis file not found: {apath}")
        raw_text = apath.read_text(encoding="utf-8")

    warnings: list[str] = []
    try:
        payload = extract_json_payload(raw_text)
    except (ValueError, json.JSONDecodeError) as exc:
        warnings.append(f"Invalid analysis JSON ({exc}); falling back to automatic tab phrases.")
        return AnalysisLoadReport(
            phrases=generate_fallback_phrases(song, language=language),
            warnings=warnings,
            used_fallback=True,
            used_full_fallback=True,
        )

    if isinstance(payload, list):
        raw_phrases = payload
        meta_title = None
        meta_artist = None
        meta_key = None
        warnings.append("Top-level JSON array detected; wrapped as {'phrases': [...]}.")
    elif isinstance(payload, dict):
        raw_phrases = payload.get("phrases")
        if raw_phrases is None:
            raw_phrases = payload.get("sections") or payload.get("bars") or []
            if raw_phrases:
                warnings.append("Used alias key for 'phrases'.")
        meta_title = str(payload["title"]).strip() if payload.get("title") else None
        meta_artist = str(payload["artist"]).strip() if payload.get("artist") else None
        meta_key = str(payload["key"]).strip() if payload.get("key") else None
    else:
        warnings.append(f"Expected JSON object or array, got {type(payload).__name__}; falling back to automatic tab phrases.")
        return AnalysisLoadReport(
            phrases=generate_fallback_phrases(song, language=language),
            warnings=warnings,
            used_fallback=True,
            used_full_fallback=True,
        )

    if not isinstance(raw_phrases, list) or not raw_phrases:
        warnings.append(
            "No valid phrases found in analysis JSON; discarding untrusted top-level metadata "
            "(key/title/artist) and falling back to automatic tab phrases."
        )
        return AnalysisLoadReport(
            phrases=generate_fallback_phrases(song, language=language),
            title=None,
            artist=None,
            key=None,
            warnings=warnings,
            used_fallback=True,
            used_full_fallback=True,
        )

    n_bars = max(1, len(song.bars))
    normalized: list[PhraseInfo] = []
    meaningful_count = 0
    completely_out_of_range = 0

    for idx, item in enumerate(raw_phrases):
        if not isinstance(item, dict):
            warnings.append(f"Phrase #{idx + 1} is not an object; skipped.")
            continue
        if not _is_meaningful_phrase_item(item):
            warnings.append(f"Phrase #{idx + 1} is empty or lacks phrase fields; skipped.")
            continue

        meaningful_count += 1
        b_start_raw = item.get("bar_start", item.get("start_bar", item.get("from_bar", item.get("bar", idx + 1))))
        b_start = _coerce_int(b_start_raw, min(n_bars, idx + 1), warnings, f"Phrase #{idx + 1} bar_start")
        b_end_raw = item.get("bar_end", item.get("end_bar", item.get("to_bar", b_start)))
        b_end = _coerce_int(b_end_raw, b_start, warnings, f"Phrase #{idx + 1} bar_end")

        if b_start > n_bars or b_end < 1:
            completely_out_of_range += 1

        if b_start < 1 or b_start > n_bars:
            warnings.append(f"Phrase #{idx + 1} bar_start={b_start} clamped into [1, {n_bars}].")
            b_start = max(1, min(n_bars, b_start))
        if b_end < b_start or b_end > n_bars:
            warnings.append(f"Phrase #{idx + 1} bar_end={b_end} clamped into [{b_start}, {n_bars}].")
            b_end = max(b_start, min(n_bars, b_end))

        beat_start = _coerce_opt_float(item.get("beat_start"), warnings, f"Phrase #{idx + 1} beat_start")
        beat_end = _coerce_opt_float(item.get("beat_end"), warnings, f"Phrase #{idx + 1} beat_end")
        max_beat_start = 1.0 + _bar_actual_beats(song.bars[b_start - 1]) if song.bars else 5.0
        max_beat_end = 1.0 + _bar_actual_beats(song.bars[b_end - 1]) if song.bars else 5.0

        # Same-bar reversed range fails fast (strict validation contract)
        if b_start == b_end and beat_start is not None and beat_end is not None and beat_end <= beat_start:
            raise ValueError(
                f"Phrase #{idx + 1} (bar {b_start}): invalid sub-bar beat range beat_end ({beat_end}) <= beat_start ({beat_start})."
            )

        # Completely out-of-bounds sub-bar spans are logged and discarded (never squashed into bar edges!)
        if b_start == b_end:
            if beat_start is not None and beat_start >= max_beat_start:
                warnings.append(
                    f"Phrase #{idx + 1} (bar {b_start}): beat_start={beat_start} is completely outside "
                    f"bar beat range [1.0, {max_beat_start:g}); phrase discarded."
                )
                continue
            if beat_end is not None and beat_end <= 1.0:
                warnings.append(
                    f"Phrase #{idx + 1} (bar {b_end}): beat_end={beat_end} is completely outside "
                    f"bar beat range (1.0, {max_beat_end:g}]; phrase discarded."
                )
                continue
        else:
            if beat_start is not None and beat_start > max_beat_start:
                warnings.append(
                    f"Phrase #{idx + 1} (bar {b_start}): beat_start={beat_start} exceeds bar length "
                    f"({max_beat_start:g}); clamped to {max_beat_start:g}."
                )
                beat_start = max_beat_start
            if beat_end is not None and beat_end < 1.0:
                warnings.append(
                    f"Phrase #{idx + 1} (bar {b_end}): beat_end={beat_end} is below 1.0; clamped to 1.0."
                )
                beat_end = 1.0

        # Partial out-of-bounds endpoints clamp cleanly to legal bar boundaries WITH explicit warnings
        if beat_start is not None and beat_start < 1.0:
            warnings.append(
                f"Phrase #{idx + 1} (bar {b_start}): beat_start={beat_start} is below 1.0; clamped to 1.0."
            )
            beat_start = 1.0
        if beat_end is not None and beat_end > max_beat_end:
            warnings.append(
                f"Phrase #{idx + 1} (bar {b_end}): beat_end={beat_end} exceeds bar length "
                f"({max_beat_end:g}); clamped to {max_beat_end:g}."
            )
            beat_end = max_beat_end

        if b_start == b_end and beat_start is not None and beat_end is not None and beat_end <= beat_start + 1e-9:
            warnings.append(
                f"Phrase #{idx + 1} (bar {b_start}): clamped beat range [{beat_start:g}, {beat_end:g}) is empty; phrase discarded."
            )
            continue

        t0, t1, q0, q1 = _bar_time_bounds(song.bars, b_start, b_end, beat_start, beat_end, tempo_map=song.tempo_map)

        b_chord = str(
            item.get("backing_chord")
            or item.get("b_chord")
            or item.get("chord")
            or song.bars[b_start - 1].chord_hint
            or meta_key
            or song.key_label
            or "C"
        ).strip()
        parsed = parse_chord_symbol(b_chord)

        p_chord = str(item.get("played_chord") or item.get("p_chord") or parsed.symbol).strip()
        raw_roman = str(item.get("roman") or "").strip()
        roman = raw_roman if raw_roman else roman_numeral_for_chord(parsed.symbol, meta_key or song.key_label or "C")
        p_sub = str(item.get("played_sub") or item.get("p_sub") or item.get("sub") or f"Bar {b_start}").strip()
        if len(p_sub) > MAX_PLAYED_SUB_CHARS:
            warnings.append(f"Phrase #{idx + 1} played_sub exceeded {MAX_PLAYED_SUB_CHARS} chars; truncated.")
            p_sub = p_sub[: MAX_PLAYED_SUB_CHARS - 1].rstrip() + "…"

        tip_tag = str(item.get("tip_tag") or item.get("tag") or item.get("chip") or (f"M{b_start}" if b_start == b_end else f"M{b_start}-{b_end}")).strip()
        if len(tip_tag) > MAX_TIP_TAG_CHARS:
            warnings.append(f"Phrase #{idx + 1} tip_tag exceeded {MAX_TIP_TAG_CHARS} chars; truncated.")
            tip_tag = tip_tag[:MAX_TIP_TAG_CHARS].rstrip()
        if len(tip_tag) < MIN_TIP_TAG_CHARS:
            fallback_tag = f"M{b_start}"
            warnings.append(f"Phrase #{idx + 1} tip_tag '{tip_tag}' shorter than {MIN_TIP_TAG_CHARS} chars; normalized to '{fallback_tag}'.")
            tip_tag = fallback_tag

        tip_text = str(item.get("tip_text") or item.get("tip") or item.get("comment") or item.get("summary") or f"{parsed.symbol} · {p_sub}").strip()
        if len(tip_text) > MAX_TIP_TEXT_CHARS:
            warnings.append(f"Phrase #{idx + 1} tip_text exceeded {MAX_TIP_TEXT_CHARS} chars; truncated.")
            tip_text = tip_text[: MAX_TIP_TEXT_CHARS - 1].rstrip() + "…"

        accent = str(item.get("accent") or item.get("accent_k") or "cyan").strip().lower()
        if accent not in VALID_ACCENTS:
            warnings.append(f"Phrase #{idx + 1} invalid accent '{accent}' reset to 'cyan'.")
            accent = "cyan"

        clip_dur = float(song.clip_duration) if song.clip_duration > 0 else t1
        clamped_t0 = max(0.0, t0)
        clamped_t1 = min(clip_dur, t1)
        # Drop phrases that fall completely outside the trimmed clip window (prevents reversed t0 > t1 intervals!)
        if clamped_t1 <= clamped_t0 + 1e-6:
            continue

        normalized.append(
            PhraseInfo(
                t0=clamped_t0,
                t1=clamped_t1,
                q0=q0,
                q1=q1,
                bar_start=b_start,
                bar_end=b_end,
                b_chord=parsed.symbol,
                b_root=parsed.root,
                b_mode=parsed.mode,
                roman=roman,
                p_chord=p_chord,
                p_sub=p_sub,
                tip_tag=tip_tag,
                tip_text=tip_text,
                accent_k=accent,
            )
        )

    # Guard against wrong-song analysis files where 100% of phrases fall completely outside [1, n_bars]
    if meaningful_count > 0 and completely_out_of_range == meaningful_count:
        warnings.append(
            f"All {meaningful_count} analysis phrase(s) fall completely outside score bar range 1..{n_bars}; "
            "discarding mismatched key/chords and falling back to automatic tab phrases."
        )
        return AnalysisLoadReport(
            phrases=generate_fallback_phrases(song, language=language),
            title=None,
            artist=None,
            key=None,
            warnings=warnings,
            used_fallback=True,
            used_full_fallback=True,
        )

    if not normalized:
        warnings.append(
            "All phrases were invalid or outside the trimmed clip; discarding untrusted top-level metadata "
            "(key/title/artist) and falling back to automatic tab phrases."
        )
        return AnalysisLoadReport(
            phrases=generate_fallback_phrases(song, language=language),
            title=None,
            artist=None,
            key=None,
            warnings=warnings,
            used_fallback=True,
            used_full_fallback=True,
        )

    normalized.sort(key=lambda p: (p.t0, p.q0))

    # Determine the range of bars actually overlapping [0, clip_duration]
    visible_bars = [
        b.bar for b in song.bars
        if min(song.clip_duration if song.clip_duration > 0 else b.t1, b.t1) > max(0.0, b.t0) + 1e-6
    ]
    vis_bar_lo = visible_bars[0] if visible_bars else 1
    vis_bar_hi = visible_bars[-1] if visible_bars else n_bars

    # Record clear gap warnings for missing full bars (preserving existing diagnostics contract)
    if normalized[0].bar_start > vis_bar_lo:
        warnings.append(f"Leading bars {vis_bar_lo}..{normalized[0].bar_start - 1} missing; auto-filled.")
    for prev_ov, next_ov in zip(normalized, normalized[1:]):
        if prev_ov.bar_end + 1 < next_ov.bar_start:
            warnings.append(f"Middle bars {prev_ov.bar_end + 1}..{next_ov.bar_start - 1} missing; auto-filled.")
    if normalized[-1].bar_end < vis_bar_hi:
        warnings.append(f"Trailing bars {normalized[-1].bar_end + 1}..{vis_bar_hi} missing; auto-filled.")

    # Exact interval-overlay merge:
    # Start from the complete deterministic score baseline covering [0, clip_duration], then carve
    # ONLY each explicit override's exact [q0, q1) / [t0, t1) span so uncovered sub-bar beats
    # (before, between, or after explicit local overrides) retain the original score harmony intact!
    base_phrases = generate_fallback_phrases(song, language=language)

    def _slice_baseline(seg: PhraseInfo, qa: float, qb: float, ta: float, tb: float) -> PhraseInfo:
        # Locate bar_start / bar_end overlapping [qa, qb)
        bs_s = seg.bar_start
        be_s = seg.bar_end
        for b in song.bars:
            if b.q1 > qa + 1e-6 and b.q0 < qb - 1e-6:
                bs_s = min(bs_s, b.bar) if bs_s != seg.bar_start else b.bar
                be_s = b.bar
        return _build_auto_phrase_segment(song, bs_s, be_s, qa, qb, ta, tb, seg.b_chord, language=language)

    merged: list[PhraseInfo] = list(base_phrases)
    eps_t = 1e-4
    for ov in normalized:
        next_merged: list[PhraseInfo] = []
        for seg in merged:
            if seg.t1 <= ov.t0 + eps_t or seg.t0 >= ov.t1 - eps_t:
                next_merged.append(seg)
            else:
                if seg.t0 < ov.t0 - eps_t:
                    next_merged.append(_slice_baseline(seg, seg.q0, ov.q0, seg.t0, ov.t0))
                if seg.t1 > ov.t1 + eps_t:
                    next_merged.append(_slice_baseline(seg, ov.q1, seg.q1, ov.t1, seg.t1))
        next_merged.append(ov)
        next_merged.sort(key=lambda p: (p.t0, p.q0))
        merged = next_merged

    # Bridge ONLY tiny floating-point micro-seams (<= 1ms); never stretch an override across uncovered beats!
    for i in range(len(merged) - 1):
        if abs(merged[i].t1 - merged[i + 1].t0) <= 1e-3:
            merged[i].t1 = merged[i + 1].t0
            merged[i].q1 = merged[i + 1].q0
    if merged:
        if merged[0].t0 <= 1e-3:
            merged[0].t0 = 0.0
        if song.clip_duration > 0 and abs(merged[-1].t1 - song.clip_duration) <= 1e-3:
            merged[-1].t1 = max(merged[-1].t1, song.clip_duration)

    return AnalysisLoadReport(
        phrases=[p for p in merged if p.t1 > p.t0 + 1e-6] or merged,
        title=meta_title,
        artist=meta_artist,
        key=meta_key,
        warnings=warnings,
        used_fallback=False,
        used_full_fallback=False,
    )


def apply_analysis_to_song(
    song: SongData,
    report: AnalysisLoadReport,
    *,
    title_override: str | None = None,
    artist_override: str | None = None,
    key_override: str | None = None,
) -> SongData:
    """Return a new enriched SongData with normalized phrases and refreshed harmonic roles (does not mutate input)."""
    new_title = title_override or report.title or song.title
    new_artist = artist_override or report.artist or song.artist
    new_key = key_override or report.key or song.key_label
    new_use_flats = prefer_flats_for_key(new_key) if (key_override or report.key) else song.use_flats

    diatonic_pcs = scale_pcs_for_key(new_key)
    new_notes: list[NoteEvent] = []
    for n in song.notes:
        if "bend" in n.techs and n.bend_val >= MIN_BEND_VAL:
            role = "color"
        elif (n.midi % 12) not in diatonic_pcs:
            role = "chromatic"
        else:
            role = "chord"
        new_notes.append(
            replace(
                n,
                role=role,
                pitch_name=midi_to_pitch_name(n.midi, use_flats=new_use_flats),
            )
        )

    new_tuning_strings = tuning_string_labels(song.tuning_by_str, use_flats=new_use_flats)
    new_tuning_events = [
        {
            **tev,
            "tuning_strings": tuning_string_labels(
                tev.get("tuning_by_str") or song.tuning_by_str,
                use_flats=new_use_flats,
            ),
        }
        for tev in (song.tuning_events or [])
    ]

    return replace(
        song,
        title=new_title,
        artist=new_artist,
        key_label=new_key,
        use_flats=new_use_flats,
        tuning_strings=new_tuning_strings,
        tuning_events=new_tuning_events,
        phrases=list(report.phrases),
        notes=new_notes,
    )


def format_tab_summary(song: SongData) -> str:
    """
    Convert a parsed SongData into a compact, token-efficient plain-text bar-by-bar summary
    designed for DeepSeek and other lightweight LLMs.
    """
    lines: list[str] = [
        f"Title: {song.title}",
        f"Artist: {song.artist or 'Unknown'}",
        f"Key: {song.key_label} | Tempo: {int(round(song.bpm))} BPM | Tuning: {song.tuning_name} ({' '.join(reversed(song.tuning_strings))})",
        f"Total Bars: {len(song.bars)} | Duration: {song.clip_duration:.2f}s | Notes: {len(song.notes)}",
        "",
        "Bars:",
    ]

    notes_by_bar: dict[int, list[NoteEvent]] = {}
    for n in song.notes:
        notes_by_bar.setdefault(n.bar, []).append(n)

    def _fmt_beat_lbl(bar_ev: BarEvent, ev_q: float) -> str:
        b_num_f = 1.0 + (float(ev_q) - float(bar_ev.q0)) / _bar_beat_unit_q(bar_ev)
        if abs(b_num_f - round(b_num_f)) < 0.05:
            return f"b{int(round(b_num_f))}"
        return f"b{b_num_f:.2g}"

    last_chord: str | None = None
    for b in song.bars:
        b_notes = [n for n in notes_by_bar.get(b.bar, []) if not n.dead]
        evs = sorted(
            [ev for ev in (b.chord_events or []) if ev.get("chord") and float(ev.get("q", b.q0)) < b.q1 - 1e-6],
            key=lambda e: float(e["q"]),
        )
        has_late_first = bool(evs) and float(evs[0]["q"]) > b.q0 + 1e-4
        if len(evs) >= 2 or has_late_first:
            parts: list[str] = []
            if has_late_first:
                carry = last_chord or song.key_label or "C"
                parts.append(f"{carry}(b1)")
            for ev in evs:
                parts.append(f"{ev['chord']}({_fmt_beat_lbl(b, float(ev['q']))})")
            chord_part = f" [Chords: {' -> '.join(parts)}]"
            last_chord = str(evs[-1]["chord"])
        elif evs:
            chord_part = f" [Chord: {evs[0]['chord']}]"
            last_chord = str(evs[0]["chord"])
        elif b.chord_hint:
            chord_part = f" [Chord: {b.chord_hint}]"
            last_chord = b.chord_hint
        else:
            chord_part = ""
        # Annotate mid-song tuning switches on the bar where the new tuning takes effect
        tuning_part = ""
        if len(song.tuning_events) > 1:
            for tev in song.tuning_events[1:]:
                tq = float(tev.get("q", -1.0))
                if b.q0 - 1e-6 <= tq < b.q1 - 1e-6:
                    t_name = str(tev.get("tuning_name") or "Custom Tuning")
                    t_strs = " ".join(reversed(list(tev.get("tuning_strings") or [])))
                    tuning_part = f" [Tuning: {t_name} ({t_strs})]"
                    break
        header = f"Bar {b.bar:02d} ({b.time_sig}, {b.t0:.2f}s-{b.t1:.2f}s){chord_part}{tuning_part}:"
        if not b_notes:
            lines.append(f"{header} (rest)")
            continue

        # Group simultaneous onset notes (dyads / triads / chords) inside brackets `[S1F10(D5)+S2F10(A4)]`
        groups: list[list[NoteEvent]] = []
        for n in b_notes:
            if groups and abs(float(n.q0) - float(groups[-1][0].q0)) <= 1e-4:
                groups[-1].append(n)
            else:
                groups.append([n])

        def _fmt_note_tok(n: NoteEvent) -> str:
            tags: list[str] = []
            if "bend" in n.techs:
                semi = bend_semitones(n.bend_val)
                if semi >= 1:
                    tags.append(f"bend+{semi}st")
                else:
                    st_b = bend_steps(n.bend_val)
                    if st_b > 0.0:
                        tags.append(f"bend+{st_b:g}step")
            if "vibrato" in n.techs:
                tags.append("vib")
            if "slide" in n.techs:
                tags.append("sl")
            if n.tap:
                tags.append("tap")
            elif n.hp_orig:
                tags.append("hp")
            if n.tuplet > 1:
                if n.tuplet_normal is not None and n.tuplet_normal > 0:
                    tags.append(f"tuplet{n.tuplet}:{n.tuplet_normal}")
                else:
                    tags.append(f"tuplet{n.tuplet}")
            if n.whammy:
                tags.append(f"whammy({n.whammy.get('dest_semi', 0):+.1f}st)")
            tag_s = f"[{','.join(tags)}]" if tags else ""
            return f"S{n.string}F{n.fret}({n.pitch_name}){tag_s}"

        tokens: list[str] = []
        for grp in groups:
            if len(grp) == 1:
                tokens.append(_fmt_note_tok(grp[0]))
            else:
                ordered = sorted(grp, key=lambda x: (x.string, x.fret))
                tokens.append("[" + "+".join(_fmt_note_tok(x) for x in ordered) + "]")
        lines.append(f"{header} " + " ".join(tokens))

    return "\n".join(lines) + "\n"
