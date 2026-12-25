"""SyncPoint & tempo alignment engine with generic ritardando curves and audio extraction."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from guitar_solo_visualizer.config import RitardandoSegment


def _integrate_bpm_segment(a: float, b: float, ba: float, bb: float) -> float:
    """
    Exact analytical integral of `dt = 60 / BPM(q) dq` over `[a, b]` when BPM varies linearly
    from `ba` at `a` to `bb` at `b`:
      ∫ 60 / BPM(q) dq = 60 * (b - a) * ln(bb / ba) / (bb - ba)   (if bb != ba)
                       = 60 * (b - a) / ba                       (if bb == ba)
    """
    dq = b - a
    if dq <= 1e-12:
        return 0.0
    ba_c = max(1.0, float(ba))
    bb_c = max(1.0, float(bb))
    if abs(bb_c - ba_c) < 1e-6:
        return dq * (60.0 / ba_c)
    return (60.0 * dq / (bb_c - ba_c)) * math.log(bb_c / ba_c)


class TempoMap:
    """
    Maps musical quarter-note positions `q` -> audio clip seconds `t`.

    Priority:
    1. GP8 SyncPoints (with `-FramePadding` already subtracted from `FrameOffset`) inside `[first_sync_q, last_sync_q]`.
    2. Score tempo automations (`tempo_events` step changes + `tempo_ramps` from `<Linear>true</Linear>`),
       actively integrated both when no SyncPoints exist AND strictly after `last_sync_q` (anchored at `last_sync_t`).
    3. Optional user-configured `ritardando` overrides (taking precedence on overlapping beat ranges).
    """

    def __init__(
        self,
        sync_points: list[dict[str, Any]] | None = None,
        tempo_events: list[tuple[float, float]] | None = None,
        tempo_ramps: list[RitardandoSegment] | None = None,
        default_bpm: float = 120.0,
        audio_offset: float = 0.0,
        trim_start: float = 0.0,
        ritardando: list[RitardandoSegment] | None = None,
        tempo_scale: float = 1.0,
        bar_anchors: list[tuple[float, float]] | None = None,
    ):
        self.sync_points = sorted(sync_points or [], key=lambda x: float(x["q"]))
        self.tempo_events = sorted(tempo_events or [], key=lambda x: float(x[0]))
        self.default_bpm = float(default_bpm) if default_bpm > 0 else 120.0
        if not self.tempo_events:
            self.tempo_events = [(0.0, self.default_bpm)]
        self.audio_offset = float(audio_offset)
        self.trim_start = float(trim_start)
        ts = float(tempo_scale)
        if not math.isfinite(ts) or ts <= 0.0:
            raise ValueError(f"tempo_scale must be finite and > 0, got {tempo_scale!r}.")
        self.tempo_scale = ts
        self.bar_anchors = sorted(
            [(float(q), float(t_sec)) for q, t_sec in (bar_anchors or [])],
            key=lambda x: x[0],
        )
        self.tempo_ramps = sorted(tempo_ramps or [], key=lambda s: float(s.q_start))
        self.ritardando = sorted(ritardando or [], key=lambda s: float(s.q_start))

        # Precompute cumulative anchor times for pure step tempo_events (used as fast baseline)
        self._tempo_anchors: list[tuple[float, float, float]] = []  # (q, t_sec, bpm)
        cur_t = 0.0
        prev_q, prev_bpm = self.tempo_events[0]
        if prev_q > 0.0:
            cur_t = prev_q * (60.0 / self.default_bpm)
        self._tempo_anchors.append((prev_q, cur_t, prev_bpm))
        for q, bpm in self.tempo_events[1:]:
            dq = max(0.0, q - prev_q)
            cur_t += dq * (60.0 / max(1e-3, prev_bpm))
            self._tempo_anchors.append((q, cur_t, bpm))
            prev_q, prev_bpm = q, bpm

    def _active_ramp(self, mid_q: float, *, include_score_ramps: bool) -> RitardandoSegment | None:
        # Explicit user ritardando takes precedence over score-derived ramps
        for seg in self.ritardando:
            if seg.q_start <= mid_q <= seg.q_end and seg.q_end > seg.q_start:
                return seg
        if include_score_ramps:
            for seg in self.tempo_ramps:
                if seg.q_start <= mid_q <= seg.q_end and seg.q_end > seg.q_start:
                    return seg
        return None

    def _integrate_tempo_span(
        self,
        q_start: float,
        q_end: float,
        init_bpm: float,
        *,
        include_score_ramps: bool = True,
    ) -> float:
        """
        Integrate exact seconds over `[q_start, q_end]` respecting all `tempo_events`,
        `tempo_ramps` (when `include_score_ramps=True`), and `ritardando` segments.
        """
        if q_end <= q_start + 1e-12:
            return 0.0

        active_ramps = list(self.ritardando) + (list(self.tempo_ramps) if include_score_ramps else [])

        # Collect explicit step tempo events at or within [q_start, q_end]
        ev_map: dict[float, float] = {}
        for eq, ebpm in self.tempo_events:
            if q_start - 1e-9 <= eq <= q_end + 1e-9:
                ev_map[float(eq)] = float(ebpm)

        pts_set: set[float] = {float(q_start), float(q_end)}
        for eq in ev_map:
            if q_start < eq < q_end:
                pts_set.add(eq)
        for seg in active_ramps:
            if q_start < seg.q_start < q_end:
                pts_set.add(float(seg.q_start))
            if q_start < seg.q_end < q_end:
                pts_set.add(float(seg.q_end))
        pts = sorted(pts_set)

        cur_bpm = float(init_bpm)
        t_acc = 0.0

        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            if b <= a + 1e-12:
                continue

            # Explicit tempo event at `a` updates current constant tempo
            for eq, ebpm in ev_map.items():
                if abs(eq - a) < 1e-9:
                    cur_bpm = ebpm
                    break

            mid = 0.5 * (a + b)
            seg = self._active_ramp(mid, include_score_ramps=include_score_ramps)
            if seg is not None:
                span = max(1e-9, seg.q_end - seg.q_start)
                b0 = max(1.0, float(seg.bpm_start))
                b1 = max(1.0, float(seg.bpm_end))
                ba = max(1.0, b0 + (b1 - b0) * ((a - seg.q_start) / span))
                bb = max(1.0, b0 + (b1 - b0) * ((b - seg.q_start) / span))
                t_acc += _integrate_bpm_segment(a, b, ba, bb)
                cur_bpm = bb
            else:
                t_acc += (b - a) * (60.0 / max(1e-3, cur_bpm))

        return t_acc

    def _sync_base_q_to_sec(self, q: float) -> float:
        """Pure SyncPoint linear interpolation inside `[sp[0].q, sp[-1].q]` (plus pre-first extrapolation)."""
        sp0 = self.sync_points[0]
        if q <= float(sp0["q"]):
            bpm0 = float(sp0.get("mod_bpm") or self.default_bpm)
            return float(sp0["t_sec"]) + (q - float(sp0["q"])) * (60.0 / max(1e-3, bpm0))

        for i in range(len(self.sync_points) - 1):
            a, b = self.sync_points[i], self.sync_points[i + 1]
            qa, qb = float(a["q"]), float(b["q"])
            if qa <= q <= qb and qb > qa:
                u = (q - qa) / (qb - qa)
                return float(a["t_sec"]) + u * (float(b["t_sec"]) - float(a["t_sec"]))

        last = self.sync_points[-1]
        bpm_tail = float(last.get("mod_bpm") or self.default_bpm)
        return float(last["t_sec"]) + (q - float(last["q"])) * (60.0 / max(1e-3, bpm_tail))

    def _eval_with_sync_points(self, q: float) -> float:
        """
        Evaluate exact seconds when SyncPoints exist:
        - Inside `[sp[0].q, sp[-1].q]`: respect SyncPoint audio calibration (with explicit user ritardando overrides).
        - After `sp[-1].q`: anchor strictly at `last_sync_t` and integrate ALL score tempo automations
          (step changes + `<Linear>` ramps) and user ritardando segments with exact analytical precision!
        """
        sp_first = self.sync_points[0]
        sp_last = self.sync_points[-1]
        q_first = float(sp_first["q"])
        q_last = float(sp_last["q"])

        if q <= q_first:
            return self._sync_base_q_to_sec(q)

        # Evaluate time up to min(q, q_last) inside SyncPoint span
        q_in = min(float(q), q_last)
        if not self.ritardando:
            t_in = self._sync_base_q_to_sec(q_in)
        else:
            # Piecewise over [q_first, q_in] combining SyncPoints and explicit user ritardando overrides
            sp_map = {float(sp["q"]): float(sp.get("mod_bpm") or self.default_bpm) for sp in self.sync_points}
            pts_set: set[float] = {q_first, q_in}
            for eq in sp_map:
                if q_first < eq < q_in:
                    pts_set.add(eq)
            for seg in self.ritardando:
                if q_first < seg.q_start < q_in:
                    pts_set.add(float(seg.q_start))
                if q_first < seg.q_end < q_in:
                    pts_set.add(float(seg.q_end))
            pts = sorted(pts_set)
            t_in = float(sp_first["t_sec"])
            cur_bpm = float(sp_first.get("mod_bpm") or self.default_bpm)
            overridden = False
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                if b <= a + 1e-12:
                    continue
                for eq, ebpm in sp_map.items():
                    if abs(eq - a) < 1e-9:
                        cur_bpm = ebpm
                        overridden = False
                        break
                seg = self._active_ramp(0.5 * (a + b), include_score_ramps=False)
                if seg is not None:
                    span = max(1e-9, seg.q_end - seg.q_start)
                    b0 = max(1.0, float(seg.bpm_start))
                    b1 = max(1.0, float(seg.bpm_end))
                    ba = max(1.0, b0 + (b1 - b0) * ((a - seg.q_start) / span))
                    bb = max(1.0, b0 + (b1 - b0) * ((b - seg.q_start) / span))
                    t_in += _integrate_bpm_segment(a, b, ba, bb)
                    cur_bpm = bb
                    overridden = True
                elif not overridden:
                    t_in += self._sync_base_q_to_sec(b) - self._sync_base_q_to_sec(a)
                else:
                    t_in += (b - a) * (60.0 / max(1e-3, cur_bpm))

        if q <= q_last + 1e-12:
            return t_in

        # Post-last-SyncPoint exact integration starting seamlessly from (q_last, t_in)!
        # Determine starting BPM at q_last: prefer last SyncPoint's mod_bpm unless an explicit
        # score tempo event occurs right at q_last (handled inside _integrate_tempo_span).
        init_tail_bpm = float(sp_last.get("mod_bpm") or self.default_bpm)
        # If there was a tempo event strictly before q_last and no SyncPoint mod_bpm override, still honor mod_bpm
        return t_in + self._integrate_tempo_span(q_last, float(q), init_tail_bpm, include_score_ramps=True)

    def _eval_without_sync_points(self, q: float) -> float:
        q0_first, t0_first, bpm0_first = self._tempo_anchors[0]
        if q <= 0.0:
            return q * (60.0 / max(1e-3, bpm0_first if q0_first <= 0.0 else self.default_bpm))
        init_bpm = bpm0_first if q0_first <= 0.0 else self.default_bpm
        return self._integrate_tempo_span(0.0, float(q), init_bpm, include_score_ramps=True)

    def _eval_base_raw(self, q: float) -> float:
        t_raw = self._eval_with_sync_points(q) if self.sync_points else self._eval_without_sync_points(q)
        return t_raw / self.tempo_scale

    def _eval_with_bar_anchors(self, q: float) -> float:
        """Piecewise-linear anchor mapping `(q -> audio_sec)` with tempo-scaled extrapolation outside anchor span."""
        anchors = self.bar_anchors
        if len(anchors) == 1:
            q0_a, t0_a = anchors[0]
            return t0_a + (self._eval_base_raw(q) - self._eval_base_raw(q0_a))
        if q <= anchors[0][0]:
            q0_a, t0_a = anchors[0]
            return t0_a + (self._eval_base_raw(q) - self._eval_base_raw(q0_a))
        for i in range(len(anchors) - 1):
            qa, ta = anchors[i]
            qb, tb = anchors[i + 1]
            if qa <= q <= qb and qb > qa:
                u = (q - qa) / (qb - qa)
                return ta + u * (tb - ta)
        qn_a, tn_a = anchors[-1]
        return tn_a + (self._eval_base_raw(q) - self._eval_base_raw(qn_a))

    def q_to_clip_t(self, q: float) -> float:
        if self.bar_anchors:
            # Explicit bar_anchors already specify absolute audio seconds (audio_offset still shifts globally if set)
            return self._eval_with_bar_anchors(q) + self.audio_offset - self.trim_start
        return self._eval_base_raw(q) + self.audio_offset - self.trim_start


def probe_media_duration(media_path: str | Path) -> float:
    """Return media duration in seconds using ffprobe."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        stderr=subprocess.PIPE,
    ).decode("utf-8", errors="ignore").strip()
    return float(out)


def probe_video_stream(video_path: str | Path) -> dict[str, Any]:
    """Probe width, height, fps, and audio presence of a video file via ffprobe."""
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            str(video_path),
        ],
        stderr=subprocess.PIPE,
    ).decode("utf-8", errors="ignore")
    info = json.loads(raw)
    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in: {video_path}")
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "has_audio": a_stream is not None,
        "duration": float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0),
    }


def ensure_audio_wav(
    video_path: str | Path,
    audio_path: str | Path | None,
    trim_start: float = 0.0,
    trim_end: float | None = None,
    temp_dir: str | Path | None = None,
) -> tuple[Path, bool]:
    """
    Ensure a 48kHz stereo PCM WAV exists for RMS metering and final muxing.
    If `audio_path` is omitted, extracts the audio track from `video_path` (or generates silence if video has no audio).
    Returns `(wav_path, is_temporary)`.
    """
    src = Path(audio_path) if audio_path else Path(video_path)
    out_dir = Path(temp_dir) if temp_dir else Path(tempfile.mkdtemp(prefix="gsv_audio_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "synced_audio.wav"

    has_audio = True
    if not audio_path:
        vinfo = probe_video_stream(video_path)
        has_audio = bool(vinfo["has_audio"])

    def _write_silence_wav(dur_sec: float) -> None:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000:cl=stereo",
                "-t",
                f"{max(0.05, dur_sec):.6f}",
                "-acodec",
                "pcm_s16le",
                str(out_wav),
            ],
            check=True,
        )

    if not has_audio:
        # Video-only fallback: generate silent WAV matching video duration
        dur = (trim_end - trim_start) if trim_end is not None else max(1.0, probe_media_duration(video_path) - trim_start)
        _write_silence_wav(dur)
        return out_wav, True

    cmd = ["ffmpeg", "-y", "-v", "error"]
    if trim_start > 1e-6:
        cmd.extend(["-ss", f"{trim_start:.6f}"])
    if trim_end is not None:
        cmd.extend(["-to", f"{trim_end:.6f}"])
    cmd.extend(["-i", str(src), "-vn", "-acodec", "pcm_s16le", "-ar", "48000", "-ac", "2", str(out_wav)])
    subprocess.run(cmd, check=True)

    # Guard against trim_start past audio EOF yielding an empty/0-sample WAV header
    extracted_ok = False
    if out_wav.is_file() and out_wav.stat().st_size > 128:
        try:
            if probe_media_duration(out_wav) > 1e-4:
                extracted_ok = True
        except Exception:
            extracted_ok = False
    if not extracted_ok:
        fallback_dur = (
            max(0.05, float(trim_end) - float(trim_start))
            if trim_end is not None
            else 0.5
        )
        _write_silence_wav(fallback_dur)
    return out_wav, True


def apply_sync_calibration_to_song(
    song: Any,
    *,
    bar_anchors: dict[int, float] | None = None,
    tempo_scale: float = 1.0,
) -> Any:
    """
    Non-mutatingly re-time a parsed `SongData` when `bar_anchors` (1-indexed bar -> audio sec)
    or `tempo_scale != 1.0` are configured, updating all BarEvents, NoteEvents, and tuning_events.
    """
    anchors_dict = bar_anchors or {}
    scale = float(tempo_scale)
    if (not anchors_dict) and abs(scale - 1.0) <= 1e-9:
        return song
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"sync.tempo_scale must be finite and > 0, got {tempo_scale!r}.")

    from dataclasses import replace

    bar_q0_by_num = {int(b.bar): float(b.q0) for b in (song.bars or [])}
    anchor_pairs: list[tuple[float, float]] = []
    for b_num, t_sec in sorted(anchors_dict.items()):
        b_i = int(b_num)
        if b_i not in bar_q0_by_num:
            raise ValueError(
                f"sync.bar_anchors references bar {b_i}, but score has bars 1..{len(song.bars)}."
            )
        anchor_pairs.append((bar_q0_by_num[b_i], float(t_sec)))

    old_tm = song.tempo_map
    new_tm = TempoMap(
        sync_points=list(old_tm.sync_points) if old_tm is not None else list(song.sync_points),
        tempo_events=list(old_tm.tempo_events) if old_tm is not None else list(song.tempo_events),
        tempo_ramps=list(old_tm.tempo_ramps) if old_tm is not None else list(song.tempo_ramps),
        default_bpm=float(old_tm.default_bpm) if old_tm is not None else float(song.bpm),
        audio_offset=float(old_tm.audio_offset) if old_tm is not None else 0.0,
        trim_start=float(old_tm.trim_start) if old_tm is not None else 0.0,
        ritardando=list(old_tm.ritardando) if old_tm is not None else [],
        tempo_scale=scale,
        bar_anchors=anchor_pairs,
    )

    new_bars = [
        replace(
            b,
            t0=float(new_tm.q_to_clip_t(b.q0)),
            t1=float(new_tm.q_to_clip_t(b.q1)),
        )
        for b in song.bars
    ]
    new_notes = [
        replace(
            n,
            t0=float(new_tm.q_to_clip_t(n.q0)),
            t1=float(new_tm.q_to_clip_t(n.q1)),
        )
        for n in song.notes
    ]
    new_tuning_events = [
        {**tev, "t": float(new_tm.q_to_clip_t(float(tev.get("q", 0.0))))}
        for tev in (song.tuning_events or [])
    ]
    new_dur = max(
        (new_bars[-1].t1 if new_bars else 0.0),
        max((n.t1 for n in new_notes), default=0.0),
    )
    return replace(
        song,
        bars=new_bars,
        notes=new_notes,
        tuning_events=new_tuning_events,
        tempo_map=new_tm,
        clip_duration=max(0.05, float(new_dur)),
    )
