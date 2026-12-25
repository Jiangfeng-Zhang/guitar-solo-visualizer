"""Automatic intro/outro audio-to-tab alignment, tail drift detection, and confidence diagnostics.

Pure Python + NumPy + FFmpeg (8kHz mono PCM, `nice -n 15 -threads 2`) — zero heavy audio ML dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

from guitar_solo_visualizer.models import SongData


@dataclass
class AutoSyncResult:
    audio_offset: float
    trim_start: float
    trim_end: float | None
    estimated_tempo_scale: float
    drift_ms: float
    section_errors_ms: dict[str, float]
    confidence: str  # "high" | "medium" | "low"
    correlation_score: float
    audio_duration: float
    score_duration: float
    duration_diff_pct: float
    active_audio_start: float
    active_audio_end: float
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audio_offset": round(self.audio_offset, 4),
            "trim_start": round(self.trim_start, 4),
            "trim_end": round(self.trim_end, 4) if self.trim_end is not None else None,
            "estimated_tempo_scale": round(self.estimated_tempo_scale, 4),
            "drift_ms": round(self.drift_ms, 2),
            "section_errors_ms": {k: round(v, 2) for k, v in self.section_errors_ms.items()},
            "confidence": self.confidence,
            "correlation_score": round(self.correlation_score, 4),
            "audio_duration": round(self.audio_duration, 3),
            "score_duration": round(self.score_duration, 3),
            "duration_diff_pct": round(self.duration_diff_pct, 2),
            "active_audio_start": round(self.active_audio_start, 3),
            "active_audio_end": round(self.active_audio_end, 3),
            "warnings": list(self.warnings),
        }


def preflight_check_inputs(
    *,
    video: str | Path | None = None,
    tab: str | Path | None = None,
    audio: str | Path | None = None,
    analysis: str | Path | None = None,
    require_ffmpeg: bool = True,
) -> None:
    """Fail fast with clear human-readable diagnostics before invoking FFmpeg or parsers."""
    if require_ffmpeg:
        missing_bins = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
        if missing_bins:
            raise RuntimeError(
                f"Required media tool(s) not found on PATH: {', '.join(missing_bins)}. "
                "Please install FFmpeg and run `gsv doctor` to verify your environment."
            )

    for label, raw in (("Video", video), ("Tab", tab), ("Audio", audio), ("Analysis", analysis)):
        if raw is None or str(raw).strip() == "":
            continue
        p = Path(raw).expanduser()
        if not p.is_file():
            raise FileNotFoundError(
                f"{label} file not found: {p}. Please check the file path and try again."
            )


def _extract_mono_pcm_8k(media_path: str | Path, sample_rate: int = 8000) -> np.ndarray:
    """Decode audio stream to float32 mono PCM at 8kHz using low-priority FFmpeg (`-threads 2`)."""
    preflight_check_inputs(audio=media_path, require_ffmpeg=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(media_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "15", *cmd]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"FFmpeg failed to extract audio from {Path(media_path).name}: {err or 'no audio stream'}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return samples


def _compute_audio_envelopes(samples: np.ndarray, sr: int = 8000, hop_sec: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Compute 100Hz RMS energy envelope and positive energy-flux + spectral-flux onset envelope."""
    hop = max(1, int(round(sr * hop_sec)))
    win = hop * 2
    n_samples = len(samples)
    if n_samples < win:
        return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)

    n_frames = 1 + (n_samples - win) // hop
    # Strided framing (zero-copy view)
    strides = (samples.strides[0] * hop, samples.strides[0])
    frames = np.lib.stride_tricks.as_strided(samples, shape=(n_frames, win), strides=strides)

    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12).astype(np.float32)

    # Half-wave rectified log-magnitude spectral flux (captures plucked guitar transients even over sustain)
    hann = np.hanning(win).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * hann[None, :], axis=1))
    log_spec = np.log1p(10.0 * spec)
    flux = np.zeros(n_frames, dtype=np.float32)
    if n_frames > 1:
        diff = np.maximum(0.0, log_spec[1:] - log_spec[:-1])
        flux[1:] = diff.mean(axis=1)

    # Combine energy jump + spectral flux into a clean onset strength curve
    rms_diff = np.zeros(n_frames, dtype=np.float32)
    if n_frames > 1:
        rms_diff[1:] = np.maximum(0.0, rms[1:] - rms[:-1])

    f_max = float(flux.max()) or 1.0
    r_max = float(rms_diff.max()) or 1.0
    onset = 0.65 * (flux / f_max) + 0.35 * (rms_diff / r_max)

    # Light Gaussian smoothing (sigma=1.5 frames = 15ms) for robust cross-correlation
    k_idx = np.arange(-4, 5, dtype=np.float32)
    kernel = np.exp(-0.5 * (k_idx / 1.5) ** 2)
    kernel /= float(kernel.sum())
    onset_smooth = np.convolve(onset, kernel, mode="same").astype(np.float32)
    return rms, onset_smooth


def _detect_active_audio_bounds(rms: np.ndarray, hop_sec: float = 0.01) -> tuple[float, float]:
    """Detect active playing start/end seconds using adaptive noise-floor gating."""
    if len(rms) <= 1:
        return 0.0, 0.0
    peak = float(np.max(rms))
    if peak <= 1e-6:
        return 0.0, len(rms) * hop_sec

    p15 = float(np.percentile(rms, 15))
    thresh = max(0.025 * peak, min(0.22 * peak, p15 * 3.5 + 0.008 * peak))
    above = rms >= thresh

    # Require at least 3 consecutive frames (30ms) to ignore isolated clicks
    start_idx = 0
    for i in range(len(above) - 2):
        if above[i] and above[i + 1] and above[i + 2]:
            start_idx = i
            break
    else:
        nz = np.flatnonzero(above)
        start_idx = int(nz[0]) if len(nz) else 0

    end_idx = len(above) - 1
    for i in range(len(above) - 1, 1, -1):
        if above[i] and above[i - 1] and above[i - 2]:
            end_idx = i
            break
    else:
        nz = np.flatnonzero(above)
        end_idx = int(nz[-1]) if len(nz) else (len(above) - 1)

    return start_idx * hop_sec, min(len(rms) * hop_sec, (end_idx + 1) * hop_sec)


def _build_score_onset_envelope(
    note_times: list[float],
    total_len: int,
    hop_sec: float = 0.01,
    tempo_scale: float = 1.0,
) -> np.ndarray:
    """Build a Gaussian-smoothed onset impulse curve from unique score note attack times."""
    env = np.zeros(max(1, total_len), dtype=np.float32)
    if not note_times:
        return env
    scale = max(0.25, float(tempo_scale))
    t0_ref = note_times[0]
    for nt in note_times:
        t_scaled = t0_ref + (nt - t0_ref) / scale
        idx = int(round(t_scaled / hop_sec))
        if 0 <= idx < len(env):
            env[idx] = 1.0
    k_idx = np.arange(-5, 6, dtype=np.float32)
    kernel = np.exp(-0.5 * (k_idx / 2.2) ** 2)
    kernel /= float(kernel.max())
    return np.convolve(env, kernel, mode="same").astype(np.float32)


def _best_shift_xcorr(
    audio_env: np.ndarray,
    score_env: np.ndarray,
    hop_sec: float,
    min_shift_sec: float,
    max_shift_sec: float,
) -> tuple[float, float]:
    """Find shift `delta` (audio_t = score_t + delta) maximizing normalized correlation via FFT."""
    n_a = len(audio_env)
    n_s = len(score_env)
    if n_a < 5 or n_s < 5 or float(np.sum(audio_env * audio_env)) <= 1e-12 or float(np.sum(score_env * score_env)) <= 1e-12:
        return 0.0, 0.0

    # Zero-mean positive-clamped emphasis helps avoid constant-offset bias while preserving pulse alignment
    a_sig = audio_env - float(np.mean(audio_env)) * 0.35
    s_sig = score_env - float(np.mean(score_env)) * 0.35

    n_fft = 1 << int(math.ceil(math.log2(n_a + n_s)))
    fa = np.fft.rfft(a_sig, n=n_fft)
    fs = np.fft.rfft(s_sig, n=n_fft)
    cc = np.fft.irfft(fa * np.conj(fs), n=n_fft)

    # Energy normalization over overlapping support
    a_sq_cum = np.concatenate(([0.0], np.cumsum(audio_env.astype(np.float64) ** 2)))
    s_energy = float(np.sum(score_env.astype(np.float64) ** 2))

    min_k = int(math.floor(min_shift_sec / hop_sec))
    max_k = int(math.ceil(max_shift_sec / hop_sec))

    best_k = 0
    best_score = -1.0
    for k in range(min_k, max_k + 1):
        # Overlap in audio indices: [max(0, k), min(n_a, k + n_s))
        lo_a = max(0, k)
        hi_a = min(n_a, k + n_s)
        if hi_a - lo_a < max(10, int(0.35 * min(n_a, n_s))):
            continue
        raw_c = float(cc[k % n_fft])
        a_e = float(a_sq_cum[hi_a] - a_sq_cum[lo_a])
        denom = math.sqrt(max(1e-12, a_e * s_energy))
        norm_c = raw_c / denom
        if norm_c > best_score:
            best_score = norm_c
            best_k = k

    return best_k * hop_sec, max(0.0, min(1.0, best_score))


def _measure_section_errors(
    onset_env: np.ndarray,
    note_times: list[float],
    audio_offset: float,
    hop_sec: float = 0.01,
    window_sec: float = 0.16,
) -> tuple[dict[str, float], float, float]:
    """Measure signed onset errors (ms) across head/mid/tail thirds, tail-head drift, and tempo scale."""
    if not note_times or len(onset_env) < 5:
        return {"head": 0.0, "mid": 0.0, "tail": 0.0}, 0.0, 1.0

    t_first = note_times[0]
    t_last = note_times[-1]
    span = max(1e-3, t_last - t_first)
    win_k = max(2, int(round(window_sec / hop_sec)))
    env_max = float(np.max(onset_env)) or 1.0

    buckets: dict[str, list[float]] = {"head": [], "mid": [], "tail": []}
    for nt in note_times:
        u = (nt - t_first) / span
        sec_key = "head" if u < (1.0 / 3.0) else ("mid" if u < (2.0 / 3.0) else "tail")
        exp_t = nt + audio_offset
        c_idx = int(round(exp_t / hop_sec))
        lo = max(0, c_idx - win_k)
        hi = min(len(onset_env), c_idx + win_k + 1)
        if hi <= lo:
            continue
        seg = onset_env[lo:hi]
        pk_rel = int(np.argmax(seg))
        if float(seg[pk_rel]) < 0.08 * env_max:
            continue
        obs_t = (lo + pk_rel) * hop_sec
        buckets[sec_key].append((obs_t - exp_t) * 1000.0)

    medians = {
        k: (float(np.median(v)) if v else 0.0)
        for k, v in buckets.items()
    }
    drift_ms = medians["tail"] - medians["head"]
    # Approximate tempo ratio from head-to-tail drift over 2/3 of the note span
    eff_span = max(1.0, span * (2.0 / 3.0))
    est_scale = 1.0 / max(0.5, 1.0 + (drift_ms / 1000.0) / eff_span)
    est_scale = max(0.80, min(1.25, est_scale))
    return medians, drift_ms, est_scale


def auto_align_audio_to_song(
    media_path: str | Path,
    song: SongData,
    *,
    language: str = "zh",
) -> AutoSyncResult:
    """
    Automatically align a live performance video/audio track to a parsed `SongData`:
    1. Detects active playing boundaries (intro silence + tail silence);
    2. Cross-correlates 100Hz spectral/energy-flux onset envelope against score note attacks;
    3. Verifies head/mid/tail onset consistency to estimate drift & tempo scale;
    4. Returns explicit `high | medium | low` confidence and actionable warnings.
    """
    hop_sec = 0.01
    sr = 8000
    samples = _extract_mono_pcm_8k(media_path, sample_rate=sr)
    audio_dur = len(samples) / float(sr) if len(samples) else 0.0

    live_notes = [n for n in song.notes if not n.dead]
    # Deduplicate simultaneous chord attacks into unique onset times (within 15ms)
    unique_onsets: list[float] = []
    for n in sorted(live_notes, key=lambda x: x.t0):
        if not unique_onsets or (n.t0 - unique_onsets[-1]) >= 0.015:
            unique_onsets.append(float(n.t0))

    score_first = unique_onsets[0] if unique_onsets else 0.0
    score_last = max((n.t1 for n in live_notes), default=song.clip_duration)
    score_dur = max(0.05, float(song.clip_duration))

    if len(samples) < 160 or not unique_onsets:
        warn = (
            "音频轨过短或乐谱无有效音符，无法自动对齐（置信度低），请先查看 3 帧预览并手动设置偏移。"
            if language == "zh"
            else "Audio track is too short or tab has no live notes; low sync confidence — inspect 3 preview frames and set audio_offset manually."
        )
        return AutoSyncResult(
            audio_offset=0.0,
            trim_start=0.0,
            trim_end=None,
            estimated_tempo_scale=1.0,
            drift_ms=0.0,
            section_errors_ms={"head": 0.0, "mid": 0.0, "tail": 0.0},
            confidence="low",
            correlation_score=0.0,
            audio_duration=audio_dur,
            score_duration=score_dur,
            duration_diff_pct=100.0,
            active_audio_start=0.0,
            active_audio_end=audio_dur,
            warnings=[warn],
        )

    rms, onset_env = _compute_audio_envelopes(samples, sr=sr, hop_sec=hop_sec)
    active_start, active_end = _detect_active_audio_bounds(rms, hop_sec=hop_sec)

    score_len_frames = max(10, int(math.ceil((score_last + 0.25) / hop_sec)))
    score_env = _build_score_onset_envelope(unique_onsets, score_len_frames, hop_sec=hop_sec, tempo_scale=1.0)

    # Search around natural intro anchor `active_start - score_first`, bounded sensibly to audio length
    anchor_guess = active_start - score_first
    min_shift = max(-4.0, anchor_guess - 3.0)
    max_shift = min(max(audio_dur - 0.5, anchor_guess + 3.0), max(anchor_guess + 6.0, audio_dur - score_last * 0.45))
    if max_shift < min_shift:
        min_shift, max_shift = -2.0, max(2.0, audio_dur)

    best_shift, best_corr = _best_shift_xcorr(onset_env, score_env, hop_sec, min_shift, max_shift)

    # Check if the raw active_start anchor gives a strong alignment when repeated patterns create ambiguity
    if abs(best_shift - anchor_guess) > 0.35:
        local_shift, local_corr = _best_shift_xcorr(
            onset_env,
            score_env,
            hop_sec,
            anchor_guess - 0.35,
            anchor_guess + 0.35,
        )
        if local_corr >= best_corr * 0.88 and local_corr >= 0.28:
            best_shift, best_corr = local_shift, local_corr

    # Measure head/mid/tail errors & drift
    sec_errs, drift_ms, est_scale = _measure_section_errors(onset_env, unique_onsets, best_shift, hop_sec=hop_sec)

    # Active playing duration comparison (robust to legitimate intro/outro silence!)
    active_span = max(0.05, active_end - active_start)
    score_span = max(0.05, score_last - score_first)
    dur_diff_pct = abs(active_span - score_span) / max(0.5, score_span) * 100.0

    # Recommend tail silence trim only when significant silence follows the finished solo
    expected_end = score_last + best_shift
    trim_end: float | None = None
    if audio_dur > expected_end + 1.2 and active_end <= expected_end + 1.0:
        cand_end = min(audio_dur, max(expected_end + 0.65, active_end + 0.35))
        if cand_end < audio_dur - 0.5 and cand_end > max(1.0, best_shift + 0.5):
            trim_end = round(cand_end, 3)

    # Classify confidence honestly
    warnings_list: list[str] = []
    if best_corr >= 0.40 and abs(drift_ms) <= 60.0 and dur_diff_pct <= 15.0:
        confidence = "high"
    elif best_corr >= 0.24 and abs(drift_ms) <= 120.0 and dur_diff_pct <= 22.0:
        confidence = "medium"
    else:
        confidence = "low"

    if dur_diff_pct > 15.0:
        warnings_list.append(
            f"有效演奏时长与谱面相差 {dur_diff_pct:.1f}%（音频有效段 {active_span:.2f}s vs 乐谱 {score_span:.2f}s），"
            "请确认谱子与视频是否为同一版本，或先查看 3 帧预览并设置 tempo_scale / bar_anchors。"
            if language == "zh"
            else f"Active playing duration differs from tab by {dur_diff_pct:.1f}% (audio {active_span:.2f}s vs tab {score_span:.2f}s); "
            "verify tab matches this recording or adjust tempo_scale / bar_anchors after inspecting 3 preview frames."
        )
    if abs(drift_ms) > 120.0:
        warnings_list.append(
            f"检测到尾段漂移 {drift_ms:+.0f}ms（估算速度倍率 {est_scale:.3f}x），"
            "建议查看 3 帧预检图并使用 `sync.tempo_scale` 或 `sync.bar_anchors` 做多点校正。"
            if language == "zh"
            else f"Detected tail drift of {drift_ms:+.0f}ms (estimated tempo_scale={est_scale:.3f}x); "
            "inspect the 3 preview frames and fine-tune with sync.tempo_scale or sync.bar_anchors."
        )
    if confidence == "low":
        warnings_list.append(
            f"自动对齐置信度偏低（相关性 {best_corr:.2f}），强烈建议先检查开头/中段/后段 3 帧预览图并微调前奏偏移（audio_offset）后再渲染成片。"
            if language == "zh"
            else f"Low auto-sync confidence (correlation={best_corr:.2f}); strongly inspect the 3 preview frames and fine-tune audio_offset before full render."
        )

    return AutoSyncResult(
        audio_offset=round(best_shift, 4),
        trim_start=0.0,
        trim_end=trim_end,
        estimated_tempo_scale=round(est_scale, 4),
        drift_ms=round(drift_ms, 2),
        section_errors_ms=sec_errs,
        confidence=confidence,
        correlation_score=round(best_corr, 4),
        audio_duration=round(audio_dur, 3),
        score_duration=round(score_dur, 3),
        duration_diff_pct=round(dur_diff_pct, 2),
        active_audio_start=round(active_start, 3),
        active_audio_end=round(active_end, 3),
        warnings=warnings_list,
    )
