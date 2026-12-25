"""Memory-safe FFmpeg camera frame extraction, JPEG RAM cache, single-frame fast seek, and audio RMS."""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from guitar_solo_visualizer.alignment.tempo import probe_media_duration

from .primitives import CAM_H, CAM_W, px_scale

_VIDEO_META_CACHE: dict[tuple[str, int, int], tuple[float, float]] = {}
_LAST_FRAME_CACHE: dict[tuple[str, int, int, float], bytes] = {}


def _file_sig(video_path: str | Path) -> tuple[str, int, int]:
    p = Path(video_path).expanduser().resolve()
    try:
        st = p.stat()
        return (str(p), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (str(p), 0, 0)


def _cached_video_meta(video_path: str | Path) -> tuple[float, float]:
    """Return cached `(duration_sec, source_fps)` for `video_path`."""
    key = _file_sig(video_path)
    cached = _VIDEO_META_CACHE.get(key)
    if cached is not None:
        return cached
    dur = 0.0
    fps = 30.0
    try:
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate,avg_frame_rate,duration:format=duration",
                "-of",
                "json",
                key[0],
            ],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore")
        info = json.loads(raw)
        streams = info.get("streams") or []
        fmt = info.get("format") or {}
        if streams:
            s0 = streams[0]
            for rk in ("avg_frame_rate", "r_frame_rate"):
                rate_s = str(s0.get(rk) or "").strip()
                if "/" in rate_s:
                    num_s, den_s = rate_s.split("/", 1)
                    num_v, den_v = float(num_s), float(den_s)
                    if den_v > 0.0 and num_v > 0.0:
                        fps = num_v / den_v
                        break
                elif rate_s:
                    v = float(rate_s)
                    if v > 0.0:
                        fps = v
                        break
            if s0.get("duration") is not None:
                dur = float(s0["duration"])
        if dur <= 0.0 and fmt.get("duration") is not None:
            dur = float(fmt["duration"])
    except Exception:
        pass
    if dur <= 0.0:
        try:
            dur = float(probe_media_duration(key[0]))
        except Exception:
            dur = 0.0
    fps = max(1.0, min(240.0, float(fps)))
    _VIDEO_META_CACHE[key] = (dur, fps)
    return dur, fps


def _cached_video_duration(video_path: str | Path) -> float:
    return _cached_video_meta(video_path)[0]


def _extract_true_last_frame(video_path: str | Path, scale: float) -> bytes:
    """
    Decode the tail of `video_path` all the way to EOF and return the exact last
    valid decoded frame as JPEG bytes (fixes 60fps streams where `duration - 0.06`
    would otherwise land 3-4 frames before the actual final frame).
    """
    sig = _file_sig(video_path)
    cache_key = (sig[0], sig[1], sig[2], round(float(scale), 4))
    cached = _LAST_FRAME_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cam_w_px, cam_h_px = px_scale(CAM_W, scale), px_scale(CAM_H, scale)
    vf = _aspect_fill_vf(cam_w_px, cam_h_px, fps=None)
    ff_threads = os.environ.get("GSV_FFMPEG_THREADS", "").strip()
    thread_args = ["-threads", ff_threads] if ff_threads.isdigit() else []
    frame_bytes = cam_w_px * cam_h_px * 3

    def _decode_last_chunk(use_sseof: bool) -> bytes | None:
        cmd = ["ffmpeg", "-v", "error", *thread_args]
        if use_sseof:
            cmd.extend(["-sseof", "-0.5"])
        cmd.extend([
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None and proc.stderr is not None
        last_chunk: bytes | None = None
        while True:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            last_chunk = chunk
        proc.stdout.close()
        proc.stderr.read()
        proc.wait()
        return last_chunk

    last_rgb = _decode_last_chunk(use_sseof=True)
    if last_rgb is None:
        last_rgb = _decode_last_chunk(use_sseof=False)
    if last_rgb is None:
        raise RuntimeError(f"Unable to extract last valid frame from video: {video_path}")

    im = Image.frombytes("RGB", (cam_w_px, cam_h_px), last_rgb)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=94, subsampling=0)
    jpg = buf.getvalue()
    _LAST_FRAME_CACHE[cache_key] = jpg
    return jpg


def _aspect_fill_vf(cam_w_px: int, cam_h_px: int, fps: int | None = None) -> str:
    """
    Universal aspect-fill center crop filter for ANY input resolution/aspect ratio
    (4K 16:9, 1080p, vertical 9:16, square, etc.) — zero hardcoded crop coordinates.
    """
    parts = [
        f"scale={cam_w_px}:{cam_h_px}:force_original_aspect_ratio=increase:flags=lanczos",
        "eq=contrast=1.03:saturation=1.04:brightness=0.00",
        "format=rgb24",
        f"crop={cam_w_px}:{cam_h_px}",
    ]
    if fps is not None:
        parts.append(f"fps={fps}")
    return ",".join(parts)


def compute_audio_rms(wav_path: str | Path, total_frames: int, fps: int) -> np.ndarray:
    """Compute normalized per-frame audio RMS envelope via FFmpeg float32 PCM pipe."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(wav_path), "-f", "f32le", "-ac", "1", "-ar", "48000", "pipe:1"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    sig = np.frombuffer(raw, dtype=np.float32)
    rms = np.zeros(max(1, total_frames), dtype=np.float32)
    hop = 48000.0 / max(1, fps)
    win = int(round(48000.0 / 30.0))
    for fi in range(total_frames):
        c = int(round(fi * hop))
        s0 = max(0, c - win // 2)
        s1 = min(len(sig), s0 + win)
        if s1 > s0:
            rms[fi] = float(np.sqrt(np.mean(sig[s0:s1] ** 2)))
    mx = float(np.max(rms)) if len(rms) else 1.0
    if mx > 1e-6:
        rms /= mx
    return rms


def load_single_cam_frame(video_path: str | Path, cam_t: float, scale: float) -> bytes:
    """Instant single-frame seek for fast `gsv preview` inspection (holds the true last decoded frame past EOF)."""
    cam_w_px, cam_h_px = px_scale(CAM_W, scale), px_scale(CAM_H, scale)
    vf = _aspect_fill_vf(cam_w_px, cam_h_px, fps=None)
    ff_threads = os.environ.get("GSV_FFMPEG_THREADS", "").strip()
    thread_args = ["-threads", ff_threads] if ff_threads.isdigit() else []

    dur, src_fps = _cached_video_meta(video_path)
    frame_dt = 1.0 / max(1.0, src_fps)
    seek_t = max(0.0, float(cam_t))
    # Dynamically clamp to the true final frame only at or past the last frame's start PTS
    if dur > 0.0 and seek_t >= dur - frame_dt - 1e-4:
        return _extract_true_last_frame(video_path, scale)

    def _extract_at(ts: float) -> bytes:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            *thread_args,
            "-ss",
            f"{max(0.0, ts):.6f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            vf,
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "2",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True)
        return res.stdout if res.returncode == 0 else b""

    data = _extract_at(seek_t)
    if not data and seek_t > 0.0:
        if dur > 0.0 and seek_t >= dur - 0.25:
            try:
                return _extract_true_last_frame(video_path, scale)
            except Exception:
                pass
        # Retry slightly earlier near keyframe boundary
        for backoff in (0.15, 0.40, 1.0):
            cand_t = max(0.0, seek_t - backoff)
            data = _extract_at(cand_t)
            if data:
                break
    if not data:
        data = _extract_at(0.0)
    if not data:
        raise RuntimeError(f"Unable to extract preview frame from video: {video_path}")
    return data


def load_live_cam_frames(
    video_path: str | Path,
    offset_sec: float,
    total_dur: float,
    scale: float,
    cam_fps: int = 30,
) -> tuple[list[bytes], int]:
    """
    Decode live camera video into a compact in-RAM JPEG byte stream cache.
    Prevents OOM on 2-minute+ 2K renders (~250 MB vs ~9.6 GB raw RGB24) and shares cleanly via COW on fork.
    Supports negative `offset_sec` (camera starts after audio) by safely freezing frame 0 across the lead-in gap.
    """
    cam_w_px, cam_h_px = px_scale(CAM_W, scale), px_scale(CAM_H, scale)
    vf = _aspect_fill_vf(cam_w_px, cam_h_px, fps=cam_fps)
    ff_threads = os.environ.get("GSV_FFMPEG_THREADS", "").strip()
    thread_args = ["-threads", ff_threads] if ff_threads.isdigit() else []

    lead_pad_frames = 0
    seek_sec = float(offset_sec)
    decode_dur = float(total_dur) + 0.45
    if seek_sec < 0.0:
        lead_pad_frames = max(0, int(round(-seek_sec * cam_fps)))
        decode_dur = max(0.25, float(total_dur) + seek_sec + 0.45)
        seek_sec = 0.0

    # If the entire requested window starts at or beyond the final frame's PTS, hold the true last valid frame
    dur, src_fps = _cached_video_meta(video_path)
    frame_dt = 1.0 / max(1.0, src_fps)
    if dur > 0.0 and seek_sec >= dur - frame_dt - 1e-4:
        last_jpg = _extract_true_last_frame(video_path, scale)
        frames_jpg = [last_jpg]
        if lead_pad_frames > 0:
            frames_jpg = ([last_jpg] * lead_pad_frames) + frames_jpg
        return frames_jpg, cam_fps

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        *thread_args,
        "-ss",
        f"{seek_sec:.6f}",
        "-i",
        str(video_path),
        "-t",
        f"{decode_dur:.3f}",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    frame_bytes = cam_w_px * cam_h_px * 3
    frames_jpg: list[bytes] = []
    while True:
        chunk = proc.stdout.read(frame_bytes)
        if len(chunk) < frame_bytes:
            break
        im = Image.frombytes("RGB", (cam_w_px, cam_h_px), chunk)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=94, subsampling=0)
        frames_jpg.append(buf.getvalue())
    proc.stdout.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg video decode failed: {err[-500:]}")
    if not frames_jpg:
        # Hold the true last valid frame if past EOF, or frame 0 at start
        frames_jpg.append(_extract_true_last_frame(video_path, scale) if seek_sec > 0.0 else load_single_cam_frame(video_path, 0.0, scale))
    elif dur > 0.0 and seek_sec + float(total_dur) >= dur - 0.01:
        # Ensure post-EOF freeze holds the true final decoded frame even when fps resampling dropped the last 60fps frame
        try:
            frames_jpg.append(_extract_true_last_frame(video_path, scale))
        except Exception:
            pass
    if lead_pad_frames > 0:
        frames_jpg = ([frames_jpg[0]] * lead_pad_frames) + frames_jpg
    return frames_jpg, cam_fps


def build_cam_overlay_assets(scale: float, is_light: bool) -> dict[str, Image.Image]:
    """Build rounded corner alpha mask and subtle top/bottom contrast scrim for the center hero video."""
    cam_w_px, cam_h_px = px_scale(CAM_W, scale), px_scale(CAM_H, scale)
    rad = px_scale(18 if is_light else 5, scale)
    mask = Image.new("L", (cam_w_px, cam_h_px), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, cam_w_px - 1, cam_h_px - 1), radius=rad, fill=255)

    yy = np.linspace(0.0, 1.0, cam_h_px, dtype=np.float32)[:, None]
    scrim = np.zeros((cam_h_px, cam_w_px, 4), dtype=np.float32)
    bot_fade = np.clip((yy - 0.68) / 0.32, 0.0, 1.0) ** 1.6
    top_fade = np.clip((0.18 - yy) / 0.18, 0.0, 1.0) ** 1.8
    max_bot = 0.56 if not is_light else 0.44
    max_top = 0.24 if not is_light else 0.14
    scrim[:, :, 0] = 8.0
    scrim[:, :, 1] = 8.0
    scrim[:, :, 2] = 10.0
    scrim[:, :, 3] = np.clip(bot_fade * max_bot + top_fade * max_top, 0.0, 0.72) * 255.0
    return {"mask": mask, "scrim": Image.fromarray(scrim.astype(np.uint8))}
