"""FFmpeg rawvideo stdin pipe encoder (libx264 + AAC) and audio muxer."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path


def ensure_output_safe(
    out_path: str | Path,
    input_paths: Iterable[str | Path | None],
    *,
    flag_hint: str = "-o / --out",
) -> Path:
    """Prevent destructive in-place overwrite when output path matches or hardlinks any input file."""
    resolved_out = Path(out_path).expanduser().resolve()
    for inp in input_paths:
        if not inp:
            continue
        resolved_in = Path(inp).expanduser().resolve()
        same = resolved_out == resolved_in
        if not same and resolved_out.exists() and resolved_in.exists():
            try:
                same = os.path.samefile(resolved_out, resolved_in)
            except OSError:
                same = False
        if same:
            raise ValueError(
                f"Output path must not overwrite an input file: {resolved_out}. "
                f"Please choose a different destination with {flag_hint}."
            )
    return resolved_out


class FFmpegVideoMuxer:
    """Streams raw RGB24 frames over stdin into FFmpeg and muxes the synced WAV track."""

    def __init__(
        self,
        *,
        out_path: str | Path,
        audio_wav: str | Path,
        width: int,
        height: int,
        fps: int,
        duration: float,
        total_frames: int | None = None,
        crf: int = 16,
        preset: str = "medium",
        audio_bitrate: str = "256k",
        protected_inputs: Iterable[str | Path | None] = (),
    ):
        self.audio_wav = Path(audio_wav).expanduser().resolve()
        self.out_path = ensure_output_safe(out_path, [self.audio_wav, *list(protected_inputs)])
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1, int(fps))
        self.duration = float(duration)
        self.total_frames = (
            max(1, int(total_frames))
            if total_frames is not None
            else max(1, int(round(self.duration * self.fps)))
        )
        self.exact_duration = Fraction(self.total_frames, self.fps)
        self.crf = int(crf)
        self.preset = str(preset)
        self.audio_bitrate = str(audio_bitrate)
        self._proc: subprocess.Popen[bytes] | None = None
        self._pipe_broken: bool = False

    def __enter__(self) -> "FFmpegVideoMuxer":
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        ff_threads = os.environ.get("GSV_FFMPEG_THREADS", "").strip()
        out_thread_args = (
            ["-threads", ff_threads, "-threads:v", ff_threads, "-x264-params", f"threads={ff_threads}"]
            if ff_threads.isdigit()
            else []
        )
        # Exact rational sample count at 48 kHz matching Fraction(total_frames, fps)
        exact_audio_samples = max(1, int(round(self.exact_duration * 48000)))
        audio_filter = (
            f"aresample=48000,apad,atrim=start_sample=0:end_sample={exact_audio_samples},asetpts=PTS-STARTPTS"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-i",
            str(self.audio_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-frames:v",
            str(self.total_frames),
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            *out_thread_args,
            "-pix_fmt",
            "yuv420p",
            "-af",
            audio_filter,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            self.audio_bitrate,
            "-movflags",
            "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write_frame_bytes(self, raw_rgb24: bytes) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegVideoMuxer is not open.")
        if self._pipe_broken:
            return
        try:
            self._proc.stdin.write(raw_rgb24)
        except BrokenPipeError:
            # FFmpeg may close stdin cleanly once `-t`/`-shortest` reaches the exact audio end;
            # __exit__ checks `ret` and raises a clear RuntimeError if FFmpeg exited non-zero.
            self._pipe_broken = True

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        stderr_txt = ""
        if self._proc.stderr is not None:
            stderr_txt = self._proc.stderr.read().decode("utf-8", errors="ignore")
        ret = self._proc.wait()
        self._proc = None
        if exc_type is None and ret != 0:
            if self._pipe_broken:
                raise RuntimeError(f"FFmpeg encoder closed pipe early (exit {ret}): {stderr_txt[-1000:]}")
            raise RuntimeError(f"FFmpeg muxing failed (exit {ret}): {stderr_txt[-1000:]}")
