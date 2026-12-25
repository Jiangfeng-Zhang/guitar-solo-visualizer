"""Tempo mapping, SyncPoint interpolation, auto-sync alignment, ritardando curves, and audio extraction."""

from .auto_sync import AutoSyncResult, auto_align_audio_to_song, preflight_check_inputs
from .tempo import (
    TempoMap,
    apply_sync_calibration_to_song,
    ensure_audio_wav,
    probe_media_duration,
    probe_video_stream,
)

__all__ = [
    "AutoSyncResult",
    "TempoMap",
    "apply_sync_calibration_to_song",
    "auto_align_audio_to_song",
    "ensure_audio_wav",
    "preflight_check_inputs",
    "probe_media_duration",
    "probe_video_stream",
]
