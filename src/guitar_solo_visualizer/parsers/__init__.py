"""Unified tab parser dispatch for GP8 (.gp), MusicXML (.musicxml/.mxl), and optional GP3-GP5."""

from __future__ import annotations

from pathlib import Path

from guitar_solo_visualizer.config import RitardandoSegment
from guitar_solo_visualizer.models import SongData


class UnsupportedTabFormatError(ValueError):
    """Raised when the tab file format cannot be parsed directly."""


class MissingDependencyError(ImportError):
    """Raised when an optional dependency (such as PyGuitarPro) is required."""


def parse_tab(
    tab_path: str | Path,
    *,
    track_index: int = 0,
    audio_offset: float = 0.0,
    trim_start: float = 0.0,
    ritardando: list[RitardandoSegment] | None = None,
    key_override: str | None = None,
) -> SongData:
    """Parse a guitar tab file by extension into a normalized SongData timeline."""
    path = Path(tab_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Tab file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".gp":
        from .gp8 import parse_gp8

        return parse_gp8(
            path,
            track_index=track_index,
            audio_offset=audio_offset,
            trim_start=trim_start,
            ritardando=ritardando,
            key_override=key_override,
        )
    if ext in (".musicxml", ".xml", ".mxl"):
        from .musicxml import parse_musicxml

        return parse_musicxml(
            path,
            track_index=track_index,
            audio_offset=audio_offset,
            trim_start=trim_start,
            ritardando=ritardando,
            key_override=key_override,
        )
    if ext in (".gp3", ".gp4", ".gp5"):
        from .gp5 import parse_gp5

        return parse_gp5(
            path,
            track_index=track_index,
            audio_offset=audio_offset,
            trim_start=trim_start,
            ritardando=ritardando,
            key_override=key_override,
        )
    if ext == ".gpx":
        raise UnsupportedTabFormatError(
            "Guitar Pro 6 (.gpx) binary containers are not natively supported without conversion. "
            "Export the score to Guitar Pro 7/8 (.gp) or MusicXML (.musicxml / .mxl) in Guitar Pro, MuseScore, or TuxGuitar."
        )

    raise UnsupportedTabFormatError(
        f"Unsupported tab extension '{ext}'. Supported formats: .gp, .musicxml, .mxl, .gp3, .gp4, .gp5"
    )


__all__ = ["MissingDependencyError", "UnsupportedTabFormatError", "parse_tab"]
