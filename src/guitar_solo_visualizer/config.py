"""YAML configuration loading, defaults, validation, and cross-platform path resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import warnings

import yaml

RESOLUTION_PRESETS: dict[str, tuple[int, int, float]] = {
    "2k": (1440, 2560, 4.0 / 3.0),
    "1080p": (1080, 1920, 1.0),
    "720p": (720, 1280, 2.0 / 3.0),
}


@dataclass
class RitardandoSegment:
    """Linear-BPM tempo ramp over `[q_start, q_end]` integrated via exact closed-form `60*dq*ln(b1/b0)/(b1-b0)`."""

    q_start: float
    q_end: float
    bpm_start: float
    bpm_end: float
    # Accepted for config backward compatibility ("log" | "linear"); both use exact analytical linear-BPM integration
    curve: str = "log"


@dataclass
class LogoItem:
    path: str
    align: str = "left"  # "left" | "right" | "center"
    height: float = 64.0
    opacity: float = 0.92
    clean_white: bool = False


@dataclass
class WatermarkConfig:
    enabled: bool = False
    text: str = ""
    opacity: float = 0.05


@dataclass
class FontsConfig:
    cjk_bold: str | None = None
    cjk_regular: str | None = None
    latin_bold: str | None = None
    latin_regular: str | None = None
    serif_bold: str | None = None
    mono_bold: str | None = None


@dataclass
class RenderConfig:
    # Inputs
    video: str = ""
    tab: str = ""
    audio: str | None = None
    analysis: str | None = None
    config_path: str | None = None
    track_index: int = 0

    # Metadata overrides
    title: str | None = None
    artist: str | None = None
    key: str | None = None
    bpm: float | None = None

    # Sync
    audio_offset: float = 0.0
    video_offset: float = 0.0
    trim_start: float = 0.0
    trim_end: float | None = None
    tempo_scale: float = 1.0
    bar_anchors: dict[int, float] = field(default_factory=dict)
    ritardando: list[RitardandoSegment] = field(default_factory=list)

    # Render
    output: str = "output/solo_analysis.mp4"
    theme: str = "dark_souls"
    resolution: str = "2k"
    fps: int = 60
    crf: int = 16
    preset: str = "medium"
    cam_fps: int = 30
    workers: int | None = None
    float_3d: bool = True
    intro_3d: bool = True
    intro_sec: float = 0.0
    outro_3d: bool = True
    px_per_sec: float | None = None
    bend_style: str = "in_fret_badge"       # "in_fret_badge" | "original_orb"
    string_label_mode: str = "octave"       # "octave" (E4..E2) | "note" (E/B/G/D/A/E)

    # UI (layout is fixed inside the top 90% short-video safe zone)
    # Note: Use "LIVE" only for real live footage; use "DEMO" or "" (hidden) for synthetic/demo videos.
    language: str = "en"
    live_badge: str = "LIVE"
    show_chord_tones: bool = True
    show_pattern_constellation: bool = True

    # Optional overlays (disabled / empty by default)
    watermark: WatermarkConfig = field(default_factory=WatermarkConfig)
    logos: list[LogoItem] = field(default_factory=list)
    fonts: FontsConfig = field(default_factory=FontsConfig)

    @property
    def output_dimensions(self) -> tuple[int, int, float]:
        res = self.resolution.lower()
        if res not in RESOLUTION_PRESETS:
            raise ValueError(f"Unsupported resolution '{self.resolution}'. Choose from: {list(RESOLUTION_PRESETS)}")
        return RESOLUTION_PRESETS[res]

    def protected_input_paths(self) -> list[str]:
        """Collect every known input file path (media, tab, analysis, config YAML, logos, custom fonts)."""
        paths: list[str] = []
        for p in (
            self.video,
            self.audio,
            self.tab,
            self.analysis,
            self.config_path,
            self.fonts.cjk_bold,
            self.fonts.cjk_regular,
            self.fonts.latin_bold,
            self.fonts.latin_regular,
            self.fonts.serif_bold,
            self.fonts.mono_bold,
        ):
            if p:
                paths.append(p)
        for logo in self.logos:
            if logo.path:
                paths.append(logo.path)
        return paths


def _resolve_optional_path(raw: str | None, base_dir: Path) -> str | None:
    if raw is None or str(raw).strip() == "":
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return str(p)


def load_config(config_path: str | Path | None = None) -> RenderConfig:
    """Load RenderConfig from YAML file if provided, else return clean defaults."""
    cfg = RenderConfig()
    if config_path is None:
        return cfg

    cpath = Path(config_path).expanduser().resolve()
    if not cpath.is_file():
        raise FileNotFoundError(f"Config file not found: {cpath}")
    cfg.config_path = str(cpath)

    with cpath.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    base_dir = cpath.parent

    inputs = raw.get("inputs") or {}
    if inputs.get("video"):
        cfg.video = _resolve_optional_path(inputs["video"], base_dir) or ""
    if inputs.get("tab"):
        cfg.tab = _resolve_optional_path(inputs["tab"], base_dir) or ""
    if "audio" in inputs:
        cfg.audio = _resolve_optional_path(inputs.get("audio"), base_dir)
    if "analysis" in inputs:
        cfg.analysis = _resolve_optional_path(inputs.get("analysis"), base_dir)
    if "track_index" in inputs and inputs["track_index"] is not None:
        cfg.track_index = int(inputs["track_index"])

    meta = raw.get("metadata") or {}
    cfg.title = meta.get("title")
    cfg.artist = meta.get("artist")
    cfg.key = meta.get("key")
    cfg.bpm = float(meta["bpm"]) if meta.get("bpm") is not None else None

    sync = raw.get("sync") or {}
    cfg.audio_offset = float(sync.get("audio_offset", cfg.audio_offset))
    cfg.video_offset = float(sync.get("video_offset", cfg.video_offset))
    cfg.trim_start = float(sync.get("trim_start", cfg.trim_start))
    if sync.get("trim_end") is not None:
        cfg.trim_end = float(sync["trim_end"])
    if sync.get("tempo_scale") is not None:
        ts_val = float(sync["tempo_scale"])
        if not (0.25 <= ts_val <= 4.0):
            raise ValueError(f"sync.tempo_scale={ts_val} out of supported range [0.25, 4.0].")
        cfg.tempo_scale = ts_val
    raw_anchors = sync.get("bar_anchors") or {}
    if isinstance(raw_anchors, dict):
        for k_bar, v_sec in raw_anchors.items():
            b_int = int(k_bar)
            if b_int < 1:
                raise ValueError(f"sync.bar_anchors bar number must be >= 1, got {k_bar!r}.")
            cfg.bar_anchors[b_int] = float(v_sec)
    elif isinstance(raw_anchors, list):
        for item in raw_anchors:
            if isinstance(item, dict) and "bar" in item and "sec" in item:
                b_int = int(item["bar"])
                if b_int < 1:
                    raise ValueError(f"sync.bar_anchors bar number must be >= 1, got {item['bar']!r}.")
                cfg.bar_anchors[b_int] = float(item["sec"])
    for seg in sync.get("ritardando") or []:
        cfg.ritardando.append(
            RitardandoSegment(
                q_start=float(seg["q_start"]),
                q_end=float(seg["q_end"]),
                bpm_start=float(seg["bpm_start"]),
                bpm_end=float(seg["bpm_end"]),
                curve=str(seg.get("curve", "log")).lower(),
            )
        )

    rnd = raw.get("render") or {}
    if rnd.get("output"):
        cfg.output = _resolve_optional_path(rnd["output"], base_dir) or cfg.output
    if rnd.get("theme"):
        cfg.theme = str(rnd["theme"])
    if rnd.get("resolution"):
        cfg.resolution = str(rnd["resolution"])
    if rnd.get("fps") is not None:
        cfg.fps = int(rnd["fps"])
    if rnd.get("crf") is not None:
        cfg.crf = int(rnd["crf"])
    if rnd.get("preset"):
        cfg.preset = str(rnd["preset"])
    if rnd.get("cam_fps") is not None:
        cfg.cam_fps = int(rnd["cam_fps"])
    if "workers" in rnd and rnd["workers"] is not None:
        cfg.workers = int(rnd["workers"])
    if "float_3d" in rnd:
        cfg.float_3d = bool(rnd["float_3d"])
    if "intro_3d" in rnd:
        cfg.intro_3d = bool(rnd["intro_3d"])
    if "intro_sec" in rnd and rnd["intro_sec"] is not None:
        cfg.intro_sec = max(0.0, float(rnd["intro_sec"]))
    if "outro_3d" in rnd:
        cfg.outro_3d = bool(rnd["outro_3d"])
    if rnd.get("bend_style"):
        bs_val = str(rnd["bend_style"]).strip().lower()
        if bs_val not in ("in_fret_badge", "original_orb"):
            raise ValueError(f"Unsupported render.bend_style={bs_val!r}; choose 'in_fret_badge' or 'original_orb'.")
        cfg.bend_style = bs_val
    if rnd.get("string_label_mode"):
        slm_val = str(rnd["string_label_mode"]).strip().lower()
        if slm_val not in ("octave", "note"):
            raise ValueError(f"Unsupported render.string_label_mode={slm_val!r}; choose 'octave' or 'note'.")
        cfg.string_label_mode = slm_val
    if rnd.get("px_per_sec") is not None:
        pps_val = float(rnd["px_per_sec"])
        if pps_val <= 20.0:
            warnings.warn(
                f"render.px_per_sec={pps_val} must be > 20 logical px/s; falling back to automatic BPM scroll speed.",
                UserWarning,
                stacklevel=2,
            )
            cfg.px_per_sec = None
        else:
            cfg.px_per_sec = pps_val

    ui = raw.get("ui") or {}
    if ui.get("language"):
        cfg.language = str(ui["language"]).lower()
    if "live_badge" in ui and ui["live_badge"] is not None:
        cfg.live_badge = str(ui["live_badge"])
    if "show_chord_tones" in ui:
        cfg.show_chord_tones = bool(ui["show_chord_tones"])
    if "show_pattern_constellation" in ui:
        cfg.show_pattern_constellation = bool(ui["show_pattern_constellation"])

    wm = raw.get("watermark") or {}
    cfg.watermark = WatermarkConfig(
        enabled=bool(wm.get("enabled", False)),
        text=str(wm.get("text", "") or ""),
        opacity=float(wm.get("opacity", 0.05)),
    )

    for item in raw.get("logos") or []:
        if not item or not item.get("path"):
            continue
        cfg.logos.append(
            LogoItem(
                path=_resolve_optional_path(item["path"], base_dir) or "",
                align=str(item.get("align", "left")).lower(),
                height=float(item.get("height", 64.0)),
                opacity=float(item.get("opacity", 0.92)),
                clean_white=bool(item.get("clean_white", False)),
            )
        )

    fnt = raw.get("fonts") or {}
    cfg.fonts = FontsConfig(
        cjk_bold=_resolve_optional_path(fnt.get("cjk_bold"), base_dir),
        cjk_regular=_resolve_optional_path(fnt.get("cjk_regular"), base_dir),
        latin_bold=_resolve_optional_path(fnt.get("latin_bold"), base_dir),
        latin_regular=_resolve_optional_path(fnt.get("latin_regular"), base_dir),
        serif_bold=_resolve_optional_path(fnt.get("serif_bold"), base_dir),
        mono_bold=_resolve_optional_path(fnt.get("mono_bold"), base_dir),
    )

    return cfg
