"""Command-line interface (`guitar-solo-visualizer` / `gsv`)."""

from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from guitar_solo_visualizer import __version__
from guitar_solo_visualizer.alignment.auto_sync import preflight_check_inputs
from guitar_solo_visualizer.analysis import format_tab_summary, load_analysis_for_song
from guitar_solo_visualizer.config import RESOLUTION_PRESETS, RenderConfig, load_config
from guitar_solo_visualizer.fonts import resolve_font_set
from guitar_solo_visualizer.llm_analyzer import (
    LLM_PRESETS,
    clear_llm_config,
    llm_config_path,
    mask_api_key,
    resolve_llm_config,
    sanitize_error_message,
    save_llm_config,
    test_llm_connection,
)
from guitar_solo_visualizer.muxer import ensure_output_safe
from guitar_solo_visualizer.parsers import parse_tab
from guitar_solo_visualizer.pipeline import run_auto_pipeline
from guitar_solo_visualizer.renderer import render_preview_frames, render_video
from guitar_solo_visualizer.themes import THEMES
from guitar_solo_visualizer.web_ui import serve_ui

CONFIG_TEMPLATE = """# guitar-solo-visualizer configuration
# Run: gsv render --config config.yaml

inputs:
  video: "solo.mp4"
  tab: "solo.gp"
  audio: null
  analysis: null
  track_index: 0

metadata:
  title: null
  artist: null
  key: null
  bpm: null

sync:
  audio_offset: 0.0            # Seconds added to tab time to match audio
  video_offset: 0.0            # Camera seek offset (seconds): cam_t = clip_t + trim_start + video_offset
  trim_start: 0.0
  trim_end: null
  tempo_scale: 1.0             # Overall playback speed multiplier (>1.0 faster than tab, <1.0 slower)
  bar_anchors: {}              # Optional 1-indexed bar -> audio seconds anchors (e.g. {1: 1.25, 9: 14.8})
  ritardando: []

render:
  output: "output/solo_analysis.mp4"
  theme: "dark_souls"          # dark_souls | minimal_light
  resolution: "1080p"          # 1080p (fast) | 2k (master) | 720p
  fps: 30                      # 30 (fast) | 60 (master)
  crf: 18
  preset: "medium"
  cam_fps: 30
  workers: null
  float_3d: true
  intro_3d: true
  intro_sec: 0.0
  outro_3d: true
  px_per_sec: null
  bend_style: "in_fret_badge"  # in_fret_badge (anti-slide pedagogy) | original_orb (Emotive Ballad style)
  string_label_mode: "octave"  # octave (E4..E2) | note (E/B/G/D/A/E)

ui:
  # Main visual layout is fixed inside the top 90% short-video safe zone
  language: "en"               # en | zh
  live_badge: "LIVE"           # Use "LIVE" only for real live footage; use "DEMO" or "" for synthetic/demo videos
  show_chord_tones: true
  show_pattern_constellation: true

watermark:
  enabled: false
  text: ""
  opacity: 0.05

logos: []

fonts:
  cjk_bold: null
  cjk_regular: null
  latin_bold: null
  latin_regular: null
  serif_bold: null
  mono_bold: null
"""


def _apply_common_overrides(cfg: RenderConfig, args: argparse.Namespace) -> RenderConfig:
    if getattr(args, "video", None):
        cfg.video = str(Path(args.video).expanduser().resolve())
    if getattr(args, "tab", None):
        cfg.tab = str(Path(args.tab).expanduser().resolve())
    if getattr(args, "audio", None):
        cfg.audio = str(Path(args.audio).expanduser().resolve())
    if getattr(args, "analysis", None):
        cfg.analysis = str(Path(args.analysis).expanduser().resolve())
    if getattr(args, "track_index", None) is not None:
        cfg.track_index = int(args.track_index)
    if getattr(args, "title", None):
        cfg.title = args.title
    if getattr(args, "artist", None):
        cfg.artist = args.artist
    if getattr(args, "key", None):
        cfg.key = args.key
    if getattr(args, "bpm", None) is not None:
        cfg.bpm = float(args.bpm)
    if getattr(args, "theme", None):
        cfg.theme = args.theme
    if getattr(args, "resolution", None):
        cfg.resolution = args.resolution
    if getattr(args, "fps", None) is not None:
        cfg.fps = int(args.fps)
    if getattr(args, "audio_offset", None) is not None:
        cfg.audio_offset = float(args.audio_offset)
    if getattr(args, "video_offset", None) is not None:
        cfg.video_offset = float(args.video_offset)
    if getattr(args, "trim_start", None) is not None:
        cfg.trim_start = float(args.trim_start)
    if getattr(args, "trim_end", None) is not None:
        cfg.trim_end = float(args.trim_end)
    if getattr(args, "tempo_scale", None) is not None:
        cfg.tempo_scale = float(args.tempo_scale)
    if getattr(args, "bend_style", None):
        cfg.bend_style = str(args.bend_style)
    if getattr(args, "string_label_mode", None):
        cfg.string_label_mode = str(args.string_label_mode)
    if getattr(args, "language", None):
        cfg.language = args.language
    if getattr(args, "live_badge", None) is not None:
        cfg.live_badge = args.live_badge
    if getattr(args, "float_3d", None) is not None:
        cfg.float_3d = bool(args.float_3d)
    if getattr(args, "watermark", None):
        cfg.watermark.enabled = True
        cfg.watermark.text = args.watermark
    if getattr(args, "out", None):
        cfg.output = str(Path(args.out).expanduser().resolve())
    if getattr(args, "workers", None) is not None:
        cfg.workers = int(args.workers)
    return cfg


def _add_render_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", "-c", help="Path to YAML configuration file.")
    p.add_argument("--video", help="Path to live performance video (.mp4 / .mov).")
    p.add_argument("--tab", help="Path to guitar tab (.gp / .musicxml / .mxl / .gp5).")
    p.add_argument("--audio", help="Optional studio audio (.wav / .flac / .mp3). Defaults to video audio track.")
    p.add_argument("--analysis", help="Optional LLM analysis.json (omit for zero-AI mode).")
    p.add_argument("--track-index", type=int, help="0-based track index inside the tab file.")
    p.add_argument("--title", help="Override song title.")
    p.add_argument("--artist", help="Override performer name.")
    p.add_argument("--key", help="Override key signature (e.g. G, Eb, Am).")
    p.add_argument("--bpm", type=float, help="Override display BPM.")
    p.add_argument("--theme", choices=list(THEMES.keys()), help="Visual theme.")
    p.add_argument("--resolution", choices=list(RESOLUTION_PRESETS.keys()), help="Output resolution preset.")
    p.add_argument("--fps", type=int, help="Output framerate (e.g. 60 or 30).")
    p.add_argument("--audio-offset", type=float, help="Seconds added to tab time to match audio (intro silence length).")
    p.add_argument("--video-offset", type=float, help="Camera seek offset in seconds (cam_t = clip_t + trim_start + video_offset; positive skips further into video).")
    p.add_argument("--trim-start", type=float, help="Clip start time in seconds.")
    p.add_argument("--trim-end", type=float, help="Clip end time in seconds.")
    p.add_argument("--tempo-scale", type=float, help="Overall live tempo multiplier relative to tab (e.g. 0.98 or 1.02).")
    p.add_argument("--bend-style", choices=["in_fret_badge", "original_orb"], help="Fretboard bend visual style.")
    p.add_argument("--string-label-mode", choices=["octave", "note"], help="Left fretboard string label format (E4..E2 or E/B/G/D/A/E).")
    p.add_argument("--language", choices=["en", "zh"], help="UI label language (en or zh).")
    p.add_argument("--live-badge", help="Top-left badge text on video (pass '' to hide).")
    p.add_argument("--float-3d", action=argparse.BooleanOptionalAction, default=None, help="Toggle whisper-subtle 3D micro-float.")
    p.add_argument("--watermark", help="Optional diagonal watermark text (disabled by default).")


def cmd_render(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _apply_common_overrides(cfg, args)
    if not cfg.video or not cfg.tab:
        print("Error: --video and --tab are required (either via CLI flags or --config).", file=sys.stderr)
        return 2
    preflight_check_inputs(video=cfg.video, tab=cfg.tab, audio=cfg.audio, analysis=cfg.analysis, require_ffmpeg=True)
    ensure_output_safe(cfg.output, cfg.protected_input_paths())
    render_video(cfg, verbose=True)
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    _apply_common_overrides(cfg, args)
    if not cfg.video or not cfg.tab:
        print("Error: --video and --tab are required (either via CLI flags or --config).", file=sys.stderr)
        return 2
    preflight_check_inputs(video=cfg.video, tab=cfg.tab, audio=cfg.audio, analysis=cfg.analysis, require_ffmpeg=True)
    paths = render_preview_frames(cfg, times=args.times, out_dir=args.out_dir, count=args.count)
    for p in paths:
        print(f"Saved preview -> {p}")
    return 0


def cmd_auto(args: argparse.Namespace) -> int:
    if args.out:
        protected = [p for p in (args.video, args.tab, args.audio) if p]
        ensure_output_safe(args.out, protected)
    res = run_auto_pipeline(
        video=args.video,
        tab=args.tab,
        audio=args.audio,
        output=args.out,
        theme=args.theme,
        resolution=args.resolution,
        fps=args.fps,
        language=args.lang,
        live_badge=args.live_badge,
        bend_style=args.bend_style,
        string_label_mode=args.string_label_mode,
        workers=args.workers,
        use_llm=not bool(args.no_llm),
        audio_offset_override=args.audio_offset,
        trim_start=args.trim_start,
        trim_end=args.trim_end,
        tempo_scale=args.tempo_scale,
        track_index=args.track_index,
        preview_only=bool(args.preview_only),
        log_cb=lambda m: print(f"  {m}", flush=True),
    )
    s = res.sync
    print(
        f"Auto-Sync: offset={s.audio_offset:+.3f}s | drift={s.drift_ms:+.1f}ms | "
        f"confidence={s.confidence.upper()} (corr={s.correlation_score:.2f})"
    )
    for w in res.warnings:
        print(f"Warning: {sanitize_error_message(w, api_key=resolve_llm_config().api_key)}", file=sys.stderr)
    if res.preview_paths:
        for p in res.preview_paths:
            print(f"Saved preview -> {p}")
    if res.output_mp4:
        mode_s = f"LLM ({res.model_used})" if res.used_llm else "Zero-AI"
        print(f"Done [{mode_s}] -> {res.output_mp4}")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    return serve_ui(
        host=args.host,
        port=args.port,
        open_browser=not bool(args.no_browser),
        allow_remote=bool(args.allow_remote),
    )


def cmd_config(args: argparse.Namespace) -> int:
    action = args.config_action
    if action == "set-llm":
        saved = save_llm_config(
            preset=args.preset,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            keep_existing_key=not bool(args.api_key),
        )
        print(
            f"Saved LLM config -> {llm_config_path()}\n"
            f"  base_url : {saved.base_url}\n"
            f"  model    : {saved.model}\n"
            f"  api_key  : {mask_api_key(saved.api_key) or '(none / local)'}"
        )
        if args.test:
            ok, msg = test_llm_connection(saved)
            print(f"  test     : {'OK' if ok else 'FAILED'} ({msg})")
            return 0 if ok else 1
        return 0
    if action == "show-llm":
        cfg = resolve_llm_config()
        print(f"LLM config path : {llm_config_path()}")
        print(f"  configured    : {cfg.is_configured()} (source={cfg.source})")
        print(f"  preset        : {cfg.preset or '-'}")
        print(f"  base_url      : {cfg.base_url or '-'}")
        print(f"  model         : {cfg.model or '-'}")
        print(f"  api_key       : {mask_api_key(cfg.api_key) or '(not set)'}")
        return 0
    if action == "clear-llm":
        removed = clear_llm_config()
        print("Cleared saved LLM config." if removed else "No saved LLM config file found.")
        return 0
    return 2


def cmd_extract_tab_summary(args: argparse.Namespace) -> int:
    if args.out:
        ensure_output_safe(args.out, [args.tab])
    song = parse_tab(args.tab, track_index=args.track_index, key_override=args.key)
    summary = format_tab_summary(song)
    if args.out:
        out_p = ensure_output_safe(args.out, [args.tab])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(summary, encoding="utf-8")
        print(f"Wrote tab summary ({len(song.bars)} bars, {len(song.notes)} notes) -> {out_p}")
    else:
        print(summary, end="")
    return 0


def cmd_validate_analysis(args: argparse.Namespace) -> int:
    song = parse_tab(args.tab, track_index=args.track_index)
    report = load_analysis_for_song(song, args.analysis, language=args.language)
    if report.used_full_fallback:
        print(
            f"Error: Analysis file '{args.analysis}' yielded no valid custom phrases (full fallback triggered).",
            file=sys.stderr,
        )
        for w in report.warnings:
            print(f"  - {w}", file=sys.stderr)
        return 1
    print(f"OK: Loaded {len(report.phrases)} phrases for '{song.title}' ({len(song.bars)} bars, key={report.key or song.key_label}).")
    if report.warnings:
        print(f"Auto-recovered warnings ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"  - {w}")
    return 0


def cmd_doctor(_args: argparse.Namespace) -> int:
    print(f"guitar-solo-visualizer v{__version__} environment check")
    print(f"  Python   : {sys.version.split()[0]} ({platform.system()} {platform.machine()})")
    ok = True
    for mod in ("PIL", "numpy", "yaml"):
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"  {mod:<9}: OK ({ver})")
        except ImportError:
            print(f"  {mod:<9}: MISSING")
            ok = False

    try:
        import guitarpro  # type: ignore[import-not-found]
        print(f"  gp5      : OK (PyGuitarPro {getattr(guitarpro, '__version__', 'installed')})")
    except ImportError:
        print("  gp5      : optional (install with: pip install 'guitar-solo-visualizer[gp5]')")

    for bin_name in ("ffmpeg", "ffprobe"):
        path = shutil.which(bin_name)
        if path:
            try:
                ver_line = subprocess.check_output([path, "-version"], stderr=subprocess.STDOUT).decode("utf-8", errors="ignore").splitlines()[0]
            except Exception:
                ver_line = path
            print(f"  {bin_name:<9}: OK ({ver_line})")
        else:
            print(f"  {bin_name:<9}: MISSING (required for video/audio processing)")
            ok = False

    fset = resolve_font_set(is_light=False)
    print("  Fonts (dark_souls):")
    for slot in ("cjk_bold", "latin_bold", "serif_bold", "mono_bold"):
        rf = getattr(fset, slot)
        desc = f"{rf.path} [{rf.source}]" if rf.path else "Pillow built-in default [default]"
        print(f"    - {slot:<11}: {desc}")

    return 0 if ok else 1


def cmd_init_config(args: argparse.Namespace) -> int:
    out_p = Path(args.out).expanduser().resolve()
    if out_p.exists() and not args.force:
        print(f"Error: {out_p} already exists (pass --force to overwrite).", file=sys.stderr)
        return 1
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(CONFIG_TEMPLATE, encoding="utf-8")
    print(f"Wrote config template -> {out_p}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gsv",
        description="guitar-solo-visualizer: Render synchronized 2K 60fps guitar solo analysis videos (zero AI required).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_render = sub.add_parser("render", help="Render a full synchronized MP4 analysis video.")
    _add_render_shared_args(p_render)
    p_render.add_argument("-o", "--out", help="Output MP4 file path.")
    p_render.add_argument("--workers", type=int, help="Parallel worker processes (default: auto).")
    p_render.set_defaults(func=cmd_render)

    p_prev = sub.add_parser("preview", help="Render fast single/multi-frame PNG previews.")
    _add_render_shared_args(p_prev)
    p_prev.add_argument("--times", nargs="*", type=float, help="Timestamps in seconds to preview.")
    p_prev.add_argument("--count", type=int, default=4, help="Auto-spaced frame count if --times is omitted.")
    p_prev.add_argument("--out-dir", default="previews", help="Directory for output preview PNGs.")
    p_prev.add_argument("--workers", type=int, help="Accepted for CLI parity (preview always runs single-process).")
    p_prev.set_defaults(func=cmd_preview)

    p_sum = sub.add_parser("extract-tab-summary", help="Convert a guitar tab to a compact plain-text bar summary for LLMs.")
    p_sum.add_argument("tab", help="Path to guitar tab (.gp / .musicxml / .mxl / .gp5).")
    p_sum.add_argument("-o", "--out", help="Optional output text file (defaults to stdout).")
    p_sum.add_argument("--track-index", type=int, default=0, help="0-based track index.")
    p_sum.add_argument("--key", help="Optional key override.")
    p_sum.set_defaults(func=cmd_extract_tab_summary)

    p_val = sub.add_parser("validate-analysis", help="Validate and test fault-tolerant normalization of an analysis.json file.")
    p_val.add_argument("--tab", required=True, help="Path to guitar tab.")
    p_val.add_argument("--analysis", required=True, help="Path to analysis.json.")
    p_val.add_argument("--track-index", type=int, default=0, help="0-based track index.")
    p_val.add_argument("--language", choices=["en", "zh"], default="en")
    p_val.set_defaults(func=cmd_validate_analysis)

    p_doc = sub.add_parser("doctor", help="Check Python, dependencies, FFmpeg, and resolved fonts.")
    p_doc.set_defaults(func=cmd_doctor)

    p_init = sub.add_parser("init-config", help="Generate a ready-to-edit config.yaml template.")
    p_init.add_argument("-o", "--out", default="config.yaml", help="Destination YAML file.")
    p_init.add_argument("--force", action="store_true", help="Overwrite if file exists.")
    p_init.set_defaults(func=cmd_init_config)

    p_auto = sub.add_parser("auto", help="One-shot dual-file workflow: auto-align, optional LLM analysis, and render MP4.")
    p_auto.add_argument("--video", required=True, help="Path to live performance video (.mp4 / .mov / .mkv).")
    p_auto.add_argument("--tab", required=True, help="Path to guitar tab (.gp / .gp5 / .musicxml / .mxl).")
    p_auto.add_argument("--audio", help="Optional studio audio track.")
    p_auto.add_argument("-o", "--out", help="Output MP4 file path.")
    p_auto.add_argument("--no-llm", action="store_true", help="Skip configured LLM and render in pure offline Zero-AI mode.")
    p_auto.add_argument("--theme", choices=list(THEMES.keys()), default="dark_souls")
    p_auto.add_argument("--lang", "--language", dest="lang", choices=["zh", "en"], default="zh")
    p_auto.add_argument("--resolution", choices=list(RESOLUTION_PRESETS.keys()), default="1080p")
    p_auto.add_argument("--fps", type=int, default=30)
    p_auto.add_argument("--workers", type=int, default=1)
    p_auto.add_argument("--live-badge", default="LIVE")
    p_auto.add_argument("--bend-style", choices=["in_fret_badge", "original_orb"], default="in_fret_badge")
    p_auto.add_argument("--string-label-mode", choices=["octave", "note"], default="octave")
    p_auto.add_argument("--audio-offset", type=float, default=None, help="Optional manual override for intro audio_offset (sec).")
    p_auto.add_argument("--trim-start", type=float, default=0.0)
    p_auto.add_argument("--trim-end", type=float, default=None)
    p_auto.add_argument("--tempo-scale", type=float, default=1.0)
    p_auto.add_argument("--track-index", type=int, default=0)
    p_auto.add_argument("--preview-only", action="store_true", help="Run auto-sync and export 3 preview frames without full MP4 render.")
    p_auto.set_defaults(func=cmd_auto)

    p_ui = sub.add_parser("ui", help="Launch local zero-build Web UI (drag-and-drop Video + Tab to render).")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1 loopback only).")
    p_ui.add_argument("--port", type=int, default=8765, help="Local port (default: 8765).")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open the system browser.")
    p_ui.add_argument("--allow-remote", action="store_true", help="Explicitly allow binding non-loopback hosts (disabled by default).")
    p_ui.set_defaults(func=cmd_ui)

    p_cfg = sub.add_parser("config", help="Configure one-time private LLM credentials (never stored in repo).")
    cfg_sub = p_cfg.add_subparsers(dest="config_action", required=True)

    p_set_llm = cfg_sub.add_parser("set-llm", help="Save OpenAI-compatible LLM endpoint & credentials to ~/.config/guitar-solo-visualizer/llm_config.json.")
    p_set_llm.add_argument("--preset", choices=[*LLM_PRESETS.keys(), "offline"], help="Quick provider preset (or 'offline' for Zero-AI).")
    p_set_llm.add_argument("--base-url", help="OpenAI-compatible base URL (e.g. https://api.deepseek.com/v1).")
    p_set_llm.add_argument("--model", help="Model name (e.g. deepseek-chat, gpt-4o-mini, qwen2.5:14b).")
    p_set_llm.add_argument("--api-key", help="API key (stored with 0600 permissions outside the repo).")
    p_set_llm.add_argument("--test", action="store_true", help="Test endpoint connectivity after saving.")
    p_set_llm.set_defaults(func=cmd_config)

    p_show_llm = cfg_sub.add_parser("show-llm", help="Show active LLM configuration (API key masked).")
    p_show_llm.set_defaults(func=cmd_config)

    p_clear_llm = cfg_sub.add_parser("clear-llm", help="Delete saved local LLM configuration.")
    p_clear_llm.set_defaults(func=cmd_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        safe_msg = sanitize_error_message(str(exc), api_key=resolve_llm_config().api_key)
        print(f"Error: {safe_msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
