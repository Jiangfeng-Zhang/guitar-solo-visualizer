"""Shared one-shot auto pipeline used identically by `gsv auto` and `gsv ui`.

Every invocation creates a fresh isolated working directory so stale song data or previous
`analysis.json` files can NEVER leak into a new video.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import stat
import tempfile
import uuid
from typing import Any, Callable

from guitar_solo_visualizer.alignment.auto_sync import (
    AutoSyncResult,
    auto_align_audio_to_song,
    preflight_check_inputs,
)
from guitar_solo_visualizer.config import RenderConfig
from guitar_solo_visualizer.llm_analyzer import (
    LLMAnalysisResult,
    LLMConfig,
    analyze_song_with_llm,
)
from guitar_solo_visualizer.parsers import parse_tab
from guitar_solo_visualizer.renderer.engine import render_preview_frames, render_video


@dataclass
class AutoPipelineResult:
    job_dir: Path
    sync: AutoSyncResult
    config: RenderConfig
    preview_paths: list[Path] = field(default_factory=list)
    output_mp4: Path | None = None
    analysis_path: Path | None = None
    used_llm: bool = False
    model_used: str | None = None
    warnings: list[str] = field(default_factory=list)
    song_meta: dict[str, Any] = field(default_factory=dict)


def create_isolated_job_dir(base_dir: str | Path | None = None) -> Path:
    """Create a unique per-job directory (mode 0700) so artifacts from earlier songs never mix or leak."""
    root = Path(base_dir).expanduser().resolve() if base_dir else (Path(tempfile.gettempdir()) / "gsv_jobs")
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(root, stat.S_IRWXU)
    except OSError:
        pass
    job_dir = root / f"job_{uuid.uuid4().hex[:12]}"
    job_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(job_dir, stat.S_IRWXU)
    except OSError:
        pass
    return job_dir


def run_auto_pipeline(
    *,
    video: str | Path,
    tab: str | Path,
    audio: str | Path | None = None,
    output: str | Path | None = None,
    job_dir: str | Path | None = None,
    theme: str = "dark_souls",
    resolution: str = "1080p",
    fps: int = 30,
    language: str = "zh",
    live_badge: str = "LIVE",
    bend_style: str = "in_fret_badge",
    string_label_mode: str = "octave",
    workers: int | None = 1,
    use_llm: bool = True,
    llm_cfg: LLMConfig | None = None,
    audio_offset_override: float | None = None,
    audio_offset_delta: float = 0.0,
    trim_start: float = 0.0,
    trim_end: float | None = None,
    tempo_scale: float = 1.0,
    bar_anchors: dict[int, float] | None = None,
    track_index: int = 0,
    preview_only: bool = False,
    preview_count: int = 3,
    log_cb: Callable[[str], None] | None = None,
) -> AutoPipelineResult:
    """
    End-to-end zero-manual-JSON workflow:
    1. Preflight validate inputs & FFmpeg;
    2. Parse tab in fresh isolated job directory;
    3. Auto-align audio to tab (estimating intro offset, tail trim, drift, and confidence);
    4. Generate 3 preview frames (head / mid / tail) or invoke configured LLM + render final MP4.
    """
    def _log(msg: str) -> None:
        if log_cb is not None:
            log_cb(msg)

    preflight_check_inputs(video=video, tab=tab, audio=audio, require_ffmpeg=True)

    work_dir = Path(job_dir).expanduser().resolve() if job_dir else create_isolated_job_dir()
    work_dir.mkdir(parents=True, exist_ok=True)

    _log("1/4 解析吉他谱 / Parsing guitar tab...")
    raw_song = parse_tab(tab, track_index=track_index)
    song_meta = {
        "title": raw_song.title,
        "artist": raw_song.artist,
        "key": raw_song.key_label,
        "bpm": round(float(raw_song.bpm), 2),
        "bars": len(raw_song.bars),
        "notes": len(raw_song.notes),
        "tuning": raw_song.tuning_name,
    }

    _log("2/4 自动音画对齐与漂移检测 / Auto-aligning audio & tab...")
    media_for_sync = audio if audio else video
    sync_res = auto_align_audio_to_song(media_for_sync, raw_song, language=language)

    eff_offset = (
        float(audio_offset_override)
        if audio_offset_override is not None
        else round(sync_res.audio_offset + float(audio_offset_delta), 4)
    )
    eff_trim_end = trim_end if trim_end is not None else sync_res.trim_end

    all_warnings = list(sync_res.warnings)

    # Re-parse with effective offset & trim_start so LLM sees exact timing
    aligned_song = parse_tab(
        tab,
        track_index=track_index,
        audio_offset=eff_offset,
        trim_start=trim_start,
    )

    out_mp4 = (
        Path(output).expanduser().resolve()
        if output
        else (work_dir / f"{Path(tab).stem}_analysis_{theme}_{resolution}_{fps}fps.mp4")
    )

    cfg = RenderConfig(
        video=str(Path(video).expanduser().resolve()),
        tab=str(Path(tab).expanduser().resolve()),
        audio=str(Path(audio).expanduser().resolve()) if audio else None,
        analysis=None,
        track_index=track_index,
        audio_offset=eff_offset,
        video_offset=0.0,
        trim_start=float(trim_start),
        trim_end=eff_trim_end,
        tempo_scale=float(tempo_scale),
        bar_anchors=dict(bar_anchors or {}),
        output=str(out_mp4),
        theme=theme,
        resolution=resolution,
        fps=int(fps),
        crf=18 if resolution != "2k" else 16,
        preset="medium",
        workers=workers,
        float_3d=True,
        intro_3d=True,
        intro_sec=0.0,
        outro_3d=True,
        bend_style=bend_style,
        string_label_mode=string_label_mode,
        language=language,
        live_badge=live_badge,
    )

    if preview_only:
        _log("3/4 生成开头/中段/后段 3 帧预览 / Rendering 3 preview frames...")
        prev_dir = work_dir / "previews"
        prev_paths = render_preview_frames(cfg, times=None, out_dir=prev_dir, count=max(1, int(preview_count)))
        _log("4/4 预览就绪 / Previews ready.")
        return AutoPipelineResult(
            job_dir=work_dir,
            sync=sync_res,
            config=cfg,
            preview_paths=prev_paths,
            output_mp4=None,
            analysis_path=None,
            used_llm=False,
            warnings=all_warnings,
            song_meta=song_meta,
        )

    # Full render path: optional LLM phrase analysis saved strictly inside THIS job's isolated folder
    used_llm = False
    model_used: str | None = None
    analysis_file: Path | None = None

    if use_llm:
        _log("3/4 调用已配置大模型生成乐句解说 / Generating phrase commentary via configured LLM...")
        llm_res: LLMAnalysisResult = analyze_song_with_llm(
            aligned_song,
            language=language,
            llm_cfg=llm_cfg,
        )
        used_llm = llm_res.used_llm
        model_used = llm_res.model_used
        if llm_res.warning:
            all_warnings.append(llm_res.warning)
        if llm_res.used_llm and llm_res.analysis_json_text:
            analysis_file = work_dir / "analysis.json"
            analysis_file.write_text(llm_res.analysis_json_text, encoding="utf-8")
            cfg.analysis = str(analysis_file)
    else:
        _log("3/4 零 AI 离线模式（跳过大模型）/ Offline Zero-AI mode...")

    _log(f"4/4 渲染成片 ({resolution} @ {fps}fps) / Rendering final MP4...")
    final_path = render_video(cfg, verbose=False)
    _log(f"完成 / Done -> {final_path.name}")

    return AutoPipelineResult(
        job_dir=work_dir,
        sync=sync_res,
        config=cfg,
        preview_paths=[],
        output_mp4=final_path,
        analysis_path=analysis_file,
        used_llm=used_llm,
        model_used=model_used,
        warnings=all_warnings,
        song_meta=song_meta,
    )
