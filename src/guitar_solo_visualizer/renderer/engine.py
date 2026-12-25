"""Top-level frame compositor, preview renderer, and cross-platform parallel video render pipeline."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import shutil
import sys
import tempfile
import warnings
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from guitar_solo_visualizer.alignment.auto_sync import preflight_check_inputs
from guitar_solo_visualizer.alignment.tempo import (
    apply_sync_calibration_to_song,
    ensure_audio_wav,
    probe_media_duration,
)
from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
from guitar_solo_visualizer.config import RenderConfig
from guitar_solo_visualizer.fonts import load_font_bundle, resolve_font_set
from guitar_solo_visualizer.muxer import FFmpegVideoMuxer, ensure_output_safe
from guitar_solo_visualizer.parsers import parse_tab
from guitar_solo_visualizer.themes import get_theme

from .cards_layer import compute_final_sustain_env, draw_center_video, draw_three_cards
from .fretboard_layer import (
    build_phrases_with_patterns,
    compute_smooth_camera_frets,
    compute_smooth_chord_windows,
    draw_fretboard,
)
from .primitives import (
    FB_Y0,
    FB_Y1,
    INTRO_END,
    MX_L,
    MX_R,
    ScaledDraw,
    _CJK_RE,
    add_glow,
    apply_3d_camera_plane,
    apply_watermark,
    blit_layer,
    build_ashen_fretboard_texture,
    build_background,
    build_watermark_mask,
    compute_floating_3d_pose,
    degrade_cjk_to_ascii,
    draw_optional_logos,
    draw_souls_embers,
    ease_out_cubic,
    ease_out_quint,
    effective_ui_language,
    get_by_time,
    load_optional_logos,
    make_glow_sprite,
    smoothstep,
    win_u,
)
from .tab_layer import draw_top_tab_zone
from .video_cache import (
    build_cam_overlay_assets,
    compute_audio_rms,
    load_live_cam_frames,
    load_single_cam_frame,
)


def find_active_notes(
    notes: list[dict[str, Any]],
    t: float,
    *,
    phrase_t1: float | None = None,
    in_rest_segment: bool = False,
) -> list[tuple[dict[str, Any], float]]:
    """
    Return ALL simultaneously active non-dead notes at timestamp `t`, ordered deterministically
    by `(-env, string, fret)` so polyphonic dyads, triads, chords, and overlapping multi-voice
    notes light up together across fretboard, TAB, and Card 3 without false dyads on monophonic
    legato boundaries.
    """
    if not notes:
        return []
    last_note = notes[-1]
    last_t0 = float(last_note["t0"])
    last_t1 = float(last_note["t1"])

    live_by_str: dict[int, tuple[dict[str, Any], float, float]] = {}
    tail_by_str: dict[int, tuple[dict[str, Any], float, float]] = {}

    for n in notes:
        if n.get("dead"):
            continue
        # Do not pre-trigger a note across a chord/phrase boundary before the phrase actually switches
        if phrase_t1 is not None and n["t0"] > t and n["t0"] >= phrase_t1 - 1e-6:
            continue
        # Once inside an explicit 0-note rest bar/phrase, cut off any prior note's post-t1 release/sustain tail
        if in_rest_segment and t >= n["t1"] - 1e-6:
            continue

        is_final_chord_member = (
            (n is last_note)
            or (abs(float(n["t0"]) - last_t0) <= 1e-4 and abs(float(n["t1"]) - last_t1) <= 1e-4)
        )
        s_num = int(n["string"])

        if is_final_chord_member:
            if t >= n["t0"] - 0.01:
                env = compute_final_sustain_env(max(t, n["t0"]), n)
                if env > 0.0:
                    prev = live_by_str.get(s_num)
                    if prev is None or (env, float(n["t0"])) >= (prev[1], prev[2]):
                        live_by_str[s_num] = (n, env, float(n["t0"]))
            continue

        t0_n = float(n["t0"])
        t1_n = float(n["t1"])
        is_instant = abs(t1_n - t0_n) <= 2e-4
        if (t0_n - 0.01 <= t < t1_n - 1e-4) or (is_instant and abs(t - t0_n) <= 0.01):
            prev = live_by_str.get(s_num)
            if prev is None or (1.0, t0_n) >= (prev[1], prev[2]):
                live_by_str[s_num] = (n, 1.0, t0_n)
        elif t0_n - 0.01 <= t <= t1_n + 0.14:
            env = 1.0 if t <= t1_n else max(0.0, 1.0 - (t - t1_n) / 0.14)
            if env > 0.0:
                prev = tail_by_str.get(s_num)
                if prev is None or (env, t0_n) >= (prev[1], prev[2]):
                    tail_by_str[s_num] = (n, env, t0_n)

    if live_by_str:
        out = [(n, env) for n, env, _ in live_by_str.values()]
        out.sort(key=lambda item: (-item[1], int(item[0]["string"]), int(item[0]["fret"])))
        return out

    if tail_by_str:
        max_env = max(env for _, env, _ in tail_by_str.values())
        out = [
            (n, env)
            for n, env, _ in tail_by_str.values()
            if env >= max_env - 1e-4
        ]
        out.sort(key=lambda item: (-item[1], int(item[0]["string"]), int(item[0]["fret"])))
        return out

    return []


def find_active_note(
    notes: list[dict[str, Any]],
    t: float,
    *,
    phrase_t1: float | None = None,
    in_rest_segment: bool = False,
) -> tuple[dict[str, Any] | None, float]:
    """Backward-compatible single-note wrapper returning the primary active note at timestamp `t`."""
    act = find_active_notes(notes, t, phrase_t1=phrase_t1, in_rest_segment=in_rest_segment)
    return act[0] if act else (None, 0.0)


def _build_ui_timelines(data: dict[str, Any], theme: dict[str, Any], *, cjk_supported: bool = True):
    key_lbl = data.get("key_label", "C")
    notes = data.get("notes") or []
    raw_phrases = []
    video_tips = []
    played_blocks = []
    degraded_cjk_fields = 0

    for p in data.get("phrases") or []:
        t0, t1 = p["t0"], p["t1"]
        sub_n = [n for n in notes if not n.get("dead") and t0 - 0.01 <= n["t0"] < t1 - 0.005]
        nz_f = [n["fret"] for n in sub_n if n["fret"] > 0]
        if nz_f:
            tgt_f = float(sum(nz_f)) / len(nz_f)
        else:
            lookahead = [
                n["fret"]
                for n in notes
                if not n.get("dead") and n["fret"] > 0 and t0 - 0.01 <= n["t0"] <= t1 + 4.0
            ]
            if not lookahead:
                lookahead = [n["fret"] for n in notes if not n.get("dead") and n["fret"] > 0][:4]
            tgt_f = (float(sum(lookahead[:4])) / len(lookahead[:4])) if lookahead else 5.0
        if not sub_n:
            f_span = "Rest"
        elif nz_f:
            lo_f, hi_f = min(nz_f), max(nz_f)
            f_span = f"Fret {lo_f}" if lo_f == hi_f else f"Fret {lo_f}-{hi_f}"
        else:
            f_span = "Open"
        b_start = int(p.get("bar_start", 1))
        has_tap = any(n.get("tap") for n in sub_n)
        has_bend = any("bend" in n.get("techs", []) for n in sub_n)
        auto_tag = "Tap" if has_tap else ("Bend" if has_bend else f"M{b_start}")
        auto_sub = f"{p['p_chord']} · {f_span}"
        auto_tip = f"Bar {b_start}: {p['p_chord']} ({f_span})"

        tip_tag = p["tip_tag"]
        tip_text = p["tip_text"]
        p_sub = p["p_sub"]
        if not cjk_supported:
            if _CJK_RE.search(tip_tag):
                tip_tag = degrade_cjk_to_ascii(tip_tag, fallback=auto_tag)
                degraded_cjk_fields += 1
            if _CJK_RE.search(p_sub):
                p_sub = degrade_cjk_to_ascii(p_sub, fallback=auto_sub)
                degraded_cjk_fields += 1
            if _CJK_RE.search(tip_text):
                tip_text = degrade_cjk_to_ascii(tip_text, fallback=auto_tip)
                degraded_cjk_fields += 1

        raw_phrases.append({
            "t0": t0,
            "t1": t1,
            "backing": p["b_chord"],
            "deg_sub": f"No Chord · Key {key_lbl}" if p.get("b_mode") == "nc" else f"{p['roman']} · Key {key_lbl}",
            "b_root": p["b_root"],
            "b_mode": p["b_mode"],
            "target_fret": tgt_f,
            "accent_k": p["accent_k"],
            "edge_mode": "seq",
        })
        video_tips.append({
            "t0": t0,
            "t1": t1,
            "chip": tip_tag,
            "text": tip_text,
            "accent_k": p["accent_k"],
        })
        played_blocks.append({
            "t0": t0,
            "t1": t1,
            "chord": p["p_chord"],
            "sub": p_sub,
            "accent_k": p["accent_k"],
        })

    if degraded_cjk_fields > 0:
        msg = (
            f"Resolved fonts lack CJK glyphs; degraded {degraded_cjk_fields} CJK phrase text field(s) "
            "to readable ASCII/English fallbacks. Install an SIL OFL CJK font or set both "
            "fonts.cjk_bold and fonts.cjk_regular in config.yaml."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(f"Warning: {msg}", file=sys.stderr)

    phrases = build_phrases_with_patterns(
        raw_phrases,
        notes,
        use_1=theme["use_root_1"],
        use_flats=bool(data.get("use_flats", False)),
    )
    return phrases, played_blocks, video_tips


@dataclass
class PreparedRenderState:
    cfg: RenderConfig
    theme: dict[str, Any]
    w_out: int
    h_out: int
    scale: float
    fps: int
    total_dur: float
    total_frames: int
    data: dict[str, Any]
    phrases: list[dict[str, Any]]
    played_blocks: list[dict[str, Any]]
    video_tips: list[dict[str, Any]]
    bg_f32: np.ndarray
    ebony_tex: Image.Image | None
    glow_sprites: dict[str, np.ndarray]
    rms: np.ndarray
    cam_frets: np.ndarray
    cam_spans: np.ndarray
    ct_lo: np.ndarray
    ct_hi: np.ndarray
    cam_assets: dict[str, Image.Image]
    watermark_mask: np.ndarray | None
    logos: list[dict[str, Any]]
    wav_path: Path
    temp_dir: Path | None


def prepare_render_state(cfg: RenderConfig) -> PreparedRenderState:
    """Parse tab, load/fallback analysis, prepare audio WAV, and precompute smooth timelines."""
    preflight_check_inputs(
        video=cfg.video,
        tab=cfg.tab,
        audio=cfg.audio,
        analysis=cfg.analysis,
        require_ffmpeg=True,
    )
    theme = get_theme(cfg.theme)
    w_out, h_out, scale = cfg.output_dimensions
    if cfg.px_per_sec is not None and float(cfg.px_per_sec) <= 20.0:
        msg = (
            f"render.px_per_sec={cfg.px_per_sec} must be > 20 logical px/s; "
            "falling back to automatic BPM scroll speed."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(f"Warning: {msg}", file=sys.stderr)
        cfg.px_per_sec = None

    song = parse_tab(
        cfg.tab,
        track_index=cfg.track_index,
        audio_offset=cfg.audio_offset,
        trim_start=cfg.trim_start,
        ritardando=cfg.ritardando,
        key_override=cfg.key,
    )
    song = apply_sync_calibration_to_song(
        song,
        bar_anchors=cfg.bar_anchors,
        tempo_scale=cfg.tempo_scale,
    )
    if cfg.bpm is not None and cfg.bpm > 0:
        song.bpm = float(cfg.bpm)
    raw_score_dur = float(song.clip_duration)

    temp_dir = Path(tempfile.mkdtemp(prefix="gsv_work_"))
    try:
        wav_path, _ = ensure_audio_wav(
            cfg.video,
            cfg.audio,
            trim_start=cfg.trim_start,
            trim_end=cfg.trim_end,
            temp_dir=temp_dir,
        )

        audio_dur = probe_media_duration(wav_path)
        fps = max(1, int(cfg.fps))
        min_dur = 1.0 / float(fps)
        if cfg.trim_end is not None:
            trim_dur = max(min_dur, float(cfg.trim_end) - float(cfg.trim_start))
            total_dur_raw = max(min_dur, min(audio_dur, trim_dur)) if audio_dur > 0.0 else trim_dur
        else:
            total_dur_raw = max(min_dur, audio_dur)
        total_frames = max(1, int(round(total_dur_raw * fps)))
        exact_dur = Fraction(total_frames, fps)
        total_dur = float(exact_dur)
        song.clip_duration = float(total_dur)

        # Helpful non-fatal sync diagnostics when video_offset is out-of-range or untrimmed audio/tab durations diverge >15%
        try:
            vid_dur = probe_media_duration(cfg.video)
            cam_start = float(cfg.trim_start) + float(cfg.video_offset)
            if vid_dur > 0.0 and (cam_start < -0.5 or cam_start >= vid_dur):
                v_warn = (
                    f"Camera start ({cam_start:.2f}s = trim_start {cfg.trim_start:.2f}s + video_offset {cfg.video_offset:.2f}s) "
                    f"falls outside video duration (0..{vid_dur:.2f}s); edge frames will be held."
                )
                warnings.warn(v_warn, UserWarning, stacklevel=2)
                print(f"Warning: {v_warn}", file=sys.stderr)
        except Exception:
            pass

        if cfg.trim_end is None and cfg.trim_start <= 1e-6 and raw_score_dur > 0.5 and audio_dur > 0.5:
            dur_pct = abs(audio_dur - raw_score_dur) / max(0.5, raw_score_dur) * 100.0
            if dur_pct > 15.0:
                d_warn = (
                    f"Audio duration ({audio_dur:.2f}s) differs from tab duration ({raw_score_dur:.2f}s) by {dur_pct:.1f}% (>15%); "
                    "consider running `gsv auto` or checking audio_offset / tempo_scale / trim_end."
                )
                warnings.warn(d_warn, UserWarning, stacklevel=2)
                print(f"Warning: {d_warn}", file=sys.stderr)

        fonts_probe = resolve_font_set(cfg.fonts, is_light=theme["is_light"])
        eff_lang = effective_ui_language(cfg.language, fonts_probe)

        report = load_analysis_for_song(song, cfg.analysis, language=eff_lang)
        for w in report.warnings:
            warnings.warn(w, UserWarning, stacklevel=2)
            print(f"Warning: {w}", file=sys.stderr)

        song = apply_analysis_to_song(
            song,
            report,
            title_override=cfg.title,
            artist_override=cfg.artist,
            key_override=cfg.key,
        )

        data = song.to_dict()
        for idx, n in enumerate(data["notes"]):
            n["idx"] = idx
        data["clip_duration"] = total_dur

        cjk_ok = bool(fonts_probe.cjk_bold.supports_cjk and fonts_probe.cjk_regular.supports_cjk)
        phrases, played_blocks, video_tips = _build_ui_timelines(data, theme, cjk_supported=cjk_ok)

        bg_f32 = build_background(w_out, h_out, theme)
        fb_w = (MX_R - 14) - (MX_L + 46)
        fb_h = (FB_Y1 - 54) - (FB_Y0 + 16)
        ebony_tex = build_ashen_fretboard_texture(fb_w, fb_h, scale, theme) if not theme["is_light"] else None
        rms = compute_audio_rms(wav_path, total_frames, fps)
        cam_frets, cam_spans = compute_smooth_camera_frets(total_frames, fps, data["notes"], phrases)
        ct_lo, ct_hi = compute_smooth_chord_windows(total_frames, fps, data["notes"], phrases)
        cam_assets = build_cam_overlay_assets(scale, theme["is_light"])

        glow_sprites = {
            "cyan": make_glow_sprite(85, theme["cyan"], scale, power=2.3, peak=0.95),
            "gold": make_glow_sprite(95, theme["gold"], scale, power=2.2, peak=1.05),
            "magenta": make_glow_sprite(90, theme["magenta"], scale, power=2.25, peak=1.00),
            "tap": make_glow_sprite(92, theme["tap"], scale, power=2.25, peak=1.02),
            "ambient_teal": make_glow_sprite(340, theme["bg_bloom2"], scale, power=2.0, peak=0.45),
            "ambient_gold": make_glow_sprite(300, theme["bg_bloom1"], scale, power=2.0, peak=0.52),
        }

        wm_mask = None
        if cfg.watermark.enabled and cfg.watermark.text.strip():
            fonts_tmp = load_font_bundle(scale, is_light=theme["is_light"], fonts_cfg=cfg.fonts)
            wm_mask = build_watermark_mask(cfg.watermark.text, w_out, h_out, scale, fonts_tmp["tip_text"])

        logos = load_optional_logos(cfg.logos, scale) if cfg.logos else []
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return PreparedRenderState(
        cfg=cfg,
        theme=theme,
        w_out=w_out,
        h_out=h_out,
        scale=scale,
        fps=fps,
        total_dur=total_dur,
        total_frames=total_frames,
        data=data,
        phrases=phrases,
        played_blocks=played_blocks,
        video_tips=video_tips,
        bg_f32=bg_f32,
        ebony_tex=ebony_tex,
        glow_sprites=glow_sprites,
        rms=rms,
        cam_frets=cam_frets,
        cam_spans=cam_spans,
        ct_lo=ct_lo,
        ct_hi=ct_hi,
        cam_assets=cam_assets,
        watermark_mask=wm_mask,
        logos=logos,
        wav_path=wav_path,
        temp_dir=temp_dir,
    )


def render_frame(
    fi: int,
    state: PreparedRenderState,
    fonts: dict[str, Any],
    cam_frames: list[bytes] | dict[float, bytes] | None,
    cam_fps: int,
) -> np.ndarray:
    """Render a single RGB24 frame as an `(H_out, W_out, 3)` uint8 numpy array."""
    cfg = state.cfg
    theme = state.theme
    scale = state.scale
    w_out, h_out = state.w_out, state.h_out
    t = fi / float(state.fps)
    total_dur = state.total_dur
    rms_val = float(state.rms[min(len(state.rms) - 1, fi)])
    ph_idx, ph = get_by_time(state.phrases, t)
    ph_t1_guard = ph["t1"] if ph_idx < len(state.phrases) - 1 else None
    all_notes = state.data["notes"]
    is_rest_now = not any(
        (not cn.get("dead")) and (ph["t0"] - 1e-4 <= cn["t0"] < ph["t1"] - 1e-4)
        for cn in all_notes
    )
    if not is_rest_now:
        for b in (state.data.get("bars") or []):
            if b["t0"] - 1e-6 <= t < b["t1"] - 1e-6:
                b_num = int(b["bar"])
                if not any((not cn.get("dead")) and int(cn["bar"]) == b_num for cn in all_notes):
                    is_rest_now = True
                break
    active_notes = find_active_notes(
        all_notes, t, phrase_t1=ph_t1_guard, in_rest_segment=is_rest_now,
    )
    active_note, active_env = active_notes[0] if active_notes else (None, 0.0)
    is_l = theme["is_light"]
    font_set = fonts.get("__font_set__")

    intro_dur = float(cfg.intro_sec) if cfg.intro_3d else 0.0
    intro_active = intro_dur > 0.05 and total_dur > (intro_dur + 0.6) and t < intro_dur
    # Align outro_dur to original Emotive Ballad (1.55s) on full clips, while protecting short clips (<6.5s) from premature fade-out
    if cfg.outro_3d and total_dur >= 8.0:
        outro_dur = 1.55
    elif cfg.outro_3d and total_dur >= 6.5:
        outro_dur = 0.65
    else:
        outro_dur = 0.0

    def _project_glow_3d(
        glow_f32: np.ndarray,
        yaw_deg: float,
        pitch_deg: float,
        roll_deg: float,
        zoom: float,
        tx_log: float,
        ty_log: float,
        alpha_mul: float,
    ) -> np.ndarray:
        """Transform additive UI glow with the exact same 3D camera homography as `ui_plane`."""
        if alpha_mul <= 0.002 or float(glow_f32.max()) <= 1e-4:
            return np.zeros_like(glow_f32)
        g_clip = np.clip(glow_f32, 0.0, 1.0)
        g_rgb = (g_clip * 255.0).astype(np.uint8)
        g_a = (np.max(g_clip, axis=2, keepdims=True) * 255.0).astype(np.uint8)
        g_rgba = Image.fromarray(np.concatenate([g_rgb, g_a], axis=2), mode="RGBA")
        g_3d = apply_3d_camera_plane(
            g_rgba,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            zoom=zoom,
            scale=scale,
            tx_log=tx_log,
            ty_log=ty_log,
        )
        g_arr = np.asarray(g_3d, dtype=np.float32)[:, :, :3] / 255.0
        return g_arr * float(alpha_mul)

    if cfg.float_3d:
        y_tgt, p_tgt, r_tgt, z_tgt, tx_tgt, ty_tgt = compute_floating_3d_pose(t)
    else:
        y_tgt, p_tgt, r_tgt, z_tgt, tx_tgt, ty_tgt = 0.0, 0.0, 0.0, 1.0, 0.0, 0.0

    if intro_active:
        u_cam = win_u(t, 0.00, intro_dur)
        p_cam = 0.35 * smoothstep(0.0, 1.0, u_cam) + 0.65 * (1.0 - (1.0 - u_cam) ** 2.5)
        rem = 1.0 - p_cam

        bg_wake = ease_out_cubic(win_u(t, 0.00, 0.42))
        bg_frame_f32 = state.bg_f32 if is_l else (state.bg_f32 * (0.28 + 0.72 * bg_wake))
        canvas_f32 = bg_frame_f32.copy()

        amb_in = ease_out_cubic(win_u(t, 0.10, 0.85))
        if not is_l:
            add_glow(canvas_f32, state.glow_sprites["ambient_teal"], 540, 1360, scale, theme["glow_scale"], (0.09 + 0.09 * rms_val) * amb_in)
            add_glow(canvas_f32, state.glow_sprites["ambient_gold"], 540, 860, scale, theme["glow_scale"], (0.07 + 0.07 * rms_val) * amb_in)

        bg_fx_rgba = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
        draw_souls_embers(canvas_f32, ScaledDraw(bg_fx_rgba, scale=scale, font_set=font_set), theme, t, rms_val, state.glow_sprites, scale)

        ui_plane = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))

        v_badge = ease_out_quint(win_u(t, 0.45, 0.95))
        v_tip_wipe = ease_out_cubic(win_u(t, 0.65, 1.38))
        draw_center_video(
            ui_plane, fonts, theme, scale, t, rms_val, cam_frames, cam_fps, state.cam_assets, ph, state.video_tips,
            live_badge=cfg.live_badge, badge_prog=v_badge, tip_wipe=v_tip_wipe,
        )

        e_fb = ease_out_cubic(win_u(t, 0.35, 0.95))
        ui_glow_f32 = np.zeros_like(canvas_f32)
        whammy_now = None
        if e_fb > 0.005:
            l_fb = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
            whammy_now = draw_fretboard(
                l_fb, ui_glow_f32, state.ebony_tex, state.glow_sprites, fonts, theme, scale,
                t, rms_val, state.data, state.phrases, ph_idx, ph, active_note, active_env,
                float(state.cam_frets[fi]), float(state.cam_spans[fi]), float(state.ct_lo[fi]), float(state.ct_hi[fi]),
                language=cfg.language, show_chord_tones=cfg.show_chord_tones,
                show_pattern_constellation=cfg.show_pattern_constellation, intro_enabled=True,
                active_notes=active_notes, bend_style=cfg.bend_style, string_label_mode=cfg.string_label_mode,
            )
            blit_layer(ui_plane, l_fb, alpha=e_fb, scale=scale, dy_log=14.0 * (1.0 - e_fb))

        c0 = ease_out_quint(win_u(t, 0.14, 0.88))
        c1 = ease_out_quint(win_u(t, 0.34, 1.06))
        c2 = ease_out_quint(win_u(t, 0.54, 1.24))
        draw_three_cards(
            ui_plane, fonts, theme, scale, t, state.data, state.phrases, ph, state.played_blocks,
            active_note, active_env, whammy_now, language=cfg.language, card_anim=[c0, c1, c2],
            active_notes=active_notes,
        )

        e_tab = ease_out_cubic(win_u(t, 0.28, 0.92))
        if e_tab > 0.005:
            l_tab = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
            draw_top_tab_zone(
                l_tab, ui_glow_f32, state.glow_sprites, fonts, theme, scale, t, state.data, active_note, active_env,
                language=cfg.language, px_per_sec=cfg.px_per_sec, intro_enabled=True,
                active_notes=active_notes,
            )
            blit_layer(ui_plane, l_tab, alpha=e_tab, scale=scale, dy_log=-10.0 * (1.0 - e_tab))

        e_logo = ease_out_cubic(win_u(t, 0.72, 1.42))
        if state.logos and e_logo > 0.01:
            draw_optional_logos(ui_plane, state.logos, scale, alpha=e_logo)

        yaw_now = -15.5 * rem + y_tgt * p_cam
        pitch_now = 13.0 * rem + p_tgt * p_cam
        roll_now = -2.4 * rem + r_tgt * p_cam
        zoom_now = 1.20 * rem + z_tgt * p_cam
        tx_now = 14.0 * rem + tx_tgt * p_cam
        ty_now = 24.0 * rem + ty_tgt * p_cam

        plane_3d = apply_3d_camera_plane(
            ui_plane, yaw_deg=yaw_now, pitch_deg=pitch_now, roll_deg=roll_now,
            zoom=zoom_now, scale=scale, tx_log=tx_now, ty_log=ty_now,
        )
        e_master = ease_out_cubic(win_u(t, 0.00, 0.24))
        canvas_f32 += _project_glow_3d(ui_glow_f32, yaw_now, pitch_now, roll_now, zoom_now, tx_now, ty_now, e_master)
        img_rgba = bg_fx_rgba
        blit_layer(img_rgba, plane_3d, alpha=e_master, scale=scale)
        bloom_base_f32 = bg_frame_f32
    else:
        outro_t0 = total_dur - outro_dur
        if outro_dur > 0.0 and t > outro_t0:
            u_out_raw = win_u(t, outro_t0, total_dur)
            p_out = smoothstep(0.0, 1.0, u_out_raw) ** 1.55
            yaw_out = y_tgt * (1.0 - p_out) + 12.0 * p_out
            pitch_out = p_tgt * (1.0 - p_out) - 9.5 * p_out
            roll_out = r_tgt * (1.0 - p_out) + 1.8 * p_out
            zoom_out = z_tgt * (1.0 - p_out) + 0.86 * p_out
            tx_out = tx_tgt * (1.0 - p_out) - 10.0 * p_out
            ty_out = ty_tgt * (1.0 - p_out) - 22.0 * p_out
            plane_alpha = 1.0 - smoothstep(0.55, 1.00, u_out_raw)
            band_outer_a = 1.0 - smoothstep(0.32, 0.82, u_out_raw)
        else:
            p_out = 0.0
            yaw_out, pitch_out, roll_out, zoom_out, tx_out, ty_out = y_tgt, p_tgt, r_tgt, z_tgt, tx_tgt, ty_tgt
            plane_alpha, band_outer_a = 1.0, 1.0

        canvas_f32 = state.bg_f32.copy()
        if not is_l:
            amb_mul = max(0.0, 1.0 - p_out)
            add_glow(canvas_f32, state.glow_sprites["ambient_teal"], 540, 1360, scale, theme["glow_scale"], (0.09 + 0.09 * rms_val) * amb_mul)
            add_glow(canvas_f32, state.glow_sprites["ambient_gold"], 540, 860, scale, theme["glow_scale"], (0.07 + 0.07 * rms_val) * amb_mul)

        need_3d_now = cfg.float_3d or (p_out > 0.001)
        if need_3d_now:
            bg_fx_rgba = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
            draw_souls_embers(canvas_f32, ScaledDraw(bg_fx_rgba, scale=scale, font_set=font_set), theme, t, rms_val, state.glow_sprites, scale)
            ui_plane = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
            # During 3D outro, isolate fretboard/TAB glows and project them with the exact 3D camera plane
            # so dark-theme glow halos never detach toward the upper-left as the UI shrinks!
            glow_target = np.zeros_like(canvas_f32) if (p_out > 0.001) else canvas_f32

            if band_outer_a < 0.995:
                l_fb = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
                whammy_now = draw_fretboard(
                    l_fb, glow_target, state.ebony_tex, state.glow_sprites, fonts, theme, scale,
                    t, rms_val, state.data, state.phrases, ph_idx, ph, active_note, active_env,
                    float(state.cam_frets[fi]), float(state.cam_spans[fi]), float(state.ct_lo[fi]), float(state.ct_hi[fi]),
                    language=cfg.language, show_chord_tones=cfg.show_chord_tones,
                    show_pattern_constellation=cfg.show_pattern_constellation, intro_enabled=False,
                    active_notes=active_notes, bend_style=cfg.bend_style, string_label_mode=cfg.string_label_mode,
                )
                blit_layer(ui_plane, l_fb, alpha=band_outer_a, scale=scale, dy_log=12.0 * (1.0 - band_outer_a))
                l_tab = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
                draw_top_tab_zone(
                    l_tab, glow_target, state.glow_sprites, fonts, theme, scale, t, state.data, active_note, active_env,
                    language=cfg.language, px_per_sec=cfg.px_per_sec, intro_enabled=False,
                    active_notes=active_notes,
                )
                blit_layer(ui_plane, l_tab, alpha=band_outer_a, scale=scale, dy_log=-10.0 * (1.0 - band_outer_a))
            else:
                whammy_now = draw_fretboard(
                    ui_plane, glow_target, state.ebony_tex, state.glow_sprites, fonts, theme, scale,
                    t, rms_val, state.data, state.phrases, ph_idx, ph, active_note, active_env,
                    float(state.cam_frets[fi]), float(state.cam_spans[fi]), float(state.ct_lo[fi]), float(state.ct_hi[fi]),
                    language=cfg.language, show_chord_tones=cfg.show_chord_tones,
                    show_pattern_constellation=cfg.show_pattern_constellation, intro_enabled=False,
                    active_notes=active_notes, bend_style=cfg.bend_style, string_label_mode=cfg.string_label_mode,
                )
                draw_top_tab_zone(
                    ui_plane, glow_target, state.glow_sprites, fonts, theme, scale, t, state.data, active_note, active_env,
                    language=cfg.language, px_per_sec=cfg.px_per_sec, intro_enabled=False,
                    active_notes=active_notes,
                )

            draw_three_cards(
                ui_plane, fonts, theme, scale, t, state.data, state.phrases, ph, state.played_blocks,
                active_note, active_env, whammy_now, language=cfg.language,
                active_notes=active_notes,
            )
            draw_center_video(
                ui_plane, fonts, theme, scale, t, rms_val, cam_frames, cam_fps, state.cam_assets, ph, state.video_tips,
                live_badge=cfg.live_badge,
            )
            if state.logos:
                draw_optional_logos(ui_plane, state.logos, scale, alpha=band_outer_a)

            plane_3d = apply_3d_camera_plane(
                ui_plane, yaw_deg=yaw_out, pitch_deg=pitch_out, roll_deg=roll_out,
                zoom=zoom_out, scale=scale, tx_log=tx_out, ty_log=ty_out,
            )
            if p_out > 0.001:
                canvas_f32 += _project_glow_3d(
                    glow_target, yaw_out, pitch_out, roll_out, zoom_out, tx_out, ty_out, plane_alpha * band_outer_a,
                )
            img_rgba = bg_fx_rgba
            blit_layer(img_rgba, plane_3d, alpha=plane_alpha, scale=scale)
        else:
            img_rgba = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
            draw_souls_embers(canvas_f32, ScaledDraw(img_rgba, scale=scale, font_set=font_set), theme, t, rms_val, state.glow_sprites, scale)
            whammy_now = draw_fretboard(
                img_rgba, canvas_f32, state.ebony_tex, state.glow_sprites, fonts, theme, scale,
                t, rms_val, state.data, state.phrases, ph_idx, ph, active_note, active_env,
                float(state.cam_frets[fi]), float(state.cam_spans[fi]), float(state.ct_lo[fi]), float(state.ct_hi[fi]),
                language=cfg.language, show_chord_tones=cfg.show_chord_tones,
                show_pattern_constellation=cfg.show_pattern_constellation, intro_enabled=False,
                active_notes=active_notes, bend_style=cfg.bend_style, string_label_mode=cfg.string_label_mode,
            )
            draw_top_tab_zone(
                img_rgba, canvas_f32, state.glow_sprites, fonts, theme, scale, t, state.data, active_note, active_env,
                language=cfg.language, px_per_sec=cfg.px_per_sec, intro_enabled=False,
                active_notes=active_notes,
            )
            draw_three_cards(
                img_rgba, fonts, theme, scale, t, state.data, state.phrases, ph, state.played_blocks,
                active_note, active_env, whammy_now, language=cfg.language,
                active_notes=active_notes,
            )
            draw_center_video(
                img_rgba, fonts, theme, scale, t, rms_val, cam_frames, cam_fps, state.cam_assets, ph, state.video_tips,
                live_badge=cfg.live_badge,
            )
            if state.logos:
                draw_optional_logos(img_rgba, state.logos, scale, alpha=1.0)

        bloom_base_f32 = state.bg_f32

    ui_arr = np.asarray(img_rgba, dtype=np.float32) / 255.0
    a = ui_arr[:, :, 3:4]
    rgb_out = np.clip(canvas_f32, 0.0, 1.0) * (1.0 - a) + ui_arr[:, :, :3] * a

    if theme["glow_scale"] > 0.01:
        out_fade_b = (1.0 - smoothstep(total_dur - outro_dur, total_dur - 0.45, t)) if (outro_dur > 0.0 and t > total_dur - outro_dur) else 1.0
        bloom_diff = np.maximum(0.0, canvas_f32 - bloom_base_f32)
        rgb_out = np.clip(rgb_out + bloom_diff * (0.34 * theme["glow_scale"] * out_fade_b), 0.0, 1.0)

    if state.watermark_mask is not None:
        rgb_out = apply_watermark(rgb_out, state.watermark_mask, theme, opacity=cfg.watermark.opacity)

    if outro_dur > 0.0 and t > total_dur - 0.45:
        u_out = max(0.0, (total_dur - t) / 0.45)
        if is_l:
            paper = np.array(theme["bg_top"], dtype=np.float32) / 255.0
            rgb_out = rgb_out * u_out + paper * (1.0 - u_out)
        else:
            rgb_out *= u_out

    return (np.clip(rgb_out, 0.0, 1.0) * 255.0).astype(np.uint8)


# Worker globals (used cleanly on POSIX fork; non-fork/Windows platforms safely fall back to single-process mode)
_FORK_STATE: PreparedRenderState | None = None
_FORK_CAM_FRAMES: list[bytes] | None = None
_FORK_CAM_FPS: int = 30
_WORKER_FONTS: dict[str, Any] | None = None


def _fork_worker_init() -> None:
    global _WORKER_FONTS
    assert _FORK_STATE is not None
    _WORKER_FONTS = load_font_bundle(
        _FORK_STATE.scale,
        is_light=_FORK_STATE.theme["is_light"],
        fonts_cfg=_FORK_STATE.cfg.fonts,
    )


def _fork_render_worker(fi: int) -> bytes:
    assert _FORK_STATE is not None and _WORKER_FONTS is not None
    return render_frame(fi, _FORK_STATE, _WORKER_FONTS, _FORK_CAM_FRAMES, _FORK_CAM_FPS).tobytes()


def _all_protected_inputs(cfg: RenderConfig) -> list[str]:
    """Collect all explicit config inputs PLUS every font file actually resolved (including via GSV_FONT_DIR)."""
    protected = list(cfg.protected_input_paths())
    try:
        theme = get_theme(cfg.theme)
        resolved = resolve_font_set(cfg.fonts, is_light=theme["is_light"])
        for fp in resolved.resolved_paths():
            if fp not in protected:
                protected.append(fp)
    except Exception:
        pass
    return protected


def _plan_preview_targets(
    out_path: Path,
    theme_name: str,
    times: list[float],
    fps: int,
    total_frames: int | None = None,
) -> list[tuple[float, int, Path]]:
    """
    Build collision-free preview PNG paths for `times`.
    Uses the concise `preview_<theme>_<ts:06.2f>s.png` name when unique, and automatically
    disambiguates closely spaced high-fps timestamps (e.g. 0.006s & 0.014s at 60fps)
    by appending `_f<frame:04d>` (and `_<idx>` if the same frame is requested twice).
    """
    fps_i = max(1, int(fps))
    entries: list[tuple[float, int, str]] = []
    base_counts: dict[str, int] = {}
    for ts in times:
        fi = max(0, int(round(float(ts) * fps_i)))
        if total_frames is not None:
            fi = min(max(0, total_frames - 1), fi)
        base_name = f"preview_{theme_name}_{float(ts):06.2f}s.png"
        base_counts[base_name] = base_counts.get(base_name, 0) + 1
        entries.append((float(ts), fi, base_name))

    used_names: set[str] = set()
    planned: list[tuple[float, int, Path]] = []
    for idx, (ts, fi, base_name) in enumerate(entries):
        if base_counts[base_name] == 1:
            fname = base_name
        else:
            stem = f"preview_{theme_name}_{ts:06.2f}s_f{fi:04d}"
            fname = f"{stem}.png"
            if fname in used_names:
                fname = f"{stem}_{idx}.png"
        used_names.add(fname)
        planned.append((ts, fi, out_path / fname))
    return planned


def render_preview_frames(
    cfg: RenderConfig,
    times: list[float] | None = None,
    *,
    out_dir: str | Path = "previews",
    count: int = 4,
) -> list[Path]:
    """Render fast PNG previews using single-frame FFmpeg seek (zero full-video decode)."""
    protected = _all_protected_inputs(cfg)
    out_path = Path(out_dir).expanduser().resolve()
    if times:
        for _, _, cand_p in _plan_preview_targets(out_path, cfg.theme, times, cfg.fps):
            ensure_output_safe(cand_p, protected, flag_hint="--out-dir")

    state = prepare_render_state(cfg)
    try:
        if not times:
            if count <= 1:
                times = [round(state.total_dur * 0.5, 2)]
            else:
                margin = min(0.4, state.total_dur * 0.1)
                times = [
                    round(margin + i * (max(0.1, state.total_dur - 2 * margin)) / (count - 1), 2)
                    for i in range(count)
                ]

        planned_targets = [
            (ts, fi, ensure_output_safe(cand_p, protected, flag_hint="--out-dir"))
            for ts, fi, cand_p in _plan_preview_targets(out_path, cfg.theme, times, state.fps, state.total_frames)
        ]
        out_path.mkdir(parents=True, exist_ok=True)
        fonts = load_font_bundle(state.scale, is_light=state.theme["is_light"], fonts_cfg=cfg.fonts)

        cam_offset = cfg.trim_start + cfg.video_offset
        saved: list[Path] = []
        for _, fi, p in planned_targets:
            t_exact = fi / float(state.fps)
            cam_single = {round(t_exact, 2): load_single_cam_frame(cfg.video, cam_offset + t_exact, state.scale)}
            frame = render_frame(fi, state, fonts, cam_single, 30)
            Image.fromarray(frame).save(p)
            saved.append(p)
        return saved
    finally:
        if state.temp_dir and state.temp_dir.exists():
            shutil.rmtree(state.temp_dir, ignore_errors=True)


def render_video(cfg: RenderConfig, *, verbose: bool = True) -> Path:
    """Render the full synchronized guitar solo analysis MP4."""
    global _FORK_STATE, _FORK_CAM_FRAMES, _FORK_CAM_FPS

    # Fail fast BEFORE decoding or invoking ffmpeg if output collides with any input source or resolved font
    protected = _all_protected_inputs(cfg)
    out_path = ensure_output_safe(cfg.output, protected)

    state = prepare_render_state(cfg)
    try:
        cam_offset = cfg.trim_start + cfg.video_offset
        if verbose:
            print(
                f"Rendering [{cfg.theme}] {state.w_out}x{state.h_out} @ {state.fps}fps "
                f"| {state.total_dur:.2f}s ({state.total_frames} frames) | key={state.data['key_label']} bpm={state.data['bpm']}",
                flush=True,
            )

        cam_frames, cam_fps = load_live_cam_frames(cfg.video, cam_offset, state.total_dur, state.scale, cam_fps=cfg.cam_fps)
        if verbose:
            mb = sum(len(b) for b in cam_frames) / (1024 * 1024)
            print(f"  Cached {len(cam_frames)} camera frames @ {cam_fps}fps ({mb:.1f} MB JPEG RAM cache)", flush=True)

        out_path.parent.mkdir(parents=True, exist_ok=True)

        default_workers = min(8, max(1, (os.cpu_count() or 2) - 2))
        n_workers = max(1, cfg.workers if cfg.workers is not None else default_workers)

        # Use POSIX fork when n_workers > 1 and fork is supported; fall back cleanly to single-process on Windows
        use_fork = n_workers > 1 and platform.system() != "Windows" and ("fork" in mp.get_all_start_methods())

        with FFmpegVideoMuxer(
            out_path=out_path,
            audio_wav=state.wav_path,
            width=state.w_out,
            height=state.h_out,
            fps=state.fps,
            duration=state.total_dur,
            total_frames=state.total_frames,
            crf=cfg.crf,
            preset=cfg.preset,
            protected_inputs=protected,
        ) as muxer:
            if use_fork:
                if verbose:
                    print(f"  Launching {n_workers} parallel worker processes (fork)...", flush=True)
                _FORK_STATE = state
                _FORK_CAM_FRAMES = cam_frames
                _FORK_CAM_FPS = cam_fps
                try:
                    ctx = mp.get_context("fork")
                    with ctx.Pool(processes=n_workers, initializer=_fork_worker_init) as pool:
                        for fi, raw_bytes in enumerate(pool.imap(_fork_render_worker, range(state.total_frames), chunksize=8)):
                            muxer.write_frame_bytes(raw_bytes)
                            if verbose and ((fi + 1) % max(60, state.fps * 2) == 0 or fi == state.total_frames - 1):
                                pct = (fi + 1) / state.total_frames * 100.0
                                print(f"  Rendered {fi + 1}/{state.total_frames} frames ({pct:.0f}%)", flush=True)
                finally:
                    _FORK_STATE = None
                    _FORK_CAM_FRAMES = None
            else:
                if verbose:
                    mode_note = "single-process" if n_workers == 1 else "single-process fallback (non-fork platform)"
                    print(f"  Rendering in {mode_note} mode...", flush=True)
                fonts = load_font_bundle(state.scale, is_light=state.theme["is_light"], fonts_cfg=cfg.fonts)
                for fi in range(state.total_frames):
                    raw_bytes = render_frame(fi, state, fonts, cam_frames, cam_fps).tobytes()
                    muxer.write_frame_bytes(raw_bytes)
                    if verbose and ((fi + 1) % max(60, state.fps * 2) == 0 or fi == state.total_frames - 1):
                        pct = (fi + 1) / state.total_frames * 100.0
                        print(f"  Rendered {fi + 1}/{state.total_frames} frames ({pct:.0f}%)", flush=True)

        if verbose:
            print(f"Done -> {out_path}", flush=True)
        return out_path
    finally:
        if state.temp_dir and state.temp_dir.exists():
            shutil.rmtree(state.temp_dir, ignore_errors=True)
