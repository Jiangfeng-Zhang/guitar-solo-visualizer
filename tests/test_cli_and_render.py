"""End-to-end CLI and rendering smoke tests (zero-AI, analyzed, MusicXML, dual themes, no-system-font)."""

from __future__ import annotations

from pathlib import Path
import os
import shutil
import warnings

import pytest
from PIL import Image

from guitar_solo_visualizer.alignment.tempo import probe_video_stream
from guitar_solo_visualizer.analysis import apply_analysis_to_song, load_analysis_for_song
from guitar_solo_visualizer.cli import main as cli_main
from guitar_solo_visualizer.fonts import load_font_bundle
from guitar_solo_visualizer.muxer import FFmpegVideoMuxer
from guitar_solo_visualizer.parsers import parse_tab
from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
from guitar_solo_visualizer.renderer.engine import _build_ui_timelines, find_active_note
from guitar_solo_visualizer.renderer.primitives import ScaledDraw, fit_text_to_width
from guitar_solo_visualizer.renderer.video_cache import load_live_cam_frames
from guitar_solo_visualizer.themes import get_theme

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "examples" / "minimal_demo"


def test_cli_extract_summary_and_validate(tmp_path: Path):
    summary_file = tmp_path / "summary.txt"
    rc = cli_main(["extract-tab-summary", str(DEMO_DIR / "demo_solo.gp"), "-o", str(summary_file)])
    assert rc == 0
    assert summary_file.is_file()
    assert "Bar 01" in summary_file.read_text(encoding="utf-8")

    rc_val = cli_main([
        "validate-analysis",
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(DEMO_DIR / "analysis.sample.json"),
    ])
    assert rc_val == 0


def test_cli_preview_zero_ai_and_minimal_light_and_musicxml(tmp_path: Path):
    # Zero-AI preview (dark_souls)
    out_dark = tmp_path / "prev_dark"
    rc1 = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--resolution", "720p",
        "--times", "1.0", "5.5",
        "--out-dir", str(out_dark),
    ])
    assert rc1 == 0
    pngs = sorted(out_dark.glob("*.png"))
    assert len(pngs) == 2
    im = Image.open(pngs[0])
    assert im.size == (720, 1280)

    # MusicXML + minimal_light preview
    out_light = tmp_path / "prev_light"
    rc2 = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.musicxml"),
        "--theme", "minimal_light",
        "--resolution", "720p",
        "--times", "3.5",
        "--out-dir", str(out_light),
    ])
    assert rc2 == 0
    assert len(list(out_light.glob("*.png"))) == 1


def test_cli_render_short_clip_with_analysis_and_no_system_fonts(tmp_path: Path, monkeypatch):
    """End-to-end MP4 render smoke test (trimmed 1.2s at 720p 24fps) with system fonts disabled."""
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    out_mp4 = tmp_path / "smoke_out.mp4"
    rc = cli_main([
        "render",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(DEMO_DIR / "analysis.sample.json"),
        "--resolution", "720p",
        "--fps", "24",
        "--trim-start", "0.0",
        "--trim-end", "1.2",
        "--workers", "1",
        "-o", str(out_mp4),
    ])
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 10_000
    info = probe_video_stream(out_mp4)
    assert info["width"] == 720
    assert info["height"] == 1280
    assert info["has_audio"] is True
    assert info["duration"] >= 1.0


def test_overwrite_protection_blocks_same_output_path(tmp_path: Path):
    """P0-1 & P0-2: Refuse overwriting source video/tab/audio (direct path AND hardlink) across render, muxer, and extract-tab-summary."""
    vid_copy = tmp_path / "source_video.mp4"
    shutil.copy2(DEMO_DIR / "demo_video.mp4", vid_copy)
    orig_vid_bytes = vid_copy.read_bytes()

    # 1) Direct same-path render block
    rc = cli_main([
        "render",
        "--video", str(vid_copy),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--workers", "1",
        "-o", str(vid_copy),
    ])
    assert rc != 0
    assert vid_copy.read_bytes() == orig_vid_bytes

    # 2) Hardlink overwrite block on render
    vid_hardlink = tmp_path / "hardlink_video.mp4"
    os.link(vid_copy, vid_hardlink)
    rc_hl = cli_main([
        "render",
        "--video", str(vid_copy),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--workers", "1",
        "-o", str(vid_hardlink),
    ])
    assert rc_hl != 0
    assert vid_copy.read_bytes() == orig_vid_bytes

    # 3) Direct same-path & hardlink block on extract-tab-summary
    gp_copy = tmp_path / "disposable.gp"
    shutil.copy2(DEMO_DIR / "demo_solo.gp", gp_copy)
    orig_gp_bytes = gp_copy.read_bytes()
    assert cli_main(["extract-tab-summary", str(gp_copy), "-o", str(gp_copy)]) != 0
    assert gp_copy.read_bytes() == orig_gp_bytes

    gp_hardlink = tmp_path / "disposable_hl.gp"
    os.link(gp_copy, gp_hardlink)
    assert cli_main(["extract-tab-summary", str(gp_copy), "-o", str(gp_hardlink)]) != 0
    assert gp_copy.read_bytes() == orig_gp_bytes

    # 4) Direct muxer guard
    with pytest.raises(ValueError, match="must not overwrite"):
        FFmpegVideoMuxer(
            out_path=vid_hardlink,
            audio_wav=vid_copy,
            width=720,
            height=1280,
            fps=24,
            duration=1.0,
        )


def test_preview_past_eof_clamps_to_last_frame_and_x264_threads_env(tmp_path: Path, monkeypatch):
    """P1-5: Preview past video EOF clamps cleanly without error, and GSV_FFMPEG_THREADS=2 applies to libx264 output."""
    monkeypatch.setenv("GSV_FFMPEG_THREADS", "2")
    out_prev = tmp_path / "prev_eof"
    rc_prev = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--video-offset", "1.0",
        "--times", "5.3",
        "--resolution", "720p",
        "--workers", "1",
        "--out-dir", str(out_prev),
    ])
    assert rc_prev == 0
    assert len(list(out_prev.glob("*.png"))) == 1

    out_mp4 = tmp_path / "threads2.mp4"
    rc_r = cli_main([
        "render",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--resolution", "720p",
        "--fps", "15",
        "--trim-start", "0.0",
        "--trim-end", "0.6",
        "--workers", "1",
        "-o", str(out_mp4),
    ])
    assert rc_r == 0
    # Verify libx264 SEI metadata recorded threads=2
    raw = out_mp4.read_bytes()
    assert b"threads=2" in raw


def test_configs_example_yaml_preview_with_workers_flag(tmp_path: Path):
    """P1-9 & P2-1: configs/config.example.yaml runs out of the box and preview accepts --workers."""
    out_dir = tmp_path / "cfg_prev"
    rc = cli_main([
        "preview",
        "--config", str(REPO_ROOT / "configs" / "config.example.yaml"),
        "--resolution", "720p",
        "--workers", "1",
        "--times", "1.1",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    assert len(list(out_dir.glob("*.png"))) == 1


def test_negative_video_offset_frame_cache():
    """P1-6: Negative video_offset pads lead-in cleanly with frame 0 instead of failing."""
    frames, fps = load_live_cam_frames(DEMO_DIR / "demo_video.mp4", offset_sec=-0.8, total_dur=2.0, scale=2.0 / 3.0, cam_fps=15)
    assert fps == 15
    # 0.8s * 15fps = 12 padded frames + decoded frames
    assert len(frames) >= 24
    assert frames[0] == frames[11]


def test_final_bend_attack_frame_exact_5_25s():
    """P1-7: At exact t=5.25s, final 1.5-step bend note wins immediately and Card 3 shows E->G."""
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    report = load_analysis_for_song(song, DEMO_DIR / "analysis.sample.json", language="en")
    song = apply_analysis_to_song(song, report)
    data = song.to_dict()
    theme = get_theme("dark_souls")
    phrases, _, _ = _build_ui_timelines(data, theme)

    active, env = find_active_note(data["notes"], 5.25)
    assert active is not None
    assert active["bend_val"] == 150
    assert env == pytest.approx(1.0, abs=1e-3)

    ld = get_realtime_landing_display(5.25, data, phrases, active, env, None, theme, language="en")
    assert ld is not None
    deg, sub_txt, _, _, _ = ld
    assert "E5→G5" in sub_txt
    assert deg == "11"  # G over D7 is 11th


def test_long_cjk_card_and_tip_text_never_overflows_bounds(monkeypatch):
    """P1-8 & P2-3: 20-char CJK played_sub and 41-char CJK tip_text fit strictly within bounds."""
    fonts = load_font_bundle(scale=1.0, is_light=False)
    img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    draw = ScaledDraw(img, scale=1.0, font_set=fonts.get("__font_set__"))

    long_sub_20 = "二弦十品全推至大三音再回落主音柔和收束"  # 20 CJK chars
    fit_sub, f_sub = fit_text_to_width(draw, long_sub_20, fonts["card_sub"], max_width_log=286.0, min_scale=0.70)
    bb_sub = draw.textbbox((0, 0), fit_sub, font=f_sub)
    assert (bb_sub[2] - bb_sub[0]) <= 286.5

    long_tip_41 = "二弦十品全推至大三音持续揉弦后切入高把位十六分音符高速模进下行并精准落于属七和弦三音收束"  # 42 CJK chars
    fit_tip, f_tip = fit_text_to_width(draw, long_tip_41, fonts["tip_text"], max_width_log=780.0, min_scale=0.70)
    bb_tip = draw.textbbox((0, 0), fit_tip, font=f_tip)
    assert (bb_tip[2] - bb_tip[0]) <= 780.5

    # P2-3: Default Latin fallback warns cleanly when asked to render CJK text
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    from guitar_solo_visualizer.renderer import primitives
    primitives._WARNED_CJK_FALLBACK = False
    def_fonts = load_font_bundle(scale=1.0, is_light=False)
    def_draw = ScaledDraw(img, scale=1.0, font_set=def_fonts.get("__font_set__"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        def_draw.text_ink((100, 100), "测试中文", font=def_fonts["card_sub"], fill=(255, 255, 255))
    assert any("CJK" in str(w.message) for w in caught)


def test_all_input_overwrite_protection_config_logo_and_custom_font(tmp_path: Path):
    """Phase 2: Protect --config YAML, Logo PNG, and custom font paths (including hardlinks) from overwrite."""
    # 1) Hardlinked config.yaml passed as -o out.mp4 -> blocked, YAML intact
    cfg_file = tmp_path / "cfg.yaml"
    logo_file = tmp_path / "preview_dark_souls_001.00s.png"
    Image.new("RGBA", (32, 32), (200, 50, 50, 255)).save(logo_file)
    orig_logo = logo_file.read_bytes()

    fake_font = tmp_path / "custom_font.ttf"
    fake_font.write_bytes(b"FAKEFONTBYTES")
    orig_font = fake_font.read_bytes()

    cfg_text = (
        f"inputs:\n"
        f"  video: '{DEMO_DIR / 'demo_video.mp4'}'\n"
        f"  tab: '{DEMO_DIR / 'demo_solo.gp'}'\n"
        f"logos:\n"
        f"  - path: '{logo_file}'\n"
        f"fonts:\n"
        f"  latin_bold: '{fake_font}'\n"
    )
    cfg_file.write_text(cfg_text, encoding="utf-8")
    orig_cfg = cfg_file.read_bytes()

    cfg_hl = tmp_path / "cfg_hardlink.mp4"
    os.link(cfg_file, cfg_hl)
    assert cli_main(["render", "--config", str(cfg_file), "--workers", "1", "-o", str(cfg_hl)]) != 0
    assert cfg_file.read_bytes() == orig_cfg

    # 2) Preview colliding with configured Logo PNG -> blocked, Logo PNG intact
    assert cli_main([
        "preview",
        "--config", str(cfg_file),
        "--times", "1.0",
        "--resolution", "720p",
        "--workers", "1",
        "--out-dir", str(tmp_path),
    ]) != 0
    assert logo_file.read_bytes() == orig_logo

    # 3) Hardlinked custom font passed as -o out.mp4 -> blocked, font intact
    font_hl = tmp_path / "font_hardlink.mp4"
    os.link(fake_font, font_hl)
    assert cli_main(["render", "--config", str(cfg_file), "--workers", "1", "-o", str(font_hl)]) != 0
    assert fake_font.read_bytes() == orig_font


def test_render_broken_analysis_graceful_fallback_and_temp_cleanup(tmp_path: Path):
    """Phase 2: `gsv render --analysis broken.json` gracefully degrades to zero-AI exit 0 and cleans temp WAV."""
    import tempfile

    broken = tmp_path / "broken.json"
    broken.write_text("NOT JSON AT ALL {{{", encoding="utf-8")
    out_mp4 = tmp_path / "degraded_out.mp4"

    before_tmps = set(Path(tempfile.gettempdir()).glob("gsv_work_*"))
    rc = cli_main([
        "render",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(broken),
        "--resolution", "720p",
        "--fps", "15",
        "--trim-start", "0.0",
        "--trim-end", "0.5",
        "--workers", "1",
        "-o", str(out_mp4),
    ])
    after_tmps = set(Path(tempfile.gettempdir()).glob("gsv_work_*"))
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 5_000
    assert after_tmps - before_tmps == set()


def test_video_cache_start_past_eof_matches_preview_last_frame():
    """Phase 2: When start >= video duration, full-clip cache and single-frame preview return identical last-frame pixels."""
    import io
    import numpy as np
    from guitar_solo_visualizer.renderer.video_cache import load_single_cam_frame

    vid = DEMO_DIR / "demo_video.mp4"
    scale = 2.0 / 3.0
    frames, _ = load_live_cam_frames(vid, offset_sec=25.0, total_dur=1.0, scale=scale, cam_fps=15)
    prev_jpg = load_single_cam_frame(vid, 25.0, scale)

    arr_cache = np.asarray(Image.open(io.BytesIO(frames[0])).convert("RGB"), dtype=np.int16)
    arr_prev = np.asarray(Image.open(io.BytesIO(prev_jpg)).convert("RGB"), dtype=np.int16)
    assert arr_cache.shape == arr_prev.shape
    assert float(np.mean(np.abs(arr_cache - arr_prev))) < 1.5


def test_bend_fretboard_anchor_geometry_and_right_edge_fret_guard():
    """Appended Pedagogy Fix: Bend orb stays <0.35*str_gap from true string, zero orb at fret+2, no clipped edge fret numbers."""
    import numpy as np
    from guitar_solo_visualizer.renderer.fretboard_layer import (
        build_phrases_with_patterns,
        compute_bend_orb_offset_y,
        draw_fretboard,
        fret_number_fits,
    )
    from guitar_solo_visualizer.renderer.primitives import FB_Y0, FB_Y1, MX_L, MX_R, make_glow_sprite

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
    str_gap = ((fb_y1 - fb_y0) - 56.0) / 5.0

    # 1) Geometric invariant across half/full/1.5-step bends & both bend directions + vibrato
    for semi in (1, 2, 3):
        for bdir in (1.0, -1.0):
            for vib_w in (0.0, 0.5, 1.0):
                dy = compute_bend_orb_offset_y(semi, str_gap, bdir, 1.0, vib_wave=vib_w, vib_in=1.0)
                assert abs(dy) < 0.35 * str_gap

    # 2) Right/left edge fret-number clipping guard
    assert fret_number_fits(fb_x1 - 24.0, half_w=14.0, fb_x0=fb_x0, fb_x1=fb_x1, margin=6.0) is True
    assert fret_number_fits(fb_x1 - 12.0, half_w=14.0, fb_x0=fb_x0, fb_x1=fb_x1, margin=6.0) is False
    assert fret_number_fits(fb_x0 + 10.0, half_w=14.0, fb_x0=fb_x0, fb_x1=fb_x1, margin=6.0) is False

    # 3) Pixel verification: S1 fret 17 full bend must anchor on String 1 Fret 17 with NO golden destination orb at Fret 19!
    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    canvas = np.zeros((1920, 1080, 3), dtype=np.float32)
    glows = {k: make_glow_sprite(80, theme["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    note = {
        "idx": 0, "bar": 1, "t0": 1.0, "t1": 2.0, "string": 1, "fret": 17,
        "midi": 81, "pitch_name": "A5", "role": "color", "techs": ["bend"],
        "bend_val": 100, "bend_type": "bend", "tap": False, "dead": False,
    }
    raw_ph = [{
        "t0": 0.0, "t1": 3.0, "backing": "Am7", "deg_sub": "ii · Key G",
        "b_root": "A", "b_mode": "min", "target_fret": 17.0, "accent_k": "gold", "edge_mode": "seq",
    }]
    phrases = build_phrases_with_patterns(raw_ph, [note], use_1=False)
    data = {"notes": [note], "use_flats": False, "tuning_strings": ["E", "B", "G", "D", "A", "E"]}

    cam_fret, cam_span = 17.0, 10.0
    draw_fretboard(
        img, canvas, None, glows, fonts, theme, 1.0,
        1.5, 0.5, data, phrases, 0, phrases[0], note, 1.0,
        cam_fret, cam_span, 15.0, 19.0,
        show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
    )
    arr = np.asarray(img, dtype=np.uint8)
    px_per_fret = (fb_x1 - fb_x0) / cam_span
    f_start = cam_fret - cam_span / 2.0
    x17 = int(round(fb_x0 + (17 - 0.5 - f_start) * px_per_fret))
    x19 = int(round(fb_x0 + (19 - 0.5 - f_start) * px_per_fret))
    y_str1 = int(round(fb_y0 + 28.0))
    y_str2 = int(round(fb_y0 + 28.0 + str_gap))

    # Measure bright golden pixels around (x17, y_str1..y_str2)
    patch17 = arr[y_str1 - 30 : y_str2 + 30, x17 - 15 : x17 + 15]
    gold_mask17 = (patch17[:, :, 0] > 200) & (patch17[:, :, 1] > 140) & (patch17[:, :, 3] > 200)
    ys17 = np.where(gold_mask17)[0] + (y_str1 - 30)
    assert len(ys17) > 80
    centroid_y17 = float(np.mean(ys17))
    assert abs(centroid_y17 - y_str1) < 0.35 * str_gap

    # Fret 19 on String 1 must have NO solid golden destination orb!
    patch19 = arr[y_str1 - 14 : y_str1 + 14, x19 - 14 : x19 + 14]
    gold_mask19 = (patch19[:, :, 0] > 200) & (patch19[:, :, 1] > 140) & (patch19[:, :, 3] > 200)
    assert int(np.sum(gold_mask19)) < 15


def test_short_trim_under_half_second_renders_without_broken_pipe(tmp_path: Path):
    """Cat 2: Trimming < 0.5s (0.25s @ 12fps) renders cleanly with exit 0 and valid audio+video streams."""
    out_mp4 = tmp_path / "short_025s.mp4"
    rc = cli_main([
        "render",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--resolution", "720p",
        "--fps", "12",
        "--trim-start", "0.0",
        "--trim-end", "0.25",
        "--workers", "1",
        "-o", str(out_mp4),
    ])
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 3_000
    info = probe_video_stream(out_mp4)
    assert info["width"] == 720
    assert info["height"] == 1280
    assert info["has_audio"] is True
    assert 0.16 <= info["duration"] <= 0.35


def test_preview_warning_forwarding_and_out_dir_flag_hint(tmp_path: Path, capsys):
    """Cat 3 & Cat 5: Preview forwards analysis warnings to stderr AND overwrite error hints `--out-dir`."""
    # 1) Analysis warning forwarded to stderr during preview
    warn_an = tmp_path / "warn_analysis.json"
    warn_an.write_text('{"phrases": [{"bar_start": 1, "bar_end": 99, "backing_chord": "G"}]}', encoding="utf-8")
    out_dir = tmp_path / "prev_warn"
    rc = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--analysis", str(warn_an),
        "--resolution", "720p",
        "--times", "1.0",
        "--workers", "1",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Warning:" in captured.err and "clamped" in captured.err

    # 2) Preview overwrite collision recommends `--out-dir`, NOT `-o / --out`
    logo_p = tmp_path / "preview_dark_souls_001.00s.png"
    Image.new("RGBA", (24, 24), (200, 100, 50, 255)).save(logo_p)
    cfg_p = tmp_path / "prev_collide.yaml"
    cfg_p.write_text(
        f"inputs:\n  video: '{DEMO_DIR / 'demo_video.mp4'}'\n  tab: '{DEMO_DIR / 'demo_solo.gp'}'\n"
        f"logos:\n  - path: '{logo_p}'\n",
        encoding="utf-8",
    )
    rc_col = cli_main([
        "preview",
        "--config", str(cfg_p),
        "--times", "1.0",
        "--resolution", "720p",
        "--workers", "1",
        "--out-dir", str(tmp_path),
    ])
    assert rc_col != 0
    err_col = capsys.readouterr().err
    assert "--out-dir" in err_col
    assert "-o / --out" not in err_col


def test_octave_display_light_transition_wcag_contrast_and_headless_zh_fallback(tmp_path: Path, monkeypatch):
    """Cat 4: Explicit bend octaves, >=4.5:1 WCAG contrast on minimal_light transition frame, and zh->en fallback without CJK fonts."""
    import numpy as np
    from guitar_solo_visualizer.renderer import primitives
    from guitar_solo_visualizer.renderer.cards_layer import draw_three_cards
    from guitar_solo_visualizer.renderer.primitives import CARD_Y0, CARD_Y1, MX_L, effective_ui_language

    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    # 1) Bend octave display in Card 3
    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    report = load_analysis_for_song(song, DEMO_DIR / "analysis.sample.json", language="en")
    song = apply_analysis_to_song(song, report)
    data = song.to_dict()
    light_theme = get_theme("minimal_light")
    phrases, played_blocks, _ = _build_ui_timelines(data, light_theme)

    active_b1, env_b1 = find_active_note(data["notes"], 1.0)
    ld1 = get_realtime_landing_display(1.0, data, phrases, active_b1, env_b1, None, light_theme, language="en")
    assert ld1 is not None and "A4→B4" in ld1[1]

    # 2) WCAG contrast at EXACT phrase transition timestamp t == played_blocks[1]["t0"] in minimal_light
    t_trans = played_blocks[1]["t0"]
    img = Image.new("RGBA", (1080, 1920), (255, 255, 255, 255))
    fonts_l = load_font_bundle(1.0, is_light=True)
    draw_three_cards(img, fonts_l, light_theme, 1.0, t_trans, data, phrases, phrases[1], played_blocks, None, 0.0, None, language="en")
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    card2_x0 = MX_L + 318 + 21
    # Sample darkest text ink pixel inside Card 2 hero region and subtitle region against white (255, 255, 255)
    hero_patch = arr[CARD_Y0 + 70 : CARD_Y0 + 140, card2_x0 + 30 : card2_x0 + 288]
    sub_patch = arr[CARD_Y0 + 148 : CARD_Y0 + 184, card2_x0 + 30 : card2_x0 + 288]
    darkest_hero = tuple(int(v) for v in hero_patch.reshape(-1, 3)[np.argmin(hero_patch.mean(axis=2))])
    darkest_sub = tuple(int(v) for v in sub_patch.reshape(-1, 3)[np.argmin(sub_patch.mean(axis=2))])
    assert _contrast(darkest_hero, (255, 255, 255)) >= 4.5, f"Hero contrast too low: {darkest_hero}"
    assert _contrast(darkest_sub, (255, 255, 255)) >= 5.0, f"Sub contrast too low: {darkest_sub}"

    # 3) Headless Latin-only font environment auto-downgrades built-in zh chrome to en with RuntimeWarning
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    primitives._WARNED_CJK_FALLBACK = False
    def_fonts = load_font_bundle(1.0, is_light=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eff = effective_ui_language("zh", def_fonts["__font_set__"])
    assert eff == "en"
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)

    # End-to-end preview with --language zh under disabled system fonts succeeds cleanly
    out_zh = tmp_path / "headless_zh"
    assert cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--language", "zh",
        "--resolution", "720p",
        "--times", "1.0",
        "--workers", "1",
        "--out-dir", str(out_zh),
    ]) == 0
    assert len(list(out_zh.glob("*.png"))) == 1


def test_bend_badge_attack_frame_wcag_contrast_right_edge_flip_and_headless_custom_cjk_degrade(monkeypatch):
    """Fix 3 & Fix 4: Bend badge attack-frame WCAG >=4.5:1 (dark & light), right-edge flip, zero tofu on custom CJK."""
    import numpy as np
    from guitar_solo_visualizer.renderer import primitives
    from guitar_solo_visualizer.renderer.fretboard_layer import build_phrases_with_patterns, draw_fretboard
    from guitar_solo_visualizer.renderer.primitives import (
        FB_Y0,
        FB_Y1,
        MX_L,
        MX_R,
        _CJK_RE,
        degrade_cjk_to_ascii,
        make_glow_sprite,
        sanitize_text_for_font,
    )

    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
    str_gap = ((fb_y1 - fb_y0) - 56.0) / 5.0

    # 1) Attack-frame (age == 0.0) bend badge WCAG >= 4.5:1 in BOTH dark_souls and minimal_light
    for theme_name in ("dark_souls", "minimal_light"):
        theme = get_theme(theme_name)
        fonts = load_font_bundle(1.0, is_light=theme["is_light"])
        bg_c = (255, 255, 255, 255) if theme["is_light"] else (18, 15, 13, 255)
        img = Image.new("RGBA", (1080, 1920), bg_c)
        canvas = np.zeros((1920, 1080, 3), dtype=np.float32)
        glows = {k: make_glow_sprite(80, theme["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
        note = {
            "idx": 0, "bar": 1, "t0": 1.0, "t1": 2.0, "string": 1, "fret": 17,
            "midi": 81, "pitch_name": "A5", "role": "color", "techs": ["bend"],
            "bend_val": 100, "bend_type": "bend", "tap": False, "dead": False,
        }
        raw_ph = [{
            "t0": 0.0, "t1": 3.0, "backing": "Am7", "deg_sub": "ii · Key G",
            "b_root": "A", "b_mode": "min", "target_fret": 17.0, "accent_k": "gold", "edge_mode": "seq",
        }]
        phrases = build_phrases_with_patterns(raw_ph, [note], use_1=theme["use_root_1"])
        data = {"notes": [note], "use_flats": False, "tuning_strings": ["E", "B", "G", "D", "A", "E"]}

        # Exact attack frame t == note["t0"] (age = 0.0)!
        draw_fretboard(
            img, canvas, None, glows, fonts, theme, 1.0,
            1.0, 0.5, data, phrases, 0, phrases[0], note, 1.0,
            17.0, 10.0, 15.0, 19.0,
            show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
        )
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        px_per_fret = (fb_x1 - fb_x0) / 10.0
        ax17 = int(round(fb_x0 + (17 - 0.5 - 12.0) * px_per_fret))
        y_pill = int(round(fb_y0 + 28.0 + 18.0))
        patch = arr[y_pill - 8 : y_pill + 8, ax17 + 44 : ax17 + 128]
        pill_bg = theme["pill_bg"]
        # Pick highest-contrast foreground text pixel inside the pill patch
        flat = patch.reshape(-1, 3)
        dists = np.sum((flat.astype(np.int32) - np.array(pill_bg, dtype=np.int32)) ** 2, axis=1)
        fg_rgb = tuple(int(v) for v in flat[int(np.argmax(dists))])
        ratio = _contrast(fg_rgb, pill_bg)
        assert ratio >= 4.5, f"{theme_name} bend badge attack-frame contrast too low: {ratio:.2f}:1 ({fg_rgb} on {pill_bg})"

    # 2) Right-edge bend flips badge cleanly to LEFT side (no orb overlap!)
    theme_d = get_theme("dark_souls")
    fonts_d = load_font_bundle(1.0, is_light=False)
    img_r = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
    canvas_r = np.zeros((1920, 1080, 3), dtype=np.float32)
    glows_r = {k: make_glow_sprite(80, theme_d["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    note_r = {
        "idx": 0, "bar": 1, "t0": 1.0, "t1": 2.0, "string": 1, "fret": 21,
        "midi": 85, "pitch_name": "C#6", "role": "color", "techs": ["bend"],
        "bend_val": 100, "bend_type": "bend", "tap": False, "dead": False,
    }
    raw_ph_r = [{
        "t0": 0.0, "t1": 3.0, "backing": "Am7", "deg_sub": "ii · Key G",
        "b_root": "A", "b_mode": "min", "target_fret": 17.0, "accent_k": "gold", "edge_mode": "seq",
    }]
    phrases_r = build_phrases_with_patterns(raw_ph_r, [note_r], use_1=False)
    draw_fretboard(
        img_r, canvas_r, None, glows_r, fonts_d, theme_d, 1.0,
        1.5, 0.5, {"notes": [note_r], "use_flats": False, "tuning_strings": ["E", "B", "G", "D", "A", "E"]},
        phrases_r, 0, phrases_r[0], note_r, 1.0,
        17.0, 10.0, 15.0, 21.0,
        show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
    )
    arr_r = np.asarray(img_r.convert("RGB"), dtype=np.uint8)
    px_per_fret = (fb_x1 - fb_x0) / 10.0
    ax21 = int(round(fb_x0 + (21 - 0.5 - 12.0) * px_per_fret))
    y_pill_r = int(round(fb_y0 + 28.0 + 0.21 * str_gap + 18.0))
    left_patch = arr_r[y_pill_r - 8 : y_pill_r + 8, max(0, ax21 - 125) : max(1, ax21 - 42)]
    # Gold badge pixels must appear cleanly on the LEFT side of fret 21!
    gold_left = (left_patch[:, :, 0] > 180) & (left_patch[:, :, 1] > 130)
    assert int(np.sum(gold_left)) > 40

    # 3) Custom mixed & pure CJK text degrades cleanly under Latin-only fonts (zero CJK/tofu + RuntimeWarning)
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    primitives._WARNED_CJK_FALLBACK = False
    def_fonts = load_font_bundle(1.0, is_light=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mixed_out = sanitize_text_for_font("Am9 · 17品全推至B5", def_fonts["tip_text"])
        pure_out = degrade_cjk_to_ascii("全推落点", fallback="Full Bend")
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert not _CJK_RE.search(mixed_out)
    assert "Am9" in mixed_out and "17" in mixed_out and "B5" in mixed_out
    assert pure_out == "Full Bend"


def test_dark_souls_transition_wcag_and_cross_boundary_harmony_and_cjk_phrase_warn_and_tab_m_label(tmp_path: Path, monkeypatch):
    """Verify dark_souls transition WCAG >=4.5:1, cross-boundary Card3==Fretboard harmony, CJK phrase RuntimeWarning, and TAB M-label visibility."""
    import json
    import numpy as np
    from guitar_solo_visualizer.renderer.cards_layer import draw_three_cards
    from guitar_solo_visualizer.renderer.primitives import (
        CARD_Y0,
        MX_L,
        TAB_Y0,
        make_glow_sprite,
        resolve_active_note_phrase,
    )
    from guitar_solo_visualizer.renderer.tab_layer import draw_top_tab_zone
    from guitar_solo_visualizer.theory.chords import interval_for

    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    song = parse_tab(DEMO_DIR / "demo_solo.gp")
    report = load_analysis_for_song(song, DEMO_DIR / "analysis.sample.json", language="en")
    song = apply_analysis_to_song(song, report)
    data = song.to_dict()
    dark_theme = get_theme("dark_souls")
    phrases, played_blocks, _ = _build_ui_timelines(data, dark_theme)

    # 1) dark_souls Card 2 transition frame WCAG >= 4.5:1 hero & >= 5.0:1 subtitle (including magenta accent!)
    fonts_d = load_font_bundle(1.0, is_light=False)
    card_bg = dark_theme["card_fill"][:3]
    card2_x0 = MX_L + 318 + 21
    for blk_idx in (1, 2, 3):  # cyan, tap, magenta transitions
        t_tr = played_blocks[blk_idx]["t0"]
        img = Image.new("RGBA", (1080, 1920), (11, 10, 9, 255))
        draw_three_cards(img, fonts_d, dark_theme, 1.0, t_tr, data, phrases, phrases[blk_idx], played_blocks, None, 0.0, None, language="en")
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        hero_p = arr[CARD_Y0 + 70 : CARD_Y0 + 140, card2_x0 + 30 : card2_x0 + 288]
        sub_p = arr[CARD_Y0 + 148 : CARD_Y0 + 184, card2_x0 + 30 : card2_x0 + 288]
        bright_hero = tuple(int(v) for v in hero_p.reshape(-1, 3)[np.argmax(hero_p.mean(axis=2))])
        bright_sub = tuple(int(v) for v in sub_p.reshape(-1, 3)[np.argmax(sub_p.mean(axis=2))])
        assert _contrast(bright_hero, card_bg) >= 4.5, f"dark_souls hero contrast low on blk {blk_idx}: {bright_hero}"
        assert _contrast(bright_sub, card_bg) >= 5.0, f"dark_souls sub contrast low on blk {blk_idx}: {bright_sub}"

    # 2) Cross-chord boundary 3ms before Bar 2 (Em7 at t=1.500s): no premature cross-chord jump AND Card 3 == Fretboard degree
    t_pre = 1.497
    act_guarded, _ = find_active_note(data["notes"], t_pre, phrase_t1=phrases[0]["t1"])
    assert act_guarded is None or act_guarded["t0"] < 1.500
    bar2_note = next(n for n in data["notes"] if n["bar"] == 2)
    ld_pre = get_realtime_landing_display(t_pre, data, phrases, bar2_note, 1.0, None, dark_theme, language="en")
    ph_fb = resolve_active_note_phrase(phrases, bar2_note, t_pre)
    fb_deg = interval_for(bar2_note["pitch_name"], ph_fb["b_root"], ph_fb["b_mode"], use_1=dark_theme["use_root_1"])
    assert ld_pre is not None and ld_pre[0] == fb_deg

    # 3) English UI + English title + CJK-containing custom phrase + Latin-only fonts emits RuntimeWarning on preview AND render
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")
    cjk_phrase_an = tmp_path / "en_title_zh_phrase.json"
    cjk_phrase_an.write_text(
        json.dumps({
            "title": "English Title",
            "artist": "English Artist",
            "key": "G",
            "phrases": [
                {"bar_start": 1, "bar_end": 4, "backing_chord": "G", "played_sub": "全推落点", "tip_tag": "推弦", "tip_text": "1弦推弦至B5"}
            ],
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught_prev:
        warnings.simplefilter("always")
        rc_p = cli_main([
            "preview",
            "--video", str(DEMO_DIR / "demo_video.mp4"),
            "--tab", str(DEMO_DIR / "demo_solo.gp"),
            "--analysis", str(cjk_phrase_an),
            "--language", "en",
            "--resolution", "720p",
            "--times", "1.0",
            "--workers", "1",
            "--out-dir", str(tmp_path / "cjk_prev"),
        ])
    assert rc_p == 0
    assert any(issubclass(w.category, RuntimeWarning) and "CJK" in str(w.message) for w in caught_prev)

    with warnings.catch_warnings(record=True) as caught_ren:
        warnings.simplefilter("always")
        rc_r = cli_main([
            "render",
            "--video", str(DEMO_DIR / "demo_video.mp4"),
            "--tab", str(DEMO_DIR / "demo_solo.gp"),
            "--analysis", str(cjk_phrase_an),
            "--language", "en",
            "--resolution", "720p",
            "--fps", "12",
            "--trim-start", "0.0",
            "--trim-end", "0.25",
            "--workers", "1",
            "-o", str(tmp_path / "cjk_ren.mp4"),
        ])
    assert rc_r == 0
    assert any(issubclass(w.category, RuntimeWarning) and "CJK" in str(w.message) for w in caught_ren)

    # 4) TAB M2 label crossing directly over playhead glow is NOT erased!
    monkeypatch.delenv("GSV_DISABLE_SYSTEM_FONTS", raising=False)
    img_tab = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
    canvas_tab = np.zeros((1920, 1080, 3), dtype=np.float32)
    glows_tab = {k: make_glow_sprite(80, dark_theme["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    # Choose timestamp so Bar 2's M2 label (bx + 6) sits right inside the playhead glow [playhead_x - 44, playhead_x]
    # scroll_pps = 420.0 -> bx = 240 + (1.50 - t)*420 = 220 when t = 1.50 + 20/420 = 1.5476s
    draw_top_tab_zone(img_tab, canvas_tab, glows_tab, fonts_d, dark_theme, 1.0, 1.5476, data, None, 0.0, intro_enabled=False)
    arr_t = np.asarray(img_tab.convert("RGB"), dtype=np.uint8)
    tx0 = MX_L + 96
    ty0 = TAB_Y0 + 46
    # M2 label sits at x = tx0 + 226..252, y = ty0 + 8..24
    m_patch = arr_t[ty0 + 8 : ty0 + 26, tx0 + 224 : tx0 + 252]
    # Bright muted text pixels (~190, 178, 158) must clearly survive over the dark/teal playhead glow!
    bright_text_px = np.sum((m_patch[:, :, 0] > 140) & (m_patch[:, :, 1] > 130))
    assert int(bright_text_px) > 12


def test_true_last_frame_60fps_past_eof_preview_and_render(tmp_path: Path):
    """Past-EOF preview and render on a 60fps video must hold the exact last frame (frame 59 = blue), NOT frame 56 (red)."""
    import io
    import subprocess
    import numpy as np
    from guitar_solo_visualizer.renderer.primitives import CAM_X0, CAM_X1, CAM_Y0, CAM_Y1
    from guitar_solo_visualizer.renderer.video_cache import load_live_cam_frames, load_single_cam_frame

    # Synthesize a 1.0s 60fps MP4: frames 0..58 pure RED (255, 0, 0), frame 59 pure BLUE (0, 0, 255)
    vid_60 = tmp_path / "sixty_fps_red_to_blue.mp4"
    w_s, h_s = 160, 96
    red_frame = np.zeros((h_s, w_s, 3), dtype=np.uint8)
    red_frame[:, :, 0] = 255
    blue_frame = np.zeros((h_s, w_s, 3), dtype=np.uint8)
    blue_frame[:, :, 2] = 255
    raw_stream = (red_frame.tobytes() * 59) + blue_frame.tobytes()

    cmd = [
        "ffmpeg", "-v", "error", "-y", "-threads", "2",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_s}x{h_s}", "-r", "60", "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
        str(vid_60),
    ]
    proc = subprocess.run(cmd, input=raw_stream, capture_output=True, check=True)
    assert proc.returncode == 0 and vid_60.exists()

    def _assert_is_blue(jpg_bytes: bytes, label: str):
        im = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
        arr = np.asarray(im, dtype=np.uint8)
        ch, cw = arr.shape[0] // 2, arr.shape[1] // 2
        patch = arr[ch - 10 : ch + 10, cw - 10 : cw + 10]
        r_m, g_m, b_m = float(patch[:, :, 0].mean()), float(patch[:, :, 1].mean()), float(patch[:, :, 2].mean())
        assert b_m > 180.0 and r_m < 60.0, f"{label} expected pure blue last frame, got RGB=({r_m:.1f},{g_m:.1f},{b_m:.1f})"

    # 1) Direct single-frame preview seek past EOF (1.5s > 1.0s)
    _assert_is_blue(load_single_cam_frame(vid_60, 1.5, scale=0.5), "load_single_cam_frame(1.5s)")
    # 2) Direct render cache starting past EOF (offset=1.5s)
    frames_eof, _ = load_live_cam_frames(vid_60, 1.5, 0.4, scale=0.5, cam_fps=15)
    _assert_is_blue(frames_eof[0], "load_live_cam_frames(offset=1.5s)")
    # 3) Direct render cache starting at 0.0s and extending past EOF (total_dur=1.4s) -> tail hold frame must be BLUE
    frames_cross, _ = load_live_cam_frames(vid_60, 0.0, 1.4, scale=0.5, cam_fps=15)
    _assert_is_blue(frames_cross[-1], "load_live_cam_frames(cross-EOF tail)")

    # 4) End-to-end CLI preview & render with --video-offset 1.5
    prev_dir = tmp_path / "prev_eof_blue"
    rc_p = cli_main([
        "preview",
        "--video", str(vid_60),
        "--audio", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--video-offset", "1.5",
        "--resolution", "720p",
        "--times", "0.2",
        "--workers", "1",
        "--out-dir", str(prev_dir),
    ])
    assert rc_p == 0
    png_out = next(prev_dir.glob("*.png"))
    arr_p = np.asarray(Image.open(png_out).convert("RGB"), dtype=np.uint8)
    s_720 = 720.0 / 1080.0
    cy_mid = int(round(0.5 * (CAM_Y0 + CAM_Y1) * s_720))
    cx_mid = int(round(0.5 * (CAM_X0 + CAM_X1) * s_720))
    cam_patch_p = arr_p[cy_mid - 15 : cy_mid + 15, cx_mid - 15 : cx_mid + 15]
    assert float(cam_patch_p[:, :, 2].mean()) > 160.0 and float(cam_patch_p[:, :, 0].mean()) < 65.0

    ren_out = tmp_path / "ren_eof_blue.mp4"
    rc_r = cli_main([
        "render",
        "--video", str(vid_60),
        "--audio", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--video-offset", "1.5",
        "--trim-start", "0.0",
        "--trim-end", "0.25",
        "--resolution", "720p",
        "--fps", "12",
        "--workers", "1",
        "-o", str(ren_out),
    ])
    assert rc_r == 0 and ren_out.exists()
    frame_png = tmp_path / "ren_f0.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(ren_out), "-frames:v", "1", str(frame_png)],
        check=True,
    )
    arr_r = np.asarray(Image.open(frame_png).convert("RGB"), dtype=np.uint8)
    cam_patch_r = arr_r[cy_mid - 15 : cy_mid + 15, cx_mid - 15 : cx_mid + 15]
    assert float(cam_patch_r[:, :, 2].mean()) > 150.0 and float(cam_patch_r[:, :, 0].mean()) < 75.0


def test_rational_frame_boundary_135bpm_3_2_to_12_16_exact_frame_32(tmp_path: Path):
    """At 135 BPM, Bar 1 (3/2 = 8/3s) -> Bar 2 (12/16) must switch on exact frame 32 (t=32/12s) with zero 1-frame lag."""
    import zipfile
    from guitar_solo_visualizer.renderer.primitives import get_by_time
    from guitar_solo_visualizer.renderer.tab_layer import _active_time_signature

    gpif = """<?xml version="1.0" encoding="utf-8"?>
<GPIF>
  <Score><Title>Rational Boundary 135BPM</Title><Artist>Tester</Artist></Score>
  <MasterTrack>
    <Automations>
      <Automation><Type>Tempo</Type><Linear>false</Linear><Bar>0</Bar><Position>0</Position><Value>135 2</Value></Automation>
    </Automations>
  </MasterTrack>
  <Tracks>
    <Track id="0">
      <Properties>
        <Property name="Tuning"><Pitches>40 45 50 55 59 64</Pitches></Property>
        <Property name="DiagramCollection">
          <Items>
            <Item id="1" name="Am7"/>
            <Item id="2" name="Fmaj7"/>
          </Items>
        </Property>
      </Properties>
    </Track>
  </Tracks>
  <MasterBars>
    <MasterBar><Time>3/2</Time><Bars>0</Bars></MasterBar>
    <MasterBar><Time>12/16</Time><Bars>1</Bars></MasterBar>
  </MasterBars>
  <Bars>
    <Bar id="0"><Voices>0 -1 -1 -1</Voices></Bar>
    <Bar id="1"><Voices>1 -1 -1 -1</Voices></Bar>
  </Bars>
  <Voices>
    <Voice id="0"><Beats>0 1</Beats></Voice>
    <Voice id="1"><Beats>2</Beats></Voice>
  </Voices>
  <Beats>
    <Beat id="0"><Rhythm ref="0"/><Chord>1</Chord><Notes>0</Notes></Beat>
    <Beat id="1"><Rhythm ref="1"/><Notes>0</Notes></Beat>
    <Beat id="2"><Rhythm ref="2"/><Chord>2</Chord><Notes>0</Notes></Beat>
  </Beats>
  <Rhythms>
    <Rhythm id="0"><NoteValue>Whole</NoteValue></Rhythm>
    <Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm>
    <Rhythm id="2"><NoteValue>Half</NoteValue><AugmentationDot count="1"/></Rhythm>
  </Rhythms>
  <Notes>
    <Note id="0"><Properties><Property name="String"><String>5</String></Property><Property name="Fret"><Fret>5</Fret></Property></Properties></Note>
  </Notes>
</GPIF>
"""
    gp_path = tmp_path / "rational_135.gp"
    with zipfile.ZipFile(gp_path, "w") as zf:
        zf.writestr("Content/score.gpif", gpif)

    song = parse_tab(gp_path)
    exact_boundary = 8.0 / 3.0  # 6 quarter notes @ 135 BPM = 2.6666666666666665s == 32/12s!
    assert abs(song.bars[0].t1 - exact_boundary) < 1e-12
    assert abs(song.bars[1].t0 - exact_boundary) < 1e-12

    rep = load_analysis_for_song(song, None, language="en")
    data = apply_analysis_to_song(song, rep).to_dict()
    phrases, _, _ = _build_ui_timelines(data, get_theme("dark_souls"))

    t_frame31 = 31.0 / 12.0
    t_frame32 = 32.0 / 12.0
    assert _active_time_signature(data["bars"], t_frame31) == ("3", "2")
    assert _active_time_signature(data["bars"], t_frame32) == ("12", "16")
    assert get_by_time(phrases, t_frame31)[0] == 0
    assert get_by_time(phrases, t_frame32)[0] == 1
    assert get_by_time(phrases, t_frame32)[1]["backing"] == "Fmaj7"
    # Sub-microsecond float rounding below boundary also snaps cleanly
    assert _active_time_signature(data["bars"], exact_boundary - 5e-7) == ("12", "16")
    assert get_by_time(phrases, exact_boundary - 5e-7)[0] == 1


def test_fretboard_left_edge_no_tuning_overlap_and_pickup_beat_lines():
    """Fretboard active orb near fb_x0 must never bleed over left tuning labels; pickup/17-16 beat lines stay clean."""
    import numpy as np
    from guitar_solo_visualizer.renderer.fretboard_layer import (
        build_phrases_with_patterns,
        compute_smooth_camera_frets,
        draw_fretboard,
    )
    from guitar_solo_visualizer.renderer.primitives import FB_Y0, FB_Y1, MX_L, make_glow_sprite
    from guitar_solo_visualizer.renderer.tab_layer import _bar_beat_line_fracs

    # 1) Pickup bar & subdivision-heavy meter beat-line fractions
    assert _bar_beat_line_fracs({"q0": 0.0, "q1": 0.75, "time_sig": "4/4"}) == []
    assert _bar_beat_line_fracs({"q0": 0.0, "q1": 1.5, "time_sig": "4/4"}) == [pytest.approx(1.0 / 1.5)]
    assert len(_bar_beat_line_fracs({"q0": 0.0, "q1": 3.0, "time_sig": "12/16"})) == 3
    assert len(_bar_beat_line_fracs({"q0": 0.0, "q1": 4.25, "time_sig": "17/16"})) == 4
    assert len(_bar_beat_line_fracs({"q0": 0.0, "q1": 5.0, "time_sig": "3+2/4"})) == 1

    # 2) Open-string bar 1 + low-fret bar 2 looks ahead to low frets (NOT fret 7) and frames f_start == 0.0
    theme = get_theme("dark_souls")
    data = {
        "key_label": "E",
        "use_flats": False,
        "notes": [
            {"idx": 0, "bar": 1, "t0": 0.0, "t1": 1.0, "string": 6, "fret": 0, "midi": 40, "pitch_name": "E2", "role": "chord", "techs": [], "bend_val": 0, "bend_type": "", "tap": False, "dead": False},
            {"idx": 1, "bar": 2, "t0": 1.0, "t1": 2.0, "string": 6, "fret": 1, "midi": 41, "pitch_name": "F2", "role": "color", "techs": [], "bend_val": 0, "bend_type": "", "tap": False, "dead": False},
            {"idx": 2, "bar": 2, "t0": 2.0, "t1": 3.0, "string": 6, "fret": 3, "midi": 43, "pitch_name": "G2", "role": "chord", "techs": [], "bend_val": 0, "bend_type": "", "tap": False, "dead": False},
        ],
        "phrases": [
            {"t0": 0.0, "t1": 1.0, "bar_start": 1, "bar_end": 1, "b_chord": "Em", "b_root": "E", "b_mode": "min", "p_chord": "Em", "p_sub": "Open", "roman": "i", "tip_tag": "M1", "tip_text": "Open E", "accent_k": "cyan"},
            {"t0": 1.0, "t1": 3.0, "bar_start": 2, "bar_end": 2, "b_chord": "Em", "b_root": "E", "b_mode": "min", "p_chord": "Em", "p_sub": "Low", "roman": "i", "tip_tag": "M2", "tip_text": "Fret 1-3", "accent_k": "gold"},
        ],
    }
    phrases, _, _ = _build_ui_timelines(data, theme)
    assert phrases[0]["target_fret"] <= 3.0, f"Open-string bar should look ahead to low frets, got {phrases[0]['target_fret']}"
    cam_f, cam_s = compute_smooth_camera_frets(36, 12, data["notes"], phrases)
    assert cam_f[0] - 0.5 * cam_s[0] <= 0.01  # nut is visible on frame 0!

    # 3) Left-edge orb protection: draw active orb on fret 0 AND fret 1 right against fb_x0, verify ZERO cyan/gold orb pixels on tuning label strip!
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(80, theme["cyan"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    fb_x0 = MX_L + 46
    for note_test, cam_c in ((data["notes"][0], 5.0), (data["notes"][1], 5.45)):
        # Baseline image with NO active note (only tuning labels on left strip)
        img_base = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
        canvas_b = np.zeros((1920, 1080, 3), dtype=np.float32)
        draw_fretboard(
            img_base, canvas_b, None, glows, fonts, theme, 1.0, 0.2, 0.5,
            data, phrases, 0, phrases[0], None, 0.0, cam_c, 10.0, 1.0, 5.0,
            show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
        )
        # Active-orb image
        img_act = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
        canvas_a = np.zeros((1920, 1080, 3), dtype=np.float32)
        draw_fretboard(
            img_act, canvas_a, None, glows, fonts, theme, 1.0, note_test["t0"] + 0.1, 0.5,
            data, phrases, 0, phrases[0], note_test, 1.0, cam_c, 10.0, 1.0, 5.0,
            show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
        )
        arr_a = np.asarray(img_act.convert("RGB"), dtype=np.uint8)
        # Left tuning-label strip strictly inside [MX_L + 4, fb_x0 - 2] (excluding string-name highlight text itself):
        # No saturated orb fill (gold R>210,G>150,B<90 or bright cyan B>170,R<140) may leak into the tuning strip!
        strip = arr_a[FB_Y0 + 16 : FB_Y1 - 54, MX_L + 4 : fb_x0 - 2]
        leaked_cyan = (strip[:, :, 2] > 180) & (strip[:, :, 0] < 130)
        leaked_gold = (strip[:, :, 0] > 215) & (strip[:, :, 1] > 155) & (strip[:, :, 2] < 100)
        assert int(np.sum(leaked_cyan)) == 0 and int(np.sum(leaked_gold)) == 0, (
            f"Active orb leaked onto left tuning column for fret={note_test['fret']} cam={cam_c}"
        )


def test_bottom_tip_pill_transition_frame0_wcag_contrast_both_themes():
    """Bottom commentary pill chip and text must maintain WCAG >= 4.5:1 (>= 6:1 target) on exact transition frame 0 in both themes."""
    import numpy as np
    from guitar_solo_visualizer.renderer.cards_layer import draw_center_video
    from guitar_solo_visualizer.renderer.primitives import CAM_H, CAM_W, CAM_X0, CAM_X1, CAM_Y0, CAM_Y1
    from guitar_solo_visualizer.renderer.video_cache import build_cam_overlay_assets

    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    dark_cam = [np.full((CAM_H, CAM_W, 3), 24, dtype=np.uint8)]
    for theme_name in ("dark_souls", "minimal_light"):
        theme = get_theme(theme_name)
        fonts = load_font_bundle(1.0, is_light=theme["is_light"])
        cam_assets = build_cam_overlay_assets(1.0, theme["is_light"])
        for accent_k in ("cyan", "gold", "magenta", "tap"):
            video_tips = [
                {"t0": 0.0, "t1": 2.0, "chip": "M1", "text": "Opening phrase", "accent_k": "cyan"},
                {"t0": 2.0, "t1": 4.0, "chip": "BEND", "text": "Target note bends to fifth", "accent_k": accent_k},
            ]
            # Test over a real dark camera frame so contrast cannot rely on a light canvas underneath!
            bg_img = Image.new("RGBA", (1080, 1920), (20, 22, 26, 255))
            draw_center_video(
                bg_img, fonts, theme, 1.0, 2.0, 0.5, dark_cam, 30, cam_assets,
                {"accent_k": accent_k}, video_tips,
                live_badge="", badge_prog=1.0, tip_wipe=1.0,
            )
            arr = np.asarray(bg_img.convert("RGB"), dtype=np.uint8)
            by0, by1 = CAM_Y1 - 60, CAM_Y1 - 14
            pill_row = arr[by0 + 10 : by1 - 10, CAM_X0 + 80 : CAM_X1 - 80]

            # 1) Text region (right half of pill): bright foreground text vs dark pill background
            mid_x = pill_row.shape[1] // 2
            text_patch = pill_row[:, mid_x - 30 : mid_x + 150]
            flat_t = text_patch.reshape(-1, 3)
            lums_t = flat_t.mean(axis=1)
            bg_rgb = tuple(int(v) for v in np.median(flat_t[lums_t < 45], axis=0))
            fg_rgb = tuple(int(v) for v in flat_t[int(np.argmax(lums_t))])
            txt_ratio = _contrast(fg_rgb, bg_rgb)
            assert txt_ratio >= 6.0, f"{theme_name}/{accent_k} tip text transition contrast={txt_ratio:.2f}:1 ({fg_rgb} on {bg_rgb})"

            # 2) Chip region: locate bright colored chip pixels, compare darkest chip ink pixel vs median chip fill
            chip_lums = np.apply_along_axis(_rel_lum, 2, pill_row)
            chip_mask = chip_lums > 0.22
            ys_c, xs_c = np.where(chip_mask)
            assert len(xs_c) > 60, f"{theme_name}/{accent_k} chip not visible on transition frame 0"
            cx_lo, cx_hi = int(xs_c.min()), int(xs_c.min()) + min(90, int(xs_c.max() - xs_c.min()))
            chip_patch = pill_row[int(ys_c.min()) : int(ys_c.max()) + 1, cx_lo : cx_hi + 1]
            flat_c = chip_patch.reshape(-1, 3)
            lums_c = np.array([_rel_lum(px) for px in flat_c])
            chip_fill_rgb = tuple(int(v) for v in np.median(flat_c[lums_c > 0.22], axis=0))
            chip_ink_rgb = tuple(int(v) for v in flat_c[int(np.argmin(lums_c))])
            chip_ratio = _contrast(chip_ink_rgb, chip_fill_rgb)
            assert chip_ratio >= 6.0, f"{theme_name}/{accent_k} chip transition contrast={chip_ratio:.2f}:1 ({chip_ink_rgb} on {chip_fill_rgb})"


def test_open_string_nut_slot_separation_zero_label_and_px_per_sec_and_m_label_clip(tmp_path: Path):
    """Low-position fretboard reserves a dedicated open-string nut slot (zero overlap with fret 1, visible '0' label); px_per_sec<=20 warns; M-labels never clip edges."""
    import numpy as np
    from guitar_solo_visualizer.config import load_config
    from guitar_solo_visualizer.renderer.fretboard_layer import (
        build_phrases_with_patterns,
        compute_fretboard_x_geometry,
        draw_fretboard,
        fret_number_fits,
    )
    from guitar_solo_visualizer.renderer.primitives import FB_Y0, FB_Y1, MX_L, MX_R, TAB_Y0, make_glow_sprite
    from guitar_solo_visualizer.renderer.tab_layer import draw_top_tab_zone

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14

    # 1) Geometry assertions for standard span=10 and wide span=15.6 at f_start==0.0
    for cam_f, cam_s in ((5.0, 10.0), (7.8, 15.6)):
        g = compute_fretboard_x_geometry(fb_x0, fb_x1, cam_f, cam_s)
        assert g["fret1_x"] - g["fret0_x"] >= 52.0, f"Open/fret1 too close: {g}"
        assert g["fret0_x"] + 25.5 < g["nut_x"] + 0.5  # open orb sits cleanly left of nut
        assert g["nut_x"] < g["fret1_x"] - 25.5         # fret 1 orb sits cleanly right of nut
        assert fret_number_fits(g["fret0_x"], 6.0, fb_x0, fb_x1, margin=6.0)

    # 2) Pixel verification: simultaneous open-string (fret 0) pattern dot + fret 1 active orb on String 6 + visible "0" fret label
    for theme_name in ("dark_souls", "minimal_light"):
        theme = get_theme(theme_name)
        fonts = load_font_bundle(1.0, is_light=theme["is_light"])
        glows = {k: make_glow_sprite(80, theme["cyan"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
        n_open = {"idx": 0, "bar": 1, "t0": 0.0, "t1": 0.5, "string": 6, "fret": 0, "midi": 40, "pitch_name": "E2", "role": "chord", "techs": [], "bend_val": 0, "bend_type": "", "tap": False, "dead": False}
        n_f1 = {"idx": 1, "bar": 1, "t0": 0.5, "t1": 1.5, "string": 6, "fret": 1, "midi": 41, "pitch_name": "F2", "role": "color", "techs": [], "bend_val": 0, "bend_type": "", "tap": False, "dead": False}
        raw_ph = [{"t0": 0.0, "t1": 2.0, "backing": "Em", "deg_sub": "i · Key E", "b_root": "E", "b_mode": "min", "target_fret": 1.0, "accent_k": "cyan", "edge_mode": "seq"}]
        phrases = build_phrases_with_patterns(raw_ph, [n_open, n_f1], use_1=theme["use_root_1"])
        data = {"notes": [n_open, n_f1], "use_flats": False}
        bg = (242, 244, 247, 255) if theme["is_light"] else (18, 15, 13, 255)
        img = Image.new("RGBA", (1080, 1920), bg)
        canvas = np.zeros((1920, 1080, 3), dtype=np.float32)
        draw_fretboard(
            img, canvas, None, glows, fonts, theme, 1.0, 0.8, 0.5,
            data, phrases, 0, phrases[0], n_f1, 1.0, 5.0, 10.0, 1.0, 5.0,
            show_chord_tones=False, show_pattern_constellation=True, intro_enabled=False,
        )
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        g = compute_fretboard_x_geometry(fb_x0, fb_x1, 5.0, 10.0)
        # Verify "0" fret label ink exists directly beneath open-string slot center `g["fret0_x"]`
        x0_i = int(round(g["fret0_x"]))
        y0_i = FB_Y1 - 24
        zero_patch = arr[y0_i - 12 : y0_i + 12, x0_i - 10 : x0_i + 10]
        bg_rgb = np.array(bg[:3], dtype=np.int32)
        ink_diff = np.max(np.abs(zero_patch.astype(np.int32) - bg_rgb), axis=2)
        assert int(np.sum(ink_diff > 40)) >= 12, f"{theme_name}: '0' fret label missing under open-string slot!"

    # 3) render.px_per_sec <= 20 emits UserWarning in both load_config and draw_top_tab_zone
    bad_cfg_path = tmp_path / "bad_pps.yaml"
    bad_cfg_path.write_text(
        f"inputs:\n  video: {DEMO_DIR / 'demo_video.mp4'}\n  tab: {DEMO_DIR / 'demo_solo.gp'}\nrender:\n  px_per_sec: 12\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught_cfg:
        warnings.simplefilter("always")
        cfg_loaded = load_config(bad_cfg_path)
    assert cfg_loaded.px_per_sec is None
    assert any(issubclass(w.category, UserWarning) and "px_per_sec" in str(w.message) for w in caught_cfg)

    # 4) TAB M<bar> labels near left/right viewport edges are skipped whole instead of clipped mid-character
    theme_d = get_theme("dark_souls")
    fonts_d = load_font_bundle(1.0, is_light=False)
    glows_d = {k: make_glow_sprite(80, theme_d["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    tx0 = MX_L + 96
    tx1 = MX_R - 16
    tw = tx1 - tx0  # 884
    # Place Bar 1 so bx = -5.0 (m_x = 1.0 < 2.0, would clip left) and Bar 2 so bx = tw - 12.0 (would clip right)
    # With px_per_sec = 200 and t = 1.225: bx = 240 + (t0 - t)*200 -> t0=0.0 gives bx=-5.0; t0=1.225 + (tw-12-240)/200 = 4.385
    t_edge = 1.225
    t_right_bar = t_edge + (tw - 12.0 - 240.0) / 200.0
    edge_data = {
        "key_label": "G", "bpm": 120, "title": "Edge M Guard", "artist": "", "clip_duration": 6.0,
        "bars": [
            {"bar": 1, "t0": 0.0, "t1": t_right_bar, "q0": 0.0, "q1": 4.0, "time_sig": "4/4"},
            {"bar": 22, "t0": t_right_bar, "t1": t_right_bar + 2.0, "q0": 4.0, "q1": 8.0, "time_sig": "4/4"},
        ],
        "notes": [],
    }
    img_t = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
    canvas_t = np.zeros((1920, 1080, 3), dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught_tab:
        warnings.simplefilter("always")
        draw_top_tab_zone(
            img_t, canvas_t, glows_d, fonts_d, theme_d, 1.0, t_edge, edge_data, None, 0.0,
            px_per_sec=10.0, intro_enabled=False,
        )
    assert any(issubclass(w.category, UserWarning) and "px_per_sec" in str(w.message) for w in caught_tab)

    img_t2 = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
    draw_top_tab_zone(
        img_t2, np.zeros((1920, 1080, 3), dtype=np.float32), glows_d, fonts_d, theme_d, 1.0,
        t_edge, edge_data, None, 0.0, px_per_sec=200.0, intro_enabled=False,
    )
    arr_t2 = np.asarray(img_t2.convert("RGB"), dtype=np.uint8)
    ty0 = TAB_Y0 + 46
    # Left and right edge strips in the M<bar> band (y = ty0 + 8..24) must have ZERO clipped M<bar> text pixels!
    left_m_edge = arr_t2[ty0 + 8 : ty0 + 24, tx0 : tx0 + 24]
    right_m_edge = arr_t2[ty0 + 8 : ty0 + 24, tx1 - 14 : tx1]
    assert int(np.sum((left_m_edge[:, :, 0] > 120) & (left_m_edge[:, :, 1] > 110))) == 0
    assert int(np.sum((right_m_edge[:, :, 0] > 120) & (right_m_edge[:, :, 1] > 110))) == 0


def test_tab_beat_group_index_den16_and_standard_meters_beaming():
    """_beat_group_index aligns with _bar_beat_line_fracs for den>=16 meters (26/16, 24/16, 20/16, 12/16) and standard meters so 8th+16th+16th beams cleanly."""
    import numpy as np
    from guitar_solo_visualizer.renderer.primitives import MX_L, TAB_Y0, make_glow_sprite
    from guitar_solo_visualizer.renderer.tab_layer import _beat_group_index, draw_top_tab_zone

    # Notes at [q=0.0 (8th), q=0.5 (16th), q=0.75 (16th)]
    triplet_like = [
        {"bar": 1, "q0": 0.0, "dur_q": 0.5, "pos_in_bar": 0.0},
        {"bar": 1, "q0": 0.5, "dur_q": 0.25, "pos_in_bar": 0.125},
        {"bar": 1, "q0": 0.75, "dur_q": 0.25, "pos_in_bar": 0.1875},
    ]

    # All simple/den>=16 meters group by 1.0q -> [q=0.0, 0.5, 0.75] stay in beat group 0 (8th+16th+16th beamed!)
    for ts in ("4/4", "3/4", "6/8", "10/16", "12/16", "14/16", "18/16", "20/16", "24/16", "26/16"):
        bar_rec = {"bar": 1, "q0": 0.0, "time_sig": ts}
        groups = [_beat_group_index(n, bar_rec) for n in triplet_like]
        assert groups == [0, 0, 0], f"{ts} broke 8th+16th+16th beaming group: {groups}"

    # Render pixel verification on 18/16 and 26/16: primary beam (stem_y1) AND secondary 16th beam (stem_y1 - 6) visibly drawn!
    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(80, theme["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    for ts_test, bar_q_len in (("18/16", 4.5), ("26/16", 6.5)):
        data_ts = {
            "key_label": "E", "bpm": 120, "title": f"{ts_test} Beam", "artist": "", "clip_duration": 4.0,
            "bars": [{"bar": 1, "t0": 0.0, "t1": bar_q_len * 0.5, "q0": 0.0, "q1": bar_q_len, "time_sig": ts_test}],
            "notes": [
                {"idx": 0, "bar": 1, "q0": 0.0, "dur_q": 0.5, "pos_in_bar": 0.0, "t0": 0.0, "t1": 0.25, "string": 1, "fret": 12, "role": "chord", "techs": [], "dead": False, "tap": False},
                {"idx": 1, "bar": 1, "q0": 0.5, "dur_q": 0.25, "pos_in_bar": 0.5 / bar_q_len, "t0": 0.25, "t1": 0.375, "string": 1, "fret": 14, "role": "chord", "techs": [], "dead": False, "tap": False},
                {"idx": 2, "bar": 1, "q0": 0.75, "dur_q": 0.25, "pos_in_bar": 0.75 / bar_q_len, "t0": 0.375, "t1": 0.50, "string": 1, "fret": 15, "role": "chord", "techs": [], "dead": False, "tap": False},
            ],
        }
        img = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
        draw_top_tab_zone(
            img, np.zeros((1920, 1080, 3), dtype=np.float32), glows, fonts, theme, 1.0,
            0.0, data_ts, None, 0.0, px_per_sec=360.0, intro_enabled=False,
        )
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        tx0 = MX_L + 96
        ty0 = TAB_Y0 + 46
        pri_strip = arr[ty0 + 211 : ty0 + 216, tx0 + 260 : tx0 + 310]
        sec_strip = arr[ty0 + 205 : ty0 + 209, tx0 + 340 : tx0 + 365]
        assert int(np.sum(pri_strip[:, :, 0] > 110)) > 40, f"Primary beam missing in {ts_test}!"
        assert int(np.sum(sec_strip[:, :, 0] > 110)) > 20, f"Secondary 16th beam missing in {ts_test}!"


def test_dark_souls_past_tab_wcag_and_24char_cjk_played_sub_no_truncation():
    """Dark-theme past TAB digits maintain WCAG >= 4.5:1; legal 24-char CJK played_sub wraps cleanly to 2 lines with zero truncation."""
    import numpy as np
    from guitar_solo_visualizer.renderer.cards_layer import draw_three_cards
    from guitar_solo_visualizer.renderer.primitives import (
        CARD_Y0,
        CARD_Y1,
        MX_L,
        TAB_Y0,
        ScaledDraw,
        fit_text_lines_to_width,
        make_glow_sprite,
    )
    from guitar_solo_visualizer.renderer.tab_layer import draw_top_tab_zone

    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    theme = get_theme("dark_souls")
    fonts = load_font_bundle(1.0, is_light=False)
    glows = {k: make_glow_sprite(80, theme["gold"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}

    # 1) Dark-theme past TAB digit WCAG >= 5.0:1 (far above 4.5:1)
    # Place a past note at nx = 140 (playhead=240, scroll_pps=250 -> t=1.0, t0=0.6, t1=0.75 -> nx=140, clearly past!)
    data_past = {
        "key_label": "G", "bpm": 120, "title": "Past WCAG", "artist": "", "clip_duration": 3.0,
        "bars": [{"bar": 1, "t0": 0.0, "t1": 2.0, "q0": 0.0, "q1": 4.0, "time_sig": "4/4"}],
        "notes": [
            {"idx": 0, "bar": 1, "q0": 1.0, "dur_q": 0.5, "pos_in_bar": 0.25, "t0": 0.6, "t1": 0.75, "string": 3, "fret": 12, "role": "chord", "techs": [], "dead": False, "tap": False},
        ],
    }
    img_t = Image.new("RGBA", (1080, 1920), (18, 15, 13, 255))
    draw_top_tab_zone(
        img_t, np.zeros((1920, 1080, 3), dtype=np.float32), glows, fonts, theme, 1.0,
        1.0, data_past, None, 0.0, px_per_sec=250.0, intro_enabled=False,
    )
    arr_t = np.asarray(img_t.convert("RGB"), dtype=np.uint8)
    tx0, ty0 = MX_L + 96, TAB_Y0 + 46
    # String 3 y = tab_sy(3) = 56 + 50 = 106; nx = 140
    patch = arr_t[ty0 + 96 : ty0 + 116, tx0 + 124 : tx0 + 156]
    pill_bg = theme["tab_pill_bg"][:3]
    flat = patch.reshape(-1, 3)
    brightest = tuple(int(v) for v in flat[int(np.argmax(flat.mean(axis=1)))])
    ratio = _contrast(brightest, pill_bg)
    assert ratio >= 5.0, f"dark_souls past TAB digit contrast too low: {ratio:.2f}:1 ({brightest} on {pill_bg})"

    # 2) Legal 24-char Chinese played_sub wraps into 2 lines with ZERO truncation and stays strictly inside Card 2 bounds
    sub_24 = "推弦时先保持音准与力度再缓慢回落注意不要揉弦"
    assert len(sub_24) <= 24
    img_c = Image.new("RGBA", (1080, 1920), (11, 10, 9, 255))
    sdraw = ScaledDraw(img_c, scale=1.0, font_set=fonts.get("__font_set__"))
    lines, f_wrapped = fit_text_lines_to_width(sdraw, sub_24, fonts["card_sub"], 286.0, max_lines=2, min_scale=0.70)
    assert len(lines) == 2
    assert "".join(lines) == sub_24, f"24-char played_sub was truncated: {lines}"
    assert "…" not in "".join(lines) and "..." not in "".join(lines)
    for ln in lines:
        bb = sdraw.textbbox((0, 0), ln, font=f_wrapped)
        assert (bb[2] - bb[0]) <= 286.0

    # Render Card 2 with the 24-char subtitle and confirm pixels stay inside Card 2 safe inner box
    phrases = [{"t0": 0.0, "t1": 2.0, "backing": "Am7", "deg_sub": "ii · Key G", "b_root": "A", "b_mode": "min", "target_fret": 10.0, "accent_k": "gold"}]
    played_blocks = [{"t0": 0.0, "t1": 2.0, "chord": "Am9", "sub": sub_24, "accent_k": "gold"}]
    draw_three_cards(img_c, fonts, theme, 1.0, 0.5, {"notes": [], "bars": [], "use_flats": False}, phrases, phrases[0], played_blocks, None, 0.0, None, language="zh")
    arr_c = np.asarray(img_c.convert("RGB"), dtype=np.uint8)
    card2_x0 = MX_L + 318 + 21
    card2_x1 = card2_x0 + 318
    # Both wrapped subtitle rows (y=CARD_Y0+157 and y=CARD_Y0+181) contain visible muted-ink pixels inside card inner margin
    row1 = arr_c[CARD_Y0 + 148 : CARD_Y0 + 166, card2_x0 + 14 : card2_x1 - 14]
    row2 = arr_c[CARD_Y0 + 172 : CARD_Y0 + 190, card2_x0 + 14 : card2_x1 - 14]
    assert int(np.sum(row1.mean(axis=2) > 90)) > 40
    assert int(np.sum(row2.mean(axis=2) > 90)) > 40


def test_active_note_stays_in_camera_during_big_jump_and_rest_bar_clears_target_card():
    """Camera pre-pan never scrolls an actively sustaining low-fret note off-edge; entering a 0-note rest bar clears Card 3 immediately."""
    from guitar_solo_visualizer.renderer.cards_layer import get_realtime_landing_display
    from guitar_solo_visualizer.renderer.fretboard_layer import compute_smooth_camera_frets

    # 1) Sustaining low-fret note (fret 2, t=0.0..2.0s) followed by huge position jump to fret 18 (t=2.0..4.0s)
    notes_jump = [
        {"idx": 0, "bar": 1, "t0": 0.0, "t1": 2.0, "string": 3, "fret": 2, "midi": 57, "pitch_name": "A3", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
        {"idx": 1, "bar": 2, "t0": 2.0, "t1": 4.0, "string": 1, "fret": 18, "midi": 82, "pitch_name": "Bb5", "role": "color", "techs": [], "bend_val": 0, "dead": False},
    ]
    phrases_jump = [
        {"t0": 0.0, "t1": 2.0, "target_fret": 2.0, "fret_span": (2, 2), "b_root": "A", "b_mode": "min"},
        {"t0": 2.0, "t1": 4.0, "target_fret": 18.0, "fret_span": (18, 18), "b_root": "A", "b_mode": "min"},
    ]
    fps = 30
    centers, spans = compute_smooth_camera_frets(4 * fps, fps, notes_jump, phrases_jump)
    for fi in range(0, 2 * fps):  # Half-open [0.0, 2.0): fret 2 stays visible on every frame while sustaining
        f_start = float(centers[fi] - 0.5 * spans[fi])
        f_end = float(centers[fi] + 0.5 * spans[fi])
        assert f_start <= 2.0 - 0.80 and f_end >= 2.0 + 0.80, (
            f"Frame {fi} (t={fi/fps:.3f}s) scrolled sustaining fret 2 out of view [{f_start:.2f}, {f_end:.2f}]"
        )
    # On exact attack frame t=2.0s (fi=60) and after, fret 18 is immediately framed!
    assert float(centers[2 * fps] - 0.5 * spans[2 * fps]) <= 18.0 <= float(centers[2 * fps] + 0.5 * spans[2 * fps])
    assert float(centers[-1] - 0.5 * spans[-1]) <= 18.0 <= float(centers[-1] + 0.5 * spans[-1])

    # 2) Entering a 0-note rest bar/phrase immediately clears Card 3 (no stale "Fret 5 · Sustain" bleed!)
    theme = get_theme("dark_souls")
    note_bar1 = {
        "idx": 0, "bar": 1, "t0": 0.0, "t1": 2.0, "string": 4, "fret": 5, "midi": 55,
        "pitch_name": "G3", "role": "chord", "techs": [], "bend_val": 0, "dead": False,
    }
    data_rest = {
        "use_flats": False,
        "bars": [
            {"bar": 1, "t0": 0.0, "t1": 2.0, "q0": 0.0, "q1": 4.0, "time_sig": "4/4"},
            {"bar": 2, "t0": 2.0, "t1": 4.0, "q0": 4.0, "q1": 8.0, "time_sig": "4/4"},
        ],
        "notes": [note_bar1],
    }
    phrases_rest = [
        {"t0": 0.0, "t1": 2.0, "b_root": "G", "b_mode": "maj", "backing": "G"},
        {"t0": 2.0, "t1": 4.0, "b_root": "G", "b_mode": "maj", "backing": "G"},
    ]
    # While sounding in Bar 1 -> visible
    ld_active = get_realtime_landing_display(1.90, data_rest, phrases_rest, note_bar1, 1.0, None, theme, language="en")
    assert ld_active is not None and "Sustain" in ld_active[1]
    # Immediately upon entering 0-note rest Bar 2 -> cleared (both with release-tail active_note AND with active_note=None)
    assert get_realtime_landing_display(2.01, data_rest, phrases_rest, note_bar1, 0.9, None, theme, language="en") is None
    assert get_realtime_landing_display(2.10, data_rest, phrases_rest, None, 0.0, None, theme, language="en") is None
    assert get_realtime_landing_display(2.30, data_rest, phrases_rest, None, 0.0, None, theme, language="en") is None


def test_gsv_font_dir_resolved_font_overwrite_protection_render_and_preview(tmp_path: Path, monkeypatch):
    """Fonts auto-discovered via GSV_FONT_DIR must be protected against symlink and hardlink overwrite in both render and preview."""
    import os
    import shutil
    from guitar_solo_visualizer.fonts import resolve_font_set

    # Locate the smallest loadable host font so FreeType genuinely resolves it from GSV_FONT_DIR (copyfile avoids SIP chflags).
    # In minimal headless containers with zero OS fonts installed, skip cleanly instead of failing.
    sys_fonts = resolve_font_set(is_light=False, allow_system=True).resolved_paths()
    if not sys_fonts:
        pytest.skip("No host TrueType/OpenType font available to seed GSV_FONT_DIR test fixture")
    src_font = min((Path(p) for p in sys_fonts), key=lambda p: p.stat().st_size)

    font_dir = tmp_path / "custom_ofl_fonts"
    font_dir.mkdir()
    font_file = font_dir / "Inter-Bold.ttf"
    shutil.copyfile(src_font, font_file)
    orig_bytes = font_file.read_bytes()

    monkeypatch.setenv("GSV_FONT_DIR", str(font_dir))
    monkeypatch.setenv("GSV_DISABLE_SYSTEM_FONTS", "1")

    resolved = resolve_font_set(is_light=False)
    assert str(font_file.resolve()) in [str(Path(p).resolve()) for p in resolved.resolved_paths()]

    # 1) render symlink & hardlink collision
    sym_out = tmp_path / "out_sym.mp4"
    sym_out.symlink_to(font_file)
    rc_sym = cli_main([
        "render",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--workers", "1",
        "-o", str(sym_out),
    ])
    assert rc_sym == 1
    assert font_file.read_bytes() == orig_bytes

    hl_out = tmp_path / "out_hl.mp4"
    os.link(font_file, hl_out)
    rc_hl = cli_main([
        "render",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--workers", "1",
        "-o", str(hl_out),
    ])
    assert rc_hl == 1
    assert font_file.read_bytes() == orig_bytes

    # 2) preview symlink & hardlink collision
    prev_sym_dir = tmp_path / "prev_sym"
    prev_sym_dir.mkdir()
    (prev_sym_dir / "preview_dark_souls_001.00s.png").symlink_to(font_file)
    rc_ps = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--times", "1.0",
        "--workers", "1",
        "--out-dir", str(prev_sym_dir),
    ])
    assert rc_ps == 1
    assert font_file.read_bytes() == orig_bytes

    prev_hl_dir = tmp_path / "prev_hl"
    prev_hl_dir.mkdir()
    os.link(font_file, prev_hl_dir / "preview_dark_souls_001.00s.png")
    rc_ph = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--times", "1.0",
        "--workers", "1",
        "--out-dir", str(prev_hl_dir),
    ])
    assert rc_ph == 1
    assert font_file.read_bytes() == orig_bytes


def test_giant_fret_jump_attack_frame0_visible_12fps_60fps_and_rest_bar_cuts_fretboard_tail():
    """Seamless >=17-fret jumps (19->2, 20->1) keep new note strictly visible on attack frame 0 at 12fps & 60fps; rest bars cut fretboard tail."""
    from guitar_solo_visualizer.renderer.fretboard_layer import (
        compute_fretboard_x_geometry,
        compute_smooth_camera_frets,
    )
    from guitar_solo_visualizer.renderer.primitives import MX_L, MX_R

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14

    for f_prev, f_next in ((19, 2), (20, 1)):
        notes_j = [
            {"idx": 0, "bar": 1, "t0": 0.0, "t1": 1.0, "string": 1, "fret": f_prev, "midi": 64 + f_prev, "pitch_name": "B5", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
            {"idx": 1, "bar": 2, "t0": 1.0, "t1": 2.0, "string": 1, "fret": f_next, "midi": 64 + f_next, "pitch_name": "F#4", "role": "color", "techs": ["bend"], "bend_val": 100, "dead": False},
        ]
        phrases_j = [
            {"t0": 0.0, "t1": 1.0, "target_fret": float(f_prev), "fret_span": (f_prev, f_prev), "b_root": "E", "b_mode": "min"},
            {"t0": 1.0, "t1": 2.0, "target_fret": float(f_next), "fret_span": (f_next, f_next), "b_root": "E", "b_mode": "min"},
        ]
        for fps in (12, 60):
            centers, spans = compute_smooth_camera_frets(2 * fps, fps, notes_j, phrases_j)
            # Exact attack frame 0 of the new low-fret bend note (t == 1.0 == prev.t1 == next.t0)!
            fi_atk = fps  # t = 1.0s
            g = compute_fretboard_x_geometry(fb_x0, fb_x1, float(centers[fi_atk]), float(spans[fi_atk]))
            nx_next = g["frets_x0"] + (f_next - 0.5 - g["f_start"]) * g["px_per_fret"]
            assert fb_x0 + 20.0 <= nx_next <= fb_x1 - 20.0, (
                f"{f_prev}->{f_next} @ {fps}fps attack frame 0 out of fretboard: nx={nx_next:.1f} vs [{fb_x0},{fb_x1}]"
            )
            # Also verify previous note stayed visible on the frame just before t=1.0
            g_prev = compute_fretboard_x_geometry(fb_x0, fb_x1, float(centers[fi_atk - 1]), float(spans[fi_atk - 1]))
            nx_prev = g_prev["frets_x0"] + (f_prev - 0.5 - g_prev["f_start"]) * g_prev["px_per_fret"]
            assert fb_x0 + 20.0 <= nx_prev <= fb_x1 - 20.0

    # Truly simultaneous >18-fret overlap falls back to most recently attacked note!
    notes_ov = [
        {"idx": 0, "bar": 1, "t0": 0.0, "t1": 2.0, "string": 1, "fret": 21, "midi": 85, "pitch_name": "C#6", "role": "chord", "techs": [], "bend_val": 0, "dead": False},
        {"idx": 1, "bar": 1, "t0": 1.0, "t1": 2.0, "string": 6, "fret": 1, "midi": 41, "pitch_name": "F2", "role": "color", "techs": [], "bend_val": 0, "dead": False},
    ]
    phrases_ov = [{"t0": 0.0, "t1": 2.0, "target_fret": 11.0, "fret_span": (1, 21), "b_root": "E", "b_mode": "min"}]
    c_ov, s_ov = compute_smooth_camera_frets(60, 30, notes_ov, phrases_ov)
    g_ov = compute_fretboard_x_geometry(fb_x0, fb_x1, float(c_ov[30]), float(s_ov[30]))
    nx_newest = g_ov["frets_x0"] + (1 - 0.5 - g_ov["f_start"]) * g_ov["px_per_fret"]
    assert fb_x0 + 20.0 <= nx_newest <= fb_x1 - 20.0

    # Entering a 0-note rest bar cuts off find_active_note's +0.14s release tail on frame 0
    note_b1 = {"idx": 0, "bar": 1, "t0": 0.0, "t1": 1.0, "string": 3, "fret": 5, "dead": False}
    note_b3 = {"idx": 1, "bar": 3, "t0": 2.0, "t1": 3.0, "string": 3, "fret": 7, "dead": False}
    act_tail, _ = find_active_note([note_b1, note_b3], 1.02, in_rest_segment=False)
    assert act_tail is note_b1  # normal non-rest gap still keeps smooth release tail
    act_rest, env_rest = find_active_note([note_b1, note_b3], 1.02, in_rest_segment=True)
    assert act_rest is None and env_rest == 0.0


def test_fretboard_edge_chord_tone_wcag_guard_and_preview_high_fps_collision_disambiguation(tmp_path: Path):
    """Edge chord-tone dots below 0.85 fade are cleanly hidden (visible ones >= 4.5:1 WCAG); close high-fps preview times save distinct PNGs."""
    import numpy as np
    from guitar_solo_visualizer.renderer.fretboard_layer import (
        build_phrases_with_patterns,
        compute_fretboard_x_geometry,
        draw_fretboard,
    )
    from guitar_solo_visualizer.renderer.primitives import FB_Y0, FB_Y1, MX_L, MX_R, make_glow_sprite

    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0, fb_y1 = FB_Y0 + 16, FB_Y1 - 54
    str_gap = ((fb_y1 - fb_y0) - 56.0) / 5.0

    # 1) Edge chord-tone dot guard: ct_win_lo=5.4, ct_win_hi=9.0 -> fret 5 has ct_edge_alpha ≈ 0.31 (< 0.85, hidden!),
    #    while fret 7 (E5 on string 2 fret 5 / string 1 fret 7 = B4 = 5th of Em) has ct_edge_alpha == 1.0 (rendered >= 4.5:1!)
    for theme_name in ("dark_souls", "minimal_light"):
        theme = get_theme(theme_name)
        fonts = load_font_bundle(1.0, is_light=theme["is_light"])
        glows = {k: make_glow_sprite(80, theme["cyan"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
        raw_ph = [{"t0": 0.0, "t1": 3.0, "backing": "Em", "deg_sub": "i", "b_root": "E", "b_mode": "min", "target_fret": 7.0, "accent_k": "cyan", "edge_mode": "seq"}]
        phrases = build_phrases_with_patterns(raw_ph, [], use_1=theme["use_root_1"])
        data = {"notes": [], "use_flats": False}
        bg = (255, 255, 255, 255) if theme["is_light"] else (26, 20, 16, 255)

        img_with_ct = Image.new("RGBA", (1080, 1920), bg)
        draw_fretboard(
            img_with_ct, np.zeros((1920, 1080, 3), dtype=np.float32), None, glows, fonts, theme, 1.0,
            1.0, 0.5, data, phrases, 0, phrases[0], None, 0.0, 7.0, 10.0, 5.4, 9.0,
            show_chord_tones=True, show_pattern_constellation=False, intro_enabled=False,
        )
        img_no_ct = Image.new("RGBA", (1080, 1920), bg)
        draw_fretboard(
            img_no_ct, np.zeros((1920, 1080, 3), dtype=np.float32), None, glows, fonts, theme, 1.0,
            1.0, 0.5, data, phrases, 0, phrases[0], None, 0.0, 7.0, 10.0, 5.4, 9.0,
            show_chord_tones=False, show_pattern_constellation=False, intro_enabled=False,
        )
        a1 = np.asarray(img_with_ct.convert("RGB"), dtype=np.int32)
        a0 = np.asarray(img_no_ct.convert("RGB"), dtype=np.int32)
        g = compute_fretboard_x_geometry(fb_x0, fb_x1, 7.0, 10.0)
        # String 2 fret 5 (E4 = root of Em) is at edge ct_win_lo=5.4 -> MUST be hidden (zero diff vs no-ct image!)
        x5 = int(round(g["frets_x0"] + (5 - 0.5 - g["f_start"]) * g["px_per_fret"]))
        y_s2 = int(round(fb_y0 + 28.0 + str_gap))
        diff_f5 = np.max(np.abs(a1[y_s2 - 14 : y_s2 + 14, x5 - 14 : x5 + 14] - a0[y_s2 - 14 : y_s2 + 14, x5 - 14 : x5 + 14]))
        assert int(diff_f5) == 0, f"{theme_name}: low-alpha edge chord-tone dot at fret 5 was not hidden!"

        # Interior chord-tone dot at String 1 fret 7 (B4 = 5th of Em) MUST be visible with WCAG >= 4.5:1!
        x7 = int(round(g["frets_x0"] + (7 - 0.5 - g["f_start"]) * g["px_per_fret"]))
        y_s1 = int(round(fb_y0 + 28.0))
        patch7 = a1[y_s1 - 10 : y_s1 + 10, x7 - 10 : x7 + 10].astype(np.uint8)
        flat7 = patch7.reshape(-1, 3)
        bg_dot = (224, 234, 252) if theme["is_light"] else (45, 38, 32)
        if theme["is_light"]:
            fg_px = tuple(int(v) for v in flat7[int(np.argmin(flat7.mean(axis=1)))])
        else:
            fg_px = tuple(int(v) for v in flat7[int(np.argmax(flat7.mean(axis=1)))])
        assert _contrast(fg_px, bg_dot) >= 4.5, f"{theme_name} interior chord-tone dot contrast too low: {fg_px} on {bg_dot}"

    # 2) High-fps preview --times 0.006 0.014 at 60fps produces TWO distinct PNG files (no silent overwrite!)
    out_prev = tmp_path / "high_fps_prev"
    rc = cli_main([
        "preview",
        "--video", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--fps", "60",
        "--resolution", "720p",
        "--times", "0.006", "0.014",
        "--workers", "1",
        "--out-dir", str(out_prev),
    ])
    assert rc == 0
    pngs = sorted(out_prev.glob("*.png"))
    assert len(pngs) == 2, f"Expected 2 disambiguated preview PNGs, got {pngs}"
    assert any("_f0000.png" in p.name for p in pngs) and any("_f0001.png" in p.name for p in pngs)
    arr0 = np.asarray(Image.open(pngs[0]).convert("RGB"), dtype=np.int16)
    arr1 = np.asarray(Image.open(pngs[1]).convert("RGB"), dtype=np.int16)
    assert arr0.shape == arr1.shape and int(np.max(np.abs(arr0 - arr1))) > 0


def test_60fps_preview_frame58_cyan_vs_frame59_blue_and_light_release_ghost_zorder(tmp_path: Path):
    """60fps preview -ss :.6f precision distinguishes frame 58 (cyan) vs frame 59 (blue) including negative video-offset; minimal_light release ghost never degrades chord-tone text contrast."""
    import subprocess
    import numpy as np
    from guitar_solo_visualizer.renderer.fretboard_layer import (
        build_phrases_with_patterns,
        compute_fretboard_x_geometry,
        draw_fretboard,
    )
    from guitar_solo_visualizer.renderer.primitives import CAM_X0, CAM_X1, CAM_Y0, CAM_Y1, FB_Y0, FB_Y1, MX_L, MX_R, make_glow_sprite

    # 1) Synthesize 1.0s 60fps MP4: frames 0..58 CYAN (0,255,255), frame 59 BLUE (0,0,255)
    vid60 = tmp_path / "cyan58_blue59.mp4"
    w_s, h_s = 160, 96
    f_cyan = np.zeros((h_s, w_s, 3), dtype=np.uint8)
    f_cyan[:, :, 1] = 255
    f_cyan[:, :, 2] = 255
    f_blue = np.zeros((h_s, w_s, 3), dtype=np.uint8)
    f_blue[:, :, 2] = 255
    raw_stream = (f_cyan.tobytes() * 59) + f_blue.tobytes()
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-threads", "2",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_s}x{h_s}", "-r", "60", "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
            str(vid60),
        ],
        input=raw_stream,
        check=True,
    )

    s720 = 720.0 / 1080.0
    cy_mid = int(round(0.5 * (CAM_Y0 + CAM_Y1) * s720))
    cx_mid = int(round(0.5 * (CAM_X0 + CAM_X1) * s720))

    def _cam_rgb(png_path: Path) -> tuple[float, float, float]:
        arr = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.uint8)
        patch = arr[cy_mid - 15 : cy_mid + 15, cx_mid - 15 : cx_mid + 15]
        return (float(patch[:, :, 0].mean()), float(patch[:, :, 1].mean()), float(patch[:, :, 2].mean()))

    # Direct --fps 60 --times 0.967 (frame 58 = cyan) 0.984 (frame 59 = blue)
    prev_dir = tmp_path / "p60"
    rc1 = cli_main([
        "preview",
        "--video", str(vid60),
        "--audio", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--fps", "60",
        "--resolution", "720p",
        "--times", "0.967", "0.984",
        "--workers", "1",
        "--out-dir", str(prev_dir),
    ])
    assert rc1 == 0
    r58, g58, b58 = _cam_rgb(prev_dir / "preview_dark_souls_000.97s.png")
    r59, g59, b59 = _cam_rgb(prev_dir / "preview_dark_souls_000.98s.png")
    assert g58 > 160.0 and b58 > 160.0 and r58 < 70.0, f"Frame 58 expected CYAN, got ({r58:.1f},{g58:.1f},{b58:.1f})"
    assert b59 > 160.0 and g59 < 70.0 and r59 < 70.0, f"Frame 59 expected BLUE, got ({r59:.1f},{g59:.1f},{b59:.1f})"

    # Negative --video-offset -0.016667 --times 0.984 -> maps back onto frame 58 CYAN!
    prev_neg = tmp_path / "p60_neg"
    rc2 = cli_main([
        "preview",
        "--video", str(vid60),
        "--audio", str(DEMO_DIR / "demo_video.mp4"),
        "--tab", str(DEMO_DIR / "demo_solo.gp"),
        "--fps", "60",
        "--video-offset", "-0.016667",
        "--resolution", "720p",
        "--times", "0.984",
        "--workers", "1",
        "--out-dir", str(prev_neg),
    ])
    assert rc2 == 0
    rn, gn, bn = _cam_rgb(next(prev_neg.glob("*.png")))
    assert gn > 160.0 and bn > 160.0 and rn < 70.0, f"Neg-offset frame 58 expected CYAN, got ({rn:.1f},{gn:.1f},{bn:.1f})"

    # 2) minimal_light chromatic red release ghost right on top of a b5 chord-tone dot must stay >= 5.5:1 WCAG!
    def _rel_lum(rgb):
        def ch(c):
            s = c / 255.0
            return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4
        return 0.2126 * ch(rgb[0]) + 0.7152 * ch(rgb[1]) + 0.0722 * ch(rgb[2])

    def _contrast(c1, c2):
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

    theme_l = get_theme("minimal_light")
    fonts_l = load_font_bundle(1.0, is_light=True)
    glows_l = {k: make_glow_sprite(80, theme_l["cyan"], 1.0) for k in ("cyan", "gold", "magenta", "tap")}
    # Backing chord = C(b5) (F# = b5 on String 1 Fret 2? Let's use String 1 Fret 14 = F#5 = b5 of C(b5),
    # and place a chromatic note right at S1F14 that just released 30ms ago!)
    n_rel = {"idx": 0, "bar": 1, "t0": 0.0, "t1": 0.97, "string": 1, "fret": 14, "midi": 78, "pitch_name": "F#5", "role": "chromatic", "techs": [], "bend_val": 0, "dead": False}
    n_next = {"idx": 1, "bar": 1, "t0": 1.5, "t1": 2.5, "string": 1, "fret": 19, "midi": 83, "pitch_name": "B5", "role": "chord", "techs": [], "bend_val": 0, "dead": False}
    raw_ph_l = [{"t0": 0.0, "t1": 3.0, "backing": "C(b5)", "deg_sub": "I", "b_root": "C", "b_mode": "maj", "target_fret": 14.0, "accent_k": "cyan", "edge_mode": "seq"}]
    phrases_l = build_phrases_with_patterns(raw_ph_l, [], use_1=True)
    img_l = Image.new("RGBA", (1080, 1920), (242, 244, 247, 255))
    draw_fretboard(
        img_l, np.zeros((1920, 1080, 3), dtype=np.float32), None, glows_l, fonts_l, theme_l, 1.0,
        1.00, 0.5, {"notes": [n_rel, n_next], "use_flats": False}, phrases_l, 0, phrases_l[0], None, 0.0,
        14.0, 10.0, 12.0, 16.0, show_chord_tones=True, show_pattern_constellation=False, intro_enabled=False,
    )
    arr_l = np.asarray(img_l.convert("RGB"), dtype=np.uint8)
    fb_x0, fb_x1 = MX_L + 46, MX_R - 14
    fb_y0 = FB_Y0 + 16
    g_l = compute_fretboard_x_geometry(fb_x0, fb_x1, 14.0, 10.0)
    x14 = int(round(g_l["frets_x0"] + (14 - 0.5 - g_l["f_start"]) * g_l["px_per_fret"]))
    y_s1 = int(round(fb_y0 + 28.0))
    patch14 = arr_l[y_s1 - 12 : y_s1 + 12, x14 - 12 : x14 + 12]
    flat14 = patch14.reshape(-1, 3)
    lums14 = np.array([_rel_lum(px) for px in flat14])
    bg14 = tuple(int(v) for v in np.median(flat14[lums14 > 0.65], axis=0))
    fg14 = tuple(int(v) for v in flat14[int(np.argmin(lums14))])
    ratio14 = _contrast(fg14, bg14)
    assert ratio14 >= 5.5, f"minimal_light b5 chord-tone over release ghost contrast too low: {ratio14:.2f}:1 ({fg14} on {bg14})"












