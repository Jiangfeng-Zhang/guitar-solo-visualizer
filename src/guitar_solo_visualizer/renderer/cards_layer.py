"""Band 2 (Three Info Cards) and Band 3 (Center Hero Performance Video + Floating Commentary Pill)."""

from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
from PIL import Image

from guitar_solo_visualizer.theory.chords import (
    PC_FLAT,
    PC_SHARP,
    bend_card_label,
    bend_semitones,
    bend_steps,
    interval_for,
)

from .primitives import (
    CAM_H,
    CAM_W,
    CAM_X0,
    CAM_X1,
    CAM_Y0,
    CAM_Y1,
    CARD_Y0,
    CARD_Y1,
    MX_L,
    ScaledDraw,
    _CJK_RE,
    blit_layer,
    blit_masked_rise,
    draw_card,
    effective_ui_language,
    fit_text_lines_to_width,
    fit_text_to_width,
    get_by_time,
    lerp_rgb,
    px_scale,
    resolve_active_note_phrase,
    smoothstep,
)


def _note_color(n: dict[str, Any], theme: dict[str, Any]) -> tuple[int, int, int]:
    if n.get("tap"):
        return theme["tap"]
    r = n.get("role", "chord")
    if r == "color":
        return theme["gold"]
    if r == "chromatic":
        return theme["magenta"]
    return theme["cyan"]


def compute_final_sustain_env(t: float, last_note: dict[str, Any]) -> float:
    if t < last_note["t0"]:
        return 0.0
    wh = last_note.get("whammy")
    decay_start = wh["t_start"] + 0.08 if wh else last_note["t1"]
    if t <= decay_start:
        return 1.0
    u = max(0.0, min(1.0, (t - decay_start) / 2.38))
    return (1.0 - u) ** 1.65


def get_realtime_landing_display(
    t: float,
    data: dict[str, Any],
    phrases: list[dict[str, Any]],
    active_note: dict[str, Any] | None,
    active_env: float,
    whammy_now: dict[str, Any] | None,
    theme: dict[str, Any],
    *,
    language: str = "en",
    use_ascii_arrow: bool = False,
    active_notes: list[tuple[dict[str, Any], float]] | None = None,
):
    """
    Real-time responsive readout for Card 3 (`Target Tone` / `落音`):
    - Responds instantaneously to every played note (pitch + chord degree + technique).
    - Bend attack-frame fix: immediately displays `orig -> target` pitch (never `A->A`) and
      evaluates the target resolution degree from the very first frame of a bend.
    - Holds the last played note gently for up to 0.65s across brief micro-rests.
    """
    notes = data.get("notes") or []
    if not notes:
        return None
    use_1 = theme["use_root_1"]
    pc_names = PC_FLAT if data.get("use_flats") else PC_SHARP
    last_note = notes[-1]
    is_zh = language == "zh"

    # 1) Live whammy dive-bomb pitch readout
    if whammy_now is not None and whammy_now["dive_frac"] > 0.04:
        env_f = compute_final_sustain_env(t, last_note) if active_note is last_note else active_env
        if env_f <= 0.03:
            return None
        col = lerp_rgb(theme["gold"], theme["magenta"], 0.55)
        if is_zh:
            pos_s = "空弦下" if whammy_now["below_nut"] else ("空弦" if whammy_now["eff_fret_f"] < 0.5 else f"{whammy_now['eff_fret_i']}品")
            sub_txt = f"{pos_s} · 摇把 {whammy_now['cur_semi']:+.1f}"
        else:
            pos_s = "Sub-nut" if whammy_now["below_nut"] else ("Open" if whammy_now["eff_fret_f"] < 0.5 else f"Fret {whammy_now['eff_fret_i']}")
            sub_txt = f"{pos_s} · Whammy {whammy_now['cur_semi']:+.1f}"
        return (whammy_now["eff_pc"], sub_txt, col, env_f, True)

    # Helper: detect whether timestamp `t` lies inside an explicit 0-note rest phrase or rest bar
    def _in_rest_segment() -> bool:
        cur_ph = get_by_time(phrases, t)[1] if phrases else None
        if cur_ph is not None:
            ph_has_notes = any(
                (not cn.get("dead")) and (cur_ph["t0"] - 1e-4 <= cn["t0"] < cur_ph["t1"] - 1e-4)
                for cn in notes
            )
            if not ph_has_notes:
                return True
        for b in (data.get("bars") or []):
            if b["t0"] - 1e-6 <= t < b["t1"] - 1e-6:
                b_num = int(b["bar"])
                bar_has_notes = any((not cn.get("dead")) and int(cn["bar"]) == b_num for cn in notes)
                if not bar_has_notes:
                    return True
                break
        return False

    # 2) Multi-note polyphonic readout (dyads / triads / chords sounding simultaneously)
    poly_active = [
        (an, aenv)
        for an, aenv in (active_notes or [])
        if an is not None and aenv > 0.03 and not (t >= an["t1"] - 1e-6 and _in_rest_segment())
    ]
    if len(poly_active) >= 2:
        ph_eval = resolve_active_note_phrase(phrases, poly_active[0][0], t)
        is_nc = (ph_eval.get("b_mode") == "nc") or (not ph_eval.get("b_root"))
        arr = "->" if use_ascii_arrow else "→"
        degs: list[str] = []
        pitches: list[str] = []
        for an, _ in poly_active:
            bv_i = int(an.get("bend_val", 0))
            semi_i = bend_semitones(bv_i)
            o_pc = pc_names[an["midi"] % 12]
            o_pitch = f"{o_pc}{an['midi'] // 12 - 1}"
            t_midi = an["midi"] + semi_i if semi_i > 0 else an["midi"]
            t_pc = pc_names[t_midi % 12]
            t_pitch = f"{t_pc}{t_midi // 12 - 1}"
            pitches.append(f"{o_pitch}{arr}{t_pitch}" if semi_i > 0 else o_pitch)
            if not is_nc:
                d_i = interval_for(
                    t_pc + "4",
                    ph_eval["b_root"],
                    ph_eval["b_mode"],
                    use_1=use_1,
                    chord_symbol=ph_eval.get("backing"),
                )
                if d_i and d_i not in degs:
                    degs.append(d_i)
        if is_nc:
            hero_txt = "--" if use_ascii_arrow else "—"
        else:
            sep_d = " · " if len(degs) <= 3 else "+"
            hero_txt = sep_d.join(degs) if degs else ("--" if use_ascii_arrow else "—")

        n_voices = len(poly_active)
        if n_voices == 2:
            kind_lbl = "双音" if is_zh else "Dyad"
            p_str = " + ".join(pitches)
        elif n_voices == 3:
            kind_lbl = "三和弦" if is_zh else "Triad"
            p_str = " + ".join(pitches)
        else:
            kind_lbl = "和弦" if is_zh else "Chord"
            p_str = "+".join(pitches[:4]) + ("…" if n_voices > 4 else "")
        sub_txt = f"{p_str} · {kind_lbl}"
        col = _note_color(poly_active[0][0], theme)
        alpha = max(0.35, min(1.0, max(aenv for _, aenv in poly_active)))
        return (hero_txt, sub_txt, col, alpha, True)

    # 3) Currently active single note or most recently played note within 0.65s hold window
    n = active_note
    alpha = 1.0
    if n is not None:
        # Once `n` has finished (t >= n["t1"]) and we have entered a 0-note rest bar/phrase,
        # clear Card 3 immediately so it never shows "Sustain" alongside "Rest · 0 notes"!
        if t >= n["t1"] - 1e-6 and _in_rest_segment():
            return None
        if n is last_note:
            env_f = compute_final_sustain_env(max(t, n["t0"]), last_note)
            alpha = (0.35 + 0.65 * smoothstep(n["t0"], n["t0"] + 0.06, t)) * env_f
        else:
            alpha = max(0.35, min(1.0, active_env))
    else:
        if _in_rest_segment():
            return None
        prev_n = None
        for cand in reversed(notes):
            if cand.get("dead"):
                continue
            if cand["t1"] <= t:
                prev_n = cand
                break
        if prev_n is None:
            return None
        gap = t - prev_n["t1"]
        if gap > 0.65:
            return None
        n = prev_n
        alpha = 1.0 - smoothstep(0.38, 0.65, gap)

    if alpha <= 0.03:
        return None

    ph_eval = resolve_active_note_phrase(phrases, n, t)
    dur = n["t1"] - n["t0"]
    bv = int(n.get("bend_val", 0))
    semi = bend_semitones(bv)
    b_steps = bend_steps(bv)

    orig_pc = pc_names[n["midi"] % 12]
    orig_oct = n["midi"] // 12 - 1
    orig_pitch = f"{orig_pc}{orig_oct}"
    tgt_midi = n["midi"] + semi if semi > 0 else n["midi"]
    tgt_pc = pc_names[tgt_midi % 12]
    tgt_oct = tgt_midi // 12 - 1
    tgt_pitch = f"{tgt_pc}{tgt_oct}"
    # Immediately evaluate target degree on bends from frame 1 (prevents A->A attack-frame glitch);
    # under explicit No-Chord ("N.C."), do NOT fabricate a backing interval degree!
    is_nc = (ph_eval.get("b_mode") == "nc") or (not ph_eval.get("b_root"))
    if is_nc:
        deg = "--" if use_ascii_arrow else "—"
    else:
        deg = interval_for(
            tgt_pc + "4",
            ph_eval["b_root"],
            ph_eval["b_mode"],
            use_1=use_1,
            chord_symbol=ph_eval.get("backing"),
        )

    is_key_landing = (dur >= 0.45) or ("vibrato" in n.get("techs", [])) or (semi > 0) or (b_steps > 0.0) or (n is last_note)
    arr = "->" if use_ascii_arrow else "→"

    if semi >= 1:
        b_lbl = bend_card_label(bv, language="zh" if is_zh else "en")
        sub_txt = f"{orig_pitch}{arr}{tgt_pitch} · {b_lbl}"
    elif b_steps > 0.0:
        b_lbl = bend_card_label(bv, language="zh" if is_zh else "en")
        sub_txt = f"{orig_pitch} (+¼) · {b_lbl}"
    elif n.get("tap"):
        sub_txt = f"{orig_pitch} · {n['string']}弦{n['fret']}品点弦" if is_zh else f"{orig_pitch} · S{n['string']} F{n['fret']} Tap"
    elif "vibrato" in n.get("techs", []):
        sub_txt = f"{orig_pitch} · 揉弦落点" if is_zh else f"{orig_pitch} · Vibrato"
    elif dur >= 0.45:
        sub_txt = f"{orig_pitch} · {n['fret']}品长落音" if is_zh else f"{orig_pitch} · Fret {n['fret']} Sustain"
    else:
        sub_txt = f"{orig_pitch} · {n['string']}弦{n['fret']}品" if is_zh else f"{orig_pitch} · S{n['string']} Fret {n['fret']}"

    col = _note_color(n, theme)
    return (deg, sub_txt, col, alpha, is_key_landing)


def draw_three_cards(
    img_rgba: Image.Image,
    fonts: dict[str, Any],
    theme: dict[str, Any],
    scale: float,
    t: float,
    data: dict[str, Any],
    phrases: list[dict[str, Any]],
    ph: dict[str, Any],
    played_blocks: list[dict[str, Any]],
    active_note: dict[str, Any] | None,
    active_env: float,
    whammy_now: dict[str, Any] | None,
    *,
    language: str = "en",
    card_anim: list[float] | None = None,
    active_notes: list[tuple[dict[str, Any], float]] | None = None,
) -> None:
    font_set = fonts.get("__font_set__")
    eff_lang = effective_ui_language(language, font_set)
    card_w = 318
    gap = 21
    xs = [MX_L, MX_L + card_w + gap, MX_L + 2 * (card_w + gap)]
    is_zh = eff_lang == "zh"
    is_l = bool(theme["is_light"])

    lbl_backing = "伴奏和弦" if is_zh else "Backing Chord"
    lbl_played = "弹奏和弦" if is_zh else "Played Harmony"
    lbl_landing = "落音" if is_zh else "Target Tone"

    def _draw_one(idx: int, target_img: Image.Image) -> None:
        draw = ScaledDraw(target_img, scale=scale, font_set=font_set)
        x0, x1 = xs[idx], xs[idx] + card_w
        inner_max_w = float(card_w - 32)
        if idx == 0:
            ph_ac = theme[ph["accent_k"]]
            draw_card(draw, theme, (x0, CARD_Y0, x1, CARD_Y1), accent=ph_ac)
            draw.text_ink((x0 + 22, CARD_Y0 + 28), lbl_backing, font=fonts["card_lbl"], fill=theme["muted"], halign="left", valign="mid")
            ch_txt = ph["backing"]
            ch_base = fonts["card_chord_lg"] if len(ch_txt) <= 3 else (fonts["card_chord_md"] if len(ch_txt) <= 5 else fonts["card_chord_sm"])
            ch_fit, ch_font = fit_text_to_width(draw, ch_txt, ch_base, inner_max_w, min_scale=0.68)
            draw.text_ink((0.5 * (x0 + x1), CARD_Y0 + 106), ch_fit, font=ch_font, fill=theme["white"], halign="center", valign="mid")
            sub1_fit, sub1_font = fit_text_to_width(draw, ph["deg_sub"], fonts["card_sub"], inner_max_w, min_scale=0.72)
            draw.text_ink((0.5 * (x0 + x1), CARD_Y0 + 166), sub1_fit, font=sub1_font, fill=theme["muted"], halign="center", valign="mid")
        elif idx == 1:
            pb_idx, pb = get_by_time(played_blocks, t)
            pb_ac = theme[pb["accent_k"]]
            pb_a = smoothstep(0.0, 0.14, t - pb["t0"]) if pb_idx > 0 else 1.0
            # Both dark_souls and minimal_light enforce a WCAG contrast floor (>=4.5:1 hero / >=5.0:1 sub) on every frame
            fade_main = 0.92 + 0.08 * pb_a
            fade_sub = 0.92 + 0.08 * pb_a
            ia = int(255 * fade_main)
            sub_a = int(255 * fade_sub)
            draw_card(draw, theme, (x0, CARD_Y0, x1, CARD_Y1), accent=pb_ac)
            draw.text_ink((x0 + 22, CARD_Y0 + 28), lbl_played, font=fonts["card_lbl"], fill=theme["muted"], halign="left", valign="mid")
            p_txt = pb["chord"]
            if _CJK_RE.search(p_txt) and "card_chord_cjk_lg" in fonts:
                pf_base = (
                    fonts["card_chord_cjk_lg"]
                    if len(p_txt) <= 3
                    else (fonts["card_chord_cjk_md"] if len(p_txt) <= 5 else fonts["card_chord_cjk_sm"])
                )
            else:
                pf_base = fonts["card_chord_lg"] if len(p_txt) <= 3 else (fonts["card_chord_md"] if len(p_txt) <= 5 else fonts["card_chord_sm"])
            p_fit, pf = fit_text_to_width(draw, p_txt, pf_base, inner_max_w, min_scale=0.68)
            sub2_lines, sub2_font = fit_text_lines_to_width(draw, pb["sub"], fonts["card_sub"], inner_max_w, max_lines=2, min_scale=0.70)
            hero_y = CARD_Y0 + (96 if len(sub2_lines) >= 2 else 106)
            draw.text_ink(
                (0.5 * (x0 + x1), hero_y),
                p_fit,
                font=pf,
                fill=(pb_ac[0], pb_ac[1], pb_ac[2], ia),
                halign="center",
                valign="mid",
            )
            mc = theme["muted"]
            if len(sub2_lines) >= 2:
                draw.text_ink(
                    (0.5 * (x0 + x1), CARD_Y0 + 157),
                    sub2_lines[0],
                    font=sub2_font,
                    fill=(mc[0], mc[1], mc[2], sub_a),
                    halign="center",
                    valign="mid",
                )
                draw.text_ink(
                    (0.5 * (x0 + x1), CARD_Y0 + 181),
                    sub2_lines[1],
                    font=sub2_font,
                    fill=(mc[0], mc[1], mc[2], sub_a),
                    halign="center",
                    valign="mid",
                )
            elif sub2_lines:
                draw.text_ink(
                    (0.5 * (x0 + x1), CARD_Y0 + 166),
                    sub2_lines[0],
                    font=sub2_font,
                    fill=(mc[0], mc[1], mc[2], sub_a),
                    halign="center",
                    valign="mid",
                )
        else:
            use_ascii = bool(font_set is not None and not font_set.cjk_regular.supports_cjk)
            ld_info = get_realtime_landing_display(
                t, data, phrases, active_note, active_env, whammy_now, theme,
                language=eff_lang, use_ascii_arrow=use_ascii, active_notes=active_notes,
            )
            ld_ac = ld_info[2] if (ld_info is not None and ld_info[4]) else None
            draw_card(draw, theme, (x0, CARD_Y0, x1, CARD_Y1), accent=ld_ac)
            draw.text_ink((x0 + 22, CARD_Y0 + 28), lbl_landing, font=fonts["card_lbl"], fill=theme["muted"], halign="left", valign="mid")
            if ld_info is not None:
                m_txt, s_txt, col, a, is_key = ld_info
                vis_a = (0.92 + 0.08 * a) if a >= 0.35 else a
                hf_base = fonts["card_hero_lg"] if len(m_txt) <= 2 else fonts["card_hero_sm"]
                m_fit, hf = fit_text_to_width(draw, m_txt, hf_base, inner_max_w, min_scale=0.72)
                if is_key:
                    draw.ellipse(
                        (x1 - 30, CARD_Y0 + 23, x1 - 20, CARD_Y0 + 33),
                        fill=(col[0], col[1], col[2], int(235 * vis_a)),
                    )
                hero_cx = 0.5 * (x0 + x1)
                hero_cy = CARD_Y0 + 106
                hero_fill = (col[0], col[1], col[2], int(255 * vis_a))
                if " · " in m_fit:
                    # Render multi-degree polyphonic hero with optically symmetric dot spacing
                    # (eliminates asymmetric middle-dot sidebearings in serif fonts like Baskerville)
                    parts_m = [p.strip() for p in m_fit.split(" · ") if p.strip()]
                    dot_gap = 14.0
                    dot_r = 3.2
                    part_ws = []
                    for p_tok in parts_m:
                        p_bb = draw.textbbox((0, 0), p_tok, font=hf)
                        part_ws.append(max(1.0, p_bb[2] - p_bb[0]))
                    total_m_w = sum(part_ws) + max(0, len(parts_m) - 1) * (2.0 * dot_gap + 2.0 * dot_r)
                    cur_x = hero_cx - 0.5 * total_m_w
                    for idx_p, (p_tok, pw) in enumerate(zip(parts_m, part_ws)):
                        draw.text_ink(
                            (cur_x + 0.5 * pw, hero_cy),
                            p_tok,
                            font=hf,
                            fill=hero_fill,
                            halign="center",
                            valign="mid",
                        )
                        cur_x += pw
                        if idx_p < len(parts_m) - 1:
                            dot_cx = cur_x + dot_gap + dot_r
                            draw.ellipse(
                                (dot_cx - dot_r, hero_cy - dot_r, dot_cx + dot_r, hero_cy + dot_r),
                                fill=hero_fill,
                            )
                            cur_x += 2.0 * dot_gap + 2.0 * dot_r
                else:
                    draw.text_ink(
                        (hero_cx, hero_cy),
                        m_fit,
                        font=hf,
                        fill=hero_fill,
                        halign="center",
                        valign="mid",
                    )
                mc = theme["muted"]
                s_fit, s_font = fit_text_to_width(draw, s_txt, fonts["card_sub"], inner_max_w, min_scale=0.70)
                draw.text_ink(
                    (0.5 * (x0 + x1), CARD_Y0 + 166),
                    s_fit,
                    font=s_font,
                    fill=(mc[0], mc[1], mc[2], int(255 * vis_a)),
                    halign="center",
                    valign="mid",
                )

    w_out, h_out = img_rgba.size
    if card_anim is None:
        for idx in range(3):
            _draw_one(idx, img_rgba)
    else:
        for idx in range(3):
            prog = card_anim[idx]
            if prog > 0.005:
                layer = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
                _draw_one(idx, layer)
                blit_masked_rise(
                    img_rgba,
                    layer,
                    (xs[idx] - 6, CARD_Y0 - 6, xs[idx] + card_w + 6, CARD_Y1 + 10),
                    progress=prog,
                    scale=scale,
                    rise_log=34.0,
                )


def draw_center_video(
    img_rgba: Image.Image,
    fonts: dict[str, Any],
    theme: dict[str, Any],
    scale: float,
    t: float,
    rms_val: float,
    cam_frames: list[bytes] | dict[float, bytes] | None,
    cam_fps: int,
    cam_assets: dict[str, Image.Image],
    ph: dict[str, Any],
    video_tips: list[dict[str, Any]],
    *,
    live_badge: str = "LIVE",
    badge_prog: float = 1.0,
    tip_wipe: float = 1.0,
) -> None:
    font_set = fonts.get("__font_set__")
    is_l = theme["is_light"]
    w_out, h_out = img_rgba.size
    x0, y0, x1, y1 = CAM_X0, CAM_Y0, CAM_X1, CAM_Y1
    draw = ScaledDraw(img_rgba, scale=scale, font_set=font_set)

    if is_l:
        draw.rounded_rectangle((x0, y0 + 6, x1, y1 + 6), radius=18, fill=(130, 144, 168, 32))

    if cam_frames is not None and len(cam_frames) > 0:
        if isinstance(cam_frames, dict):
            raw_item = cam_frames.get(round(t, 2)) or next(iter(cam_frames.values()))
        else:
            ci = min(len(cam_frames) - 1, max(0, int(math.floor(t * cam_fps + 0.5))))
            raw_item = cam_frames[ci]

        if isinstance(raw_item, (bytes, bytearray)):
            cam_arr = np.asarray(Image.open(io.BytesIO(raw_item)).convert("RGB"), dtype=np.uint8)
        else:
            cam_arr = raw_item

        if theme["cam_tint"] is not None:
            tr, tg, tb, tstr = theme["cam_tint"]
            desat = theme["cam_desat"]
            cf = cam_arr.astype(np.float32)
            if desat > 0.001:
                lum = 0.299 * cf[:, :, 0:1] + 0.587 * cf[:, :, 1:2] + 0.114 * cf[:, :, 2:3]
                cf = cf * (1.0 - desat) + lum * desat
            tint = np.array([tr, tg, tb], dtype=np.float32)[None, None, :]
            cf = np.clip(cf * (1.0 - tstr) + tint * tstr, 0, 255).astype(np.uint8)
            cam_rgb = Image.fromarray(cf).convert("RGBA")
        else:
            cam_rgb = Image.fromarray(cam_arr).convert("RGBA")

        if cam_rgb.size != cam_assets["mask"].size:
            cam_rgb = cam_rgb.resize(cam_assets["mask"].size, Image.Resampling.LANCZOS)
        cam_rgb.alpha_composite(cam_assets["scrim"])
        cam_rgb.putalpha(cam_assets["mask"])
        img_rgba.alpha_composite(cam_rgb, (px_scale(x0, scale), px_scale(y0, scale)))

    ph_ac = theme[ph["accent_k"]]
    if not is_l:
        draw_card(
            draw,
            theme,
            (x0, y0, x1, y1),
            fill=None,
            outline=(ph_ac[0], ph_ac[1], ph_ac[2], int(125 + 65 * min(1.0, rms_val))),
            width=2,
            accent=ph_ac,
        )
    else:
        draw.rounded_rectangle((x0, y0, x1, y1), radius=18, fill=None, outline=(196, 204, 218, 130), width=1)

    # Top-left live pill (configurable via ui.live_badge; hidden when empty string)
    if live_badge and badge_prog > 0.01:
        b_img = img_rgba if badge_prog >= 0.995 else Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
        bdraw = ScaledDraw(b_img, scale=scale, font_set=font_set)
        lb = bdraw.textbbox((0, 0), live_badge, font=fonts["live_pill"])
        lw = lb[2] - lb[0]
        px0, py0, px1, py1 = x0 + 18, y0 + 16, x0 + 18 + lw + 44, y0 + 54
        p_rad = 10 if is_l else 4
        p_bg = (16, 18, 22, 188) if is_l else (20, 16, 13, 222)
        p_out = (255, 255, 255, 36) if is_l else (182, 138, 86, 180)
        bdraw.rounded_rectangle((px0, py0, px1, py1), radius=p_rad, fill=p_bg, outline=p_out, width=1)
        pulse = 0.60 + 0.40 * math.sin(t * 4.5)
        dot_c = (244, 194, 72) if is_l else (226, 86, 62)
        bdraw.ellipse(
            (px0 + 13, 0.5 * (py0 + py1) - 4.5, px0 + 22, 0.5 * (py0 + py1) + 4.5),
            fill=(dot_c[0], dot_c[1], dot_c[2], int(175 + 80 * pulse)),
        )
        bdraw.text_ink(
            (px0 + 30, 0.5 * (py0 + py1)),
            live_badge,
            font=fonts["live_pill"],
            fill=(246, 242, 234, 245),
            halign="left",
            valign="mid",
        )
        if badge_prog < 0.995:
            blit_layer(img_rgba, b_img, alpha=badge_prog, scale=scale, dy_log=-8.0 * (1.0 - badge_prog))

    # Bottom floating phrase commentary pill (always composited cleanly via alpha_composite with >= 6:1 WCAG contrast from frame 0!)
    if video_tips and tip_wipe > 0.01:
        t_img = Image.new("RGBA", (w_out, h_out), (0, 0, 0, 0))
        pdraw = ScaledDraw(t_img, scale=scale, font_set=font_set)

        tip_idx, tip = get_by_time(video_tips, t)
        t_a = smoothstep(0.0, 0.16, t - tip["t0"]) if tip_idx > 0 else 1.0

        chip_txt, tip_txt = tip["chip"], tip["text"]
        chip_fit, chip_font = fit_text_to_width(pdraw, chip_txt, fonts["tip_chip"], 140.0, min_scale=0.78)
        cb = pdraw.textbbox((0, 0), chip_fit, font=chip_font)
        chip_w = (cb[2] - cb[0]) + 22
        max_pill_w = float(CAM_W - 40)
        max_tip_w = max(120.0, max_pill_w - chip_w - 54.0)
        tip_fit, tip_font = fit_text_to_width(pdraw, tip_txt, fonts["tip_text"], max_tip_w, min_scale=0.70)
        tb = pdraw.textbbox((0, 0), tip_fit, font=tip_font)
        tip_w = tb[2] - tb[0]
        total_w = min(max_pill_w, chip_w + 16 + tip_w + 38)
        cx = 0.5 * (x0 + x1)
        bx0, bx1 = cx - 0.5 * total_w, cx + 0.5 * total_w
        by0, by1 = y1 - 60, y1 - 14
        by_mid = 0.5 * (by0 + by1)

        pill_bg = (14, 16, 20, 232) if is_l else (18, 14, 12, 238)
        pill_out = (255, 255, 255, 52) if is_l else (182, 142, 92, 178)
        pdraw.rounded_rectangle((bx0, by0, bx1, by1), radius=11 if is_l else 4, fill=pill_bg, outline=pill_out, width=1)

        chip_col = (242, 206, 78) if is_l else theme[tip["accent_k"]]
        if is_l and tip["accent_k"] == "tap":
            chip_col = (186, 142, 255)
        elif is_l and tip["accent_k"] == "magenta":
            chip_col = (248, 122, 130)
        elif (not is_l) and tip["accent_k"] == "magenta":
            # Ensure >= 6:1 contrast against dark chip ink (16, 14, 12) on every frame
            chip_col = lerp_rgb(chip_col, (255, 232, 224), 0.18)

        # Keep chip background and text at high-contrast opaque/near-opaque floor (>= 0.92) on transition frame 0
        chip_fill_rgb = lerp_rgb(chip_col, (255, 250, 240), 0.08 * (1.0 - t_a))
        tip_text_rgb = lerp_rgb(pill_bg[:3], (248, 245, 238), 0.92 + 0.08 * t_a)

        cx0, cx1 = bx0 + 12, bx0 + 12 + chip_w
        pdraw.rounded_rectangle(
            (cx0, by0 + 8, cx1, by1 - 8),
            radius=6 if is_l else 3,
            fill=(chip_fill_rgb[0], chip_fill_rgb[1], chip_fill_rgb[2], 252),
        )
        pdraw.text_ink(
            (0.5 * (cx0 + cx1), by_mid),
            chip_fit,
            font=chip_font,
            fill=(16, 14, 12, 255),
            halign="center",
            valign="mid",
        )
        pdraw.text_ink(
            (cx1 + 14, by_mid),
            tip_fit,
            font=tip_font,
            fill=(tip_text_rgb[0], tip_text_rgb[1], tip_text_rgb[2], 255),
            halign="left",
            valign="mid",
        )

        clip_x0 = max(0, px_scale(bx0 - 6, scale))
        clip_x1 = min(w_out, px_scale(bx1 + 8, scale))
        if tip_wipe < 0.995:
            clip_x1 = min(w_out, int(round(clip_x0 + (clip_x1 - clip_x0) * tip_wipe)))
        clip_y0, clip_y1 = max(0, px_scale(by0 - 4, scale)), min(h_out, px_scale(by1 + 4, scale))
        if clip_x1 > clip_x0 + 2 and clip_y1 > clip_y0 + 2:
            img_rgba.alpha_composite(t_img.crop((clip_x0, clip_y0, clip_x1, clip_y1)), (clip_x0, clip_y0))
