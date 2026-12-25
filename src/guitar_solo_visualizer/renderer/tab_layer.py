"""Band 1: Top metadata header and 2x supersampled (4K-AA) scrolling 6-line TAB with dynamic time signatures."""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from PIL import Image

from guitar_solo_visualizer.models import (
    time_signature_beat_group_qs,
    time_signature_equivalent_fraction,
)
from guitar_solo_visualizer.theory.chords import bend_tab_label

from .primitives import (
    INTRO_END,
    MX_L,
    MX_R,
    TAB_Y0,
    TAB_Y1,
    ScaledDraw,
    add_glow,
    draw_bezier_curve,
    draw_card,
    draw_polyline,
    ease_out_cubic,
    ease_out_quint,
    effective_ui_language,
    fit_text_to_width,
    lerp_rgb,
    px_scale,
    win_u,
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


def _note_glow_key(n: dict[str, Any]) -> str:
    if n.get("tap"):
        return "tap"
    r = n.get("role", "chord")
    return "gold" if r == "color" else ("magenta" if r == "chromatic" else "cyan")


def _active_time_signature(bars: list[dict[str, Any]], t: float) -> tuple[str, str]:
    """Read dynamic time signature (num, den) from the bar active at timestamp `t` (supports simple, additive, and multi-pair compound meters)."""
    if not bars:
        return "4", "4"
    eps = 1e-6
    chosen = bars[0]
    for b in bars:
        if b["t0"] - eps <= t < b["t1"] - eps:
            chosen = b
            break
        if t >= b["t0"] - eps:
            chosen = b
    ts = str(chosen.get("time_sig") or "4/4")
    num, den = time_signature_equivalent_fraction(ts)
    return str(num), str(den)


def _bar_beat_line_fracs(bar: dict[str, Any]) -> list[float]:
    """
    Compute interior beat-line fractional positions within a measure based on its actual
    quarter-note duration `q1 - q0` and musical beat grid (supports simple, additive '3+2/4',
    and multi-pair compound '3/4+2/4', '2/4+3/8', '3/8+2/4+3/8' meters).
    """
    actual_q = float(bar.get("q1", 0.0)) - float(bar.get("q0", 0.0))
    if actual_q <= 1e-4:
        return []
    ts = str(bar.get("time_sig") or "4/4")
    group_qs = time_signature_beat_group_qs(ts)
    fracs: list[float] = []
    if group_qs is not None:
        acc_q = 0.0
        for g_q in group_qs[:-1]:
            acc_q += g_q
            if 1e-4 < acc_q < actual_q - 1e-4:
                fracs.append(acc_q / actual_q)
        return fracs

    num, den = time_signature_equivalent_fraction(ts)
    unit_q = 4.0 / max(1, den)
    if den >= 16:
        grid_q = (3.0 * unit_q) if (num % 3 == 0 and num >= 6) else 1.0
    elif den == 8:
        grid_q = 1.5 if (num % 3 == 0 and num >= 6) else 1.0
    else:
        grid_q = unit_q

    k = 1
    while k * grid_q < actual_q - 1e-4:
        fracs.append((k * grid_q) / actual_q)
        k += 1
    return fracs


def _beat_group_index(note: dict[str, Any], bar_rec: dict[str, Any] | None) -> int:
    """
    Compute the rhythmic beaming beat-group index for `note` inside `bar_rec`, aligned with
    `_bar_beat_line_fracs` across simple, compound, additive, multi-pair compound, and `den >= 16` meters.
    """
    if bar_rec is None:
        return int(math.floor(note["pos_in_bar"] * 4.0 + 1e-4))
    ts = str(bar_rec.get("time_sig") or "4/4")
    rel_q = max(0.0, float(note["q0"]) - float(bar_rec["q0"]))

    # Preserve explicit additive & multi-pair compound beat groupings (e.g. 3+2/4, 3/4+2/4, 2/4+3/8, 3/8+2/4+3/8)
    group_qs = time_signature_beat_group_qs(ts)
    if group_qs is not None:
        acc_q = 0.0
        for g_idx, g_q in enumerate(group_qs):
            acc_q += g_q
            if rel_q < acc_q - 1e-4:
                return g_idx
        return len(group_qs) - 1

    b_num, b_den = time_signature_equivalent_fraction(ts)
    unit_q = 4.0 / max(1, b_den)
    if b_den >= 16:
        group_q = 1.0
    elif b_den == 8 and b_num % 3 == 0 and b_num >= 6:
        group_q = 1.5
    elif b_den == 8:
        group_q = 1.0
    else:
        group_q = unit_q
    return int(math.floor(rel_q / max(1e-4, group_q) + 1e-4))


def draw_top_tab_zone(
    img_rgba: Image.Image,
    canvas_f32: np.ndarray,
    glow_sprites: dict[str, np.ndarray],
    fonts: dict[str, Any],
    theme: dict[str, Any],
    scale: float,
    t: float,
    data: dict[str, Any],
    active_note: dict[str, Any] | None,
    active_env: float,
    *,
    language: str = "en",
    px_per_sec: float | None = None,
    intro_enabled: bool = True,
    active_notes: list[tuple[dict[str, Any], float]] | None = None,
) -> None:
    if active_notes is None:
        active_env_by_id: dict[int, float] = (
            {id(active_note): float(active_env)} if (active_note is not None and active_env > 0.0) else {}
        )
    else:
        active_env_by_id = {id(n): float(env) for n, env in active_notes if n is not None and env > 0.0}
    font_set = fonts.get("__font_set__")
    eff_lang = effective_ui_language(language, font_set)
    draw = ScaledDraw(img_rgba, scale=scale, font_set=font_set)
    is_l = theme["is_light"]

    if not is_l:
        draw_card(
            draw,
            theme,
            (MX_L, TAB_Y0, MX_R, TAB_Y1),
            fill=theme["tab_bg"],
            outline=theme["card_outline"],
            width=1,
            accent=theme["gold"],
        )

    meta_y = TAB_Y0 + (22 if not is_l else 16)
    mx0 = MX_L + (20 if not is_l else 6)
    mx1 = MX_R - (20 if not is_l else 6)
    key_lbl = str(data.get("key_label", "C"))
    bpm_val = int(round(float(data.get("bpm", 120))))
    artist = (data.get("artist") or "").strip()
    title_only = str(data.get("title", "Guitar Solo"))
    title_str = f"{title_only} · {artist}" if artist else title_only

    lbl_key = "调号" if eff_lang == "zh" else "Key"
    lbl_bpm = "速度" if eff_lang == "zh" else "Tempo"
    r1 = draw.text_ink((mx0, meta_y), lbl_key, font=fonts["meta_lbl"], fill=theme["muted"], halign="left", valign="mid")
    r2 = draw.text_ink((r1[2] + 9, meta_y), key_lbl, font=fonts["meta_val"], fill=theme["white"], halign="left", valign="mid")
    r3 = draw.text_ink((r2[2] + 30, meta_y), lbl_bpm, font=fonts["meta_lbl"], fill=theme["muted"], halign="left", valign="mid")
    r4 = draw.text_ink((r3[2] + 9, meta_y), f"{bpm_val} BPM", font=fonts["meta_val"], fill=theme["white"], halign="left", valign="mid")
    title_max_w = max(140.0, mx1 - (r4[2] + 24.0))
    title_fit, title_font = fit_text_to_width(draw, title_str, fonts["meta_lbl"], title_max_w, min_scale=0.76)
    draw.text_ink(
        (mx1, meta_y),
        title_fit,
        font=title_font,
        fill=theme["gold"] if not is_l else theme["muted"],
        halign="right",
        valign="mid",
    )

    tx0 = MX_L + (96 if not is_l else 84)
    tx1 = MX_R - (16 if not is_l else 4)
    ty0 = TAB_Y0 + (46 if not is_l else 40)
    ty1 = TAB_Y1 - (10 if not is_l else 4)
    tw, th = tx1 - tx0, ty1 - ty0
    tw_px, th_px = px_scale(tw, scale), px_scale(th, scale)

    staff_top = 56
    line_gap = 25

    def tab_sy(s_idx: int) -> int:
        return staff_top + (s_idx - 1) * line_gap

    # Dynamic time signature read directly from the active measure!
    ts_num, ts_den = _active_time_signature(data["bars"], t)
    clef_x = MX_L + (34 if not is_l else 24)
    ts_x = MX_L + (70 if not is_l else 60)
    clef_col = theme["white"] if is_l else theme["ivory"]
    for idx_c, ch in enumerate(["T", "A", "B"]):
        cy_c = ty0 + tab_sy(1) + 20 + idx_c * 42
        draw.text_ink((clef_x, cy_c), ch, font=fonts["tab_clef"], fill=clef_col, halign="center", valign="mid")
    draw.text_ink((ts_x, ty0 + tab_sy(2) + 8), ts_num, font=fonts["tab_ts"], fill=theme["white"], halign="center", valign="mid")
    draw.text_ink((ts_x, ty0 + tab_sy(5) - 8), ts_den, font=fonts["tab_ts"], fill=theme["white"], halign="center", valign="mid")

    ss = 2
    tab_2x = Image.new("RGBA", (tw_px * ss, th_px * ss), (0, 0, 0, 0))
    td = ScaledDraw(tab_2x, scale=scale, font_set=font_set)

    def sv(v: float) -> float:
        return v * ss

    # 6 TAB staff lines (with drafting reveal during opening)
    for s in range(1, 7):
        sy = sv(tab_sy(s))
        if intro_enabled and t < INTRO_END:
            s_u = ease_out_cubic(win_u(t, 0.42 + (s - 1) * 0.05, 1.05 + (s - 1) * 0.05))
            if s_u > 0.01:
                td.line([(0, sy), (sv(tw * s_u), sy)], fill=theme["tab_staff"], width=2)
        else:
            td.line([(0, sy), (sv(tw), sy)], fill=theme["tab_staff"], width=2)

    playhead_x = 240.0
    # Calibrate scrolling speed smoothly to BPM (or honor explicit config override > 20 logical px/s)
    if px_per_sec is not None:
        if float(px_per_sec) > 20.0:
            scroll_pps = float(px_per_sec)
        else:
            warnings.warn(
                f"render.px_per_sec={px_per_sec} must be > 20 logical px/s; falling back to automatic BPM scroll speed.",
                UserWarning,
                stacklevel=2,
            )
            scroll_pps = max(210.0, min(420.0, bpm_val * 3.15))
    else:
        scroll_pps = max(210.0, min(420.0, bpm_val * 3.15))

    ph_col = theme["tab_playhead"]
    bars = data["bars"]
    bar_xs: list[float] = []
    bar_labels: list[tuple[float, int]] = []

    for b in bars:
        bx = playhead_x + (b["t0"] - t) * scroll_pps
        bar_xs.append(bx)
        if -12 <= bx <= tw + 12:
            bc = (130, 138, 154, 180) if is_l else (186, 166, 132, 155)
            td.line([(sv(bx), sv(tab_sy(1) - 4)), (sv(bx), sv(tab_sy(6) + 4))], fill=bc, width=3)
            bar_labels.append((bx, int(b["bar"])))
        bar_len = float(b["t1"]) - float(b["t0"])
        beat_fracs = _bar_beat_line_fracs(b)
        if beat_fracs and (bar_len * scroll_pps) / float(len(beat_fracs) + 1) >= 18.0:
            for frac in beat_fracs:
                qx = playhead_x + (b["t0"] + frac * bar_len - t) * scroll_pps
                if 0 <= qx <= tw:
                    qc = (182, 190, 204, 65) if is_l else (255, 255, 255, 16)
                    td.line([(sv(qx), sv(tab_sy(1))), (sv(qx), sv(tab_sy(6)))], fill=qc, width=2)

    end_bx = playhead_x + ((bars[-1]["t1"] if bars else data["clip_duration"]) - t) * scroll_pps
    if -12 <= end_bx <= tw + 12:
        ec = theme["white"]
        td.line([(sv(end_bx - 5), sv(tab_sy(1) - 4)), (sv(end_bx - 5), sv(tab_sy(6) + 4))], fill=(ec[0], ec[1], ec[2], 180), width=2)
        td.line([(sv(end_bx), sv(tab_sy(1) - 4)), (sv(end_bx), sv(tab_sy(6) + 4))], fill=(ec[0], ec[1], ec[2], 235), width=7)

    # Playhead cursor (drawn BEFORE M<bar> labels so RGBA glow rectangles never erase measure numbers!)
    ph_drop = ease_out_quint(win_u(t, 0.65, 1.25)) if (intro_enabled and t < INTRO_END) else 1.0
    if ph_drop > 0.01:
        ph_bot = 14.0 + ((th - (8.0 if is_l else 6.0)) - 14.0) * ph_drop
        if is_l:
            for dx_g in range(-18, 19, 2):
                dist_u = abs(dx_g) / 18.0
                ga = int(42 * ((1.0 - dist_u) ** 1.8) * ph_drop)
                if ga >= 2:
                    td.rectangle(
                        (sv(playhead_x + dx_g - 1), sv(14), sv(playhead_x + dx_g + 1), sv(ph_bot)),
                        fill=(ph_col[0], ph_col[1], ph_col[2], ga),
                    )
            td.line([(sv(playhead_x), sv(14)), (sv(playhead_x), sv(ph_bot))], fill=(ph_col[0], ph_col[1], ph_col[2], 210), width=4)
        else:
            for gs in range(16):
                u0, u1 = gs / 16.0, (gs + 1) / 16.0
                gx_a = playhead_x - 44.0 * (1.0 - u0)
                gx_b = playhead_x - 44.0 * (1.0 - u1)
                ga = int(38 * (u1 ** 2.1) * ph_drop)
                if ga >= 1:
                    td.rectangle((sv(gx_a), sv(14), sv(gx_b), sv(ph_bot)), fill=(ph_col[0], ph_col[1], ph_col[2], ga))
            td.line([(sv(playhead_x), sv(14)), (sv(playhead_x), sv(ph_bot))], fill=(ph_col[0], ph_col[1], ph_col[2], 235), width=5)
            td.polygon([(sv(playhead_x), sv(18)), (sv(playhead_x - 6), sv(7)), (sv(playhead_x + 6), sv(7))], fill=ph_col)

    # Measure numbers M<bar> drawn ON TOP of playhead glow, skipping any label that would clip left/right viewport edges
    for bx_lbl, b_num in bar_labels:
        m_txt = f"M{b_num}"
        m_x = bx_lbl + 6.0
        m_bb = td.textbbox((0, 0), m_txt, font=fonts["tab_mini_2x"])
        m_w_log = max(0.0, (m_bb[2] - m_bb[0]) / float(ss))
        if m_x >= 2.0 and (m_x + m_w_log) <= tw - 4.0:
            td.text((sv(m_x), sv(10)), m_txt, font=fonts["tab_mini_2x"], fill=theme["muted"])

    notes = data["notes"]
    if not notes:
        tab_1x = tab_2x.resize((tw_px, th_px), resample=Image.Resampling.LANCZOS)
        img_rgba.alpha_composite(tab_1x, (px_scale(tx0, scale), px_scale(ty0, scale)))
        return

    last_note = notes[-1]
    n_xs = [playhead_x + (n["t0"] - t) * scroll_pps for n in notes]
    min_dxs = [999.0] * len(notes)
    for idx, n in enumerate(notes):
        for j in (idx - 1, idx + 1):
            if 0 <= j < len(notes) and notes[j]["string"] == n["string"]:
                min_dxs[idx] = min(min_dxs[idx], abs(n_xs[j] - n_xs[idx]))

    bars_by_num = {int(b["bar"]): b for b in bars}

    beat_groups: dict[tuple[int, int], list[tuple[int, dict[str, Any], float]]] = {}
    for idx, n in enumerate(notes):
        if n.get("dead"):
            continue
        nx = n_xs[idx]
        if nx < -90 or nx > tw + 90:
            continue
        b_idx = _beat_group_index(n, bars_by_num.get(int(n["bar"])))
        beat_groups.setdefault((n["bar"], b_idx), []).append((idx, n, nx))

    stem_y0 = tab_sy(6) + 12
    stem_y1 = tab_sy(6) + 32
    for (_, _), grp in beat_groups.items():
        # Meter-independent quarter-note beaming thresholds: <= eighth (0.52q) single beam, <= 16th (0.26q) double beam
        beamable = [(idx, n, nx) for (idx, n, nx) in grp if float(n.get("dur_q", 1.0)) <= 0.52]
        for idx, n, nx in grp:
            hit_env = active_env_by_id.get(id(n), 0.0)
            is_hit = hit_env > 0.0
            is_past = (t > n["t1"]) and not is_hit
            if is_l:
                sc = ph_col if is_hit else ((130, 138, 150) if is_past else (72, 78, 90))
                sa = int(120 + 135 * hit_env) if is_hit else (110 if is_past else 185)
            else:
                sc = _note_color(n, theme)
                sa = int(68 + 150 * hit_env) if is_hit else (64 if is_past else 128)
            s_top = stem_y0 + (6 if float(n.get("dur_q", 1.0)) >= 1.8 else 0)
            td.line([(sv(nx), sv(s_top)), (sv(nx), sv(stem_y1))], fill=(sc[0], sc[1], sc[2], sa), width=3)

        if len(beamable) >= 2:
            x_a, x_b = beamable[0][2], beamable[-1][2]
            any_act = any(id(n) in active_env_by_id for _, n, _ in beamable)
            all_past = all((t > n["t1"]) for _, n, _ in beamable)
            ba = 220 if any_act else (90 if all_past else 175)
            bcol = (60, 68, 82, ba) if is_l else (200, 188, 166, ba)
            # Primary single beam spans the full beamable beat group
            td.line([(sv(x_a), sv(stem_y1)), (sv(x_b), sv(stem_y1))], fill=bcol, width=5)
            # Secondary (16th+) sub-beams connect ONLY consecutive 16th-or-shorter runs (never double-beam 8th notes!)
            i_b = 0
            n_b = len(beamable)
            while i_b < n_b:
                if float(beamable[i_b][1].get("dur_q", 1.0)) <= 0.26:
                    j_b = i_b
                    while j_b + 1 < n_b and float(beamable[j_b + 1][1].get("dur_q", 1.0)) <= 0.26:
                        j_b += 1
                    if j_b > i_b:
                        td.line([(sv(beamable[i_b][2]), sv(stem_y1 - 6)), (sv(beamable[j_b][2]), sv(stem_y1 - 6))], fill=bcol, width=4)
                    else:
                        # Isolated 16th note next to an 8th: draw a short directional fractional beamlet
                        xb_i = beamable[i_b][2]
                        dir_s = -1.0 if i_b == n_b - 1 else 1.0
                        td.line([(sv(xb_i), sv(stem_y1 - 6)), (sv(xb_i + dir_s * 11.0), sv(stem_y1 - 6))], fill=bcol, width=4)
                    i_b = j_b + 1
                else:
                    i_b += 1
            tups = [n.get("tuplet", 1) for _, n, _ in beamable if int(n.get("tuplet", 1)) > 1]
            if tups:
                mx = 0.5 * (x_a + x_b)
                tc = ph_col if any_act else (theme["muted"] if all_past else theme["white"])
                td.text(
                    (sv(mx), sv(stem_y1 + 13)),
                    str(tups[0]),
                    font=fonts["tab_tup_2x"],
                    fill=(tc[0], tc[1], tc[2], 225 if any_act else (110 if all_past else 185)),
                    anchor="mm",
                )

    tapped_labeled: set[int] = set()
    for idx, n in enumerate(notes):
        if n.get("dead"):
            continue
        nx = n_xs[idx]
        nx_end = playhead_x + (n["t1"] - t) * scroll_pps
        if nx_end < -85 or nx > tw + 85:
            continue
        ny = tab_sy(n["string"])
        hit_env = active_env_by_id.get(id(n), 0.0)
        is_hit = hit_env > 0.0
        is_past = (t > n["t1"]) and not is_hit
        art_a = int(115 + 140 * hit_env) if is_hit else (115 if is_past else 220)

        if "vibrato" in n["techs"]:
            vx0 = max(0.0, nx + 14.0)
            v_end = min(nx_end - 22.0, end_bx - 8.0) if (n is last_note) else (nx_end - 22.0)
            vx1 = min(float(tw), max(vx0 + 24.0, v_end))
            if vx1 > vx0 + 10:
                vy_base = staff_top - 18
                vc_base = theme["gold"] if n["role"] == "color" else theme["cyan"]
                vcol = (vc_base[0], vc_base[1], vc_base[2], art_a)
                pts = []
                vx = vx0
                while vx <= vx1:
                    pts.append((sv(vx), sv(vy_base + 3.2 * math.sin((vx - vx0) * 0.42))))
                    vx += 2.0
                draw_polyline(td, pts, fill=vcol, width=3)

        if "bend" in n["techs"]:
            gb = theme["gold"]
            bcol = (gb[0], gb[1], gb[2], 255 if is_hit else (130 if is_past else 238))
            bv_n = n.get("bend_val", 100)
            b_lbl = bend_tab_label(bv_n) or "½"
            start_x = nx + 14
            avail_w = max(24, min(60, (nx_end - nx) - 20))
            peak_y = staff_top - 22
            if n.get("bend_type") == "bend_release":
                apex_x = start_x + avail_w * 0.52
                end_x = start_x + avail_w * 1.12
                draw_bezier_curve(td, (sv(start_x), sv(ny)), (sv(apex_x), sv(ny)), (sv(apex_x), sv(peak_y + 4)), fill=bcol, width=4)
                td.polygon([(sv(apex_x), sv(peak_y)), (sv(apex_x - 4), sv(peak_y + 7)), (sv(apex_x + 4), sv(peak_y + 7))], fill=bcol)
                td.text((sv(apex_x), sv(peak_y - 10)), b_lbl, font=fonts["tab_bend_2x"], fill=bcol, anchor="mm")
                draw_bezier_curve(td, (sv(apex_x + 4), sv(peak_y + 3)), (sv(end_x), sv(peak_y + 3)), (sv(end_x), sv(ny - 3)), fill=bcol, width=4)
                td.polygon([(sv(end_x), sv(ny + 2)), (sv(end_x - 4), sv(ny - 6)), (sv(end_x + 4), sv(ny - 6))], fill=bcol)
            else:
                tip_x = start_x + avail_w * 0.62
                for b_x in bar_xs:
                    if abs(tip_x - (b_x + 14)) < 22:
                        tip_x = b_x + 36
                draw_bezier_curve(td, (sv(start_x), sv(ny)), (sv(tip_x), sv(ny)), (sv(tip_x), sv(peak_y + 5)), fill=bcol, width=4)
                td.polygon([(sv(tip_x), sv(peak_y)), (sv(tip_x - 4), sv(peak_y + 7)), (sv(tip_x + 4), sv(peak_y + 7))], fill=bcol)
                td.text((sv(tip_x), sv(peak_y - 10)), b_lbl, font=fonts["tab_bend_2x"], fill=bcol, anchor="mm")

        if n.get("whammy"):
            wh = n["whammy"]
            wx0_t = playhead_x + (wh["t_start"] - t) * scroll_pps
            wx1_t = playhead_x + (wh["t_end"] - t) * scroll_pps
            if n is last_note:
                wx1_t = min(wx1_t, end_bx - 12.0)
            if wx1_t >= -40 and wx0_t <= tw + 40:
                is_wh_now = t >= wh["t_start"] - 0.05
                w_base = lerp_rgb(theme["gold"], theme["magenta"], 0.55)
                w_a = int(145 + 110 * hit_env) if (is_hit and is_wh_now) else (120 if is_past else 235)
                wcol = (w_base[0], w_base[1], w_base[2], w_a)
                wy_top, wy_bot = staff_top - 24, staff_top + 6
                td.line([(sv(wx0_t), sv(wy_top)), (sv(wx1_t), sv(wy_bot))], fill=wcol, width=5)
                ddx, ddy = (wx1_t - wx0_t), (wy_bot - wy_top)
                dlen = max(1e-3, math.hypot(ddx, ddy))
                ux_d, uy_d = ddx / dlen, ddy / dlen
                px_d, py_d = -uy_d, ux_d
                td.polygon(
                    [
                        (sv(wx1_t + ux_d * 5), sv(wy_bot + uy_d * 5)),
                        (sv(wx1_t - ux_d * 8 + px_d * 5), sv(wy_bot - uy_d * 8 + py_d * 5)),
                        (sv(wx1_t - ux_d * 8 - px_d * 5), sv(wy_bot - uy_d * 8 - py_d * 5)),
                    ],
                    fill=wcol,
                )
                w_steps = abs(wh["dest_semi"]) / 2.0
                w_lbl = f"-{w_steps:.2g}"
                td.text((sv(wx0_t + 6), sv(wy_top - 11)), f"w/bar {w_lbl}", font=fonts["tab_bend_2x"], fill=wcol, anchor="lm")

        if n.get("tap") and idx not in tapped_labeled:
            prev_n = notes[idx - 1] if idx > 0 else None
            if prev_n is None or prev_n["string"] != n["string"] or not prev_n.get("tap"):
                t_y = ny - 31.0
                t_x = nx - 2.0
                td.rounded_rectangle((sv(t_x - 8), sv(t_y - 8), sv(t_x + 8), sv(t_y + 8)), radius=8, fill=theme["tab_pill_bg"])
                tc = theme["tap"]
                td.text((sv(t_x), sv(t_y)), "T", font=fonts["tab_art_2x"], fill=(tc[0], tc[1], tc[2], art_a), anchor="mm")
                tapped_labeled.add(idx)

        nxt_idx = idx + 1
        while nxt_idx < len(notes) and notes[nxt_idx].get("dead"):
            nxt_idx += 1
        if nxt_idx < len(notes):
            nxt = notes[nxt_idx]
            nx2 = n_xs[nxt_idx]
            ny2 = tab_sy(nxt["string"])
            if n["string"] == nxt["string"] and nxt["fret"] != n["fret"]:
                span = nx2 - nx
                if "hopo_start" in n["techs"] and 18 < span < 300:
                    is_tap_arc = bool(nxt.get("tap")) and (nxt["fret"] > n["fret"])
                    if is_tap_arc:
                        hp_lbl = "T"
                        tc = theme["tap"]
                        hp_txt_col = (tc[0], tc[1], tc[2], art_a)
                        hp_col = (tc[0], tc[1], tc[2], int(art_a * 0.88))
                        tapped_labeled.add(nxt_idx)
                    else:
                        hp_lbl = "H" if nxt["fret"] > n["fret"] else "P"
                        cc = theme["cyan"]
                        wc = theme["white"]
                        hp_txt_col = (cc[0], cc[1], cc[2], art_a)
                        hp_col = (wc[0], wc[1], wc[2], int(art_a * 0.80))
                    mid_x = 0.5 * (nx + nx2)
                    arc_y, ctrl_y = ny - 14, ny - 32
                    draw_bezier_curve(td, (sv(nx + 5), sv(arc_y)), (sv(mid_x), sv(ctrl_y)), (sv(nx2 - 5), sv(arc_y)), fill=hp_col, width=3)
                    apex_y = 0.5 * (arc_y + ctrl_y) - 9
                    td.rounded_rectangle((sv(mid_x - 8), sv(apex_y - 8), sv(mid_x + 8), sv(apex_y + 8)), radius=8, fill=theme["tab_pill_bg"])
                    td.text((sv(mid_x), sv(apex_y)), hp_lbl, font=fonts["tab_art_2x"], fill=hp_txt_col, anchor="mm")
                elif "slide" in n["techs"] and n.get("slide_flag", 2) in (1, 2) and 18 < span < 460:
                    wc = theme["white"]
                    sl_col = (wc[0], wc[1], wc[2], art_a)
                    if nxt["fret"] > n["fret"]:
                        td.line([(sv(nx + 13), sv(ny + 5)), (sv(nx2 - 13), sv(ny2 - 5))], fill=sl_col, width=4)
                    else:
                        td.line([(sv(nx + 13), sv(ny - 5)), (sv(nx2 - 13), sv(ny2 + 5))], fill=sl_col, width=4)

    for idx, n in enumerate(notes):
        nx = n_xs[idx]
        if nx < -45 or nx > tw + 45:
            continue
        ny = tab_sy(n["string"])
        hit_env = active_env_by_id.get(id(n), 0.0)
        is_hit = hit_env > 0.0
        is_past = (t > n["t1"]) and not is_hit
        is_dense = min_dxs[idx] < 38.0

        if n.get("dead"):
            dc = theme["muted"]
            da = 210 if is_hit else (85 if is_past else 160)
            td.rounded_rectangle((sv(nx - 10), sv(ny - 10), sv(nx + 10), sv(ny + 10)), radius=8, fill=theme["tab_pill_bg"])
            td.text((sv(nx), sv(ny)), "X", font=fonts["tab_num_dense_2x"], fill=(dc[0], dc[1], dc[2], da), anchor="mm")
            continue

        f_str = str(n["fret"])
        col = _note_color(n, theme)
        pad_x = (17.0 if len(f_str) >= 2 else 13.0) if not is_dense else (11.0 if len(f_str) >= 2 else 8.0)
        pad_y = 12.0 if not is_dense else 9.0

        # Prevent adjacent double-digit fret pills on the same string from touching in high-density 32nd-note passages
        ultra_dense = False
        if min_dxs[idx] < 2.0 * pad_x + 3.0:
            pad_x = max(5.5, min(pad_x, 0.5 * min_dxs[idx] - 1.5))
            pad_y = min(pad_y, 8.0)
            ultra_dense = True

        # Skip note pills that would be clipped mid-digit at the left/right viewport edge
        if (nx - pad_x < 1.0) or (nx + pad_x > tw - 1.0):
            continue

        if is_hit:
            if is_l:
                td.rounded_rectangle((sv(nx - pad_x), sv(ny - pad_y), sv(nx + pad_x), sv(ny + pad_y)), radius=12, fill=theme["tab_pill_bg"])
                f_act = fonts["tab_mini_2x"] if ultra_dense else (fonts["tab_num_act_dense_2x"] if is_dense else fonts["tab_num_act_2x"])
                td.text((sv(nx), sv(ny)), f_str, font=f_act, fill=(col[0], col[1], col[2], int(140 + 115 * hit_env)), anchor="mm")
            else:
                pill_a = int(110 + 145 * hit_env)
                extra_px = 1.0 if ultra_dense else 3.0
                td.rounded_rectangle(
                    (sv(nx - pad_x - extra_px), sv(ny - pad_y - 2), sv(nx + pad_x + extra_px), sv(ny + pad_y + 2)),
                    radius=12,
                    fill=(col[0], col[1], col[2], pill_a),
                )
                f_act = fonts["tab_mini_2x"] if ultra_dense else (fonts["tab_num_act_dense_2x"] if is_dense else fonts["tab_num_act_2x"])
                ot = theme["orb_txt"]
                td.text((sv(nx), sv(ny)), f_str, font=f_act, fill=(ot[0], ot[1], ot[2], 255), anchor="mm")
                add_glow(canvas_f32, glow_sprites[_note_glow_key(n)], tx0 + nx, ty0 + ny, scale, theme["glow_scale"], 0.42 * hit_env)
        else:
            td.rounded_rectangle((sv(nx - pad_x), sv(ny - pad_y), sv(nx + pad_x), sv(ny + pad_y)), radius=10, fill=theme["tab_pill_bg"])
            f_norm = fonts["tab_mini_2x"] if ultra_dense else (fonts["tab_num_dense_2x"] if is_dense else fonts["tab_num_2x"])
            if is_past:
                # Keep played TAB fret numbers subordinate to upcoming/active notes while preserving >= 5.5:1 WCAG contrast
                ic = theme["dim"] if is_l else (172, 160, 142)
                ia = 220 if is_l else 236
            else:
                if n.get("tap") or n["role"] in ("color", "chromatic"):
                    ic = col
                    ia = 245 if is_l else 242
                else:
                    ic = theme["tab_num_ink"][:3]
                    ia = 248 if is_l else 240
            td.text((sv(nx), sv(ny)), f_str, font=f_norm, fill=(ic[0], ic[1], ic[2], ia), anchor="mm")

    tab_1x = tab_2x.resize((tw_px, th_px), resample=Image.Resampling.LANCZOS)
    img_rgba.alpha_composite(tab_1x, (px_scale(tx0, scale), px_scale(ty0, scale)))
