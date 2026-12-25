"""Band 4: V8 Physics-Driven Fretboard Engine (bends, vibrato, standing-wave strings, chord tones, constellations, whammy)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image

from guitar_solo_visualizer.models import resolve_tuning_at_time
from guitar_solo_visualizer.theory.chords import (
    DEFAULT_MAX_FRET,
    DEFAULT_TUNING_BY_STR,
    MAX_SUPPORTED_FRET,
    MIN_BEND_VAL,
    PC_FLAT,
    PC_SHARP,
    bend_semitones,
    bend_steps,
    get_position_chord_tones,
    interval_for,
    midi_to_pitch_name,
    strip_octave,
)

from .primitives import (
    FB_Y0,
    FB_Y1,
    INTRO_END,
    MX_L,
    MX_R,
    ScaledDraw,
    add_glow,
    draw_bezier_curve,
    draw_card,
    draw_polyline,
    ease_out_back_soft,
    ease_out_cubic,
    effective_ui_language,
    get_by_time,
    lerp_rgb,
    px_scale,
    resolve_active_note_phrase,
    smoothstep,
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


def compute_bend_orb_offset_y(
    semi: int,
    str_gap: float,
    bend_dir: float,
    strength: float,
    *,
    vib_wave: float = 0.0,
    vib_in: float = 0.0,
) -> float:
    """
    Compute bounded vertical string-bend deflection for the active fretting orb.
    Hard pedagogy invariant: the fretting orb MUST stay unmistakably anchored on its true string
    center (`|offset_y| <= 0.30 * str_gap < 0.35 * str_gap`) so learners never misread a bent note
    as sitting on an adjacent string.
    """
    bend_amp = (0.14 if semi <= 1 else (0.21 if semi == 2 else 0.26)) * str_gap
    vib_b = -bend_dir * (0.04 * str_gap) * vib_in * vib_wave
    raw_disp = bend_dir * bend_amp * max(0.0, min(1.0, strength)) + vib_b
    max_disp = 0.30 * str_gap
    return max(-max_disp, min(max_disp, raw_disp))


def fret_number_fits(
    fx: float,
    half_w: float,
    fb_x0: float,
    fb_x1: float,
    *,
    margin: float = 6.0,
) -> bool:
    """Return True only when the full fret-number glyph bounding box stays inside fretboard inner bounds."""
    return (fx - half_w >= fb_x0 + margin) and (fx + half_w <= fb_x1 - margin)


def compute_fretboard_x_geometry(
    fb_x0: float,
    fb_x1: float,
    cam_fret: float,
    cam_span: float,
) -> dict[str, float]:
    """
    Compute horizontal fretboard coordinates with a dedicated 54px open-string nut slot
    whenever the low-position window includes the nut (`f_start < 0.55`).
    Guarantees:
    - Open-string orbs sit centered at `nut_x - 27` (left of the nut, cleanly inside `fb_x0`)
    - Fret 1 orbs sit centered at `nut_x + 0.5 * px_per_fret` (`>= 55px` away from fret 0!)
    - The `"0"` fret label sits cleanly under the open-string slot (`fret_number_fits == True`).
    """
    visible_frets = max(4.0, float(cam_span))
    f_start = float(cam_fret) - visible_frets / 2.0
    open_slot_w = 54.0 * (1.0 - smoothstep(0.05, 0.55, f_start))
    frets_x0 = float(fb_x0) + open_slot_w
    px_per_fret = (float(fb_x1) - frets_x0) / visible_frets
    nut_x = frets_x0 + (0.0 - f_start) * px_per_fret
    fret0_x = nut_x - 27.0
    fret1_x = frets_x0 + (1.0 - 0.5 - f_start) * px_per_fret
    return {
        "visible_frets": visible_frets,
        "f_start": f_start,
        "open_slot_w": open_slot_w,
        "frets_x0": frets_x0,
        "px_per_fret": px_per_fret,
        "nut_x": nut_x,
        "fret0_x": fret0_x,
        "fret1_x": fret1_x,
    }


def build_phrases_with_patterns(
    raw_phrases: list[dict[str, Any]],
    notes: list[dict[str, Any]],
    *,
    use_1: bool,
    use_flats: bool = False,
) -> list[dict[str, Any]]:
    """Build V8 pre-lit playable pattern constellations (pattern_dots + pattern_edges + fret_span)."""
    pc_names = PC_FLAT if use_flats else PC_SHARP
    phrases: list[dict[str, Any]] = []
    for raw in raw_phrases:
        ph = dict(raw)
        sub_notes = [n for n in notes if not n.get("dead") and ph["t0"] - 0.002 <= n["t0"] < ph["t1"] - 0.002]
        seen: dict[tuple[int, int], int] = {}
        ordered_dots: list[dict[str, Any]] = []
        for n in sub_notes:
            pos = (n["string"], n["fret"])
            if pos not in seen:
                is_nc_ph = (ph.get("b_mode") == "nc") or (not ph.get("b_root"))
                if is_nc_ph:
                    deg = strip_octave(n["pitch_name"])
                    if "bend" in n["techs"] and bend_semitones(n.get("bend_val", 0)) >= 1:
                        semi = bend_semitones(n["bend_val"])
                        deg = "↑" + pc_names[(n["midi"] + semi) % 12]
                else:
                    deg = interval_for(
                        n["pitch_name"], ph["b_root"], ph["b_mode"], use_1=use_1, chord_symbol=ph.get("backing"),
                    )
                    if "bend" in n["techs"] and bend_semitones(n.get("bend_val", 0)) >= 1:
                        semi = bend_semitones(n["bend_val"])
                        tgt_pc = pc_names[(n["midi"] + semi) % 12]
                        deg = "↑" + interval_for(
                            tgt_pc + "4", ph["b_root"], ph["b_mode"], use_1=use_1, chord_symbol=ph.get("backing"),
                        )
                seen[pos] = len(ordered_dots)
                ordered_dots.append({
                    "string": n["string"],
                    "fret": n["fret"],
                    "deg": deg,
                    "role": n["role"],
                    "tap": bool(n.get("tap")),
                    "first_t0": n["t0"],
                    "last_t1": n["t1"],
                })
            else:
                ordered_dots[seen[pos]]["last_t1"] = max(ordered_dots[seen[pos]]["last_t1"], n["t1"])
                if n.get("tap"):
                    ordered_dots[seen[pos]]["tap"] = True

        edges: list[tuple[int, int]] = []
        sorted_idx = sorted(range(len(ordered_dots)), key=lambda i: (-ordered_dots[i]["string"], ordered_dots[i]["fret"]))
        for k in range(len(sorted_idx) - 1):
            ia, ib = sorted_idx[k], sorted_idx[k + 1]
            da, db = ordered_dots[ia], ordered_dots[ib]
            if abs(da["string"] - db["string"]) <= 2 and abs(da["fret"] - db["fret"]) <= 5:
                edges.append((ia, ib))

        ph["pattern_dots"] = ordered_dots
        ph["pattern_edges"] = edges
        if ordered_dots:
            all_f = [d["fret"] for d in ordered_dots]
            ph["fret_span"] = (min(all_f), max(all_f))
        else:
            ph["fret_span"] = (5, 10)
        phrases.append(ph)
    return phrases


def resolve_fretboard_max_fret(notes: list[dict[str, Any]]) -> int:
    """Auto-adapt fretboard upper bound to `max(24, song_max_fret)` capped at `MAX_SUPPORTED_FRET` (30)."""
    max_note_fret = max((int(n.get("fret", 0)) for n in notes if not n.get("dead")), default=0)
    return max(DEFAULT_MAX_FRET, min(MAX_SUPPORTED_FRET, max_note_fret))


def compute_smooth_camera_frets(
    total_frames: int,
    fps: int,
    notes: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """V8 damped spring fretboard camera pan/zoom engine."""
    max_fret_f = float(resolve_fretboard_max_fret(notes))
    centers = np.zeros(max(1, total_frames), dtype=np.float32)
    spans = np.zeros(max(1, total_frames), dtype=np.float32)
    init_ph = get_by_time(phrases, 0.10)[1] if phrases else None
    cur_c = float(init_ph["target_fret"]) if init_ph is not None else 5.0
    vel_c = 0.0
    if init_ph is not None:
        fs_lo0, fs_hi0 = init_ph["fret_span"]
        cur_s = min(15.6, max(12.2, float(fs_hi0 - fs_lo0) + 2.4)) if (fs_hi0 - fs_lo0) > 8 else 10.0
        early_f = [n["fret"] for n in notes if not n.get("dead") and n["t0"] <= 2.5]
        if early_f and min(early_f) <= 3:
            cur_c = min(cur_c, max(0.5 * cur_s, float(min(early_f)) + 0.5 * cur_s - 1.0))
        cur_c = max(0.5 * cur_s, min(max_fret_f - 0.5 * cur_s + 0.45, cur_c))
    else:
        cur_s = 10.0
    vel_s = 0.0
    dt = 1.0 / max(1, fps)
    for fi in range(total_frames):
        t = fi / float(max(1, fps))
        # Half-open interval [t0, t1): releases finished previous notes on exact boundary t == prev.t1 == next.t0
        # so giant position jumps (>= 17 frets) never mix the old & new frets into an unsolvable constraint!
        sustaining_notes = [
            n
            for n in notes
            if (not n.get("dead"))
            and (
                (n["t0"] - 1e-4 <= t < n["t1"] - 1e-4)
                or (n["t1"] <= n["t0"] + 2e-4 and abs(t - n["t0"]) <= 1e-4)
            )
        ]
        sustaining = [n["fret"] for n in sustaining_notes]
        _, ph_now = get_by_time(phrases, t)
        _, ph_ahead = get_by_time(phrases, t + 0.22)
        # During an active sustaining note, avoid premature pre-panning across a huge position jump
        if sustaining and abs(float(ph_ahead["target_fret"]) - float(ph_now["target_fret"])) >= 4.0:
            ph = ph_now
        else:
            ph = ph_ahead

        fs_lo, fs_hi = ph["fret_span"]
        ph_span = fs_hi - fs_lo
        if ph_span > 8:
            target_s = min(15.6, max(12.2, float(ph_span) + 2.4))
            target_c = 0.5 * (fs_lo + fs_hi)
            stiff_c, damp_c = 28.0, 10.6
        else:
            target_s = 10.0
            target_c = float(ph["target_fret"])
            near = []
            for n in notes:
                if n.get("dead"):
                    continue
                if t - 0.05 <= n["t0"] <= t + 0.32:
                    near.append(n["fret"])
            if near:
                lo_f, hi_f = min(near), max(near)
                if lo_f <= 2:
                    target_c = min(target_c, 0.5 * target_s + max(0.0, float(lo_f) - 1.0))
                if hi_f > target_c + 3.4 or lo_f < target_c - 3.4:
                    target_c = 0.5 * (lo_f + hi_f)
                lead_f = near[-1] if (len(near) >= 2 and abs(near[-1] - near[0]) >= 5) else near[0]
                if lead_f > target_c + 3.6:
                    target_c = lead_f - 3.2
                elif lead_f < target_c - 3.6:
                    target_c = lead_f + 3.2
            stiff_c, damp_c = 58.0, 14.8

        # Guarantee every currently sustaining note (or newest attacked note if simultaneous span > viewport)
        # stays strictly inside the visible fretboard window from exact attack frame 0 through release!
        if sustaining:
            s_lo, s_hi = min(sustaining), max(sustaining)
            if s_hi - s_lo > target_s - 2.0:
                target_s = min(18.0, float(s_hi - s_lo) + 2.4)

        half_s = 0.5 * target_s
        target_c = max(half_s, min(max_fret_f - half_s + 0.45, target_c))

        def _bounds_for_frets(frets_list: list[int], span_v: float) -> tuple[float, float]:
            hs = 0.5 * span_v
            lo_b = hs
            hi_b = max_fret_f - hs + 0.45
            for sf in frets_list:
                if sf == 0:
                    hi_b = min(hi_b, hs + 0.02)
                else:
                    hi_b = min(hi_b, float(sf) - 0.90 + hs)
                    lo_b = max(lo_b, min(max_fret_f + 0.45, float(sf) + 0.90) - hs)
            return lo_b, hi_b

        def _solvable_sustaining_bounds(span_v: float) -> tuple[float, float]:
            lo_b, hi_b = _bounds_for_frets(sustaining, span_v)
            if lo_b <= hi_b:
                return lo_b, hi_b
            # Attack-priority fallback: if truly simultaneous notes span wider than the viewport,
            # prioritize the most recently attacked note so its attack frame is ALWAYS visible!
            newest = max(sustaining_notes, key=lambda n: (float(n["t0"]), int(n.get("idx", 0))))
            return _bounds_for_frets([int(newest["fret"])], span_v)

        if sustaining:
            lo_t, hi_t = _solvable_sustaining_bounds(target_s)
            if lo_t <= hi_t:
                target_c = max(lo_t, min(hi_t, target_c))

        acc_c = stiff_c * (target_c - cur_c) - damp_c * vel_c
        vel_c += acc_c * dt
        cur_c += vel_c * dt
        acc_s = 32.0 * (target_s - cur_s) - 11.4 * vel_s
        vel_s += acc_s * dt
        cur_s += vel_s * dt

        if sustaining:
            lo_c, hi_c = _solvable_sustaining_bounds(cur_s)
            if lo_c <= hi_c:
                if cur_c < lo_c:
                    cur_c = lo_c
                    vel_c = max(0.0, vel_c)
                elif cur_c > hi_c:
                    cur_c = hi_c
                    vel_c = min(0.0, vel_c)

        centers[fi] = cur_c
        spans[fi] = cur_s
    return centers, spans


def compute_smooth_chord_windows(
    total_frames: int,
    fps: int,
    notes: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """V8 zero-flicker Gaussian-weighted local chord-tone box."""
    max_fret = resolve_fretboard_max_fret(notes)
    win_lo = np.zeros(max(1, total_frames), dtype=np.float32)
    win_hi = np.zeros(max(1, total_frames), dtype=np.float32)

    def raw_target_window(t: float) -> tuple[float, float]:
        _, ph = get_by_time(phrases, t)
        fs_lo, fs_hi = ph["fret_span"]
        if fs_hi - fs_lo <= 4:
            lo = float(max(1, fs_lo))
            hi = float(min(max_fret, max(fs_hi, fs_lo + 3)))
            return lo, hi
        w_sum = 0.0
        f_sum = 0.0
        for n in notes:
            if n.get("dead"):
                continue
            if n["t0"] < ph["t0"] - 0.02 or n["t0"] >= ph["t1"] + 0.02:
                continue
            mid_t = 0.5 * (n["t0"] + n["t1"])
            dt_n = mid_t - t
            if abs(dt_n) > 1.2:
                continue
            w = math.exp(-0.5 * (dt_n / 0.38) ** 2) * max(0.08, n["t1"] - n["t0"])
            w_sum += w
            f_sum += w * n["fret"]
        anchor = (f_sum / w_sum) if w_sum > 1e-5 else float(ph["target_fret"])
        lo = max(float(fs_lo), anchor - 2.0)
        hi = min(float(fs_hi), anchor + 2.0)
        if hi - lo < 4.0:
            hi = min(float(fs_hi), lo + 4.0)
            lo = max(float(fs_lo), hi - 4.0)
        return lo, hi

    lo0, hi0 = raw_target_window(0.0)
    cur_lo, vel_lo = lo0, 0.0
    cur_hi, vel_hi = hi0, 0.0
    dt = 1.0 / max(1, fps)
    prev_ph_idx = 0

    for fi in range(total_frames):
        t = fi / float(max(1, fps))
        ph_idx_now, _ = get_by_time(phrases, t)
        t_lo, t_hi = raw_target_window(t)
        if ph_idx_now != prev_ph_idx and abs(t_lo - cur_lo) >= 3.0:
            cur_lo, vel_lo = t_lo, 0.0
            cur_hi, vel_hi = t_hi, 0.0
        else:
            acc_lo = 34.0 * (t_lo - cur_lo) - 11.8 * vel_lo
            vel_lo += acc_lo * dt
            cur_lo += vel_lo * dt
            acc_hi = 34.0 * (t_hi - cur_hi) - 11.8 * vel_hi
            vel_hi += acc_hi * dt
            cur_hi += vel_hi * dt
        prev_ph_idx = ph_idx_now
        win_lo[fi] = cur_lo
        win_hi[fi] = max(cur_lo + 2.8, cur_hi)

    return win_lo, win_hi


def draw_fretboard(
    img_rgba: Image.Image,
    canvas_f32: np.ndarray,
    ebony_tex: Image.Image | None,
    glow_sprites: dict[str, np.ndarray],
    fonts: dict[str, Any],
    theme: dict[str, Any],
    scale: float,
    t: float,
    rms_val: float,
    data: dict[str, Any],
    phrases: list[dict[str, Any]],
    ph_idx: int,
    ph: dict[str, Any],
    active_note: dict[str, Any] | None,
    active_env: float,
    cam_fret: float,
    cam_span: float,
    ct_win_lo: float,
    ct_win_hi: float,
    *,
    language: str = "en",
    show_chord_tones: bool = True,
    show_pattern_constellation: bool = True,
    intro_enabled: bool = True,
    active_notes: list[tuple[dict[str, Any], float]] | None = None,
    bend_style: str = "in_fret_badge",
    string_label_mode: str = "octave",
) -> dict[str, Any] | None:
    if active_notes is None:
        active_list: list[tuple[dict[str, Any], float]] = (
            [(active_note, float(active_env))] if (active_note is not None and active_env > 0.0) else []
        )
    else:
        active_list = [(an, float(aenv)) for an, aenv in active_notes if an is not None and aenv > 0.0]
    active_note, active_env = active_list[0] if active_list else (None, 0.0)
    active_env_by_id: dict[int, float] = {id(an): aenv for an, aenv in active_list}
    font_set = fonts.get("__font_set__")
    eff_lang = effective_ui_language(language, font_set)
    draw = ScaledDraw(img_rgba, scale=scale, font_set=font_set)
    is_l = theme["is_light"]
    use_1 = theme["use_root_1"]
    use_flats = bool(data.get("use_flats", False))
    pc_names = PC_FLAT if use_flats else PC_SHARP
    notes = data.get("notes") or []
    max_fret = resolve_fretboard_max_fret(notes)
    last_note = notes[-1] if notes else None
    is_final_note = active_note is not None and last_note is not None and active_note is last_note
    tuning_by_str = resolve_tuning_at_time(data, t)
    if string_label_mode == "note":
        tuning_labels = [
            pc_names[tuning_by_str.get(s, DEFAULT_TUNING_BY_STR[s]) % 12]
            for s in range(1, 7)
        ]
    else:
        tuning_labels = [
            midi_to_pitch_name(tuning_by_str.get(s, DEFAULT_TUNING_BY_STR[s]), use_flats=use_flats)
            for s in range(1, 7)
        ]
    use_original_orb_bend = (bend_style == "original_orb")

    gold = theme["gold"]
    cyan = theme["cyan"]
    magenta = theme["magenta"]
    amber = theme["amber"]
    tap_color = theme["tap"]
    chord_white = theme["chord_white"]
    white = theme["white"]
    muted = theme["muted"]
    dim = theme["dim"]
    ivory = theme["ivory"]

    fb_x0 = MX_L + 46
    fb_x1 = MX_R - 14
    fb_y0 = FB_Y0 + 16
    fb_y1 = FB_Y1 - 54
    fb_w = fb_x1 - fb_x0
    fb_h = fb_y1 - fb_y0

    if not is_l:
        draw_card(draw, theme, (MX_L, FB_Y0, MX_R, FB_Y1), fill=theme["card_fill"], outline=theme["card_outline"], width=1, accent=theme[ph["accent_k"]])
        if ebony_tex is not None:
            img_rgba.alpha_composite(ebony_tex, (px_scale(fb_x0, scale), px_scale(fb_y0, scale)))
    else:
        draw_card(draw, theme, (fb_x0 - 4, fb_y0 - 4, fb_x1 + 4, fb_y1 + 4), fill=(255, 255, 255, 255), outline=(210, 216, 228, 195), width=1, radius=14)

    str_pad_y = 28.0
    str_gap = (fb_h - 2.0 * str_pad_y) / 5.0

    def string_to_y(s: float) -> float:
        return fb_y0 + str_pad_y + (s - 1.0) * str_gap

    geom = compute_fretboard_x_geometry(fb_x0, fb_x1, cam_fret, cam_span)
    visible_frets = geom["visible_frets"]
    f_start = geom["f_start"]
    open_slot_w = geom["open_slot_w"]
    frets_x0 = geom["frets_x0"]
    px_per_fret = geom["px_per_fret"]
    fb_zoom_s = min(1.0, (10.0 / max(10.0, visible_frets)) ** 0.52)

    def wire_to_x(f: float) -> float:
        return frets_x0 + (f - f_start) * px_per_fret

    def fret_to_x(f: float) -> float:
        if f == 0:
            return wire_to_x(0.0) - 27.0
        return frets_x0 + (f - 0.5 - f_start) * px_per_fret

    prev_ph = phrases[ph_idx - 1] if ph_idx > 0 else None
    ph_age = t - ph["t0"]
    ph_fade_in = smoothstep(0.0, 0.14, ph_age) if ph_idx > 0 else 1.0
    prev_ph_fade = (1.0 - ph_fade_in) if (prev_ph is not None and ph_age < 0.14) else 0.0

    ct_lo_int = max(1, int(math.floor(ct_win_lo - 0.6)))
    ct_hi_int = min(max_fret, int(math.ceil(ct_win_hi + 0.6)))

    def ct_edge_alpha(f_num: int) -> float:
        left_a = smoothstep(ct_win_lo - 0.65, ct_win_lo + 0.15, float(f_num))
        right_a = 1.0 - smoothstep(ct_win_hi - 0.15, ct_win_hi + 0.65, float(f_num))
        return left_a * right_a

    # =========================================================================
    # PEDAGOGY-SAFE ELECTRIC-GUITAR BEND & VIBRATO PHYSICS (PER ACTIVE VOICE)
    # =========================================================================
    # Every active fretting orb stays strictly anchored on its true string & actual fretted fret
    # (|active_disp_y| <= 0.30 * str_gap < 0.35 * str_gap); bend action is communicated via
    # subtle in-fret string deflection + a vertical bend arrow + target-pitch badge at the
    # fretted fret (NEVER a solid destination orb on fret + bend_semitones!).
    active_meta: dict[int, dict[str, Any]] = {}
    for an, aenv in active_list:
        ph_an = resolve_active_note_phrase(phrases, an, t)
        disp_y = 0.0
        vib_amp = 0.0
        b_tgt = None
        if aenv > 0.01:
            age = max(0.0, t - an["t0"])
            dur = max(0.08, an["t1"] - an["t0"])
            s_num = an["string"]
            bend_dir = 1.0 if s_num <= 3 else -1.0
            bv_a = int(an.get("bend_val", 0))
            semi_a = bend_semitones(bv_a)
            steps_a = bend_steps(bv_a)

            if "bend" in an["techs"] and (semi_a >= 1 or steps_a > 0.0):
                if an.get("bend_type") == "bend_release":
                    u = max(0.0, min(1.0, age / max(0.20, dur)))
                    strength = math.sin(u * math.pi) ** 0.85
                else:
                    strength = smoothstep(0.0, 0.11, age)
                vis_a = (
                    smoothstep(0.02, 0.22, strength)
                    if an.get("bend_type") == "bend_release"
                    else (0.45 + 0.55 * smoothstep(0.0, 0.08, age))
                )
                t_midi = an["midi"] + semi_a
                t_pc = pc_names[t_midi % 12]
                t_int = interval_for(
                    t_pc + "4", ph_an["b_root"], ph_an["b_mode"], use_1=use_1, chord_symbol=ph_an.get("backing"),
                )
                vb_in = 0.0
                wave_v = 0.0
                if "vibrato" in an["techs"] and age > 0.22:
                    vb_in = smoothstep(0.22, 0.42, age)
                    wave_v = 0.5 - 0.5 * math.cos((age - 0.22) * 2.0 * math.pi * 5.2)
                disp_y = compute_bend_orb_offset_y(
                    max(1, semi_a), str_gap, bend_dir, strength, vib_wave=wave_v, vib_in=vb_in,
                )
                b_tgt = {
                    "string": an["string"],
                    "from_f": an["fret"],
                    "to_f": min(max_fret, an["fret"] + semi_a),
                    "semi": semi_a,
                    "steps": steps_a,
                    "orig_pitch": strip_octave(an["pitch_name"]),
                    "orig_pitch_full": an["pitch_name"],
                    "pitch": t_pc,
                    "pitch_full": f"{t_pc}{t_midi // 12 - 1}",
                    "interval": t_int,
                    "strength": strength,
                    "vis_a": vis_a * aenv,
                    "bend_dir": bend_dir,
                }
            elif "vibrato" in an["techs"]:
                vib_in = smoothstep(0.08, 0.26, age)
                wave = 0.5 - 0.5 * math.cos((age - 0.08) * 2.0 * math.pi * 5.2)
                vib_amp = 0.18 * str_gap * vib_in * aenv
                disp_y = bend_dir * vib_amp * wave

        active_meta[id(an)] = {
            "ph_note": ph_an,
            "disp_y": disp_y,
            "vib_amp": vib_amp,
            "bend_tgt": b_tgt,
        }

    primary_meta = active_meta.get(id(active_note), {}) if active_note is not None else {}
    bend_tgt = primary_meta.get("bend_tgt")
    active_disp_y = float(primary_meta.get("disp_y", 0.0))
    vib_amp_now = float(primary_meta.get("vib_amp", 0.0))
    ph_note = primary_meta.get("ph_note", ph)

    # Whammy dive state
    whammy_now = None
    if active_note is not None and active_env > 0.01 and active_note.get("whammy"):
        wh = active_note["whammy"]
        wh_vis = smoothstep(wh["t_start"] - 0.26, wh["t_start"] - 0.02, t) * active_env
        if wh_vis > 0.01:
            u_w = max(0.0, min(1.0, (t - wh["t_start"]) / max(0.08, wh["t_end"] - wh["t_start"])))
            s_w = smoothstep(0.0, 1.0, u_w)
            p_w = 0.55 * s_w + 0.45 * (1.0 - (1.0 - u_w) ** 2.4) if u_w > 0.0 else 0.0
            cur_semi = wh["orig_semi"] + (wh["dest_semi"] - wh["orig_semi"]) * p_w
            dive_frac = min(1.0, abs(cur_semi) / max(1.0, abs(wh["dest_semi"])))
            bend_semi_0 = bend_tgt["semi"] if bend_tgt is not None else 0
            start_midi = active_note["midi"] + bend_semi_0
            start_fret = float(active_note["fret"] + bend_semi_0)
            start_pc = pc_names[start_midi % 12]
            start_pitch_full = f"{start_pc}{start_midi // 12 - 1}"
            eff_midi_f = float(start_midi) + cur_semi
            eff_fret_f = start_fret + cur_semi
            eff_midi_i = int(round(eff_midi_f))
            eff_pc = pc_names[eff_midi_i % 12]
            eff_pitch_full = f"{eff_pc}{eff_midi_i // 12 - 1}"
            eff_int = interval_for(
                eff_pc + "4", ph_note["b_root"], ph_note["b_mode"], use_1=use_1, chord_symbol=ph_note.get("backing"),
            )
            below_nut = eff_fret_f < 0.0
            nut_dock_x = fb_x0 + 26.0
            if eff_fret_f >= 0.5:
                tx_w = max(nut_dock_x, fret_to_x(eff_fret_f))
            elif eff_fret_f >= 0.0:
                tx_w = nut_dock_x + (max(nut_dock_x, fret_to_x(0.5)) - nut_dock_x) * (eff_fret_f / 0.5)
            else:
                tx_w = nut_dock_x
            whammy_now = {
                "vis": wh_vis,
                "u": u_w,
                "cur_semi": cur_semi,
                "dest_semi": wh["dest_semi"],
                "dive_frac": dive_frac,
                "active": t >= wh["t_start"] - 0.02,
                "string": active_note["string"],
                "start_pitch_full": start_pitch_full,
                "eff_fret_f": eff_fret_f,
                "eff_fret_i": max(0, int(round(eff_fret_f))),
                "eff_pc": eff_pc,
                "eff_pitch_full": eff_pitch_full,
                "eff_int": eff_int,
                "below_nut": below_nut,
                "tx": tx_w,
                "ty": string_to_y(active_note["string"]),
            }
            if bend_tgt is not None and dive_frac > 0.01:
                bend_tgt["vis_a"] *= 1.0 - smoothstep(0.01, 0.20, dive_frac)

    # Frets, Nut, Inlays, Fret Numbers
    first_f = max(1, int(math.floor(f_start)) - 1)
    last_f = min(max_fret, int(math.ceil(f_start + visible_frets)) + 1)
    fret_num_y = FB_Y1 - 24

    if f_start <= 0.45:
        nut_x = wire_to_x(0.0)
        if fb_x0 + 2.0 <= nut_x <= fb_x1 - 2.0:
            # Subtle headstock-side shading inside the dedicated open-string nut slot [fb_x0, nut_x]
            if nut_x > fb_x0 + 8.0:
                slot_tint = (238, 241, 248, 195) if is_l else (12, 9, 8, 128)
                draw.rectangle((fb_x0 + 1, fb_y0 + 2, nut_x - 2, fb_y1 - 2), fill=slot_tint)
            if not is_l:
                draw.line([(nut_x - 2, fb_y0 + 2), (nut_x - 2, fb_y1 - 2)], fill=(12, 10, 8, 220), width=2)
                draw.line([(nut_x + 1, fb_y0 + 2), (nut_x + 1, fb_y1 - 2)], fill=(ivory[0], ivory[1], ivory[2], 235), width=5)
            else:
                draw.line([(nut_x, fb_y0 + 2), (nut_x, fb_y1 - 2)], fill=(116, 124, 140, 235), width=5)
        open_lbl_x = fret_to_x(0.0)
        nut_col = muted if not is_l else (88, 98, 116)
        if any(an["fret"] == 0 and aenv > 0.15 for an, aenv in active_list):
            has_open_bend = any(
                an["fret"] == 0 and active_meta.get(id(an), {}).get("bend_tgt") is not None
                for an, _ in active_list
            )
            nut_col = (gold if has_open_bend else white) if not is_l else (gold if has_open_bend else cyan)
        if whammy_now is not None and whammy_now["dive_frac"] > 0.02 and whammy_now["eff_fret_f"] <= 0.55:
            nut_col = lerp_rgb(gold, magenta, 0.52)
        nut_bb = draw.textbbox((0, 0), "0", font=fonts["fb_fret"])
        nut_hw = 0.5 * (nut_bb[2] - nut_bb[0])
        if fret_number_fits(open_lbl_x, nut_hw, fb_x0, fb_x1, margin=6.0):
            draw.text_ink((open_lbl_x, fret_num_y), "0", font=fonts["fb_fret"], fill=nut_col, halign="center", valign="mid")

    for f in range(first_f, last_f + 1):
        wx = wire_to_x(f)
        if fb_x0 + 2 <= wx <= fb_x1 - 2:
            if is_l:
                draw.line([(wx, fb_y0 + 2), (wx, fb_y1 - 2)], fill=(192, 200, 214, 240), width=2)
            else:
                draw.line([(wx - 1.5, fb_y0 + 2), (wx - 1.5, fb_y1 - 2)], fill=(16, 13, 10, 210), width=2)
                draw.line([(wx, fb_y0 + 2), (wx, fb_y1 - 2)], fill=(122, 104, 80, 178), width=3)
                draw.line([(wx + 1.0, fb_y0 + 2), (wx + 1.0, fb_y1 - 2)], fill=(186, 160, 126, 148), width=1)

        fx = fret_to_x(f)
        f_lbl = str(f)
        f_bb = draw.textbbox((0, 0), f_lbl, font=fonts["fb_fret"])
        f_hw = 0.5 * (f_bb[2] - f_bb[0])
        if fret_number_fits(fx, f_hw, fb_x0, fb_x1, margin=6.0):
            in_w = ct_edge_alpha(f)
            is_mark = f in (3, 5, 7, 9, 12, 15, 17, 19, 21, 24, 27, 29)
            base_c = muted if is_mark else dim
            num_col = lerp_rgb(base_c, white, in_w) if not is_l else lerp_rgb((88, 98, 116), (22, 28, 42), in_w)
            if any(an["fret"] == f and aenv > 0.15 for an, aenv in active_list):
                has_f_bend = any(
                    an["fret"] == f and active_meta.get(id(an), {}).get("bend_tgt") is not None
                    for an, _ in active_list
                )
                num_col = (gold if has_f_bend else white) if not is_l else (gold if has_f_bend else cyan)
            if use_original_orb_bend and bend_tgt is not None and f == bend_tgt["to_f"] and bend_tgt["vis_a"] > 0.02:
                num_col = lerp_rgb(num_col, gold, bend_tgt["vis_a"])
            if whammy_now is not None and whammy_now["dive_frac"] > 0.02 and whammy_now["eff_fret_f"] >= 0.45:
                dist_f = abs(whammy_now["eff_fret_f"] - float(f))
                if dist_f < 0.75:
                    num_col = lerp_rgb(num_col, lerp_rgb(gold, magenta, 0.52), (1.0 - dist_f / 0.75) * whammy_now["vis"])
            draw.text_ink((fx, fret_num_y), f_lbl, font=fonts["fb_fret"], fill=num_col, halign="center", valign="mid")

        if fb_x0 + 16 <= fx <= fb_x1 - 16:
            inlay_o = (212, 220, 234, 200) if is_l else (195, 212, 234, 34)
            inlay_i = (188, 198, 218, 165) if is_l else (238, 246, 255, 58)
            if f in (12, 24):
                for iy in (string_to_y(2.5), string_to_y(4.5)):
                    draw.ellipse((fx - 6.5, iy - 6.5, fx + 6.5, iy + 6.5), fill=inlay_o)
                    draw.ellipse((fx - 2.8, iy - 2.8, fx + 2.8, iy + 2.8), fill=inlay_i)
            elif f in (3, 5, 7, 9, 15, 17, 19, 21, 27, 29):
                iy = string_to_y(3.5)
                draw.ellipse((fx - 6.5, iy - 6.5, fx + 6.5, iy + 6.5), fill=inlay_o)
                draw.ellipse((fx - 2.8, iy - 2.8, fx + 2.8, iy + 2.8), fill=inlay_i)

    # 2x supersampled (4K-AA) fretboard vector overlay — strictly clipped to [fb_x0, fb_x1]
    # so active orbs and halos NEVER bleed over the left tuning-label column!
    ss = 2
    ov_pad_y = 18
    ov_x0, ov_y0 = fb_x0, fb_y0 - ov_pad_y
    ov_w, ov_h = fb_w, fb_h + 2 * ov_pad_y
    ov_w_px, ov_h_px = px_scale(ov_w, scale), px_scale(ov_h, scale)
    ov = Image.new("RGBA", (ov_w_px * ss, ov_h_px * ss), (0, 0, 0, 0))
    od = ScaledDraw(ov, scale=scale, font_set=font_set)

    def to_ov(px_v: float, py_v: float) -> tuple[float, float]:
        return ((px_v - ov_x0) * ss, (py_v - ov_y0) * ss)

    def intro_wake_ct(s_num: int) -> float:
        if (not intro_enabled) or t >= INTRO_END:
            return 1.0
        t_start = 0.78 + (6 - s_num) * 0.085
        return ease_out_cubic(win_u(t, t_start, t_start + 0.34))

    def intro_wake_pat(s_num: int) -> float:
        if (not intro_enabled) or t >= INTRO_END:
            return 1.0
        t_start = 0.90 + (6 - s_num) * 0.095
        return ease_out_cubic(win_u(t, t_start, t_start + 0.36))

    def intro_spring_scale(s_num: int, is_pat: bool = False) -> float:
        if (not intro_enabled) or t >= INTRO_END:
            return 1.0
        t_start = (0.90 + (6 - s_num) * 0.095) if is_pat else (0.78 + (6 - s_num) * 0.085)
        u = win_u(t, t_start, t_start + 0.38)
        return 0.0 if u <= 0.001 else max(0.0, ease_out_back_soft(u))

    # Physically vibrating standing-wave strings (supports all simultaneous polyphonic active strings!)
    active_str_info: dict[int, tuple[float, float, tuple[int, int, int], float, float, bool]] = {}
    for n in notes:
        if n.get("dead"):
            continue
        s = n["string"]
        aenv_n = active_env_by_id.get(id(n), 0.0)
        if aenv_n > 0.02:
            age = max(0.0, t - n["t0"])
            att = math.exp(-age * 5.0)
            sustain_e = (0.58 + 0.36 * att + 0.14 * min(1.0, rms_val)) * aenv_n
            nx_a = max(fb_x0, min(fb_x1, fret_to_x(n["fret"])))
            m_n = active_meta.get(id(n), {})
            active_str_info[s] = (
                min(1.0, sustain_e),
                att,
                _note_color(n, theme),
                nx_a,
                float(m_n.get("disp_y", 0.0)),
                m_n.get("bend_tgt") is not None,
            )
        elif n["t1"] < t <= n["t1"] + 0.32 and n is not last_note:
            rel = 1.0 - (t - n["t1"]) / 0.32
            e = 0.55 * (rel ** 1.5)
            if s not in active_str_info or e > active_str_info[s][0]:
                nx_a = max(fb_x0, min(fb_x1, fret_to_x(n["fret"])))
                active_str_info[s] = (e, 0.2 * rel, _note_color(n, theme), nx_a, 0.0, False)

    for s in range(1, 7):
        sy = string_to_y(s)
        st = active_str_info.get(s)
        s_col = (
            lerp_rgb(muted, white, st[0])
            if (st is not None and not is_l)
            else (lerp_rgb((42, 50, 66), cyan, st[0]) if (st is not None and is_l) else (muted if not is_l else (42, 50, 66)))
        )
        draw.text_ink((MX_L + 22, sy), tuning_labels[s - 1], font=fonts["fb_str"], fill=s_col, halign="center", valign="mid")

        thickness = int(round(1.4 + (s - 1) * 0.42))
        if is_l:
            base_str_col = (132, 140, 156, 190) if s <= 3 else (112, 120, 136, 205)
            spec_a = 75 if s <= 3 else 55
        else:
            base_str_col = (156, 170, 192, 168) if s <= 3 else (188, 164, 138, 175)
            spec_a = 62 if s <= 3 else 46

        if st is not None and abs(st[4]) > 0.25:
            energy, att, scol, ax, disp_y, _ = st
            n_seg = 24
            pts_main, pts_shadow, pts_vib = [], [], []
            vib_wave = (1.6 * att + 0.45 * energy) * math.sin(t * 88.0 + s * 1.7)
            if whammy_now is not None and active_note is not None and s == active_note["string"] and whammy_now["dive_frac"] > 0.01:
                df_w = whammy_now["dive_frac"]
                vib_wave = (2.4 + 8.0 * df_w) * energy * math.sin(t * 25.0 + s)
                scol = lerp_rgb(scol, magenta, 0.55 * df_w)
            for k in range(n_seg + 1):
                u = k / float(n_seg)
                px = fb_x0 + u * fb_w
                if px <= ax:
                    frac = (px - fb_x0) / max(1.0, ax - fb_x0)
                    defl = disp_y * (frac ** 1.15)
                    w_osc = 0.0
                else:
                    frac = (fb_x1 - px) / max(1.0, fb_x1 - ax)
                    defl = disp_y * (frac ** 1.15)
                    u_br = (px - ax) / max(1.0, fb_x1 - ax)
                    w_osc = vib_wave * math.sin(u_br * math.pi)
                py = sy + defl
                pts_main.append(to_ov(px, py))
                pts_shadow.append(to_ov(px, py + 2.0))
                pts_vib.append(to_ov(px, py + w_osc))

            if not is_l:
                draw_polyline(od, pts_shadow, (4, 6, 10, 155), width=(thickness + 1) * ss)
            draw_polyline(od, pts_main, base_str_col, width=thickness * ss)
            draw_polyline(od, pts_vib, (scol[0], scol[1], scol[2], int((185 if is_l else 175) * energy)), width=(thickness + 2) * ss)
            if not is_l:
                draw_polyline(od, pts_main, (255, 255, 255, int(135 * energy)), width=1 * ss)
        else:
            p_l, p_r = to_ov(fb_x0, sy), to_ov(fb_x1, sy)
            if not is_l:
                od.line([to_ov(fb_x0, sy + 2), to_ov(fb_x1, sy + 2)], fill=(4, 6, 10, 160), width=(thickness + 1) * ss)
            od.line([p_l, p_r], fill=base_str_col, width=thickness * ss)
            spec_off = max(0.5, thickness * 0.45)
            od.line([to_ov(fb_x0, sy - spec_off), to_ov(fb_x1, sy - spec_off)], fill=(248, 250, 255, spec_a), width=1 * ss)
            if st is not None:
                energy, att, scol, ax, _, _ = st
                od.line([to_ov(fb_x0, sy), to_ov(ax, sy)], fill=(scol[0], scol[1], scol[2], int(65 * energy)), width=(thickness + 1) * ss)
                n_seg = 18
                amp = (2.4 * att + 0.55 * energy) * math.sin(t * 92.0 + s * 1.9)
                pts_ring = [to_ov(ax + (k / float(n_seg)) * (fb_x1 - ax), sy + amp * math.sin((k / float(n_seg)) * math.pi)) for k in range(n_seg + 1)]
                draw_polyline(od, pts_ring, (scol[0], scol[1], scol[2], int((185 if is_l else 175) * energy)), width=(thickness + 2) * ss)
                if not is_l:
                    od.line([to_ov(ax, sy), to_ov(fb_x1, sy)], fill=(255, 255, 255, int(130 * energy)), width=1 * ss)

    avoid_pts: list[tuple[float, float, float]] = []
    for an, aenv in active_list:
        if aenv > 0.05:
            disp_a = float(active_meta.get(id(an), {}).get("disp_y", 0.0))
            avoid_pts.append((fret_to_x(an["fret"]), string_to_y(an["string"]) + disp_a, 46.0))
            if use_original_orb_bend:
                bt_a = active_meta.get(id(an), {}).get("bend_tgt")
                if bt_a is not None and bt_a["vis_a"] > 0.05 and bt_a["semi"] >= 1:
                    avoid_pts.append((fret_to_x(bt_a["to_f"]), string_to_y(bt_a["string"]), 34.0))
    if whammy_now is not None and whammy_now["dive_frac"] > 0.015:
        avoid_pts.append((whammy_now["tx"], whammy_now["ty"], 32.0))

    def near_hero_orb(px_c: float, py_c: float) -> bool:
        for ax_c, ay_c, rad_c in avoid_pts:
            if math.hypot(px_c - ax_c, py_c - ay_c) < rad_c:
                return True
        return False

    # Layer 0: Release ghosts drawn UNDER backing chord-tone dots so translucent red/colored release ghosts
    # NEVER bleed over minimal_light chord-tone circles and degrade blue degree text contrast!
    for n in notes:
        if n.get("dead") or (id(n) in active_env_by_id) or n is last_note:
            continue
        rel_age = t - n["t1"]
        if 0.0 < rel_age <= 0.42:
            fade = math.exp(-rel_age / 0.14)
            if fade <= 0.04:
                continue
            nx, ny = fret_to_x(n["fret"]), string_to_y(n["string"])
            if not (fb_x0 - 8 <= nx <= fb_x1 + 8) or near_hero_orb(nx, ny):
                continue
            col = _note_color(n, theme)
            ox, oy = to_ov(nx, ny)
            r = int((14.5 + 7.5 * fade) * ss)
            od.ellipse(
                (ox - r, oy - r, ox + r, oy + r),
                fill=(col[0], col[1], col[2], int(145 * fade)),
                outline=(col[0], col[1], col[2], int(210 * fade)),
                width=2 * ss,
            )

    # Layer 0B: Comet Bezier trails drawn STRICTLY UNDER opaque chord-tone & pattern dot discs
    # so slide/motion trails NEVER invade any secondary degree glyph's background (WCAG >= 4.5:1 guaranteed)!
    trail_notes = [n for n in notes if not n.get("dead") and n["t0"] <= t and (t - n["t0"]) <= 0.65]
    if len(trail_notes) >= 2:
        for i in range(1, len(trail_notes)):
            n_prev, n_curr = trail_notes[i - 1], trail_notes[i]
            age_c = t - n_curr["t0"]
            alpha_f = max(0.0, 1.0 - age_c / 0.62) ** 1.35
            if alpha_f <= 0.03:
                continue
            p0 = (fret_to_x(n_prev["fret"]), string_to_y(n_prev["string"]))
            p2 = (fret_to_x(n_curr["fret"]), string_to_y(n_curr["string"]))
            mx = 0.5 * (p0[0] + p2[0])
            my = 0.5 * (p0[1] + p2[1]) - 22.0 * (1.0 if p0[1] >= p2[1] else -0.7)
            col = _note_color(n_curr, theme)
            pts = [
                (
                    (1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * mx + u ** 2 * p2[0],
                    (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * my + u ** 2 * p2[1],
                )
                for u in (st_i / 16.0 for st_i in range(17))
            ]
            for st_i in range(16):
                u = (st_i + 1) / 16.0
                seg_a = int(alpha_f * (0.25 + 0.75 * u) * (195 if is_l else 205))
                w_px = max(2, int((2.0 + 4.2 * u) * alpha_f * ss))
                od.line([to_ov(*pts[st_i]), to_ov(*pts[st_i + 1])], fill=(col[0], col[1], col[2], seg_a), width=w_px)

    # Layer 0C: Pre-lit pattern constellation edges (also strictly beneath opaque dot discs)
    pdots = ph["pattern_dots"] if show_pattern_constellation else []
    occupied_by_pattern = {(d["string"], d["fret"]) for d in pdots}
    active_pos_set: set[tuple[int, int]] = {
        (an["string"], an["fret"]) for an, aenv in active_list if aenv > 0.08
    }
    if last_note is not None and t >= last_note["t0"] and not active_pos_set:
        active_pos_set.add((last_note["string"], last_note["fret"]))

    pcoords: list[tuple[float, float, dict[str, Any]]] = []
    if show_pattern_constellation:
        if prev_ph is not None and prev_ph_fade > 0.03:
            prev_coords = [(fret_to_x(d["fret"]), string_to_y(d["string"]), d) for d in prev_ph["pattern_dots"]]
            for a_i, b_i in prev_ph["pattern_edges"]:
                if a_i < len(prev_coords) and b_i < len(prev_coords):
                    ax, ay, _ = prev_coords[a_i]
                    bx, by, _ = prev_coords[b_i]
                    if fb_x0 - 20 <= ax <= fb_x1 + 20 and fb_x0 - 20 <= bx <= fb_x1 + 20:
                        od.line([to_ov(ax, ay), to_ov(bx, by)], fill=(amber[0], amber[1], amber[2], int(70 * prev_ph_fade)), width=3 * ss)
            for gx, gy, d in prev_coords:
                if (d["string"], d["fret"]) in occupied_by_pattern or near_hero_orb(gx, gy):
                    continue
                if fb_x0 + 18 <= gx <= fb_x1 - 18:
                    ox, oy = to_ov(gx, gy)
                    r = 20 * ss
                    ec_out = (130, 154, 218) if is_l else (165, 128, 86)
                    od.ellipse((ox - r, oy - r, ox + r, oy + r), fill=None, outline=(ec_out[0], ec_out[1], ec_out[2], int(125 * prev_ph_fade)), width=2 * ss)

        pcoords = [(fret_to_x(d["fret"]), string_to_y(d["string"]), d) for d in pdots]
        for a_i, b_i in ph["pattern_edges"]:
            if a_i < len(pcoords) and b_i < len(pcoords):
                ax, ay, da = pcoords[a_i]
                bx, by, db = pcoords[b_i]
                if fb_x0 - 20 <= ax <= fb_x1 + 20 and fb_x0 - 20 <= bx <= fb_x1 + 20:
                    ea = ph_fade_in * min(intro_wake_pat(da["string"]), intro_wake_pat(db["string"]))
                    if ea > 0.03:
                        ec = tap_color if (da.get("tap") or db.get("tap")) else amber
                        od.line([to_ov(ax, ay), to_ov(bx, by)], fill=(ec[0], ec[1], ec[2], int((88 if is_l else 95) * ea)), width=3 * ss)

    # Layer 1: Zero-flicker backing chord tones (fully opaque disc fills in BOTH light and dark themes
    # guarantee >= 6:1 WCAG contrast even when slide trails or strings cross directly behind the dot!)
    chord_dots_visible = []
    chord_changed = prev_ph is not None and prev_ph["backing"] != ph["backing"]
    ct_cur_mul = ph_fade_in if chord_changed else 1.0

    if show_chord_tones:
        for cs, cf_dot, cdeg, _ in get_position_chord_tones(
            ph["backing"], tuning_by_str, ct_lo_int, ct_hi_int, use_1=use_1, use_flats=use_flats, max_fret=max_fret
        ):
            if (cs, cf_dot) in occupied_by_pattern or (cs, cf_dot) in active_pos_set:
                continue
            cx_c, cy_c = fret_to_x(cf_dot), string_to_y(cs)
            if near_hero_orb(cx_c, cy_c):
                continue
            edge_w = ct_edge_alpha(cf_dot) * intro_wake_ct(cs)
            # Hide partially faded scrolling-edge chord-tone dots below high-readability threshold (0.85),
            # while showing interior new-chord tones IMMEDIATELY on phrase-switch frame 0 with smooth ring fade-in!
            if edge_w < 0.85:
                continue
            if fb_x0 + 18 <= cx_c <= fb_x1 - 18:
                ring_fade = ct_cur_mul
                chord_dots_visible.append((cx_c, cy_c, cdeg, cs, cf_dot, edge_w))
                ox, oy = to_ov(cx_c, cy_c)
                is_root = cdeg in ("R", "1")
                r = (18.5 if is_root else 16.5) * fb_zoom_s * intro_spring_scale(cs, is_pat=False) * ss
                if is_l:
                    # Solid opaque light-blue pill fill guarantees >= 6:1 contrast from frame 0;
                    # smoothly fade only the outer ring across the 140ms chord transition.
                    out_a_l = int((85 + 165 * ring_fade) if is_root else (75 + 165 * ring_fade))
                    od.ellipse(
                        (ox - r, oy - r, ox + r, oy + r),
                        fill=(224, 234, 252, 255),
                        outline=(96, 128, 212, out_a_l) if is_root else (136, 160, 218, out_a_l),
                        width=2 * ss,
                    )
                else:
                    # Solid opaque warm-ebony disc blocks underlying slide trails/strings completely
                    # while preserving the subtle dark-souls aesthetic and >= 11:1 contrast!
                    dark_disc_fill = (48, 43, 38, 255) if is_root else (34, 30, 27, 255)
                    out_a = int(((65 + 130 * ring_fade) if is_root else (48 + 80 * ring_fade)) * edge_w)
                    od.ellipse(
                        (ox - r, oy - r, ox + r, oy + r),
                        fill=dark_disc_fill,
                        outline=(white[0], white[1], white[2], out_a) if is_root else (chord_white[0], chord_white[1], chord_white[2], out_a),
                        width=2 * ss,
                    )

    # Layer 2: Pre-lit playable pattern constellation dots (opaque-backed above trails & edges)
    if show_pattern_constellation:
        for gx, gy, d in pcoords:
            if (d["string"], d["fret"]) in active_pos_set or near_hero_orb(gx, gy):
                continue
            if fb_x0 + 18 <= gx <= fb_x1 - 18:
                pat_vis = intro_wake_pat(d["string"])
                ahead_w = 1.0 - smoothstep(d["last_t1"], d["last_t1"] + 0.25, t)
                if is_final_note and active_env < 0.99:
                    ahead_w *= active_env
                    pat_vis *= 0.25 + 0.75 * active_env
                if pat_vis <= 0.03:
                    continue
                ring_fade = ph_fade_in
                ox, oy = to_ov(gx, gy)
                sp_s = intro_spring_scale(d["string"], is_pat=True)
                r = 21.5 * fb_zoom_s * sp_s * ss
                # Keep interior dot fill fully opaque whenever label is visible (pat_vis >= 0.85) so
                # trails/edges underneath never bleed into pattern dot text background.
                fill_mul = pat_vis if pat_vis >= 0.85 else (pat_vis * ring_fade)
                opaque_a = 255 if pat_vis >= 0.85 else int((240 if is_l else 220) * fill_mul)
                if d.get("tap"):
                    ring_c = lerp_rgb((152, 118, 216), tap_color, ahead_w) if is_l else lerp_rgb((142, 96, 206), tap_color, ahead_w)
                    fill_a = opaque_a
                    fill_rgb = (244, 236, 255) if is_l else (46, 24, 70)
                elif d["role"] == "color":
                    ring_c = lerp_rgb((218, 166, 98), gold, ahead_w) if is_l else lerp_rgb((180, 145, 72), gold, ahead_w)
                    fill_a = opaque_a
                    fill_rgb = (255, 246, 234) if is_l else (52, 38, 16)
                elif d["role"] == "chromatic":
                    ring_c = lerp_rgb((218, 126, 138), magenta, ahead_w) if is_l else lerp_rgb((165, 72, 112), magenta, ahead_w)
                    fill_a = opaque_a
                    fill_rgb = (255, 240, 244) if is_l else (48, 20, 34)
                else:
                    ring_c = lerp_rgb((156, 176, 228), amber, ahead_w) if is_l else lerp_rgb((162, 118, 62), amber, ahead_w)
                    fill_a = opaque_a
                    fill_rgb = (238, 244, 255) if is_l else (42, 28, 16)
                out_a = int((70 + (95 + 85 * ahead_w) * ring_fade) * pat_vis)
                od.ellipse(
                    (ox - r, oy - r, ox + r, oy + r),
                    fill=(fill_rgb[0], fill_rgb[1], fill_rgb[2], fill_a),
                    outline=(ring_c[0], ring_c[1], ring_c[2], out_a),
                    width=3 * ss,
                )
                r2 = 17 * fb_zoom_s * sp_s * ss
                if d.get("tap"):
                    inner_ring_c = (tap_color[0], tap_color[1], tap_color[2], int((48 + 52 * ahead_w) * ring_fade * pat_vis))
                else:
                    inner_ring_c = (
                        (ring_c[0], ring_c[1], ring_c[2], int((48 + 48 * ahead_w) * ring_fade * pat_vis))
                        if is_l
                        else (255, 224, 175, int((32 + 40 * ahead_w) * ring_fade * pat_vis))
                    )
                od.ellipse((ox - r2, oy - r2, ox + r2, oy + r2), outline=inner_ring_c, width=1 * ss)

    # Layer 3B: Active orbs (all simultaneous polyphonic voices!) + bend target + whammy + 4K-AA bridge HUD
    for an_idx, (n, aenv) in enumerate(active_list):
        if aenv <= 0.02:
            continue
        m_n = active_meta.get(id(n), {})
        b_tgt_n = m_n.get("bend_tgt")
        disp_y_n = float(m_n.get("disp_y", 0.0))
        vib_amp_n = float(m_n.get("vib_amp", 0.0))
        age = max(0.0, t - n["t0"])
        nx = fret_to_x(n["fret"])
        ny = string_to_y(n["string"])
        ny_draw = ny + disp_y_n
        col = _note_color(n, theme)

        if fb_x0 + 8 <= nx <= fb_x1 - 8:
            # Bend indicator: pedagogy-safe in-fret vertical arrow (default) OR original Emotive Ballad destination orb
            if b_tgt_n is not None and b_tgt_n["vis_a"] > 0.02:
                bdir = b_tgt_n["bend_dir"]
                bvis = b_tgt_n["vis_a"]
                bstr = b_tgt_n["strength"]
                b_a = int(246 * bvis)
                if use_original_orb_bend and b_tgt_n["semi"] >= 1:
                    tx_b = fret_to_x(b_tgt_n["to_f"])
                    ty_b = string_to_y(b_tgt_n["string"])
                    if fb_x0 <= tx_b <= fb_x1:
                        arc_mid_x = 0.5 * (nx + tx_b)
                        arc_mid_y = ny_draw + bdir * 16.0
                        p0_ov = to_ov(nx + 21.0, ny_draw)
                        p1_ov = to_ov(arc_mid_x, arc_mid_y)
                        p2_ov = to_ov(tx_b - 23.0, ty_b + bdir * 10.0)
                        draw_bezier_curve(od, p0_ov, p1_ov, p2_ov, fill=(gold[0], gold[1], gold[2], b_a), width=3.0 * ss, steps=20)
                        tdx_b, tdy_b = (p2_ov[0] - p1_ov[0]), (p2_ov[1] - p1_ov[1])
                        tlen_b = max(1e-4, math.hypot(tdx_b, tdy_b))
                        ux_b, uy_b = tdx_b / tlen_b, tdy_b / tlen_b
                        px_b, py_b = -uy_b, ux_b
                        hw_a = 5.5 * ss
                        od.polygon(
                            [
                                (p2_ov[0] + ux_b * (6.0 * ss), p2_ov[1] + uy_b * (6.0 * ss)),
                                (p2_ov[0] - ux_b * (7.0 * ss) + px_b * hw_a, p2_ov[1] - uy_b * (7.0 * ss) + py_b * hw_a),
                                (p2_ov[0] - ux_b * (7.0 * ss) - px_b * hw_a, p2_ov[1] - uy_b * (7.0 * ss) - py_b * hw_a),
                            ],
                            fill=(gold[0], gold[1], gold[2], b_a),
                        )
                        tox_b, toy_b = to_ov(tx_b, ty_b)
                        tr_outer = int((26.5 + 4.0 * bstr) * fb_zoom_s * ss)
                        tr_inner = int(22.5 * fb_zoom_s * ss)
                        od.ellipse(
                            (tox_b - tr_outer, toy_b - tr_outer, tox_b + tr_outer, toy_b + tr_outer),
                            outline=(gold[0], gold[1], gold[2], int((70 + 145 * bstr) * bvis)),
                            width=2 * ss,
                        )
                        od.ellipse(
                            (tox_b - tr_inner, toy_b - tr_inner, tox_b + tr_inner, toy_b + tr_inner),
                            fill=(gold[0], gold[1], gold[2], int((85 + 165 * bstr) * bvis)),
                            outline=(255, 255, 255, int((150 + 100 * bstr) * bvis)),
                            width=3 * ss,
                        )
                        add_glow(canvas_f32, glow_sprites["gold"], tx_b, ty_b, scale, theme["glow_scale"], (0.28 + 0.62 * bstr) * bvis)
                else:
                    # Subtle golden anchor ring centered on the TRUE string line at the fretted fret
                    ox0, oy0 = to_ov(nx, ny)
                    anchor_r = int((29.0 + 2.5 * bstr) * fb_zoom_s * ss)
                    od.ellipse(
                        (ox0 - anchor_r, oy0 - anchor_r, ox0 + anchor_r, oy0 + anchor_r),
                        outline=(gold[0], gold[1], gold[2], int((85 + 115 * bstr) * bvis)),
                        width=2 * ss,
                    )
                    # Crisp vertical bend arrow inside the SAME fret cell (unmistakably vertical bend, never horizontal slide)
                    arr_side = 1.0 if (nx + 36.0 <= fb_x1 - 12.0) else -1.0
                    arrow_x = nx + arr_side * 30.0
                    arrow_y0 = ny_draw - bdir * 4.0
                    arrow_y1 = ny_draw + bdir * (22.0 + 8.0 * bstr)
                    # Keep arrow tip cleanly inside the fretboard vertical frame
                    arrow_y1 = max(fb_y0 + 10.0, min(fb_y1 - 10.0, arrow_y1))
                    p0_ov = to_ov(nx + arr_side * 22.0, arrow_y0)
                    p1_ov = to_ov(arrow_x, arrow_y0 + bdir * 4.0)
                    p2_ov = to_ov(arrow_x, arrow_y1)
                    draw_bezier_curve(od, p0_ov, p1_ov, p2_ov, fill=(gold[0], gold[1], gold[2], b_a), width=3.2 * ss, steps=14)
                    tip_y = p2_ov[1] + bdir * (6.5 * ss)
                    base_y = p2_ov[1] - bdir * (6.5 * ss)
                    hw_a = 5.5 * ss
                    od.polygon(
                        [
                            (p2_ov[0], tip_y),
                            (p2_ov[0] - hw_a, base_y),
                            (p2_ov[0] + hw_a, base_y),
                        ],
                        fill=(gold[0], gold[1], gold[2], b_a),
                    )

            if an_idx == 0 and whammy_now is not None and whammy_now["dive_frac"] > 0.015:
                df_w = whammy_now["dive_frac"]
                w_vis = whammy_now["vis"]
                w_col = lerp_rgb(gold, magenta, 0.52)
                tx_w, ty_w = whammy_now["tx"], whammy_now["ty"]
                dx_w = tx_w - nx
                orb_clear = smoothstep(14.0, 44.0, abs(dx_w))
                w_orb_a = w_vis * min(1.0, df_w * 5.0) * orb_clear
                whammy_now["orb_vis_a"] = w_orb_a

                if w_orb_a > 0.03:
                    bdir_w = -1.0 if n["string"] >= 4 else 1.0
                    if dx_w < -30.0:
                        p0_d = to_ov(nx - 21.0, ny_draw)
                        p2_d = to_ov(tx_w + 25.0, ty_w + bdir_w * 6.0)
                    else:
                        p0_d = to_ov(nx + 21.0, ny_draw)
                        p2_d = to_ov(tx_w - 25.0, ty_w + bdir_w * 6.0)
                    p1_d = (0.5 * (p0_d[0] + p2_d[0]), min(p0_d[1], p2_d[1]) + bdir_w * (22.0 * ss))
                    w_a = int(246 * w_orb_a)
                    draw_bezier_curve(od, p0_d, p1_d, p2_d, fill=(w_col[0], w_col[1], w_col[2], w_a), width=3.5 * ss, steps=22)
                    tdx_d, tdy_d = (p2_d[0] - p1_d[0]), (p2_d[1] - p1_d[1])
                    tlen_d = max(1e-4, math.hypot(tdx_d, tdy_d))
                    ux_d, uy_d = tdx_d / tlen_d, tdy_d / tlen_d
                    px_d, py_d = -uy_d, ux_d
                    od.polygon(
                        [
                            (p2_d[0] + ux_d * (6 * ss), p2_d[1] + uy_d * (6 * ss)),
                            (p2_d[0] - ux_d * (7 * ss) + px_d * (5.5 * ss), p2_d[1] - uy_d * (7 * ss) + py_d * (5.5 * ss)),
                            (p2_d[0] - ux_d * (7 * ss) - px_d * (5.5 * ss), p2_d[1] - uy_d * (7 * ss) - py_d * (5.5 * ss)),
                        ],
                        fill=(w_col[0], w_col[1], w_col[2], w_a),
                    )
                    wox, woy = to_ov(tx_w, ty_w)
                    w_col_dim = lerp_rgb((54, 24, 20) if not is_l else (238, 200, 196), w_col, 0.25 + 0.75 * aenv)
                    pulse_sub = (0.5 + 0.5 * math.sin(t * 10.0)) if whammy_now["below_nut"] else 0.0
                    wr_outer = int((26.5 + 4.0 * df_w + 2.5 * pulse_sub) * ss)
                    wr_inner = int(22.5 * ss)
                    od.ellipse((wox - wr_outer, woy - wr_outer, wox + wr_outer, woy + wr_outer), outline=(w_col_dim[0], w_col_dim[1], w_col_dim[2], int((115 + 125 * df_w) * w_orb_a)), width=2 * ss)
                    od.ellipse((wox - wr_inner, woy - wr_inner, wox + wr_inner, woy + wr_inner), fill=(w_col_dim[0], w_col_dim[1], w_col_dim[2], int((165 + 80 * df_w) * w_orb_a)), outline=(255, 255, 255, int(245 * w_orb_a * (0.35 + 0.65 * aenv))), width=3 * ss)
                    if whammy_now["below_nut"]:
                        chev_a = int((175 + 75 * pulse_sub) * w_orb_a)
                        for c_off in (0.0, 9.0):
                            cx_c = tx_w - 26.0 - c_off
                            if cx_c >= fb_x0 - 8.0:
                                od.line([to_ov(cx_c + 5, ty_w - 7), to_ov(cx_c, ty_w), to_ov(cx_c + 5, ty_w + 7)], fill=(w_col[0], w_col[1], w_col[2], chev_a), width=2.5 * ss)
                    add_glow(canvas_f32, glow_sprites["magenta"], tx_w, ty_w, scale, theme["glow_scale"], (0.34 + 0.44 * df_w) * w_orb_a)
            elif an_idx == 0 and whammy_now is not None:
                whammy_now["orb_vis_a"] = 0.0

            # 4K-AA Pivoting Chrome Tremolo Bridge HUD
            if an_idx == 0 and whammy_now is not None and whammy_now["vis"] > 0.02:
                w_vis = whammy_now["vis"]
                df_w = whammy_now["dive_frac"]
                w_acc = lerp_rgb(gold, magenta, 0.52)
                wx0, wy0, wx1, wy1 = fb_x1 - 210, fb_y0 + 10, fb_x1 - 12, fb_y0 + 186
                p_tl, p_br = to_ov(wx0, wy0), to_ov(wx1, wy1)
                hud_bg = (255, 255, 255, int(242 * w_vis)) if is_l else (15, 12, 12, int(236 * w_vis))
                od.rounded_rectangle((p_tl[0], p_tl[1], p_br[0], p_br[1]), radius=10 * ss, fill=hud_bg, outline=(w_acc[0], w_acc[1], w_acc[2], int(210 * w_vis)), width=1.5 * ss)
                cx_piv, cy_piv = wx1 - 38.0, wy0 + 68.0
                b_tl, b_br = to_ov(cx_piv - 10, cy_piv - 18), to_ov(cx_piv + 18, cy_piv + 20)
                od.rounded_rectangle((b_tl[0], b_tl[1], b_br[0], b_br[1]), radius=4 * ss, fill=(110, 116, 128, int(235 * w_vis)) if is_l else (42, 40, 44, int(248 * w_vis)), outline=(165, 170, 182, int(210 * w_vis)) if is_l else (185, 178, 168, int(195 * w_vis)), width=1 * ss)
                for s_off in (-11, -4, 3, 10):
                    od.line([to_ov(cx_piv - 6, cy_piv + s_off), to_ov(cx_piv + 14, cy_piv + s_off)], fill=(220, 224, 232, int(190 * w_vis)) if is_l else (140, 134, 126, int(185 * w_vis)), width=1 * ss)
                arm_len = 86.0
                th0 = math.radians(14.0)
                th_now = math.radians(14.0 - 46.0 * df_w)
                gx_tip, gy_tip = cx_piv - arm_len * math.cos(th0), cy_piv - arm_len * math.sin(th0)
                od.line([to_ov(cx_piv, cy_piv), to_ov(gx_tip, gy_tip)], fill=(165, 172, 186, int(85 * w_vis)) if is_l else (175, 165, 152, int(68 * w_vis)), width=2 * ss)
                if df_w > 0.015:
                    arc_r = arm_len * 0.84
                    arc_pts = [to_ov(cx_piv - arc_r * math.cos(th0 + (th_now - th0) * (k_a / 24.0)), cy_piv - arc_r * math.sin(th0 + (th_now - th0) * (k_a / 24.0))) for k_a in range(25)]
                    draw_polyline(od, arc_pts, (w_acc[0], w_acc[1], w_acc[2], int(220 * w_vis)), width=2.2 * ss)
                    ap_e, ap_p = arc_pts[-1], arc_pts[-2]
                    adx, ady = ap_e[0] - ap_p[0], ap_e[1] - ap_p[1]
                    alen = max(1e-4, math.hypot(adx, ady))
                    aux, auy = adx / alen, ady / alen
                    apx, apy = -auy, aux
                    od.polygon([(ap_e[0] + aux * (5.5 * ss), ap_e[1] + auy * (5.5 * ss)), (ap_e[0] - aux * (5.0 * ss) + apx * (4.2 * ss), ap_e[1] - auy * (5.0 * ss) + apy * (4.2 * ss)), (ap_e[0] - aux * (5.0 * ss) - apx * (4.2 * ss), ap_e[1] - auy * (5.0 * ss) - apy * (4.2 * ss))], fill=(w_acc[0], w_acc[1], w_acc[2], int(242 * w_vis)))
                tx_arm, ty_arm = cx_piv - arm_len * math.cos(th_now), cy_piv - arm_len * math.sin(th_now)
                if not is_l:
                    od.line([to_ov(cx_piv, cy_piv + 2.2), to_ov(tx_arm, ty_arm + 2.2)], fill=(6, 5, 5, int(195 * w_vis)), width=5.5 * ss)
                od.line([to_ov(cx_piv, cy_piv), to_ov(tx_arm, ty_arm)], fill=(58, 66, 82, int(245 * w_vis)) if is_l else (206, 208, 218, int(252 * w_vis)), width=4.2 * ss)
                od.line([to_ov(cx_piv, cy_piv - 1.0), to_ov(tx_arm, ty_arm - 1.0)], fill=(185, 192, 206, int(180 * w_vis)) if is_l else (255, 252, 246, int(220 * w_vis)), width=1.4 * ss)
                pc_ov, tc_ov = to_ov(cx_piv, cy_piv), to_ov(tx_arm, ty_arm)
                od.ellipse((pc_ov[0] - 6 * ss, pc_ov[1] - 6 * ss, pc_ov[0] + 6 * ss, pc_ov[1] + 6 * ss), fill=(w_acc[0], w_acc[1], w_acc[2], int(248 * w_vis)), outline=(255, 255, 255, int(238 * w_vis)), width=1.5 * ss)
                od.ellipse((tc_ov[0] - 5.2 * ss, tc_ov[1] - 5.2 * ss, tc_ov[0] + 5.2 * ss, tc_ov[1] + 5.2 * ss), fill=(248, 248, 252, int(252 * w_vis)) if is_l else (248, 236, 214, int(252 * w_vis)), outline=(w_acc[0], w_acc[1], w_acc[2], int(242 * w_vis)), width=1.5 * ss)
                bx0_o, by0_o = to_ov(wx0 + 14, wy1 - 18)
                bx1_o, by1_o = to_ov(wx1 - 14, wy1 - 11)
                od.rounded_rectangle((bx0_o, by0_o, bx1_o, by1_o), radius=3.5 * ss, fill=(218, 224, 236, int(218 * w_vis)) if is_l else (46, 36, 36, int(218 * w_vis)))
                if df_w > 0.008:
                    fw_o = max(4.0 * ss, (bx1_o - bx0_o) * df_w)
                    od.rounded_rectangle((bx0_o, by0_o, bx0_o + fw_o, by1_o), radius=3.5 * ss, fill=(w_acc[0], w_acc[1], w_acc[2], int(248 * w_vis)))

            # Active orb
            ox, oy = to_ov(nx, ny_draw)
            rip_u = min(1.0, age / 0.32)
            if rip_u < 1.0:
                rr = int((26 + 29 * (1.0 - (1.0 - rip_u) ** 2)) * ss)
                ra = int((1.0 - rip_u) * 195 * aenv)
                od.ellipse((ox - rr, oy - rr, ox + rr, oy + rr), outline=(col[0], col[1], col[2], ra), width=2.2 * ss)
            if vib_amp_n > 0.15:
                vpulse = 0.5 + 0.5 * math.sin((age - 0.12) * 2.0 * math.pi * 5.8)
                vr = int((31.0 + 3.2 * vpulse) * ss)
                va = int((75 + 75 * vpulse) * aenv)
                od.ellipse((ox - vr, oy - vr, ox + vr, oy + vr), outline=(col[0], col[1], col[2], va), width=2 * ss)
            if n.get("tap"):
                rh = int(31.5 * ss)
                hc = (166, 126, 238) if is_l else (226, 188, 255)
                od.ellipse((ox - rh, oy - rh, ox + rh, oy + rh), outline=(hc[0], hc[1], hc[2], int(205 * aenv)), width=2 * ss)
            elif n["role"] == "color":
                rh = int(31.5 * ss)
                hc = (232, 162, 68) if is_l else (255, 224, 130)
                od.ellipse((ox - rh, oy - rh, ox + rh, oy + rh), outline=(hc[0], hc[1], hc[2], int(185 * aenv)), width=2 * ss)
            elif is_l:
                rh = int(31.0 * ss)
                od.ellipse((ox - rh, oy - rh, ox + rh, oy + rh), outline=(col[0], col[1], col[2], int(145 * aenv)), width=2 * ss)

            r_breath = 0.8 * math.sin(age * 9.0) * (1.0 if age > 0.35 else 0.0) if "vibrato" in n["techs"] else 0.0
            r_scale_poly = 0.90 if len(active_list) >= 3 else 1.0
            r = int((25.5 + 3.8 * math.exp(-age * 14.0) + r_breath) * fb_zoom_s * r_scale_poly * ss)
            dim_base = (220, 224, 234) if is_l else (42, 28, 18)
            col_dim = lerp_rgb(dim_base, col, 0.25 + 0.75 * aenv) if aenv < 0.99 else col
            od.ellipse(
                (ox - r, oy - r, ox + r, oy + r),
                fill=(col_dim[0], col_dim[1], col_dim[2], int(248 * aenv)),
                outline=(255, 255, 255, int(248 * (aenv ** 1.25))),
                width=3 * ss,
            )
            gkey = _note_glow_key(n)
            audio_breath = 0.12 * min(1.0, rms_val) if age > 0.30 else 0.0
            glow_int = (0.76 + 0.35 * math.exp(-age * 10.0) + audio_breath) * (aenv ** 1.35)
            if len(active_list) >= 2:
                glow_int *= 0.82
            nx_glow = max(fb_x0 + 24.0, min(fb_x1 - 24.0, nx))
            add_glow(canvas_f32, glow_sprites[gkey], nx_glow, ny_draw, scale, theme["glow_scale"], glow_int)

    ov_1x = ov.resize((ov_w_px, ov_h_px), resample=Image.Resampling.LANCZOS)
    img_rgba.alpha_composite(ov_1x, (px_scale(ov_x0, scale), px_scale(ov_y0, scale)))

    # Crisp native-res labels overlay
    wh_box = (fb_x1 - 216, fb_y0 + 4, fb_x1 - 6, fb_y0 + 192) if (whammy_now is not None and whammy_now["vis"] > 0.08) else None

    for cx_c, cy_c, cdeg, cs, cf_dot, w_a in chord_dots_visible:
        if (cs, cf_dot) in active_pos_set:
            continue
        if wh_box is not None and (wh_box[0] <= cx_c <= wh_box[2] and wh_box[1] <= cy_c <= wh_box[3]):
            continue
        if is_l:
            tc = (22, 54, 174, int(250 * max(0.94, w_a))) if cdeg == "1" else (42, 74, 176, int(242 * max(0.94, w_a)))
        else:
            tc = (white[0], white[1], white[2], int(244 * max(0.94, w_a))) if cdeg == "R" else (chord_white[0], chord_white[1], chord_white[2], int(230 * max(0.94, w_a)))
        draw.text_ink((cx_c, cy_c), cdeg, font=fonts["fb_ct"], fill=tc, halign="center", valign="mid")

    for gx, gy, d in pcoords:
        if (d["string"], d["fret"]) in active_pos_set or near_hero_orb(gx, gy):
            continue
        if wh_box is not None and (wh_box[0] <= gx <= wh_box[2] and wh_box[1] <= gy <= wh_box[3]):
            continue
        if fb_x0 + 18 <= gx <= fb_x1 - 18:
            pat_vis = intro_wake_pat(d["string"])
            if is_final_note and active_env < 0.99:
                pat_vis *= 0.25 + 0.75 * active_env
            # Show pattern degree labels IMMEDIATELY on phrase-switch frame 0 at WCAG >= 4.5:1
            # (never blank out during the 140ms phrase ring fade-in); gate only on intro/final-note fade.
            if pat_vis < 0.85:
                continue
            ahead_w = 1.0 - smoothstep(d["last_t1"], d["last_t1"] + 0.25, t)
            if d.get("tap"):
                tc_rgb = lerp_rgb((112, 66, 194), tap_color, ahead_w) if is_l else lerp_rgb((176, 146, 214), lerp_rgb(tap_color, white, 0.48), ahead_w)
            elif d["role"] == "color":
                tc_rgb = lerp_rgb((156, 92, 24), (178, 88, 6), ahead_w) if is_l else lerp_rgb((185, 152, 100), lerp_rgb(gold, white, 0.45), ahead_w)
            elif is_l:
                tc_rgb = lerp_rgb((54, 78, 152), cyan, ahead_w)
            else:
                tc_rgb = lerp_rgb((186, 164, 140), lerp_rgb(amber, white, 0.55), ahead_w)
            lbl_a = int(255 * max(0.95, pat_vis))
            draw.text_ink((gx, gy), d["deg"], font=fonts["fb_guide"], fill=(tc_rgb[0], tc_rgb[1], tc_rgb[2], lbl_a), halign="center", valign="mid")

    pbg = theme["pill_bg"]
    orb_t = theme["orb_txt"]
    for an, aenv in active_list:
        m_a = active_meta.get(id(an), {})
        b_tgt_a = m_a.get("bend_tgt")
        disp_a = float(m_a.get("disp_y", 0.0))
        if b_tgt_a is not None and b_tgt_a["vis_a"] > 0.04:
            if use_original_orb_bend and b_tgt_a["semi"] >= 1:
                bvis = b_tgt_a["vis_a"]
                tx_b = fret_to_x(b_tgt_a["to_f"])
                ty_b = string_to_y(b_tgt_a["string"])
                if fb_x0 <= tx_b <= fb_x1:
                    main_bt = b_tgt_a["interval"] if (is_l and b_tgt_a["interval"]) else b_tgt_a["pitch"]
                    txt_rgb = orb_t if (b_tgt_a["strength"] > 0.45 or is_l) else white
                    draw.text_ink(
                        (tx_b, ty_b),
                        main_bt,
                        font=fonts["fb_dot_tgt"],
                        fill=(txt_rgb[0], txt_rgb[1], txt_rgb[2], int(255 * bvis)),
                        halign="center",
                        valign="mid",
                    )
                    t_lbl = b_tgt_a["pitch"] if is_l else b_tgt_a["interval"]
                    if t_lbl:
                        tb_p = draw.textbbox((0, 0), t_lbl, font=fonts["fb_tag"])
                        tw_p = max(28.0, (tb_p[2] - tb_p[0]) + 14.0)
                        bdir_p = 1.0 if b_tgt_a["string"] == 1 else -1.0
                        px = max(fb_x0 + tw_p * 0.5 + 4.0, min(fb_x1 - tw_p * 0.5 - 4.0, tx_b + 24.0))
                        py = max(fb_y0 + 14.0, min(fb_y1 - 14.0, ty_b + bdir_p * 21.0))
                        draw.rounded_rectangle(
                            (px - tw_p / 2.0, py - 11, px + tw_p / 2.0, py + 11),
                            radius=6 if is_l else 4,
                            fill=(pbg[0], pbg[1], pbg[2], int(244 * bvis)),
                            outline=(gold[0], gold[1], gold[2], int(245 * bvis)),
                            width=1,
                        )
                        txt_c = (138, 62, 0) if is_l else gold
                        draw.text_ink(
                            (px, py),
                            t_lbl,
                            font=fonts["fb_tag"],
                            fill=(txt_c[0], txt_c[1], txt_c[2], int(255 * bvis)),
                            halign="center",
                            valign="mid",
                        )
            else:
                # Target-pitch badge attached ONLY beside the actual fretted fret (never on fret + bend_semitones)
                ax_b = fret_to_x(b_tgt_a["from_f"])
                ay_b = string_to_y(b_tgt_a["string"]) + disp_a
                if fb_x0 - 8 <= ax_b <= fb_x1 + 8:
                    # Verify glyph support for Unicode arrow before using '→' (prevents tofu box on Latin-only fonts)
                    use_ascii = bool(font_set is not None and not font_set.cjk_bold.supports_cjk)
                    arr_s = "->" if use_ascii else "→"
                    if b_tgt_a["semi"] >= 1:
                        b_tag = (
                            f"{b_tgt_a['orig_pitch_full']}{arr_s}{b_tgt_a['pitch_full']}·{b_tgt_a['interval']}"
                            if b_tgt_a["interval"]
                            else f"{b_tgt_a['orig_pitch_full']}{arr_s}{b_tgt_a['pitch_full']}"
                        )
                    else:
                        b_tag = f"{b_tgt_a['orig_pitch_full']}(+¼)"
                    tb_p = draw.textbbox((0, 0), b_tag, font=fonts["fb_tag"])
                    tw_p = max(68.0, (tb_p[2] - tb_p[0]) + 18.0)
                    # Keep target-pitch pill & text at full WCAG-compliant contrast from attack frame 1
                    # (never multiply text/pill alpha by 0.45); flip cleanly to the LEFT if right edge would clip!
                    bdir_p = b_tgt_a["bend_dir"]
                    side_sign = 1.0 if (ax_b + 36.0 + tw_p <= fb_x1 - 6.0) else -1.0
                    px = ax_b + side_sign * (36.0 + tw_p * 0.5)
                    px = max(fb_x0 + tw_p * 0.5 + 6.0, min(fb_x1 - tw_p * 0.5 - 6.0, px))
                    py = ay_b + bdir_p * 18.0
                    py = max(fb_y0 + 16.0, min(fb_y1 - 16.0, py))
                    draw.rounded_rectangle(
                        (px - tw_p / 2.0, py - 12, px + tw_p / 2.0, py + 12),
                        radius=6 if is_l else 4,
                        fill=(pbg[0], pbg[1], pbg[2], 252 if is_l else 250),
                        outline=(gold[0], gold[1], gold[2], 255),
                        width=2 if is_l else 1,
                    )
                    txt_c = (138, 62, 0) if is_l else gold
                    draw.text_ink(
                        (px, py),
                        b_tag,
                        font=fonts["fb_tag"],
                        fill=(txt_c[0], txt_c[1], txt_c[2], 255),
                        halign="center",
                        valign="mid",
                    )

    if whammy_now is not None and whammy_now.get("orb_vis_a", 0.0) > 0.04:
        wvis = whammy_now["orb_vis_a"]
        w_acc = lerp_rgb(gold, magenta, 0.52)
        tx_w, ty_w = whammy_now["tx"], whammy_now["ty"]
        draw.text_ink((tx_w, ty_w), whammy_now["eff_pc"], font=fonts["fb_dot_tgt"], fill=(orb_t[0], orb_t[1], orb_t[2], int(255 * wvis)), halign="center", valign="mid")
        if eff_lang == "zh":
            w_badge = f"空弦下·{whammy_now['eff_int']}" if whammy_now["below_nut"] else (f"空弦·{whammy_now['eff_int']}" if whammy_now["eff_fret_f"] < 0.5 else f"{whammy_now['eff_fret_i']}品·{whammy_now['eff_int']}")
        else:
            w_badge = f"Sub·{whammy_now['eff_int']}" if whammy_now["below_nut"] else (f"Open·{whammy_now['eff_int']}" if whammy_now["eff_fret_f"] < 0.5 else f"F{whammy_now['eff_fret_i']}·{whammy_now['eff_int']}")
        wb_p = draw.textbbox((0, 0), w_badge, font=fonts["wh_badge"])
        ww_p = max(48, (wb_p[2] - wb_p[0]) + 16)
        bdir_w = 1 if whammy_now["string"] == 1 else -1
        px_w = max(fb_x0 + ww_p / 2.0 + 4.0, min(fb_x1 - ww_p / 2.0 - 4.0, tx_w + 10.0))
        py_w = ty_w + bdir_w * 32.0
        draw.rounded_rectangle((px_w - ww_p / 2.0, py_w - 13, px_w + ww_p / 2.0, py_w + 13), radius=6 if is_l else 4, fill=(pbg[0], pbg[1], pbg[2], int(246 * wvis)), outline=(w_acc[0], w_acc[1], w_acc[2], int(245 * wvis)), width=1)
        draw.text_ink((px_w, py_w), w_badge, font=fonts["wh_badge"], fill=(w_acc[0], w_acc[1], w_acc[2], int(255 * wvis)), halign="center", valign="mid")

    if active_note is not None and active_env > 0.04 and whammy_now is not None and whammy_now["vis"] > 0.02:
        w_vis = whammy_now["vis"]
        cur_s = whammy_now["cur_semi"]
        w_acc = lerp_rgb(gold, magenta, 0.52)
        wx0, wy0, wx1, wy1 = fb_x1 - 210, fb_y0 + 10, fb_x1 - 12, fb_y0 + 186
        wh_title = "WHAMMY · 摇把" if eff_lang == "zh" else "WHAMMY BAR"
        draw.text_ink((0.5 * (wx0 + wx1), wy0 + 21), wh_title, font=fonts["wh_hdr"], fill=(w_acc[0], w_acc[1], w_acc[2], int(255 * w_vis)), halign="center", valign="mid")
        rd_txt = f"{whammy_now['start_pitch_full']}→{whammy_now['eff_pitch_full']} ({cur_s:+.1f})" if abs(cur_s) >= 0.08 else f"w/bar {whammy_now['start_pitch_full']} (0.0)"
        draw.text_ink((0.5 * (wx0 + wx1), wy1 - 36), rd_txt, font=fonts["wh_val"], fill=(white[0], white[1], white[2], int(240 * w_vis)), halign="center", valign="mid")

    orb_centers_all = [
        (id(an), fret_to_x(an["fret"]), string_to_y(an["string"]) + float(active_meta.get(id(an), {}).get("disp_y", 0.0)))
        for an, aenv in active_list
        if aenv > 0.04
    ]
    for an, aenv in active_list:
        if aenv <= 0.04:
            continue
        m_a = active_meta.get(id(an), {})
        ph_an = m_a.get("ph_note", ph)
        disp_a = float(m_a.get("disp_y", 0.0))
        b_tgt_a = m_a.get("bend_tgt")
        ax_l = fret_to_x(an["fret"])
        ay_l = string_to_y(an["string"]) + disp_a
        if fb_x0 + 16 <= ax_l <= fb_x1 - 16:
            deg_now = interval_for(
                an["pitch_name"], ph_an["b_root"], ph_an["b_mode"], use_1=use_1, chord_symbol=ph_an.get("backing"),
            )
            pitch_now = strip_octave(an["pitch_name"])
            main_lbl = deg_now if (is_l and deg_now) else pitch_now
            mf = fonts["fb_dot_main"] if (len(main_lbl) <= 2 and len(active_list) < 3) else fonts["fb_dot_tgt"]
            draw.text_ink((ax_l, ay_l), main_lbl, font=mf, fill=(orb_t[0], orb_t[1], orb_t[2], int(255 * aenv)), halign="center", valign="mid")
            a_col = _note_color(an, theme)
            if an.get("tap"):
                tx_t = max(fb_x0 + 15.0, min(fb_x1 - 15.0, ax_l + 23))
                ty_t = ay_l - 20
                draw.rounded_rectangle((tx_t - 11, ty_t - 10, tx_t + 11, ty_t + 10), radius=5, fill=(tap_color[0], tap_color[1], tap_color[2], int(245 * aenv)), outline=(255, 255, 255, int(225 * aenv)), width=1)
                draw.text_ink((tx_t, ty_t), "T", font=fonts["fb_tag"], fill=(255, 255, 255, int(255 * aenv)), halign="center", valign="mid")
            elif not is_l and b_tgt_a is None and deg_now:
                tw_b = 14 if len(deg_now) <= 2 else 18
                # Pick a collision-free badge side when multiple polyphonic orbs sit on adjacent strings
                cand_offsets = [(24.0, -19.0), (-24.0, -19.0), (24.0, 19.0), (-24.0, 19.0)]
                chosen_pos = None
                for dx_o, dy_o in cand_offsets:
                    cx_p = max(fb_x0 + tw_b + 4.0, min(fb_x1 - tw_b - 4.0, ax_l + dx_o))
                    cy_p = max(fb_y0 + 12.0, min(fb_y1 - 12.0, ay_l + dy_o))
                    if not any(
                        oid != id(an) and math.hypot(cx_p - ox_o, cy_p - oy_o) < 34.0
                        for oid, ox_o, oy_o in orb_centers_all
                    ):
                        chosen_pos = (cx_p, cy_p)
                        break
                if chosen_pos is not None:
                    tx_t, ty_t = chosen_pos
                    draw.rounded_rectangle((tx_t - tw_b, ty_t - 10, tx_t + tw_b, ty_t + 10), radius=4, fill=(pbg[0], pbg[1], pbg[2], int(240 * aenv)), outline=(a_col[0], a_col[1], a_col[2], int(220 * aenv)), width=1)
                    draw.text_ink((tx_t, ty_t), deg_now, font=fonts["fb_tag"], fill=(white[0], white[1], white[2], int(250 * aenv)), halign="center", valign="mid")

    return whammy_now
