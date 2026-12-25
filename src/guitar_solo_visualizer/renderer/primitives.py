"""Core rendering primitives: ScaledDraw, optical CJK+Latin ink alignment, 3D camera, cards, glow, and embers."""

from __future__ import annotations

import math
import re
import warnings
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from guitar_solo_visualizer.config import LogoItem
from guitar_solo_visualizer.fonts import ResolvedFontSet, font_supports_cjk

# Logical layout canvas (9:16 vertical, 90% short-video safe zone: main UI sits in y=120..1592 out of 1920)
LOGICAL_W, LOGICAL_H = 1080, 1920
MX_L = 42
MX_R = 1038
CW = MX_R - MX_L  # 996px

TAB_Y0, TAB_Y1 = 120, 412
CARD_Y0, CARD_Y1 = 426, 622
CAM_X0, CAM_Y0, CAM_X1, CAM_Y1 = MX_L, 640, MX_R, 1166
CAM_W, CAM_H = CAM_X1 - CAM_X0, CAM_Y1 - CAM_Y0
FB_Y0, FB_Y1 = 1188, 1592

INTRO_END = 1.98


def px_scale(v: float, scale: float) -> int:
    return int(round(v * scale))


def win_u(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return max(0.0, min(1.0, (t - t0) / (t1 - t0)))


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 <= e0:
        return 1.0 if x >= e1 else 0.0
    u = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return u * u * (3.0 - 2.0 * u)


def ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def ease_out_quint(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 5


def ease_out_back_soft(u: float) -> float:
    """Tactile spring pop with gentle ~6% overshoot."""
    u = max(0.0, min(1.0, u))
    c1 = 1.15
    c3 = c1 + 1.0
    return 1.0 + c3 * ((u - 1.0) ** 3) + c1 * ((u - 1.0) ** 2)


def lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], u: float) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, u))
    return (
        int(c0[0] * (1.0 - u) + c1[0] * u),
        int(c0[1] * (1.0 - u) + c1[1] * u),
        int(c0[2] * (1.0 - u) + c1[2] * u),
    )


def get_by_time(items: list[dict[str, Any]], t: float) -> tuple[int, dict[str, Any]]:
    """Find the active item at timestamp `t`, snapping rational boundaries with 1e-6 tolerance and micro-gaps to the preceding item."""
    if not items:
        raise ValueError("items must not be empty")
    eps = 1e-6
    if t < items[0]["t0"] - eps:
        return 0, items[0]
    last_started = 0
    for i, it in enumerate(items):
        if it["t0"] - eps <= t < it["t1"] - eps:
            return i, it
        if t >= it["t0"] - eps:
            last_started = i
    if t >= items[-1]["t1"] - eps:
        return len(items) - 1, items[-1]
    return last_started, items[last_started]


def solve_perspective_coeffs(
    src_pts: list[tuple[float, float]],
    dst_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    """Solve 8-parameter inverse perspective transform (dst -> src) for PIL.Image.transform."""
    m_rows = []
    b_vals = []
    for (sx, sy), (dx, dy) in zip(src_pts, dst_pts):
        m_rows.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        b_vals.append(sx)
        m_rows.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        b_vals.append(sy)
    return tuple(np.linalg.solve(np.array(m_rows, dtype=np.float64), np.array(b_vals, dtype=np.float64)).tolist())


def apply_3d_camera_plane(
    plane_rgba: Image.Image,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    zoom: float,
    scale: float,
    tx_log: float = 0.0,
    ty_log: float = 0.0,
    pivot_frac: tuple[float, float] = (0.50, 0.48),
    focal_log: float = 1837.5,
) -> Image.Image:
    """True 3D virtual camera perspective projection of the UI plane."""
    if (
        abs(yaw_deg) < 0.02
        and abs(pitch_deg) < 0.02
        and abs(roll_deg) < 0.02
        and abs(zoom - 1.0) < 0.0005
        and abs(tx_log) < 0.1
        and abs(ty_log) < 0.1
    ):
        return plane_rgba

    w_out, h_out = plane_rgba.size
    focal = focal_log * scale
    px, py = w_out * pivot_frac[0], h_out * pivot_frac[1]
    ry, rx, rz = math.radians(yaw_deg), math.radians(pitch_deg), math.radians(roll_deg)

    cy, sy = math.cos(ry), math.sin(ry)
    cx, sx = math.cos(rx), math.sin(rx)
    cz, sz = math.cos(rz), math.sin(rz)

    mat_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    mat_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    mat_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = mat_z @ mat_x @ mat_y

    src_pts = [(0.0, 0.0), (float(w_out), 0.0), (float(w_out), float(h_out)), (0.0, float(h_out))]
    dst_pts = []
    tx_p, ty_p = tx_log * scale, ty_log * scale
    for x, y in src_pts:
        v = np.array([x - px, y - py, 0.0], dtype=np.float64)
        rv = rot @ v
        z_eff = max(-focal * 0.65, rv[2])
        persp = focal / (focal + z_eff)
        dx = px + (rv[0] * zoom) * persp + tx_p
        dy = py + (rv[1] * zoom) * persp + ty_p
        dst_pts.append((dx, dy))

    coeffs = solve_perspective_coeffs(src_pts, dst_pts)
    return plane_rgba.transform((w_out, h_out), Image.Transform.PERSPECTIVE, coeffs, resample=Image.Resampling.BICUBIC)


def compute_floating_3d_pose(t: float) -> tuple[float, float, float, float, float, float]:
    """
    V8 anti-dizziness whisper-subtle 3D micro-float.
    Low frequency, minimal yaw/pitch (~±0.80°/±0.50°), near-zero roll (~±0.06°)
    so scrolling TAB and fretboard dots stay effortlessly readable.
    """
    yaw_f = 0.58 * math.sin(t * 0.24 - 0.5) + 0.22 * math.sin(t * 0.13 + 1.2)
    pitch_f = 0.36 * math.cos(t * 0.19 + 0.3) + 0.14 * math.sin(t * 0.11)
    roll_f = 0.06 * math.sin(t * 0.16 + 1.8)
    zoom_f = 0.993 + 0.002 * math.sin(t * 0.18 + 0.7)
    tx_f = 0.8 * math.sin(t * 0.17 + 0.4)
    ty_f = 1.2 * math.sin(t * 0.21)
    return yaw_f, pitch_f, roll_f, zoom_f, tx_f, ty_f


def blit_layer(dst_rgba: Image.Image, src_rgba: Image.Image, alpha: float, scale: float, dy_log: float = 0.0) -> None:
    if alpha <= 0.002:
        return
    src = src_rgba
    if alpha < 0.998:
        a = src.getchannel("A").point(lambda p: int(p * alpha))
        src = src.copy()
        src.putalpha(a)
    w_out, h_out = dst_rgba.size
    dy_px = int(round(dy_log * scale))
    if dy_px == 0:
        dst_rgba.alpha_composite(src)
    elif dy_px > 0:
        if dy_px < h_out:
            dst_rgba.alpha_composite(src.crop((0, 0, w_out, h_out - dy_px)), (0, dy_px))
    else:
        off = -dy_px
        if off < h_out:
            dst_rgba.alpha_composite(src.crop((0, off, w_out, h_out)), (0, 0))


def blit_masked_rise(
    dst_rgba: Image.Image,
    src_rgba: Image.Image,
    box_log: tuple[float, float, float, float],
    progress: float,
    scale: float,
    rise_log: float = 28.0,
) -> None:
    """Editorial mask-clip reveal inside a fixed bounding slot."""
    if progress <= 0.002:
        return
    w_out, h_out = dst_rgba.size
    x0, y0, x1, y1 = box_log
    px0 = max(0, px_scale(x0, scale))
    py0 = max(0, px_scale(y0, scale))
    px1 = min(w_out, px_scale(x1, scale))
    py1 = min(h_out, px_scale(y1, scale))
    dy_px = int(round(rise_log * (1.0 - progress) * scale))
    crop = src_rgba.crop((px0, py0, px1, py1))
    if progress < 0.995:
        a_scale = min(1.0, progress * 1.35)
        a = crop.getchannel("A").point(lambda p: int(p * a_scale))
        crop = crop.copy()
        crop.putalpha(a)
    if dy_px > 0:
        vis_h = max(0, (py1 - py0) - dy_px)
        if vis_h > 0:
            dst_rgba.alpha_composite(crop.crop((0, 0, px1 - px0, vis_h)), (px0, py0 + dy_px))
    else:
        dst_rgba.alpha_composite(crop, (px0, py0))


# =============================================================================
# OPTICAL INK-BOX MIXED CJK + LATIN TEXT ENGINE
# =============================================================================
_MIXED_COMPANION_CACHE: dict[tuple[str, int, int, str, int], Any] = {}
_RESIZED_FONT_CACHE: dict[tuple[str, int, int], Any] = {}
_WARNED_CJK_FALLBACK = False
_MIXED_RE = re.compile(r"([A-Za-z0-9#/+&:]+(?:[ \.\-'][A-Za-z0-9#/+&:]+)*[\.\!\?,;:]?)")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _get_mixed_companion(font: Any, font_set: ResolvedFontSet | None):
    """
    When rendering mixed CJK + Latin/digits with a CJK serif/sans font, pair Latin runs with a
    matched Latin companion font and align their optical ink bounding-box centers so mixed strings
    never suffer baseline drift or cramped CJK-embedded Latin glyphs.
    """
    if font_set is None:
        return None
    path = getattr(font, "path", "")
    if not isinstance(path, str) or not path:
        return None
    # Trigger companion pairing when the base font is a CJK font distinct from the Latin companion
    is_cjk_font = any(
        tok in path.lower()
        for tok in (
            "songti",
            "hiragino",
            "stheiti",
            "serifcjk",
            "sanscjk",
            "sourcehan",
            "notosanssc",
            "notoserifsc",
            "simsun",
            "msyh",
            "wqy",
        )
    )
    if not is_cjk_font:
        return None

    idx = getattr(font, "index", 0)
    sz = getattr(font, "size", 24)
    is_bold_slot = (path == font_set.cjk_bold.path and idx == font_set.cjk_bold.index)
    comp_rf = font_set.companion_latin_bold if is_bold_slot else font_set.companion_latin_regular
    if comp_rf.path is None or comp_rf.path == path:
        return None

    key = (path, idx, sz, comp_rf.path, comp_rf.index)
    cached = _MIXED_COMPANION_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        en_sz = max(8, int(round(sz * 1.08)))
        en_font = ImageFont.truetype(comp_rf.path, en_sz, index=comp_rf.index)
        d = ImageDraw.Draw(Image.new("L", (4, 4), 0))
        cb = d.textbbox((0, 0), "标准品弦", font=font)
        eb = d.textbbox((0, 0), "AbE15HPT", font=en_font)
        c_top, c_bot = cb[1], cb[3]
        c_h = max(1, c_bot - c_top)
        e_top, e_bot = eb[1], eb[3]
        en_dy = (0.5 * (c_top + c_bot) + 0.035 * c_h) - 0.5 * (e_top + e_bot)
        res = (en_font, en_dy, c_top, c_bot, e_top + en_dy, e_bot + en_dy)
        _MIXED_COMPANION_CACHE[key] = res
        return res
    except Exception:
        return None


class ScaledDraw:
    """Resolution-independent wrapper over PIL.ImageDraw with optical ink-box alignment."""

    def __init__(self, img: Image.Image, scale: float, font_set: ResolvedFontSet | None = None):
        self._d = ImageDraw.Draw(img)
        self.s = float(scale)
        self.font_set = font_set

    def _xy(self, xy):
        s = self.s
        if isinstance(xy, (list, tuple)) and len(xy) > 0:
            if isinstance(xy[0], (list, tuple)):
                return [(p[0] * s, p[1] * s) for p in xy]
            return tuple(v * s for v in xy)
        return xy

    def _w(self, width):
        if width is None or width <= 0:
            return width
        return max(1, int(round(width * self.s)))

    def line(self, xy, fill=None, width=0, joint=None):
        return self._d.line(self._xy(xy), fill=fill, width=self._w(width) if width else 0, joint=joint)

    def rectangle(self, xy, fill=None, outline=None, width=1):
        return self._d.rectangle(self._xy(xy), fill=fill, outline=outline, width=self._w(width))

    def rounded_rectangle(self, xy, radius=0, fill=None, outline=None, width=1):
        return self._d.rounded_rectangle(
            self._xy(xy), radius=radius * self.s, fill=fill, outline=outline, width=self._w(width)
        )

    def ellipse(self, xy, fill=None, outline=None, width=1):
        return self._d.ellipse(self._xy(xy), fill=fill, outline=outline, width=self._w(width))

    def polygon(self, xy, fill=None, outline=None, width=1):
        return self._d.polygon(self._xy(xy), fill=fill, outline=outline, width=self._w(width))

    def text(self, xy, text, fill=None, font=None, anchor=None, **kwargs):
        return self._d.text((xy[0] * self.s, xy[1] * self.s), text, fill=fill, font=font, anchor=anchor, **kwargs)

    def _split_mixed_runs(self, text: str, font):
        comp = _get_mixed_companion(font, self.font_set)
        if comp is None or not _MIXED_RE.search(text):
            return None
        en_font, en_dy, _, _, _, _ = comp
        parts = _MIXED_RE.split(text)
        runs = []
        x_cur = 0.0
        gap_px = max(1.0, 0.045 * getattr(font, "size", 24))
        prev_cjk = False
        prev_en = False
        for idx_p, seg in enumerate(parts):
            if not seg:
                continue
            is_en = idx_p % 2 == 1
            sf = en_font if is_en else font
            y_off = en_dy if is_en else 0.0
            if is_en and prev_cjk:
                x_cur += gap_px
            elif (not is_en) and prev_en and _CJK_RE.match(seg[0]):
                x_cur += gap_px
            adv = sf.getlength(seg)
            runs.append((seg, sf, x_cur, y_off, is_en))
            x_cur += adv
            prev_en = is_en
            prev_cjk = (not is_en) and bool(_CJK_RE.match(seg[-1]))
        return runs, x_cur

    def _mixed_ink_metrics(self, text: str, font, ignore_descenders: bool = True):
        split = self._split_mixed_runs(text, font)
        if split is None:
            return None
        runs, _ = split
        l_min, t_min, r_max, b_max = 1e9, 1e9, -1e9, -1e9
        vt_min, vb_max = 1e9, -1e9
        has_cjk = bool(_CJK_RE.search(text))
        for seg, sf, x_off, y_off, is_en in runs:
            if not seg.strip():
                continue
            bb = self._d.textbbox((x_off, y_off), seg, font=sf)
            l_min = min(l_min, bb[0])
            t_min = min(t_min, bb[1])
            r_max = max(r_max, bb[2])
            b_max = max(b_max, bb[3])
            if ignore_descenders and any(ch in seg for ch in "gjpqy/,;()"):
                ref = re.sub(r"[gjpqy/,;()]", "a", seg)
                rb = self._d.textbbox((x_off, y_off), ref, font=sf)
                vti, vbi = rb[1], rb[3]
            else:
                vti, vbi = bb[1], bb[3]
            if not has_cjk or not is_en:
                vt_min = min(vt_min, vti)
                vb_max = max(vb_max, vbi)
        if l_min > r_max:
            return None
        if vt_min > vb_max:
            vt_min, vb_max = t_min, b_max
        return l_min, t_min, r_max, b_max, vt_min, vb_max, runs

    def textbbox(self, xy, text, font=None, anchor=None, **kwargs):
        if not text:
            return (xy[0], xy[1], xy[0], xy[1])
        text = sanitize_text_for_font(text, font)
        if font is not None and anchor is None:
            m = self._mixed_ink_metrics(text, font, ignore_descenders=False)
            if m is not None:
                l_v, t_v, r_v, b_v, _, _, _ = m
                inv = 1.0 / self.s
                return (xy[0] + l_v * inv, xy[1] + t_v * inv, xy[0] + r_v * inv, xy[1] + b_v * inv)
        b = self._d.textbbox((xy[0] * self.s, xy[1] * self.s), text, font=font, anchor=anchor, **kwargs)
        inv = 1.0 / self.s
        return (b[0] * inv, b[1] * inv, b[2] * inv, b[3] * inv)

    def ink_metrics(self, text: str, font, ignore_descenders: bool = True):
        text = sanitize_text_for_font(text, font)
        m = self._mixed_ink_metrics(text, font, ignore_descenders=ignore_descenders)
        if m is not None:
            return m[0], m[1], m[2], m[3], m[4], m[5]
        l_v, t_v, r_v, b_v = self._d.textbbox((0, 0), text, font=font)
        if ignore_descenders and any(ch in text for ch in "gjpqy/,;()"):
            ref = re.sub(r"[gjpqy/,;()]", "a", text)
            _, vt, _, vb = self._d.textbbox((0, 0), ref, font=font)
        else:
            vt, vb = t_v, b_v
        return l_v, t_v, r_v, b_v, vt, vb

    def text_ink(
        self,
        xy: tuple[float, float],
        text: str,
        font,
        fill=None,
        halign: str = "left",
        valign: str = "mid",
        ignore_descenders: bool = True,
    ):
        if not text:
            return (xy[0], xy[1], xy[0], xy[1])
        text = sanitize_text_for_font(text, font)
        if not text:
            return (xy[0], xy[1], xy[0], xy[1])
        m = self._mixed_ink_metrics(text, font, ignore_descenders=ignore_descenders)
        tx, ty = xy[0] * self.s, xy[1] * self.s
        if m is not None:
            l_v, t_v, r_v, b_v, vt, vb, runs = m
            dx = (tx - 0.5 * (l_v + r_v)) if halign == "center" else ((tx - r_v) if halign == "right" else (tx - l_v))
            dy = (ty - vt) if valign == "top" else ((ty - vb) if valign == "bot" else (ty - 0.5 * (vt + vb)))
            for seg, sf, x_off, y_off, _ in runs:
                if seg:
                    self._d.text((dx + x_off, dy + y_off), seg, fill=fill, font=sf)
            inv = 1.0 / self.s
            return ((dx + l_v) * inv, (dy + vt) * inv, (dx + r_v) * inv, (dy + vb) * inv)

        l_v, t_v, r_v, b_v, vt, vb = self.ink_metrics(text, font, ignore_descenders=ignore_descenders)
        dx = (tx - 0.5 * (l_v + r_v)) if halign == "center" else ((tx - r_v) if halign == "right" else (tx - l_v))
        dy = (ty - vt) if valign == "top" else ((ty - vb) if valign == "bot" else (ty - 0.5 * (vt + vb)))
        self._d.text((dx, dy), text, fill=fill, font=font)
        inv = 1.0 / self.s
        return ((dx + l_v) * inv, (dy + vt) * inv, (dx + r_v) * inv, (dy + vb) * inv)


def _clone_font_with_size(font: Any, new_size_px: int):
    sz = max(8, int(round(new_size_px)))
    path = getattr(font, "path", None)
    idx = int(getattr(font, "index", 0) or 0)
    if isinstance(path, str) and path:
        key = (path, idx, sz)
        cached = _RESIZED_FONT_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            loaded = ImageFont.truetype(path, sz, index=idx)
            _RESIZED_FONT_CACHE[key] = loaded
            return loaded
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return font


def fit_text_to_width(
    draw: ScaledDraw,
    text: str,
    font: Any,
    max_width_log: float,
    *,
    min_scale: float = 0.72,
) -> tuple[str, Any]:
    """
    Guarantee text stays strictly within `max_width_log` logical pixels:
    1. If it already fits, return `(text, font)` unchanged.
    2. Otherwise shrink font size proportionally down to `min_scale`.
    3. If still wider than `max_width_log`, trim with an ellipsis until strictly within bounds.
    """
    if not text or max_width_log <= 8.0:
        return text, font

    def _w_log(s: str, f: Any) -> float:
        bb = draw.textbbox((0, 0), s, font=f)
        return max(0.0, float(bb[2] - bb[0]))

    w0 = _w_log(text, font)
    if w0 <= max_width_log:
        return text, font

    orig_sz = float(getattr(font, "size", 24) or 24)
    ratio = max(min_scale, min(0.98, (max_width_log / max(1e-3, w0)) * 0.97))
    shrunk = _clone_font_with_size(font, max(8, int(round(orig_sz * ratio))))
    w1 = _w_log(text, shrunk)
    if w1 <= max_width_log:
        return text, shrunk

    # Try minimum allowed font size before truncating
    if ratio > min_scale + 0.01:
        shrunk = _clone_font_with_size(font, max(8, int(round(orig_sz * min_scale))))
        if _w_log(text, shrunk) <= max_width_log:
            return text, shrunk

    fpath = getattr(shrunk, "path", None)
    ell = "…" if (isinstance(fpath, str) and fpath) else "..."
    lo, hi = 1, len(text)
    best = ell
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[:mid].rstrip() + ell
        if _w_log(cand, shrunk) <= max_width_log:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    return best, shrunk


def fit_text_lines_to_width(
    draw: ScaledDraw,
    text: str,
    font: Any,
    max_width_log: float,
    *,
    max_lines: int = 2,
    min_scale: float = 0.70,
) -> tuple[list[str], Any]:
    """
    Fit `text` cleanly inside `max_width_log` without truncating legal <=24-char subtitles:
    1. If it fits on 1 line (at original size or down to `0.78 * orig_sz`), return `([text], font)`.
    2. Otherwise (when `max_lines >= 2`), wrap gracefully into 2 balanced lines at a readable scale
       (`0.82 -> 0.76 -> min_scale`) preferring natural delimiters (` · `, ` / `, spaces, CJK punctuation)
       before falling back to balanced character wrap. Only truncates line 2 if text exceeds 2 full lines.
    """
    text = (text or "").strip()
    if not text or max_width_log <= 8.0:
        return ([text] if text else []), font

    def _w_log(s: str, f: Any) -> float:
        bb = draw.textbbox((0, 0), s, font=f)
        return max(0.0, float(bb[2] - bb[0]))

    if _w_log(text, font) <= max_width_log:
        return [text], font

    orig_sz = float(getattr(font, "size", 21) or 21)
    # Try mild single-line shrink first so short subtitles stay cleanly on 1 line
    single_min = max(min_scale, 0.78)
    w0 = _w_log(text, font)
    ratio = max(single_min, min(0.98, (max_width_log / max(1e-3, w0)) * 0.97))
    f_try = _clone_font_with_size(font, max(8, int(round(orig_sz * ratio))))
    if _w_log(text, f_try) <= max_width_log:
        return [text], f_try

    if max_lines < 2:
        t_fit, f_fit = fit_text_to_width(draw, text, font, max_width_log, min_scale=min_scale)
        return [t_fit], f_fit

    def _best_two_line_split(s: str, f: Any) -> tuple[str, str] | None:
        n = len(s)
        if n < 2:
            return None
        mid = n // 2
        # Candidate split indices: natural break points first, then balanced character positions
        delims = (" · ", " / ", "，", "、", ",", " ")
        nat_cands: list[int] = []
        for idx in range(1, n):
            if any(s.startswith(d, idx) for d in delims):
                nat_cands.append(idx)
            elif idx > 0 and s[idx - 1] in ("，", "、", ",", " "):
                nat_cands.append(idx)
        nat_cands.sort(key=lambda i: abs(i - mid))
        for idx in nat_cands:
            l1 = s[:idx].strip(" ·/,")
            l2 = s[idx:].strip(" ·/,")
            if l1 and l2 and _w_log(l1, f) <= max_width_log and _w_log(l2, f) <= max_width_log:
                return l1, l2
        # Balanced character split (handles continuous CJK strings with no spaces)
        char_cands = sorted(range(1, n), key=lambda i: abs(i - mid))
        for idx in char_cands:
            l1 = s[:idx].strip()
            l2 = s[idx:].strip()
            if l1 and l2 and _w_log(l1, f) <= max_width_log and _w_log(l2, f) <= max_width_log:
                return l1, l2
        return None

    for sc in (0.84, 0.78, min_scale):
        f_wrap = _clone_font_with_size(font, max(8, int(round(orig_sz * sc))))
        split = _best_two_line_split(text, f_wrap)
        if split is not None:
            return [split[0], split[1]], f_wrap

    # Extreme overflow (> 2 full lines): fill line 1 maximally and ellipsis-fit line 2
    f_min = _clone_font_with_size(font, max(8, int(round(orig_sz * min_scale))))
    lo, hi, cut = 1, len(text) - 1, 1
    while lo <= hi:
        m = (lo + hi) // 2
        if _w_log(text[:m].strip(), f_min) <= max_width_log:
            cut = m
            lo = m + 1
        else:
            hi = m - 1
    l1 = text[:cut].strip()
    l2_raw = text[cut:].strip()
    l2_fit, _ = fit_text_to_width(draw, l2_raw, f_min, max_width_log, min_scale=1.0)
    return [l1, l2_fit], f_min


def draw_polyline(draw: ScaledDraw, pts, fill, width: float = 2) -> None:
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=fill, width=width)


def draw_bezier_curve(draw: ScaledDraw, p0, p1, p2, fill, width: float = 2, steps: int = 20) -> None:
    pts = []
    for i in range(steps + 1):
        u = i / float(steps)
        inv = 1.0 - u
        x = inv * inv * p0[0] + 2 * inv * u * p1[0] + u * u * p2[0]
        y = inv * inv * p0[1] + 2 * inv * u * p1[1] + u * u * p2[1]
        pts.append((x, y))
    draw_polyline(draw, pts, fill=fill, width=width)


def draw_card(
    draw: ScaledDraw,
    theme: dict[str, Any],
    box: tuple[float, float, float, float],
    fill: Any = "default",
    outline: Any = "default",
    width: int = 1,
    accent: tuple[int, int, int] | None = None,
    radius: float | None = None,
) -> None:
    x0, y0, x1, y1 = box
    rad = theme["card_radius"] if radius is None else radius
    f_col = theme["card_fill"] if fill == "default" else fill
    o_col = theme["card_outline"] if outline == "default" else outline

    if theme["is_light"]:
        if f_col is not None and (len(f_col) < 4 or f_col[3] > 0):
            draw.rounded_rectangle((x0, y0 + 5, x1, y1 + 5), radius=rad, fill=(140, 152, 174, 24))
            draw.rounded_rectangle((x0, y0 + 2, x1, y1 + 2), radius=rad, fill=(120, 134, 158, 18))
        draw.rounded_rectangle(box, radius=rad, fill=f_col, outline=o_col, width=width)
    else:
        draw.rounded_rectangle(box, radius=rad, fill=f_col, outline=o_col, width=max(1, width))
        ib = theme["inner_border"]
        draw.rounded_rectangle(
            (x0 + 4, y0 + 4, x1 - 4, y1 - 4),
            radius=max(1, rad - 2),
            fill=None,
            outline=ib,
            width=1,
        )
        if f_col is not None:
            draw.line([(x0 + 8, y0 + 5), (x1 - 8, y0 + 5)], fill=(232, 198, 150, 60), width=1)
            draw.line([(x0 + 8, y1 - 5), (x1 - 8, y1 - 5)], fill=(5, 3, 2, 160), width=1)
        d_col = theme["finial_color"]
        if accent is not None:
            d_col = (accent[0], accent[1], accent[2], 210)
        dsz = 3.5
        for cx_d, cy_d in ((x0 + 4, y0 + 4), (x1 - 4, y0 + 4), (x0 + 4, y1 - 4), (x1 - 4, y1 - 4)):
            draw.polygon([(cx_d, cy_d - dsz), (cx_d + dsz, cy_d), (cx_d, cy_d + dsz), (cx_d - dsz, cy_d)], fill=d_col)
        if (x1 - x0) >= 420:
            mx_c = 0.5 * (x0 + x1)
            f_line = (d_col[0], d_col[1], d_col[2], 130)
            draw.line([(mx_c - 18, y0 + 4), (mx_c + 18, y0 + 4)], fill=f_line, width=1)
            draw.polygon([(mx_c, y0 + 1.5), (mx_c + 3.0, y0 + 4), (mx_c, y0 + 6.5), (mx_c - 3.0, y0 + 4)], fill=d_col)


def make_glow_sprite(radius: int, color: tuple[int, int, int], scale: float, power: float = 2.2, peak: float = 1.0) -> np.ndarray:
    r_px = max(2, px_scale(radius, scale))
    size = r_px * 2 + 1
    y, x = np.ogrid[-r_px : r_px + 1, -r_px : r_px + 1]
    dist = np.sqrt(x * x + y * y) / float(r_px)
    falloff = np.clip(1.0 - dist, 0.0, 1.0) ** power * peak
    sprite = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        sprite[:, :, c] = falloff * (color[c] / 255.0)
    return sprite


def add_glow(
    canvas_f32: np.ndarray,
    sprite: np.ndarray,
    cx: float,
    cy: float,
    scale: float,
    glow_scale: float,
    intensity: float = 1.0,
) -> None:
    eff = intensity * glow_scale
    if eff <= 0.005:
        return
    cx_px, cy_px = px_scale(cx, scale), px_scale(cy, scale)
    sh, sw, _ = sprite.shape
    r_y, r_x = sh // 2, sw // 2
    x0, y0 = cx_px - r_x, cy_px - r_y
    x1, y1 = x0 + sw, y0 + sh
    ch, cw, _ = canvas_f32.shape
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(cw, x1), min(ch, y1)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
    canvas_f32[dy0:dy1, dx0:dx1] += sprite[sy0:sy1, sx0:sx1] * eff


def build_background(w_out: int, h_out: int, theme: dict[str, Any]) -> np.ndarray:
    yy = np.linspace(0.0, 1.0, h_out, dtype=np.float32)[:, None]
    bg = np.zeros((h_out, w_out, 3), dtype=np.float32)
    for c in range(3):
        bg[:, :, c] = (theme["bg_top"][c] * (1.0 - yy) + theme["bg_bot"][c] * yy) / 255.0

    rng = np.random.default_rng(42)
    if theme["is_light"]:
        bg += rng.uniform(-0.002, 0.002, size=(h_out, w_out, 3)).astype(np.float32)
    else:
        bg += rng.uniform(-0.004, 0.004, size=(h_out, w_out, 3)).astype(np.float32)
        bg += rng.uniform(-0.007, 0.007, size=(h_out, w_out, 1)).astype(np.float32)
        gx, gy = np.meshgrid(np.linspace(0, 1, w_out, dtype=np.float32), np.linspace(0, 1, h_out, dtype=np.float32))
        b1 = [c / 255.0 for c in theme["bg_bloom1"]]
        b2 = [c / 255.0 for c in theme["bg_bloom2"]]
        d1 = np.exp(-((gx - 0.50) ** 2 / 0.78 + (gy - 0.88) ** 2 / 0.36)) * 0.30
        d2 = np.exp(-((gx - 0.24) ** 2 / 0.56 + (gy - 0.16) ** 2 / 0.24)) * 0.14
        for c in range(3):
            bg[:, :, c] += d1 * b1[c] + d2 * b2[c]
        edge_v = 1.0 - 0.40 * ((gx - 0.5) * 2.0) ** 2 - 0.36 * ((gy - 0.5) * 2.0) ** 2
        bg *= np.clip(edge_v[:, :, None], 0.54, 1.0)
    return np.clip(bg, 0.0, 1.0)


def build_ashen_fretboard_texture(w_log: int, h_log: int, scale: float, theme: dict[str, Any]) -> Image.Image:
    w, h = px_scale(w_log, scale), px_scale(h_log, scale)
    rng = np.random.default_rng(77)
    row_noise = rng.normal(0.0, 1.0, size=(h, 1)).astype(np.float32)
    k = np.array([0.12, 0.18, 0.22, 0.24, 0.22, 0.18, 0.12], dtype=np.float32)
    k /= k.sum()
    row_smooth = np.convolve(row_noise[:, 0], k, mode="same")[:, None]
    fine = rng.uniform(-0.8, 0.8, size=(h, w)).astype(np.float32)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vig = 1.0 - 0.14 * (xx * xx) - 0.12 * yy

    arr = np.zeros((h, w, 4), dtype=np.float32)
    ash = (np.sin(yy * 28.0 + np.sin(xx * 6.5) * 1.4) * 2.4 + row_smooth * 2.6 + fine * 1.15) * 1.25
    arr[:, :, 0] = (34.0 * vig) + ash * 1.05
    arr[:, :, 1] = (25.0 * vig) + ash * 0.95
    arr[:, :, 2] = (20.0 * vig) + ash * 0.88
    arr[:, :, 3] = 255.0
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    rad = max(2, px_scale(6, scale))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=rad, fill=255)
    img.putalpha(mask)
    d = ImageDraw.Draw(img)
    iv = theme["ivory"]
    d.line([(rad, 0), (w - rad - 1, 0)], fill=(iv[0], iv[1], iv[2], 62), width=max(1, px_scale(1, scale)))
    d.line([(rad, h - 1), (w - rad - 1, h - 1)], fill=(iv[0], iv[1], iv[2], 48), width=max(1, px_scale(1, scale)))
    return img


def draw_souls_embers(
    canvas_f32: np.ndarray,
    draw: ScaledDraw,
    theme: dict[str, Any],
    t: float,
    rms_val: float,
    glow_sprites: dict[str, np.ndarray],
    scale: float,
) -> None:
    if theme["is_light"]:
        return
    for i in range(26):
        seed = ((i + 37) * 0.6180339887) % 1.0
        speed = 24.0 + (i % 4) * 9.0
        phase = (t * speed + seed * 1920.0) % 1960.0
        ay = 1940.0 - phase
        ax = ((seed * 1080.0 + (i * 131) % 1080) % 1040.0) + 20.0 + math.sin(t * (0.65 + (i % 3) * 0.25) + i * 1.7) * 34.0
        life = max(0.0, min(1.0, phase / 280.0)) * max(0.0, min(1.0, (1940.0 - phase) / 380.0))
        if life <= 0.05:
            continue
        rx = 1.4 + (i % 3) * 0.70
        ry = 0.8 + (i % 2) * 0.50
        draw.ellipse((ax - rx, ay - ry, ax + rx, ay + ry), fill=(198, 190, 178, int(255 * 0.36 * life)))
    for i in range(20):
        seed = (i * 1.6180339) % 1.0
        speed = 50.0 + (i % 5) * 15.0
        phase = (t * speed + seed * 1920.0) % 1980.0
        ey = 1940.0 - phase
        ex = ((seed * 1080.0 + (i * 97) % 1080) % 1040.0) + 20.0 + math.sin(t * (1.2 + (i % 4) * 0.4) + i) * 26.0
        life = max(0.0, min(1.0, phase / 260.0)) * max(0.0, min(1.0, (1960.0 - phase) / 420.0))
        flicker = 0.55 + 0.45 * math.sin(t * (5.5 + (i % 7)) + i * 2.1)
        e_a = life * flicker * (0.72 + 0.28 * min(1.0, rms_val)) * 0.82
        if e_a <= 0.05:
            continue
        rad = 1.35 + (i % 3) * 0.70
        c_core = (255, 214, 138, int(min(240, 210 * e_a))) if (i % 3 == 0) else (218, 92, 42, int(min(230, 190 * e_a)))
        draw.ellipse((ex - rad, ey - rad, ex + rad, ey + rad), fill=c_core)
        if i % 4 == 0:
            add_glow(canvas_f32, glow_sprites["gold"], ex, ey, scale, theme["glow_scale"], 0.068 * e_a)


def build_watermark_mask(
    text: str,
    w_out: int,
    h_out: int,
    scale: float,
    wm_font: Any,
    step_x_log: int = 420,
    step_y_log: int = 290,
) -> np.ndarray | None:
    parts = [p.strip() for p in text.split("|") if p.strip()]
    if not parts:
        return None
    diag = int(math.hypot(w_out, h_out)) + 220
    tile = Image.new("L", (diag, diag), 0)
    td = ImageDraw.Draw(tile)
    step_x, step_y = max(60, px_scale(step_x_log, scale)), max(50, px_scale(step_y_log, scale))
    row_i = 0
    for yy in range(50, diag, step_y):
        off_x = (step_x // 2) if (row_i % 2 == 1) else 0
        col_i = 0
        for xx in range(off_x, diag, step_x):
            txt = parts[(row_i + col_i) % len(parts)]
            td.text((xx, yy), txt, fill=255, font=wm_font)
            col_i += 1
        row_i += 1
    rot = tile.rotate(24, resample=Image.Resampling.BICUBIC)
    cx, cy = rot.size[0] // 2, rot.size[1] // 2
    crop = rot.crop((cx - w_out // 2, cy - h_out // 2, cx - w_out // 2 + w_out, cy - h_out // 2 + h_out))
    return (np.asarray(crop, dtype=np.float32) / 255.0)[:, :, None]


def apply_watermark(
    rgb_out: np.ndarray,
    mask: np.ndarray | None,
    theme: dict[str, Any],
    opacity: float = 0.05,
) -> np.ndarray:
    if mask is None or opacity <= 0.001:
        return rgb_out
    op = max(0.0, min(0.35, float(opacity)))
    if theme["is_light"]:
        lum = 0.299 * rgb_out[:, :, 0:1] + 0.587 * rgb_out[:, :, 1:2] + 0.114 * rgb_out[:, :, 2:3]
        dark_w = np.clip((0.46 - lum) / 0.18, 0.0, 1.0)
        light_w = 1.0 - dark_w
        a_dark = mask * (op * 1.15) * dark_w
        a_light = mask * op * light_w
        col_on_dark = np.array([244.0 / 255.0, 246.0 / 255.0, 252.0 / 255.0], dtype=np.float32)[None, None, :]
        col_on_light = np.array([28.0 / 255.0, 42.0 / 255.0, 72.0 / 255.0], dtype=np.float32)[None, None, :]
        return np.clip(rgb_out * (1.0 - a_dark - a_light) + col_on_dark * a_dark + col_on_light * a_light, 0.0, 1.0)
    wm_a = mask * op
    col_wm = np.array([240.0 / 255.0, 232.0 / 255.0, 216.0 / 255.0], dtype=np.float32)[None, None, :]
    return np.clip(rgb_out * (1.0 - wm_a) + col_wm * wm_a, 0.0, 1.0)


def load_optional_logos(logo_items: list[LogoItem], scale: float) -> list[dict[str, Any]]:
    """Load user-configured optional bottom logos (empty list by default)."""
    loaded: list[dict[str, Any]] = []
    for item in logo_items:
        try:
            im = Image.open(item.path).convert("RGBA")
        except Exception:
            continue
        arr = np.asarray(im, dtype=np.uint8).copy()
        ys, xs = np.where(arr[:, :, 3] > 10)
        if len(xs) > 0:
            im = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
            arr = np.asarray(im, dtype=np.uint8).copy()
        if item.clean_white:
            arr[:, :, 0] = 246
            arr[:, :, 1] = 240
            arr[:, :, 2] = 228
            im = Image.fromarray(arr, mode="RGBA")
        th = max(12, px_scale(item.height, scale))
        tw = max(12, int(round(im.width * (th / float(max(1, im.height))))))
        im = im.resize((tw, th), Image.Resampling.LANCZOS)
        if item.opacity < 0.999:
            im.putalpha(im.getchannel("A").point(lambda p: int(p * item.opacity)))
        pad = px_scale(10, scale)
        out = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
        sh = Image.new("RGBA", (tw, th), (6, 4, 3, 255))
        sh.putalpha(im.getchannel("A").point(lambda p: int(p * 0.50)))
        out.alpha_composite(sh, (pad, pad + px_scale(3, scale)))
        out = out.filter(ImageFilter.GaussianBlur(radius=max(1, px_scale(3, scale))))
        out.alpha_composite(im, (pad, pad))
        loaded.append({"img": out, "align": item.align, "pad": pad})
    return loaded


def draw_optional_logos(img_rgba: Image.Image, logos: list[dict[str, Any]], scale: float, alpha: float = 1.0) -> None:
    if not logos or alpha <= 0.01:
        return
    cy_px = px_scale(1660, scale)
    for item in logos:
        im = item["img"]
        pad = item["pad"]
        if alpha < 0.995:
            im = im.copy()
            im.putalpha(im.getchannel("A").point(lambda p: int(p * alpha)))
        align = item["align"]
        if align == "right":
            x_px = px_scale(1022, scale) - im.width + pad
        elif align == "center":
            x_px = (img_rgba.width - im.width) // 2
        else:
            x_px = px_scale(52, scale) - pad
        y_px = cy_px - im.height // 2
        img_rgba.alpha_composite(im, (x_px, y_px))


_CJK_PUNCT_MAP = str.maketrans({
    "，": ", ",
    "。": ". ",
    "！": "! ",
    "？": "? ",
    "；": "; ",
    "：": ": ",
    "、": "/",
    "（": " (",
    "）": ") ",
    "【": " [",
    "】": "] ",
    "《": " ",
    "》": " ",
    "「": " ",
    "」": " ",
    "『": " ",
    "』": " ",
    "—": "-",
    "…": "...",
    "→": "->",
})


def degrade_cjk_to_ascii(text: str, fallback: str = "") -> str:
    """
    Degrade unrenderable CJK text cleanly for Latin-only font environments:
    - Preserves all ASCII chord symbols, fret numbers, pitch names, and Latin tokens
    - Translates CJK punctuation and strips unrenderable CJK ideographs (zero tofu boxes!)
    - Cleans dangling separators; returns `fallback` when no meaningful ASCII content remains.
    """
    if not text:
        return fallback
    out = text.translate(_CJK_PUNCT_MAP)
    out = _CJK_RE.sub(" ", out)
    out = "".join(ch if ord(ch) < 128 or ch in "·°½" else " " for ch in out)
    out = re.sub(r"\s*([,.;:/|·\-])\s*(?:[,.;:/|·\-]\s*)+", r" \1 ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,.;:/|·-")
    if not any(ch.isalnum() for ch in out):
        return fallback
    return out


def sanitize_text_for_font(text: str, font, *, fallback: str = "--") -> str:
    """Ensure no tofu boxes are rendered when `font` lacks CJK glyphs."""
    global _WARNED_CJK_FALLBACK
    if not text or not _CJK_RE.search(text):
        return text
    if font is not None and font_supports_cjk(font):
        return text
    if not _WARNED_CJK_FALLBACK:
        _WARNED_CJK_FALLBACK = True
        warnings.warn(
            "Rendering CJK characters with a font that lacks CJK glyphs; degrading unrenderable CJK "
            "segments to readable ASCII/English fallbacks. Install an SIL OFL CJK font (e.g. Noto Sans/Serif CJK) "
            "or configure fonts.cjk_bold/cjk_regular in config.yaml.",
            RuntimeWarning,
            stacklevel=2,
        )
    return degrade_cjk_to_ascii(text, fallback=fallback)


def resolve_active_note_phrase(
    phrases: list[dict[str, Any]],
    active_note: dict[str, Any] | None,
    t: float,
) -> dict[str, Any]:
    """
    Single shared harmonic phrase lookup for an active note across Card 3 (`cards_layer`) and the
    Fretboard (`fretboard_layer`), guaranteeing both layers ALWAYS compute identical scale/chord degrees
    even within the 10ms pre-trigger window across a chord boundary.
    """
    if active_note is None:
        return get_by_time(phrases, t)[1]
    t_eval = max(float(active_note["t0"]) + 1e-4, min(float(t), float(active_note["t1"])))
    return get_by_time(phrases, t_eval)[1]


def effective_ui_language(language: str, font_set: ResolvedFontSet | None) -> str:
    """
    Return the safe UI chrome language for the resolved font set.
    If Chinese (`zh`) is requested but resolved CJK fonts lack real CJK glyphs, emit a clear
    RuntimeWarning and automatically downgrade built-in UI chrome labels to English so headless
    Latin-only environments never draw tofu boxes on built-in headers/cards.
    """
    global _WARNED_CJK_FALLBACK
    if language == "zh" and font_set is not None:
        if not (font_set.cjk_bold.supports_cjk and font_set.cjk_regular.supports_cjk):
            if not _WARNED_CJK_FALLBACK:
                _WARNED_CJK_FALLBACK = True
                warnings.warn(
                    "Requested Chinese ('zh') UI labels, but resolved fonts lack CJK glyphs; "
                    "falling back built-in UI chrome to English ('en'). Install an SIL OFL CJK font "
                    "(e.g. Noto Sans/Serif CJK) or set fonts.cjk_bold/cjk_regular in config.yaml.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return "en"
    return language
