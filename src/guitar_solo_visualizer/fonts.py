"""Cross-platform font discovery (no bundled font binaries) prioritizing user-installed open-source fonts (SIL OFL, Bitstream Vera / Arev / Public Domain DejaVu, Apache 2.0) with safe fallbacks."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from guitar_solo_visualizer.config import FontsConfig


@dataclass
class ResolvedFont:
    path: str | None  # None means Pillow scalable built-in default font
    index: int = 0
    source: str = "default"  # "user" | "ofl" | "system" | "default"
    supports_cjk: bool = False


_CJK_SUPPORT_CACHE: dict[tuple[str | None, int], bool] = {}
_CJK_PROBE_CHARS = ("和", "弦", "推", "乐")


def font_supports_cjk(font: object) -> bool:
    """
    Probe whether a loaded PIL font actually contains distinct CJK glyphs (rather than falling back to
    identical tofu boxes). Cached by `(font.path, font.index)` for negligible runtime cost.
    """
    fpath = getattr(font, "path", None)
    fidx = int(getattr(font, "index", 0) or 0)
    key = (fpath if isinstance(fpath, str) else None, fidx)
    cached = _CJK_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        bitmaps: list[bytes] = []
        for ch in _CJK_PROBE_CHARS:
            mask = font.getmask(ch)  # type: ignore[attr-defined]
            raw = bytes(mask)
            if not raw or max(raw) == 0:
                _CJK_SUPPORT_CACHE[key] = False
                return False
            bitmaps.append(raw)
        # If distinct CJK characters render identical masks, they are tofu/missing-glyph boxes
        supported = len(set(bitmaps)) == len(_CJK_PROBE_CHARS)
    except Exception:
        supported = False

    _CJK_SUPPORT_CACHE[key] = supported
    return supported


@dataclass
class ResolvedFontSet:
    cjk_bold: ResolvedFont
    cjk_regular: ResolvedFont
    latin_bold: ResolvedFont
    latin_regular: ResolvedFont
    serif_bold: ResolvedFont
    mono_bold: ResolvedFont
    companion_latin_bold: ResolvedFont
    companion_latin_regular: ResolvedFont

    def resolved_paths(self) -> list[str]:
        """Return all unique resolved filesystem font paths currently selected for rendering."""
        seen: set[str] = set()
        out: list[str] = []
        for rf in (
            self.cjk_bold,
            self.cjk_regular,
            self.latin_bold,
            self.latin_regular,
            self.serif_bold,
            self.mono_bold,
            self.companion_latin_bold,
            self.companion_latin_regular,
        ):
            if rf.path and rf.path not in seen:
                seen.add(rf.path)
                out.append(rf.path)
        return out


# Candidate search directories for open-source SIL OFL / Apache fonts across macOS, Linux, and Windows
def _ofl_search_dirs(*, allow_system: bool = True) -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("GSV_FONT_DIR")
    if env_dir:
        for p in env_dir.split(os.pathsep):
            if p.strip():
                dirs.append(Path(p.strip()).expanduser())

    if not allow_system:
        return [d for d in dirs if d.is_dir()]

    home = Path.home()
    dirs.extend([
        home / "Library" / "Fonts",
        Path("/Library/Fonts"),
        Path("/opt/homebrew/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/usr/share/fonts"),
        home / ".local" / "share" / "fonts",
        home / ".fonts",
        Path("C:/Windows/Fonts"),
    ])
    return [d for d in dirs if d.is_dir()]


# Filename stems / exact names for SIL OFL & open-source fonts (cross-platform)
OFL_CANDIDATES: dict[str, list[tuple[str, int]]] = {
    "cjk_bold": [
        ("NotoSerifCJKsc-Bold.otf", 0),
        ("NotoSerifCJK-Bold.ttc", 2),
        ("NotoSansCJKsc-Bold.otf", 0),
        ("NotoSansCJK-Bold.ttc", 2),
        ("SourceHanSerifSC-Bold.otf", 0),
        ("SourceHanSansSC-Bold.otf", 0),
        ("NotoSansSC-Bold.ttf", 0),
        ("NotoSerifSC-Bold.ttf", 0),
        ("wqy-zenhei.ttc", 0),
        ("wqy-microhei.ttc", 0),
    ],
    "cjk_regular": [
        ("NotoSerifCJKsc-Regular.otf", 0),
        ("NotoSerifCJK-Regular.ttc", 2),
        ("NotoSansCJKsc-Regular.otf", 0),
        ("NotoSansCJK-Regular.ttc", 2),
        ("SourceHanSerifSC-Regular.otf", 0),
        ("SourceHanSansSC-Regular.otf", 0),
        ("NotoSansSC-Regular.ttf", 0),
        ("NotoSerifSC-Regular.ttf", 0),
        ("wqy-zenhei.ttc", 0),
        ("wqy-microhei.ttc", 0),
    ],
    "latin_bold": [
        ("Inter-Bold.ttf", 0),
        ("Inter-SemiBold.ttf", 0),
        ("NotoSans-Bold.ttf", 0),
        ("LiberationSans-Bold.ttf", 0),
        ("DejaVuSans-Bold.ttf", 0),
        ("Roboto-Bold.ttf", 0),
        ("FreeSansBold.ttf", 0),
    ],
    "latin_regular": [
        ("Inter-Regular.ttf", 0),
        ("Inter-Medium.ttf", 0),
        ("NotoSans-Regular.ttf", 0),
        ("LiberationSans-Regular.ttf", 0),
        ("DejaVuSans.ttf", 0),
        ("Roboto-Regular.ttf", 0),
        ("FreeSans.ttf", 0),
    ],
    "serif_bold": [
        ("EBGaramond-Bold.ttf", 0),
        ("NotoSerif-Bold.ttf", 0),
        ("LiberationSerif-Bold.ttf", 0),
        ("DejaVuSerif-Bold.ttf", 0),
        ("FreeSerifBold.ttf", 0),
    ],
    "mono_bold": [
        ("JetBrainsMono-Bold.ttf", 0),
        ("FiraCode-Bold.ttf", 0),
        ("LiberationMono-Bold.ttf", 0),
        ("DejaVuSansMono-Bold.ttf", 0),
        ("FreeMonoBold.ttf", 0),
    ],
}

# Verified OS system font fallbacks (zero non-existent paths; note macOS Optima is at /System/Library/Fonts/Optima.ttc!)
MACOS_SYSTEM_CANDIDATES: dict[str, list[tuple[str, int]]] = {
    "cjk_bold": [
        ("/System/Library/Fonts/Supplemental/Songti.ttc", 1),
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),
        ("/System/Library/Fonts/STHeiti Medium.ttc", 0),
        ("/Library/Fonts/Arial Unicode.ttf", 0),
    ],
    "cjk_regular": [
        ("/System/Library/Fonts/Supplemental/Songti.ttc", 6),
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
        ("/System/Library/Fonts/STHeiti Light.ttc", 0),
        ("/Library/Fonts/Arial Unicode.ttf", 0),
    ],
    "cjk_sans_bold": [
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),
        ("/System/Library/Fonts/Supplemental/Songti.ttc", 1),
        ("/Library/Fonts/Arial Unicode.ttf", 0),
    ],
    "cjk_sans_regular": [
        ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
        ("/System/Library/Fonts/Supplemental/Songti.ttc", 6),
        ("/Library/Fonts/Arial Unicode.ttf", 0),
    ],
    "latin_bold": [
        ("/System/Library/Fonts/Optima.ttc", 1),
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 1),
    ],
    "latin_regular": [
        ("/System/Library/Fonts/Optima.ttc", 0),
        ("/System/Library/Fonts/Avenir Next.ttc", 5),
        ("/System/Library/Fonts/Helvetica.ttc", 0),
    ],
    "latin_sans_bold": [
        ("/System/Library/Fonts/Avenir Next.ttc", 0),
        ("/System/Library/Fonts/Helvetica.ttc", 1),
        ("/System/Library/Fonts/Optima.ttc", 1),
    ],
    "latin_sans_regular": [
        ("/System/Library/Fonts/Avenir Next.ttc", 5),
        ("/System/Library/Fonts/Helvetica.ttc", 0),
        ("/System/Library/Fonts/Optima.ttc", 0),
    ],
    "serif_bold": [
        ("/System/Library/Fonts/Supplemental/Baskerville.ttc", 1),
        ("/System/Library/Fonts/Palatino.ttc", 1),
        ("/System/Library/Fonts/NewYork.ttf", 0),
    ],
    "mono_bold": [
        ("/System/Library/Fonts/Menlo.ttc", 1),
        ("/System/Library/Fonts/Courier.ttc", 1),
        ("/System/Library/Fonts/Monaco.ttf", 0),
    ],
}

WINDOWS_SYSTEM_CANDIDATES: dict[str, list[tuple[str, int]]] = {
    "cjk_bold": [("C:/Windows/Fonts/msyhbd.ttc", 0), ("C:/Windows/Fonts/simsun.ttc", 0)],
    "cjk_regular": [("C:/Windows/Fonts/msyh.ttc", 0), ("C:/Windows/Fonts/simsun.ttc", 0)],
    "latin_bold": [("C:/Windows/Fonts/segoeuib.ttf", 0), ("C:/Windows/Fonts/arialbd.ttf", 0)],
    "latin_regular": [("C:/Windows/Fonts/segoeui.ttf", 0), ("C:/Windows/Fonts/arial.ttf", 0)],
    "serif_bold": [("C:/Windows/Fonts/georgiab.ttf", 0), ("C:/Windows/Fonts/timesbd.ttf", 0)],
    "mono_bold": [("C:/Windows/Fonts/consolab.ttf", 0), ("C:/Windows/Fonts/courbd.ttf", 0)],
}


def _can_load_font(path: str, index: int = 0) -> bool:
    if not path or not os.path.isfile(path):
        return False
    try:
        ImageFont.truetype(path, 16, index=index)
        return True
    except Exception:
        return False


def _iter_files_bounded(root: Path, max_depth: int = 4):
    """Yield files under `root` up to `max_depth` directory levels deep (depth 0 = direct children of `root`)."""
    root_str = str(root)
    for cur_dir, dirnames, filenames in os.walk(root_str, topdown=True):
        rel = os.path.relpath(cur_dir, root_str)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth >= max_depth:
            dirnames[:] = []
        for fn in filenames:
            yield Path(cur_dir) / fn


def _search_ofl_file(
    candidates: list[tuple[str, int]],
    search_dirs: list[Path],
    *,
    max_depth: int = 4,
) -> ResolvedFont | None:
    # Build lowercase filename index once per call (bounded walk up to max_depth=4)
    wanted = {name.lower(): (name, idx) for name, idx in candidates}
    found: dict[str, tuple[str, int]] = {}
    for root in search_dirs:
        try:
            for p in _iter_files_bounded(root, max_depth=max_depth):
                low = p.name.lower()
                if low in wanted and low not in found:
                    found[low] = (str(p), wanted[low][1])
        except OSError:
            continue
    for name, idx in candidates:
        hit = found.get(name.lower())
        if hit and _can_load_font(hit[0], hit[1]):
            return ResolvedFont(path=hit[0], index=hit[1], source="ofl")
    return None


def _fc_match_fallback(pattern: str) -> ResolvedFont | None:
    if shutil.which("fc-match") is None:
        return None
    try:
        out = subprocess.check_output(
            ["fc-match", "-f", "%{file}\n", pattern],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        ).decode("utf-8", errors="ignore").strip()
        if out and _can_load_font(out, 0):
            return ResolvedFont(path=out, index=0, source="system")
    except Exception:
        pass
    return None


def _resolve_role(
    role: str,
    user_override: str | None,
    search_dirs: list[Path],
    *,
    is_light: bool,
    allow_system: bool,
) -> ResolvedFont:
    if user_override and _can_load_font(user_override, 0):
        return ResolvedFont(path=user_override, index=0, source="user")

    # 1) SIL OFL / open-source fonts first
    ofl_hit = _search_ofl_file(OFL_CANDIDATES.get(role, []), search_dirs)
    if ofl_hit is not None:
        return ofl_hit

    # 2) Platform system fonts (can be disabled via GSV_DISABLE_SYSTEM_FONTS=1)
    if allow_system:
        sys_name = platform.system()
        if sys_name == "Darwin":
            mac_key = role
            if is_light and role in ("cjk_bold", "cjk_regular", "latin_bold", "latin_regular"):
                mac_key = role.replace("_", "_sans_", 1)
            for p, idx in MACOS_SYSTEM_CANDIDATES.get(mac_key, MACOS_SYSTEM_CANDIDATES.get(role, [])):
                if _can_load_font(p, idx):
                    return ResolvedFont(path=p, index=idx, source="system")
        elif sys_name == "Windows":
            for p, idx in WINDOWS_SYSTEM_CANDIDATES.get(role, []):
                if _can_load_font(p, idx):
                    return ResolvedFont(path=p, index=idx, source="system")
        else:
            fc_map = {
                "cjk_bold": "Noto Sans CJK SC:bold",
                "cjk_regular": "Noto Sans CJK SC:regular",
                "latin_bold": "DejaVu Sans:bold",
                "latin_regular": "DejaVu Sans:regular",
                "serif_bold": "DejaVu Serif:bold",
                "mono_bold": "DejaVu Sans Mono:bold",
            }
            fc_hit = _fc_match_fallback(fc_map.get(role, "sans-serif"))
            if fc_hit is not None:
                return fc_hit

    # 3) Ultimate zero-crash fallback: Pillow built-in scalable default font
    return ResolvedFont(path=None, index=0, source="default")


def resolve_font_set(
    fonts_cfg: FontsConfig | None = None,
    *,
    is_light: bool = False,
    allow_system: bool | None = None,
) -> ResolvedFontSet:
    """Resolve all typography slots cleanly across macOS, Linux, and Windows."""
    cfg = fonts_cfg or FontsConfig()
    if allow_system is None:
        allow_system = os.environ.get("GSV_DISABLE_SYSTEM_FONTS", "0").strip() not in ("1", "true", "yes")

    search_dirs = _ofl_search_dirs(allow_system=allow_system)

    latin_b = _resolve_role("latin_bold", cfg.latin_bold, search_dirs, is_light=is_light, allow_system=allow_system)
    latin_r = _resolve_role("latin_regular", cfg.latin_regular, search_dirs, is_light=is_light, allow_system=allow_system)
    serif_b = _resolve_role("serif_bold", cfg.serif_bold, search_dirs, is_light=is_light, allow_system=allow_system)
    mono_b = _resolve_role("mono_bold", cfg.mono_bold, search_dirs, is_light=is_light, allow_system=allow_system)

    cjk_b = _resolve_role("cjk_bold", cfg.cjk_bold, search_dirs, is_light=is_light, allow_system=allow_system)
    cjk_r = _resolve_role("cjk_regular", cfg.cjk_regular, search_dirs, is_light=is_light, allow_system=allow_system)

    # If no CJK font is available, safely fall back to latin font rather than crashing
    if cjk_b.path is None and latin_b.path is not None:
        cjk_b = latin_b
    if cjk_r.path is None and latin_r.path is not None:
        cjk_r = latin_r

    # Probe real CJK glyph coverage on resolved CJK fonts
    for rf in (cjk_b, cjk_r, latin_b, latin_r, serif_b, mono_b):
        rf.supports_cjk = font_supports_cjk(_open_font(rf, 20))

    return ResolvedFontSet(
        cjk_bold=cjk_b,
        cjk_regular=cjk_r,
        latin_bold=latin_b,
        latin_regular=latin_r,
        serif_bold=serif_b,
        mono_bold=mono_b,
        companion_latin_bold=latin_b,
        companion_latin_regular=latin_r,
    )


def _open_font(rf: ResolvedFont, size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    sz = max(8, int(round(size_px)))
    if rf.path is not None:
        try:
            return ImageFont.truetype(rf.path, sz, index=rf.index)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


def load_font_bundle(
    scale: float,
    *,
    is_light: bool = False,
    fonts_cfg: FontsConfig | None = None,
    allow_system: bool | None = None,
) -> dict[str, object]:
    """Load all named UI fonts scaled cleanly to the active output resolution."""
    fset = resolve_font_set(fonts_cfg, is_light=is_light, allow_system=allow_system)

    def ft(rf: ResolvedFont, sz_log: float):
        return _open_font(rf, max(8, int(round(sz_log * scale))))

    hero_primary = fset.serif_bold if not is_light else fset.latin_bold

    bundle: dict[str, object] = {
        "__font_set__": fset,
        "meta_lbl": ft(fset.cjk_bold if is_light else fset.cjk_regular, 22 if is_light else 21),
        "meta_val": ft(fset.cjk_bold, 22),
        "tab_clef": ft(fset.serif_bold, 27),
        "tab_ts": ft(fset.serif_bold, 44),
        "card_lbl": ft(fset.cjk_bold if is_light else fset.cjk_regular, 24),
        "card_chord_lg": ft(fset.serif_bold, 76),
        "card_chord_md": ft(fset.serif_bold, 62),
        "card_chord_sm": ft(fset.serif_bold, 52),
        "card_chord_cjk_lg": ft(fset.cjk_bold, 64),
        "card_chord_cjk_md": ft(fset.cjk_bold, 54),
        "card_chord_cjk_sm": ft(fset.cjk_bold, 44),
        "card_hero_lg": ft(hero_primary, 72 if not is_light else 66),
        "card_hero_sm": ft(hero_primary, 52 if not is_light else 48),
        "card_sub": ft(fset.cjk_bold if is_light else fset.cjk_regular, 21 if is_light else 20),
        "live_pill": ft(fset.cjk_bold, 21),
        "tip_chip": ft(fset.cjk_bold, 21),
        "tip_text": ft(fset.cjk_bold, 24),
        "fb_str": ft(fset.mono_bold, 20 if is_light else 19),
        "fb_fret": ft(fset.latin_bold, 25 if is_light else 24),
        "fb_dot_main": ft(fset.latin_bold, 27),
        "fb_dot_tgt": ft(fset.latin_bold, 23),
        "fb_guide": ft(fset.cjk_bold, 20 if is_light else 19),
        "fb_ct": ft(fset.latin_bold if is_light else fset.latin_regular, 20 if is_light else 19),
        "fb_tag": ft(fset.cjk_bold, 18 if is_light else 17),
        "wh_badge": ft(fset.cjk_bold, 17),
        "wh_hdr": ft(fset.cjk_bold, 18),
        "wh_val": ft(fset.mono_bold, 16),
        "footer": ft(fset.cjk_regular, 19),
        # 2x supersampled TAB fonts (4K-AA crispness)
        "tab_num_2x": ft(fset.mono_bold, 42 if is_light else 40),
        "tab_num_dense_2x": ft(fset.mono_bold, 33 if is_light else 31),
        "tab_num_act_2x": ft(fset.mono_bold, 48),
        "tab_num_act_dense_2x": ft(fset.mono_bold, 36),
        "tab_art_2x": ft(fset.latin_bold, 32 if is_light else 30),
        "tab_bend_2x": ft(fset.latin_bold, 30 if is_light else 28),
        "tab_mini_2x": ft(fset.mono_bold, 29 if is_light else 28),
        "tab_tup_2x": ft(fset.latin_bold, 27 if is_light else 26),
    }
    return bundle
