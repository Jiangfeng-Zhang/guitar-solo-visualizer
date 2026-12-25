"""Curated visual themes: Dark Souls Moonlight & Ember (`dark_souls`) and Minimal Light (`minimal_light`)."""

from __future__ import annotations

from typing import Any

THEMES: dict[str, dict[str, Any]] = {
    "dark_souls": {
        "id": "dark_souls",
        "name": "Dark Souls — Moonlight & Ember",
        "is_light": False,
        "use_root_1": False,
        "bg_top": (11, 10, 9),
        "bg_bot": (25, 17, 13),
        "bg_bloom1": (128, 62, 28),
        "bg_bloom2": (48, 92, 108),
        "cyan": (104, 216, 232),
        "gold": (244, 188, 88),
        "magenta": (228, 88, 76),
        "tap": (196, 138, 255),
        "amber": (206, 152, 86),
        "chord_white": (224, 216, 200),
        "ivory": (208, 184, 144),
        "white": (246, 238, 222),
        "muted": (190, 178, 158),
        "dim": (136, 124, 108),
        "card_fill": (19, 16, 14, 240),
        "card_fill_soft": (24, 20, 17, 226),
        "card_outline": (172, 134, 90, 186),
        "card_radius": 5,
        "inner_border": (164, 128, 86, 92),
        "finial_color": (226, 174, 106, 220),
        "tab_bg": (18, 15, 13, 235),
        "tab_pill_bg": (26, 21, 18, 244),
        "tab_staff": (146, 128, 106, 122),
        "tab_num_ink": (246, 238, 222, 255),
        "tab_playhead": (104, 216, 232),
        "orb_txt": (12, 10, 8),
        "pill_bg": (22, 18, 15),
        "glow_scale": 0.96,
        "cam_tint": (156, 98, 56, 0.10),
        "cam_desat": 0.14,
    },
    "minimal_light": {
        "id": "minimal_light",
        "name": "Minimal Light — Editorial Cobalt",
        "is_light": True,
        "use_root_1": True,
        "bg_top": (236, 238, 242),
        "bg_bot": (243, 244, 247),
        "bg_bloom1": (218, 228, 248),
        "bg_bloom2": (236, 240, 248),
        "cyan": (24, 58, 178),
        "gold": (152, 72, 0),
        "magenta": (176, 28, 48),
        "tap": (102, 46, 192),
        "amber": (36, 70, 184),
        "chord_white": (24, 58, 178),
        "ivory": (118, 128, 146),
        "white": (18, 22, 30),
        "muted": (54, 62, 76),
        "dim": (88, 98, 116),
        "card_fill": (255, 255, 255, 255),
        "card_fill_soft": (255, 255, 255, 252),
        "card_outline": (188, 196, 212, 215),
        "card_radius": 20,
        "inner_border": (230, 234, 242, 0),
        "finial_color": (24, 58, 178, 0),
        "tab_bg": (242, 244, 247, 0),
        "tab_pill_bg": (239, 241, 245, 252),
        "tab_staff": (142, 150, 166, 192),
        "tab_num_ink": (18, 22, 30, 255),
        "tab_playhead": (30, 68, 198),
        "orb_txt": (255, 255, 255),
        "pill_bg": (255, 255, 255),
        "glow_scale": 0.0,
        "cam_tint": None,
        "cam_desat": 0.0,
    },
}


def get_theme(theme_name: str) -> dict[str, Any]:
    key = (theme_name or "dark_souls").strip().lower()
    if key not in THEMES:
        raise ValueError(f"Unknown theme '{theme_name}'. Available themes: {list(THEMES)}")
    return THEMES[key]
