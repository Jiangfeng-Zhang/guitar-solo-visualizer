"""Generic open-source repository hygiene, default safety, and prompt/schema compliance tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

from guitar_solo_visualizer.analysis import extract_json_payload
from guitar_solo_visualizer.config import RenderConfig

REPO_ROOT = Path(__file__).resolve().parents[1]

# Generic machine-local absolute path patterns (zero personal or private strings; prefixes split so self-scan is clean)
LOCAL_PATH_PATTERNS = [
    re.compile("/" + "Users" + r"/[^/\s\"'`]+/"),
    re.compile("/" + "home" + r"/[^/\s\"'`]+/"),
    re.compile("/" + "Volumes" + r"/[^/\s\"'`]+/"),
    re.compile(r"[A-Za-z]:\\" + "Users" + r"\\[^\\\s\"'`]+\\"),
]

SCAN_DIRS = ["src", "configs", "examples", "prompts", "scripts", "docs", "tests"]
ROOT_DOCS = ["README.md", "README.zh-CN.md", "AGENTS.md", "CONTRIBUTING.md", "CHANGELOG.md", "pyproject.toml"]
BINARY_EXTS = {".mp4", ".png", ".gif", ".webp", ".gp", ".mxl", ".pyc"}
FORBIDDEN_FONT_EXTS = {".ttc", ".ttf", ".otf"}
MEDIA_EXTS = {".mp4", ".mov", ".wav", ".mp3", ".flac", ".gp", ".gp3", ".gp4", ".gp5", ".gpx", ".musicxml", ".mxl"}


def _find_local_paths_in_text(text: str) -> list[str]:
    hits: list[str] = []
    for pat in LOCAL_PATH_PATTERNS:
        hits.extend(pat.findall(text))
    return hits


def test_local_path_detector_catches_synthetic_paths():
    # Dynamically assemble synthetic examples so zero raw machine-local path literals exist anywhere in repo
    p_mac = "input = /" + "Users" + "/example_user/secret.mp4"
    p_vol = "disk = /" + "Volumes" + "/EXAMPLE_DRIVE/audio.wav"
    p_win = "win = C:" + "\\Users" + "\\example_user\\solo.gp"
    assert _find_local_paths_in_text(p_mac)
    assert _find_local_paths_in_text(p_vol)
    assert _find_local_paths_in_text(p_win)
    assert not _find_local_paths_in_text("video = examples/minimal_demo/demo_video.mp4")


def test_repo_contains_no_machine_local_paths():
    offenders: list[str] = []
    targets: list[Path] = [REPO_ROOT / f for f in ROOT_DOCS if (REPO_ROOT / f).is_file()]
    for rel_dir in SCAN_DIRS:
        base = REPO_ROOT / rel_dir
        if base.exists():
            targets.extend(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() not in BINARY_EXTS)

    for p in targets:
        text = p.read_text(encoding="utf-8", errors="ignore")
        hits = _find_local_paths_in_text(text)
        if hits:
            offenders.append(f"{p.relative_to(REPO_ROOT)}: {hits[:3]}")
    assert offenders == [], "Machine-local paths found:\n" + "\n".join(offenders)


def test_repo_asset_hygiene_and_safe_defaults():
    # No commercial font binaries committed anywhere in repo
    font_files = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file() and ".git" not in p.parts and p.suffix.lower() in FORBIDDEN_FONT_EXTS
    ]
    assert font_files == [], f"Font binaries must not be committed: {font_files}"

    # No media/tab files outside examples/minimal_demo/
    stray_media = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file()
        and ".git" not in p.parts
        and p.suffix.lower() in MEDIA_EXTS
        and not p.is_relative_to(REPO_ROOT / "examples" / "minimal_demo")
    ]
    assert stray_media == [], f"Stray media/tab files outside examples/minimal_demo/: {stray_media}"

    # Safe open-source defaults
    cfg = RenderConfig()
    assert cfg.watermark.enabled is False
    assert cfg.watermark.text == ""
    assert cfg.logos == []
    assert cfg.live_badge == "LIVE"

    # Synthetic demo configs must NOT mislabel procedural footage as LIVE
    import yaml

    demo_cfg = yaml.safe_load((REPO_ROOT / "examples" / "minimal_demo" / "config.yaml").read_text(encoding="utf-8"))
    example_cfg = yaml.safe_load((REPO_ROOT / "configs" / "config.example.yaml").read_text(encoding="utf-8"))
    assert demo_cfg["ui"]["live_badge"] != "LIVE"
    assert example_cfg["ui"]["live_badge"] != "LIVE"


def test_prompt_examples_and_sample_analysis_conform_to_schema_max_lengths():
    """P1-2: Assert prompts/analysis_prompt.md and analysis.sample.json strictly obey schema maxLength (24/48) & minItems."""
    schema = json.loads((REPO_ROOT / "configs" / "analysis.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["phrases"]["minItems"] == 1
    phrase_props = schema["properties"]["phrases"]["items"]["properties"]
    max_sub = int(phrase_props["played_sub"]["maxLength"])
    max_tip = int(phrase_props["tip_text"]["maxLength"])
    assert max_sub == 24
    assert max_tip == 48

    # 1) Check bundled sample JSON
    sample_data = json.loads((REPO_ROOT / "examples" / "minimal_demo" / "analysis.sample.json").read_text(encoding="utf-8"))
    for idx, ph in enumerate(sample_data["phrases"], start=1):
        assert len(ph["played_sub"]) <= max_sub, f"sample phrase #{idx} played_sub too long: {ph['played_sub']!r}"
        assert len(ph["tip_text"]) <= max_tip, f"sample phrase #{idx} tip_text too long: {ph['tip_text']!r}"

    # 2) Check few-shot JSON inside prompts/analysis_prompt.md
    prompt_txt = (REPO_ROOT / "prompts" / "analysis_prompt.md").read_text(encoding="utf-8")
    prompt_json = extract_json_payload(prompt_txt)
    assert isinstance(prompt_json, dict) and prompt_json.get("phrases")
    for idx, ph in enumerate(prompt_json["phrases"], start=1):
        assert len(ph["played_sub"]) <= max_sub, f"prompt example #{idx} played_sub too long: {ph['played_sub']!r}"
        assert len(ph["tip_text"]) <= max_tip, f"prompt example #{idx} tip_text too long: {ph['tip_text']!r}"
