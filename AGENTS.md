# AGENTS.md — 3-Step Fixed SOP for Coding Agents & Lightweight LLMs

This repository is engineered so **any coding agent or lightweight model (including DeepSeek-V3 / DeepSeek-Chat)** can produce a verified guitar solo analysis video in **3 deterministic steps** without writing custom rendering code.

---

## Rule 0: Do NOT Rewrite the Renderer

All tab parsing, timing alignment, chord-tone calculation, fretboard physics, and FFmpeg video encoding already live inside the `gsv` CLI (`src/guitar_solo_visualizer/`). Never generate ad-hoc Pillow/FFmpeg scripts for a new song.

---

## Fixed 3-Step Workflow

### Step 1 — Environment Check & Tab Summary Extraction

Run `gsv doctor` to confirm dependencies and extract a compact bar-by-bar summary of the user's tab:

```bash
gsv doctor
gsv extract-tab-summary <TAB_PATH> -o tab_summary.txt
```

- If the user wants **zero-AI mode** (no custom musical commentary), **skip Step 2** and go straight to Step 3 without `--analysis`.

### Step 2 — Generate & Validate `analysis.json` (Optional Commentary Mode)

1. Read `tab_summary.txt` and follow the exact schema in `prompts/analysis_prompt.md` (and `configs/analysis.schema.json`).
2. Save the JSON to `analysis.json`. Keep `played_sub <= 24 chars` and `tip_text <= 48 chars`.
3. Validate before rendering:

```bash
gsv validate-analysis --tab <TAB_PATH> --analysis analysis.json
```

- **Exit code `0`**: Analysis loaded cleanly (including minor auto-recovered warnings such as clamped bar numbers or auto-filled gaps) — proceed to Step 3.
- **Exit code `1`**: Invalid JSON or **full fallback** (zero valid custom phrases found) — fix `analysis.json` before rendering (note: `gsv render` still falls back gracefully rather than crashing).

### Step 3 — Fast Preview First, Then Final Render

Always inspect 2–4 preview frames first (takes ~2 seconds via single-frame FFmpeg seek), then render the full MP4:

```bash
gsv preview --video <VIDEO_PATH> --tab <TAB_PATH> [--analysis analysis.json] --count 4 --out-dir previews
gsv render  --video <VIDEO_PATH> --tab <TAB_PATH> [--analysis analysis.json] -o output/solo_analysis.mp4
```

Verify the final output with `ffprobe` (resolution, framerate, audio + video streams, non-zero duration) before reporting completion.

---

## Troubleshooting Cheat Sheet

- **Tab format error on `.gp3`/`.gp4`/`.gp5`**: Install optional extra `pip install -e '.[gp5]'`.
- **Sync slightly early/late**: Adjust `--audio-offset` (seconds) and re-check with `gsv preview`.
- **Missing CJK glyphs on headless Linux**: Install `Noto Sans CJK` or set **both `fonts.cjk_bold` and `fonts.cjk_regular`** in `config.yaml` (both slots must support CJK for full Chinese typography).
- **Need faster draft renders**: Pass `--resolution 720p --fps 30` during iteration, then switch back to `--resolution 2k --fps 60` for final export.
