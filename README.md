# guitar-solo-visualizer

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Required-007808.svg)](https://ffmpeg.org/)
[![Zero AI Required](https://img.shields.io/badge/AI%20Dependency-Zero%20Required-2A52CE.svg)](#3-minute-quick-start)

**English** | **[简体中文](./README.zh-CN.md)**

A deterministic Python engine that renders vertical guitar solo analysis videos (**1080p30 fast preview & native 2K 60fps master**) — combining a 2x supersampled scrolling TAB, real-time chord & target-tone cards, centered live performance footage, and a physics-driven dynamic fretboard.

**Configure your LLM once (or run 100% offline with Zero AI), then simply drop your performance video + guitar tab to auto-align, generate commentary, and render MP4.**

---

## 3-Minute Quick Start

### 1. Install (Python 3.10+ & FFmpeg required)

```bash
git clone https://github.com/Jiangfeng-Zhang/guitar-solo-visualizer.git
cd guitar-solo-visualizer
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
gsv doctor
```

*(Need legacy `.gp3`/`.gp4`/`.gp5` tabs? Run `pip install -e '.[gp5]'`. Install FFmpeg via `brew install ffmpeg` / `sudo apt install ffmpeg` / `winget install Gyan.FFmpeg`.)*

### 2. Launch Local Drag-and-Drop Web UI (`gsv ui`)

```bash
gsv ui
```

Opens `http://127.0.0.1:8765` (loopback-only by default, zero Node/npm build):
1. **Optional one-time model setup**: explicitly pick a preset (`DeepSeek` / `OpenAI` / `Gemini` / local `Ollama` / `Zero-AI Offline`) and save — credentials stay strictly in `~/.config/guitar-solo-visualizer/llm_config.json` (`0600`), never inside the repo, and generic shell env vars like `OPENAI_API_KEY` are never sent silently without explicit `gsv` configuration.
2. **Drop two files**: Performance Video (`.mp4/.mov/.mkv`) + Guitar Tab (`.gp/.gp5/.musicxml`).
3. **Preview & Render**: click **Auto-Sync & 3-Frame Preview** to inspect sync confidence, intro offset, and drift warnings first, then click **Render Full MP4** to generate and play your video right in the browser!

### 3. Or Run One-Shot CLI (`gsv auto`)

```bash
# Optional explicit one-time LLM setup (or pass --no-llm for guaranteed pure offline Zero-AI)
gsv config set-llm --preset deepseek --api-key "<YOUR_API_KEY>"

# Recommended step 1: inspect 3 auto-aligned preview frames & sync confidence before full render
gsv auto --video solo.mp4 --tab solo.gp --preview-only

# Step 2: render full 1080p30 MP4 (add --resolution 2k --fps 60 for master; --no-llm for offline Zero-AI)
gsv auto --video solo.mp4 --tab solo.gp --lang en -o output/solo_analysis.mp4

# Quick offline tryout with the bundled zero-copyright demo pack
gsv auto --video examples/minimal_demo/demo_video.mp4 --tab examples/minimal_demo/demo_solo.gp --no-llm --live-badge DEMO -o output/demo_1080p30.mp4
```

---

## Showcase

> **Featured Demo: Tanglao (Authorized Showcase)** — Real 2K 60fps renders showcasing `dark_souls` (Moonlight & Ember) and `minimal_light` (Editorial Cobalt), physical string bending, dynamic chord-tone layers, and two-handed tapping constellations.

<table>
  <tr>
    <th align="center">Solo Analysis — Dark Souls Theme (Animated)</th>
    <th align="center">Emotive Ballad — Bends &amp; Vibrato (Animated)</th>
  </tr>
  <tr>
    <td align="center"><img src="./docs/assets/showcase/konger_dark_showcase.gif" alt="Dark Souls Showcase" width="360" /></td>
    <td align="center"><img src="./docs/assets/showcase/emotive_ballad_showcase.gif" alt="Emotive Ballad Showcase" width="360" /></td>
  </tr>
</table>

<table>
  <tr>
    <th align="center"><code>dark_souls</code> (Bend Anchor &amp; Pitch Badge)</th>
    <th align="center"><code>minimal_light</code> (Two-Handed Tapping)</th>
    <th align="center"><code>dark_souls</code> (High-Fret Climax)</th>
  </tr>
  <tr>
    <td align="center"><img src="./docs/assets/showcase/konger_dark_keyframe.png" alt="Dark Souls Keyframe" width="260" /></td>
    <td align="center"><img src="./docs/assets/showcase/konger_light_keyframe.png" alt="Minimal Light Keyframe" width="260" /></td>
    <td align="center"><img src="./docs/assets/showcase/emotive_ballad_keyframe.png" alt="Emotive Ballad Keyframe" width="260" /></td>
  </tr>
</table>

> **Display-Only Media Notice (Excluded from MIT License)**: The 5 showcase assets above (`emotive_ballad_showcase.gif`, `emotive_ballad_keyframe.png`, `konger_dark_showcase.gif`, `konger_dark_keyframe.png`, `konger_light_keyframe.png`) are authorized strictly for **display-only** project demonstration. All rights remain with **Tanglao (糖佬)** and respective rightsholders; they are **excluded from the root MIT License**, and **no other rights** (copying, redistribution, commercial use, watermark removal, model training, or derivatives) are granted. See [`docs/assets/showcase/NOTICE.md`](./docs/assets/showcase/NOTICE.md).

---

## Core Features

- **Dual-File Auto Workflow (`gsv ui` & `gsv auto`)**: Every job runs in a fresh isolated directory (zero stale song/JSON carryover). Automatic onset-envelope cross-correlation detects intro silence, estimates `audio_offset` & tail silence `trim_end`, measures head/mid/tail drift, and reports explicit `high | medium | low` sync confidence with actionable warnings before you commit to a full render.
- **One-Time LLM Config + Zero-AI Fallback**: Pure Python stdlib `urllib.request` OpenAI-compatible client (`DeepSeek`, `OpenAI`, `Gemini`, local `Ollama`, or custom endpoints). Automatically groups simultaneous dyads/chords in `extract-tab-summary`, retries once on malformed JSON, and degrades cleanly to deterministic Zero-AI if offline or unconfigured.
- **Authentic Guitar Fretboard Physics & Configurable Visuals**:
  - Single-source bend engine supporting **0.25–3.0 steps (0.5–6 semitones)** consistently across Card 3, TAB, and fretboard (fail-fast `ValueError` on negative or `> 6`-semitone values).
  - Configurable `render.bend_style`: `"in_fret_badge"` (default pedagogy-safe vertical bend arrow + target badge at the fretted fret) or `"original_orb"` (classic Emotive Ballad curved arrow + destination orb), plus `render.string_label_mode`: `"octave"` (`E4..E2`) or `"note"` (`E/B/G/D/A/E`).
  - Full polyphonic simultaneous active-note rendering across fretboard, TAB, and Card 3 (dyads, triads, and chords), automatic Roman numeral inference (`I/ii/iii/IV/V7/vi`, lowercase `i` for minor tonics), and accurate minor-add chord theory (`Emadd9`, `Amadd9`, `Bmadd11`).
- **Fine Sync & Deterministic Rendering**: Supports GP8 `SyncPoint - FramePadding`, `sync.bar_anchors`, `sync.tempo_scale`, exact logarithmic `ritardando`, exact rational `Fraction(total_frames, fps)` FFmpeg muxing, 2x supersampled TAB & fretboard layers, and whisper-subtle anti-dizziness 3D micro-float (`dark_souls` & `minimal_light`).
- **Cross-Platform & Safe**: Searches user-installed open-source fonts (SIL OFL fonts such as Noto/Source Han/Inter/EB Garamond/JetBrains Mono/Liberation, plus Bitstream Vera / Arev / Public Domain DejaVu, and Apache 2.0 Roboto) with OS fallbacks and Pillow's built-in fallback — **no font binaries are bundled in this repository**. Watermarks and bottom logos are disabled by default.

---

## CLI Command Reference

| Command | Purpose |
| :--- | :--- |
| `gsv ui` | Launch local zero-build drag-and-drop Web UI (`http://127.0.0.1:8765`). |
| `gsv auto` | One-shot dual-file pipeline: auto-align, optional LLM analysis, and render MP4 (`1080p30` default; `--resolution 2k --fps 60` for master). |
| `gsv config set-llm / show-llm / clear-llm` | Manage one-time private LLM credentials in `~/.config/guitar-solo-visualizer/llm_config.json` (`0600`). |
| `gsv render` | Full manual/YAML render with explicit sync & visual flags (`--config`, `--audio-offset`, `--video-offset`, `--tempo-scale`, `--bend-style`). |
| `gsv preview` | Instant single-frame seek PNG previews (`--times 1.0 2.5` or `--count 3`). |
| `gsv extract-tab-summary` | Export compact plain-text bar summary (with bracketed polyphonic dyads/chords) for any LLM. |
| `gsv validate-analysis` | Dry-run fault-tolerant schema normalization of an `analysis.json`. |
| `gsv doctor` | Check Python, Pillow, NumPy, PyYAML, FFmpeg/ffprobe, optional PyGuitarPro, and resolved fonts. |
| `gsv init-config` | Generate a documented `config.yaml` template. |

Full configuration template: [`configs/config.example.yaml`](./configs/config.example.yaml) · Architecture & full MusicXML/theory specification: [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) · Coding Agent SOP: [`AGENTS.md`](./AGENTS.md)

---

## FAQ

### How does cross-platform font discovery work?

`guitar-solo-visualizer` bundles **no font binaries** and searches installed fonts in strict priority order:
1. Explicit overrides under `fonts:` in `config.yaml`
2. Open-source fonts in `GSV_FONT_DIR` and standard OS font folders — **SIL OFL** (`Noto Serif/Sans CJK`, `Source Han`, `Inter`, `EB Garamond`, `JetBrains Mono`, `Fira Code`, `Liberation`), **Bitstream Vera / Arev / Public Domain** (`DejaVu`), and **Apache 2.0** (`Roboto`)
3. Safe OS system fonts (macOS / Windows / Linux `fc-match`)
4. Pillow's scalable built-in default font (`GSV_DISABLE_SYSTEM_FONTS=1` guarantees zero-crash headless testing)

### How do I fine-tune sync if live playing speeds up or slows down?

1. Start with `gsv ui` (click **Auto-Sync & 3-Frame Preview**) or `gsv auto --preview-only` to check the sync confidence badge and drift estimate.
2. Nudge `audio_offset` for intro shift, set `sync.tempo_scale` for a uniform speed difference, or list a few `sync.bar_anchors` (`{1: 1.25, 9: 14.8, 17: 28.1}`) in `config.yaml` to lock expressive live rubato bar-by-bar.
3. For a separate studio `--audio` track, adjust `--video-offset` (`cam_t = clip_t + trim_start + video_offset`; positive skips further into the camera video).

### Supported tab formats

- **`.gp` (GP7/GP8)** and **`.musicxml` / `.mxl`**: zero extra dependencies (frets `0–30`, exact rational timing, dynamic tunings, `<sound><offset>`, compound meters — full specification in [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md)).
- **`.gp3` / `.gp4` / `.gp5`**: install `pip install 'guitar-solo-visualizer[gp5]'`.
- **`.gpx` (GP6)**: export to `.gp` or `.musicxml` from Guitar Pro, MuseScore, or TuxGuitar.

---

## Verification Scope (Verified vs. Unverified)

- **Verified**: Deterministic parser/theory/alignment/rendering unit & integration tests on macOS arm64 (Python 3.12), isolated clean `pip install .`, dual-file `gsv ui` & `gsv auto` end-to-end renders, and headless font fallback (`GSV_DISABLE_SYSTEM_FONTS=1`).
- **Not yet verified on physical hardware/humans**: Real-speed human sight-reading test, 6-inch physical phone readability & platform UI overlay check, and native Windows/Linux physical machine runs.

---

## License & Acknowledgements

- **Source Code & Original Demo Assets**: Licensed under the [MIT License](./LICENSE), Copyright (c) 2026 **Jiangfeng-Zhang**. Bundled demo files under [`examples/minimal_demo/`](./examples/minimal_demo/) are 100% original, procedurally generated, zero-copyright assets.
- **Showcase Media (`docs/assets/showcase/*` — Display-Only, Excluded from MIT License)**: The 5 authorized showcase files (`emotive_ballad_showcase.gif`, `emotive_ballad_keyframe.png`, `konger_dark_showcase.gif`, `konger_dark_keyframe.png`, `konger_light_keyframe.png`) feature guitarist **Tanglao (糖佬)** and are provided **strictly for display-only demonstration**. All copyright, performer's, and likeness rights remain with the original rightsholders; the root MIT License does **not** apply to these 5 files, and no other rights (copying, redistribution, commercial use, watermark removal, model training, or derivatives) are granted without separate written permission. Full notice: [`docs/assets/showcase/NOTICE.md`](./docs/assets/showcase/NOTICE.md).
