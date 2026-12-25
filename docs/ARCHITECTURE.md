# Architecture Overview

`guitar-solo-visualizer` follows a strict deterministic data pipeline: musical score files and live footage enter at the top, normalize into a structured `SongData` timeline (populated across parsing, alignment, and non-mutating analysis enrichment), and render frame-by-frame into an `FFmpeg` encoding pipe.

## Data Flow

```mermaid
flowchart TD
    TAB["Tab Input (.gp / .musicxml / .mxl / .gp5)"] --> PARSER["parsers/ (GP8, MusicXML, optional GP5)"]
    PARSER --> TEMPO["alignment/tempo.py (SyncPoint -FramePadding, TempoMap, rit.)"]
    TEMPO --> SONG["models.SongData (Bars, Notes, Tuning, Key)"]

    ANALYSIS["Optional analysis.json (DeepSeek / LLM)"] --> LOADER["analysis.py (Fence Stripper, Schema Tolerance, Zero-AI Fallback)"]
    SONG --> LOADER
    LOADER --> ENRICHED["Enriched SongData + Phrase Timeline"]

    VIDEO["Live Video (.mp4/.mov) + Optional Studio Audio"] --> CACHE["renderer/video_cache.py (Aspect-Fill JPEG RAM Cache & Audio RMS)"]
    ENRICHED --> ENGINE["renderer/engine.py (PreparedRenderState & Multiprocess Pool)"]
    CACHE --> ENGINE

    THEORY["theory/chords.py (Dynamic Chord Parser & Tuning Map)"] --> ENGINE
    FONTS["fonts.py (Open-Source -> OS -> Default Resolver; No Bundled Fonts)"] --> ENGINE
    THEMES["themes.py (dark_souls | minimal_light)"] --> ENGINE

    ENGINE --> TABL["renderer/tab_layer.py (2x Supersampled Dynamic-Meter TAB)"]
    ENGINE --> CARDL["renderer/cards_layer.py (3 Cards + Hero Video + Tip Pill)"]
    ENGINE --> FBL["renderer/fretboard_layer.py (V8 Physics Fretboard + Whammy HUD)"]

    TABL --> COMP["Composite RGBA + Glow + Optional 3D Camera"]
    CARDL --> COMP
    FBL --> COMP
    COMP --> MUX["muxer.py (FFmpeg stdin rawvideo -> libx264 + AAC)"]
    MUX --> OUT["Native 2K 60fps MP4"]
```

## Module Responsibilities

| Module | Responsibility |
| :--- | :--- |
| `parsers/gp8.py` | Zero-dependency stdlib parser for Guitar Pro 7/8 (`.gp` / `score.gpif`), using exact rational `Fraction` beat arithmetic, preserving `SyncPoint` with `-FramePadding` subtraction, arbitrary tunings, frets `0–30` (fail-fast `ValueError` on `< 0` or `> 30`), dynamic time signatures (fail-fast `ValueError` on non-positive `<Time>`), real `actual:normal` tuplets, bends, vibrato, slides, HOPO, tapping, and whammy dives. |
| `parsers/musicxml.py` | Zero-dependency stdlib parser for `.musicxml`, `.xml`, and `.mxl` archives with exact rational `Fraction` `<divisions>` / `<duration>` / `<offset>` / `<backup>` / `<forward>` timing (supporting fractional divisions like `1.5`/`2.5`, plus `<sound><offset>` nested in standalone `<sound>` or `<direction><sound>` alongside `<direction><offset sound="yes">`, respecting explicit `sound="no"` as visual-only), unified chronological per-staff `<staff-details>` / `<capo>` / `<transpose>` timelines (`SongData.tuning_events`, supporting mixed numbered and unnumbered declarations without shadowing, strictly bound to active staff(s), preserving initial Bar 1 standard tuning when the first `<staff-tuning>` occurs at `q > 0`, and rejecting simultaneous conflicting active-staff tunings before export), explicit frets `0–30` without silent clamping (fail-fast `ValueError` on `< 0` or `> 30`), unified bend validation (`0..6` semitones / `0..3` whole steps, rejecting negative or `> 6`-semitone bends before export), merged multi-`<technical>` blocks honoring partial `<string>`/`<fret>`, structured `<harmony>` (`<kind>` + `<degree>` taking precedence over display `@text`, covering all 33 W3C kinds including root-only `pedal`/`other` and `<root>`-relative classical functional chords `neapolitan`/`italian`/`french`/`german`/`Tristan`), multi-pair compound `<time>` meters (`3/4+2/4`, `2/4+3/8`), exact `actual:normal` tuplets, and fail-fast `ValueError` checks on unrepresentable inputs (non-positive `<divisions>`/`<time>`, negative `<duration>`, malformed `<staff-tuning>`). *Out of scope in `v0.1.0`: rootless `<numeral>` Roman-numeral analysis, repeat structures (`repeats`/`volta`/`D.C.`/`D.S.`), and microtones.* |
| `parsers/gp5.py` | Optional `PyGuitarPro` adapter for `.gp3`–`.gp5` with exact rational beat math, frets `0–30` validation, fail-fast meter checks, and clear installation guidance when absent. |
| `llm_analyzer.py` | Pure stdlib (`urllib.request`) OpenAI-compatible LLM client (`DeepSeek` / `OpenAI` / `Gemini` / local `Ollama` / custom) with user-private `0600` config persistence (`~/.config/guitar-solo-visualizer/llm_config.json`), masked display, 1-shot validation retry, and graceful Zero-AI fallback. |
| `alignment/auto_sync.py` | Pure Python + NumPy + FFmpeg (8kHz mono PCM) automatic intro/outro alignment, onset-envelope FFT cross-correlation, head/mid/tail drift & tempo-scale estimation, `high/medium/low` confidence diagnostics, and preflight media/FFmpeg validation. |
| `pipeline.py` | Shared isolated-job auto workflow used identically by `gsv auto` and `gsv ui` (fresh per-job temp directory prevents cross-song/JSON contamination). |
| `web_ui.py` | Local zero-build single-page Web UI (`gsv ui`, stdlib `ThreadingHTTPServer` bound to `127.0.0.1`) with one-time LLM setup, dual drag-and-drop video+tab slots, 3-frame sync preview, offset nudging, and inline MP4 render/playback/download. |
| `alignment/tempo.py` | `TempoMap` supporting SyncPoints, BPM automations, `bar_anchors` piecewise-linear multi-bar locks, `tempo_scale`, exact closed-form logarithmic time-integral `ritardando` ramps (both `"log"` and `"linear"` config values integrate linear BPM transitions via `60*dq*ln(b1/b0)/(b1-b0)`), offset/trim alignment, and automatic FFmpeg audio extraction. |
| `theory/chords.py` | Explicit degree-slot chord symbol parser (including `madd2/madd4/madd9/madd11` minor-add chords, root-only `(pedal)`/`(other)`, and structured W3C classical kinds `N6`, `It+6`, `Fr+6`, `Ger+6`, `Tristan` relative to `<root>` with optional `<degree>` modifiers), `roman_numeral_for_chord` key-aware Roman numeral inference (uppercase major, lowercase minor `i/ii/iii/vi`), unified bend engine (`0.25–3.0` steps / `0.5–6` semitones single source of truth across Card 3, TAB, fretboard, and tab summary with fail-fast physical-limit validation), arbitrary 6-string tuning maps, frets `0–30` chord-tone lookup, interval labeling (`R`-based and `1`-based), and Krumhansl-style key inference. |
| `analysis.py` | Fault-tolerant LLM JSON loader (strips Markdown fences, accepts aliases, true denominator beat-unit `4 / denominator` conversion for `beat_start`/`beat_end` honoring actual pickup/anacrusis duration, exact interval-overlay merge for local sub-bar overrides preserving uncovered score beats, synchronous `NoteEvent.pitch_name` & `tuning_strings` refresh on key overrides, full-fallback contract discarding untrusted top-level `key`/`title`/`artist` metadata, and fail-fast `ValueError` on reversed sub-bar beat ranges) + zero-AI automatic fallback phrase builder + `format_tab_summary()` (including exact `actual:normal` tuplets and mid-song tuning switch annotations). |
| `fonts.py` | Cross-platform font resolver (bundles **no font binaries**) prioritizing user-installed open-source fonts (SIL OFL: Noto/Source Han/Inter/EB Garamond/JetBrains Mono/Fira Code/Liberation; Bitstream Vera / Arev / Public Domain: DejaVu; Apache 2.0: Roboto; depth-bounded `max_depth=4` walk) before OS fallbacks and Pillow's built-in scalable font; `GSV_DISABLE_SYSTEM_FONTS=1` strictly excludes shared OS font directories. |
| `renderer/primitives.py` | `ScaledDraw`, optical ink-box CJK+Latin text alignment, 3D virtual camera projection, V8 anti-dizziness micro-float curve, cards, glow sprites, embers, and optional overlays. |
| `renderer/video_cache.py` | Resolution-agnostic aspect-fill FFmpeg crop/scale, in-RAM JPEG frame cache, single-frame fast seek, and per-frame audio RMS extraction. |
| `renderer/tab_layer.py` | 2x supersampled 6-line scrolling TAB with dynamic per-bar & multi-pair compound time signatures, polyphonic multi-note simultaneous highlights, stems/beams, unified `0.25–3.0`-step bends, vibrato waves, H/P arcs, slides, and tapping markers. |
| `renderer/cards_layer.py` | Three harmonic readout cards (sharing `parse_chord_symbol().tones` single-source degree labels, unified `0.25–3.0`-step bend attack-frame `orig→target` readout, and polyphonic dyad/triad/chord multi-tone readout) and centered live performance video with configurable badge and commentary pill. |
| `renderer/fretboard_layer.py` | V8 physics fretboard: auto-expanding fret span `max(24, song_max_fret)` up to 30 frets, dynamic per-timestamp tuning resolution (`resolve_tuning_at_time` updates open-string labels and chord-tone positions live on mid-song retuning, falling back to initial tuning before the first tuning event), layered Z-order (`grid/strings -> release ghosts & slide trails -> opaque chord-tone/pattern discs & WCAG >= 4.5:1 degree text -> polyphonic active orbs & labels`), standing-wave vibrating strings for all simultaneously active voices, directional bend/vibrato physics, bend target arrows, and whammy HUD. |
| `renderer/engine.py` | Orchestrates precomputation, `find_active_notes` polyphonic voice tracking, `preview` fast rendering, and `render` parallel encoding (`fork` on POSIX with clean single-process fallback on Windows). |
| `muxer.py` | Context-managed FFmpeg rawvideo stdin encoder (`libx264` + `aac` + `+faststart`) using exact rational `Fraction(total_frames, fps)` with `-frames:v` and exact 48kHz audio sample trimming. |
