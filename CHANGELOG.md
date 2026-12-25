# Changelog

All notable changes to `guitar-solo-visualizer` will be documented in this file.

## [0.1.0] - 2026-12-24

### Added
- Initial open-source MIT release of `guitar-solo-visualizer` (`gsv` CLI).
- Zero-dependency parsers for Guitar Pro 7/8 (`.gp`, preserving `SyncPoint` `-FramePadding` subtraction and dynamic time signatures) and MusicXML (`.musicxml` / `.mxl`), plus optional `PyGuitarPro` adapter for `.gp3`–`.gp5`.
- Universal music theory engine supporting arbitrary chord symbols (triads, extensions, alterations, slash chords), arbitrary 6-string tunings, and automatic key inference.
- Zero-AI deterministic rendering pipeline plus optional lightweight-LLM / DeepSeek workflow (`gsv extract-tab-summary`, `prompts/analysis_prompt.md`, fault-tolerant `gsv validate-analysis`, and `AGENTS.md`).
- Full V8 physics fretboard and 2x supersampled TAB renderer with `dark_souls` and `minimal_light` themes, V8 anti-dizziness 3D micro-float, bend attack-frame target pitch fix, and memory-safe JPEG camera caching.
- Cross-platform font discovery prioritizing SIL OFL fonts with OS fallbacks and zero-crash Pillow default fallback.
- Self-contained, zero-copyright `examples/minimal_demo/` pack and comprehensive `pytest` test suite.
