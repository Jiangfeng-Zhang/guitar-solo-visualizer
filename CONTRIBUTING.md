# Contributing to guitar-solo-visualizer

Thank you for your interest in contributing! We welcome bug reports, parser improvements, new visual themes, and documentation updates.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
gsv doctor
```

## Running Tests

```bash
pytest -v
```

All PRs should pass the entire `pytest` suite, including:
- `tests/test_parsers.py` (GP8 SyncPoint `-FramePadding`, MusicXML, dynamic meters)
- `tests/test_analysis_tolerance.py` (fault-tolerant LLM JSON recovery & zero-AI fallback)
- `tests/test_chords_and_fonts.py` (universal chord theory, alternate tunings, font fallback without system fonts)
- `tests/test_cli_and_render.py` (end-to-end CLI smoke tests on `examples/minimal_demo/`)
- `tests/test_public_pedagogy_check.py` (public guitarist pedagogy regression checker & honest unverified markers)
- `tests/test_sanitization.py` (cleanliness checks ensuring no hardcoded local paths or unwanted personal strings)

## Code & Asset Guidelines

1. **Zero-AI Default**: Never require an external API key or LLM call for core rendering commands.
2. **Cross-Platform Safety**: Avoid OS-specific hardcoded font paths or hardcoded video crop coordinates.
3. **Copyright & Repo Hygiene**: Do **not** commit copyrighted tabs, commercial fonts, or large `.mp4`/`.wav` binaries. Any new test fixtures must be tiny, synthetic, and 100% original.
4. **Pull Requests**: Open a focused PR with a clear description and test coverage for your change.
