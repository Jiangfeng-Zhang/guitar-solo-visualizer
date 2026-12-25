# Phrase Analysis Prompt (Optimized for DeepSeek / Lightweight LLMs)

> **When to use this prompt:** Only when you want custom musical commentary cards (`Backing Chord`, `Played Harmony`, and floating phrase tip pills).  
> If you do **not** need AI commentary, skip this completely — `gsv render` works 100% offline with zero AI!

---

## Step 1 — Extract a Compact Tab Summary

Run this command on your guitar tab (`.gp`, `.musicxml`, `.mxl`, or `.gp5`):

```bash
gsv extract-tab-summary your_solo.gp -o tab_summary.txt
```

## Step 2 — Copy & Paste the Prompt Below + `tab_summary.txt` into Any LLM

Works reliably with **DeepSeek-V3 / DeepSeek-Chat**, **Qwen**, **Llama 3**, **GPT-4o-mini**, **Claude**, or **Gemini**.

````markdown
You are a guitar transcription and music theory assistant.
Read the compact guitar tab summary below and output ONLY a valid JSON object matching the schema.

Rules:
1. Output strictly valid JSON (no prose outside the JSON block).
2. Cover every bar from Bar 1 to the final bar in ascending order.
3. Keep `tip_tag` `2–12 characters`, `played_sub` `<= 24 characters`, and `tip_text` `<= 48 characters` so cards never overflow.
4. `accent` must be one of: "cyan" (diatonic/melodic), "gold" (bends/climax), "magenta" (chromatic/outside/tension), "tap" (tapping/fast run), "amber" (blues/dominant).
5. Use standard chord symbols for `backing_chord` (e.g. "G", "Bm7", "Cadd9", "D7", "C/D", "F#m7b5").
6. Write commentary in the same language as this request (English or Chinese).
7. Report ONLY facts verifiable from the tab summary (string, fret, pitch, chord tone, interval, written technique). NEVER fabricate unverified right-hand mechanics (e.g. pick switching / fingerstyle-to-pick / grip changes) or empty emotional hype adjectives.
8. NEVER confuse "three consecutive attacks / three repeated notes" with a rhythmic "triplet" (`三连音`) unless an explicit tuplet marker (e.g. `tuplet3:2`) appears in the tab summary.
9. When splitting a single bar with optional `beat_start` / `beat_end`, beats are 1-indexed in the bar's time-signature denominator unit (`4 / denominator` quarter notes: `1.0` quarter note in `4/4` → `[1, 5]`; `0.5` quarter notes in `6/8` → `[1, 7]` and `12/8` → `[1, 13]`). On short pickup/anacrusis measures, the legal range is `[1, 1 + actual_bar_beats]` (e.g. `[1, 1.5]` for a half-beat 4/4 pickup).

JSON Format:
```json
{
  "title": "Song Title",
  "artist": "Performer",
  "key": "G",
  "phrases": [
    {
      "bar_start": 1,
      "bar_end": 1,
      "backing_chord": "G",
      "roman": "I",
      "played_chord": "Gmaj9",
      "played_sub": "Bends into major 3rd B",
      "tip_tag": "Bend",
      "tip_text": "B-string fret 10 full bend lands on major 3rd B.",
      "accent": "gold"
    },
    {
      "bar_start": 2,
      "bar_end": 2,
      "backing_chord": "Em7",
      "roman": "vi",
      "played_chord": "Em9",
      "played_sub": "Minor pentatonic run",
      "tip_tag": "Legato",
      "tip_text": "Smooth pull-offs resolve on E with vibrato.",
      "accent": "cyan"
    }
  ]
}
```

Now analyze this tab summary:
<PASTE tab_summary.txt HERE>
````

## Step 3 — Save & Validate

Save the model output as `analysis.json`, then verify and render:

```bash
gsv validate-analysis --tab your_solo.gp --analysis analysis.json
gsv render --video your_video.mp4 --tab your_solo.gp --analysis analysis.json -o out.mp4
```

> **Built-in fault tolerance:** Even if a lightweight model wraps the JSON in Markdown fences, adds extra prose, omits optional fields (`roman`, `played_chord`, `accent`, `tip_tag`), or skips a bar, `guitar-solo-visualizer` automatically strips fences, fills safe defaults, and renders without crashing.
