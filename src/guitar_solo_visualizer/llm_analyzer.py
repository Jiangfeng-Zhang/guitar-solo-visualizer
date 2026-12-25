"""One-time OpenAI-compatible LLM configuration and automatic guitar-solo phrase analysis.

Pure Python standard library (`urllib.request`) — zero heavy external SDK dependencies.
User credentials are stored strictly outside the repository in `~/.config/guitar-solo-visualizer/llm_config.json`
(mode `0600` on POSIX) or read from explicit `GSV_LLM_*` environment variables.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import urllib.error
import urllib.parse
import urllib.request
import warnings
from typing import Any

from guitar_solo_visualizer.analysis import (
    AnalysisLoadReport,
    format_tab_summary,
    load_analysis_for_song,
)
from guitar_solo_visualizer.models import SongData

LLM_PRESETS: dict[str, dict[str, str]] = {
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
    },
    "gemini": {
        "label": "Gemini (OpenAI Compatible)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
    },
    "ollama": {
        "label": "Ollama (Local)",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5:14b",
        "env_key": "",
    },
}

_FALLBACK_PROMPT_RULES = """You are a guitar transcription and music theory assistant.
Read the compact guitar tab summary below and output ONLY a valid JSON object matching the schema.

Rules:
1. Output strictly valid JSON (no prose outside the JSON block).
2. Cover every bar from Bar 1 to the final bar in ascending order.
3. Keep `tip_tag` 2-12 characters, `played_sub` <= 24 characters, and `tip_text` <= 48 characters so cards never overflow.
4. `accent` must be one of: "cyan" (diatonic/melodic), "gold" (bends/climax), "magenta" (chromatic/outside/tension), "tap" (tapping/fast run), "amber" (blues/dominant).
5. Use standard chord symbols for `backing_chord` (e.g. "G", "Bm7", "Emadd9", "Cadd9", "D7", "C/D", "F#m7b5").
6. Write commentary (`played_sub`, `tip_tag`, `tip_text`) in the requested target language.
7. Report ONLY facts verifiable from the tab summary (string, fret, pitch, chord tone, interval, written technique). NEVER fabricate unverified right-hand mechanics (e.g. pick switching) or empty emotional hype adjectives.
8. NEVER confuse repeated attacks with a rhythmic triplet unless an explicit tuplet marker (e.g. `tuplet3:2`) appears in the tab summary.
9. Simultaneous dyads/chords are grouped in brackets like `[S1F10(D5)+S2F10(A4)]`.

JSON Format:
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
    }
  ]
}
"""


@dataclass
class LLMConfig:
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    preset: str = ""
    source: str = "none"  # "env" | "file" | "none"

    def is_local_no_key_endpoint(self) -> bool:
        url = (self.base_url or "").strip().lower()
        return (
            self.preset.lower() == "ollama"
            or url.startswith("http://127.0.0.1")
            or url.startswith("http://localhost")
            or url.startswith("http://[::1]")
        )

    def is_configured(self) -> bool:
        if (self.preset or "").strip().lower() == "offline":
            return False
        if not (self.base_url or "").strip() or not (self.model or "").strip():
            return False
        if (self.api_key or "").strip():
            return True
        return self.is_local_no_key_endpoint()


@dataclass
class LLMAnalysisResult:
    report: AnalysisLoadReport
    used_llm: bool
    model_used: str | None = None
    raw_response: str | None = None
    analysis_json_text: str | None = None
    warning: str | None = None


def llm_config_path() -> Path:
    """Return the user-private LLM config path (never inside the repository)."""
    env_p = os.environ.get("GSV_LLM_CONFIG_PATH", "").strip()
    if env_p:
        return Path(env_p).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "guitar-solo-visualizer" / "llm_config.json"


def mask_api_key(api_key: str | None) -> str:
    """Return a masked display form of an API key (never exposes the raw secret)."""
    raw = (api_key or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "*" * len(raw)
    return f"{raw[:4]}...{raw[-4:]}"


_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(Authorization\s*:\s*)[^\r\n]+", flags=re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", flags=re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}\b"), "[REDACTED]"),
    (re.compile(r"\bAIza[A-Za-z0-9_\-]{10,}\b"), "[REDACTED]"),
    (re.compile(r'((?:api[_-]?key|token|secret)["\']?\s*[:=]\s*["\']?)([A-Za-z0-9._\-+/=]{6,})(["\']?)', flags=re.IGNORECASE), r"\1[REDACTED]\3"),
]


def _normalize_base_url(url: str | None) -> str:
    """Normalize an OpenAI-compatible base URL for exact same-endpoint identity checks."""
    raw = (url or "").strip().rstrip("/")
    if not raw:
        return ""
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme and parsed.netloc:
        path = parsed.path.rstrip("/")
        return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, "", ""))
    return raw.lower()


def sanitize_error_message(msg: str, *, api_key: str | None = None) -> str:
    """Strip plaintext API keys, Bearer tokens, and secret patterns from any error or warning text."""
    text = str(msg or "")
    raw_key = (api_key or "").strip()
    if raw_key:
        text = text.replace(raw_key, "[REDACTED]")
    for pat, repl in _SECRET_PATTERNS:
        text = pat.sub(repl, text)
    return text


def _write_private_json(cfg_path: Path, payload: dict[str, Any]) -> None:
    """Create/overwrite a secret config file directly with mode 0600 (never transiently world-readable)."""
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(cfg_path.parent, stat.S_IRWXU)
    except OSError:
        pass
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(cfg_path), flags, stat.S_IRUSR | stat.S_IWUSR)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    try:
        os.chmod(cfg_path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError as exc:
        warnings.warn(
            f"Could not enforce 0600 permissions on {cfg_path}: {exc}",
            UserWarning,
            stacklevel=2,
        )


def save_llm_config(
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    preset: str | None = None,
    keep_existing_key: bool = True,
) -> LLMConfig:
    """
    Persist OpenAI-compatible LLM settings to the user-private config file (`0600`).
    Strict cross-provider isolation:
    - An omitted/blank `api_key` preserves the previously saved key ONLY when the normalized
      `base_url` AND `preset` remain identical to the saved config and the endpoint is not
      a keyless/offline preset (`ollama` / `offline`).
    - Switching `base_url`, switching `preset`, or choosing `ollama` / `offline` IMMEDIATELY
      clears the previous `api_key` so credentials for provider A are NEVER sent to provider B.
    """
    existing = load_saved_llm_config()
    p_name = (preset or "").strip().lower()

    if p_name == "offline":
        payload = {"preset": "offline", "base_url": "", "model": "", "api_key": ""}
        _write_private_json(llm_config_path(), payload)
        return LLMConfig(base_url="", model="", api_key="", preset="offline", source="file")

    p_defaults = LLM_PRESETS.get(p_name, {})
    final_url = (base_url or "").strip() or p_defaults.get("base_url", "") or (existing.base_url if not p_name else "")
    final_model = (model or "").strip() or p_defaults.get("model", "") or (existing.model if not p_name else "")

    if not final_url:
        raise ValueError("base_url is required (or specify --preset deepseek|openai|gemini|ollama).")
    if not final_model:
        raise ValueError("model is required (or specify --preset deepseek|openai|gemini|ollama).")

    norm_old_url = _normalize_base_url(existing.base_url)
    norm_new_url = _normalize_base_url(final_url)
    same_endpoint = bool(norm_old_url) and (norm_old_url == norm_new_url)
    effective_preset = p_name or existing.preset
    same_preset = (not p_name) or (p_name == (existing.preset or ""))
    is_keyless_target = (p_name == "ollama") or (
        norm_new_url.startswith("http://127.0.0.1")
        or norm_new_url.startswith("http://localhost")
        or norm_new_url.startswith("http://[::1]")
    )

    if p_name == "ollama":
        final_key = ""
    elif api_key is not None and api_key.strip() != "":
        final_key = api_key.strip()
    elif keep_existing_key and same_endpoint and same_preset and (not is_keyless_target):
        final_key = existing.api_key
    else:
        # Endpoint or preset changed (or switched to keyless Ollama): ALWAYS wipe old provider key!
        final_key = ""

    payload = {
        "preset": effective_preset,
        "base_url": final_url.rstrip("/"),
        "model": final_model,
        "api_key": final_key,
    }
    _write_private_json(llm_config_path(), payload)
    return LLMConfig(
        base_url=payload["base_url"],
        model=payload["model"],
        api_key=payload["api_key"],
        preset=payload["preset"],
        source="file",
    )


def load_saved_llm_config() -> LLMConfig:
    """Load persisted LLM config from disk if present; otherwise return empty LLMConfig."""
    cfg_path = llm_config_path()
    if not cfg_path.is_file():
        return LLMConfig(source="none")
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return LLMConfig(source="none")
        return LLMConfig(
            base_url=str(raw.get("base_url") or "").strip().rstrip("/"),
            model=str(raw.get("model") or "").strip(),
            api_key=str(raw.get("api_key") or "").strip(),
            preset=str(raw.get("preset") or "").strip().lower(),
            source="file",
        )
    except Exception:
        return LLMConfig(source="none")


def clear_llm_config() -> bool:
    """Delete saved LLM config file if present. Returns True if a file was removed."""
    cfg_path = llm_config_path()
    if cfg_path.is_file():
        cfg_path.unlink()
        return True
    return False


def resolve_llm_config() -> LLMConfig:
    """
    Resolve active LLM configuration with strict per-endpoint API key binding:
    - Never silently reads generic shell variables like `OPENAI_API_KEY` or `DEEPSEEK_API_KEY`.
    - When a saved config (`llm_config.json`) exists:
      * `offline` / `ollama` keyless presets NEVER inherit `GSV_LLM_API_KEY`.
      * A saved custom/switched `base_url` NEVER attaches an unpaired `GSV_LLM_API_KEY`
        (neither when `GSV_LLM_BASE_URL` is unset nor when it differs from `saved.base_url`).
      * `GSV_LLM_API_KEY` is attached ONLY when `GSV_LLM_BASE_URL` is explicitly set AND
        normalizes identically to the active target `base_url`.
    - When no saved config file exists, explicit `GSV_LLM_BASE_URL` + `GSV_LLM_MODEL` +
      `GSV_LLM_API_KEY` environment variables are used together.
    """
    saved = load_saved_llm_config()
    env_url = os.environ.get("GSV_LLM_BASE_URL", "").strip().rstrip("/")
    env_model = os.environ.get("GSV_LLM_MODEL", "").strip()
    env_key = os.environ.get("GSV_LLM_API_KEY", "").strip()

    if saved.source == "file":
        preset = (saved.preset or "").strip().lower()
        if preset == "offline":
            return LLMConfig(base_url="", model="", api_key="", preset="offline", source="file")
        if preset == "ollama":
            return LLMConfig(
                base_url=saved.base_url,
                model=saved.model or env_model,
                api_key="",
                preset="ollama",
                source="file",
            )
        env_matches_saved = bool(env_url) and (
            _normalize_base_url(env_url) == _normalize_base_url(saved.base_url)
        )
        if env_matches_saved:
            eff_key = saved.api_key or env_key
            eff_model = saved.model or env_model
            src = "env" if (not saved.api_key and env_key) else "file"
            return LLMConfig(
                base_url=saved.base_url,
                model=eff_model,
                api_key=eff_key,
                preset=preset,
                source=src,
            )
        return saved

    if env_url:
        return LLMConfig(
            base_url=env_url,
            model=env_model,
            api_key=env_key,
            preset="",
            source="env",
        )

    return LLMConfig(source="none")


def _chat_completions_url(base_url: str) -> str:
    clean = (base_url or "").strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def _extract_assistant_content(resp_json: dict[str, Any]) -> str:
    choices = resp_json.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                return msg["content"]
            if isinstance(first.get("text"), str):
                return first["text"]
    raise ValueError("LLM response did not contain choices[0].message.content.")


def call_openai_compatible_chat(
    cfg: LLMConfig,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 2400,
    timeout: float = 45.0,
) -> str:
    """POST a standard OpenAI-compatible `/chat/completions` request using Python stdlib `urllib.request`."""
    if not cfg.is_configured():
        raise ValueError("LLM configuration is incomplete (base_url, model, and api_key are required).")

    endpoint = _chat_completions_url(cfg.base_url)
    payload = {
        "model": cfg.model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "guitar-solo-visualizer/0.1",
    }
    preset_lower = (cfg.preset or "").strip().lower()
    if preset_lower == "offline":
        raise ValueError("LLM is set to offline (Zero-AI) mode.")
    if preset_lower == "ollama":
        token = "ollama"
    else:
        token = (cfg.api_key or "").strip() or ("ollama" if cfg.is_local_no_key_endpoint() else "")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        # Never forward raw upstream HTTP error bodies (which may echo Authorization / Bearer tokens!)
        reason = sanitize_error_message(str(exc.reason or "request failed"), api_key=cfg.api_key)
        raise RuntimeError(
            f"LLM HTTP {exc.code} ({reason}) — verify base_url, model, and API key."
        ) from None
    except urllib.error.URLError as exc:
        reason = sanitize_error_message(str(exc.reason), api_key=cfg.api_key)
        raise RuntimeError(f"Cannot reach LLM endpoint ({reason}).") from None

    decoded = raw_bytes.decode("utf-8", errors="replace")
    parsed = json.loads(decoded)
    if not isinstance(parsed, dict):
        raise ValueError("LLM endpoint returned a non-object JSON payload.")
    return _extract_assistant_content(parsed)


def test_llm_connection(cfg: LLMConfig | None = None, *, timeout: float = 15.0) -> tuple[bool, str]:
    """Send a tiny ping completion to verify endpoint connectivity and credentials."""
    active = cfg or resolve_llm_config()
    if not active.is_configured():
        return False, "LLM is not configured (set base_url, model, and api_key first)."
    try:
        reply = call_openai_compatible_chat(
            active,
            [
                {"role": "system", "content": "Reply with the single word OK."},
                {"role": "user", "content": "ping"},
            ],
            temperature=0.0,
            max_tokens=16,
            timeout=timeout,
        )
        safe_reply = sanitize_error_message(reply.strip()[:40] or "OK", api_key=active.api_key)
        return True, f"Connected to {active.model} ({safe_reply})"
    except Exception as exc:
        return False, sanitize_error_message(str(exc), api_key=active.api_key)


def _load_prompt_instructions() -> str:
    """Load `prompts/analysis_prompt.md` when available in repo checkout, else use embedded rules."""
    cand = Path(__file__).resolve().parents[2] / "prompts" / "analysis_prompt.md"
    if cand.is_file():
        txt = cand.read_text(encoding="utf-8")
        # Extract the fenced prompt body if present
        start = txt.find("````markdown")
        end = txt.rfind("````")
        if start != -1 and end > start:
            body = txt[start + len("````markdown") : end].strip()
            body = body.replace("<PASTE tab_summary.txt HERE>", "").strip()
            if body:
                return body
    return _FALLBACK_PROMPT_RULES


def _report_to_canonical_json(song: SongData, report: AnalysisLoadReport) -> str:
    """Serialize a validated `AnalysisLoadReport` into clean canonical analysis.json text."""
    phrases_out = []
    for ph in report.phrases:
        phrases_out.append({
            "bar_start": int(ph.bar_start),
            "bar_end": int(ph.bar_end),
            "backing_chord": ph.b_chord,
            "roman": ph.roman,
            "played_chord": ph.p_chord,
            "played_sub": ph.p_sub,
            "tip_tag": ph.tip_tag,
            "tip_text": ph.tip_text,
            "accent": ph.accent_k,
        })
    obj: dict[str, Any] = {
        "title": report.title or song.title,
        "artist": report.artist or song.artist,
        "key": report.key or song.key_label,
        "phrases": phrases_out,
    }
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def analyze_song_with_llm(
    song: SongData,
    *,
    language: str = "zh",
    llm_cfg: LLMConfig | None = None,
    timeout: float = 45.0,
) -> LLMAnalysisResult:
    """
    Generate validated musical phrase commentary using the configured OpenAI-compatible LLM.
    - Performs 1 automatic self-correction retry if the first response fails schema validation.
    - Gracefully falls back to deterministic Zero-AI phrases if unconfigured, offline, or invalid
      (never crashes and never silently reuses another song's JSON).
    """
    cfg = llm_cfg if llm_cfg is not None else resolve_llm_config()
    if not cfg.is_configured():
        fallback_rep = load_analysis_for_song(song, None, language=language)
        msg = (
            "未配置大模型，已自动降级为离线零 AI 模式（可运行 `gsv config set-llm` 一次配置）。"
            if language == "zh"
            else "No LLM configured; gracefully downgraded to offline Zero-AI mode (run `gsv config set-llm` once to enable)."
        )
        return LLMAnalysisResult(report=fallback_rep, used_llm=False, warning=msg)

    summary = format_tab_summary(song)
    prompt_rules = _load_prompt_instructions()
    lang_note = (
        "请用简洁、准确的简体中文撰写 `played_sub`、`tip_tag`（2–6字）和 `tip_text`（<= 48字）。仅输出合法 JSON。"
        if language == "zh"
        else "Write `played_sub`, `tip_tag` (2-12 chars), and `tip_text` (<= 48 chars) in concise English. Output ONLY valid JSON."
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": prompt_rules},
        {"role": "user", "content": f"{lang_note}\n\nTab summary:\n{summary}"},
    ]

    last_err = ""
    last_raw: str | None = None

    for attempt in range(2):
        try:
            reply = call_openai_compatible_chat(cfg, messages, temperature=0.2, timeout=timeout)
            last_raw = reply
            rep = load_analysis_for_song(song, raw_text=reply, language=language)
            if not rep.used_full_fallback:
                canon_json = _report_to_canonical_json(song, rep)
                return LLMAnalysisResult(
                    report=rep,
                    used_llm=True,
                    model_used=cfg.model,
                    raw_response=reply,
                    analysis_json_text=canon_json,
                    warning=("; ".join(rep.warnings) if rep.warnings else None),
                )
            last_err = "; ".join(rep.warnings) or "empty or invalid phrases array"
            if attempt == 0:
                messages.append({"role": "assistant", "content": reply[:1500]})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous JSON failed validation ({last_err}). "
                        f"Cover bars 1..{max(1, len(song.bars))} and return ONLY a valid JSON object "
                        'with a non-empty "phrases" array.'
                    ),
                })
        except Exception as exc:
            last_err = sanitize_error_message(str(exc), api_key=cfg.api_key)
            if attempt == 0:
                messages.append({
                    "role": "user",
                    "content": (
                        f"Retry: return ONLY a valid JSON object with a non-empty \"phrases\" array "
                        f"for bars 1..{max(1, len(song.bars))}."
                    ),
                })

    fallback_rep = load_analysis_for_song(song, None, language=language)
    safe_err = sanitize_error_message(last_err, api_key=cfg.api_key)
    warn_msg = (
        f"大模型分析失败或返回无效（{safe_err}），已安全降级为离线零 AI 模式，未复用任何历史 JSON。"
        if language == "zh"
        else f"LLM analysis failed or returned invalid JSON ({safe_err}); gracefully downgraded to offline Zero-AI mode."
    )
    return LLMAnalysisResult(
        report=fallback_rep,
        used_llm=False,
        model_used=cfg.model,
        raw_response=None,
        warning=warn_msg,
    )


# Convenience alias
generate_analysis_with_llm = analyze_song_with_llm
