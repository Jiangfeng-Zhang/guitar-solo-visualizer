from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

from guitar_solo_visualizer.cli import main as cli_main
from guitar_solo_visualizer.llm_analyzer import (
    analyze_song_with_llm,
    generate_analysis_with_llm,
    load_saved_llm_config,
    resolve_llm_config,
    sanitize_error_message,
    save_llm_config,
    test_llm_connection as check_llm_connection,
)
from guitar_solo_visualizer.pipeline import create_isolated_job_dir
from guitar_solo_visualizer.parsers.musicxml import parse_musicxml
from guitar_solo_visualizer.web_ui import create_ui_server

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MXML = ROOT / "examples" / "minimal_demo" / "demo_solo.musicxml"


def _start_mock_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[HTTPServer, str]:
    srv = HTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/v1"


def _build_multipart(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[str, bytes]:
    boundary = "----GsvSecurityTestBoundary987654"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    for k, (fname, data, ctype) in files.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def _make_tiny_av(tmp_path: Path, name: str, freq: int = 440) -> tuple[Path, Path]:
    """Create a minimal ~1.5s synthetic MP4 + optional WAV using single-threaded ffmpeg."""
    mp4 = tmp_path / f"{name}.mp4"
    wav = tmp_path / f"{name}_studio.wav"
    env = dict(os.environ)
    env["GSV_FFMPEG_THREADS"] = "2"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-threads",
            "2",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x180:r=15:d=1.5",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=16000:duration=1.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-threads",
            "2",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq + 120}:sample_rate=16000:duration=1.5",
            str(wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    return mp4, wav


# ---------------------------------------------------------------------------
# 1. P0: Cross-provider API key isolation & zero silent ambient env var usage
# ---------------------------------------------------------------------------


def test_cross_provider_key_never_leaks_across_base_url_or_preset(tmp_path, monkeypatch):
    cfg_file = tmp_path / "llm_config.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    seen_headers_a: list[str | None] = []
    seen_headers_b: list[str | None] = []

    class _HandlerA(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            seen_headers_a.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _HandlerB(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            seen_headers_b.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv_a, url_a = _start_mock_server(_HandlerA)
    srv_b, url_b = _start_mock_server(_HandlerB)
    try:
        key_a = "sk-server-a-secret-1111"
        saved_a = save_llm_config(base_url=url_a, model="model-a", api_key=key_a)
        assert saved_a.api_key == key_a
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

        ok_a, _ = check_llm_connection()
        assert ok_a is True
        assert seen_headers_a == [f"Bearer {key_a}"]

        # Switch base_url to Server B with empty api_key -> MUST wipe key_a immediately
        saved_b = save_llm_config(base_url=url_b, model="model-b", api_key="")
        assert saved_b.api_key == ""
        raw_disk = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert raw_disk["api_key"] == ""

        ok_b, _ = check_llm_connection()
        assert ok_b is True
        assert len(seen_headers_b) == 1
        assert key_a not in (seen_headers_b[0] or ""), f"Server A key leaked to Server B: {seen_headers_b}"
        assert seen_headers_b[0] in (None, "Bearer ollama")

        # Also verify via CLI switching from Server A (with key) -> --preset ollama & --preset offline
        save_llm_config(base_url=url_a, model="model-a", api_key=key_a)
        rc = cli_main(["config", "set-llm", "--preset", "ollama"])
        assert rc == 0
        assert load_saved_llm_config().api_key == ""
        assert load_saved_llm_config().preset == "ollama"

        save_llm_config(base_url=url_a, model="model-a", api_key=key_a)
        rc_off = cli_main(["config", "set-llm", "--preset", "offline"])
        assert rc_off == 0
        off_cfg = load_saved_llm_config()
        assert off_cfg.api_key == ""
        assert off_cfg.is_configured() is False

        # Same non-local endpoint & same preset preserves key; changing preset wipes key
        save_llm_config(preset="deepseek", api_key="sk-deepseek-key-2222")
        same_ep = save_llm_config(preset="deepseek", model="deepseek-reasoner", api_key="")
        assert same_ep.api_key == "sk-deepseek-key-2222"
        assert same_ep.model == "deepseek-reasoner"

        diff_preset = save_llm_config(preset="openai", api_key="")
        assert diff_preset.api_key == ""
        assert diff_preset.is_configured() is False

        # Saved config with matching GSV_LLM_BASE_URL inherits GSV_LLM_API_KEY; mismatched URL does NOT
        save_llm_config(base_url=url_a, model="model-a", api_key="")
        monkeypatch.setenv("GSV_LLM_BASE_URL", url_a + "/")
        monkeypatch.setenv("GSV_LLM_API_KEY", key_a)
        assert resolve_llm_config().api_key == key_a
        monkeypatch.setenv("GSV_LLM_BASE_URL", url_b)
        assert resolve_llm_config().api_key == ""
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()


@pytest.mark.parametrize("set_env_base_url", [False, True])
def test_env_gsv_llm_api_key_never_leaks_to_switched_service_b_or_ollama(
    tmp_path, monkeypatch, set_env_base_url
):
    """
    Regression test for strict GSV_LLM_API_KEY endpoint binding:
    With GSV_LLM_API_KEY=key_a (both with GSV_LLM_BASE_URL unset AND set to Server A),
    switching via Web UI or save_llm_config (blank key) to Service B, Ollama pointing to B,
    or Offline MUST deliver key_a to Service B exactly 0 times during test & analysis.
    """
    cfg_file = tmp_path / f"llm_cfg_{int(set_env_base_url)}.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    key_a = "sk-env-secret-provider-a-999999"
    seen_b_headers: list[str | None] = []
    seen_a_count = {"n": 0}

    valid_json_reply = json.dumps({
        "title": "Demo Solo",
        "artist": "Test",
        "key": "G",
        "phrases": [
            {
                "bar_start": 1,
                "bar_end": 4,
                "backing_chord": "G",
                "roman": "I",
                "played_chord": "G",
                "played_sub": "G major",
                "tip_tag": "Demo",
                "tip_text": "Demo phrase.",
                "accent": "cyan",
            }
        ],
    })

    class _HandlerA(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            seen_a_count["n"] += 1
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            body = json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _HandlerB(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            seen_b_headers.append(self.headers.get("Authorization"))
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            content = "OK" if "ping" in raw else valid_json_reply
            body = json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv_a, url_a = _start_mock_server(_HandlerA)
    srv_b, url_b = _start_mock_server(_HandlerB)
    ui_srv = create_ui_server(host="127.0.0.1", port=0, jobs_dir=tmp_path / "jobs")
    ui_port = ui_srv.server_address[1]
    t = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("GSV_LLM_API_KEY", key_a)
        if set_env_base_url:
            monkeypatch.setenv("GSV_LLM_BASE_URL", url_a)
            monkeypatch.setenv("GSV_LLM_MODEL", "model-a")

        base = f"http://127.0.0.1:{ui_port}"
        song = parse_musicxml(SAMPLE_MXML)

        # 1) Switch via Web UI (blank key) to custom Service B -> test connection & run analysis
        req_b = urllib.request.Request(
            f"{base}/api/llm-config",
            data=json.dumps({
                "preset": "custom",
                "base_url": url_b,
                "model": "model-b",
                "api_key": "",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(req_b, timeout=10) as resp:
            d_b = json.loads(resp.read().decode("utf-8"))
        assert d_b["base_url"] == url_b
        assert d_b["api_key_masked"] == ""
        assert resolve_llm_config().api_key == ""
        assert resolve_llm_config().base_url == url_b

        req_test_b = urllib.request.Request(
            f"{base}/api/llm-test",
            data=b"",
            headers={"Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(req_test_b, timeout=10) as resp:
            assert resp.status == 200
        _ = analyze_song_with_llm(song, language="en")

        # 2) Switch via Web UI (blank key) to Ollama pointing to Service B -> test connection & run analysis
        req_ol = urllib.request.Request(
            f"{base}/api/llm-config",
            data=json.dumps({
                "preset": "ollama",
                "base_url": url_b,
                "model": "qwen2.5:14b",
                "api_key": "",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(req_ol, timeout=10) as resp:
            d_ol = json.loads(resp.read().decode("utf-8"))
        assert d_ol["preset"] == "ollama"
        assert d_ol["api_key_masked"] == ""
        assert resolve_llm_config().api_key == ""

        req_test_ol = urllib.request.Request(
            f"{base}/api/llm-test",
            data=b"",
            headers={"Origin": base},
            method="POST",
        )
        with urllib.request.urlopen(req_test_ol, timeout=10) as resp:
            assert resp.status == 200
        _ = analyze_song_with_llm(song, language="en")

        # Assert Service B was actually hit (both test + analysis) and NEVER received key_a!
        assert len(seen_b_headers) >= 4
        leaked_hits = [h for h in seen_b_headers if h and key_a in h]
        assert leaked_hits == [], f"GSV_LLM_API_KEY leaked to Service B: {seen_b_headers}"
        assert seen_a_count["n"] == 0, "UI switch to Service B should not call Server A"

        # 3) Switch to Offline -> must NOT inherit GSV_LLM_API_KEY and must stay unconfigured
        save_llm_config(preset="offline")
        off_cfg = resolve_llm_config()
        assert off_cfg.preset == "offline"
        assert off_cfg.api_key == ""
        assert off_cfg.is_configured() is False
        off_res = analyze_song_with_llm(song, language="en")
        assert off_res.used_llm is False

        # 4) Defense-in-depth in call_openai_compatible_chat: ollama preset NEVER transmits api_key
        from guitar_solo_visualizer.llm_analyzer import LLMConfig, call_openai_compatible_chat
        before_n = len(seen_b_headers)
        call_openai_compatible_chat(
            LLMConfig(base_url=url_b, model="qwen2.5:14b", api_key=key_a, preset="ollama", source="file"),
            [{"role": "user", "content": "ping"}],
        )
        assert len(seen_b_headers) == before_n + 1
        assert seen_b_headers[-1] == "Bearer ollama"
        assert key_a not in (seen_b_headers[-1] or "")
        with pytest.raises(ValueError):
            call_openai_compatible_chat(
                LLMConfig(base_url=url_b, model="m", api_key=key_a, preset="offline", source="file"),
                [{"role": "user", "content": "ping"}],
            )
    finally:
        srv_a.shutdown()
        srv_a.server_close()
        srv_b.shutdown()
        srv_b.server_close()
        ui_srv.shutdown()
        ui_srv.server_close()


def test_generic_provider_env_vars_are_never_auto_read(tmp_path, monkeypatch):
    cfg_file = tmp_path / "missing_llm_config.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-ambient-openai-999999")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ambient-deepseek-888888")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyAmbientGeminiKey777777")

    cfg = resolve_llm_config()
    assert cfg.is_configured() is False
    assert cfg.api_key == ""
    assert cfg.source == "none"

    called = {"count": 0}

    def _forbid_network(*args, **kwargs):
        called["count"] += 1
        raise AssertionError("Unexpected network call when only generic shell env vars are set!")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)
    song = parse_musicxml(SAMPLE_MXML)
    res = analyze_song_with_llm(song, language="en")
    assert res.used_llm is False
    assert called["count"] == 0


def test_web_ui_llm_config_switch_wipes_old_key(tmp_path, monkeypatch):
    cfg_file = tmp_path / "ui_llm_config.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    ui_srv = create_ui_server(host="127.0.0.1", port=0, jobs_dir=tmp_path / "jobs")
    ui_port = ui_srv.server_address[1]
    t = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{ui_port}"
        # Save DeepSeek with secret key
        req1 = urllib.request.Request(
            f"{base}/api/llm-config",
            data=json.dumps({
                "preset": "deepseek",
                "base_url": "https://api.deepseek.com/v1",
                "model": "deepseek-chat",
                "api_key": "sk-ui-secret-provider-a-1234",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=10) as resp:
            d1 = json.loads(resp.read().decode("utf-8"))
        assert d1["configured"] is True
        assert load_saved_llm_config().api_key == "sk-ui-secret-provider-a-1234"

        # Switch to Ollama with empty api_key via Web UI -> MUST wipe old key
        req2 = urllib.request.Request(
            f"{base}/api/llm-config",
            data=json.dumps({
                "preset": "ollama",
                "base_url": "http://127.0.0.1:11434/v1",
                "model": "qwen2.5:14b",
                "api_key": "",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=10) as resp:
            d2 = json.loads(resp.read().decode("utf-8"))
        assert d2["api_key_masked"] == ""
        assert load_saved_llm_config().api_key == ""
    finally:
        ui_srv.shutdown()
        ui_srv.server_close()


# ---------------------------------------------------------------------------
# 2. P1: Complete error & warning sanitization (no plaintext keys or raw bodies)
# ---------------------------------------------------------------------------


def test_error_and_warning_sanitization_blocks_secret_and_raw_body_leak(tmp_path, monkeypatch, capsys):
    cfg_file = tmp_path / "err_llm_config.json"
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(cfg_file))
    for k in ("GSV_LLM_BASE_URL", "GSV_LLM_MODEL", "GSV_LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    secret = "sk-super-secret-leak-777777"
    raw_marker = "RAW_UPSTREAM_INTERNAL_STACK_999"

    class _LeakHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            _ = self.rfile.read(length)
            body = json.dumps({
                "error": {
                    "message": f"Invalid key Bearer {secret} ({secret}) {raw_marker}"
                }
            }).encode("utf-8")
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv, url = _start_mock_server(_LeakHandler)
    ui_srv = create_ui_server(host="127.0.0.1", port=0, jobs_dir=tmp_path / "jobs")
    ui_port = ui_srv.server_address[1]
    t = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t.start()
    try:
        # Direct sanitizer checks
        redacted = sanitize_error_message(
            f"Authorization: Bearer {secret}\napi_key={secret}\nAIzaSyFakeKey1234567890",
            api_key=secret,
        )
        assert secret not in redacted
        assert "AIzaSyFakeKey1234567890" not in redacted

        save_llm_config(base_url=url, model="leak-model", api_key=secret)

        # 1) check_llm_connection
        ok, msg = check_llm_connection()
        assert ok is False
        assert secret not in msg
        assert raw_marker not in msg
        assert "401" in msg

        # 2) analyze_song_with_llm & generate_analysis_with_llm alias
        song = parse_musicxml(SAMPLE_MXML)
        res = generate_analysis_with_llm(song, language="en")
        assert res.used_llm is False
        assert res.warning is not None
        assert secret not in res.warning
        assert raw_marker not in res.warning

        # 3) CLI `gsv config set-llm --test`
        rc = cli_main(["config", "set-llm", "--base-url", url, "--model", "leak-model", "--api-key", secret, "--test"])
        assert rc == 1
        captured = capsys.readouterr()
        combined = captured.out + "\n" + captured.err
        assert secret not in combined
        assert raw_marker not in combined

        # 4) Web UI `POST /api/llm-test`
        req = urllib.request.Request(f"http://127.0.0.1:{ui_port}/api/llm-test", data=b"", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=10)
        assert exc_info.value.code == 400
        err_body = exc_info.value.read().decode("utf-8")
        assert secret not in err_body
        assert raw_marker not in err_body
    finally:
        srv.shutdown()
        srv.server_close()
        ui_srv.shutdown()
        ui_srv.server_close()


# ---------------------------------------------------------------------------
# 3. P1: Web UI preview/song-switch race guard + optional audio reset + 409 check
# ---------------------------------------------------------------------------


def test_web_ui_frontend_js_race_audio_reset_and_i18n_in_node(tmp_path):
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not available on PATH")

    ui_srv = create_ui_server(host="127.0.0.1", port=0, jobs_dir=tmp_path / "jobs")
    ui_port = ui_srv.server_address[1]
    t = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{ui_port}/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
    finally:
        ui_srv.shutdown()
        ui_srv.server_close()

    m = re.search(r"<script>(.*)</script>", html, flags=re.DOTALL)
    assert m is not None
    script_src = m.group(1)

    harness = r"""
const vm = require('vm');
const fs = require('fs');

const elements = {};
function makeEl(id) {
  const cls = new Set();
  const el = {
    id,
    value: '',
    textContent: '',
    innerHTML: '',
    disabled: false,
    src: '',
    href: '',
    download: '',
    listeners: {},
    children: [],
    className: '',
    classList: {
      add: (...xs) => xs.forEach(x => cls.add(x)),
      remove: (...xs) => xs.forEach(x => cls.delete(x)),
      toggle: (x, force) => { if (force === undefined) { cls.has(x) ? cls.delete(x) : cls.add(x); } else if (force) { cls.add(x); } else { cls.delete(x); } },
      contains: (x) => cls.has(x),
    },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); },
    appendChild(child) { this.children.push(child); },
    removeAttribute(attr) { delete this[attr]; },
    click() {},
  };
  return el;
}

const document = {
  documentElement: { lang: 'zh-CN' },
  getElementById(id) {
    if (!elements[id]) elements[id] = makeEl(id);
    return elements[id];
  },
  createElement(tag) { return makeEl(tag + '_' + Math.random()); },
};

// Seed default select values matching HTML
document.getElementById('optQuality').value = '1080p:30';
document.getElementById('optTheme').value = 'dark_souls';
document.getElementById('optLang').value = 'zh';
document.getElementById('optBendStyle').value = 'in_fret_badge';
document.getElementById('optStrLabel').value = 'octave';
document.getElementById('optUseLlm').value = '1';
document.getElementById('optOffsetDelta').value = '0.0';
document.getElementById('llmPreset').value = 'deepseek';

let pendingPreviewResolve = null;
let lastSignal = null;
let alerts = [];

class FakeFormData {
  constructor() { this.entries = []; }
  append(k, v) { this.entries.push([k, v]); }
}
class FakeAbortController {
  constructor() { this.signal = { aborted: false }; }
  abort() { this.signal.aborted = true; }
}

const ctx = {
  document,
  FormData: FakeFormData,
  AbortController: FakeAbortController,
  alert: (msg) => alerts.push(msg),
  setInterval,
  clearInterval,
  Date,
  console,
  fetch: (url, opts = {}) => {
    if (url === '/api/llm-config') {
      return Promise.resolve({ ok: true, json: () => Promise.resolve({ configured: false, preset: '', base_url: '', model: '' }) });
    }
    if (url === '/api/preview') {
      lastSignal = opts.signal;
      return new Promise((resolve) => {
        pendingPreviewResolve = resolve;
      });
    }
    return Promise.resolve({ ok: true, json: () => Promise.resolve({}) });
  },
};

const scriptCode = fs.readFileSync(process.argv[2], 'utf8');
vm.runInNewContext(scriptCode + '\nthis.__state = () => ({ picked, currentJobId, selectionToken, isRendering, uiLang });', ctx);

(async () => {
  // 1) Toggle EN language and verify full UI translation
  ctx.toggleLang();
  if (ctx.__state().uiLang !== 'en') throw new Error('Expected uiLang=en');
  if (!document.getElementById('btnRender').textContent.includes('Render Full MP4')) {
    throw new Error('EN translation missing for btnRender: ' + document.getElementById('btnRender').textContent);
  }

  // 2) Pick Song A + optional studio audio, start Preview A
  ctx.onPickFile('video', { name: 'song_a.mp4', size: 1024 * 1024 });
  ctx.onPickFile('tab', { name: 'song_a.gp', size: 8192 });
  ctx.onPickAudio({ name: 'song_a_studio.wav', size: 204800 });
  if (!ctx.__state().picked.audio) throw new Error('Expected Song A optional audio set');

  const pA = ctx.runPreview();
  if (!lastSignal) throw new Error('Expected AbortController signal on /api/preview');

  // 3) While Song A preview is still in flight, user switches to Song B video!
  ctx.onPickFile('video', { name: 'song_b.mp4', size: 2048 * 1024 });

  // Verify immediate abort, optional audio auto-clear, and buttons re-enabled
  if (!lastSignal.aborted) throw new Error('Song A preview was NOT aborted on Song B switch!');
  if (ctx.__state().picked.audio !== null) throw new Error('Song A optional audio leaked into Song B!');
  if (document.getElementById('btnPreview').disabled !== false) throw new Error('btnPreview remained disabled after switching songs!');
  if (document.getElementById('btnRender').disabled !== false) throw new Error('btnRender remained disabled after switching songs!');
  if (document.getElementById('selectionNotice').classList.contains('hidden')) {
    throw new Error('Expected visible audio reset notice when Song A audio auto-cleared');
  }

  // 4) Even if Song A's slow response resolves AFTER Song B was selected, it MUST be ignored
  pendingPreviewResolve({
    ok: true,
    json: () => Promise.resolve({
      job_id: 'job_song_a_stale',
      sync: { confidence: 'high', audio_offset: 0, drift_ms: 0, correlation_score: 0.9 },
      song_meta: { title: 'Song A', key: 'G', bpm: 120, bars: 8 },
      previews: ['/api/jobs/job_song_a_stale/file/preview_01.png'],
      warnings: [],
    }),
  });
  await pA;

  if (ctx.__state().currentJobId !== null) {
    throw new Error('Stale Song A job_id overwrote Song B state: ' + ctx.__state().currentJobId);
  }
  if (!document.getElementById('previewCard').classList.contains('hidden')) {
    throw new Error('Stale Song A preview card became visible after switching to Song B!');
  }

  // 5) Verify rendering locks file pickers & ignores onPickFile while isRendering=true
  ctx.setBusy(true, 'Rendering...', true);
  if (!ctx.__state().isRendering) throw new Error('Expected isRendering=true');
  if (!document.getElementById('inVideo').disabled || !document.getElementById('inAudio').disabled) {
    throw new Error('File inputs must be disabled while rendering');
  }
  ctx.onPickFile('video', { name: 'song_c_ignored.mp4', size: 999 });
  if (ctx.__state().picked.video.name !== 'song_b.mp4') {
    throw new Error('onPickFile mutated selection during active render!');
  }
  ctx.setBusy(false, 'Done', false);

  // 6) Verify onPickAudio and clearAudio increment selectionToken and clear currentJobId
  const tokBefore = ctx.__state().selectionToken;
  ctx.onPickAudio({ name: 'song_b_studio.wav', size: 1024 });
  if (ctx.__state().selectionToken <= tokBefore) throw new Error('onPickAudio did not bump selectionToken');
  const tokMid = ctx.__state().selectionToken;
  ctx.clearAudio();
  if (ctx.__state().selectionToken <= tokMid || ctx.__state().picked.audio !== null) {
    throw new Error('clearAudio did not clear audio or bump selectionToken');
  }

  console.log('NODE_HARNESS_PASS');
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    script_file = tmp_path / "ui_script.js"
    harness_file = tmp_path / "ui_harness.js"
    script_file.write_text(script_src, encoding="utf-8")
    harness_file.write_text(harness, encoding="utf-8")

    proc = subprocess.run(
        [node_bin, str(harness_file), str(script_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node UI harness failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "NODE_HARNESS_PASS" in proc.stdout


def test_web_ui_backend_rejects_stale_job_id_mismatch_and_isolates_optional_audio(tmp_path):
    mp4_a, wav_a = _make_tiny_av(tmp_path, "song_a", freq=440)
    mp4_b, _ = _make_tiny_av(tmp_path, "song_b", freq=660)
    mxml_bytes = SAMPLE_MXML.read_bytes()

    jobs_root = tmp_path / "jobs"
    ui_srv = create_ui_server(host="127.0.0.1", port=0, jobs_dir=jobs_root)
    ui_port = ui_srv.server_address[1]
    t = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{ui_port}"

        # Upload Song A WITH optional external studio audio
        ct_a, body_a = _build_multipart(
            fields={"theme": "dark_souls", "resolution": "1080p", "fps": "30", "language": "en", "use_llm": "0"},
            files={
                "video": ("song_a.mp4", mp4_a.read_bytes(), "video/mp4"),
                "tab": ("song_a.musicxml", mxml_bytes, "application/xml"),
                "audio": ("song_a_studio.wav", wav_a.read_bytes(), "audio/wav"),
            },
        )
        req_a = urllib.request.Request(f"{base}/api/preview", data=body_a, headers={"Content-Type": ct_a}, method="POST")
        with urllib.request.urlopen(req_a, timeout=60) as resp:
            prev_a = json.loads(resp.read().decode("utf-8"))
        job_a = prev_a["job_id"]
        assert (jobs_root / job_a / "song_a_studio.wav").is_file()

        # Backend MUST reject reusing job_a when client's expected video/tab/audio changed (HTTP 409 Conflict)
        for bad_fields in (
            {"job_id": job_a, "expected_video_name": "song_b.mp4", "expected_tab_name": "song_a.musicxml", "expected_audio_name": "song_a_studio.wav"},
            {"job_id": job_a, "expected_video_name": "song_a.mp4", "expected_tab_name": "song_b.musicxml", "expected_audio_name": "song_a_studio.wav"},
            {"job_id": job_a, "expected_video_name": "song_a.mp4", "expected_tab_name": "song_a.musicxml", "expected_audio_name": ""},
        ):
            ct_bad, body_bad = _build_multipart(fields=bad_fields, files={})
            req_bad = urllib.request.Request(f"{base}/api/render", data=body_bad, headers={"Content-Type": ct_bad}, method="POST")
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_bad, timeout=10)
            assert exc_info.value.code == 409

        # Now preview Song B WITHOUT optional audio -> brand-new isolated job dir with NO song_a_studio.wav
        ct_b, body_b = _build_multipart(
            fields={"theme": "dark_souls", "resolution": "1080p", "fps": "30", "language": "en", "use_llm": "0"},
            files={
                "video": ("song_b.mp4", mp4_b.read_bytes(), "video/mp4"),
                "tab": ("song_b.musicxml", mxml_bytes, "application/xml"),
            },
        )
        req_b = urllib.request.Request(f"{base}/api/preview", data=body_b, headers={"Content-Type": ct_b}, method="POST")
        with urllib.request.urlopen(req_b, timeout=60) as resp:
            prev_b = json.loads(resp.read().decode("utf-8"))
        job_b = prev_b["job_id"]
        assert job_b != job_a
        assert not (jobs_root / job_b / "song_a_studio.wav").exists()
        assert (jobs_root / job_b / "song_b.mp4").is_file()
    finally:
        ui_srv.shutdown()
        ui_srv.server_close()


# ---------------------------------------------------------------------------
# 4. Hardening: Loopback-only binding, Host/Origin CSRF rejection, 0700 job dir
# ---------------------------------------------------------------------------


def test_web_ui_loopback_enforcement_csrf_guards_and_job_dir_permissions(tmp_path, monkeypatch):
    monkeypatch.setenv("GSV_LLM_CONFIG_PATH", str(tmp_path / "csrf_llm_config.json"))
    # Non-loopback host rejected unless allow_remote=True
    with pytest.raises(ValueError, match="non-loopback"):
        create_ui_server(host="0.0.0.0", port=0, jobs_dir=tmp_path / "j1")
    with pytest.raises(ValueError, match="non-loopback"):
        create_ui_server(host="192.168.1.10", port=0, jobs_dir=tmp_path / "j2")

    # Isolated job dir has 0o700 permissions
    job_dir = create_isolated_job_dir(tmp_path / "priv_jobs")
    assert stat.S_IMODE(job_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(job_dir.parent.stat().st_mode) == 0o700

    # Cross-origin Origin / Referer / non-loopback Host rejected with HTTP 403 on write endpoints
    ui_srv = create_ui_server(host="127.0.0.1", port=0, jobs_dir=tmp_path / "jobs")
    ui_port = ui_srv.server_address[1]
    t = threading.Thread(target=ui_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{ui_port}"
        other_port = ui_port + 1 if ui_port < 65530 else ui_port - 1

        # Same-port loopback Origin & Referer MUST succeed (HTTP 200)
        good_requests = [
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{ui_port}"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": f"http://localhost:{ui_port}"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Referer": f"http://127.0.0.1:{ui_port}/"},
                method="POST",
            ),
        ]
        for req in good_requests:
            with urllib.request.urlopen(req, timeout=10) as resp:
                assert resp.status == 200

        # Cross-origin, different loopback port, wrong scheme, opaque null Origin, and mismatched Host MUST return 403
        bad_requests = [
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{other_port}"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": f"http://localhost:{other_port}"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": f"https://127.0.0.1:{ui_port}"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Origin": "null"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Referer": "https://evil.example/csrf"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Referer": f"http://127.0.0.1:{other_port}/page"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                data=b'{"preset":"offline"}',
                headers={"Content-Type": "application/json", "Referer": f"https://127.0.0.1:{ui_port}/"},
                method="POST",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                headers={"Host": "evil.example:8765"},
                method="DELETE",
            ),
            urllib.request.Request(
                f"{base}/api/llm-config",
                headers={"Host": f"127.0.0.1:{other_port}"},
                method="DELETE",
            ),
        ]
        for req in bad_requests:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=10)
            assert exc_info.value.code == 403
    finally:
        ui_srv.shutdown()
        ui_srv.server_close()
