"""Local zero-build single-page Web UI (`gsv ui`) backed purely by Python stdlib `http.server`.

Security & Song-Isolation Guarantees:
- Strictly binds loopback (`127.0.0.1` / `localhost` / `::1`) unless `--allow-remote` is explicitly passed.
- Validates `Host` and `Origin`/`Referer` on all `POST` / `DELETE` requests to prevent CSRF / DNS rebinding.
- Sanitizes all error responses through `sanitize_error_message` (never leaks plaintext API keys or raw upstream bodies).
- Frontend uses monotonic `selectionToken` + `AbortController`, locks inputs while rendering, resets optional audio on
  video/tab changes, and invalidates `currentJobId` on any input change; backend verifies expected filenames on `job_id` reuse.
"""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import re
import threading
import time
import urllib.parse
import webbrowser
from typing import Any

from guitar_solo_visualizer.llm_analyzer import (
    LLM_PRESETS,
    clear_llm_config,
    mask_api_key,
    resolve_llm_config,
    sanitize_error_message,
    save_llm_config,
    test_llm_connection,
)
from guitar_solo_visualizer.pipeline import create_isolated_job_dir, run_auto_pipeline

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
ALLOWED_TAB_EXTS = {".gp", ".gp5", ".gp4", ".gp3", ".musicxml", ".xml", ".mxl"}
ALLOWED_AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg"}
LOOPBACK_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}


def is_loopback_host(host: str | None) -> bool:
    """Return True only when `host` (with optional port or IPv6 brackets) resolves to a loopback address."""
    raw = (host or "").strip()
    if not raw:
        return False
    if raw.lower() in LOOPBACK_HOSTNAMES or raw == "[::1]":
        return True
    try:
        parsed = urllib.parse.urlsplit(f"http://{raw}")
        hn = (parsed.hostname or "").lower()
        return hn in LOOPBACK_HOSTNAMES
    except Exception:
        return False


def _is_same_loopback_origin(raw_url: str | None, expected_port: int) -> bool:
    """Strictly verify full same-origin (scheme == 'http', loopback host, exact port match)."""
    raw = (raw_url or "").strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlsplit(raw)
        if parsed.scheme.lower() != "http":
            return False
        hn = (parsed.hostname or "").lower()
        if hn not in LOOPBACK_HOSTNAMES:
            return False
        port = parsed.port if parsed.port is not None else 80
        return port == int(expected_port)
    except Exception:
        return False


def _safe_filename(raw_name: str, default_name: str) -> str:
    base = Path(raw_name or default_name).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "_", base).strip("._")
    return cleaned or default_name


def parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Lightweight stdlib-only RFC 7578 `multipart/form-data` parser (works on Python 3.10–3.14+)."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type or "", flags=re.IGNORECASE)
    if not m:
        raise ValueError("Missing multipart boundary in Content-Type header.")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delimiter = b"--" + boundary
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}

    chunks = body.split(delimiter)
    for part in chunks[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        elif part.startswith(b"\n"):
            part = part[1:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        elif part.endswith(b"\n"):
            part = part[:-1]

        sep_idx = part.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = part.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        header_raw = part[:sep_idx].decode("utf-8", errors="replace")
        payload = part[sep_idx + sep_len :]
        disp_m = re.search(r"Content-Disposition:\s*form-data;([^\r\n]+)", header_raw, flags=re.IGNORECASE)
        if not disp_m:
            continue
        disp = disp_m.group(1)
        name_m = re.search(r'name="([^"]+)"', disp)
        if not name_m:
            continue
        field_name = name_m.group(1)
        fn_m = re.search(r'filename="([^"]*)"', disp)
        if fn_m is not None:
            filename = fn_m.group(1)
            if filename or payload:
                files[field_name] = (filename, payload)
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")
    return fields, files


class JobRegistry:
    """Thread-safe registry of isolated UI jobs (never shares state across songs)."""

    def __init__(self, base_dir: Path | None = None):
        self.base_dir = base_dir
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create_job(self) -> dict[str, Any]:
        job_dir = create_isolated_job_dir(self.base_dir)
        job_id = job_dir.name
        rec = {
            "job_id": job_id,
            "job_dir": str(job_dir),
            "status": "created",
            "stage": "idle",
            "logs": [],
            "warnings": [],
            "video_path": None,
            "tab_path": None,
            "audio_path": None,
            "video_name": None,
            "tab_name": None,
            "audio_name": None,
            "sync": None,
            "song_meta": None,
            "previews": [],
            "output_mp4": None,
            "output_name": None,
            "used_llm": False,
            "model_used": None,
            "error": None,
            "created_at": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = rec
        return rec

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return dict(rec) if rec is not None else None

    def append_log(self, job_id: str, msg: str) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is not None:
                rec["logs"].append(msg)
                rec["stage"] = msg

    def update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is not None:
                rec.update(kwargs)

    def resolve_job_file(self, job_id: str, rel_name: str) -> Path | None:
        rec = self.get(job_id)
        if rec is None:
            return None
        root = Path(rec["job_dir"]).resolve()
        for cand in (root / rel_name, root / "previews" / rel_name):
            try:
                resolved = cand.resolve()
                resolved.relative_to(root)
                if resolved.is_file():
                    return resolved
            except Exception:
                continue
        return None


_UI_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>guitar-solo-visualizer · Dual-File Studio</title>
  <style>
    :root {
      --bg: #0f1116; --panel: #171a22; --panel-2: #1e2330; --border: #2c3345;
      --text: #eef1f7; --muted: #98a2b8; --gold: #e5b75a; --cyan: #62d4e8;
      --ok: #3ec982; --warn: #f0ad4e; --err: #ee6363; --accent: #4d7cfe;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif;
      background: radial-gradient(circle at top, #181d2a 0%, var(--bg) 55%);
      color: var(--text); min-height: 100vh; line-height: 1.5;
    }
    .wrap { max-width: 1040px; margin: 0 auto; padding: 26px 20px 60px; }
    header { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 20px; flex-wrap: wrap; }
    h1 { font-size: 22px; margin: 0; letter-spacing: 0.3px; }
    .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
    .pill-row { display: flex; gap: 8px; align-items: center; }
    .btn {
      border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
      padding: 9px 15px; border-radius: 10px; font-size: 13px; font-weight: 600;
      cursor: pointer; transition: all 0.15s ease; text-decoration: none;
    }
    .btn:hover:not(:disabled) { border-color: var(--cyan); transform: translateY(-1px); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: linear-gradient(135deg, #d79c38, #e8c166); color: #15120d; border-color: transparent; }
    .btn-accent { background: linear-gradient(135deg, #2d62e8, #4d8cff); color: #fff; border-color: transparent; }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
      padding: 18px 20px; margin-bottom: 16px;
    }
    details > summary { cursor: pointer; font-weight: 600; font-size: 14px; list-style: none; display: flex; justify-content: space-between; align-items: center; }
    details > summary::-webkit-details-marker { display: none; }
    .badge { display: inline-block; font-size: 12px; padding: 2px 9px; border-radius: 999px; font-weight: 600; }
    .b-ok { background: rgba(62,201,130,0.16); color: var(--ok); border: 1px solid rgba(62,201,130,0.4); }
    .b-warn { background: rgba(240,173,78,0.16); color: var(--warn); border: 1px solid rgba(240,173,78,0.4); }
    .b-err { background: rgba(238,99,99,0.16); color: var(--err); border: 1px solid rgba(238,99,99,0.4); }
    .b-muted { background: rgba(152,162,184,0.14); color: var(--muted); border: 1px solid var(--border); }
    .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    @media (max-width: 760px) { .grid2, .grid3 { grid-template-columns: 1fr; } }
    label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
    input, select {
      width: 100%; background: #10131a; color: var(--text); border: 1px solid var(--border);
      border-radius: 9px; padding: 9px 11px; font-size: 13px;
    }
    .dropzone {
      border: 2px dashed #39435a; border-radius: 14px; padding: 26px 16px; text-align: center;
      background: rgba(16,19,26,0.65); cursor: pointer; transition: all 0.15s ease;
    }
    .dropzone.dragover { border-color: var(--gold); background: rgba(229,183,90,0.08); }
    .dropzone.hasfile { border-color: var(--ok); border-style: solid; }
    .dropzone.disabled { opacity: 0.48; pointer-events: none; cursor: not-allowed; }
    .drop-title { font-weight: 700; font-size: 15px; margin-bottom: 4px; }
    .drop-hint { font-size: 12px; color: var(--muted); }
    .drop-file { margin-top: 8px; font-size: 13px; color: var(--cyan); word-break: break-all; }
    .actions { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 14px; }
    .notice { margin-top: 10px; font-size: 12px; color: var(--cyan); }
    .preview-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 14px; }
    .preview-grid img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #000; }
    .logbox {
      background: #0b0d12; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
      color: #c5d0e6; max-height: 180px; overflow-y: auto; white-space: pre-wrap;
    }
    .warnbox {
      background: rgba(240,173,78,0.1); border: 1px solid rgba(240,173,78,0.45);
      color: #ffd79a; padding: 10px 12px; border-radius: 10px; font-size: 13px; margin-top: 10px;
    }
    .video-wrap { display: flex; justify-content: center; margin-top: 14px; }
    video { max-height: 540px; border-radius: 12px; border: 1px solid var(--border); background: #000; }
    .hidden { display: none !important; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>guitar-solo-visualizer</h1>
      <div class="sub" id="subtitle"></div>
    </div>
    <div class="pill-row">
      <button class="btn" id="langToggle" onclick="toggleLang()">EN / 中文</button>
    </div>
  </header>

  <!-- 1. One-time LLM Configuration -->
  <div class="card">
    <details id="llmDetails">
      <summary>
        <span id="lblLlmTitle"></span>
        <span class="badge b-muted" id="llmStatusBadge">...</span>
      </summary>
      <div style="margin-top: 14px;">
        <div class="grid3">
          <div>
            <label id="lblPreset"></label>
            <select id="llmPreset" onchange="applyPreset()">
              <option value="deepseek">DeepSeek (deepseek-chat)</option>
              <option value="openai">OpenAI (gpt-4o-mini)</option>
              <option value="gemini">Gemini (OpenAI Compatible)</option>
              <option value="ollama">Ollama (Local · No Key)</option>
              <option value="offline">Zero-AI Offline</option>
              <option value="custom">Custom Endpoint</option>
            </select>
          </div>
          <div>
            <label id="lblBaseUrl"></label>
            <input id="llmBaseUrl" placeholder="https://api.deepseek.com/v1" />
          </div>
          <div>
            <label id="lblModel"></label>
            <input id="llmModel" placeholder="deepseek-chat" />
          </div>
        </div>
        <div class="grid2" style="margin-top: 10px;">
          <div>
            <label id="lblApiKey"></label>
            <input id="llmApiKey" type="password" placeholder="sk-..." />
          </div>
          <div style="display:flex; align-items:flex-end; gap:8px; flex-wrap:wrap;">
            <button class="btn btn-accent" id="btnSaveLlm" onclick="saveLlm()"></button>
            <button class="btn" id="btnTestLlm" onclick="testLlm()"></button>
            <button class="btn" id="btnClearLlm" onclick="clearLlm()"></button>
          </div>
        </div>
        <div id="llmMsg" style="margin-top:8px; font-size:12px; color:var(--muted);"></div>
      </div>
    </details>
  </div>

  <!-- 2. Dual File Drop Zones -->
  <div class="card">
    <div id="lblDropSection" style="font-weight:700; font-size:15px; margin-bottom:12px;"></div>
    <div class="grid2">
      <div class="dropzone" id="dzVideo" onclick="if(!isRendering) document.getElementById('inVideo').click()">
        <div class="drop-title" id="lblVidTitle"></div>
        <div class="drop-hint" id="lblVidHint"></div>
        <div class="drop-file" id="nameVideo"></div>
        <input id="inVideo" type="file" accept=".mp4,.mov,.mkv,.webm,.m4v" class="hidden" onchange="onPickFile('video', this.files[0])" />
      </div>
      <div class="dropzone" id="dzTab" onclick="if(!isRendering) document.getElementById('inTab').click()">
        <div class="drop-title" id="lblTabTitle"></div>
        <div class="drop-hint" id="lblTabHint"></div>
        <div class="drop-file" id="nameTab"></div>
        <input id="inTab" type="file" accept=".gp,.gp5,.gp4,.gp3,.musicxml,.xml,.mxl" class="hidden" onchange="onPickFile('tab', this.files[0])" />
      </div>
    </div>

    <details style="margin-top:14px;">
      <summary id="lblAdvSummary" style="color:var(--muted); font-size:13px;"></summary>
      <div class="grid3" style="margin-top:12px;">
        <div>
          <label id="lblTheme"></label>
          <select id="optTheme">
            <option value="dark_souls">dark_souls</option>
            <option value="minimal_light">minimal_light</option>
          </select>
        </div>
        <div>
          <label id="lblQuality"></label>
          <select id="optQuality">
            <option value="1080p:30">1080p 30fps (Fast)</option>
            <option value="1080p:60">1080p 60fps</option>
            <option value="2k:60">2K 60fps (Master)</option>
          </select>
        </div>
        <div>
          <label id="lblOutLang"></label>
          <select id="optLang">
            <option value="zh">简体中文</option>
            <option value="en">English</option>
          </select>
        </div>
        <div>
          <label id="lblBendStyle"></label>
          <select id="optBendStyle">
            <option value="in_fret_badge">in_fret_badge</option>
            <option value="original_orb">original_orb</option>
          </select>
        </div>
        <div>
          <label id="lblStrLabel"></label>
          <select id="optStrLabel">
            <option value="octave">E4 B3 G3 D3 A2 E2 (octave)</option>
            <option value="note">E B G D A E (note)</option>
          </select>
        </div>
        <div>
          <label id="lblUseLlm"></label>
          <select id="optUseLlm">
            <option value="1">Auto LLM (Zero-AI fallback)</option>
            <option value="0">Offline Zero-AI Only</option>
          </select>
        </div>
        <div>
          <label id="lblOffsetDelta"></label>
          <div style="display:flex; gap:6px;">
            <button class="btn" type="button" onclick="nudgeOffset(-0.25)">-0.25s</button>
            <input id="optOffsetDelta" type="number" step="0.05" value="0.0" />
            <button class="btn" type="button" onclick="nudgeOffset(0.25)">+0.25s</button>
          </div>
        </div>
        <div>
          <label id="lblOptAudio"></label>
          <div style="display:flex; gap:6px; align-items:center;">
            <input id="inAudio" type="file" accept=".wav,.flac,.mp3,.m4a,.aac,.ogg" onchange="onPickAudio(this.files[0])" />
            <button class="btn" type="button" id="btnClearAudio" onclick="clearAudio()" style="white-space:nowrap;"></button>
          </div>
          <div id="nameAudio" style="font-size:11px; color:var(--muted); margin-top:4px;"></div>
        </div>
        <div>
          <label id="lblTrim"></label>
          <div style="display:flex; gap:6px;">
            <input id="optTrimStart" type="number" step="0.1" placeholder="start" />
            <input id="optTrimEnd" type="number" step="0.1" placeholder="end" />
          </div>
        </div>
      </div>
    </details>

    <div class="actions">
      <button class="btn btn-accent" id="btnPreview" onclick="runPreview()"></button>
      <button class="btn btn-primary" id="btnRender" onclick="runRender()"></button>
      <span id="jobBadge" class="badge b-muted hidden"></span>
    </div>
    <div id="selectionNotice" class="notice hidden"></div>
  </div>

  <!-- 3. Sync Diagnostics & 3-Frame Previews -->
  <div class="card hidden" id="previewCard">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
      <div id="lblPreviewTitle" style="font-weight:700; font-size:15px;"></div>
      <span id="confBadge" class="badge b-muted">-</span>
    </div>
    <div id="syncMetrics" style="font-size:13px; color:var(--muted); margin-top:8px;"></div>
    <div id="syncWarnings" class="warnbox hidden"></div>
    <div class="preview-grid" id="previewGrid"></div>
  </div>

  <!-- 4. Render Progress & Video Player -->
  <div class="card hidden" id="renderCard">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
      <div id="lblRenderTitle" style="font-weight:700; font-size:15px;"></div>
      <a id="downloadLink" class="btn btn-primary hidden" download></a>
    </div>
    <div class="logbox" id="logBox" style="margin-top:10px;"></div>
    <div id="renderWarnings" class="warnbox hidden"></div>
    <div class="video-wrap hidden" id="videoWrap">
      <video id="outVideo" controls playsinline></video>
    </div>
  </div>
</div>

<script>
const PRESETS = __PRESETS_JSON__;
const I18N = {
  zh: {
    subtitle: '一次配好大模型 → 拖入「演奏视频 + 吉他谱」双文件 → 自动对齐、生成解说并出片',
    llmTitle: '1. 大模型一次配置（OpenAI 兼容接口 · 仅存本机私有配置目录）',
    preset: '预设 / Preset',
    baseUrl: 'Base URL',
    model: '模型名称 / Model',
    apiKey: 'API Key（切换服务或地址时会自动清空旧密钥，绝不跨服务复用）',
    saveLlm: '保存配置',
    testLlm: '测试连通',
    clearLlm: '清除配置',
    dropSection: '2. 选择或拖放「演奏视频 + 吉他谱」双文件',
    vidTitle: '演奏视频',
    vidHint: '拖入或点击选择 .mp4 / .mov / .mkv / .webm',
    tabTitle: '吉他谱',
    tabHint: '拖入或点击选择 .gp / .gp5 / .gp4 / .gp3 / .musicxml',
    noneFile: '未选择文件',
    advSummary: '高级选项（独立音轨、主题、分辨率、推弦样式、偏移微调） ▾',
    theme: '主题',
    quality: '画质档位',
    outLang: '画面与解说语言',
    bendStyle: '推弦视觉样式',
    strLabel: '左侧弦名',
    useLlm: '大模型模式',
    offsetDelta: '前奏偏移微调（秒）',
    optAudio: '可选独立音轨（换曲自动重置）',
    clearAudio: '清除',
    trim: '裁切起止（秒，留空自动）',
    btnPreview: 'A. 自动对齐并生成 3 帧预览',
    btnRender: 'B. 一键生成成片 MP4',
    previewTitle: '3. 音画自动对齐诊断与 3 帧预览',
    renderTitle: '4. 成片进度与在线预览',
    download: '下载成片 MP4',
    needTwoFiles: '请先选择或拖入演奏视频和吉他谱两个文件！',
    audioResetNotice: '已自动重置可选外挂音轨，避免跨曲混音。',
    audioChangedNotice: '外挂音轨已更新，已清空旧预览与旧任务，下次预览/渲染将重新对齐。',
    busyPreview: '正在自动对齐并生成 3 帧预览...',
    donePreview: '3 帧预览已生成',
    busyRender: '正在后台生成成片...',
    doneLlm: '成片完成 (LLM: ',
    doneZero: '成片完成 (Zero-AI)',
    errStatus: '出错',
    llmConfigured: '已配置: ',
    llmUnconfigured: '未配置（纯离线零 AI）',
  },
  en: {
    subtitle: 'Configure LLM once -> Drop Performance Video + Guitar Tab -> Auto-Sync, Analyze & Render MP4',
    llmTitle: '1. One-Time LLM Setup (OpenAI Compatible · Stored Privately Outside Repo)',
    preset: 'Provider Preset',
    baseUrl: 'Base URL',
    model: 'Model',
    apiKey: 'API Key (switching provider/URL clears previous key automatically)',
    saveLlm: 'Save Config',
    testLlm: 'Test Connection',
    clearLlm: 'Clear',
    dropSection: '2. Drop or Choose Performance Video + Guitar Tab',
    vidTitle: 'Performance Video',
    vidHint: 'Drop or click to pick .mp4 / .mov / .mkv / .webm',
    tabTitle: 'Guitar Tab',
    tabHint: 'Drop or click to pick .gp / .gp5 / .gp4 / .gp3 / .musicxml',
    noneFile: 'No file selected',
    advSummary: 'Advanced Options (Optional Audio, Theme, Resolution, Bend Style, Offset) ▾',
    theme: 'Theme',
    quality: 'Quality Preset',
    outLang: 'Video & Commentary Language',
    bendStyle: 'Fretboard Bend Style',
    strLabel: 'String Labels',
    useLlm: 'AI Commentary Mode',
    offsetDelta: 'Intro Offset Nudge (sec)',
    optAudio: 'Optional Studio Audio (auto-cleared on song change)',
    clearAudio: 'Clear',
    trim: 'Trim Start / End (sec, optional)',
    btnPreview: 'A. Auto-Sync & 3-Frame Preview',
    btnRender: 'B. Render Full MP4',
    previewTitle: '3. Auto-Sync Diagnostics & 3-Frame Preview',
    renderTitle: '4. Render Progress & Inline Player',
    download: 'Download MP4',
    needTwoFiles: 'Please select or drop both a performance video and a guitar tab first.',
    audioResetNotice: 'Optional studio audio track was automatically cleared to prevent cross-song mixing.',
    audioChangedNotice: 'Optional audio track updated; previous preview & job cleared.',
    busyPreview: 'Auto-aligning and rendering 3 previews...',
    donePreview: '3 previews ready',
    busyRender: 'Rendering final MP4...',
    doneLlm: 'Done (LLM: ',
    doneZero: 'Done (Zero-AI)',
    errStatus: 'Error',
    llmConfigured: 'Configured: ',
    llmUnconfigured: 'Not configured (Offline Zero-AI)',
  },
};

let picked = { video: null, tab: null, audio: null };
let currentJobId = null;
let selectionToken = 0;
let activePreviewAbort = null;
let pollTimer = null;
let isRendering = false;
let uiLang = 'zh';

function T(k) { return (I18N[uiLang] && I18N[uiLang][k]) || I18N.en[k] || k; }

function applyUiLang() {
  document.documentElement.lang = uiLang === 'zh' ? 'zh-CN' : 'en';
  document.getElementById('subtitle').textContent = T('subtitle');
  document.getElementById('lblLlmTitle').textContent = T('llmTitle');
  document.getElementById('lblPreset').textContent = T('preset');
  document.getElementById('lblBaseUrl').textContent = T('baseUrl');
  document.getElementById('lblModel').textContent = T('model');
  document.getElementById('lblApiKey').textContent = T('apiKey');
  document.getElementById('btnSaveLlm').textContent = T('saveLlm');
  document.getElementById('btnTestLlm').textContent = T('testLlm');
  document.getElementById('btnClearLlm').textContent = T('clearLlm');
  document.getElementById('lblDropSection').textContent = T('dropSection');
  document.getElementById('lblVidTitle').textContent = T('vidTitle');
  document.getElementById('lblVidHint').textContent = T('vidHint');
  document.getElementById('lblTabTitle').textContent = T('tabTitle');
  document.getElementById('lblTabHint').textContent = T('tabHint');
  document.getElementById('lblAdvSummary').textContent = T('advSummary');
  document.getElementById('lblTheme').textContent = T('theme');
  document.getElementById('lblQuality').textContent = T('quality');
  document.getElementById('lblOutLang').textContent = T('outLang');
  document.getElementById('lblBendStyle').textContent = T('bendStyle');
  document.getElementById('lblStrLabel').textContent = T('strLabel');
  document.getElementById('lblUseLlm').textContent = T('useLlm');
  document.getElementById('lblOffsetDelta').textContent = T('offsetDelta');
  document.getElementById('lblOptAudio').textContent = T('optAudio');
  document.getElementById('btnClearAudio').textContent = T('clearAudio');
  document.getElementById('lblTrim').textContent = T('trim');
  document.getElementById('btnPreview').textContent = T('btnPreview');
  document.getElementById('btnRender').textContent = T('btnRender');
  document.getElementById('lblPreviewTitle').textContent = T('previewTitle');
  document.getElementById('lblRenderTitle').textContent = T('renderTitle');
  document.getElementById('downloadLink').textContent = T('download');
  if (!picked.video) document.getElementById('nameVideo').textContent = T('noneFile');
  if (!picked.tab) document.getElementById('nameTab').textContent = T('noneFile');
  refreshLlmStatus();
}

function toggleLang() {
  uiLang = uiLang === 'zh' ? 'en' : 'zh';
  document.getElementById('optLang').value = uiLang;
  applyUiLang();
}

function invalidateCurrentSelection(noticeText) {
  selectionToken += 1;
  if (activePreviewAbort) {
    try { activePreviewAbort.abort(); } catch (_) {}
    activePreviewAbort = null;
  }
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  currentJobId = null;
  document.getElementById('btnPreview').disabled = false;
  document.getElementById('btnRender').disabled = false;
  document.getElementById('jobBadge').classList.add('hidden');

  document.getElementById('previewCard').classList.add('hidden');
  document.getElementById('previewGrid').innerHTML = '';
  document.getElementById('syncMetrics').textContent = '';
  document.getElementById('syncWarnings').classList.add('hidden');
  document.getElementById('renderCard').classList.add('hidden');
  document.getElementById('logBox').textContent = '';
  document.getElementById('renderWarnings').classList.add('hidden');
  document.getElementById('videoWrap').classList.add('hidden');
  document.getElementById('outVideo').removeAttribute('src');
  document.getElementById('downloadLink').classList.add('hidden');

  const nEl = document.getElementById('selectionNotice');
  if (noticeText) {
    nEl.textContent = noticeText;
    nEl.classList.remove('hidden');
  } else {
    nEl.textContent = '';
    nEl.classList.add('hidden');
  }
}

function setupDrop(dzId, kind) {
  const el = document.getElementById(dzId);
  ['dragenter', 'dragover'].forEach(ev => el.addEventListener(ev, e => {
    e.preventDefault();
    if (!isRendering) el.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach(ev => el.addEventListener(ev, e => {
    e.preventDefault();
    el.classList.remove('dragover');
  }));
  el.addEventListener('drop', e => {
    if (isRendering) return;
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) onPickFile(kind, f);
  });
}
setupDrop('dzVideo', 'video');
setupDrop('dzTab', 'tab');

function onPickFile(kind, file) {
  if (!file || isRendering) return;
  picked[kind] = file;
  const dz = document.getElementById(kind === 'video' ? 'dzVideo' : 'dzTab');
  const nm = document.getElementById(kind === 'video' ? 'nameVideo' : 'nameTab');
  dz.classList.add('hasfile');
  nm.textContent = file.name + ' (' + (file.size / (1024*1024)).toFixed(2) + ' MB)';

  // Auto-clear optional studio audio whenever video or tab changes so Song A audio NEVER bleeds into Song B!
  const audioIn = document.getElementById('inAudio');
  let notice = '';
  if (picked.audio || (audioIn && audioIn.value)) {
    picked.audio = null;
    if (audioIn) audioIn.value = '';
    document.getElementById('nameAudio').textContent = '';
    notice = T('audioResetNotice');
  }
  invalidateCurrentSelection(notice);
}

function onPickAudio(file) {
  if (isRendering) return;
  picked.audio = file || null;
  document.getElementById('nameAudio').textContent = file ? file.name : '';
  invalidateCurrentSelection(T('audioChangedNotice'));
}

function clearAudio() {
  if (isRendering) return;
  picked.audio = null;
  document.getElementById('inAudio').value = '';
  document.getElementById('nameAudio').textContent = '';
  invalidateCurrentSelection(T('audioChangedNotice'));
}

function nudgeOffset(delta) {
  const el = document.getElementById('optOffsetDelta');
  el.value = (parseFloat(el.value || '0') + delta).toFixed(2);
}

function applyPreset() {
  const p = document.getElementById('llmPreset').value;
  if (p === 'offline') {
    document.getElementById('llmBaseUrl').value = '';
    document.getElementById('llmModel').value = '';
    document.getElementById('llmApiKey').value = '';
  } else if (PRESETS[p]) {
    document.getElementById('llmBaseUrl').value = PRESETS[p].base_url;
    document.getElementById('llmModel').value = PRESETS[p].model;
    document.getElementById('llmApiKey').value = '';
  }
}

async function refreshLlmStatus() {
  try {
    const r = await fetch('/api/llm-config');
    const d = await r.json();
    const badge = document.getElementById('llmStatusBadge');
    if (d.configured) {
      badge.className = 'badge b-ok';
      badge.textContent = T('llmConfigured') + d.model + (d.api_key_masked ? ' (' + d.api_key_masked + ')' : ' (Local)');
    } else {
      badge.className = 'badge b-warn';
      badge.textContent = T('llmUnconfigured');
    }
    if (d.preset) document.getElementById('llmPreset').value = d.preset;
    if (d.base_url !== undefined) document.getElementById('llmBaseUrl').value = d.base_url || '';
    if (d.model !== undefined) document.getElementById('llmModel').value = d.model || '';
  } catch (_) {}
}

async function saveLlm() {
  const body = {
    preset: document.getElementById('llmPreset').value,
    base_url: document.getElementById('llmBaseUrl').value.trim(),
    model: document.getElementById('llmModel').value.trim(),
    api_key: document.getElementById('llmApiKey').value.trim(),
  };
  const r = await fetch('/api/llm-config', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await r.json();
  document.getElementById('llmMsg').textContent = r.ok ? (d.configured ? ('Saved: ' + d.model) : 'Offline Zero-AI mode saved.') : ('Error: ' + d.error);
  document.getElementById('llmApiKey').value = '';
  refreshLlmStatus();
}

async function testLlm() {
  document.getElementById('llmMsg').textContent = 'Testing...';
  const r = await fetch('/api/llm-test', { method: 'POST' });
  const d = await r.json();
  document.getElementById('llmMsg').textContent = (d.ok ? 'OK: ' : 'Error: ') + d.message;
}

async function clearLlm() {
  await fetch('/api/llm-config', { method: 'DELETE' });
  document.getElementById('llmApiKey').value = '';
  document.getElementById('llmMsg').textContent = 'Cleared.';
  refreshLlmStatus();
}

function buildForm(includeJobId) {
  const fd = new FormData();
  if (includeJobId && currentJobId) {
    fd.append('job_id', currentJobId);
    if (picked.video) fd.append('expected_video_name', picked.video.name);
    if (picked.tab) fd.append('expected_tab_name', picked.tab.name);
    fd.append('expected_audio_name', picked.audio ? picked.audio.name : '');
  } else {
    if (!picked.video || !picked.tab) {
      alert(T('needTwoFiles'));
      return null;
    }
    fd.append('video', picked.video);
    fd.append('tab', picked.tab);
    if (picked.audio) fd.append('audio', picked.audio);
  }
  const [res, fps] = document.getElementById('optQuality').value.split(':');
  fd.append('theme', document.getElementById('optTheme').value);
  fd.append('resolution', res);
  fd.append('fps', fps);
  fd.append('language', document.getElementById('optLang').value);
  fd.append('bend_style', document.getElementById('optBendStyle').value);
  fd.append('string_label_mode', document.getElementById('optStrLabel').value);
  fd.append('use_llm', document.getElementById('optUseLlm').value);
  fd.append('audio_offset_delta', document.getElementById('optOffsetDelta').value || '0');
  const ts = document.getElementById('optTrimStart').value.trim();
  const te = document.getElementById('optTrimEnd').value.trim();
  if (ts !== '') fd.append('trim_start', ts);
  if (te !== '') fd.append('trim_end', te);
  return fd;
}

function setBusy(busy, label, lockInputs) {
  document.getElementById('btnPreview').disabled = busy;
  document.getElementById('btnRender').disabled = busy;
  isRendering = Boolean(lockInputs);
  ['dzVideo', 'dzTab'].forEach(id => document.getElementById(id).classList.toggle('disabled', isRendering));
  ['inVideo', 'inTab', 'inAudio', 'btnClearAudio'].forEach(id => { document.getElementById(id).disabled = isRendering; });
  const jb = document.getElementById('jobBadge');
  jb.classList.remove('hidden');
  jb.className = 'badge ' + (busy ? 'b-warn' : 'b-ok');
  jb.textContent = label;
}

function renderSyncBox(data) {
  const card = document.getElementById('previewCard');
  card.classList.remove('hidden');
  const s = data.sync;
  const badge = document.getElementById('confBadge');
  const cmap = { high: ['b-ok', 'HIGH'], medium: ['b-warn', 'MEDIUM'], low: ['b-err', 'LOW'] };
  const [cls, txt] = cmap[s.confidence] || ['b-muted', s.confidence];
  badge.className = 'badge ' + cls;
  badge.textContent = (uiLang === 'zh' ? '同步置信度: ' : 'Sync Confidence: ') + txt;

  const meta = data.song_meta || {};
  document.getElementById('syncMetrics').textContent =
    `${meta.title || '-'} (Key ${meta.key || '-'}, ${meta.bpm || '-'} BPM, ${meta.bars || 0} bars) | ` +
    `offset=${s.audio_offset}s | drift=${s.drift_ms}ms | corr=${s.correlation_score}` +
    (s.trim_end ? ` | trim_end=${s.trim_end}s` : '');

  const wb = document.getElementById('syncWarnings');
  if (data.warnings && data.warnings.length) {
    wb.classList.remove('hidden');
    wb.textContent = data.warnings.join('\n');
  } else {
    wb.classList.add('hidden');
  }

  const grid = document.getElementById('previewGrid');
  grid.innerHTML = '';
  (data.previews || []).forEach(url => {
    const img = document.createElement('img');
    img.src = url + '?t=' + Date.now();
    grid.appendChild(img);
  });
}

async function runPreview() {
  const fd = buildForm(false);
  if (!fd) return;
  const myToken = selectionToken;
  if (activePreviewAbort) {
    try { activePreviewAbort.abort(); } catch (_) {}
  }
  const ctrl = new AbortController();
  activePreviewAbort = ctrl;

  setBusy(true, T('busyPreview'), false);
  try {
    const r = await fetch('/api/preview', { method: 'POST', body: fd, signal: ctrl.signal });
    const d = await r.json();
    // Stale-response guard: if user switched songs while preview was in-flight, drop this response completely!
    if (myToken !== selectionToken) return;
    if (!r.ok) throw new Error(d.error || 'Preview failed');
    currentJobId = d.job_id;
    renderSyncBox(d);
    setBusy(false, T('donePreview'), false);
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (myToken !== selectionToken) return;
    alert('Preview error: ' + err.message);
    setBusy(false, T('errStatus'), false);
  } finally {
    if (activePreviewAbort === ctrl) activePreviewAbort = null;
  }
}

async function runRender() {
  const reuse = Boolean(currentJobId);
  const fd = buildForm(reuse);
  if (!fd) return;
  const myToken = selectionToken;
  setBusy(true, T('busyRender'), true);
  document.getElementById('renderCard').classList.remove('hidden');
  document.getElementById('videoWrap').classList.add('hidden');
  document.getElementById('downloadLink').classList.add('hidden');
  document.getElementById('logBox').textContent = 'Submitting job...\n';

  try {
    const r = await fetch('/api/render', { method: 'POST', body: fd });
    const d = await r.json();
    if (myToken !== selectionToken) return;
    if (!r.ok) throw new Error(d.error || 'Render failed');
    currentJobId = d.job_id;
    pollJob(currentJobId, myToken);
  } catch (err) {
    if (myToken !== selectionToken) return;
    alert('Render error: ' + err.message);
    setBusy(false, T('errStatus'), false);
  }
}

function pollJob(jobId, myToken) {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    if (myToken !== selectionToken) {
      clearInterval(pollTimer);
      pollTimer = null;
      return;
    }
    const r = await fetch('/api/jobs/' + encodeURIComponent(jobId));
    const d = await r.json();
    if (myToken !== selectionToken) return;
    document.getElementById('logBox').textContent = (d.logs || []).join('\n');
    if (d.sync) renderSyncBox(d);
    if (d.status === 'done') {
      clearInterval(pollTimer);
      pollTimer = null;
      setBusy(false, d.used_llm ? (T('doneLlm') + d.model_used + ')') : T('doneZero'), false);
      const rw = document.getElementById('renderWarnings');
      if (d.warnings && d.warnings.length) {
        rw.classList.remove('hidden');
        rw.textContent = d.warnings.join('\n');
      } else {
        rw.classList.add('hidden');
      }
      if (d.output_url) {
        const vw = document.getElementById('videoWrap');
        const vid = document.getElementById('outVideo');
        vid.src = d.output_url + '?t=' + Date.now();
        vw.classList.remove('hidden');
        const dl = document.getElementById('downloadLink');
        dl.href = d.output_url;
        dl.download = d.output_name || 'solo_analysis.mp4';
        dl.classList.remove('hidden');
      }
    } else if (d.status === 'error') {
      clearInterval(pollTimer);
      pollTimer = null;
      setBusy(false, T('errStatus'), false);
      document.getElementById('logBox').textContent += '\nERROR: ' + (d.error || 'Unknown error');
    }
  }, 1000);
}

applyPreset();
applyUiLang();
</script>
</body>
</html>
"""


def create_ui_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    jobs_dir: Path | None = None,
    allow_remote: bool = False,
) -> ThreadingHTTPServer:
    """Create the local HTTP server for `gsv ui` (loopback-only unless `allow_remote=True`)."""
    if (not allow_remote) and (not is_loopback_host(host)):
        raise ValueError(
            f"Refusing to bind non-loopback host '{host}' without explicit --allow-remote flag. "
            "Use --host 127.0.0.1 (default) for safe local operation."
        )

    registry = JobRegistry(base_dir=jobs_dir)
    page_bytes = _UI_HTML.replace("__PRESETS_JSON__", json.dumps(LLM_PRESETS, ensure_ascii=False)).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _check_loopback_write_headers(self) -> bool:
            if allow_remote:
                return True
            expected_port = int(self.server.server_port)
            host_hdr = (self.headers.get("Host") or "").strip()
            if host_hdr:
                if not _is_same_loopback_origin(f"http://{host_hdr}", expected_port):
                    self._send_json(
                        {"error": "Forbidden: non-loopback or mismatched-port Host header."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
            origin_hdr = self.headers.get("Origin")
            if origin_hdr is not None:
                if not _is_same_loopback_origin(origin_hdr, expected_port):
                    self._send_json(
                        {"error": "Forbidden: cross-origin write request rejected."},
                        status=HTTPStatus.FORBIDDEN,
                    )
                    return False
            else:
                ref_hdr = self.headers.get("Referer")
                if ref_hdr is not None:
                    if not _is_same_loopback_origin(ref_hdr, expected_port):
                        self._send_json(
                            {"error": "Forbidden: cross-origin referer rejected."},
                            status=HTTPStatus.FORBIDDEN,
                        )
                        return False
            return True

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or "0")
            if length < 0:
                return b""
            return self.rfile.read(length)

        def _serialize_job(self, rec: dict[str, Any]) -> dict[str, Any]:
            jid = rec["job_id"]
            previews = [f"/api/jobs/{jid}/file/{Path(p).name}" for p in (rec.get("previews") or [])]
            out_url = f"/api/jobs/{jid}/file/{rec['output_name']}" if rec.get("output_name") else None
            return {
                "job_id": jid,
                "status": rec["status"],
                "stage": rec["stage"],
                "logs": rec["logs"],
                "warnings": rec["warnings"],
                "sync": rec["sync"],
                "song_meta": rec["song_meta"],
                "previews": previews,
                "output_url": out_url,
                "output_name": rec.get("output_name"),
                "used_llm": rec.get("used_llm", False),
                "model_used": rec.get("model_used"),
                "error": rec.get("error"),
            }

        def _prepare_job_inputs(self, fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> dict[str, Any]:
            req_job_id = (fields.get("job_id") or "").strip()
            if req_job_id:
                existing = registry.get(req_job_id)
                if existing is None or not existing.get("video_path") or not existing.get("tab_path"):
                    raise LookupError("Unknown or expired job_id; please upload files again.")
                # Cross-song race protection: verify expected filenames match the stored job!
                exp_v = (fields.get("expected_video_name") or "").strip()
                exp_t = (fields.get("expected_tab_name") or "").strip()
                if exp_v and _safe_filename(exp_v, "input_video.mp4") != existing.get("video_name"):
                    raise PermissionError("Stale job_id video mismatch; please re-run preview or upload current files.")
                if exp_t and _safe_filename(exp_t, "input_tab.gp") != existing.get("tab_name"):
                    raise PermissionError("Stale job_id tab mismatch; please re-run preview or upload current files.")
                if "expected_audio_name" in fields:
                    exp_a_raw = (fields.get("expected_audio_name") or "").strip()
                    exp_a = _safe_filename(exp_a_raw, "input_audio.wav") if exp_a_raw else None
                    if exp_a != existing.get("audio_name"):
                        raise PermissionError("Stale job_id optional audio mismatch; please re-run preview.")
                return existing

            if "video" not in files or "tab" not in files:
                raise ValueError("Both 'video' and 'tab' files are required.")

            rec = registry.create_job()
            job_dir = Path(rec["job_dir"])

            v_name, v_bytes = files["video"]
            t_name, t_bytes = files["tab"]
            v_safe = _safe_filename(v_name, "input_video.mp4")
            t_safe = _safe_filename(t_name, "input_tab.gp")
            if Path(v_safe).suffix.lower() not in ALLOWED_VIDEO_EXTS:
                raise ValueError(f"Unsupported video extension: {v_safe}")
            if Path(t_safe).suffix.lower() not in ALLOWED_TAB_EXTS:
                raise ValueError(f"Unsupported tab extension: {t_safe}")

            v_path = job_dir / v_safe
            t_path = job_dir / t_safe
            v_path.write_bytes(v_bytes)
            t_path.write_bytes(t_bytes)

            a_path: Path | None = None
            a_safe: str | None = None
            if "audio" in files and files["audio"][1]:
                a_name, a_bytes = files["audio"]
                a_safe = _safe_filename(a_name, "input_audio.wav")
                if Path(a_safe).suffix.lower() not in ALLOWED_AUDIO_EXTS:
                    raise ValueError(f"Unsupported audio extension: {a_safe}")
                a_path = job_dir / a_safe
                a_path.write_bytes(a_bytes)

            registry.update(
                rec["job_id"],
                video_path=str(v_path),
                tab_path=str(t_path),
                audio_path=str(a_path) if a_path else None,
                video_name=v_safe,
                tab_name=t_safe,
                audio_name=a_safe,
            )
            return registry.get(rec["job_id"]) or rec

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if path == "/api/llm-config":
                cfg = resolve_llm_config()
                self._send_json({
                    "configured": cfg.is_configured(),
                    "preset": cfg.preset,
                    "base_url": cfg.base_url,
                    "model": cfg.model,
                    "api_key_masked": mask_api_key(cfg.api_key),
                    "source": cfg.source,
                })
                return

            m_file = re.fullmatch(r"/api/jobs/([A-Za-z0-9_\-]+)/file/([^/]+)", path)
            if m_file:
                jid, fname = m_file.group(1), urllib.parse.unquote(m_file.group(2))
                fpath = registry.resolve_job_file(jid, fname)
                if fpath is None:
                    self._send_json({"error": "File not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                ctype = mimetypes.guess_type(str(fpath))[0] or "application/octet-stream"
                data = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

            m_job = re.fullmatch(r"/api/jobs/([A-Za-z0-9_\-]+)", path)
            if m_job:
                rec = registry.get(m_job.group(1))
                if rec is None:
                    self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json(self._serialize_job(rec))
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_DELETE(self) -> None:
            if not self._check_loopback_write_headers():
                return
            if self.path == "/api/llm-config":
                removed = clear_llm_config()
                self._send_json({"ok": True, "removed": removed})
                return
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._check_loopback_write_headers():
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                if path == "/api/llm-config":
                    raw = json.loads(self._read_body().decode("utf-8") or "{}")
                    saved = save_llm_config(
                        preset=raw.get("preset"),
                        base_url=raw.get("base_url"),
                        model=raw.get("model"),
                        api_key=raw.get("api_key"),
                        keep_existing_key=not bool((raw.get("api_key") or "").strip()),
                    )
                    self._send_json({
                        "ok": True,
                        "configured": saved.is_configured(),
                        "preset": saved.preset,
                        "model": saved.model,
                        "base_url": saved.base_url,
                        "api_key_masked": mask_api_key(saved.api_key),
                    })
                    return

                if path == "/api/llm-test":
                    ok, msg = test_llm_connection()
                    safe_msg = sanitize_error_message(msg, api_key=resolve_llm_config().api_key)
                    self._send_json({"ok": ok, "message": safe_msg}, status=HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST)
                    return

                if path in ("/api/preview", "/api/render"):
                    ctype = self.headers.get("Content-Type", "")
                    fields, files = parse_multipart_form(ctype, self._read_body())
                    rec = self._prepare_job_inputs(fields, files)
                    jid = rec["job_id"]

                    theme = fields.get("theme", "dark_souls")
                    resolution = fields.get("resolution", "1080p")
                    fps = int(fields.get("fps", "30"))
                    language = fields.get("language", "zh")
                    bend_style = fields.get("bend_style", "in_fret_badge")
                    string_label_mode = fields.get("string_label_mode", "octave")
                    use_llm = fields.get("use_llm", "1") not in ("0", "false", "False")
                    offset_delta = float(fields.get("audio_offset_delta", "0") or "0")
                    trim_start = float(fields["trim_start"]) if fields.get("trim_start") else 0.0
                    trim_end = float(fields["trim_end"]) if fields.get("trim_end") else None
                    live_badge = fields.get("live_badge", "LIVE")

                    if path == "/api/preview":
                        registry.update(jid, status="previewing", error=None, logs=[])
                        res = run_auto_pipeline(
                            video=rec["video_path"],
                            tab=rec["tab_path"],
                            audio=rec["audio_path"],
                            job_dir=rec["job_dir"],
                            theme=theme,
                            resolution=resolution,
                            fps=fps,
                            language=language,
                            live_badge=live_badge,
                            bend_style=bend_style,
                            string_label_mode=string_label_mode,
                            workers=1,
                            use_llm=False,
                            audio_offset_delta=offset_delta,
                            trim_start=trim_start,
                            trim_end=trim_end,
                            preview_only=True,
                            preview_count=3,
                            log_cb=lambda m: registry.append_log(jid, m),
                        )
                        registry.update(
                            jid,
                            status="preview_ready",
                            sync=res.sync.to_dict(),
                            song_meta=res.song_meta,
                            previews=[str(p) for p in res.preview_paths],
                            warnings=res.warnings,
                        )
                        self._send_json(self._serialize_job(registry.get(jid) or rec))
                        return

                    registry.update(jid, status="rendering", error=None, logs=[], output_mp4=None, output_name=None)

                    def _worker() -> None:
                        try:
                            res = run_auto_pipeline(
                                video=rec["video_path"],
                                tab=rec["tab_path"],
                                audio=rec["audio_path"],
                                job_dir=rec["job_dir"],
                                theme=theme,
                                resolution=resolution,
                                fps=fps,
                                language=language,
                                live_badge=live_badge,
                                bend_style=bend_style,
                                string_label_mode=string_label_mode,
                                workers=1,
                                use_llm=use_llm,
                                audio_offset_delta=offset_delta,
                                trim_start=trim_start,
                                trim_end=trim_end,
                                preview_only=False,
                                log_cb=lambda m: registry.append_log(jid, m),
                            )
                            safe_warns = [
                                sanitize_error_message(w, api_key=resolve_llm_config().api_key)
                                for w in res.warnings
                            ]
                            registry.update(
                                jid,
                                status="done",
                                sync=res.sync.to_dict(),
                                song_meta=res.song_meta,
                                output_mp4=str(res.output_mp4) if res.output_mp4 else None,
                                output_name=res.output_mp4.name if res.output_mp4 else None,
                                used_llm=res.used_llm,
                                model_used=res.model_used,
                                warnings=safe_warns,
                            )
                        except Exception as exc:
                            safe_err = sanitize_error_message(str(exc), api_key=resolve_llm_config().api_key)
                            registry.update(jid, status="error", error=safe_err)

                    threading.Thread(target=_worker, daemon=True).start()
                    self._send_json(self._serialize_job(registry.get(jid) or rec), status=HTTPStatus.ACCEPTED)
                    return

                self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            except PermissionError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.CONFLICT)
            except Exception as exc:
                safe_err = sanitize_error_message(str(exc), api_key=resolve_llm_config().api_key)
                self._send_json({"error": safe_err}, status=HTTPStatus.BAD_REQUEST)

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    return server


def serve_ui(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    open_browser: bool = True,
    allow_remote: bool = False,
) -> int:
    """Run the local single-page Web UI until Ctrl+C."""
    server = create_ui_server(host=host, port=port, allow_remote=allow_remote)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"guitar-solo-visualizer local UI running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
