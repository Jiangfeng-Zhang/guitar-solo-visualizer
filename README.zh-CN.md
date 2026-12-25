# guitar-solo-visualizer

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/FFmpeg-Required-007808.svg)](https://ffmpeg.org/)
[![Zero AI Required](https://img.shields.io/badge/AI%20Dependency-%E9%9B%B6%E4%BE%9D%E8%B5%96%E5%8F%AF%E5%87%BA%E7%89%87-2A52CE.svg)](#3-分钟上手)

**[English](./README.md)** | **简体中文**

一个确定性的 Python 开源电吉他动态谱分析视频引擎（默认 **1080p30 快速试跑**，支持 **原生 2K 60fps 精出母版**）——集 2x 超采样滚动六线谱（TAB）、实时和弦与落音三联卡、居中实拍演奏画面与物理驱动动态指板于一体。

**一次配好大模型（或纯离线零 AI）→ 只需拖入「演奏视频 + 吉他谱」两个文件，即可自动完成解析、音画对齐、解说生成与成片渲染，免手写 JSON / 时间段 / 改脚本。**

---

## 3 分钟上手

### 1. 安装（需 Python 3.10+ 与 FFmpeg）

```bash
git clone https://github.com/Jiangfeng-Zhang/guitar-solo-visualizer.git
cd guitar-solo-visualizer
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
gsv doctor
```

*（需解析旧版 `.gp3`/`.gp4`/`.gp5` 可安装 `pip install -e '.[gp5]'`；FFmpeg 安装：`brew install ffmpeg` / `sudo apt install ffmpeg` / `winget install Gyan.FFmpeg`。）*

### 2. 启动本地双文件拖放工作台（`gsv ui`，推荐）

```bash
gsv ui
```

自动打开本地 `http://127.0.0.1:8765`（默认仅绑定本机回环，纯 Python 标准库、零 Node/前端打包依赖）：
1. **模型一次显式配置（可选）**：选择预设（`DeepSeek` / `OpenAI` / `Gemini` / 本地 `Ollama` / `Zero-AI Offline`）并保存——密钥仅存本机私有目录 `~/.config/guitar-solo-visualizer/llm_config.json`（`0600` 权限，绝不入仓；未显式配置时不静默读取通用环境变量、绝对零外联），也可在界面直接选择「纯离线零 AI 模式」。
2. **拖入双文件**：槽位 1 拖入**演奏视频**（`.mp4/.mov/.mkv`），槽位 2 拖入**吉他谱**（`.gp/.gp5/.musicxml`）。
3. **两步安心出片**：先点 **「A. 自动对齐并生成 3 帧预览」** 核对同步置信度、前奏偏移、漂移预警与 3 张预览帧，确认无误再点 **「B. 一键生成成片 MP4」**，页面内直接播放与下载成品！

### 3. 或用一条命令行自动出片（`gsv auto`）

```bash
# 可选一次显式配置 OpenAI 兼容大模型（也可随时传 --no-llm 纯离线零 AI 运行）
gsv config set-llm --preset deepseek --api-key "<YOUR_API_KEY>"

# 推荐第一步：先看 3 帧自动对齐预览与置信度诊断，确认无误再全片渲染
gsv auto --video solo.mp4 --tab solo.gp --preview-only

# 第二步：一键渲染 1080p30 成片（精出母版加 --resolution 2k --fps 60；离线零 AI 加 --no-llm）
gsv auto --video solo.mp4 --tab solo.gp --lang zh -o output/solo_analysis.mp4

# 用仓内零版权示例包 10 秒体验零 AI 自动出片
gsv auto --video examples/minimal_demo/demo_video.mp4 --tab examples/minimal_demo/demo_solo.gp --no-llm --live-badge DEMO -o output/demo_1080p30.mp4
```

---

## 成品效果展示（Showcase）

> **授权展示致谢（Authorized Showcase）**：以下动图与关键帧节选自 **糖佬（Tanglao）** 授权用于本项目 README 展示的真实 2K 60fps 成品（《空耳 Solo 分析》与《Emotive Ballad》），展示「暗魂月光与余烬（`dark_souls`）」与「极简钴蓝清爽（`minimal_light`）」双主题、物理推揉弦、实时和弦音层与双手点弦星图。

<table>
  <tr>
    <th align="center">《空耳 Solo 分析》暗魂主题（动图）</th>
    <th align="center">《Emotive Ballad》推揉弦高光（动图）</th>
  </tr>
  <tr>
    <td align="center"><img src="./docs/assets/showcase/konger_dark_showcase.gif" alt="空耳 Solo 暗魂主题动图" width="360" /></td>
    <td align="center"><img src="./docs/assets/showcase/emotive_ballad_showcase.gif" alt="Emotive Ballad 推揉弦动图" width="360" /></td>
  </tr>
</table>

<table>
  <tr>
    <th align="center"><code>dark_souls</code>（物理推弦与同品目标微标）</th>
    <th align="center"><code>minimal_light</code>（极简清爽 · 双手点弦星图）</th>
    <th align="center"><code>dark_souls</code>（高把位连续全推高潮）</th>
  </tr>
  <tr>
    <td align="center"><img src="./docs/assets/showcase/konger_dark_keyframe.png" alt="暗魂关键帧" width="260" /></td>
    <td align="center"><img src="./docs/assets/showcase/konger_light_keyframe.png" alt="极简清爽关键帧" width="260" /></td>
    <td align="center"><img src="./docs/assets/showcase/emotive_ballad_keyframe.png" alt="Emotive Ballad 关键帧" width="260" /></td>
  </tr>
</table>

> **展示素材「仅供展示」独立声明（不适用 MIT 许可）**：上述 5 份展示素材（`emotive_ballad_showcase.gif`、`emotive_ballad_keyframe.png`、`konger_dark_showcase.gif`、`konger_dark_keyframe.png`、`konger_light_keyframe.png`）仅获授权用于本项目效果展示；其著作权、表演者权、肖像权及相关权利均归原权利人（**糖佬 / Tanglao** 及相关权利方）所有，**不适用仓库根目录 MIT 许可**，未经原权利人另行书面授权，**不授予任何其他使用权**（禁止复制、二次分发、商用、去水印复用、模型训练或制作衍生作品）。详见 [`docs/assets/showcase/NOTICE.md`](./docs/assets/showcase/NOTICE.md)。

---

## 核心特性

- **双文件自动出片闭环（`gsv ui` & `gsv auto`）**：每次任务独立隔离目录，彻底杜绝旧曲与历史 JSON 残留；内置 8kHz 起音包络互相关自动对齐，自动估算前奏偏移 `audio_offset` 与尾段静音裁切 `trim_end`，核验前/中/后三段漂移并输出明确的 `high / medium / low` 同步置信度与低置信度预警。
- **一次配置模型 + 零 AI 优雅降级**：纯 Python 标准库 `urllib.request` 对接任意 OpenAI 兼容端点（DeepSeek / OpenAI / Gemini / 本地 Ollama），`extract-tab-summary` 自动以 `[S1F10(D5)+S2F10(A4)]` 标记双音/和弦；模型离线或返回异常时自动纠错重试 1 次并安全降级至零 AI，永不崩溃。
- **真实电吉他指板物理与原版 Emotive Ballad 视觉对齐**：
  - 统一单一事实源推弦引擎支持 **0.25–3.0 全音（0.5–6 半音）**，落音卡 / TAB / 指板三处完全一致，负值或超 6 半音物理极限导出前显式 `ValueError`；
  - 可切换推弦样式 `render.bend_style`：`in_fret_badge`（默认同品垂直推弦箭+目标微标，杜绝误看成滑音）与 `original_orb`（1:1 还原原版 Emotive Ballad 双球体弯曲金箭），以及左侧弦名 `render.string_label_mode`（`octave` `E4..E2` / `note` `E/B/G/D/A/E`）；
  - 完整支持复音同时发声（双音/三和弦/多声部同步点亮所有活动弦线、圆点、TAB 与多音落音卡）、自动罗马级数推算（大调 `I/ii/iii/IV/V7/vi`，小调主和弦正确显示小写 `i`）、精准解析 `Emadd9`/`Amadd9`/`Bmadd11` 等小调加音和弦。
- **精确节奏同步与双主题渲染**：支持 GP8 `SyncPoint - FramePadding`、`sync.bar_anchors` 多小节锚点、`sync.tempo_scale` 整体速度缩放、精确对数渐慢 `ritardando`、精确有理数 `Fraction(total_frames, fps)` 音画封装、2x 超采样 TAB/指板与防晕微浮 3D 运镜。
- **跨平台安全与字体零内置**：**本仓库不内置任何字体二进制文件**，运行时按优先级探测用户本机开源字体（SIL OFL 与 Bitstream Vera / Arev / Public Domain 等）及系统字体并零崩溃兜底，默认关闭水印与底部 Logo。

---

## CLI 子命令速查

| 命令 | 说明 |
| :--- | :--- |
| `gsv ui` | 启动本地零构建双文件拖放 Web 工作台（`http://127.0.0.1:8765`）。 |
| `gsv auto` | 双文件一键全自动管线：自动对齐 + 可选模型解说 + 渲染成片（默认 `1080p30`，精出加 `--resolution 2k --fps 60`）。 |
| `gsv config set-llm / show-llm / clear-llm` | 管理本机私有大模型配置（存 `~/.config/guitar-solo-visualizer/llm_config.json`，`0600` 权限，脱敏展示）。 |
| `gsv render` | 手动/YAML 精细渲染（支持 `--config`、`--audio-offset`、`--video-offset`、`--tempo-scale`、`--bend-style` 等）。 |
| `gsv preview` | 单帧快寻 PNG 预览（`--times 1.0 2.5` 或 `--count 3`），数秒校验对齐。 |
| `gsv extract-tab-summary` | 导出极简纯文本小节摘要（含双音/和弦分组标记），供任意大模型使用。 |
| `gsv validate-analysis` | 校验并测试 `analysis.json` 的强容错标准化结果。 |
| `gsv doctor` | 检测 Python、Pillow、NumPy、PyYAML、FFmpeg/ffprobe、可选 PyGuitarPro 与字体状态。 |
| `gsv init-config` | 生成可编辑的 `config.yaml` 配置模板。 |

完整配置模板见 [`configs/config.example.yaml`](./configs/config.example.yaml) · 引擎架构与 MusicXML/乐理完整规格见 [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) · Coding Agent 工作流见 [`AGENTS.md`](./AGENTS.md)

---

## 常见问题（FAQ）

### 1. 真人演奏有轻微变速或漂移怎么办？
1. 先在 `gsv ui` 点击 **「A. 自动对齐并生成 3 帧预览」**（或运行 `gsv auto --preview-only`）查看同步置信度与三段偏差；
2. 固定偏差微调 `audio_offset`；整体略快/略慢设置 `sync.tempo_scale`；若存在自由速度（Rubato），在 `config.yaml` 中填写若干 `sync.bar_anchors`（如 `{1: 1.25, 9: 14.8, 17: 28.1}`）即可按小节锁死。
3. 外挂独立录音室音轨 `--audio` 时，通过 `--video-offset` 对齐画面（`cam_t = clip_t + trim_start + video_offset`，正值向视频后方推进）。

### 2. 跨平台字体如何探测？
**本仓库不内置任何字体二进制文件**，运行时按以下优先级探测本机字体：`config.yaml` 手动指定 → `GSV_FONT_DIR` / 系统常见目录中的开源字体——**SIL OFL**（Noto Serif/Sans CJK、思源黑/宋体、Inter、EB Garamond、JetBrains Mono、Fira Code、Liberation）、**Bitstream Vera / Arev / Public Domain**（DejaVu）、**Apache 2.0**（Roboto）→ 系统自带字体 → Pillow 内置默认字体（零崩溃兜底）。Linux 渲染中文建议安装 `fonts-noto-cjk`。

### 3. 支持哪些乐谱格式？
- **`.gp`（GP7/GP8）** 与 **`.musicxml` / `.mxl`**：零额外依赖原生直读（支持 0–30 品、精确有理数时值、动态变调弦、`<sound><offset>`、加性/复合拍号，完整细则见 [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md)）。
- **`.gp3` / `.gp4` / `.gp5`**：安装 `pip install 'guitar-solo-visualizer[gp5]'`。
- **`.gpx`（GP6）**：在 Guitar Pro、MuseScore 或 TuxGuitar 中另存为 `.gp` 或 `.musicxml`。

---

## 已验证与未验证边界

- **已验证**：macOS arm64 + Python 3.12 隔离环境全量单元/集成测试、非 editable `pip install .`、`gsv ui` / `gsv auto` 双文件端到端出片、以及无系统字体沙箱回退（`GSV_DISABLE_SYSTEM_FONTS=1`）。
- **未验证（诚实声明）**：真人原速跟读实测、6 英寸实体手机真机观感与播放器 UI 遮挡实测、以及原生 Windows / Linux 物理机端到端实测。

---

## 开源协议与致谢

- **源代码与原创示例资产**：本项目源代码及 [`examples/minimal_demo/`](./examples/minimal_demo/) 下的 100% 原创程序化零版权示例资产采用 **[MIT License](./LICENSE)** 开源，Copyright (c) 2026 **Jiangfeng-Zhang**。
- **展示素材独立版权声明（`docs/assets/showcase/*` · 仅供展示 · 不适用 MIT 许可）**：仓库展示区中的 5 份授权展示素材（`emotive_ballad_showcase.gif`、`emotive_ballad_keyframe.png`、`konger_dark_showcase.gif`、`konger_dark_keyframe.png`、`konger_light_keyframe.png`）获 **糖佬（Tanglao）** 授权**仅供本项目开源展示**。上述 5 份素材的著作权、表演者权、肖像权及相关权利均归原权利人及相关权利方所有，**不适用根目录 MIT 许可**；未经原权利人另行书面授权，不授予复制、二次分发、商用、去水印复用、模型训练或制作衍生作品等任何其他使用权。完整中英声明见 [`docs/assets/showcase/NOTICE.md`](./docs/assets/showcase/NOTICE.md)。
