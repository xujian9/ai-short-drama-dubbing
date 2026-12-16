# cinema-drama-dubbing

**影视级 AI 短剧配音 Skill —— 一个"虚拟影视声音部门"**

不是"剧本转 TTS 朗读器"。目标是彻底消灭 AI 配音的四个病根：
**声学贴片感 / 播音朗读腔 / 对讲机式轮流对话 / 声画字幕脱节**。

适用题材：写实悬疑、都市爽剧、古风权谋、科幻史诗、2D 漫剧（全题材通用）。

---

## 快速上手（3 分钟跑通）

```bash
# 1. 装依赖
pip install -r requirements.txt

# 2. 生成默认音频资产（IR / Room Tone / 气口 / SFX，零外部素材也能跑）
python scripts/bootstrap_assets.py

# 3. 校验示例清单
python scripts/validate_manifest.py examples/demo_manifest.json examples/demo_cast_bible.json

# 4. 一键出片（离线合成，无需任何 API Key）
python scripts/run_pipeline.py \
  --manifest examples/demo_manifest.json \
  --cast examples/demo_cast_bible.json \
  --output outputs/demo_run \
  --provider offline_synth
```

产出 4 项交付物：

```
outputs/demo_run/
├── final_master.wav                 # 成品（混响 + Room Tone + 响度归一）
├── stems/dry_A.wav, dry_B.wav       # 分角色干音，采样点数与 master 完全一致
├── subtitles/synced.srt             # 按实际音频反推
├── subtitles/vertical_styled.ass    # 竖屏短剧适配（1080×1920）
├── mix_report.md                    # 时间轴 / 缓存命中 / 声学参数 / STS 粗演清单
├── line_records.json                # 每句发声记录
└── mix_result.json                  # 混音结构化结果
```

---

## 环境依赖

| 依赖 | 必需 | 说明 |
|---|---|---|
| Python 3.10+ | ✅ | 全平台，Windows 友好（UTF-8 / pathlib） |
| `numpy` `scipy` `pyyaml` | ✅ | 核心 DSP |
| `ffmpeg` | 推荐 | 响度归一 / 任意格式解码。未安装时自动降级为内置 BS.1770 实现 |
| `imageio-ffmpeg` | 推荐 | `pip install imageio-ffmpeg` 即可零配置获得 ffmpeg 二进制 |
| `httpx` | 可选 | 在线 TTS / STS 适配器 |
| `edge-tts` | 可选 | 免费快速中文预览轨 |
| `demucs` | 可选 | 原视频人声剥离最佳方案；未安装时降级 FFmpeg 方案 |

> ffmpeg 也可以用环境变量 `FFMPEG_BINARY` 指定可执行文件路径。

---

## CLI 用法

### run_pipeline.py —— 一键编排

```bash
python scripts/run_pipeline.py --manifest M --cast C --output OUT [--provider P]
    [--force-line L04] [--force-line L07] [--no-cache] [--skip-validate] [--strict]
```

| 参数 | 说明 |
|---|---|
| `--provider` | `offline_synth`（默认）/ `minimax` / `fish_audio` / `indextts2_http` / `edge_tts` |
| `--force-line` | 强制重抽指定 line_id，可重复。只重抽这些句子，其余走 `CACHE HIT` |
| `--no-cache` | 禁用缓存，全部重抽 |
| `--skip-validate` | 跳过清单校验（不推荐） |
| `--strict` | 校验时 WARN 也视为失败 |

### validate_manifest.py —— 清单校验 + QA 体检

```bash
python scripts/validate_manifest.py manifest.json cast_bible.json [--strict] [--quiet]
```
退出码：`0` 通过 / `1` 有 ERROR / `2` 用法错误。

### bootstrap_assets.py —— 生成默认资产

```bash
python scripts/bootstrap_assets.py [--force] [--root <skill_root>]
```
生成 41 个确定性合成资产：11 个空间 IR、10 种 Room Tone、5 种呼吸气口、5 种听者反应、10 个 SFX。
**不会生成假参考音**（铁律 1），只写 `assets/voices/README.md` 说明合格参考音标准。

### extract_native_bed.py —— 原视频人声剥离

```bash
python scripts/extract_native_bed.py --video input.mp4 --output assets/native/bed.wav
python scripts/extract_native_bed.py --video input.mp4 --output bed.wav --strategy ffmpeg
```
三级降级：Demucs → FFmpeg mid-side 相消 + 频段衰减 → 静音占位。

### tts_router.py / audio_mixer.py / export_subs.py

单独调试入口，参数见 `--help`。

---

## 切换到正式配音（3 步）

### 第 1 步 · 放参考音（铁律 1，不可跳过）

把**影视同期声 / 自然口语切片**放到 `assets/voices/`：

```
assets/voices/ref_A_v1.wav     # 8–25 秒，普通说话，不要念稿
assets/voices/ref_B_v1.wav
```

⚠️ 禁止使用新闻播音、有声书、其他 TTS 输出作为参考音。

### 第 2 步 · 填 API Key + voice_id

```bash
# MiniMax
export MINIMAX_API_KEY="sk-xxxx"
# Fish Audio
export FISH_AUDIO_API_KEY="fa-xxxx"
# IndexTTS2 自建服务
export INDEXTTS2_BASE_URL="http://127.0.0.1:9880"
```

Windows PowerShell 用 `$env:MINIMAX_API_KEY="sk-xxxx"`。

然后在 `cast_bible.json` 的每个角色下填对应的 voice_id：

```json
"tts": {
  "minimax":        {"voice_id": "你的MiniMax音色ID", "model": "speech-02-hd"},
  "fish_audio":     {"reference_id": "你的Fish参考音色ID"},
  "indextts2_http": {"speaker": "A", "emotion_audio": "assets/voices/emo_A.wav"},
  "edge_tts":       {"voice": "zh-CN-YunjianNeural"}
}
```

### 第 3 步 · 换 provider 重跑

```bash
python scripts/run_pipeline.py \
  --manifest my_manifest.json --cast my_cast_bible.json \
  --output outputs/real_run --provider minimax
```

单句不满意时：`--force-line L04` 只重抽这一句。

---

## 写清单的核心：4D 表演坐标

每句必须给 4 个 0.0–1.0 的连续量（**不是离散情绪标签**）：

| 维度 | 0.0 | 1.0 |
|---|---|---|
| `energy` | 气声、几乎失声 | 全力嘶吼 |
| `restraint` | 完全外放 | 极度克制 |
| `intimacy` | 公开、面向人群 | 只说给一个人听 |
| `subtext_conflict` | 字面即本意 | 字面与本意相反 |

详细规则与常用坐标表见 `references/directing-guide.md`。

### 必须真的用的三个能力

1. **负 gap 抢话**：`gap_ms: -180`，让下一句压在上句尾部。全是正 gap 就是轮流念稿。
2. **情绪拐点拆句**：一句内有转折 → `clauses` 数组 + `pause_after_ms` + `breath_after`。
3. **raw / spoken 双文本**：`raw_text` 给字幕，`spoken_text` 给引擎（停顿、吞音、助词、多音字纠偏）。

---

## 七条铁律

1. 严禁播音腔参考源
2. 按情绪拐点切句
3. 强制口语化重写
4. 真实对话交互时间轴（负 gap / pre_breath / backchannel）
5. 物理声学空间融入（禁干音直出、禁绝对静音）
6. 原生视频环境声保留
7. 音频时长唯一事实源 + 单句 MD5 增量重抽

完整规范见 `SKILL.md`。

---

## 目录结构

```
cinema-drama-dubbing/
├── SKILL.md                          # Agent Skill 规范
├── README.md
├── requirements.txt
├── configs/style_profiles.yaml       # 4 套风格包 + 景别/遮挡/空间参数
├── references/
│   ├── directing-guide.md            # 4D 表演坐标 + 口语重写规则
│   └── acoustic-dsp-guide.md         # EQ / IR / Room Tone / 响度参考表
├── scripts/
│   ├── bootstrap_assets.py
│   ├── validate_manifest.py
│   ├── extract_native_bed.py
│   ├── tts_router.py
│   ├── audio_mixer.py
│   ├── export_subs.py
│   ├── run_pipeline.py
│   └── cdd_common.py                 # 公共库
├── examples/
│   ├── demo_cast_bible.json
│   └── demo_manifest.json
└── assets/{voices,irs,room_tones,breaths_backchannels,sfx}
```

---

## 常见问题

**Q：没有 ffmpeg 能跑吗？**
能。响度归一会降级为内置 ITU-R BS.1770 实现，并在 `mix_report.md` 标注方法。建议 `pip install imageio-ffmpeg`。

**Q：stems 用来做什么？**
分角色干音，采样点数与 `final_master.wav` 完全一致，其余位置精确静音 —— 直接喂给对口型 / 换脸模型。

**Q：为什么 `offline_synth` 的声音不像人？**
它本来就不是为了好听，而是为了在无网络/无 Key 时验证整条混音链路与缓存回归。正式配音请切到真实 provider。

**Q：sts_override 是什么？**
表演关键句的"真人粗演 → STS 音色转换"轨。保留真人节奏与气口。没提供 `scratch_audio_path` 时自动回退，并在 `mix_report.md` 的《建议真人 STS 粗演清单》里列出来。
