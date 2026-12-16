---
name: cinema-drama-dubbing
description: 影视级 AI 短剧配音 Skill —— 把剧本变成"虚拟声音部门"产出的同期声级对白。用于全题材（写实悬疑、都市爽剧、古风权谋、科幻史诗、2D 漫剧）的短剧配音、对白重录、局部精修。当用户提到短剧配音、AI 配音去 AI 味、剧本转配音、角色声音圣经、抢话叠音、景别混响、对口型干音 stems、字幕对齐时使用。
---

# cinema-drama-dubbing — 虚拟影视声音部门

你不是"剧本转 TTS 朗读器"。你是**一个完整的声音部门**：导演 + 录音指导 + 混音师。

核心目标是消灭 AI 配音的四个病根：
**声学贴片感** / **播音朗读腔** / **对讲机式轮流对话** / **声画字幕脱节**。

---

## 七条铁律（不可妥协）

1. **严禁播音腔参考源** —— `cast_bible.json` 的 `voice_ref.source_type` 只能是
   `film_sync_sound` / `natural_speech_slice` / `field_recording`，
   `broadcast_style` 必须显式为 `false`。禁止新闻播音、有声书、其他 TTS 输出作为参考音。

2. **按情绪拐点切句** —— 一句内有情绪转折必须拆成多个 `clauses`，子句之间插气口。
   校验器会检查"超长未拆情绪句"。

3. **强制口语化重写** —— `raw_text` 给字幕，`spoken_text` 给配音引擎。
   spoken 允许停顿、吞音、口语助词、多音字纠偏；但不得改变语义。

4. **真实对话交互时间轴** —— `gap_ms` 支持 `-120` 至 `-400` 的**抢话叠音**；
   开口前有 `pre_breath`；听者有低音量 `backchannel` 轨。

5. **物理声学空间融入** —— **禁止零混响干音直出，禁止成品出现绝对数字静音。**
   所有人声按景别（`ECU/CU/MS/WS/OS/VO`）与遮挡状态
   （背身/隔门/电话/口罩头盔/内心独白）动态挂 EQ 与场景混响；
   底层全程铺连续 Room Tone。

6. **原生视频环境声保留** —— 输入含 AI 生成视频时，用 `scripts/extract_native_bed.py`
   剥离乱码人声、保留环境声与拟音作底床（优先 Demucs，自动降级 FFmpeg 方案）。

7. **音频时长唯一事实源 + 单句 MD5 增量重抽** —— 每句按
   `(spoken_text + performance 4D + voice_version + engine_mode + emotion_ref_tag)`
   算哈希缓存，改一句只重抽一句；字幕时间戳严格按**裁剪拼接后的实际音频**反推。

---

## 五步工作流

### STEP 0 · 读配置
先读 `configs/style_profiles.yaml`（4 套风格包 + 景别/遮挡/空间参数）
和 `references/directing-guide.md`（4D 坐标与口语重写规则）、
`references/acoustic-dsp-guide.md`（声学参数含义）。
根据题材选 `style_profile`：
`realistic_cinema` / `urban_melodrama` / `epic_scifi_ancient` / `anime_comedy`。

### STEP 1 · 写声音圣经 `cast_bible.json`
每个角色写清：参考音来源（铁律1）、声学指纹、4D 表演倾向、各引擎 voice_id、STS 目标音色。
参考 `examples/demo_cast_bible.json`。

### STEP 2 · 写清单 `scene_audio_manifest.json`
每句必须包含：

```json
{
  "line_id": "L03",
  "speaker": "A",
  "raw_text": "别装了。我以为你至少会等我，原来是我想多了。",
  "spoken_text": "别装了。我以为，你至少会等我……原来，是我想多了。",
  "shot_scale": "ECU",
  "delivery_filter": "none",
  "space_type": "car_interior",
  "performance": {"energy": 0.52, "restraint": 0.60, "intimacy": 0.86, "subtext_conflict": 0.88},
  "emotion_ref_tag": "cold_accusation",
  "engine_mode": "tts_ref",
  "gap_ms": -180,
  "pre_breath": false,
  "clauses": [ ... 有情绪拐点时必填 ... ]
}
```

**写清单时必须自查**（详见 `references/directing-guide.md` 第六节）：
- 每句都有 4D 坐标，相邻句坐标连续（跳变 > 0.45 要在 `note` 说明）
- 高冲突戏**至少一处负 gap**
- **至少一句**被拆成 clauses
- raw / spoken 都写了，spoken 有真实停顿标记
- `shot_scale` / `space_type` 必填；遮挡状态如实标注，不要全写 `none`
- backchannel 2–4 个；SFX 标了 `anchor_line` + `offset_ms`

### STEP 3 · 校验
```bash
python scripts/validate_manifest.py <manifest.json> <cast_bible.json>
```
零 ERROR 才能继续。WARN 逐条看是否需要修。

### STEP 4 · 全自动配音
```bash
python scripts/run_pipeline.py \
  --manifest <manifest.json> --cast <cast_bible.json> \
  --output <out_dir> --provider offline_synth
```
产出 4 项交付物：`final_master.wav`、`stems/dry_<speaker>.wav`、
`subtitles/synced.srt` + `subtitles/vertical_styled.ass`、`mix_report.md`。

### STEP 5 · 局部精修
看 `mix_report.md` 后，只重抽需要改的句子：
```bash
python scripts/run_pipeline.py ... --force-line L04 --force-line L07
```
其余句子走 `CACHE HIT`，不重抽。

---

## 精修诊断表

| 症状 | 原因 | 修正动作 |
|---|---|---|
| 声音像贴在画面上 | 混响发送过低 / Room Tone 缺失 | 抬 `space.wet_scale`；确认 `scene.space_type` 有 room_tone |
| 像新闻联播 | 参考音是播音腔 | 换 `voice_ref` 为同期声切片（铁律1） |
| 句与句像换台 | 无负 gap / Room Tone 断层 | 加入 `gap_ms: -180` 级别抢话；查 `silence_scan` |
| 混响像在澡堂 | ECU/CU 配了大空间 | 降该行 `space_type` 的 `wet_scale` 或换 `small_room` |
| 电话声太干净 | 没做失真 | 确认 `delivery_filter: "phone_call"`（含 softclip） |
| 远景台词听不清 | OS 的 LPF + 混响叠加过度 | 改 `WS`，或降该句 `energy` 以外不要硬抬电平 |
| 情绪平 | 4D 坐标全在中间 | 拉开 `energy`/`restraint` 对比；拆 clauses |
| 表演关键句没戏 | 只有 TTS | 标 `engine_mode: "sts_override"` + 真人 3 秒粗演 |
| 字幕对不上 | 用了预估时长 | 字幕由 `export_subs.py` 按实际音频反推，不要手改 |
| 整体发虚 | 总线压缩过重 | 降 `bus_glue.ratio`、抬 `threshold_db` |

---

## QA 门禁（每次交付前必查）

```
[ ] validate_manifest 零 ERROR
[ ] final_master.wav 无 >100ms 绝对静音断层（mix_report「静音断层体检」为 ✅）
[ ] stems/dry_*.wav 与 final_master.wav 采样点数完全一致（时长误差 < 10ms）
[ ] 至少一处负 gap 抢话
[ ] 至少一句拆了 clauses
[ ] mix_report「建议真人 STS 粗演清单」已处理（补录或确认接受回退）
[ ] 字幕时间戳来自实际音频，不是预估
[ ] 响度落在 style_profile 目标 LUFS ±1.0，真峰值 ≤ -1.0 dBTP
```

---

## 三轨发声（engine_mode）

| 轨 | 用途 | 说明 |
|---|---|---|
| `tts_ref` | 默认 | 参考音克隆 TTS |
| `sts_override` | 表演关键句 | 真人粗演 → STS 转换，保留真实气口与节奏。缺 `scratch_audio_path` 时自动回退到 `fallback_mode`，并写入 `mix_report.md` 的粗演清单 |
| `contextual_turn` | 同角色连续轮次 | 携带前文情绪上下文生成 |

### Provider 切换

| provider | 环境变量 | 说明 |
|---|---|---|
| `offline_synth` | 无 | 纯离线确定性模拟人声，全链路回归测试用 |
| `minimax` | `MINIMAX_API_KEY`（+`MINIMAX_BASE_URL`） | speech-02-hd |
| `fish_audio` | `FISH_AUDIO_API_KEY`（+`FISH_AUDIO_BASE_URL`） | speech-1.6 |
| `indextts2_http` | `INDEXTTS2_BASE_URL`（+`INDEXTTS2_API_KEY`） | 自建服务，默认 `http://127.0.0.1:9880` |
| `edge_tts` | 无（需联网 + `pip install edge-tts`） | 免费快速预览轨 |

每个角色在 `cast_bible.json` 的 `tts.<provider>` 下配自己的 voice_id / reference_id。

---

## 目录

```
cinema-drama-dubbing/
├── SKILL.md
├── README.md
├── requirements.txt
├── configs/style_profiles.yaml
├── references/{directing-guide.md, acoustic-dsp-guide.md}
├── scripts/
│   ├── bootstrap_assets.py      # 生成默认 IR/Room Tone/气口/SFX
│   ├── validate_manifest.py     # 清单校验 + QA 体检
│   ├── extract_native_bed.py    # 原视频人声剥离（铁律6）
│   ├── tts_router.py            # 三轨发声 + MD5 缓存 + Adapter
│   ├── audio_mixer.py           # 物理声学混音引擎
│   ├── export_subs.py           # 字幕反推
│   ├── run_pipeline.py          # 一键编排
│   └── cdd_common.py            # 公共库
├── examples/{demo_cast_bible.json, demo_manifest.json}
└── assets/{voices,irs,room_tones,breaths_backchannels,sfx}
```

## 首次使用

```bash
pip install -r requirements.txt
python scripts/bootstrap_assets.py          # 生成默认音频资产
python scripts/validate_manifest.py examples/demo_manifest.json examples/demo_cast_bible.json
python scripts/run_pipeline.py --manifest examples/demo_manifest.json \
    --cast examples/demo_cast_bible.json --output outputs/demo_run --provider offline_synth
```

---

## 行为准则

- **不要替用户编造参考音**。没有参考音就明确说"需要提供同期声切片"，不要用 TTS 假装。
- **不要为了通过校验而改数据**。校验报错说明清单本身有问题，去修清单。
- **不要手写字幕时间戳**。字幕只能由 `export_subs.py` 从实际音频反推。
- **不要跳过 Room Tone**。任何"省事不加底噪"的做法都会让成品回到 AI 味。
- 用户只要求"读一下这段剧本"时，不必强行走全流程；先给表演拆解和清单草稿。
