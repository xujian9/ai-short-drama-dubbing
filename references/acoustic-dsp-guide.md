# acoustic-dsp-guide.md — 声学与 DSP 参数参考

> 本文件解释 `configs/style_profiles.yaml` 里每一个声学数值到底在做什么，
> 以及 `scripts/audio_mixer.py` 里对应的实现环节。

---

## 一、为什么禁止干音直出

AI 配音“贴片感”的物理来源只有一个：**人声没有处在一个空间里**。
真人同期声永远包含：

1. **直达声**（Direct）——麦克风直接收到的人声
2. **早期反射**（Early Reflections）——墙面/车顶/桌面 1–30ms 内的反射
3. **混响尾**（Late Reverb）——多次反射叠加的衰减尾
4. **Room Tone**——空间本身的底噪（空调、雨、电流、远处车流）
5. **服饰/动作拟音**——衣料摩擦、呼吸

TTS 引擎只给第 1 项。所以本 Skill 的混音引擎**强制补齐 2–5**，
并且 Room Tone 必须**全程连续**，任何时刻都不能出现绝对数字静音。

---

## 二、景别（shot_scale）→ EQ 映射

镜头越近，人声越“贴”：低频近讲效应（proximity effect）越强，齿音越明显，混响越少。
镜头越远，高频衰减越快，混响占比越高。

| 景别 | 距离 | 高通 | 低架 | 临场峰 | 高架 | 低通 | 混响发送 | 电平 |
|---|---|---|---|---|---|---|---|---|
| ECU | 0.25m | 55Hz | 140Hz +3.5dB | 3.8k +2.5dB | 9.5k +2.0dB | 16.5k | −21dB | +0.5 |
| CU | 0.5m | 70Hz | 160Hz +2.0dB | 3.4k +1.8dB | 10k +1.2dB | 15k | −18dB | 0 |
| MS | 1.2m | 95Hz | 180Hz 0dB | 3.0k +0.8dB | 9k −0.8dB | 12.5k | −14dB | −1.2 |
| WS | 3.0m | 150Hz | 200Hz −2.5dB | 2.6k −0.5dB | 8k −3.0dB | 9k | −9dB | −3.0 |
| OS | 7.0m | 220Hz | 220Hz −4.0dB | 2.2k −1.5dB | 7k −5.0dB | 6.5k | −5.5dB | −5.5 |
| VO | 0.2m | 85Hz | 150Hz +2.5dB | 3.2k +1.2dB | 11k +1.5dB | 14k | −26dB（专属 plate） | 0 |

### 实现（Biquad 级联）

```
input → HPF → LowShelf → Peaking(presence) → HighShelf → LPF → gain
```

全部用 RBJ Audio EQ Cookbook 公式实现的二阶 IIR（`scipy.signal.lfilter`）。

---

## 三、遮挡 / 传导状态（delivery_filter）

| 状态 | 物理过程 | 处理 |
|---|---|---|
| `back_turned` | 身体吸收高频 | LPF 2.6k(2阶) + 450Hz +2dB + 电平 −3.5dB + 混响 +2dB |
| `behind_door` | 门板低通 + 房间共鸣 | LPF 1.1k(4阶) + HPF 180Hz + 320Hz +3dB + −8dB + 混响 +5dB |
| `phone_call` | 窄带 + 扬声器失真 | BPF 380–3200Hz(4阶) + 1.8k +4dB + 软削波 6dB + 强制单声道 |
| `mask_helmet` | 腔体共振 + 高频闷 | LPF 1.9k(3阶) + 950Hz +6dB(Q2.4) + 2.4k −4dB + −4dB |
| `inner_thought` | 贴耳但脱离现场 | HPF 110Hz + LPF 8k + 280Hz +2dB + 走专属 `inner_plate` IR |

**关键点**：遮挡后的人声**必须同时改变混响发送量**。隔门的人声混响反而更多（房间声占比大），
电话人声混响更少（电话里是干声）。这是判断“像不像”的分水岭。

---

## 四、IR 卷积混响

### IR 合成（`bootstrap_assets.py`）

没有外部素材时，用物理近似合成 IR：

```
IR(t) = EarlyReflections(t) + LateReverb(t)
Early = Σ_i  a_i · δ(t - τ_i)        τ_i ∈ [pre_delay, pre_delay + 35ms]
Late  = noise(t) · exp(-6.91 · t / RT60) · freq_dependent_decay(t)
```

- 频率相关衰减：高频衰减更快（空气吸收），用一阶低通随时间加深实现。
- 左右声道使用**不相关**的噪声种子，得到立体声宽度。
- 归一化到能量为 1，再乘 `ir_gain_db`。

### 各空间参数

| space_type | RT60 | 预延迟 | 早期反射密度 | 备注 |
|---|---|---|---|---|
| car_interior | 0.12s | 4ms | 极密（12） | 短促、闷、高密度 |
| bathroom_tile | 0.55s | 3ms | 中（8） | 高频亮、反射强 |
| small_room | 0.28s | 6ms | 中（9） | |
| living_room | 0.38s | 9ms | 中（10） | |
| office | 0.45s | 11ms | 较密（11） | |
| corridor | 0.80s | 14ms | 稀（6） | 明显 slapback |
| street_exterior | 0.60s | 22ms | 极稀（4） | 稀疏回声、无尾 |
| large_hall | 1.90s | 28ms | 稀（5） | 长尾、低频足 |
| cave_tunnel | 2.60s | 32ms | 中（7） | 超长尾 |
| sci_fi_ship | 0.50s | 8ms | 密（12） | 金属感（带梳状染色） |
| inner_plate | 0.90s | 18ms | 无（0） | 纯后期 plate，供 VO |

### 混响发送计算

```
send_db = shot_scale.reverb_send_db
        + delivery_filter.reverb_send_boost_db
        + 20·log10(space.wet_scale)
        + profile.acoustics.shot_scale_wet_scale(dB)
        - (1 - energy) * 6dB          # 低 energy 更“远”
        clamp ≥ profile.acoustics.dry_wet_floor_db
```

最终：`wet = fftconvolve(dry_filtered, IR) * 10^(send_db/20)`，与 dry 相加。

---

## 五、Room Tone（环境底噪）

**铁律**：成品任意 100ms 窗口 RMS 不得为绝对静音。

### 实现

1. 读取 `space.room_tone` 对应 wav（`bootstrap_assets.py` 合成）。
2. 用**交叉淡化循环**（crossfade loop，xfade = 1.5s）铺满全片长度，避免循环接缝。
3. 增益到 `profile.acoustics.room_tone_gain_db`。
4. **安全网**：逐 100ms 窗口检查 RMS，若低于 `min_room_tone_rms_dbfs`，在该窗口注入带限粉噪补足。
5. Room Tone 走**立体声独立种子**，与对白不相关。

### 合成参数

| Room Tone | 频谱特征 |
|---|---|
| car_interior_rain_night | 低频引擎嗡鸣 40–120Hz + 车顶雨点（宽带高频颗粒） |
| small_room_hum | 粉噪 + 50Hz 工频哼声 + 极轻空调 |
| living_room_air | 棕噪 + 远处冰箱压缩机 |
| office_hvac | 空调送风（带通 200–2k）+ 键盘零星颗粒 |
| corridor_fluorescent | 荧光灯镇流器 100Hz 谐波 + 空旷混响底 |
| street_city_night | 棕噪 + 远处车流起伏（慢 LFO）+ 偶发喇叭泛音 |
| large_hall_air | 极低电平宽频 + 空调低频 |
| bathroom_vent | 排风扇（带通 300–3k 周期性调制） |
| cave_drip_air | 低频嗡 + 随机水滴脉冲 |
| sci_fi_ship_hum | 层叠低频正弦（60/90/135Hz）+ 轻微调制 |

---

## 六、VAD 裁切（消除“念完就断”的机械感）

TTS 输出的首尾静音长度是随机的，直接拼会导致节奏不可控。

```
1. 计算 10ms 帧 RMS → 得到包络
2. 阈值 = max(peak_rms - 38dB, noise_floor + 6dB)
3. 找到首个/末个超过阈值的帧
4. 起点向前保留 25ms（保留辅音起始）
5. 终点向后保留 tail_keep_ms = 50–80ms（自然尾音 + 气息）
6. 尾部做 50ms 余弦淡出，起点做 8ms 淡入
```

`tail_keep_ms` 由 `energy` 决定：低 energy（气声）留 80ms，高 energy 留 50ms。

---

## 七、时间轴与负间隙叠音

```
cursor = 0
for line in lines:
    start = cursor + gap_ms(line)
    place(line.audio, start)      # start 可小于 cursor → 与上一句叠音
    cursor = start + len(line.audio)
```

- `gap_ms < 0` 时，新句**压在上句尾部之上**，两者相加（不做任何门限或闪避）。
- 叠音区域里上句自动被压低 2dB（轻微），模拟真人被打断时的收声。
- 字幕时间戳取**实际放置位置**，不取原始 TTS 时长。

---

## 八、总线处理

### 1. BGM 侧链闪避（Ducking）

```
vocal_env = RMS_50ms(vocal_bus)
duck_gain = 1 - (1 - 10^(reduction_db/20)) · smooth(vocal_env > threshold)
smooth: attack 60ms / release 420ms（单极点）
bgm_out = bgm · duck_gain
```

### 2. 总线粘合压缩（Glue）

软拐点压缩器（soft-knee），对**人声+混响总线**整体做：

```
threshold = -20dB, ratio = 2.2:1, knee = 6dB
attack = 25ms, release = 260ms
makeup = +2dB
```

目的是把“干声 + 混响 + Room Tone”粘成一个整体，而不是三个分离的层。

### 3. 响度归一

目标：`profile.loudness.target_lufs`，真峰值 `-1.0 dBTP`。

优先走 FFmpeg `loudnorm` 两遍法（measure → apply linear）；
FFmpeg 不可用时降级为内置实现：
- K 加权（ITU-R BS.1770）双二阶滤波
- 400ms 块、75% 重叠、绝对门限 −70 LUFS、相对门限 −10 LU
- 线性增益到目标
- 真峰值 4× 过采样检测 + 软限幅到 −1.0 dBTP

### 4. 交付物一致性

- `final_master.wav`：总线成品
- `stems/dry_<speaker>.wav`：**与 master 采样点数完全一致**，各角色干声（未加混响、未加 Room Tone、未压总线），其余位置精确数字静音。供对口型/换脸模型使用。
- `subtitles/synced.srt` / `vertical_styled.ass`：按**裁剪拼接后的实际起止时间**反推，文本取 `raw_text`。

---

## 九、常见声学事故对照表

| 症状 | 原因 | 修正 |
|---|---|---|
| 声音像贴在画面上 | 混响发送过低 / Room Tone 缺失 | 抬 `reverb_send_db`，确认 `room_tone` 已挂载 |
| 像新闻联播 | 参考音是播音腔 | 换参考音为同期声切片（见 cast_bible 铁律） |
| 句与句之间像换台 | Room Tone 断层 / 负 gap 缺失 | 检查 Room Tone 连续性，加入抢话 |
| 混响像在澡堂 | space_type 与景别不匹配 | ECU/CU 配大空间时降 `wet_scale` |
| 电话声太干净 | 只做了带通没做失真 | 确认 `phone_call` 的 `softclip` 生效 |
| 远景台词听不清 | OS 的 LPF + 混响叠加过度 | 改用 WS，或在 `mix_report` 里的可懂度告警中定位 |
| 整体发虚 | 总线压缩过重 | 降 `ratio`、抬 `threshold` |
