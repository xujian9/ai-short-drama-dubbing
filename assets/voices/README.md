# assets/voices/ — 角色参考音目录

> ⚠️ **本目录由 bootstrap_assets.py 只创建说明文件，不生成任何假参考音。**
> 这是铁律 1 的硬性要求：参考音必须来自**影视同期声**或**自然口语切片**，
> 严禁使用播音腔 / 朗读腔 / 有声书腔的音频作为参考源。

## 合格参考音的标准

- 来源：实拍同期声、纪录片现场收音、演员试戏时的自然说话
- 时长：8–25 秒（足够覆盖该角色的音域与语速）
- 内容：普通说话，不要念稿，不要带明显配乐
- 噪声：可以有轻微环境声（反而更自然），但不能有强混响与爆音
- 采样率：≥ 24kHz，单声道优先

## 不合格的参考音（禁止）

- ❌ 新闻播音 / 电台主持 / 有声书朗读
- ❌ 其他 TTS 引擎合成的声音（会形成"AI 叠 AI"的塑料味）
- ❌ 配音演员刻意"端"起来的角色声
- ❌ 带强压缩、强混响的成品音

## 放置方式

把参考音放到本目录，命名建议：

    ref_<speaker_id>_<voice_version>.wav
    例：ref_A_v1.wav

然后在 `cast_bible.json` 的对应角色里写：

```json
"voice_ref": {
  "path": "assets/voices/ref_A_v1.wav",
  "source_type": "film_sync_sound",
  "source_note": "《XXX》第3集车内戏同期声，22秒",
  "broadcast_style": false
}
```

`validate_manifest.py` 会校验：
- `source_type` 必须属于 `film_sync_sound` / `natural_speech_slice` / `field_recording`
- `broadcast_style` 必须为 `false`
- 若 `path` 指向的文件存在，会检查其时长与采样率
