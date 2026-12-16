#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tts_router.py — 三轨发声路由 + 单句 MD5 增量缓存 + 插件化 Adapter

三轨发声（engine_mode）：
  1. tts_ref         参考音克隆 TTS（默认轨）
  2. sts_override    真人粗演 → STS 音色转换（保留真人节奏与气口）
  3. contextual_turn 上下文连续轮次生成（同一 speaker 的后续句，携带前文情绪）

Adapter（插件化，全部继承 BaseAdapter）：
  - minimax          MiniMax speech-02 系列（env: MINIMAX_API_KEY / MINIMAX_BASE_URL）
  - fish_audio       Fish Audio（env: FISH_AUDIO_API_KEY / FISH_AUDIO_BASE_URL）
  - indextts2_http   IndexTTS2 本地/远程 HTTP 服务（env: INDEXTTS2_BASE_URL / INDEXTTS2_API_KEY）
  - edge_tts         免费快速中文预览轨（需 pip install edge-tts）
  - sts_override     STS 音色转换（env: STS_BASE_URL / STS_API_KEY；无配置时本地预处理直通）
  - offline_synth    纯离线确定性模拟人声（无网络/无 Key 时的全链路回归测试用）

缓存：
  <output>/.cache/lines/<md5>.wav   +  <md5>.json
  key = md5(spoken_text + performance 4D + voice_version + engine_mode
            + emotion_ref_tag + provider + extra)

CLI:
  python scripts/tts_router.py --manifest m.json --cast c.json --output out --provider offline_synth
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdd_common import (  # noqa: E402
    DEFAULT_SR,
    SKILL_ROOT,
    butter,
    console,
    db2lin,
    line_cache_key,
    load_config,
    read_json,
    read_wav,
    resample,
    to_stereo,
    write_json,
    write_wav,
)


# ---------------------------------------------------------------------------
# 请求对象
# ---------------------------------------------------------------------------
@dataclass
class SynthRequest:
    line_id: str
    clause_id: str
    speaker: str
    spoken_text: str
    performance: dict
    emotion_ref_tag: str
    voice_version: str
    engine_mode: str
    speaker_cfg: dict
    style_profile: str
    provider: str
    scratch_audio_path: str | None = None
    context: list[dict] = field(default_factory=list)
    seed: int = 0

    def perf(self, key: str, default: float = 0.5) -> float:
        try:
            return float(self.performance.get(key, default))
        except (TypeError, ValueError):
            return default


@dataclass
class SynthResult:
    audio: np.ndarray          # float64 立体声 [n, 2]
    sr: int
    adapter: str
    meta: dict = field(default_factory=dict)


class AdapterError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# BaseAdapter
# ---------------------------------------------------------------------------
class BaseAdapter:
    """所有发声适配器的统一接口。子类必须实现 synthesize()。"""

    name = "base"
    requires_network = False
    requires_key = False

    def __init__(self, config: dict, provider_cfg: dict):
        self.config = config
        self.provider_cfg = provider_cfg or {}

    # ---- 环境变量辅助 ----
    def env(self, key_env: str, default: str | None = None) -> str | None:
        return os.environ.get(key_env) or default

    def api_key(self) -> str | None:
        key_env = self.provider_cfg.get("api_key_env")
        return os.environ.get(key_env) if key_env else None

    def base_url(self) -> str:
        url_env = self.provider_cfg.get("base_url_env")
        return (os.environ.get(url_env) if url_env else None) or self.provider_cfg.get("default_base_url", "")

    def is_configured(self) -> tuple[bool, str]:
        """返回 (是否可用, 说明)。"""
        return True, "ok"

    # ---- 性能参数 → 引擎参数映射（各 Adapter 可覆盖）----
    @staticmethod
    def perf_to_speed(req: SynthRequest) -> float:
        """energy 越高语速越快，restraint 越高语速越稳。"""
        e = req.perf("energy")
        r = req.perf("restraint")
        return float(np.clip(0.92 + 0.20 * e - 0.14 * r, 0.75, 1.35))

    @staticmethod
    def perf_to_volume(req: SynthRequest) -> float:
        e = req.perf("energy")
        i = req.perf("intimacy")
        return float(np.clip(0.80 + 0.45 * e - 0.25 * i, 0.35, 1.45))

    @staticmethod
    def perf_to_pitch(req: SynthRequest) -> float:
        """返回半音偏移。"""
        e = req.perf("energy")
        s = req.perf("subtext_conflict")
        return float(np.clip(1.2 * e - 0.6 * s, -2.0, 3.0))

    # ---- 子类实现 ----
    def synthesize(self, req: SynthRequest) -> SynthResult:  # pragma: no cover
        raise NotImplementedError

    # ---- HTTP 辅助 ----
    def _http_post_json(self, url: str, payload: dict, headers: dict, timeout: int) -> dict:
        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise AdapterError(
                "缺少依赖 httpx（在线 TTS 适配器需要）。请执行: pip install httpx"
            ) from exc
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise AdapterError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            return resp.json()
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(f"请求失败 {url}: {exc}") from exc

    def _http_post_binary(self, url: str, payload: dict, headers: dict, timeout: int) -> bytes:
        try:
            import httpx  # type: ignore
        except ImportError as exc:
            raise AdapterError("缺少依赖 httpx。请执行: pip install httpx") from exc
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
            if resp.status_code >= 400:
                raise AdapterError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            return resp.content
        except AdapterError:
            raise
        except Exception as exc:
            raise AdapterError(f"请求失败 {url}: {exc}") from exc

    def _decode_audio(self, raw: bytes | str, sr_hint: int = DEFAULT_SR) -> tuple[np.ndarray, int]:
        """把 base64 / 二进制音频解码为 float64 立体声。优先用 ffmpeg 兜底任意格式。"""
        import io
        from scipy.io import wavfile

        blob = raw.encode("utf-8") if isinstance(raw, str) else raw
        if isinstance(raw, str):
            try:
                blob = base64.b64decode(raw)
            except Exception:
                blob = raw.encode("utf-8")

        # 1) 直接按 WAV 解
        try:
            sr, data = wavfile.read(io.BytesIO(blob))
            x = self._pcm_to_float(data)
            return to_stereo(x), int(sr)
        except Exception:
            pass

        # 2) 用 ffmpeg 解码任意容器（mp3/aac/flac/ogg）
        from cdd_common import find_ffmpeg

        exe = find_ffmpeg()
        if not exe:
            raise AdapterError("返回的音频不是 WAV，且未找到 ffmpeg 无法解码。")
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.bin"
            dst = Path(td) / "out.wav"
            src.write_bytes(blob)
            r = subprocess.run(
                [exe, "-y", "-i", str(src), "-ar", str(sr_hint), "-ac", "1", "-f", "wav", str(dst)],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180,
            )
            if r.returncode != 0 or not dst.exists():
                raise AdapterError(f"ffmpeg 解码失败: {(r.stderr or '')[-400:]}")
            x, sr = read_wav(dst)
            return to_stereo(x), sr

    @staticmethod
    def _pcm_to_float(data: np.ndarray) -> np.ndarray:
        if data.dtype == np.int16:
            return data.astype(np.float64) / 32768.0
        if data.dtype == np.int32:
            return data.astype(np.float64) / 2147483648.0
        if data.dtype == np.uint8:
            return (data.astype(np.float64) - 128.0) / 128.0
        return data.astype(np.float64)

    # ---- 重试 ----
    def with_retry(self, fn, retries: int | None = None):
        n = int(self.provider_cfg.get("max_retries", 3) or 3)
        if retries is not None:
            n = retries
        last: Exception | None = None
        for i in range(n):
            try:
                return fn()
            except AdapterError as exc:
                last = exc
                if i == n - 1:
                    break
                wait = min(8.0, 0.8 * (2 ** i)) + random.uniform(0, 0.4)
                console(f"    [retry] {self.name} 第 {i + 1}/{n} 次失败: {exc}；{wait:.1f}s 后重试")
                time.sleep(wait)
        raise AdapterError(f"{self.name} 重试 {n} 次后仍失败: {last}")


# ---------------------------------------------------------------------------
# 1) MiniMax
# ---------------------------------------------------------------------------
class MiniMaxAdapter(BaseAdapter):
    """
    MiniMax T2A v2。
    环境变量：
      MINIMAX_API_KEY   必填，Bearer token
      MINIMAX_BASE_URL  选填，默认 https://api.minimaxi.com
    cast_bible 中角色字段：
      "tts": {"minimax": {"voice_id": "xxx", "model": "speech-02-hd"}}
    """

    name = "minimax"
    requires_network = True
    requires_key = True

    def is_configured(self) -> tuple[bool, str]:
        if not self.api_key():
            return False, "未设置环境变量 MINIMAX_API_KEY"
        return True, "ok"

    def synthesize(self, req: SynthRequest) -> SynthResult:
        ok, why = self.is_configured()
        if not ok:
            raise AdapterError(why)

        role_cfg = (req.speaker_cfg.get("tts") or {}).get("minimax") or {}
        voice_id = role_cfg.get("voice_id") or req.speaker_cfg.get("voice_id")
        if not voice_id:
            raise AdapterError(f"角色 {req.speaker} 缺少 cast_bible.tts.minimax.voice_id")

        model = role_cfg.get("model") or self.provider_cfg.get("model", "speech-02-hd")
        payload = {
            "model": model,
            "text": req.spoken_text,
            "stream": False,
            "voice_setting": {
                "voice_id": voice_id,
                "speed": self.perf_to_speed(req),
                "vol": self.perf_to_volume(req),
                "pitch": int(round(self.perf_to_pitch(req))),
                "emotion": role_cfg.get("emotion", "neutral"),
            },
            "audio_setting": {
                "sample_rate": DEFAULT_SR,
                "bitrate": 128000,
                "format": "wav",
                "channel": 1,
            },
        }
        if req.speaker_cfg.get("voice_ref", {}).get("path"):
            payload["voice_setting"]["voice_id"] = voice_id  # 参考音通过 voice_id 平台侧绑定

        url = self.base_url().rstrip("/") + "/v1/t2a_v2"
        headers = {"Authorization": f"Bearer {self.api_key()}", "Content-Type": "application/json"}

        def _do():
            data = self._http_post_json(url, payload, headers, int(self.provider_cfg.get("timeout_s", 60)))
            base = data.get("data") or {}
            b64 = base.get("audio")
            if not b64:
                raise AdapterError(f"MiniMax 返回缺少 data.audio: {json.dumps(data, ensure_ascii=False)[:300]}")
            audio, sr = self._decode_audio(b64, DEFAULT_SR)
            return audio, sr, {"model": model, "voice_id": voice_id}

        audio, sr, meta = self.with_retry(_do)
        return SynthResult(audio=audio, sr=sr, adapter=self.name, meta=meta)


# ---------------------------------------------------------------------------
# 2) Fish Audio
# ---------------------------------------------------------------------------
class FishAudioAdapter(BaseAdapter):
    """
    Fish Audio TTS。
    环境变量：
      FISH_AUDIO_API_KEY   必填
      FISH_AUDIO_BASE_URL  选填，默认 https://api.fish.audio
    cast_bible：
      "tts": {"fish_audio": {"reference_id": "xxx", "model": "speech-1.6"}}
      若提供 voice_ref.path，则走 references 上传后的 id（此处直接用 reference_id）。
    """

    name = "fish_audio"
    requires_network = True
    requires_key = True

    def is_configured(self) -> tuple[bool, str]:
        if not self.api_key():
            return False, "未设置环境变量 FISH_AUDIO_API_KEY"
        return True, "ok"

    def synthesize(self, req: SynthRequest) -> SynthResult:
        ok, why = self.is_configured()
        if not ok:
            raise AdapterError(why)

        role_cfg = (req.speaker_cfg.get("tts") or {}).get("fish_audio") or {}
        ref_id = role_cfg.get("reference_id") or req.speaker_cfg.get("voice_id")
        if not ref_id:
            raise AdapterError(f"角色 {req.speaker} 缺少 cast_bible.tts.fish_audio.reference_id")

        model = role_cfg.get("model") or self.provider_cfg.get("model", "speech-1.6")
        payload = {
            "text": req.spoken_text,
            "reference_id": ref_id,
            "format": "wav",
            "sample_rate": DEFAULT_SR,
            "latency": "normal",
            "prosody": {
                "speed": self.perf_to_speed(req),
                "volume": self.perf_to_volume(req),
            },
        }
        url = self.base_url().rstrip("/") + "/v1/tts"
        headers = {
            "Authorization": f"Bearer {self.api_key()}",
            "Content-Type": "application/json",
            "model": model,
        }

        def _do():
            raw = self._http_post_binary(url, payload, headers, int(self.provider_cfg.get("timeout_s", 60)))
            audio, sr = self._decode_audio(raw, DEFAULT_SR)
            return audio, sr, {"model": model, "reference_id": ref_id}

        audio, sr, meta = self.with_retry(_do)
        return SynthResult(audio=audio, sr=sr, adapter=self.name, meta=meta)


# ---------------------------------------------------------------------------
# 3) IndexTTS2 HTTP
# ---------------------------------------------------------------------------
class IndexTTS2HttpAdapter(BaseAdapter):
    """
    IndexTTS2 自建 HTTP 服务（本地 9880 或远程）。
    环境变量：
      INDEXTTS2_BASE_URL  默认 http://127.0.0.1:9880
      INDEXTTS2_API_KEY   选填（服务端开启鉴权时必填）
    cast_bible：
      "tts": {"indextts2_http": {"speaker": "A", "emotion_audio": "assets/voices/emo_A.wav"}}
      voice_ref.path 会作为参考音传给服务端。
    """

    name = "indextts2_http"
    requires_network = True
    requires_key = False

    def is_configured(self) -> tuple[bool, str]:
        if not self.base_url():
            return False, "未设置 INDEXTTS2_BASE_URL"
        return True, "ok"

    def synthesize(self, req: SynthRequest) -> SynthResult:
        role_cfg = (req.speaker_cfg.get("tts") or {}).get("indextts2_http") or {}
        vref = req.speaker_cfg.get("voice_ref") or {}
        ref_path = vref.get("path")
        ref_abs = None
        if ref_path:
            p = Path(ref_path)
            p = p if p.is_absolute() else (SKILL_ROOT / p)
            if p.exists():
                ref_abs = str(p)

        payload = {
            "text": req.spoken_text,
            "speaker": role_cfg.get("speaker") or req.speaker,
            "speed": self.perf_to_speed(req),
            "volume": self.perf_to_volume(req),
            "pitch_shift_semitones": self.perf_to_pitch(req),
            "emotion_ref_tag": req.emotion_ref_tag,
            "emotion_audio": role_cfg.get("emotion_audio"),
            "voice_ref_path": ref_abs,
            "performance": req.performance,
            "format": "wav",
            "sample_rate": DEFAULT_SR,
        }
        url = self.base_url().rstrip("/") + "/tts"
        headers = {"Content-Type": "application/json"}
        key = self.api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"

        def _do():
            data = self._http_post_json(url, payload, headers, int(self.provider_cfg.get("timeout_s", 120)))
            b64 = data.get("audio") or (data.get("data") or {}).get("audio")
            if not b64:
                raise AdapterError(f"IndexTTS2 返回缺少 audio: {json.dumps(data, ensure_ascii=False)[:300]}")
            audio, sr = self._decode_audio(b64, DEFAULT_SR)
            return audio, sr, {"endpoint": url, "voice_ref": ref_abs}

        audio, sr, meta = self.with_retry(_do)
        return SynthResult(audio=audio, sr=sr, adapter=self.name, meta=meta)


# ---------------------------------------------------------------------------
# 4) edge-tts（免费预览轨）
# ---------------------------------------------------------------------------
class EdgeTTSAdapter(BaseAdapter):
    """
    edge-tts 免费快速中文预览轨（需要联网）。
    未安装时提示：pip install edge-tts
    cast_bible：
      "tts": {"edge_tts": {"voice": "zh-CN-YunxiNeural", "rate": "+0%", "pitch": "+0Hz"}}
    """

    name = "edge_tts"
    requires_network = True
    requires_key = False

    def is_configured(self) -> tuple[bool, str]:
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            return False, "未安装 edge-tts，请执行: pip install edge-tts"
        return True, "ok"

    def synthesize(self, req: SynthRequest) -> SynthResult:
        try:
            import edge_tts  # type: ignore
        except ImportError as exc:
            raise AdapterError("未安装 edge-tts，请执行: pip install edge-tts") from exc

        import asyncio
        import tempfile

        role_cfg = (req.speaker_cfg.get("tts") or {}).get("edge_tts") or {}
        voice = role_cfg.get("voice") or self.provider_cfg.get("default_voice", "zh-CN-YunxiNeural")

        speed = self.perf_to_speed(req)
        rate_pct = int(round((speed - 1.0) * 100))
        rate = role_cfg.get("rate") or f"{rate_pct:+d}%"
        pitch_st = self.perf_to_pitch(req)
        pitch = role_cfg.get("pitch") or f"{int(round(pitch_st * 10)):+d}Hz"
        volume = role_cfg.get("volume") or f"{int(round((self.perf_to_volume(req) - 1.0) * 100)):+d}%"

        async def _run(tmp_path: Path) -> None:
            communicate = edge_tts.Communicate(req.spoken_text, voice, rate=rate, pitch=pitch, volume=volume)
            await communicate.save(str(tmp_path))

        def _do():
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "edge.mp3"
                try:
                    asyncio.run(_run(out))
                except Exception as exc:
                    raise AdapterError(f"edge-tts 合成失败: {exc}") from exc
                if not out.exists() or out.stat().st_size < 200:
                    raise AdapterError("edge-tts 未返回音频（可能网络不通或语音名无效）")
                audio, sr = self._decode_audio(out.read_bytes(), DEFAULT_SR)
                return audio, sr, {"voice": voice, "rate": rate, "pitch": pitch}

        audio, sr, meta = self.with_retry(_do)
        return SynthResult(audio=audio, sr=sr, adapter=self.name, meta=meta)


# ---------------------------------------------------------------------------
# 5) sts_override — 真人粗演转换轨
# ---------------------------------------------------------------------------
class STSOverrideAdapter(BaseAdapter):
    """
    STS（Speech-to-Speech）音色转换：保留真人粗演的节奏、气口与情绪。

    两条路径：
      a) 配置了 STS_BASE_URL（+ 可选 STS_API_KEY）→ 调用远程 STS 服务，返回转换后音频
      b) 未配置 → 本地预处理直通（重采样 / 归一 / 去直流 / 轻降噪），
         直接使用真人粗演节奏（此时音色为真人音色，不再克隆）

    cast_bible：
      "sts": {"target_voice_id": "xxx", "preserve_prosody": true}
    """

    name = "sts_override"
    requires_network = False
    requires_key = False

    def is_configured(self) -> tuple[bool, str]:
        if self.base_url():
            return True, "远程 STS"
        return True, "本地预处理直通（未配置 STS_BASE_URL）"

    def synthesize(self, req: SynthRequest) -> SynthResult:
        if not req.scratch_audio_path:
            raise AdapterError("sts_override 需要 scratch_audio_path（真人粗演音频）")
        src = Path(req.scratch_audio_path)
        if not src.is_absolute():
            src = (SKILL_ROOT / src).resolve()
        if not src.exists():
            raise AdapterError(f"找不到粗演音频: {src}")

        role_cfg = req.speaker_cfg.get("sts") or {}
        url = self.base_url()

        if url:
            payload = {
                "source_audio_path": str(src),
                "target_voice_id": role_cfg.get("target_voice_id") or req.speaker_cfg.get("voice_id"),
                "preserve_prosody": bool(role_cfg.get("preserve_prosody", True)),
                "emotion_ref_tag": req.emotion_ref_tag,
                "performance": req.performance,
                "format": "wav",
                "sample_rate": DEFAULT_SR,
            }
            headers = {"Content-Type": "application/json"}
            key = self.api_key()
            if key:
                headers["Authorization"] = f"Bearer {key}"
            endpoint = url.rstrip("/") + "/sts"

            def _do():
                data = self._http_post_json(endpoint, payload, headers, int(self.provider_cfg.get("timeout_s", 120)))
                b64 = data.get("audio") or (data.get("data") or {}).get("audio")
                if not b64:
                    raise AdapterError(f"STS 返回缺少 audio: {json.dumps(data, ensure_ascii=False)[:300]}")
                audio, sr = self._decode_audio(b64, DEFAULT_SR)
                return audio, sr, {"endpoint": endpoint, "mode": "remote"}

            audio, sr, meta = self.with_retry(_do)
            return SynthResult(audio=audio, sr=sr, adapter=self.name, meta=meta)

        # --- 本地预处理直通 ---
        x, sr = read_wav(src)
        x = to_stereo(x)
        # 去直流
        x = x - np.mean(x, axis=0, keepdims=True)
        # 轻降噪：60Hz 以下高通
        x = butter(x, "highpass", 60.0, sr, 2)
        # 归一到 -20 dBFS RMS（保持相对动态）
        r = float(np.sqrt(np.mean(np.square(x)))) or 1e-9
        x = x * (db2lin(-20.0) / r)
        return SynthResult(audio=x, sr=sr, adapter=self.name, meta={"mode": "local_passthrough", "source": str(src)})


# ---------------------------------------------------------------------------
# 6) offline_synth — 纯离线确定性模拟人声
# ---------------------------------------------------------------------------
class OfflineSynthAdapter(BaseAdapter):
    """
    纯离线确定性"类人声"生成器。
    不追求好听，只追求：
      - 音节数与文本字数一致（模拟真实语速）
      - 标点处有真实停顿
      - 不同角色有不同基频 / 共振峰 / 语速
      - performance 4D 真实影响能量、语速、基频抖动
      - 输出带首尾静音，供 VAD 裁切实战验证
    用于无网络 / 无 API Key 时的全链路混音与缓存回归测试。
    """

    name = "offline_synth"
    requires_network = False
    requires_key = False

    PUNCT_PAUSE = {
        "，": 0.16, ",": 0.16, "、": 0.12, "；": 0.24, ";": 0.24,
        "。": 0.30, ".": 0.30, "？": 0.30, "?": 0.30, "！": 0.30, "!": 0.30,
        "…": 0.22, "—": 0.20, "：": 0.20, ":": 0.20, " ": 0.05,
    }

    def is_configured(self) -> tuple[bool, str]:
        return True, "ok（离线确定性合成）"

    # ---- 角色声学指纹 ----
    @staticmethod
    def voice_fingerprint(speaker: str, speaker_cfg: dict) -> dict:
        cfg = (speaker_cfg.get("offline_synth") or {}) if speaker_cfg else {}
        seed = int(hashlib.md5(f"{speaker}|{cfg.get('seed', '')}".encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        f0 = float(cfg.get("f0") or rng.uniform(95.0, 250.0))
        formants = cfg.get("formants")
        if not formants:
            scale = rng.uniform(0.88, 1.16)
            formants = [
                [700.0 * scale, 4.0, 1.0],
                [1220.0 * scale, 5.0, 0.55],
                [2600.0 * scale, 6.0, 0.28],
            ]
        rate = float(cfg.get("rate") or rng.uniform(0.88, 1.14))
        return {"f0": f0, "formants": formants, "rate": rate, "seed": seed}

    def synthesize(self, req: SynthRequest) -> SynthResult:
        fp = self.voice_fingerprint(req.speaker, req.speaker_cfg)
        text = req.spoken_text or ""
        rng = np.random.default_rng(
            int(hashlib.md5(f"{req.line_id}|{req.clause_id}|{text}".encode("utf-8")).hexdigest()[:8], 16)
        )

        energy = req.perf("energy")
        restraint = req.perf("restraint")
        intimacy = req.perf("intimacy")
        subtext = req.perf("subtext_conflict")

        # 语速：energy 抬速，restraint 稳速
        speed = fp["rate"] * float(np.clip(0.92 + 0.22 * energy - 0.16 * restraint, 0.72, 1.38))
        base_syll = 0.185 / speed                       # 每音节时长
        base_syll *= 1.0 + 0.10 * restraint             # 克制 → 更慢更稳
        amp = float(np.clip(0.45 + 0.55 * energy - 0.18 * intimacy, 0.2, 1.0))
        breath = float(np.clip(0.10 + 0.35 * intimacy - 0.20 * energy, 0.03, 0.55))
        jitter = float(np.clip(0.015 + 0.05 * subtext, 0.01, 0.09))
        f0_base = fp["f0"] * (1.0 + 0.10 * energy - 0.05 * restraint)

        pieces: list[np.ndarray] = []
        lead = int(0.085 * SR_LOCAL)        # 前置静音（供 VAD 裁切实战）
        pieces.append(np.zeros(lead))

        for ch in text:
            pause = self.PUNCT_PAUSE.get(ch)
            if pause is not None:
                pieces.append(np.zeros(int(pause / speed * SR_LOCAL)))
                continue
            if not ch.strip():
                continue
            n = int(base_syll * SR_LOCAL * rng.uniform(0.85, 1.18))
            pieces.append(self._syllable(n, rng, f0_base, fp["formants"], amp, breath, jitter))

        pieces.append(np.zeros(int(0.14 * SR_LOCAL)))   # 尾静音

        mono = np.concatenate(pieces) if pieces else np.zeros(int(0.3 * SR_LOCAL))
        # 轻微房间感（避免纯干），让 VAD/混音链路与真实场景一致
        mono = self._light_room(mono, rng)
        peak = float(np.max(np.abs(mono))) or 1.0
        mono = mono / peak * db2lin(-3.0)

        audio = to_stereo(mono)
        return SynthResult(
            audio=audio,
            sr=SR_LOCAL,
            adapter=self.name,
            meta={"f0": round(f0_base, 2), "speed": round(speed, 3), "syllables": len([c for c in text if c.strip() and c not in self.PUNCT_PAUSE])},
        )

    @staticmethod
    def _syllable(n: int, rng, f0: float, formants, amp: float, breath: float, jitter: float) -> np.ndarray:
        from scipy import signal as _sig

        t = np.arange(n) / SR_LOCAL
        # 音节内基频微滑（模拟声调）
        glide = rng.uniform(-0.12, 0.16)
        f0_t = f0 * (1.0 + glide * np.linspace(-0.5, 0.5, n))
        f0_t = f0_t * (1.0 + jitter * _sig.lfilter([1.0], [1.0, -0.9], rng.standard_normal(n)) * 0.6)
        phase = 2 * np.pi * np.cumsum(f0_t) / SR_LOCAL

        glottal = np.zeros(n)
        for k in range(1, 22):
            glottal += np.sin(k * phase) / (k ** 1.2)

        voiced = np.zeros(n)
        for f, q, g in formants:
            b, a = _sig.iirpeak(min(f, SR_LOCAL * 0.45) / (SR_LOCAL / 2.0), q)
            voiced += _sig.lfilter(b, a, glottal) * g
        m = float(np.max(np.abs(voiced))) or 1.0
        voiced /= m

        noise = rng.standard_normal(n)
        noise = butter(noise, "bandpass", (1200.0, 6500.0), SR_LOCAL, 2)
        nm = float(np.max(np.abs(noise))) or 1.0
        noise /= nm

        # 起音（辅音）+ 元音 + 收音
        onset = int(min(n * 0.22, 0.035 * SR_LOCAL))
        coda = int(min(n * 0.25, 0.045 * SR_LOCAL))
        env = np.ones(n)
        if onset > 0:
            env[:onset] = np.linspace(0.0, 1.0, onset) ** 1.4
        if coda > 0:
            env[-coda:] = np.linspace(1.0, 0.0, coda) ** 1.6

        out = (voiced * (1.0 - breath * 0.5) + noise * breath) * env
        # 辅音噪声起头
        if onset > 4:
            out[:onset] += noise[:onset] * np.linspace(1.0, 0.0, onset) * 0.35
        return out * amp * rng.uniform(0.75, 1.0)

    @staticmethod
    def _light_room(x: np.ndarray, rng) -> np.ndarray:
        """极轻的早期反射，让离线人声不是绝对干音（便于 VAD 阈值与真实 TTS 对齐）。"""
        from scipy import signal as _sig

        n = int(0.06 * SR_LOCAL)
        ir = np.zeros(n)
        ir[0] = 1.0
        for d, a in [(0.004, 0.22), (0.009, 0.15), (0.017, 0.10)]:
            idx = int(d * SR_LOCAL)
            if idx < n:
                ir[idx] = a * rng.choice([-1.0, 1.0])
        tail = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.012 * SR_LOCAL)) * 0.03
        ir = ir + tail
        return _sig.fftconvolve(x, ir, mode="full")[: len(x)]


SR_LOCAL = DEFAULT_SR


# ---------------------------------------------------------------------------
# Adapter 注册表（插件化）
# ---------------------------------------------------------------------------
ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {
    "minimax": MiniMaxAdapter,
    "fish_audio": FishAudioAdapter,
    "indextts2_http": IndexTTS2HttpAdapter,
    "edge_tts": EdgeTTSAdapter,
    "sts_override": STSOverrideAdapter,
    "offline_synth": OfflineSynthAdapter,
}


def register_adapter(name: str, cls: type[BaseAdapter]) -> None:
    """外部插件注册入口：在运行时注入自定义 Adapter。"""
    ADAPTER_REGISTRY[name] = cls


def build_adapter(name: str, config: dict) -> BaseAdapter:
    if name not in ADAPTER_REGISTRY:
        raise AdapterError(f"未知 provider: {name}（可用: {', '.join(sorted(ADAPTER_REGISTRY))}）")
    providers = (config.get("engines") or {}).get("providers") or {}
    return ADAPTER_REGISTRY[name](config, providers.get(name) or {})


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
class TTSRouter:
    def __init__(
        self,
        config: dict,
        cast: dict,
        output_dir: Path,
        provider: str = "offline_synth",
        style_profile: str = "realistic_cinema",
        force_lines: set[str] | None = None,
        no_cache: bool = False,
    ):
        self.config = config
        self.cast = cast
        self.output_dir = Path(output_dir)
        self.provider = provider
        self.style_profile = style_profile
        self.force_lines = force_lines or set()
        self.no_cache = no_cache

        cache_rel = ((config.get("engines") or {}).get("cache_dir")) or ".cache/lines"
        self.cache_dir = self.output_dir / cache_rel
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.roles = {r["speaker_id"]: r for r in (cast.get("cast") or []) if r.get("speaker_id")}
        self.adapters: dict[str, BaseAdapter] = {}
        self.stats = {"hit": 0, "miss": 0, "fallback": 0, "failed": 0}
        self.sts_suggestions: list[dict] = []
        self.line_records: list[dict] = []

    # ---- adapter 缓存 ----
    def adapter(self, name: str) -> BaseAdapter:
        if name not in self.adapters:
            self.adapters[name] = build_adapter(name, self.config)
        return self.adapters[name]

    # ---- 单句渲染计划 ----
    def plan_line(self, line: dict, context: list[dict] | None = None) -> dict:
        """把一条 manifest line 展开成 clause 级渲染计划。"""
        clauses = line.get("clauses")
        if clauses:
            items = []
            for i, c in enumerate(clauses):
                items.append(
                    {
                        "clause_id": c.get("clause_id") or f"{line['line_id']}{chr(97 + i)}",
                        "spoken_text": c.get("spoken_text") or "",
                        "performance": c.get("performance") or line.get("performance") or {},
                        "emotion_ref_tag": c.get("emotion_ref_tag") or line.get("emotion_ref_tag") or "",
                        "pause_after_ms": int(c.get("pause_after_ms", 0) or 0),
                        "breath_after": c.get("breath_after"),
                    }
                )
        else:
            items = [
                {
                    "clause_id": line["line_id"],
                    "spoken_text": line.get("spoken_text") or "",
                    "performance": line.get("performance") or {},
                    "emotion_ref_tag": line.get("emotion_ref_tag") or "",
                    "pause_after_ms": 0,
                    "breath_after": None,
                }
            ]
        return {"line_id": line["line_id"], "speaker": line["speaker"], "items": items, "raw": line, "context": context or []}

    # ---- 缓存键（整句粒度，覆盖所有 clause）----
    def line_key(self, plan: dict) -> str:
        line = plan["raw"]
        items = plan["items"]
        spoken_joined = "|".join(i["spoken_text"] for i in items)
        perf = items[0]["performance"] if len(items) == 1 else {"clauses": [i["performance"] for i in items]}
        role = self.roles.get(plan["speaker"], {})
        extra = {
            "style_profile": self.style_profile,
            "scratch_audio_path": line.get("scratch_audio_path") or "",
            "voice_ref": (role.get("voice_ref") or {}).get("path") or "",
            "voice_id": role.get("voice_id") or "",
            "pauses": [i["pause_after_ms"] for i in items],
            "cache_version": ((self.config.get("engines") or {}).get("cache_version")) or "v1",
        }
        return line_cache_key(
            spoken_text=spoken_joined,
            performance=perf if isinstance(perf, dict) else {},
            voice_version=str(role.get("voice_version") or line.get("voice_version") or "v1"),
            engine_mode=str(line.get("engine_mode") or "tts_ref"),
            emotion_ref_tag=str(line.get("emotion_ref_tag") or ""),
            provider=self.provider,
            extra=extra,
        )

    # ---- 主入口 ----
    def render_line(self, line: dict, context: list[dict] | None = None) -> dict:
        plan = self.plan_line(line, context)
        key = self.line_key(plan)
        wav_path = self.cache_dir / f"{key}.wav"
        meta_path = self.cache_dir / f"{key}.json"
        force = self.no_cache or line["line_id"] in self.force_lines

        if wav_path.exists() and meta_path.exists() and not force:
            meta = read_json(meta_path)
            self.stats["hit"] += 1
            console(f"  CACHE HIT   {line['line_id']:<6} [{meta.get('adapter', '?')}] {key[:10]}")
            rec = dict(meta)
            rec.update({"line_id": line["line_id"], "cache": "HIT", "wav": str(wav_path), "cache_key": key})
            self.line_records.append(rec)
            if meta.get("sts_suggest"):
                self.sts_suggestions.append(meta["sts_suggest"])
            return rec

        self.stats["miss"] += 1
        console(f"  SYNTH       {line['line_id']:<6} [{self.provider}] {key[:10]}")

        role = self.roles.get(plan["speaker"], {})
        engine_mode = str(line.get("engine_mode") or "tts_ref")
        fallback_mode = str(line.get("fallback_mode") or "tts_ref")

        # 决定实际使用的 adapter
        chosen_provider = self.provider
        degraded = None
        sts_suggest = None

        if engine_mode == "sts_override":
            scratch = line.get("scratch_audio_path")
            if scratch and Path(scratch if Path(scratch).is_absolute() else SKILL_ROOT / scratch).exists():
                chosen_provider = "sts_override"
            else:
                degraded = f"engine_mode=sts_override 但未提供有效 scratch_audio_path（{scratch!r}），已回退到 {fallback_mode}"
                sts_suggest = {
                    "line_id": line["line_id"],
                    "speaker": plan["speaker"],
                    "spoken_text": line.get("spoken_text") or "",
                    "reason": line.get("sts_reason") or "acting_critical 表演关键句，建议真人 3 秒粗演",
                    "target_duration_hint_s": round(self._estimate_duration(line), 2),
                }
                chosen_provider = self._provider_for_mode(fallback_mode)
                self.stats["fallback"] += 1
                console(f"    [fallback] {degraded}")
        else:
            chosen_provider = self._provider_for_mode(engine_mode)

        adapter = self.adapter(chosen_provider)

        # 逐 clause 合成
        clause_results = []
        for item in plan["items"]:
            req = SynthRequest(
                line_id=line["line_id"],
                clause_id=item["clause_id"],
                speaker=plan["speaker"],
                spoken_text=item["spoken_text"],
                performance=item["performance"],
                emotion_ref_tag=item["emotion_ref_tag"],
                voice_version=str(role.get("voice_version") or "v1"),
                engine_mode=engine_mode,
                speaker_cfg=role,
                style_profile=self.style_profile,
                provider=chosen_provider,
                scratch_audio_path=line.get("scratch_audio_path"),
                context=plan["context"],
            )
            try:
                res = adapter.synthesize(req)
            except AdapterError as exc:
                # 首选 adapter 失败 → 回退到 offline_synth 保证链路不断
                console(f"    [error] {chosen_provider} 失败: {exc}")
                if chosen_provider == "offline_synth":
                    self.stats["failed"] += 1
                    raise
                console("    [fallback] 回退到 offline_synth 以保证链路可运行")
                chosen_provider = "offline_synth"
                self.stats["fallback"] += 1
                res = self.adapter("offline_synth").synthesize(req)

            x = resample(res.audio, res.sr, DEFAULT_SR)
            clause_results.append({"item": item, "audio": to_stereo(x), "meta": res.meta, "adapter": res.adapter})

        # clause 之间插入停顿（breath 由 mixer 在时间轴上注入）
        assembled, clause_spans = self._assemble(clause_results)
        write_wav(wav_path, assembled, DEFAULT_SR, bit_depth=16)

        meta = {
            "adapter": chosen_provider,
            "requested_provider": self.provider,
            "engine_mode": engine_mode,
            "degraded": degraded,
            "clause_spans": clause_spans,
            "breath_events": self._breath_events(clause_results, clause_spans),
            "duration_s": round(len(assembled) / DEFAULT_SR, 4),
            "provider_meta": [c["meta"] for c in clause_results],
        }
        if sts_suggest:
            meta["sts_suggest"] = sts_suggest
        write_json(meta_path, meta)

        if sts_suggest:
            self.sts_suggestions.append(sts_suggest)

        rec = dict(meta)
        rec.update({"line_id": line["line_id"], "cache": "MISS", "wav": str(wav_path), "cache_key": key})
        self.line_records.append(rec)
        return rec

    # ---- 辅助 ----
    def _provider_for_mode(self, mode: str) -> str:
        """engine_mode → 实际 adapter 名。"""
        if mode == "sts_override":
            return "sts_override"
        if mode == "contextual_turn":
            return self.provider
        return self.provider

    @staticmethod
    def _estimate_duration(line: dict) -> float:
        text = line.get("spoken_text") or ""
        n = len([c for c in text if c.strip()])
        return max(0.6, n * 0.19)

    @staticmethod
    def _assemble(clause_results: list[dict]) -> tuple[np.ndarray, list[dict]]:
        spans = []
        chunks = []
        cursor = 0
        for c in clause_results:
            a = c["audio"]
            n = len(a)
            spans.append(
                {
                    "clause_id": c["item"]["clause_id"],
                    "start_ms": round(cursor / DEFAULT_SR * 1000.0, 2),
                    "end_ms": round((cursor + n) / DEFAULT_SR * 1000.0, 2),
                    "pause_after_ms": c["item"]["pause_after_ms"],
                    "breath_after": c["item"]["breath_after"],
                }
            )
            chunks.append(a)
            cursor += n
            pause = int(c["item"]["pause_after_ms"] / 1000.0 * DEFAULT_SR)
            if pause > 0:
                chunks.append(np.zeros((pause, 2)))
                cursor += pause
        audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((int(0.2 * DEFAULT_SR), 2))
        return audio, spans

    @staticmethod
    def _breath_events(clause_results: list[dict], spans: list[dict]) -> list[dict]:
        events = []
        for s in spans:
            if s.get("breath_after"):
                events.append(
                    {
                        "type": s["breath_after"],
                        "at_ms": s["end_ms"] + min(s["pause_after_ms"] * 0.35, 220.0),
                        "clause_id": s["clause_id"],
                    }
                )
        return events

    # ---- 统计 ----
    def summary(self) -> dict:
        total = self.stats["hit"] + self.stats["miss"]
        return {
            **self.stats,
            "total": total,
            "hit_rate": round(self.stats["hit"] / total, 4) if total else 0.0,
        }


# ---------------------------------------------------------------------------
# CLI（独立调试用）
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="tts_router — 三轨发声路由（调试入口）")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cast", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--provider", default="offline_synth")
    parser.add_argument("--force-line", action="append", default=[])
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    config = load_config()
    manifest = read_json(Path(args.manifest))
    cast = read_json(Path(args.cast))
    style = (manifest.get("meta") or {}).get("style_profile", "realistic_cinema")

    router = TTSRouter(
        config=config,
        cast=cast,
        output_dir=Path(args.output),
        provider=args.provider,
        style_profile=style,
        force_lines=set(args.force_line),
        no_cache=args.no_cache,
    )

    console(f"[tts_router] provider={args.provider} style={style}")
    for line in manifest.get("lines") or []:
        router.render_line(line)

    s = router.summary()
    console(f"[tts_router] 缓存命中 {s['hit']}/{s['total']} ({s['hit_rate']:.0%})，回退 {s['fallback']}，失败 {s['failed']}")
    if router.sts_suggestions:
        console(f"[tts_router] 建议真人粗演的句子：{[x['line_id'] for x in router.sts_suggestions]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
