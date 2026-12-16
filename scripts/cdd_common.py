#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cdd_common.py — cinema-drama-dubbing 公共工具库

被 validate_manifest.py / tts_router.py / audio_mixer.py / export_subs.py /
run_pipeline.py / extract_native_bed.py 共用。

内容：
  - 路径与 UTF-8 文件读写
  - style_profiles.yaml 加载与 profile 解析
  - WAV 读写（统一 float64 立体声）
  - Biquad EQ（RBJ Audio EQ Cookbook）
  - FFmpeg 探测与调用
  - MD5 缓存键计算
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal
from scipy.io import wavfile

SKILL_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = SKILL_ROOT / "configs" / "style_profiles.yaml"
ASSETS_ROOT = SKILL_ROOT / "assets"

DEFAULT_SR = 48000


# ---------------------------------------------------------------------------
# 文件 / JSON / YAML
# ---------------------------------------------------------------------------
def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def load_yaml(path: Path) -> dict:
    try:
        import yaml  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "缺少依赖 pyyaml，请先执行: pip install pyyaml"
        ) from exc
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"找不到配置文件: {CONFIG_PATH}")
    return load_yaml(CONFIG_PATH)


# ---------------------------------------------------------------------------
# 数值工具
# ---------------------------------------------------------------------------
def db2lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin2db(x: float) -> float:
    if x <= 1e-12:
        return -120.0
    return float(20.0 * np.log10(x))


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# WAV 读写（统一成 float64 / 立体声）
# ---------------------------------------------------------------------------
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """读取任意 PCM WAV，返回 (float64 数组 [n, ch], sample_rate)。"""
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2147483648.0
    elif data.dtype == np.uint8:
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif data.dtype in (np.float32, np.float64):
        x = data.astype(np.float64)
    else:
        raise ValueError(f"不支持的 WAV 位深: {data.dtype} ({path})")
    if x.ndim == 1:
        x = x[:, None]
    return x, int(sr)


def write_wav(path: Path, x: np.ndarray, sr: int = DEFAULT_SR, bit_depth: int = 16) -> None:
    """写 WAV。bit_depth: 16 / 24 / 32(bit float)。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if x.ndim == 1:
        x = x[:, None]
    x = np.clip(x, -1.0, 1.0)
    if bit_depth == 16:
        wavfile.write(str(path), sr, (x * 32767.0).astype(np.int16))
    elif bit_depth == 24:
        # scipy 不直接支持 24bit，写 int32 后由 ffmpeg 兜底；这里用 16bit 安全回退
        wavfile.write(str(path), sr, (x * 32767.0).astype(np.int16))
    else:
        wavfile.write(str(path), sr, x.astype(np.float32))


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out or x.size == 0:
        return x
    g = np.gcd(int(sr_in), int(sr_out))
    up, down = int(sr_out // g), int(sr_in // g)
    return signal.resample_poly(x, up, down, axis=0)


def to_stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1)
    return x[:, :2]


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1)


# ---------------------------------------------------------------------------
# Biquad EQ（RBJ Audio EQ Cookbook）
# ---------------------------------------------------------------------------
def _biquad(kind: str, freq: float, sr: int, gain_db: float = 0.0, q: float = 0.707) -> tuple:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * clamp(freq, 5.0, sr * 0.49) / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 1e-3))

    if kind == "peaking":
        b0 = 1 + alpha * A
        b1 = -2 * cos_w0
        b2 = 1 - alpha * A
        a0 = 1 + alpha / A
        a1 = -2 * cos_w0
        a2 = 1 - alpha / A
    elif kind == "lowshelf":
        sq = 2 * np.sqrt(A) * alpha
        b0 = A * ((A + 1) - (A - 1) * cos_w0 + sq)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
        b2 = A * ((A + 1) - (A - 1) * cos_w0 - sq)
        a0 = (A + 1) + (A - 1) * cos_w0 + sq
        a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
        a2 = (A + 1) + (A - 1) * cos_w0 - sq
    elif kind == "highshelf":
        sq = 2 * np.sqrt(A) * alpha
        b0 = A * ((A + 1) + (A - 1) * cos_w0 + sq)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
        b2 = A * ((A + 1) + (A - 1) * cos_w0 - sq)
        a0 = (A + 1) - (A - 1) * cos_w0 + sq
        a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
        a2 = (A + 1) - (A - 1) * cos_w0 - sq
    else:
        raise ValueError(f"unknown biquad kind: {kind}")

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a


def apply_biquad(x: np.ndarray, kind: str, freq: float, sr: int, gain_db: float = 0.0, q: float = 0.707) -> np.ndarray:
    b, a = _biquad(kind, freq, sr, gain_db, q)
    return signal.lfilter(b, a, x, axis=0)


def butter(x: np.ndarray, kind: str, freq, sr: int, order: int = 2) -> np.ndarray:
    nyq = sr / 2.0
    if isinstance(freq, (tuple, list)):
        wn = [clamp(f / nyq, 1e-4, 0.999) for f in freq]
    else:
        wn = clamp(freq / nyq, 1e-4, 0.999)
    sos = signal.butter(order, wn, btype=kind, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def soft_clip(x: np.ndarray, drive_db: float) -> np.ndarray:
    """tanh 软削波，drive_db 为推入量。"""
    g = db2lin(drive_db)
    return np.tanh(x * g) / np.tanh(g) if g > 1e-6 else x


# ---------------------------------------------------------------------------
# FFmpeg
# ---------------------------------------------------------------------------
_FFMPEG_CACHE: dict[str, Any] = {"checked": False, "path": None}


def find_ffmpeg() -> str | None:
    """查找 ffmpeg 可执行文件：PATH → imageio-ffmpeg → 常见安装位置。"""
    if _FFMPEG_CACHE["checked"]:
        return _FFMPEG_CACHE["path"]
    _FFMPEG_CACHE["checked"] = True

    env = os.environ.get("FFMPEG_BINARY") or os.environ.get("FFMPEG_PATH")
    candidates = []
    if env:
        candidates.append(env)
    which = shutil.which("ffmpeg")
    if which:
        candidates.append(which)

    try:  # pip install imageio-ffmpeg
        import imageio_ffmpeg  # type: ignore

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

    for c in candidates:
        if c and Path(c).exists():
            _FFMPEG_CACHE["path"] = str(c)
            return _FFMPEG_CACHE["path"]

    for p in [
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
        "/usr/bin/ffmpeg",
        "/usr/local/bin/ffmpeg",
        "/opt/homebrew/bin/ffmpeg",
    ]:
        if Path(p).exists():
            _FFMPEG_CACHE["path"] = p
            return p

    _FFMPEG_CACHE["path"] = None
    return None


def run_ffmpeg(args: list[str], capture: bool = True, timeout: int = 600) -> subprocess.CompletedProcess:
    exe = find_ffmpeg()
    if not exe:
        raise RuntimeError(
            "未找到 ffmpeg。请安装其一：\n"
            "  pip install imageio-ffmpeg      （推荐，零配置）\n"
            "  或系统安装 ffmpeg 并加入 PATH\n"
            "  或设置环境变量 FFMPEG_BINARY 指向可执行文件"
        )
    cmd = [exe] + args
    return subprocess.run(
        cmd,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def ffmpeg_version() -> str | None:
    exe = find_ffmpeg()
    if not exe:
        return None
    try:
        r = subprocess.run([exe, "-version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        return (r.stdout or "").splitlines()[0] if r.stdout else exe
    except Exception:
        return exe


# ---------------------------------------------------------------------------
# 缓存键
# ---------------------------------------------------------------------------
def line_cache_key(
    spoken_text: str,
    performance: dict,
    voice_version: str,
    engine_mode: str,
    emotion_ref_tag: str,
    provider: str,
    extra: dict | None = None,
) -> str:
    """
    铁律 7：音频时长唯一事实源 + 单句 MD5 增量重抽。
    key = md5( canonical_json(spoken_text + performance 4D + voice_version
                              + engine_mode + emotion_ref_tag + provider + extra) )
    """
    perf = {k: round(float(performance.get(k, 0.0)), 4) for k in ("energy", "restraint", "intimacy", "subtext_conflict")}
    payload = {
        "spoken_text": spoken_text,
        "performance": perf,
        "voice_version": voice_version,
        "engine_mode": engine_mode,
        "emotion_ref_tag": emotion_ref_tag or "",
        "provider": provider,
        "extra": extra or {},
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(blob.encode("utf-8")).hexdigest()


def console(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:  # pragma: no cover - Windows GBK 控制台兜底
        sys.stdout.write(msg.encode("ascii", "replace").decode("ascii") + "\n")
        sys.stdout.flush()
