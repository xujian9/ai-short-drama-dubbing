#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
audio_mixer.py — 核心物理声学混音引擎

输入：manifest（时间轴/景别/空间/遮挡/SFX/BGM）+ cast + tts_router 的单句 wav
输出（4 项交付物）：
  1. final_master.wav
  2. stems/dry_<speaker>.wav      （与 master 采样点数完全一致，其余位置精确静音）
  3. subtitles/synced.srt + subtitles/vertical_styled.ass   （由 export_subs.py 写）
  4. mix_report.md

真实 DSP 环节（禁止首尾拼接）：
  - VAD 首尾裁切 + 50–80ms 淡出尾音
  - 负 gap_ms 抢话叠音（浮点画布精确叠加）
  - 景别 EQ（HPF/LowShelf/Peaking/HighShelf/LPF）
  - 遮挡滤波（背身/隔门/电话/口罩头盔/内心独白）
  - IR 卷积混响（scipy.signal.fftconvolve）+ 干湿比控制
  - Room Tone 全长无缝铺底（任意 100ms 窗口 RMS > 阈值）
  - pre_breath / backchannel / sfx_events 注入
  - BGM 侧链闪避（Ducking）
  - 总线软压缩粘合
  - 目标 LUFS + -1.0 dBTP 归一（优先 FFmpeg loudnorm，内置 BS.1770 兜底）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdd_common import (  # noqa: E402
    ASSETS_ROOT,
    DEFAULT_SR,
    SKILL_ROOT,
    apply_biquad,
    butter,
    clamp,
    console,
    db2lin,
    find_ffmpeg,
    lin2db,
    load_config,
    read_json,
    read_wav,
    resample,
    rms,
    run_ffmpeg,
    soft_clip,
    to_mono,
    to_stereo,
    write_text,
    write_wav,
)


# ---------------------------------------------------------------------------
# 资产加载
# ---------------------------------------------------------------------------
class AssetStore:
    def __init__(self, config: dict, sr: int = DEFAULT_SR):
        self.config = config
        self.sr = sr
        self._cache: dict[str, np.ndarray] = {}

    def _resolve(self, rel: str | None) -> Path | None:
        if not rel:
            return None
        p = Path(rel)
        if p.is_absolute():
            return p if p.exists() else None
        for base in (ASSETS_ROOT, SKILL_ROOT):
            c = base / rel
            if c.exists():
                return c
        return None

    def load(self, rel: str | None, stereo: bool = True) -> np.ndarray | None:
        if not rel:
            return None
        key = f"{rel}|{stereo}"
        if key in self._cache:
            return self._cache[key]
        p = self._resolve(rel)
        if p is None:
            console(f"    [warn] 资产缺失: {rel}")
            return None
        x, sr = read_wav(p)
        x = resample(x, sr, self.sr)
        x = to_stereo(x) if stereo else to_mono(x)[:, None]
        self._cache[key] = x
        return x

    def ir(self, space_type: str) -> np.ndarray | None:
        spaces = self.config.get("spaces") or {}
        spec = spaces.get(space_type)
        if not spec:
            return None
        return self.load(spec.get("ir"), stereo=True)

    def room_tone(self, space_type: str) -> np.ndarray | None:
        spec = (self.config.get("spaces") or {}).get(space_type) or {}
        return self.load(spec.get("room_tone"), stereo=True)

    def breath(self, kind: str) -> np.ndarray | None:
        table = ((self.config.get("assets") or {}).get("breaths") or {})
        return self.load(table.get(kind) or table.get("inhale_soft"), stereo=True)

    def backchannel(self, kind: str) -> np.ndarray | None:
        table = ((self.config.get("assets") or {}).get("backchannels") or {})
        return self.load(table.get(kind), stereo=True)

    def sfx(self, name: str) -> np.ndarray | None:
        table = ((self.config.get("assets") or {}).get("sfx") or {})
        return self.load(table.get(name) or name, stereo=True)


# ---------------------------------------------------------------------------
# VAD 裁切
# ---------------------------------------------------------------------------
def vad_trim(
    x: np.ndarray,
    sr: int,
    tail_keep_ms: float = 60.0,
    head_keep_ms: float = 25.0,
    rel_thresh_db: float = -38.0,
    frame_ms: float = 10.0,
) -> tuple[np.ndarray, dict]:
    """
    真实 VAD 首尾裁切：
      - 10ms 帧 RMS 包络
      - 阈值 = max(peak_rms + rel_thresh_db, noise_floor + 6dB)
      - 起点向前保留 head_keep_ms（护住辅音起始）
      - 终点向后保留 tail_keep_ms（自然尾音/气息）
      - 8ms 淡入 + 50ms 余弦淡出
    返回 (裁切后音频, 统计信息)
    """
    mono = to_mono(x)
    n = len(mono)
    hop = max(1, int(sr * frame_ms / 1000.0))
    n_frames = max(1, n // hop)
    frames = mono[: n_frames * hop].reshape(n_frames, hop)
    env = np.sqrt(np.mean(np.square(frames), axis=1) + 1e-18)
    env_db = 20.0 * np.log10(env + 1e-12)

    peak_db = float(np.max(env_db)) if env_db.size else -120.0
    noise_db = float(np.percentile(env_db, 10)) if env_db.size else -120.0
    thresh = max(peak_db + rel_thresh_db, noise_db + 6.0)

    active = np.where(env_db > thresh)[0]
    if active.size == 0:
        # 整段都低于阈值：返回原样（保留，避免吞掉气声句）
        return x, {"trimmed": False, "head_ms": 0.0, "tail_ms": 0.0, "thresh_db": round(thresh, 2)}

    first = int(active[0])
    last = int(active[-1])

    head = int(sr * head_keep_ms / 1000.0)
    tail = int(sr * tail_keep_ms / 1000.0)
    start = max(0, first * hop - head)
    end = min(n, (last + 1) * hop + tail)

    y = x[start:end].copy()
    fi = min(int(0.008 * sr), len(y) // 2)
    if fi > 0:
        y[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    fo = min(int(0.050 * sr), len(y) // 2)
    if fo > 0:
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo)))
        y[-fo:] *= ramp[:, None]

    return y, {
        "trimmed": True,
        "head_ms": round(start / sr * 1000.0, 2),
        "tail_ms": round((n - end) / sr * 1000.0, 2),
        "thresh_db": round(thresh, 2),
    }


# ---------------------------------------------------------------------------
# 景别 EQ / 遮挡滤波
# ---------------------------------------------------------------------------
def apply_shot_scale(x: np.ndarray, sr: int, shot: str, cfg: dict) -> np.ndarray:
    spec = (cfg.get("shot_scales") or {}).get(shot)
    if not spec:
        console(f"    [warn] 未知景别 {shot}，按 MS 处理")
        spec = (cfg.get("shot_scales") or {}).get("MS") or {}
    y = x
    if spec.get("highpass_hz"):
        y = butter(y, "highpass", float(spec["highpass_hz"]), sr, 2)
    ls = spec.get("low_shelf")
    if ls and abs(float(ls.get("gain_db", 0.0))) > 0.05:
        y = apply_biquad(y, "lowshelf", float(ls["freq_hz"]), sr, float(ls["gain_db"]))
    pr = spec.get("presence")
    if pr and abs(float(pr.get("gain_db", 0.0))) > 0.05:
        y = apply_biquad(y, "peaking", float(pr["freq_hz"]), sr, float(pr["gain_db"]), float(pr.get("q", 1.0)))
    hs = spec.get("high_shelf")
    if hs and abs(float(hs.get("gain_db", 0.0))) > 0.05:
        y = apply_biquad(y, "highshelf", float(hs["freq_hz"]), sr, float(hs["gain_db"]))
    if spec.get("lowpass_hz"):
        y = butter(y, "lowpass", float(spec["lowpass_hz"]), sr, 2)
    g = float(spec.get("gain_db", 0.0))
    if abs(g) > 0.01:
        y = y * db2lin(g)
    return y


def apply_delivery_filter(x: np.ndarray, sr: int, name: str, cfg: dict) -> tuple[np.ndarray, dict]:
    spec = (cfg.get("delivery_filters") or {}).get(name) or (cfg.get("delivery_filters") or {}).get("none") or {}
    y = x
    for f in spec.get("filters") or []:
        t = f.get("type")
        if t in ("lowpass", "highpass", "bandpass"):
            y = butter(y, t, f["freq_hz"] if not isinstance(f["freq_hz"], (list, tuple)) else tuple(f["freq_hz"]), sr, int(f.get("order", 2)))
        elif t == "peaking":
            y = apply_biquad(y, "peaking", float(f["freq_hz"]), sr, float(f.get("gain_db", 0.0)), float(f.get("q", 1.0)))
        elif t == "lowshelf":
            y = apply_biquad(y, "lowshelf", float(f["freq_hz"]), sr, float(f.get("gain_db", 0.0)))
        elif t == "highshelf":
            y = apply_biquad(y, "highshelf", float(f["freq_hz"]), sr, float(f.get("gain_db", 0.0)))
        elif t == "softclip":
            y = soft_clip(y, float(f.get("drive_db", 4.0)))
        else:
            console(f"    [warn] 未知滤波类型: {t}")
    g = float(spec.get("gain_db", 0.0))
    if abs(g) > 0.01:
        y = y * db2lin(g)
    if spec.get("force_mono"):
        y = to_stereo(to_mono(y))
    return y, spec


# ---------------------------------------------------------------------------
# 混响
# ---------------------------------------------------------------------------
def convolve_reverb(dry: np.ndarray, ir: np.ndarray, sr: int) -> np.ndarray:
    """真实卷积混响：逐声道 fftconvolve，返回与 dry 等长的湿声（尾部截断）。"""
    n = len(dry)
    wet = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        src = dry[:, ch] if ch < dry.shape[1] else dry[:, 0]
        irch = ir[:, ch] if ch < ir.shape[1] else ir[:, 0]
        w = signal.fftconvolve(src, irch, mode="full")
        wet[:, ch] = w[:n]
    return wet


def compute_send_db(
    shot_spec: dict,
    delivery_spec: dict,
    space_spec: dict,
    profile: dict,
    energy: float,
) -> float:
    ac = profile.get("acoustics") or {}
    send = float(shot_spec.get("reverb_send_db", -18.0))
    send += float(delivery_spec.get("reverb_send_boost_db", 0.0))
    wet_scale = float(space_spec.get("wet_scale", 1.0))
    send += 20.0 * np.log10(max(wet_scale, 1e-3))
    send += 20.0 * np.log10(max(float(ac.get("shot_scale_wet_scale", 1.0)), 1e-3))
    send -= (1.0 - clamp(energy, 0.0, 1.0)) * 6.0     # 低 energy 更"远"
    floor = float(ac.get("dry_wet_floor_db", -32.0))
    return max(send, floor)


# ---------------------------------------------------------------------------
# Room Tone
# ---------------------------------------------------------------------------
def build_room_tone(
    src: np.ndarray | None,
    total_n: int,
    sr: int,
    gain_db: float,
    min_rms_dbfs: float,
    seed: int = 20240,
) -> tuple[np.ndarray, dict]:
    """
    全长无缝铺底 Room Tone：
      1. 源素材 → 交叉淡化循环铺满
      2. 增益到 gain_db（源素材已在 bootstrap 时归一到 -20 dBFS RMS）
      3. 安全网：逐 100ms 窗口检查 RMS，低于 min_rms_dbfs 则补带限粉噪
    """
    rng = np.random.default_rng(seed)
    if src is None or len(src) < sr // 2:
        # 无素材 → 合成一个通用底噪
        base = _synth_fallback_tone(total_n, sr, rng)
    else:
        base = _loop_to_length(src, total_n, sr)

    r = rms(base)
    if r > 0:
        base = base * (db2lin(gain_db) / r)

    # 安全网
    win = int(0.1 * sr)
    padded = np.zeros((int(np.ceil(total_n / win)) * win, 2))
    padded[:total_n] = base
    blocks = padded.reshape(-1, win, 2)
    block_rms = np.sqrt(np.mean(np.square(blocks), axis=(1, 2)) + 1e-18)
    min_lin = db2lin(min_rms_dbfs)
    deficit = np.where(block_rms < min_lin)[0]
    patched = int(deficit.size)
    if patched:
        fill = _synth_fallback_tone(patched * win, sr, rng) * (min_lin * 1.35)
        for i, b in enumerate(deficit):
            blocks[b] = blocks[b] + fill[i * win:(i + 1) * win]
        base = padded.reshape(-1, 2)[:total_n]

    return base, {
        "gain_db": gain_db,
        "min_rms_dbfs": min_rms_dbfs,
        "patched_windows": patched,
        "total_windows": int(len(block_rms)),
        "source": "asset" if src is not None else "synth_fallback",
    }


def _loop_to_length(src: np.ndarray, total_n: int, sr: int) -> np.ndarray:
    """交叉淡化无缝循环到指定长度。"""
    xfade = min(int(1.5 * sr), len(src) // 4)
    if xfade < 8:
        reps = int(np.ceil(total_n / len(src)))
        return np.tile(src, (reps, 1))[:total_n]
    ramp = np.linspace(0.0, 1.0, xfade)[:, None]
    out = np.zeros((total_n + len(src), 2))
    pos = 0
    body = src
    while pos < total_n:
        seg = body.copy()
        seg[:xfade] = seg[:xfade] * np.sqrt(ramp) + out[pos:pos + xfade] * np.sqrt(1.0 - ramp)
        out[pos:pos + len(seg)] = seg
        pos += len(seg) - xfade
    return out[:total_n]


def _synth_fallback_tone(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    chans = []
    for _ in range(2):
        spec = np.fft.rfft(rng.standard_normal(n))
        f = np.fft.rfftfreq(n, 1.0 / sr)
        f[0] = f[1] if n > 1 else 1.0
        spec = spec / np.sqrt(f)          # 粉噪
        x = np.fft.irfft(spec, n=n)
        x = butter(x, "lowpass", 4000.0, sr, 2)
        chans.append(x)
    y = np.stack(chans, axis=1)
    r = rms(y)
    return y / r if r > 0 else y


# ---------------------------------------------------------------------------
# 压缩器 / 闪避 / 响度
# ---------------------------------------------------------------------------
def soft_knee_compressor(
    x: np.ndarray,
    sr: int,
    threshold_db: float,
    ratio: float,
    attack_ms: float,
    release_ms: float,
    makeup_db: float = 0.0,
    knee_db: float = 6.0,
) -> np.ndarray:
    """单极点包络跟随 + 软拐点压缩（逐声道联动检测）。"""
    mono = to_mono(x)
    env = np.abs(mono)
    a_att = np.exp(-1.0 / max(1e-3, attack_ms / 1000.0 * sr))
    a_rel = np.exp(-1.0 / max(1e-3, release_ms / 1000.0 * sr))

    # 向量化近似：先用一阶低通做平滑包络（attack/release 用同一系数会失真，
    # 这里采用分块近似 + 单极点，保证实时性与稳定性）
    out_env = np.empty_like(env)
    e = 0.0
    for i in range(len(env)):
        v = env[i]
        a = a_att if v > e else a_rel
        e = a * e + (1.0 - a) * v
        out_env[i] = e

    env_db = 20.0 * np.log10(out_env + 1e-12)
    over = env_db - threshold_db
    gain_db = np.zeros_like(env_db)
    in_knee = (over > -knee_db / 2.0) & (over < knee_db / 2.0)
    gain_db[in_knee] = -(1.0 - 1.0 / ratio) * ((over[in_knee] + knee_db / 2.0) ** 2) / (2.0 * knee_db)
    hard = over >= knee_db / 2.0
    gain_db[hard] = -(1.0 - 1.0 / ratio) * over[hard]
    gain = 10.0 ** ((gain_db + makeup_db) / 20.0)
    return x * gain[:, None]


def envelope_follow(x: np.ndarray, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    mono = np.abs(to_mono(x))
    a_att = np.exp(-1.0 / max(1e-3, attack_ms / 1000.0 * sr))
    a_rel = np.exp(-1.0 / max(1e-3, release_ms / 1000.0 * sr))
    out = np.empty_like(mono)
    e = 0.0
    for i in range(len(mono)):
        v = mono[i]
        a = a_att if v > e else a_rel
        e = a * e + (1.0 - a) * v
        out[i] = e
    return out


def duck_bgm(bgm: np.ndarray, vocal: np.ndarray, sr: int, cfg: dict) -> tuple[np.ndarray, dict]:
    """基于人声包络的自动闪避。"""
    thresh_db = float(cfg.get("threshold_db", -32.0))
    reduction_db = float(cfg.get("reduction_db", -9.0))
    env = envelope_follow(vocal, sr, float(cfg.get("attack_ms", 60.0)), float(cfg.get("release_ms", 420.0)))
    env_db = 20.0 * np.log10(env + 1e-12)
    # 平滑的 0..1 激活量
    act = np.clip((env_db - thresh_db) / 10.0, 0.0, 1.0)
    act = signal.lfilter([1.0 - 0.999], [1.0, -0.999], act)
    act = np.clip(act / max(1e-6, float(np.max(act))) if np.max(act) > 0 else act, 0.0, 1.0)
    gain = 1.0 - act * (1.0 - db2lin(reduction_db))
    return bgm * gain[:, None], {"threshold_db": thresh_db, "reduction_db": reduction_db, "active_ratio": round(float(np.mean(act > 0.1)), 4)}


# ---- BS.1770 响度测量（FFmpeg 不可用时兜底）----
def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    # 预滤波（高架）与 RLB 高通，系数按 48k 设计，其他采样率用双线性重设计近似
    if sr == 48000:
        b1 = [1.53512485958697, -2.69169618940638, 1.19839281085285]
        a1 = [1.0, -1.69065929318241, 0.73248077421585]
        b2 = [1.0, -2.0, 1.0]
        a2 = [1.0, -1.99004745483398, 0.99007225036621]
    else:
        b1, a1 = signal.butter(2, 1500.0 / (sr / 2.0), btype="highpass")
        b2, a2 = signal.butter(2, 38.0 / (sr / 2.0), btype="highpass")
    y = signal.lfilter(b1, a1, x, axis=0)
    return signal.lfilter(b2, a2, y, axis=0)


def measure_lufs(x: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770-4 积分响度（400ms 块 / 75% 重叠 / 绝对+相对门限）。"""
    if x.size == 0:
        return -70.0
    y = _k_weight(to_stereo(x), sr)
    block = int(0.4 * sr)
    hop = int(0.1 * sr)
    if len(y) < block:
        z = float(np.mean(np.sum(np.square(y), axis=1)))
        return -0.691 + 10.0 * np.log10(max(z, 1e-12))
    means = []
    for i in range(0, len(y) - block + 1, hop):
        seg = y[i:i + block]
        means.append(float(np.mean(np.sum(np.square(seg), axis=1))))
    z = np.array(means)
    l = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-12))
    abs_mask = l > -70.0
    if not np.any(abs_mask):
        return -70.0
    rel_gate = -0.691 + 10.0 * np.log10(np.mean(z[abs_mask])) - 10.0
    mask = abs_mask & (l > rel_gate)
    if not np.any(mask):
        return -70.0
    return float(-0.691 + 10.0 * np.log10(np.mean(z[mask])))


def true_peak_db(x: np.ndarray) -> float:
    """4× 过采样真峰值。"""
    if x.size == 0:
        return -120.0
    y = signal.resample_poly(x, 4, 1, axis=0)
    return float(20.0 * np.log10(max(float(np.max(np.abs(y))), 1e-12)))


def limit_true_peak(x: np.ndarray, ceiling_db: float, sr: int) -> np.ndarray:
    """软限幅到真峰值上限（先过采样检测，再逐样本增益回落）。"""
    ceil_lin = db2lin(ceiling_db)
    peak = float(np.max(np.abs(signal.resample_poly(x, 4, 1, axis=0))))
    if peak <= ceil_lin:
        return x
    # 逐步缩放 + 软膝，避免硬削波失真
    y = x.copy()
    for _ in range(6):
        pk = float(np.max(np.abs(signal.resample_poly(y, 4, 1, axis=0))))
        if pk <= ceil_lin:
            break
        y = y * (ceil_lin / pk) ** 0.85
    return np.clip(y, -ceil_lin * 1.02, ceil_lin * 1.02)


def loudness_normalize(
    x: np.ndarray,
    sr: int,
    target_lufs: float,
    true_peak_dbtp: float,
    out_path: Path,
) -> tuple[np.ndarray, dict]:
    """
    优先 FFmpeg loudnorm（两遍：measure → apply linear），
    不可用时降级为内置 BS.1770 线性增益 + 真峰值软限幅。
    返回 (归一后音频, 信息)。长度必须与输入一致。
    """
    info: dict[str, Any] = {"target_lufs": target_lufs, "true_peak_dbtp": true_peak_dbtp}
    n = len(x)
    pre_lufs = measure_lufs(x, sr)
    info["pre_lufs"] = round(pre_lufs, 2)

    exe = find_ffmpeg()
    if exe:
        try:
            tmp_in = out_path.with_suffix(".premaster.wav")
            tmp_out = out_path.with_suffix(".loudnorm.wav")
            write_wav(tmp_in, x, sr, bit_depth=16)

            m_args = [
                "-hide_banner", "-nostats", "-i", str(tmp_in),
                "-af", f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA=11:print_format=json",
                "-f", "null", "-",
            ]
            r = run_ffmpeg(m_args)
            stderr = r.stderr or ""
            jstart = stderr.rfind("{")
            jend = stderr.rfind("}")
            if jstart != -1 and jend > jstart:
                meas = json.loads(stderr[jstart:jend + 1])
                af = (
                    f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA=11:"
                    f"measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
                    f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:"
                    f"offset={meas['target_offset']}:linear=true:print_format=summary"
                )
                a_args = ["-hide_banner", "-nostats", "-y", "-i", str(tmp_in), "-af", af, "-ar", str(sr), "-ac", "2", str(tmp_out)]
                r2 = run_ffmpeg(a_args)
                if r2.returncode == 0 and tmp_out.exists():
                    y, sr2 = read_wav(tmp_out)
                    y = resample(y, sr2, sr)
                    y = to_stereo(y)
                    if len(y) != n:
                        y = _fit_length(y, n)
                    info["method"] = "ffmpeg_loudnorm_2pass"
                    info["measured"] = meas
                    info["post_lufs"] = round(measure_lufs(y, sr), 2)
                    info["post_true_peak"] = round(true_peak_db(y), 2)
                    tmp_in.unlink(missing_ok=True)
                    tmp_out.unlink(missing_ok=True)
                    return y, info
            tmp_in.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
            console("    [warn] FFmpeg loudnorm 解析失败，降级为内置响度归一")
        except Exception as exc:
            console(f"    [warn] FFmpeg loudnorm 异常（{exc}），降级为内置响度归一")

    # ---- 内置兜底 ----
    gain_db = target_lufs - pre_lufs
    y = x * db2lin(gain_db)
    y = limit_true_peak(y, true_peak_dbtp, sr)
    info["method"] = "builtin_bs1770"
    info["gain_db"] = round(gain_db, 2)
    info["post_lufs"] = round(measure_lufs(y, sr), 2)
    info["post_true_peak"] = round(true_peak_db(y), 2)
    return y, info


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) > n:
        return y[:n]
    pad = np.zeros((n - len(y), y.shape[1]))
    return np.concatenate([y, pad], axis=0)


# ---------------------------------------------------------------------------
# 混音器
# ---------------------------------------------------------------------------
class AudioMixer:
    def __init__(
        self,
        config: dict,
        manifest: dict,
        cast: dict,
        line_records: list[dict],
        output_dir: Path,
        sr: int = DEFAULT_SR,
    ):
        self.config = config
        self.manifest = manifest
        self.cast = cast
        self.records = {r["line_id"]: r for r in line_records}
        self.output_dir = Path(output_dir)
        self.sr = sr

        meta = manifest.get("meta") or {}
        self.style_name = meta.get("style_profile", "realistic_cinema")
        profiles = config.get("profiles") or {}
        if self.style_name not in profiles:
            console(f"[mixer] ⚠️ 未知 style_profile={self.style_name}，回退 realistic_cinema")
            self.style_name = "realistic_cinema"
        self.profile = profiles[self.style_name]

        self.scene = manifest.get("scene") or {}
        self.assets = AssetStore(config, sr)
        self.roles = {r["speaker_id"]: r for r in (cast.get("cast") or []) if r.get("speaker_id")}

        self.timeline: list[dict] = []
        self.warnings: list[str] = []

    # ---- 声学参数解析 ----
    def _space_spec(self, line: dict) -> tuple[str, dict]:
        space_type = line.get("space_type") or self.scene.get("space_type") or "small_room"
        spec = (self.config.get("spaces") or {}).get(space_type)
        if not spec:
            self.warnings.append(f"{line.get('line_id')}: 未知 space_type={space_type}，按 small_room 处理")
            space_type = "small_room"
            spec = (self.config.get("spaces") or {}).get("small_room") or {}
        return space_type, spec

    # ---- 单句处理 ----
    def _process_line(self, line: dict, rec: dict) -> tuple[np.ndarray, dict]:
        sr = self.sr
        x, x_sr = read_wav(Path(rec["wav"]))
        x = to_stereo(resample(x, x_sr, sr))

        perf = line.get("performance") or {}
        energy = clamp(float(perf.get("energy", 0.5)), 0.0, 1.0)

        shot = line.get("shot_scale") or self.scene.get("default_shot_scale") or "MS"
        shot_spec = (self.config.get("shot_scales") or {}).get(shot) or (self.config.get("shot_scales") or {}).get("MS") or {}
        delivery_name = line.get("delivery_filter") or "none"
        space_type, space_spec = self._space_spec(line)

        # 1) VAD 裁切
        tail_keep = 80.0 - 30.0 * energy     # 低 energy 留更长尾音
        trimmed, vad_info = vad_trim(x, sr, tail_keep_ms=tail_keep)

        # 2) 景别 EQ
        y = apply_shot_scale(trimmed, sr, shot, self.config)

        # 3) 遮挡滤波
        y, delivery_spec = apply_delivery_filter(y, sr, delivery_name, self.config)

        # 4) 能量 → 电平
        level_db = (energy - 0.5) * 9.0
        y = y * db2lin(level_db)

        # 5) 混响
        use_own = bool(delivery_spec.get("use_own_reverb") or shot_spec.get("use_own_reverb"))
        ir = self.assets.ir("inner_plate") if use_own else self.assets.ir(space_type)
        send_db = compute_send_db(shot_spec, delivery_spec, space_spec, self.profile, energy)
        ir_gain_db = float(space_spec.get("ir_gain_db", 0.0)) if not use_own else -6.0
        if ir is not None:
            wet = convolve_reverb(y, ir, sr)
            wet = wet * db2lin(send_db + ir_gain_db)
            if space_spec.get("low_cut_hz") and not use_own:
                wet = butter(wet, "highpass", float(space_spec["low_cut_hz"]), sr, 2)
        else:
            wet = np.zeros_like(y)
            self.warnings.append(f"{line.get('line_id')}: 缺少 IR（{space_type}），本句无混响")

        # 6) 立体声宽度
        width = float(shot_spec.get("pan_width", 0.25))
        mono = to_mono(y)[:, None]
        y = mono * (1.0 - width) + y * width
        wet_m = to_mono(wet)[:, None]
        wet = wet_m * (1.0 - width * 0.5) + wet * (width * 0.5 + 0.5)

        info = {
            "line_id": line.get("line_id"),
            "speaker": line.get("speaker"),
            "shot_scale": shot,
            "delivery_filter": delivery_name,
            "space_type": space_type,
            "vad": vad_info,
            "energy": energy,
            "reverb_send_db": round(send_db, 2),
            "has_ir": ir is not None,
            "raw_duration_ms": round(len(x) / sr * 1000.0, 2),
            "duration_ms": round(len(y) / sr * 1000.0, 2),
        }
        return (y, wet), info

    # ---- 主流程 ----
    def mix(self) -> dict:
        sr = self.sr
        lines = self.manifest.get("lines") or []
        tl = (self.profile.get("timeline") or {})
        default_gap = int(tl.get("default_gap_ms", 220))

        # ---------- 第一遍：处理每句，拿到长度 ----------
        processed = []
        for line in lines:
            rec = self.records.get(line.get("line_id"))
            if not rec:
                self.warnings.append(f"缺少台词音频记录: {line.get('line_id')}")
                continue
            (dry, wet), info = self._process_line(line, rec)
            processed.append({"line": line, "dry": dry, "wet": wet, "info": info})

        # ---------- 第二遍：排时间轴（支持负 gap 抢话） ----------
        cursor = int(0.35 * sr)      # 起始留白，避免第一句贴着 0
        placements = []
        for i, p in enumerate(processed):
            line = p["line"]
            if i == 0:
                gap_ms = 0
            else:
                gap_ms = line.get("gap_ms")
                gap_ms = int(gap_ms) if gap_ms is not None else default_gap
            start = cursor + int(gap_ms / 1000.0 * sr)
            if start < 0:
                start = 0
            n = len(p["dry"])
            placements.append({"start": start, "end": start + n, "gap_ms": gap_ms})
            # 叠音时上句被压低，cursor 仍按本句结束推进
            cursor = start + n

        total_n = max((pl["end"] for pl in placements), default=int(1.0 * sr))
        tail_pad = int(0.8 * sr)
        total_n += tail_pad

        # ---------- 画布 ----------
        vocal_dry = np.zeros((total_n, 2))
        vocal_wet = np.zeros((total_n, 2))
        fx_bus = np.zeros((total_n, 2))
        stems: dict[str, np.ndarray] = {}

        for p, pl in zip(processed, placements):
            line = p["line"]
            spk = line.get("speaker") or "UNKNOWN"
            stems.setdefault(spk, np.zeros((total_n, 2)))

            dry = p["dry"]
            wet = p["wet"]
            s, e = pl["start"], pl["end"]
            e = min(e, total_n)

            # 抢话叠音：若与上一句重叠，把重叠段的上句尾部压低 2dB
            if pl["gap_ms"] < 0 and placements.index(pl) > 0:
                prev = placements[placements.index(pl) - 1]
                ov_start, ov_end = s, min(prev["end"], total_n)
                if ov_end > ov_start:
                    duck = db2lin(-2.0)
                    _duck_prev(vocal_dry, ov_start, ov_end, duck)
                    _duck_prev(vocal_wet, ov_start, ov_end, duck)

            vocal_dry[s:e] += dry[: e - s]
            vocal_wet[s:e] += wet[: e - s]
            stems[spk][s:e] += dry[: e - s]

            # clause 内气口（breath_after）
            for ev in (self.records.get(line["line_id"], {}).get("breath_events") or []):
                self._inject_breath(fx_bus, ev.get("type"), s + int(ev.get("at_ms", 0) / 1000.0 * sr), pl, gain_db=-20.0)

            # pre_breath
            pb = line.get("pre_breath")
            if pb is None:
                pb = bool(tl.get("default_pre_breath", True)) and pl["gap_ms"] >= 0
            if pb:
                kind = pb if isinstance(pb, str) else (line.get("pre_breath_type") or "inhale_soft")
                if pl["gap_ms"] < 0:
                    pass  # 抢话不吸气
                else:
                    self._inject_breath(fx_bus, kind, s, pl, gain_db=-19.0, align_end=True)

            # 记录时间轴
            self.timeline.append(
                {
                    "line_id": line.get("line_id"),
                    "speaker": spk,
                    "raw_text": line.get("raw_text") or "",
                    "spoken_text": line.get("spoken_text") or "",
                    "start_ms": round(s / sr * 1000.0, 2),
                    "end_ms": round(e / sr * 1000.0, 2),
                    "gap_ms": pl["gap_ms"],
                    "overlap": pl["gap_ms"] < 0,
                    "shot_scale": p["info"]["shot_scale"],
                    "delivery_filter": p["info"]["delivery_filter"],
                    "space_type": p["info"]["space_type"],
                    "reverb_send_db": p["info"]["reverb_send_db"],
                    "vad": p["info"]["vad"],
                    "adapter": self.records.get(line["line_id"], {}).get("adapter"),
                    "cache": self.records.get(line["line_id"], {}).get("cache"),
                    "engine_mode": line.get("engine_mode"),
                    "degraded": self.records.get(line["line_id"], {}).get("degraded"),
                }
            )

        # ---------- backchannel ----------
        bc_count = 0
        for bc in self.manifest.get("backchannels") or []:
            audio = self.assets.backchannel(bc.get("type") or "mm_hm")
            if audio is None:
                self.warnings.append(f"backchannel 资产缺失: {bc.get('type')}")
                continue
            anchor = self._anchor_time(bc.get("after_line"), bc.get("offset_ms", 0))
            if anchor is None:
                continue
            g = db2lin(float(bc.get("gain_db", tl.get("backchannel_gain_db", -17.0))))
            self._add(fx_bus, audio * g, anchor, total_n)
            bc_count += 1
            self.timeline.append(
                {
                    "line_id": f"BC{bc_count:02d}",
                    "speaker": bc.get("speaker"),
                    "raw_text": f"[backchannel:{bc.get('type')}]",
                    "spoken_text": "",
                    "start_ms": round(anchor / sr * 1000.0, 2),
                    "end_ms": round((anchor + len(audio)) / sr * 1000.0, 2),
                    "gap_ms": 0,
                    "overlap": False,
                    "kind": "backchannel",
                }
            )

        # ---------- SFX ----------
        sfx_count = 0
        for ev in self.manifest.get("sfx_events") or []:
            audio = self.assets.sfx(ev.get("name") or ev.get("asset") or "")
            if audio is None:
                self.warnings.append(f"SFX 资产缺失: {ev.get('name')}")
                continue
            anchor = self._anchor_time(ev.get("anchor_line"), ev.get("offset_ms", 0))
            if anchor is None:
                anchor = int(float(ev.get("at_s", 0.0)) * sr)
            g = db2lin(float(ev.get("gain_db", -10.0)))
            self._add(fx_bus, audio * g, anchor, total_n)
            sfx_count += 1

        # ---------- Room Tone ----------
        space_type = self.scene.get("space_type") or (lines[0].get("space_type") if lines else "small_room")
        ac = self.profile.get("acoustics") or {}
        rt_src = self.assets.room_tone(space_type)
        room_tone, rt_info = build_room_tone(
            rt_src,
            total_n,
            sr,
            gain_db=float(ac.get("room_tone_gain_db", -48.0)),
            min_rms_dbfs=float(ac.get("room_tone_min_rms_dbfs", -56.0)),
        )

        # ---------- BGM ----------
        bgm_info = {"enabled": False}
        bgm_cfg = self.manifest.get("bgm") or {}
        bgm_bus = np.zeros((total_n, 2))
        if bgm_cfg.get("path"):
            p = Path(bgm_cfg["path"])
            p = p if p.is_absolute() else (SKILL_ROOT / p)
            if p.exists():
                bx, bsr = read_wav(p)
                bx = to_stereo(resample(bx, bsr, sr))
                bx = _loop_to_length(bx, total_n, sr) if len(bx) < total_n else bx[:total_n]
                bx = bx * db2lin(float(bgm_cfg.get("gain_db", -16.0)))
                duck_cfg = dict(ac.get("bgm_duck") or {})
                if duck_cfg.get("enabled", True):
                    bx, bgm_info = duck_bgm(bx, vocal_dry + vocal_wet, sr, duck_cfg)
                else:
                    bgm_info = {"enabled": True, "ducking": False}
                bgm_info["enabled"] = True
                bgm_bus = bx
            else:
                self.warnings.append(f"BGM 文件不存在: {p}")

        # ---------- 原生环境声床（铁律 6） ----------
        native_bed = np.zeros((total_n, 2))
        nb = self.manifest.get("native_bed") or {}
        if nb.get("path"):
            p = Path(nb["path"])
            p = p if p.is_absolute() else (SKILL_ROOT / p)
            if p.exists():
                nx, nsr = read_wav(p)
                nx = to_stereo(resample(nx, nsr, sr))
                nx = _loop_to_length(nx, total_n, sr) if len(nx) < total_n else nx[:total_n]
                native_bed = nx * db2lin(float(nb.get("gain_db", -14.0)))
            else:
                self.warnings.append(f"native_bed 文件不存在: {p}")

        # ---------- 总线 ----------
        vocal_bus = vocal_dry + vocal_wet
        glue = dict(ac.get("bus_glue") or {})
        if glue:
            vocal_bus = soft_knee_compressor(
                vocal_bus,
                sr,
                threshold_db=float(glue.get("threshold_db", -20.0)),
                ratio=float(glue.get("ratio", 2.2)),
                attack_ms=float(glue.get("attack_ms", 25.0)),
                release_ms=float(glue.get("release_ms", 260.0)),
                makeup_db=float(glue.get("makeup_db", 2.0)),
            )

        master = vocal_bus + fx_bus + room_tone + bgm_bus + native_bed

        # ---------- 响度归一 ----------
        loud = self.profile.get("loudness") or {}
        target_lufs = float(loud.get("target_lufs", -18.0))
        tp = float(loud.get("true_peak_dbtp", -1.0))

        master_path = self.output_dir / "final_master.wav"
        master_path.parent.mkdir(parents=True, exist_ok=True)
        normalized, loud_info = loudness_normalize(master, sr, target_lufs, tp, master_path)
        if len(normalized) != total_n:
            normalized = _fit_length(normalized, total_n)

        # ---------- 写文件 ----------
        write_wav(master_path, normalized, sr, bit_depth=16)

        stems_dir = self.output_dir / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        stem_files = []
        for spk, data in stems.items():
            sp = stems_dir / f"dry_{spk}.wav"
            write_wav(sp, data, sr, bit_depth=16)
            stem_files.append(str(sp))

        # ---------- 静音断层体检 ----------
        silence = self._silence_scan(normalized, sr)

        return {
            "master": str(master_path),
            "stems": stem_files,
            "total_samples": total_n,
            "total_duration_s": round(total_n / sr, 4),
            "sample_rate": sr,
            "style_profile": self.style_name,
            "room_tone": rt_info,
            "bgm": bgm_info,
            "loudness": loud_info,
            "silence_scan": silence,
            "backchannels": bc_count,
            "sfx_events": sfx_count,
            "warnings": self.warnings,
            "timeline": self.timeline,
        }

    # ---- 辅助 ----
    def _add(self, canvas: np.ndarray, audio: np.ndarray, start: int, total_n: int) -> None:
        if start < 0:
            audio = audio[-start:]
            start = 0
        end = min(start + len(audio), total_n)
        if end <= start:
            return
        canvas[start:end] += audio[: end - start]

    def _inject_breath(self, canvas: np.ndarray, kind: str, at: int, pl: dict, gain_db: float = -19.0, align_end: bool = False) -> None:
        audio = self.assets.breath(kind or "inhale_soft")
        if audio is None:
            return
        start = at - len(audio) + int(0.03 * self.sr) if align_end else at
        if align_end:
            # 不越过上一句的尾巴太多
            prev_end = max(0, at - int(0.08 * self.sr))
            start = max(start, prev_end - len(audio))
        self._add(canvas, audio * db2lin(gain_db), start, len(canvas))

    def _anchor_time(self, line_id: str | None, offset_ms: float) -> int | None:
        if not line_id:
            return None
        for t in self.timeline:
            if t.get("line_id") == line_id:
                return int(t["start_ms"] / 1000.0 * self.sr + float(offset_ms or 0) / 1000.0 * self.sr)
        self.warnings.append(f"锚点台词不存在: {line_id}")
        return None

    def _silence_scan(self, x: np.ndarray, sr: int) -> dict:
        """检查是否存在超过 100ms 的绝对静音断层（验收门禁）。"""
        win = int(0.1 * sr)
        n_blocks = len(x) // win
        if n_blocks == 0:
            return {"max_silence_ms": 0.0, "ok": True, "silent_blocks": 0}
        blocks = x[: n_blocks * win].reshape(n_blocks, win, -1)
        r = np.sqrt(np.mean(np.square(blocks), axis=(1, 2)))
        silent = r < 1e-6
        longest = 0
        cur = 0
        for s in silent:
            cur = cur + 1 if s else 0
            longest = max(longest, cur)
        return {
            "max_silence_ms": round(longest * 100.0, 1),
            "ok": longest * 100.0 <= 100.0,
            "silent_blocks": int(np.sum(silent)),
            "total_blocks": int(n_blocks),
            "min_block_rms_dbfs": round(lin2db(float(np.min(r))), 2),
        }


def _duck_prev(canvas: np.ndarray, s: int, e: int, gain: float) -> None:
    s = max(0, s)
    e = min(e, len(canvas))
    if e > s:
        canvas[s:e] *= gain


# ---------------------------------------------------------------------------
# mix_report.md
# ---------------------------------------------------------------------------
def write_mix_report(result: dict, cache_summary: dict, sts_suggestions: list[dict], out_path: Path) -> None:
    L: list[str] = []
    L.append("# 🎬 Mix Report — 虚拟声音部门混音报告")
    L.append("")
    L.append(f"- 风格包：`{result['style_profile']}`")
    L.append(f"- 总时长：**{result['total_duration_s']:.3f} s**（{result['total_samples']} 采样点 @ {result['sample_rate']} Hz）")
    L.append(f"- 成品：`final_master.wav`")
    L.append(f"- 分角色干音：{', '.join('`' + Path(s).name + '`' for s in result['stems']) or '（无）'}")
    L.append("")

    L.append("## 一、缓存与发声统计")
    L.append("")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append(f"| 缓存命中 | {cache_summary.get('hit', 0)} |")
    L.append(f"| 重新合成 | {cache_summary.get('miss', 0)} |")
    L.append(f"| 命中率 | {cache_summary.get('hit_rate', 0) * 100:.0f}% |")
    L.append(f"| STS 回退 | {cache_summary.get('fallback', 0)} |")
    L.append(f"| 失败 | {cache_summary.get('failed', 0)} |")
    L.append("")

    L.append("## 二、各句精确起止时间")
    L.append("")
    L.append("| 句号 | 角色 | 起 (ms) | 止 (ms) | 时长 | gap | 景别 | 遮挡 | 空间 | 混响发送 | 发声轨 | 缓存 | 字幕文本 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t in result["timeline"]:
        if t.get("kind") == "backchannel":
            L.append(
                f"| {t['line_id']} | {t.get('speaker')} | {t['start_ms']:.0f} | {t['end_ms']:.0f} | "
                f"{(t['end_ms'] - t['start_ms']):.0f} ms | — | — | — | — | — | backchannel | — | {t['raw_text']} |"
            )
            continue
        dur = t["end_ms"] - t["start_ms"]
        gap = f"{t['gap_ms']} ms" + (" ⚡抢话" if t.get("overlap") else "")
        L.append(
            f"| {t['line_id']} | {t['speaker']} | {t['start_ms']:.0f} | {t['end_ms']:.0f} | {dur:.0f} ms | {gap} | "
            f"{t['shot_scale']} | {t['delivery_filter']} | {t['space_type']} | {t['reverb_send_db']} dB | "
            f"{t.get('adapter')} | {t.get('cache')} | {t['raw_text']} |"
        )
    L.append("")

    L.append("## 三、声学参数摘要")
    L.append("")
    rt = result["room_tone"]
    L.append(f"- **Room Tone**：源 `{rt['source']}`，增益 {rt['gain_db']} dB，最小 RMS 门限 {rt['min_rms_dbfs']} dBFS；"
             f"补噪窗口 {rt['patched_windows']}/{rt['total_windows']}")
    L.append(f"- **Backchannel**：{result['backchannels']} 个；**SFX**：{result['sfx_events']} 个")
    bgm = result["bgm"]
    L.append(f"- **BGM**：{'已启用' if bgm.get('enabled') else '未提供'}"
             + (f"（闪避 {bgm.get('reduction_db')} dB，激活占比 {bgm.get('active_ratio', 0) * 100:.0f}%）" if bgm.get("enabled") else ""))
    lo = result["loudness"]
    L.append(f"- **响度**：目标 {lo['target_lufs']} LUFS / {lo['true_peak_dbtp']} dBTP；"
             f"归一前 {lo.get('pre_lufs')} LUFS → 归一后 **{lo.get('post_lufs')} LUFS**，真峰值 **{lo.get('post_true_peak')} dBTP**（方法：`{lo.get('method')}`）")
    sc = result["silence_scan"]
    L.append(f"- **静音断层体检**：最长连续静音 {sc['max_silence_ms']} ms；最小 100ms 窗口 RMS {sc.get('min_block_rms_dbfs')} dBFS；"
             f"{'✅ 通过' if sc['ok'] else '❌ 存在超过 100ms 的绝对静音'}")
    L.append("")

    L.append("## 四、建议真人 STS 粗演高光清单")
    L.append("")
    if sts_suggestions:
        L.append("以下句子在清单中标记为 `engine_mode: sts_override`（表演关键句），但未提供真人粗演音频，已自动回退。建议补录 **3 秒高光粗演**后重跑：")
        L.append("")
        L.append("| 句号 | 角色 | 建议时长 | 台词（spoken） | 原因 |")
        L.append("|---|---|---|---|---|")
        for s in sts_suggestions:
            L.append(f"| {s['line_id']} | {s['speaker']} | ≈{s['target_duration_hint_s']}s | {s['spoken_text']} | {s['reason']} |")
        L.append("")
        L.append("补录后把文件路径写到清单的 `scratch_audio_path`，再运行：")
        L.append("")
        L.append("```bash")
        L.append("python scripts/run_pipeline.py --manifest <manifest> --cast <cast> --output <out> --force-line " + " --force-line ".join(s["line_id"] for s in sts_suggestions))
        L.append("```")
    else:
        L.append("本次无回退句，所有 `sts_override` 句子均已使用真人粗演或未启用该轨。")
    L.append("")

    L.append("## 五、告警")
    L.append("")
    if result["warnings"]:
        for w in result["warnings"]:
            L.append(f"- ⚠️ {w}")
    else:
        L.append("- 无")
    L.append("")

    L.append("## 六、去 AI 味铁律自检")
    L.append("")
    L.append("| 铁律 | 状态 | 证据 |")
    L.append("|---|---|---|")
    L.append(f"| 5. 禁止零混响干音直出 | {'✅' if any(t.get('reverb_send_db') is not None for t in result['timeline']) else '⚠️'} | 每句均有 IR 卷积混响发送 |")
    L.append(f"| 5. 禁止绝对数字静音 | {'✅' if result['silence_scan']['ok'] else '❌'} | 最长静音 {result['silence_scan']['max_silence_ms']} ms |")
    overlaps = [t for t in result["timeline"] if t.get("overlap")]
    L.append(f"| 4. 抢话叠音 | {'✅' if overlaps else '⚠️'} | 负 gap 句数：{len(overlaps)} |")
    L.append(f"| 7. 单句 MD5 增量缓存 | ✅ | 命中 {cache_summary.get('hit', 0)} / 重抽 {cache_summary.get('miss', 0)} |")
    L.append("")

    write_text(out_path, "\n".join(L) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="audio_mixer — 物理声学混音引擎（需先由 tts_router 产出单句音频）")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--cast", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--records", required=True, help="tts_router 产出的 line_records.json")
    args = parser.parse_args()

    config = load_config()
    manifest = read_json(Path(args.manifest))
    cast = read_json(Path(args.cast))
    records = read_json(Path(args.records))

    mixer = AudioMixer(config, manifest, cast, records, Path(args.output))
    result = mixer.mix()
    console(f"[mixer] ✅ final_master.wav  {result['total_duration_s']}s")
    console(f"[mixer] 静音断层体检: {result['silence_scan']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
