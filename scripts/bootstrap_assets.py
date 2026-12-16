#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bootstrap_assets.py — 自动生成开箱即用的基础音频素材

目的：让 Skill 在**没有任何外部素材**的情况下也能立刻跑通全链路。
生成内容：
  - assets/irs/*.wav              11 个空间的真实感 IR 脉冲响应（立体声）
  - assets/room_tones/*.wav       10 种环境底噪（可无缝循环，立体声）
  - assets/breaths_backchannels/*.wav  呼吸/气口 + 听者反应
  - assets/sfx/*.wav              基础 SFX
  - assets/voices/README.md       声音圣经参考音说明（不生成假参考音）

所有素材均为确定性合成（固定随机种子），重复运行结果一致。
所有文件统一 48kHz / 16-bit PCM WAV。

用法:
    python scripts/bootstrap_assets.py [--force] [--root <skill_root>]
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def db2lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def normalize_peak(x: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    p = peak(x)
    if p <= 1e-9:
        return x
    return x * (db2lin(target_db) / p)


def normalize_energy(x: np.ndarray, target_db: float = 0.0) -> np.ndarray:
    """把信号能量归一到目标值（用于 IR）。"""
    e = float(np.sqrt(np.sum(np.square(x, dtype=np.float64))))
    if e <= 1e-12:
        return x
    return x * (db2lin(target_db) / e)


def butter_filter(x: np.ndarray, kind: str, freq, order: int = 2) -> np.ndarray:
    nyq = SR / 2.0
    if isinstance(freq, (tuple, list)):
        wn = [max(1e-4, min(0.999, f / nyq)) for f in freq]
    else:
        wn = max(1e-4, min(0.999, freq / nyq))
    sos = signal.butter(order, wn, btype=kind, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def colored_noise(n: int, rng: np.random.Generator, color: str = "white") -> np.ndarray:
    """生成白/粉/棕噪声（频域整形法，保证长度精确）。"""
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    f[0] = f[1] if n > 1 else 1.0
    if color == "pink":
        spec = spec / np.sqrt(f)
    elif color == "brown":
        spec = spec / f
    elif color == "white":
        pass
    else:
        raise ValueError(f"unknown noise color: {color}")
    out = np.fft.irfft(spec, n=n)
    m = np.max(np.abs(out))
    return out / m if m > 0 else out


def make_loopable(x: np.ndarray, xfade: int) -> np.ndarray:
    """把素材做成首尾交叉淡化可循环（返回长度 = len(x) - xfade）。"""
    n = len(x)
    if n <= xfade * 2:
        return x
    out_len = n - xfade
    out = x[:out_len].copy()
    ramp = np.linspace(0.0, 1.0, xfade)
    if x.ndim == 2:
        ramp = ramp[:, None]
    fade_in = x[out_len:out_len + xfade] * (1.0 - ramp)
    # 尾部与头部做等功率交叉
    head = out[:xfade] * np.sqrt(ramp)
    tail = fade_in * np.sqrt(1.0 - ramp)
    out[:xfade] = head + tail
    return out


def fade_edges(x: np.ndarray, fade_in: int, fade_out: int) -> np.ndarray:
    y = x.copy()
    if fade_in > 0:
        n = min(fade_in, len(y))
        y[:n] *= np.linspace(0.0, 1.0, n)
    if fade_out > 0:
        n = min(fade_out, len(y))
        y[-n:] *= np.linspace(1.0, 0.0, n)
    return y


def to_stereo(x: np.ndarray, width: float = 1.0) -> np.ndarray:
    """单声道 → 立体声。width=0 完全单声道，1 完全独立双声道。"""
    if x.ndim == 2:
        return x
    return np.stack([x, x], axis=1)


def write_wav(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if x.ndim == 1:
        x = to_stereo(x)
    x = np.clip(x, -1.0, 1.0)
    pcm = (x * 32767.0).astype(np.int16)
    wavfile.write(str(path), SR, pcm)


# ---------------------------------------------------------------------------
# IR 脉冲响应合成
# ---------------------------------------------------------------------------
def synth_ir(
    rt60: float,
    pre_delay_ms: float,
    n_early: int,
    early_span_ms: float,
    hf_damp: float,
    seed: int,
    length_s: float | None = None,
    metallic: float = 0.0,
    slapback_ms: float | None = None,
) -> np.ndarray:
    """
    合成一个"真实感"IR：
      - 早期反射：稀疏脉冲，幅度随时间衰减
      - 后期混响：指数衰减噪声，高频随时间衰减更快
      - 可选 slapback（走廊/街道）
      - 可选 metallic 梳状染色（科幻舱室）
    返回立体声 (n, 2)。
    """
    rng = np.random.default_rng(seed)
    if length_s is None:
        length_s = max(0.25, rt60 * 1.35)
    n = int(length_s * SR)
    out = np.zeros((n, 2), dtype=np.float64)

    pre = int(pre_delay_ms / 1000.0 * SR)

    # --- 直达声（极短脉冲）---
    if pre < n:
        out[pre, :] += 1.0

    # --- 早期反射 ---
    for i in range(n_early):
        t_ms = pre_delay_ms + rng.uniform(1.0, early_span_ms)
        idx = int(t_ms / 1000.0 * SR)
        if idx >= n:
            continue
        amp = (0.75 ** (i + 1)) * rng.uniform(0.5, 1.0)
        sign = rng.choice([-1.0, 1.0])
        pan = rng.uniform(0.15, 0.85)
        out[idx, 0] += sign * amp * math.cos(pan * math.pi / 2)
        out[idx, 1] += sign * amp * math.sin(pan * math.pi / 2)

    # --- slapback ---
    if slapback_ms:
        idx = int((pre_delay_ms + slapback_ms) / 1000.0 * SR)
        if idx < n:
            out[idx, 0] += 0.55
            out[idx + 7, 1] += 0.48

    # --- 后期混响 ---
    start = int((pre_delay_ms + early_span_ms * 0.6) / 1000.0 * SR)
    late_len = n - start
    if late_len > 64:
        t = np.arange(late_len) / SR
        decay = np.exp(-6.9078 * t / rt60)
        for ch in range(2):
            noise = rng.standard_normal(late_len)
            # 频率相关衰减：分 4 个频带，越高频衰减越快
            bands = [
                (None, 500.0, 1.0),
                (500.0, 2000.0, 0.85 * hf_damp),
                (2000.0, 6000.0, 0.65 * hf_damp),
                (6000.0, None, 0.40 * hf_damp),
            ]
            acc = np.zeros(late_len)
            for lo, hi, gain in bands:
                if lo is None:
                    b = butter_filter(noise, "lowpass", hi, 2)
                elif hi is None:
                    b = butter_filter(noise, "highpass", lo, 2)
                else:
                    b = butter_filter(noise, "bandpass", (lo, hi), 2)
                # 该频带自身额外衰减（高频 RT 更短）
                band_rt = rt60 * gain
                acc += b * np.exp(-6.9078 * t / max(0.05, band_rt)) * gain
            acc *= 0.9
            # 渐入，避免与早期反射硬接
            ramp = min(int(0.02 * SR), late_len)
            acc[:ramp] *= np.linspace(0.0, 1.0, ramp)
            out[start:, ch] += acc * 0.16

    # --- metallic 梳状染色 ---
    if metallic > 0:
        for ch in range(2):
            d = int((3.1 + ch * 0.7) / 1000.0 * SR)
            if d < n:
                comb = np.zeros(n)
                comb[d:] = out[:-d, ch] * 0.55
                out[:, ch] = out[:, ch] + comb * metallic

    # 尾部淡出
    fo = min(int(0.05 * SR), n)
    out[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]

    return normalize_energy(out, 0.0)


IR_SPECS = {
    "car_interior": dict(rt60=0.12, pre_delay_ms=4.0, n_early=12, early_span_ms=12.0, hf_damp=0.55, seed=101),
    "small_room": dict(rt60=0.28, pre_delay_ms=6.0, n_early=9, early_span_ms=22.0, hf_damp=0.80, seed=102),
    "living_room": dict(rt60=0.38, pre_delay_ms=9.0, n_early=10, early_span_ms=26.0, hf_damp=0.78, seed=103),
    "office": dict(rt60=0.45, pre_delay_ms=11.0, n_early=11, early_span_ms=30.0, hf_damp=0.72, seed=104),
    "corridor": dict(rt60=0.80, pre_delay_ms=14.0, n_early=6, early_span_ms=40.0, hf_damp=0.70, seed=105, slapback_ms=38.0),
    "street_exterior": dict(rt60=0.60, pre_delay_ms=22.0, n_early=4, early_span_ms=60.0, hf_damp=0.60, seed=106, slapback_ms=95.0),
    "large_hall": dict(rt60=1.90, pre_delay_ms=28.0, n_early=5, early_span_ms=55.0, hf_damp=0.66, seed=107),
    "bathroom_tile": dict(rt60=0.55, pre_delay_ms=3.0, n_early=8, early_span_ms=18.0, hf_damp=1.05, seed=108),
    "cave_tunnel": dict(rt60=2.60, pre_delay_ms=32.0, n_early=7, early_span_ms=70.0, hf_damp=0.52, seed=109),
    "sci_fi_ship": dict(rt60=0.50, pre_delay_ms=8.0, n_early=12, early_span_ms=24.0, hf_damp=0.85, seed=110, metallic=0.55),
    "inner_plate": dict(rt60=0.90, pre_delay_ms=18.0, n_early=0, early_span_ms=10.0, hf_damp=0.90, seed=111),
}


# ---------------------------------------------------------------------------
# Room Tone 合成
# ---------------------------------------------------------------------------
def _slow_lfo(n: int, rng: np.random.Generator, rate_hz: float, depth: float) -> np.ndarray:
    """缓慢随机起伏（用低通噪声实现）。"""
    k = max(8, int(n / SR * rate_hz * 4) + 8)
    pts = rng.uniform(-1.0, 1.0, k)
    xs = np.linspace(0, k - 1, n)
    lfo = np.interp(xs, np.arange(k), pts)
    lfo = butter_filter(lfo, "lowpass", max(0.2, rate_hz), 2)
    m = np.max(np.abs(lfo))
    lfo = lfo / m if m > 0 else lfo
    return 1.0 + depth * lfo


def _rain_layer(n: int, rng: np.random.Generator, density: float) -> np.ndarray:
    """车顶/地面雨点：高频颗粒脉冲。"""
    out = np.zeros(n)
    count = int(n / SR * density)
    idx = rng.integers(0, n, count)
    out[idx] += rng.uniform(0.2, 1.0, count) * rng.choice([-1.0, 1.0], count)
    out = butter_filter(out, "bandpass", (1800.0, 9000.0), 2)
    return out


def synth_room_tone(kind: str, seed: int, seconds: float = 12.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    chans = []
    for ch in range(2):
        r = np.random.default_rng(seed + ch * 977)
        if kind == "car_interior_rain_night":
            # 低频引擎嗡鸣 + 车顶雨点 + 密闭空间闷感
            t = np.arange(n) / SR
            engine = (
                0.50 * np.sin(2 * np.pi * 43.0 * t + 0.3)
                + 0.28 * np.sin(2 * np.pi * 86.0 * t + 1.1)
                + 0.14 * np.sin(2 * np.pi * 129.0 * t)
            )
            engine *= _slow_lfo(n, r, 0.35, 0.10)
            bed = butter_filter(colored_noise(n, r, "brown"), "lowpass", 420.0, 2) * 0.9
            rain = _rain_layer(n, r, density=900.0) * 0.55
            rain_wash = butter_filter(colored_noise(n, r, "white"), "bandpass", (1200.0, 7000.0), 2) * 0.10
            rain_wash *= _slow_lfo(n, r, 0.25, 0.35)
            x = 0.55 * engine + 0.50 * bed + rain + rain_wash
            x = butter_filter(x, "lowpass", 9500.0, 2)

        elif kind == "small_room_hum":
            t = np.arange(n) / SR
            bed = butter_filter(colored_noise(n, r, "pink"), "lowpass", 2600.0, 2)
            hum = 0.10 * np.sin(2 * np.pi * 50.0 * t) + 0.05 * np.sin(2 * np.pi * 100.0 * t + 0.7)
            air = butter_filter(colored_noise(n, r, "white"), "bandpass", (400.0, 3000.0), 2) * 0.05
            x = 0.75 * bed + hum + air

        elif kind == "living_room_air":
            bed = butter_filter(colored_noise(n, r, "brown"), "lowpass", 700.0, 2)
            fridge = butter_filter(colored_noise(n, r, "pink"), "bandpass", (90.0, 180.0), 2) * 0.5
            fridge *= _slow_lfo(n, r, 0.15, 0.20)
            air = butter_filter(colored_noise(n, r, "white"), "highpass", 2500.0, 2) * 0.03
            x = 0.8 * bed + fridge + air

        elif kind == "office_hvac":
            vent = butter_filter(colored_noise(n, r, "pink"), "bandpass", (200.0, 2200.0), 2)
            vent *= _slow_lfo(n, r, 0.2, 0.08)
            low = butter_filter(colored_noise(n, r, "brown"), "lowpass", 200.0, 2) * 0.5
            keys = np.zeros(n)
            count = int(seconds * 2.2)
            idx = r.integers(0, n, count)
            keys[idx] += r.uniform(0.2, 0.9, count)
            keys = butter_filter(keys, "bandpass", (2500.0, 6000.0), 2) * 0.25
            x = 0.7 * vent + low + keys

        elif kind == "corridor_fluorescent":
            t = np.arange(n) / SR
            ballast = (
                0.35 * np.sin(2 * np.pi * 100.0 * t)
                + 0.20 * np.sin(2 * np.pi * 200.0 * t + 0.5)
                + 0.10 * np.sin(2 * np.pi * 300.0 * t + 1.2)
            )
            bed = butter_filter(colored_noise(n, r, "pink"), "lowpass", 1800.0, 2) * 0.6
            x = ballast * 0.35 + bed

        elif kind == "street_city_night":
            bed = butter_filter(colored_noise(n, r, "brown"), "lowpass", 900.0, 2)
            traffic = butter_filter(colored_noise(n, r, "pink"), "bandpass", (120.0, 1200.0), 2)
            traffic *= _slow_lfo(n, r, 0.18, 0.45)
            hiss = butter_filter(colored_noise(n, r, "white"), "highpass", 3000.0, 2) * 0.04
            x = 0.7 * bed + 0.5 * traffic + hiss

        elif kind == "large_hall_air":
            bed = butter_filter(colored_noise(n, r, "brown"), "lowpass", 320.0, 2)
            air = butter_filter(colored_noise(n, r, "pink"), "bandpass", (300.0, 1500.0), 2) * 0.25
            x = bed + air

        elif kind == "bathroom_vent":
            vent = butter_filter(colored_noise(n, r, "pink"), "bandpass", (300.0, 3200.0), 2)
            t = np.arange(n) / SR
            vent *= 1.0 + 0.12 * np.sin(2 * np.pi * 23.0 * t)
            low = butter_filter(colored_noise(n, r, "brown"), "lowpass", 250.0, 2) * 0.4
            x = 0.8 * vent + low

        elif kind == "cave_drip_air":
            bed = butter_filter(colored_noise(n, r, "brown"), "lowpass", 240.0, 2)
            x = bed.copy()
            count = int(seconds * 0.7)
            for _ in range(count):
                idx = int(r.integers(0, max(1, n - 2400)))
                f0 = r.uniform(1400.0, 3200.0)
                m = int(0.045 * SR)
                tt = np.arange(m) / SR
                drip = np.sin(2 * np.pi * f0 * tt * (1.0 + 2.5 * tt)) * np.exp(-tt * 90.0)
                x[idx:idx + m] += drip * r.uniform(0.08, 0.22)
            x = butter_filter(x, "highpass", 30.0, 2)

        elif kind == "sci_fi_ship_hum":
            t = np.arange(n) / SR
            hum = (
                0.55 * np.sin(2 * np.pi * 60.0 * t)
                + 0.35 * np.sin(2 * np.pi * 90.0 * t + 0.4)
                + 0.22 * np.sin(2 * np.pi * 135.0 * t + 1.3)
                + 0.12 * np.sin(2 * np.pi * 180.0 * t + 2.0)
            )
            hum *= _slow_lfo(n, r, 0.3, 0.12)
            bed = butter_filter(colored_noise(n, r, "pink"), "bandpass", (250.0, 2400.0), 2) * 0.35
            x = 0.6 * hum + bed

        else:
            raise ValueError(f"unknown room tone: {kind}")

        chans.append(x)

    y = np.stack(chans, axis=1)
    # 归一到 -20 dBFS RMS（混音时再按 profile 调增益）
    r0 = rms(y)
    if r0 > 0:
        y = y * (db2lin(-20.0) / r0)
    # 做无缝循环
    y = make_loopable(y, int(1.5 * SR))
    return y


ROOM_TONE_SPECS = {
    "car_interior_rain_night": 201,
    "small_room_hum": 202,
    "living_room_air": 203,
    "office_hvac": 204,
    "corridor_fluorescent": 205,
    "street_city_night": 206,
    "large_hall_air": 207,
    "bathroom_vent": 208,
    "cave_drip_air": 209,
    "sci_fi_ship_hum": 210,
}


# ---------------------------------------------------------------------------
# 呼吸 / 气口 / 听者反应
# ---------------------------------------------------------------------------
def _vocal_like(
    n: int,
    rng: np.random.Generator,
    f0_start: float,
    f0_end: float,
    formants,
    breathiness: float = 0.3,
    jitter: float = 0.03,
) -> np.ndarray:
    """生成一段带共振峰的类人声（用于 backchannel 合成）。"""
    t = np.arange(n) / SR
    f0 = np.linspace(f0_start, f0_end, n)
    f0 *= 1.0 + jitter * butter_filter(rng.standard_normal(n), "lowpass", 12.0, 2) * 3.0
    phase = 2 * np.pi * np.cumsum(f0) / SR
    # 近似声门脉冲：若干谐波叠加
    glottal = np.zeros(n)
    for k in range(1, 26):
        glottal += np.sin(k * phase) / (k ** 1.15)
    glottal += breathiness * colored_noise(n, rng, "white") * 0.6
    out = np.zeros(n)
    for f, q, g in formants:
        b, a = signal.iirpeak(min(f, SR * 0.45) / (SR / 2.0), q)
        out += signal.lfilter(b, a, glottal) * g
    m = np.max(np.abs(out))
    return out / m if m > 0 else out


def _breath_noise(n: int, rng: np.random.Generator, lo: float, hi: float, tilt: float = 0.0) -> np.ndarray:
    x = colored_noise(n, rng, "white")
    x = butter_filter(x, "bandpass", (lo, hi), 2)
    if tilt > 0:
        x = x + tilt * butter_filter(x, "highpass", hi * 0.8, 2)
    m = np.max(np.abs(x))
    return x / m if m > 0 else x


def synth_breath(kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "inhale_soft":
        n = int(0.34 * SR)
        env = np.sin(np.linspace(0, np.pi, n)) ** 1.6
        x = _breath_noise(n, rng, 900.0, 5200.0) * env
    elif kind == "inhale_sharp":
        n = int(0.24 * SR)
        env = np.linspace(0, 1, n) ** 0.6
        env[-int(0.05 * SR):] *= np.linspace(1, 0, int(0.05 * SR))
        x = _breath_noise(n, rng, 1400.0, 7500.0, tilt=0.4) * env
    elif kind == "inhale_shaky":
        n = int(0.52 * SR)
        t = np.arange(n) / SR
        env = np.sin(np.linspace(0, np.pi, n)) ** 1.2
        tremor = 1.0 + 0.55 * np.sin(2 * np.pi * 9.5 * t) * np.sin(np.linspace(0, np.pi, n))
        x = _breath_noise(n, rng, 800.0, 4800.0) * env * tremor
    elif kind == "exhale_sigh":
        n = int(0.62 * SR)
        env = np.exp(-np.linspace(0, 4.2, n))
        env[:int(0.03 * SR)] *= np.linspace(0, 1, int(0.03 * SR))
        x = _breath_noise(n, rng, 500.0, 3400.0) * env
    elif kind == "nose_breath":
        n = int(0.30 * SR)
        env = np.sin(np.linspace(0, np.pi, n)) ** 2.0
        x = _breath_noise(n, rng, 1500.0, 6500.0) * env * 0.8
    else:
        raise ValueError(f"unknown breath: {kind}")

    x = normalize_peak(x, -6.0)
    x = fade_edges(x, int(0.008 * SR), int(0.03 * SR))
    return to_stereo(x)


def synth_backchannel(kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "mm_hm":
        n = int(0.26 * SR)
        x = _vocal_like(n, rng, 128.0, 112.0, [(280.0, 4.0, 1.0), (900.0, 5.0, 0.25)], breathiness=0.25)
        env = np.sin(np.linspace(0, np.pi, n)) ** 0.9
        x = x * env
    elif kind == "yeah_soft":
        n = int(0.34 * SR)
        x = _vocal_like(n, rng, 140.0, 120.0, [(420.0, 4.0, 1.0), (1900.0, 6.0, 0.45)], breathiness=0.3)
        env = np.sin(np.linspace(0, np.pi, n)) ** 1.1
        x = x * env
    elif kind == "huh_low":
        n = int(0.30 * SR)
        x = _vocal_like(n, rng, 105.0, 148.0, [(320.0, 4.0, 1.0), (800.0, 5.0, 0.3)], breathiness=0.3)
        env = np.linspace(0.2, 1.0, n)
        env[-int(0.06 * SR):] *= np.linspace(1, 0, int(0.06 * SR))
        x = x * env
    elif kind == "laugh_breath":
        n = int(0.42 * SR)
        t = np.arange(n) / SR
        pulses = (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 11.0 * t))) * np.exp(-t * 6.0)
        x = _breath_noise(n, rng, 700.0, 4200.0) * pulses
    elif kind == "tsk":
        n = int(0.14 * SR)
        x = _breath_noise(n, rng, 2500.0, 9000.0)
        env = np.exp(-np.linspace(0, 9.0, n))
        x = x * env
    else:
        raise ValueError(f"unknown backchannel: {kind}")

    x = normalize_peak(x, -8.0)
    x = fade_edges(x, int(0.01 * SR), int(0.04 * SR))
    return to_stereo(x)


BREATH_SPECS = {
    "inhale_soft": 301,
    "inhale_sharp": 302,
    "inhale_shaky": 303,
    "exhale_sigh": 304,
    "nose_breath": 305,
}

BACKCHANNEL_SPECS = {
    "bc_mm_hm": ("mm_hm", 401),
    "bc_yeah_soft": ("yeah_soft", 402),
    "bc_huh_low": ("huh_low", 403),
    "bc_laugh_breath": ("laugh_breath", 404),
    "bc_tsk": ("tsk", 405),
}


# ---------------------------------------------------------------------------
# SFX 合成
# ---------------------------------------------------------------------------
def synth_sfx(kind: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "thunder_distant":
        n = int(3.2 * SR)
        x = colored_noise(n, rng, "brown")
        x = butter_filter(x, "lowpass", 260.0, 2)
        env = np.zeros(n)
        t = np.arange(n) / SR
        env += np.exp(-((t - 0.35) ** 2) / 0.02) * 1.0
        env += np.exp(-((t - 0.95) ** 2) / 0.06) * 0.6
        env += np.exp(-t * 1.4) * 0.45
        env *= _slow_lfo(n, rng, 3.0, 0.4)
        x = x * env
    elif kind == "rain_gust":
        n = int(2.4 * SR)
        x = butter_filter(colored_noise(n, rng, "white"), "bandpass", (900.0, 8000.0), 2)
        env = np.sin(np.linspace(0, np.pi, n)) ** 1.3
        x = x * env * _slow_lfo(n, rng, 1.2, 0.3)
    elif kind == "car_door_slam":
        n = int(0.75 * SR)
        t = np.arange(n) / SR
        thud = np.sin(2 * np.pi * (78.0 * np.exp(-t * 9.0) + 42.0) * t) * np.exp(-t * 11.0)
        click = butter_filter(rng.standard_normal(n), "bandpass", (900.0, 4200.0), 2) * np.exp(-t * 48.0)
        rattle = butter_filter(colored_noise(n, rng, "pink"), "bandpass", (200.0, 1500.0), 2) * np.exp(-t * 16.0) * 0.35
        x = 0.9 * thud + 0.55 * click + rattle
    elif kind == "door_slam":
        n = int(1.1 * SR)
        t = np.arange(n) / SR
        boom = np.sin(2 * np.pi * (62.0 * np.exp(-t * 6.0) + 34.0) * t) * np.exp(-t * 7.5)
        crack = butter_filter(rng.standard_normal(n), "bandpass", (600.0, 5200.0), 2) * np.exp(-t * 34.0)
        tail = butter_filter(colored_noise(n, rng, "brown"), "lowpass", 500.0, 2) * np.exp(-t * 4.5) * 0.5
        x = 1.0 * boom + 0.7 * crack + tail
    elif kind == "glass_clink":
        n = int(0.85 * SR)
        t = np.arange(n) / SR
        x = np.zeros(n)
        for f, a, d in [(2140.0, 1.0, 7.0), (3390.0, 0.6, 9.0), (5180.0, 0.4, 12.0), (7420.0, 0.25, 16.0)]:
            x += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t * d)
        x += butter_filter(rng.standard_normal(n), "highpass", 4000.0, 2) * np.exp(-t * 60.0) * 0.3
    elif kind == "phone_buzz":
        n = int(0.75 * SR)
        t = np.arange(n) / SR
        carrier = np.sign(np.sin(2 * np.pi * 172.0 * t)) * 0.6 + np.sin(2 * np.pi * 172.0 * t) * 0.4
        gate = ((t % 0.375) < 0.25).astype(float)
        x = butter_filter(carrier * gate, "lowpass", 1600.0, 2)
        x = fade_edges(x, int(0.005 * SR), int(0.02 * SR))
    elif kind == "whoosh":
        n = int(0.55 * SR)
        base = colored_noise(n, rng, "white")
        # 时变带通：分段滤波后交叉
        segs = 24
        out = np.zeros(n)
        seg_len = n // segs
        for i in range(segs):
            lo = 300.0 + 2600.0 * (i / segs)
            hi = lo + 2400.0
            a = max(0, i * seg_len - seg_len // 2)
            b = min(n, (i + 1) * seg_len + seg_len // 2)
            chunk = butter_filter(base[a:b], "bandpass", (lo, hi), 2)
            w = np.hanning(b - a)
            out[a:b] += chunk * w
        env = np.sin(np.linspace(0, np.pi, n)) ** 1.8
        x = out * env
    elif kind == "impact_low":
        n = int(1.3 * SR)
        t = np.arange(n) / SR
        x = np.sin(2 * np.pi * (48.0 * np.exp(-t * 4.0) + 28.0) * t) * np.exp(-t * 5.0)
        x += butter_filter(colored_noise(n, rng, "brown"), "lowpass", 180.0, 2) * np.exp(-t * 3.5) * 0.7
    elif kind == "cloth_rustle":
        n = int(0.60 * SR)
        base = butter_filter(colored_noise(n, rng, "white"), "bandpass", (1800.0, 9000.0), 2)
        env = np.zeros(n)
        for _ in range(7):
            c = int(rng.uniform(0.05, 0.55) * SR)
            w = int(rng.uniform(0.03, 0.09) * SR)
            a = max(0, c - w)
            b = min(n, c + w)
            env[a:b] += np.hanning(b - a) * rng.uniform(0.4, 1.0)
        x = base * env
    elif kind == "heartbeat":
        n = int(1.15 * SR)
        t = np.arange(n) / SR
        x = np.zeros(n)
        for c, amp in [(0.10, 1.0), (0.36, 0.72)]:
            tt = np.clip(t - c, 0, None)
            x += amp * np.sin(2 * np.pi * 52.0 * tt) * np.exp(-tt * 22.0) * (t >= c)
        x = butter_filter(x, "lowpass", 180.0, 2)
    else:
        raise ValueError(f"unknown sfx: {kind}")

    x = normalize_peak(x, -3.0)
    x = fade_edges(x, int(0.003 * SR), int(0.05 * SR))
    return to_stereo(x)


SFX_SPECS = {
    "thunder_distant": 501,
    "rain_gust": 502,
    "car_door_slam": 503,
    "door_slam": 504,
    "glass_clink": 505,
    "phone_buzz": 506,
    "whoosh": 507,
    "impact_low": 508,
    "cloth_rustle": 509,
    "heartbeat": 510,
}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
VOICES_README = """# assets/voices/ — 角色参考音目录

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
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 cinema-drama-dubbing 默认音频素材")
    parser.add_argument("--root", type=str, default=None, help="Skill 根目录（默认：脚本上级目录）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的文件")
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    assets = root / "assets"

    print(f"[bootstrap] root = {root}")
    print(f"[bootstrap] sample_rate = {SR}")

    created: list[str] = []
    skipped: list[str] = []

    def emit(path: Path, data: np.ndarray) -> None:
        rel = path.relative_to(root).as_posix()
        if path.exists() and not args.force:
            skipped.append(rel)
            return
        write_wav(path, data)
        created.append(rel)

    # --- IR ---
    print("[bootstrap] 合成 IR 脉冲响应 ...")
    for name, spec in IR_SPECS.items():
        ir = synth_ir(**spec)
        emit(assets / "irs" / f"{name}.wav", ir)

    # --- Room Tone ---
    print("[bootstrap] 合成 Room Tone 环境底噪 ...")
    for name, seed in ROOM_TONE_SPECS.items():
        rt = synth_room_tone(name, seed)
        emit(assets / "room_tones" / f"{name}.wav", rt)

    # --- 呼吸 / backchannel ---
    print("[bootstrap] 合成呼吸气口与听者反应 ...")
    for name, seed in BREATH_SPECS.items():
        emit(assets / "breaths_backchannels" / f"{name}.wav", synth_breath(name, seed))
    for fname, (kind, seed) in BACKCHANNEL_SPECS.items():
        emit(assets / "breaths_backchannels" / f"{fname}.wav", synth_backchannel(kind, seed))

    # --- SFX ---
    print("[bootstrap] 合成基础 SFX ...")
    for name, seed in SFX_SPECS.items():
        emit(assets / "sfx" / f"{name}.wav", synth_sfx(name, seed))

    # --- voices 说明 ---
    vdir = assets / "voices"
    vdir.mkdir(parents=True, exist_ok=True)
    vreadme = vdir / "README.md"
    if not vreadme.exists() or args.force:
        vreadme.write_text(VOICES_README, encoding="utf-8")
        created.append("assets/voices/README.md")
    else:
        skipped.append("assets/voices/README.md")

    # --- 汇总 ---
    print()
    print(f"[bootstrap] 新建 {len(created)} 个文件，跳过 {len(skipped)} 个已存在文件")
    for rel in created:
        print(f"  + {rel}")

    # 完整性校验
    required = (
        [f"irs/{n}.wav" for n in IR_SPECS]
        + [f"room_tones/{n}.wav" for n in ROOM_TONE_SPECS]
        + [f"breaths_backchannels/{n}.wav" for n in BREATH_SPECS]
        + [f"breaths_backchannels/{n}.wav" for n in BACKCHANNEL_SPECS]
        + [f"sfx/{n}.wav" for n in SFX_SPECS]
    )
    missing = [r for r in required if not (assets / r).exists()]
    if missing:
        print("\n[bootstrap] ❌ 缺失文件：")
        for m in missing:
            print(f"  - assets/{m}")
        return 1

    print(f"\n[bootstrap] ✅ 全部 {len(required)} 个音频资产就绪：{assets}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
