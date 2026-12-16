#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_native_bed.py — 原视频音轨剥离（铁律 6）

目标：当输入包含 AI 生成视频时，**剥离原视频里的乱码人声**，
保留环境声与拟音作为底床（native bed），避免"配音 + 假人声"叠在一起。

三级策略（自动降级）：
  1. Demucs（最佳）：`pip install demucs` → htdemucs 两轨分离，取 no_vocals
  2. FFmpeg 声道/频段人声抑制（无 Demucs 时）：中置提取（mid-side 相消）+ 人声频段衰减
  3. 纯静音占位（连 ffmpeg 都没有）：输出静音 wav 并告警

用法：
  python scripts/extract_native_bed.py --video input.mp4 --output assets/native/bed.wav
  python scripts/extract_native_bed.py --video input.mp4 --output bed.wav --strategy ffmpeg --vocal-cut-db -18
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdd_common import (  # noqa: E402
    DEFAULT_SR,
    butter,
    console,
    db2lin,
    find_ffmpeg,
    read_wav,
    run_ffmpeg,
    to_stereo,
    write_wav,
)


def _extract_audio(video: Path, out_wav: Path) -> bool:
    try:
        r = run_ffmpeg(["-hide_banner", "-y", "-i", str(video), "-vn", "-ac", "2", "-ar", str(DEFAULT_SR), str(out_wav)])
        return r.returncode == 0 and out_wav.exists()
    except Exception as exc:
        console(f"  [warn] ffmpeg 抽音失败: {exc}")
        return False


def strategy_demucs(src_wav: Path, out_wav: Path) -> tuple[bool, str]:
    """Demucs htdemucs 两轨分离，取 no_vocals。"""
    try:
        import demucs  # noqa: F401
    except ImportError:
        return False, "未安装 demucs（pip install demucs）"

    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs", "-o", td, str(src_wav)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
        except Exception as exc:
            return False, f"demucs 运行异常: {exc}"
        if r.returncode != 0:
            return False, f"demucs 退出码 {r.returncode}: {(r.stderr or '')[-300:]}"

        stem_dir = Path(td) / "htdemucs" / src_wav.stem
        cand = list(stem_dir.glob("no_vocals.*"))
        if not cand:
            return False, f"未找到 no_vocals 输出（{stem_dir}）"
        shutil.copyfile(cand[0], out_wav)
    return True, "demucs htdemucs / no_vocals"


def strategy_ffmpeg(src_wav: Path, out_wav: Path, vocal_cut_db: float = -18.0) -> tuple[bool, str]:
    """
    FFmpeg 兜底方案：
      1. Mid-Side 相消：人声通常在中央，mid - side 可去掉大部分中央人声
      2. 再对人声核心频段（300–3400Hz）做衰减
    """
    if not find_ffmpeg():
        return False, "未找到 ffmpeg"

    af = (
        "pan=stereo|c0=c0-c1|c1=c1-c0,"                       # 侧声道（去掉中央人声）
        f"equalizer=f=900:t=q:w=1.2:g={vocal_cut_db},"          # 人声核心频段衰减
        f"equalizer=f=2400:t=q:w=1.0:g={vocal_cut_db * 0.8},"
        "highpass=f=60"
    )
    try:
        r = run_ffmpeg(["-hide_banner", "-y", "-i", str(src_wav), "-af", af, "-ar", str(DEFAULT_SR), "-ac", "2", str(out_wav)])
    except Exception as exc:
        return False, f"ffmpeg 滤镜异常: {exc}"
    if r.returncode != 0 or not out_wav.exists():
        return False, f"ffmpeg 退出码 {r.returncode}: {(r.stderr or '')[-300:]}"
    return True, f"ffmpeg mid-side 相消 + 人声频段衰减 {vocal_cut_db} dB"


def strategy_silence(out_wav: Path, seconds: float = 30.0) -> tuple[bool, str]:
    n = int(seconds * DEFAULT_SR)
    write_wav(out_wav, np.zeros((n, 2)), DEFAULT_SR, bit_depth=16)
    return True, "静音占位（无 demucs 且无 ffmpeg）"


def main() -> int:
    parser = argparse.ArgumentParser(description="extract_native_bed — 剥离原视频人声，保留环境声与拟音床")
    parser.add_argument("--video", required=True, help="输入视频（mp4/mov/…）或已抽好的 wav")
    parser.add_argument("--output", required=True, help="输出底床 wav")
    parser.add_argument("--strategy", default="auto", choices=["auto", "demucs", "ffmpeg", "silence"])
    parser.add_argument("--vocal-cut-db", type=float, default=-18.0, help="ffmpeg 兜底方案的人声频段衰减量")
    parser.add_argument("--gain-db", type=float, default=0.0, help="输出整体增益")
    args = parser.parse_args()

    src = Path(args.video).resolve()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        console(f"[native_bed] ❌ 输入不存在: {src}")
        return 1

    console(f"[native_bed] 输入: {src}")

    with tempfile.TemporaryDirectory() as td:
        tmp_src = Path(td) / "src.wav"
        if src.suffix.lower() == ".wav":
            shutil.copyfile(src, tmp_src)
        else:
            if not _extract_audio(src, tmp_src):
                console("[native_bed] ❌ 无法从视频抽取音轨（需要 ffmpeg）")
                return 1

        order = (
            ["demucs", "ffmpeg", "silence"]
            if args.strategy == "auto"
            else [args.strategy]
        )

        ok = False
        used = ""
        for strat in order:
            console(f"[native_bed] 尝试策略: {strat}")
            if strat == "demucs":
                ok, used = strategy_demucs(tmp_src, out)
            elif strat == "ffmpeg":
                ok, used = strategy_ffmpeg(tmp_src, out, args.vocal_cut_db)
            else:
                ok, used = strategy_silence(out)
            if ok:
                break
            console(f"  [fallback] {used}")

        if not ok:
            console("[native_bed] ❌ 所有策略均失败")
            return 1

    # 统一格式 + 增益
    try:
        x, sr = read_wav(out)
        x = to_stereo(x)
        if abs(args.gain_db) > 0.01:
            x = x * db2lin(args.gain_db)
        write_wav(out, x, sr, bit_depth=16)
        dur = len(x) / sr
    except Exception as exc:
        console(f"[native_bed] ⚠️ 后处理失败（保留原文件）: {exc}")
        dur = -1.0

    console(f"[native_bed] ✅ {out}（{dur:.2f}s）策略: {used}")
    console("[native_bed] 提示：把该文件写进 manifest.native_bed.path，混音时会作为底床叠加")
    return 0


if __name__ == "__main__":
    sys.exit(main())
