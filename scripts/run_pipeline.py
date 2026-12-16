#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_pipeline.py — 一键串行编排 CLI

流程：
  0. 环境自检（python / ffmpeg / 依赖）
  1. 校验 manifest + cast_bible（validate_manifest）
  2. 三轨发声 + 单句 MD5 增量缓存（tts_router）
  3. 物理声学混音（audio_mixer）
  4. 按实际时间轴反推字幕（export_subs）
  5. 写 mix_report.md

用法：
  python scripts/run_pipeline.py \\
      --manifest examples/demo_manifest.json \\
      --cast examples/demo_cast_bible.json \\
      --output outputs/demo_run \\
      --provider offline_synth

  # 只重抽某一句
  python scripts/run_pipeline.py ... --force-line L04

  # 跳过校验（不推荐）
  python scripts/run_pipeline.py ... --skip-validate
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdd_common import (  # noqa: E402
    DEFAULT_SR,
    console,
    ffmpeg_version,
    load_config,
    read_json,
    write_json,
    write_text,
)

SCRIPT_DIR = Path(__file__).resolve().parent


def _banner(title: str) -> None:
    console("")
    console("━" * 68)
    console(f"  {title}")
    console("━" * 68)


def env_check() -> dict:
    _banner("STEP 0 · 环境自检")
    info: dict = {"python": sys.version.split()[0]}
    console(f"  python  : {info['python']}  ({sys.executable})")

    missing = []
    for mod, pip_name in (("numpy", "numpy"), ("scipy", "scipy"), ("yaml", "pyyaml")):
        try:
            __import__(mod)
            console(f"  {mod:<8}: ✅")
        except ImportError:
            console(f"  {mod:<8}: ❌ 缺失（pip install {pip_name}）")
            missing.append(pip_name)
    info["missing_deps"] = missing

    fv = ffmpeg_version()
    info["ffmpeg"] = fv
    console(f"  ffmpeg  : {'✅ ' + fv if fv else '⚠️ 未找到（响度归一将降级为内置 BS.1770）'}")

    for opt in ("httpx", "edge_tts"):
        try:
            __import__(opt)
            console(f"  {opt:<8}: ✅（可选）")
        except ImportError:
            console(f"  {opt:<8}: — 未安装（可选，仅在线 TTS 需要）")

    if missing:
        raise RuntimeError(f"缺少核心依赖，请先执行: pip install {' '.join(missing)}")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="cinema-drama-dubbing 一键流水线")
    parser.add_argument("--manifest", required=True, help="scene_audio_manifest.json")
    parser.add_argument("--cast", required=True, help="cast_bible.json")
    parser.add_argument("--output", required=True, help="输出目录")
    parser.add_argument("--provider", default="offline_synth",
                        help="tts_ref/contextual_turn 轨使用的适配器：offline_synth | minimax | fish_audio | indextts2_http | edge_tts")
    parser.add_argument("--force-line", action="append", default=[], help="强制重抽指定 line_id（可重复）")
    parser.add_argument("--no-cache", action="store_true", help="禁用缓存，全部重抽")
    parser.add_argument("--skip-validate", action="store_true", help="跳过清单校验")
    parser.add_argument("--strict", action="store_true", help="校验时 WARN 也视为失败")
    parser.add_argument("--sample-rate", type=int, default=DEFAULT_SR)
    args = parser.parse_args()

    t0 = time.time()
    mpath = Path(args.manifest).resolve()
    cpath = Path(args.cast).resolve()
    outdir = Path(args.output).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    console("╔" + "═" * 66 + "╗")
    console("║  cinema-drama-dubbing · 虚拟声音部门流水线" + " " * 24 + "║")
    console("╚" + "═" * 66 + "╝")

    try:
        env = env_check()
    except RuntimeError as exc:
        console(f"\n❌ {exc}")
        return 2

    config = load_config()
    manifest = read_json(mpath)
    cast = read_json(cpath)
    meta = manifest.get("meta") or {}
    style = meta.get("style_profile", "realistic_cinema")

    # ---------------- STEP 1 校验 ----------------
    if not args.skip_validate:
        _banner("STEP 1 · 清单与声音圣经校验")
        from validate_manifest import Report, validate_cast, validate_manifest as _vm

        rep = Report()
        validate_cast(cast, config, rep)
        _vm(manifest, cast, config, rep)
        console(rep.render())
        if rep.errors or (args.strict and rep.warnings):
            console("\n❌ 校验未通过，已中止。请修正清单后重试（或加 --skip-validate 强行运行）。")
            return 1
    else:
        console("\n[skip] 已跳过清单校验")

    # ---------------- STEP 2 发声 ----------------
    _banner(f"STEP 2 · 三轨发声（provider={args.provider}）")
    from tts_router import TTSRouter

    router = TTSRouter(
        config=config,
        cast=cast,
        output_dir=outdir,
        provider=args.provider,
        style_profile=style,
        force_lines=set(args.force_line),
        no_cache=args.no_cache,
    )
    if args.force_line:
        console(f"  强制重抽: {', '.join(args.force_line)}")

    lines = manifest.get("lines") or []
    context: list[dict] = []
    for line in lines:
        rec = router.render_line(line, context=context[-4:])
        context.append(
            {
                "speaker": line.get("speaker"),
                "spoken_text": line.get("spoken_text") or "",
                "emotion_ref_tag": line.get("emotion_ref_tag") or "",
            }
        )

    cache_summary = router.summary()
    console(f"\n  缓存命中 {cache_summary['hit']}/{cache_summary['total']}（{cache_summary['hit_rate']:.0%}），"
             f"重抽 {cache_summary['miss']}，回退 {cache_summary['fallback']}，失败 {cache_summary['failed']}")

    records_path = outdir / "line_records.json"
    write_json(records_path, router.line_records)

    # ---------------- STEP 3 混音 ----------------
    _banner("STEP 3 · 物理声学混音")
    from audio_mixer import AudioMixer, write_mix_report

    mixer = AudioMixer(
        config=config,
        manifest=manifest,
        cast=cast,
        line_records=router.line_records,
        output_dir=outdir,
        sr=args.sample_rate,
    )
    result = mixer.mix()

    result["meta"] = meta
    result["cache_summary"] = cache_summary
    result["sts_suggestions"] = router.sts_suggestions
    result["env"] = env
    mix_json = outdir / "mix_result.json"
    write_json(mix_json, result)

    console(f"  final_master.wav : {result['total_duration_s']}s")
    for s in result["stems"]:
        console(f"  stem             : {Path(s).name}")
    console(f"  静音断层体检     : 最长 {result['silence_scan']['max_silence_ms']} ms "
             f"({'✅' if result['silence_scan']['ok'] else '❌'})")
    console(f"  响度             : {result['loudness'].get('post_lufs')} LUFS / "
             f"{result['loudness'].get('post_true_peak')} dBTP（{result['loudness'].get('method')}）")

    # ---------------- STEP 4 字幕 ----------------
    _banner("STEP 4 · 按实际时间轴反推字幕")
    from export_subs import export_subtitles

    profile = (config.get("profiles") or {}).get(result["style_profile"]) or {}
    subs = export_subtitles(result["timeline"], profile, meta, outdir)
    console(f"  {subs['srt']}")
    console(f"  {subs['ass']}（{subs['cues']} 条）")

    # ---------------- STEP 5 报告 ----------------
    _banner("STEP 5 · 生成 mix_report.md")
    report_path = outdir / "mix_report.md"
    write_mix_report(result, cache_summary, router.sts_suggestions, report_path)
    console(f"  {report_path}")

    # ---------------- 收尾 ----------------
    elapsed = time.time() - t0
    console("")
    console("━" * 68)
    console(f"  ✅ 流水线完成，用时 {elapsed:.1f}s")
    console(f"  输出目录: {outdir}")
    console("━" * 68)
    console("  交付物:")
    console("    1. final_master.wav")
    console("    2. stems/dry_<speaker>.wav")
    console("    3. subtitles/synced.srt + subtitles/vertical_styled.ass")
    console("    4. mix_report.md")
    console("")

    if result["silence_scan"]["ok"] is False:
        console("⚠️ 成品存在超过 100ms 的绝对静音断层，请检查 mix_report.md 的告警段。")
        return 3
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console("\n已中断")
        sys.exit(130)
    except Exception as exc:  # pragma: no cover
        console(f"\n❌ 流水线异常: {exc}")
        traceback.print_exc()
        sys.exit(1)
