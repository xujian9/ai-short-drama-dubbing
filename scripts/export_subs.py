#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_subs.py — 按实际混音时间轴反推字幕

铁律 7：字幕时间戳**必须**来自裁剪拼接后的实际音频时间戳，
而不是原始 TTS 时长或剧本预估时长。

输出：
  subtitles/synced.srt            标准 SRT（文本取 raw_text）
  subtitles/vertical_styled.ass   竖屏短剧适配 ASS（1080×1920，安全区避让底部 UI）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdd_common import console, load_config, read_json, write_text  # noqa: E402


# ---------------------------------------------------------------------------
# 时间格式
# ---------------------------------------------------------------------------
def fmt_srt(ms: float) -> str:
    ms = max(0.0, float(ms))
    h = int(ms // 3600000)
    m = int((ms % 3600000) // 60000)
    s = int((ms % 60000) // 1000)
    mil = int(round(ms % 1000))
    if mil >= 1000:
        mil, s = 0, s + 1
    return f"{h:02d}:{m:02d}:{s:02d},{mil:03d}"


def fmt_ass(ms: float) -> str:
    ms = max(0.0, float(ms))
    h = int(ms // 3600000)
    m = int((ms % 3600000) // 60000)
    s = int((ms % 60000) // 1000)
    cs = int(round((ms % 1000) / 10.0))
    if cs >= 100:
        cs, s = 0, s + 1
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


# ---------------------------------------------------------------------------
# 文本断行
# ---------------------------------------------------------------------------
PUNCT_BREAK = "，。！？；、…—,.!?;:"


def wrap_vertical(text: str, max_chars: int = 13) -> str:
    """竖屏短剧单行最大字数限制，优先在标点处断行。返回用 \\N 连接的 ASS 文本。"""
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    lines: list[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if len(cur) >= max_chars:
            # 尽量在标点后断
            cut = None
            for i in range(len(cur) - 1, max(0, len(cur) - 5), -1):
                if cur[i] in PUNCT_BREAK:
                    cut = i + 1
                    break
            if cut and cut < len(cur):
                lines.append(cur[:cut])
                cur = cur[cut:]
            else:
                lines.append(cur)
                cur = ""
    if cur:
        lines.append(cur)

    # 最多 3 行，超出则合并到末行
    while len(lines) > 3:
        tail = lines.pop()
        lines[-1] = lines[-1] + tail
    return "\\N".join(lines)


def ass_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


# ---------------------------------------------------------------------------
# SRT
# ---------------------------------------------------------------------------
def build_srt(timeline: list[dict], min_dur_ms: float = 350.0) -> str:
    cues = []
    idx = 1
    for t in timeline:
        if t.get("kind") == "backchannel":
            continue
        text = (t.get("raw_text") or "").strip()
        if not text:
            continue
        start = float(t["start_ms"])
        end = float(t["end_ms"])
        if end - start < min_dur_ms:
            end = start + min_dur_ms
        cues.append((idx, start, end, text))
        idx += 1

    # 修复重叠：后一条不得早于前一条结束（负 gap 抢话时字幕会重叠，这里做最小避让）
    for i in range(1, len(cues)):
        _, ps, pe, _ = cues[i - 1]
        idx, s, e, tx = cues[i]
        if s < pe:
            # 抢话：前一条字幕提前收尾，保留 60ms 视觉间隔
            new_pe = max(ps + 250.0, s - 60.0)
            cues[i - 1] = (cues[i - 1][0], ps, new_pe, cues[i - 1][3])

    out = []
    for idx, s, e, tx in cues:
        out.append(str(idx))
        out.append(f"{fmt_srt(s)} --> {fmt_srt(e)}")
        out.append(tx)
        out.append("")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# ASS（竖屏）
# ---------------------------------------------------------------------------
def build_ass(timeline: list[dict], profile: dict, meta: dict) -> str:
    ex = profile.get("export") or {}
    font = ex.get("ass_font", "思源黑体 Heavy")
    size = int(ex.get("ass_font_size", 64))
    primary = ex.get("ass_primary_colour", "&H00FFFFFF")
    outline_c = ex.get("ass_outline_colour", "&H00101010")
    back_c = ex.get("ass_back_colour", "&H80000000")
    outline = float(ex.get("ass_outline", 3.2))
    shadow = float(ex.get("ass_shadow", 1.4))
    margin_v = int(ex.get("ass_margin_v", 430))
    title = (meta or {}).get("title", "cinema-drama-dubbing")

    head = f"""[Script Info]
Title: {title}
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},{size},{primary},&H000000FF,{outline_c},{back_c},-1,0,0,0,100,100,1.5,0,1,{outline},{shadow},2,70,70,{margin_v},1
Style: Speaker,{font},{int(size * 0.42)},&H00B0B0B0,&H000000FF,{outline_c},{back_c},0,0,0,0,100,100,1,0,1,{max(1.5, outline * 0.6)},{max(0.6, shadow * 0.6)},2,70,70,{margin_v + int(size * 1.55)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [head.rstrip("\n")]

    for t in timeline:
        if t.get("kind") == "backchannel":
            continue
        text = (t.get("raw_text") or "").strip()
        if not text:
            continue
        start = float(t["start_ms"])
        end = float(t["end_ms"])
        if end - start < 350.0:
            end = start + 350.0
        body = ass_escape(wrap_vertical(text, max_chars=13))
        speaker = t.get("speaker") or ""
        # 字幕主体
        lines.append(f"Dialogue: 0,{fmt_ass(start)},{fmt_ass(end)},Default,{speaker},0,0,0,,{body}")
        # 角色名小标（可选，短剧常用）
        if speaker:
            lines.append(f"Dialogue: 0,{fmt_ass(start)},{fmt_ass(end)},Speaker,{speaker},0,0,0,,{ass_escape(speaker)}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def export_subtitles(
    timeline: list[dict],
    profile: dict,
    meta: dict,
    out_dir: Path,
) -> dict:
    sub_dir = Path(out_dir) / "subtitles"
    sub_dir.mkdir(parents=True, exist_ok=True)

    srt_path = sub_dir / "synced.srt"
    ass_path = sub_dir / "vertical_styled.ass"

    write_text(srt_path, build_srt(timeline))
    write_text(ass_path, build_ass(timeline, profile, meta))

    n = len([t for t in timeline if t.get("kind") != "backchannel"])
    return {"srt": str(srt_path), "ass": str(ass_path), "cues": n}


def main() -> int:
    parser = argparse.ArgumentParser(description="export_subs — 由实际混音时间轴反推字幕")
    parser.add_argument("--timeline", required=True, help="mix_result.json（audio_mixer 输出）")
    parser.add_argument("--output", required=True)
    parser.add_argument("--style", default=None)
    args = parser.parse_args()

    config = load_config()
    result = read_json(Path(args.timeline))
    meta = result.get("meta") or {}
    style = args.style or result.get("style_profile", "realistic_cinema")
    profile = (config.get("profiles") or {}).get(style) or {}

    out = export_subtitles(result.get("timeline") or [], profile, meta, Path(args.output))
    console(f"[subs] ✅ {out['srt']}")
    console(f"[subs] ✅ {out['ass']}（{out['cues']} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
