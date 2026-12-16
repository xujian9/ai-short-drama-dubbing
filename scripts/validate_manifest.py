#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_manifest.py — 清单 / 声音圣经 合法性校验 + QA 体检

校验对象：
  - scene_audio_manifest.json
  - cast_bible.json

QA 体检项（对应 7 条铁律）：
  [铁律1] cast_bible 参考音来源必须非播音腔
  [铁律2] 超长未拆情绪句 / 句内情绪拐点未拆
  [铁律3] raw_text 与 spoken_text 一致性（去标点去助词后相似度）
  [铁律4] gap_ms 范围、负 gap 合法性、backchannel 结构
  [铁律5] 景别 / 空间 / 遮挡必填且合法
  [铁律7] engine_mode / voice_version / emotion_ref_tag 必填

退出码：
  0 = 通过（可能有 WARN）
  1 = 存在 ERROR
  2 = 用法错误

用法：
  python scripts/validate_manifest.py examples/demo_manifest.json examples/demo_cast_bible.json
  python scripts/validate_manifest.py m.json c.json --strict     # WARN 也算失败
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cdd_common import ASSETS_ROOT, SKILL_ROOT, console, load_config, read_json  # noqa: E402

SHOT_SCALES = {"ECU", "CU", "MS", "WS", "OS", "VO"}
DELIVERY_FILTERS = {"none", "back_turned", "behind_door", "phone_call", "mask_helmet", "inner_thought"}
ENGINE_MODES = {"tts_ref", "sts_override", "contextual_turn"}
PERF_KEYS = ("energy", "restraint", "intimacy", "subtext_conflict")

VALID_REF_SOURCES = {"film_sync_sound", "natural_speech_slice", "field_recording"}
BANNED_REF_SOURCES = {"broadcast_anchor", "audiobook", "tts_output", "news_reader", "voice_over_preset"}

FILLERS = ["嗯", "啊", "那个", "就是", "其实", "反正", "你知道吧", "呃", "额", "唔", "哈"]
PUNCT_RE = re.compile(r"[\s，。！？；、…—：,.!?;:\-~·\"'“”‘’()（）《》【】]+")

# 情绪拐点信号
TURN_MARKERS = ["——", "…", "但是", "可是", "却", "只是", "原来", "不过", "然而", "算了", "不", "？", "！"]


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.notes: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def render(self) -> str:
        L = []
        L.append("=" * 68)
        L.append("  cinema-drama-dubbing · Manifest / Cast Bible 校验报告")
        L.append("=" * 68)
        if self.errors:
            L.append(f"\n❌ ERROR ({len(self.errors)})")
            for e in self.errors:
                L.append(f"   - {e}")
        if self.warnings:
            L.append(f"\n⚠️  WARN ({len(self.warnings)})")
            for w in self.warnings:
                L.append(f"   - {w}")
        if self.notes:
            L.append(f"\nℹ️  NOTE ({len(self.notes)})")
            for n in self.notes:
                L.append(f"   - {n}")
        L.append("")
        if self.errors:
            L.append(f"结果：❌ 未通过（{len(self.errors)} 个 ERROR，{len(self.warnings)} 个 WARN）")
        else:
            L.append(f"结果：✅ 通过（0 ERROR，{len(self.warnings)} 个 WARN）")
        L.append("=" * 68)
        return "\n".join(L)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _norm(text: str) -> str:
    return PUNCT_RE.sub("", text or "")


def _strip_fillers(text: str) -> str:
    out = text or ""
    for f in FILLERS:
        out = out.replace(f, "")
    return out


def _similarity(a: str, b: str) -> float:
    a, b = _norm(_strip_fillers(a)), _norm(_strip_fillers(b))
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def _est_duration_s(text: str) -> float:
    n = len(_norm(text))
    return n * 0.19


def _has_turn(text: str) -> bool:
    """判断句内是否存在**真正的**情绪拐点（不含单纯的停顿省略号）。"""
    t = text or ""
    if "——" in t:
        return True
    for m in ("但是", "可是", "却", "只是", "原来", "不过", "然而", "算了"):
        if m in t:
            return True
    # 句中出现问号/感叹号（句末不算）
    core = t.rstrip("。！？!?")
    if "？" in core or "！" in core or "?" in core or "!" in core:
        return True
    return False


PAUSE_MARKS = ("，", "、", "…", "—", "；", "：", ",", ";", ":")


# ---------------------------------------------------------------------------
# cast_bible 校验
# ---------------------------------------------------------------------------
def validate_cast(cast: dict, config: dict, rep: Report) -> None:
    roles = cast.get("cast")
    if not isinstance(roles, list) or not roles:
        rep.err("cast_bible.cast 必须是非空数组")
        return

    seen = set()
    for i, r in enumerate(roles):
        sid = r.get("speaker_id")
        tag = f"cast[{i}]({sid or '?'})"
        if not sid:
            rep.err(f"{tag}: 缺少 speaker_id")
            continue
        if sid in seen:
            rep.err(f"{tag}: speaker_id 重复")
        seen.add(sid)

        if not r.get("name"):
            rep.warn(f"{tag}: 缺少 name（仅影响报告可读性）")
        if not r.get("voice_version"):
            rep.err(f"{tag}: 缺少 voice_version（铁律7 缓存键必需）")

        # ---- 铁律1：参考音来源 ----
        vref = r.get("voice_ref")
        if not vref:
            rep.warn(f"{tag}: 未提供 voice_ref（将使用引擎预置音色，建议补参考音）")
        else:
            src = (vref.get("source_type") or "").strip()
            if not src:
                rep.err(f"{tag}: voice_ref.source_type 必填（铁律1）")
            elif src in BANNED_REF_SOURCES:
                rep.err(f"{tag}: voice_ref.source_type={src} 属于禁止的播音腔来源（铁律1）")
            elif src not in VALID_REF_SOURCES:
                rep.warn(f"{tag}: voice_ref.source_type={src} 不在推荐列表 {sorted(VALID_REF_SOURCES)}")

            if vref.get("broadcast_style") is not False:
                rep.err(f"{tag}: voice_ref.broadcast_style 必须显式为 false（铁律1）")

            path = vref.get("path")
            if path:
                p = Path(path)
                p = p if p.is_absolute() else (SKILL_ROOT / p)
                if not p.exists():
                    p2 = ASSETS_ROOT / path
                    if p2.exists():
                        p = p2
                    else:
                        rep.warn(f"{tag}: voice_ref.path 指向的文件不存在: {path}")
            else:
                rep.warn(f"{tag}: voice_ref.path 为空")

        if not r.get("voice_id") and not (r.get("tts") or {}):
            rep.note(f"{tag}: 未提供 voice_id / tts 配置，offline_synth 下可正常运行")

        # 离线合成指纹（可选）
        if r.get("offline_synth"):
            os_cfg = r["offline_synth"]
            if "f0" in os_cfg and not (60 <= float(os_cfg["f0"]) <= 400):
                rep.warn(f"{tag}: offline_synth.f0={os_cfg['f0']} 超出合理基频范围 60–400Hz")


# ---------------------------------------------------------------------------
# manifest 校验
# ---------------------------------------------------------------------------
def validate_manifest(manifest: dict, cast: dict, config: dict, rep: Report) -> None:
    meta = manifest.get("meta") or {}
    style = meta.get("style_profile")
    profiles = config.get("profiles") or {}
    if not style:
        rep.err("manifest.meta.style_profile 必填")
    elif style not in profiles:
        rep.err(f"manifest.meta.style_profile={style} 不存在（可用: {', '.join(sorted(profiles))}）")

    profile = profiles.get(style or "realistic_cinema") or {}
    scene = manifest.get("scene") or {}
    lines = manifest.get("lines")

    if not isinstance(lines, list) or not lines:
        rep.err("manifest.lines 必须是非空数组")
        return

    # ---- scene ----
    space = scene.get("space_type")
    if not space:
        rep.err("scene.space_type 必填（铁律5：空间必须明确）")
    elif space not in (config.get("spaces") or {}):
        rep.err(f"scene.space_type={space} 不在 spaces 配置中")

    role_ids = {r.get("speaker_id") for r in (cast.get("cast") or []) if r.get("speaker_id")}

    seen_ids = set()
    prev_perf: dict | None = None
    prev_speaker: str | None = None
    neg_gap_count = 0
    clause_lines = 0

    hard = (config.get("defaults") or {}).get("hard_rules") or {}
    neg_lo, neg_hi = (hard.get("negative_gap_range_ms") or [-400, -120])

    for i, line in enumerate(lines):
        lid = line.get("line_id") or f"lines[{i}]"
        tag = f"line {lid}"

        if not line.get("line_id"):
            rep.err(f"{tag}: 缺少 line_id")
        elif line["line_id"] in seen_ids:
            rep.err(f"{tag}: line_id 重复")
        else:
            seen_ids.add(line["line_id"])

        spk = line.get("speaker")
        if not spk:
            rep.err(f"{tag}: 缺少 speaker")
        elif role_ids and spk not in role_ids:
            rep.err(f"{tag}: speaker={spk} 未在 cast_bible 中定义")

        # ---- 文本（铁律3）----
        raw = line.get("raw_text")
        spoken = line.get("spoken_text")
        clauses = line.get("clauses")

        if not raw:
            rep.err(f"{tag}: 缺少 raw_text（字幕源）")
        if not spoken and not clauses:
            rep.err(f"{tag}: 缺少 spoken_text 或 clauses（配音源）")

        if raw and spoken and not clauses:
            sim = _similarity(raw, spoken)
            if sim < 0.72:
                rep.err(f"{tag}: raw_text 与 spoken_text 一致性过低（{sim:.2f} < 0.72），疑似两套文本各说各话（铁律3）")
            elif sim < 0.86:
                rep.warn(f"{tag}: raw/spoken 差异较大（相似度 {sim:.2f}），请确认口语化重写未改变语义")
            has_rewrite = raw.strip() != spoken.strip()
            if not has_rewrite and len(_norm(raw)) >= 6:
                rep.warn(f"{tag}: spoken_text 与 raw_text 完全一致，缺少口语化重写（停顿/助词/多音字纠偏）（铁律3）")

        # ---- 情绪拐点切句（铁律2）----
        eff_spoken = spoken or ""
        if clauses:
            clause_lines += 1
            if not isinstance(clauses, list) or len(clauses) < 2:
                rep.err(f"{tag}: clauses 必须是长度 ≥ 2 的数组")
            else:
                for j, c in enumerate(clauses):
                    ctag = f"{tag}.clauses[{j}]"
                    if not c.get("spoken_text"):
                        rep.err(f"{ctag}: 缺少 spoken_text")
                    if not c.get("performance"):
                        rep.err(f"{ctag}: 缺少 performance（4D 坐标）")
                    else:
                        for k in PERF_KEYS:
                            if k not in c["performance"]:
                                rep.err(f"{ctag}: performance 缺少 {k}")
                    pause = c.get("pause_after_ms", 0)
                    if pause and (pause < 0 or pause > 3000):
                        rep.err(f"{ctag}: pause_after_ms={pause} 超出 0–3000ms")
        else:
            est = _est_duration_s(eff_spoken)
            max_s = float(hard.get("max_untrimmed_line_ms", 9000)) / 1000.0
            if est > max_s:
                rep.err(f"{tag}: 预计朗读 {est:.1f}s 超过上限 {max_s:.0f}s，必须拆分为 clauses（铁律2）")
            elif est > 4.5:
                rep.warn(f"{tag}: 预计朗读 {est:.1f}s 偏长，若有情绪拐点应拆为 clauses（铁律2）")
            if _has_turn(eff_spoken) and len(_norm(eff_spoken)) >= 12:
                rep.warn(f"{tag}: 检测到句内情绪拐点信号（破折号/省略号/转折词），建议拆分为 clauses（铁律2）")

        # ---- 4D 表演坐标 ----
        perf = line.get("performance") or {}
        if not perf and not clauses:
            rep.err(f"{tag}: 缺少 performance（4D 表演坐标）")
        for k in PERF_KEYS:
            if perf and k not in perf:
                rep.err(f"{tag}: performance 缺少 {k}")
            elif perf and not (0.0 <= float(perf[k]) <= 1.0):
                rep.err(f"{tag}: performance.{k}={perf[k]} 必须在 0.0–1.0")

        if perf and all(k in perf for k in PERF_KEYS):
            e = float(perf["energy"])
            it = float(perf["intimacy"])
            r = float(perf["restraint"])
            if e > 0.85 and it > 0.85:
                rep.err(f"{tag}: energy={e} 且 intimacy={it} 同时过高（贴耳又嘶吼），不合理")
            if e > 0.8 and not clauses and len(_norm(eff_spoken)) > 8:
                rep.warn(f"{tag}: energy={e} 很高但未拆句，建议拆成 clauses 让后半句落下来")

            # 连续性检查
            if prev_perf and prev_speaker == spk:
                for k in PERF_KEYS:
                    d = abs(float(perf[k]) - float(prev_perf.get(k, 0.5)))
                    if d > 0.45:
                        rep.warn(f"{tag}: 同角色相邻句 {k} 跳变 {d:.2f}（>0.45），请在 note 中说明理由")

            # 风格包约束
            pr = profile.get("performance") or {}
            for key, rng_key in (("energy", "energy_range"), ("restraint", "restraint_range"),
                                 ("intimacy", "intimacy_range"), ("subtext_conflict", "subtext_range")):
                rng = pr.get(rng_key)
                if rng and not (float(rng[0]) <= float(perf[key]) <= float(rng[1])):
                    lvl = rep.warn if pr.get("overacting_guard") else rep.note
                    lvl(f"{tag}: {key}={perf[key]} 超出风格包 {style} 建议范围 {rng}")

            prev_perf = perf
            prev_speaker = spk

        # ---- 景别 / 遮挡 / 空间（铁律5）----
        shot = line.get("shot_scale")
        if not shot:
            rep.err(f"{tag}: 缺少 shot_scale（铁律5 景别必填）")
        elif shot not in SHOT_SCALES:
            rep.err(f"{tag}: shot_scale={shot} 非法（可用: {', '.join(sorted(SHOT_SCALES))}）")

        delivery = line.get("delivery_filter")
        if delivery is None:
            rep.warn(f"{tag}: 未标注 delivery_filter，默认按 none 处理（请如实标注遮挡状态）")
        elif delivery not in DELIVERY_FILTERS:
            rep.err(f"{tag}: delivery_filter={delivery} 非法（可用: {', '.join(sorted(DELIVERY_FILTERS))}）")

        st = line.get("space_type") or space
        if st and st not in (config.get("spaces") or {}):
            rep.err(f"{tag}: space_type={st} 不在 spaces 配置中")

        if shot == "VO" and delivery != "inner_thought":
            rep.note(f"{tag}: shot_scale=VO 通常搭配 delivery_filter=inner_thought")

        # ---- 时间轴（铁律4）----
        gap = line.get("gap_ms")
        if gap is not None:
            try:
                g = int(gap)
            except (TypeError, ValueError):
                rep.err(f"{tag}: gap_ms 必须是整数")
                g = None
            if g is not None:
                if g < neg_lo:
                    rep.err(f"{tag}: gap_ms={g} 小于 {neg_lo}ms，抢话重叠过长（铁律4）")
                elif g < 0:
                    neg_gap_count += 1
                    if g > neg_hi:
                        rep.warn(f"{tag}: gap_ms={g} 属于轻度叠音（推荐抢话区间 {neg_lo}–{neg_hi}ms）")
                elif g > 5000:
                    rep.warn(f"{tag}: gap_ms={g} 停顿过长（>5s），确认是否为刻意沉默")

        pb = line.get("pre_breath")
        if pb is None:
            rep.note(f"{tag}: 未指定 pre_breath，将按风格包默认值处理")
        elif isinstance(pb, bool) and pb and gap is not None and int(gap) < 0:
            rep.warn(f"{tag}: 抢话（gap_ms<0）时 pre_breath=true 不自然，建议关闭")

        # ---- 引擎（铁律7）----
        mode = line.get("engine_mode")
        if not mode:
            rep.warn(f"{tag}: 未指定 engine_mode，默认 tts_ref")
        elif mode not in ENGINE_MODES:
            rep.err(f"{tag}: engine_mode={mode} 非法（可用: {', '.join(sorted(ENGINE_MODES))}）")
        elif mode == "sts_override":
            scratch = line.get("scratch_audio_path")
            if not scratch:
                rep.note(f"{tag}: engine_mode=sts_override 但未提供 scratch_audio_path，将自动回退并在 mix_report 列入粗演清单")
            else:
                p = Path(scratch)
                p = p if p.is_absolute() else (SKILL_ROOT / p)
                if not p.exists():
                    rep.warn(f"{tag}: scratch_audio_path 文件不存在: {scratch}")
            if not line.get("fallback_mode"):
                rep.warn(f"{tag}: 建议显式指定 fallback_mode")

        if not line.get("emotion_ref_tag"):
            rep.warn(f"{tag}: 缺少 emotion_ref_tag（影响 STS 参考与缓存键稳定性）")

    # ---- 整场检查 ----
    if clause_lines == 0:
        rep.warn("全剧没有任何一句被拆为 clauses：若剧本确实无情绪拐点可忽略，否则违反铁律2")
    if neg_gap_count == 0:
        rep.warn("全剧没有任何负 gap_ms 抢话：对话会像轮流念稿（铁律4）")

    # ---- backchannel ----
    bcs = manifest.get("backchannels") or []
    if not isinstance(bcs, list):
        rep.err("manifest.backchannels 必须是数组")
    else:
        bc_types = set(((config.get("assets") or {}).get("backchannels") or {}).keys())
        for j, bc in enumerate(bcs):
            tag = f"backchannels[{j}]"
            if not bc.get("speaker"):
                rep.err(f"{tag}: 缺少 speaker")
            if not bc.get("type"):
                rep.err(f"{tag}: 缺少 type")
            elif bc_types and bc["type"] not in bc_types:
                rep.warn(f"{tag}: type={bc['type']} 不在资产表（可用: {', '.join(sorted(bc_types))}）")
            if not bc.get("after_line"):
                rep.err(f"{tag}: 缺少 after_line（锚点台词）")
            elif bc["after_line"] not in seen_ids:
                rep.err(f"{tag}: after_line={bc['after_line']} 不存在")
        if len(bcs) > 6:
            rep.warn(f"backchannel 数量 {len(bcs)} 偏多（建议一场戏 2–4 个）")

    # ---- sfx_events ----
    sfx = manifest.get("sfx_events") or []
    if not isinstance(sfx, list):
        rep.err("manifest.sfx_events 必须是数组")
    else:
        sfx_names = set(((config.get("assets") or {}).get("sfx") or {}).keys())
        for j, ev in enumerate(sfx):
            tag = f"sfx_events[{j}]"
            name = ev.get("name") or ev.get("asset")
            if not name:
                rep.err(f"{tag}: 缺少 name")
            elif sfx_names and name not in sfx_names:
                rep.warn(f"{tag}: name={name} 不在资产表（可用: {', '.join(sorted(sfx_names))}）")
            anchor = ev.get("anchor_line")
            if not anchor and ev.get("at_s") is None:
                rep.err(f"{tag}: 需要 anchor_line 或 at_s 之一")
            if anchor and anchor not in seen_ids:
                rep.err(f"{tag}: anchor_line={anchor} 不存在")

    # ---- bgm / native_bed ----
    bgm = manifest.get("bgm") or {}
    if bgm.get("path"):
        p = Path(bgm["path"])
        p = p if p.is_absolute() else (SKILL_ROOT / p)
        if not p.exists():
            rep.warn(f"bgm.path 文件不存在: {bgm['path']}")

    nb = manifest.get("native_bed") or {}
    if nb.get("path"):
        p = Path(nb["path"])
        p = p if p.is_absolute() else (SKILL_ROOT / p)
        if not p.exists():
            rep.warn(f"native_bed.path 文件不存在: {nb['path']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="validate_manifest — 清单/声音圣经校验与 QA 体检")
    parser.add_argument("manifest", help="scene_audio_manifest.json 路径")
    parser.add_argument("cast", help="cast_bible.json 路径")
    parser.add_argument("--strict", action="store_true", help="WARN 也视为失败")
    parser.add_argument("--quiet", action="store_true", help="仅输出结果行")
    args = parser.parse_args()

    mpath = Path(args.manifest)
    cpath = Path(args.cast)
    for p, label in ((mpath, "manifest"), (cpath, "cast_bible")):
        if not p.exists():
            console(f"❌ 找不到 {label}: {p}")
            return 2

    try:
        config = load_config()
    except Exception as exc:
        console(f"❌ 配置加载失败: {exc}")
        return 2

    try:
        manifest = read_json(mpath)
        cast = read_json(cpath)
    except Exception as exc:
        console(f"❌ JSON 解析失败: {exc}")
        return 2

    rep = Report()
    validate_cast(cast, config, rep)
    validate_manifest(manifest, cast, config, rep)

    if args.quiet:
        console("✅ 通过" if not rep.errors else f"❌ {len(rep.errors)} 个 ERROR")
    else:
        console(rep.render())

    if rep.errors:
        return 1
    if args.strict and rep.warnings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
