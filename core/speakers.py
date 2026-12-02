"""多角色（声线）标注：把台词分配给 A/B/C/D 最多 4 个角色。

标注方式（手动，立即生效）：
  * 在时间轴 JSON 的 segment 上加 "speaker": "B" 字段；或
  * 直接把角色前缀写进 text：  "[B]这句话由B说" / "【B】..." / "B:..." / "B：..."
  两者都支持，前缀会被剥离，不会念出来、也不会留在字幕里。
  没标注的段落统一归到 A（默认角色），因此旧时间轴完全兼容，行为不变。

角色音色：config.json 的 speaker_voices 字典 {"A": "edge:xxx", "B": "local:60", ...}。
每个角色可以独立选引擎（edge-tts / local-vits），真正实现「不同时间轴用不同模型」。

自动识别（speaker_mode="auto"）：见 core/diarize.py 的路牌说明。
"""
import re

ROLES = ("A", "B", "C", "D")
DEFAULT_ROLE = "A"

# 行首角色前缀：[A] / 【A】 / A: / A： / A| / A、
# 中文紧跟括号标注（[B]这句话）没有空格，所以空白是可选的；括号形式要求闭合。
_PREFIX = re.compile(
    r"^\s*(?:"
    r"[\[【]\s*([A-Da-d])\s*[\]】]"          # [A] / 【A】
    r"|([A-Da-d])\s*[:：|、]"                 # A: / A：
    r")\s*")


def parse_text(text):
    """从台词里剥离角色前缀，返回 (role, clean_text)。无前缀 -> (None, 原文)。"""
    if not text:
        return None, text
    m = _PREFIX.match(text)
    if not m:
        return None, text
    raw = m.group(1) or m.group(2)
    if not raw:
        return None, text
    role = raw.upper()
    rest = text[m.end():]
    return role, rest


def normalize(segs, log=print):
    """把 speaker 字段/文本前缀统一写进 seg["speaker"]，并剥掉文本前缀。

    就地修改 segs，返回统计 {"A": n, "B": n, ...}。
    """
    counts = {r: 0 for r in ROLES}
    for s in segs:
        role = None
        # 1) 显式字段优先
        raw = str(s.get("speaker") or "").strip().upper()
        if raw in ROLES:
            role = raw
        # 2) 文本前缀
        r2, clean = parse_text(s.get("text", ""))
        if r2:
            role = r2
            s["text"] = clean
        # 3) 默认 A
        if role not in ROLES:
            role = DEFAULT_ROLE
        s["speaker"] = role
        counts[role] += 1
    if log:
        used = ", ".join(f"{r}:{counts[r]}" for r in ROLES if counts[r])
        log(f"     角色分配：{used}")
    return counts


def group_indices(segs):
    """按角色聚合段下标，返回 {role: [idx,...]} 和按首次出现排序的角色列表。"""
    groups, order = {}, []
    for i, s in enumerate(segs):
        r = s.get("speaker", DEFAULT_ROLE)
        if r not in groups:
            groups[r] = []
            order.append(r)
        groups[r].append(i)
    return groups, order


def srt_with_role(srt, segs):
    """给字幕每行加角色前缀，例如 "[B]台词"，方便在字幕里分辨说话人。"""
    out = []
    for k, (a, b, t) in enumerate(srt):
        r = segs[k].get("speaker", DEFAULT_ROLE) if k < len(segs) else DEFAULT_ROLE
        out.append((a, b, f"[{r}]{t}"))
    return out


def multi_enabled(cfg):
    return bool(cfg.get("multi_voice", False))


def voice_for(cfg, role):
    """取角色对应的音色 id；没配就回退到全局音色。"""
    m = cfg.get("speaker_voices") or {}
    return m.get(role) or cfg.get("voice")
