"""完整链路编排：波形切时间轴 → 文字识别 → TTS → 采样点级对齐 → 封装视频。

任何一步都不依赖 WorkBuddy 或云端 ASR，装好依赖后可完全离线运行
（选 local-vits + sensevoice 时；edge-tts 需要联网但不需要智能体）。
"""
import os
import json
import shutil
import numpy as np

from . import extract, vad, asr, tts, align, mux, voices, pace, pron, sentence, speakers, diarize
from .config import resolve_ffmpeg


class Cancelled(Exception):
    pass


def _default_output(cfg):
    if cfg.get("output"):
        return cfg["output"]
    stem = os.path.splitext(os.path.basename(cfg["input"]))[0]
    return os.path.join(cfg["out_dir"], f"{stem}_配音.mp4")


def run(cfg, log=print, progress=lambda pct, msg: None, cancel=lambda: False):
    cfg = voices.apply(cfg, cfg.get("voice") or voices.default_id())
    ffmpeg = resolve_ffmpeg(cfg)
    video = cfg["input"]
    if not video or not os.path.exists(video):
        raise FileNotFoundError("请先选择要配音的视频/音频文件")
    work = cfg["work_dir"]
    os.makedirs(work, exist_ok=True)
    sr_out = int(cfg.get("sample_rate", 48000))

    def ck(pct, msg):
        if cancel():
            raise Cancelled()
        log(msg)
        progress(pct, msg)

    ck(3, "[1/6] 提取音轨…")
    y, sr, audio_dur, _ = extract.extract(video, work, ffmpeg)
    vdur = extract.probe_duration(video, ffmpeg)
    total = vdur if vdur > 0 else audio_dur
    ck(8, f"     音轨 {audio_dur:.3f}s / 视频 {total:.3f}s")

    group_texts = []
    tf = cfg.get("timeline_file", "")
    if tf and os.path.exists(tf):
        with open(tf, "r", encoding="utf-8") as f:
            saved = json.load(f)
        segs = saved["segments"]
        total = float(saved.get("duration", total))
        srt = [tuple(x) for x in saved.get("srt", [])]
        group_texts = [t for _, _, t in srt]
        ck(35, f"[2/6] 复用时间轴 {tf}，{len(segs)} 个片段（文字可直接改）")
    else:
        ck(12, "[2/6] 波形静音分析，切出发声窗口…")
        chunks = vad.detect_chunks(y, sr, cfg["noise_db"],
                                   cfg["adaptive_ratio"], cfg["min_silence"])
        groups = vad.group_sentences(chunks, cfg["speaker_gap"])
        if not chunks:
            raise RuntimeError("没检测到人声，检查素材或调低「静音阈值」")
        ck(18, f"     {len(chunks)} 个发声窗口 / {len(groups)} 个句子组")

        ck(22, f"[3/6] 台词识别（{cfg['asr_engine']}）…")
        group_texts = asr.transcribe_groups(y, sr, chunks, groups,
                                            cfg["asr_engine"], cfg, log=log)
        if cancel():
            raise Cancelled()
        segs, srt = vad.build_timeline(chunks, groups, group_texts, total)
        ck(35, f"     台词：{' / '.join(t[:14] for t in group_texts)}")

        with open(os.path.join(work, "timeline.json"), "w", encoding="utf-8") as f:
            json.dump({"duration": total, "segments": segs, "srt": srt}, f,
                      ensure_ascii=False, indent=2)

    # 节奏策略：
    #   · 复用了时间轴 = 用户手改过的文件，完全以它为准（text/start/end/voice_end
    #     原样生效），不再自动重排，也不需要任何 locked 标记。
    #   · 只有全新识别（没有时间轴）才跑 pace.balance 自动均衡，修忽快忽慢/贴脸段。
    reuse_timeline = bool(tf and os.path.exists(tf))
    pace_stats = []
    if cfg.get("pace_balance", True) and not reuse_timeline:
        segs, pace_stats = pace.balance(
            segs, srt, borrow=float(cfg.get("pace_borrow", 0.90)), log=log,
            target_mid=float(cfg.get("pace_pause_mid", 0.18)),
            target_bnd=float(cfg.get("pace_pause_bnd", 0.55)))
        ck(38, f"     语速均衡完成，{len(pace_stats)} 段重排")
    else:
        # 尊重 JSON 里写好的 start/end/text/voice_end；缺 voice_end 时退回 end。
        for s in segs:
            if not s.get("voice_end"):
                s["voice_end"] = s["end"]
        if reuse_timeline:
            ck(38, "[时间轴] 已完全以你改过的文件为准（不自动重排、无需 locked）")

    # ---- 多人角色标注（轮流对话）----
    multi = speakers.multi_enabled(cfg)
    role_counts = {}
    if multi:
        if str(cfg.get("speaker_mode", "manual")).lower() == "auto":
            # 自动识别：core/diarize.py 是路牌，未接入会抛清晰异常，不静默降级。
            try:
                role_counts = diarize.assign_by_audio(
                    os.path.join(work, "audio.wav"), segs,
                    n_roles=4, log=log)
            except diarize.DiarizationError as e:
                raise RuntimeError(str(e))
        # 手动标注归一化（解析 [A]/[B] 前缀 + speaker 字段；自动结果只补未标注段）
        role_counts = speakers.normalize(segs, log=log)
        used = [r for r in speakers.ROLES if role_counts.get(r, 0)]
        ck(39, f"     多人模式：{len(used)} 个角色（{'/'.join(used)}），每段可用 [A]/[B] 前缀指定")

    ck(40, f"[4/6] 合成语音（{cfg['tts_engine']}）…")
    engine = tts.make_engine(cfg, ffmpeg)
    # 多音字校准：合成用「读音文本」，字幕/时间轴仍用原字
    pron.reload()
    texts = [pron.fix(s["text"]) for s in segs]
    n_fix = sum(1 for s, t in zip(segs, texts) if (s["text"] or "") != t)
    if n_fix:
        log(f"     多音字校准：{n_fix} 段已按读音替换后合成（字幕保留原字）")
    # ---- 波形定长 + 弹性停顿：按句子整段合成，句内绝不变速 ----
    # 旧策略逐段拧 rate（-14%~+37%）把波形硬塞进原窗口，是「时快时慢」的根源。
    # 新策略：一句一次合成，用真实波形时长定发声终点；超出到下一句的空间时
    # 整句统一微调一次（限幅），句内同速；句尾停顿由原声间隔弹性吸收。
    groups, order = sentence.group_indices(segs)
    sent_texts = ["".join(texts[i] for i in groups[g]) for g in order]
    if cancel():
        raise Cancelled()

    if not multi:
        # —— 单人（原行为，一行未改）——
        sent_audios = engine.synth_batch(sent_texts, log=log)
        engines_list, global_next = None, None
    else:
        # —— 多人：每句归属一个角色，每个角色用自己的音色/引擎合成 ——
        sent_roles = [segs[groups[g][0]].get("speaker", "A") for g in order]
        # 全局下一句起点：按全片时间排序的 group 顺序（order 本身即时间序），
        # 不分角色。这样不同角色的句子也会互相留出间隔，不会重叠。
        global_next = []
        for k in range(len(order)):
            nxt = (float(segs[groups[order[k + 1]][0]]["start"])
                   if k + 1 < len(order) else float(total))
            global_next.append(nxt)

        engine_by_role = {}
        for role in sorted(set(sent_roles)):
            vid = speakers.voice_for(cfg, role)
            cfg_r = voices.apply(cfg, vid)
            engine_by_role[role] = tts.make_engine(cfg_r, ffmpeg)
            log(f"     {role} 音色：{vid}（{engine_by_role[role].__class__.__name__}）")
        # 按角色批量合成各自句子，再按全局顺序放回。
        sent_audios = [None] * len(order)
        for role, eng_r in engine_by_role.items():
            idxs = [k for k, r in enumerate(sent_roles) if r == role]
            got = eng_r.synth_batch([sent_texts[k] for k in idxs], log=log)
            for k, a in zip(idxs, got):
                sent_audios[k] = a
        engines_list = [engine_by_role[r] for r in sent_roles]
        if cancel():
            raise Cancelled()

    blocks, retune = sentence.plan(
        segs, order, groups, sent_audios, sent_texts, engine, total, log=log,
        max_adjust=float(cfg.get("sentence_max_adjust", 0.15)),
        engines=engines_list, global_next=global_next)
    if multi:
        for b, role in zip(blocks, [segs[groups[g][0]].get("speaker", "A") for g in order]):
            b["speaker"] = role
    ck(62, f"     句子级定长完成：{len(retune)} 句，整块连续铺轨、句内不切分")

    # 字幕/时间轴只展示原字：去掉行内读音标注（合成已用 fix 后的文本）
    for s in segs:
        s["text"] = pron.clean(s["text"])
    # 把句子块的实际发声区间按字数比例分摊到它覆盖的各段，回填每段的
    # start / end / voice_end：让时间轴段级字段自洽（不再同句所有段共用一个
    # 句尾值），手动微调时每一段都有独立、递增、符合字数的时间点。
    # 注意：这只影响时间轴展示/字幕/校验；实际铺轨仍由 blocks 整块连续播放，
    # 句内不会真的在这些切点断开。
    for pos, g in enumerate(order):
        blk = blocks[pos]
        st = blk["start"]
        ve_all = st + blk["native"]
        idxs = groups[g]
        weights = [max(1, len([c for c in segs[i]["text"] if "\u4e00" <= c <= "\u9fff"]))
                   for i in idxs]
        tot = float(sum(weights)) or 1.0
        cursor = st
        for k, i in enumerate(idxs):
            seg_end = ve_all if k == len(idxs) - 1 else st + (ve_all - st) * (sum(weights[:k + 1]) / tot)
            segs[i]["start"] = round(cursor, 4)
            segs[i]["end"] = round(seg_end, 4)
            segs[i]["voice_end"] = round(seg_end, 4)
            cursor = seg_end
    srt_new = []
    for k, (a, b, t) in enumerate(srt):
        if k < len(blocks):
            a = blocks[k]["start"]
            b = round(blocks[k]["start"] + blocks[k]["native"], 3)
        srt_new.append((a, b, pron.clean(t)))
    srt = srt_new

    ck(70, "[5/6] 整块连续铺轨 + 音色一致化…")
    tone_kw = dict(tone_match=bool(cfg.get("tone_match", True)),
                   tone_strength=float(cfg.get("tone_strength", 0.85)),
                   loudness_match=bool(cfg.get("loudness_match", True)),
                   output_peak=float(cfg.get("output_peak", 0.89)))
    role_tracks = {}
    if not multi:
        track, report = align.build_track_blocks(blocks, total, sr_out, log=log, **tone_kw)
    else:
        # 各角色单独铺一条轨（音色一致化在角色内部做，男女声不会被拉成同一个音色），
        # 再叠加成总轨；最后统一限幅一次，避免各自 0.95 相加削波。
        import numpy as _np
        track = _np.zeros(int(round(total * sr_out)), dtype=_np.float32)
        report = []
        for role in sorted(set(b.get("speaker", "A") for b in blocks)):
            rb = [b for b in blocks if b.get("speaker", "A") == role]
            rt, rr = align.build_track_blocks(rb, total, sr_out, log=None,
                                              peak_limit=False, **tone_kw)
            role_tracks[role] = rt
            report.extend(rr)
            track += rt
        pk = float(_np.max(_np.abs(track)))
        if pk > 1e-6:
            track *= float(cfg.get("output_peak", 0.89)) / pk
        log(f"     多人叠加：{len(role_tracks)} 条角色轨 → 总轨，统一限幅 {pk:.3f}→"
            f"{float(cfg.get('output_peak', 0.89)):.3f}")
    wav_path = os.path.join(work, "dub_48k.wav")
    mux.write_wav(track, sr_out, wav_path)

    ck(85, "[6/6] 封装视频与校验…")
    out = _default_output(cfg)
    if mux.has_video(video, ffmpeg):
        mux.mux(video, wav_path, out, ffmpeg, cfg.get("video_bitrate", "192k"))
    else:
        out = os.path.splitext(out)[0] + ".wav"
        shutil.copyfile(wav_path, out)
        log("     输入没有视频流，直接交付配音音轨")
    stem = os.path.splitext(os.path.basename(out))[0]
    base = os.path.dirname(out)
    # 字幕带角色前缀（单人模式不加，保持原样）
    srt_out = speakers.srt_with_role(srt, segs) if multi else srt
    srt_path = mux.write_srt(srt_out, os.path.join(base, stem + "_台词.srt"))
    verify = mux.verify(track, sr_out, segs, total, blocks=blocks)
    role_voices = ({r: speakers.voice_for(cfg, r)
                    for r in sorted(set(b.get("speaker", "A") for b in blocks))}
                   if multi else {})
    mux.write_report({"tts_engine": cfg["tts_engine"], "asr_engine": cfg["asr_engine"],
                      "multi_voice": multi, "speaker_mode": cfg.get("speaker_mode", "manual"),
                      "role_voices": role_voices, "role_counts": role_counts,
                      "pace_balance": bool(cfg.get("pace_balance", True)),
                      "tone_match": bool(cfg.get("tone_match", True)),
                      "tone_strength": float(cfg.get("tone_strength", 0.85)),
                      "pace": pace_stats, "retune": retune,
                      "verify": verify, "segments": report},
                     os.path.join(base, stem + "_校验报告.json"))
    with open(os.path.join(base, stem + "_时间轴.json"), "w", encoding="utf-8") as f:
        json.dump({"duration": total, "segments": segs, "srt": srt_out}, f,
                  ensure_ascii=False, indent=2)

    # —— 多人：每个角色导出独立时间轴 JSON + 独立试听 ——
    export_paths = {"roles": {}}
    if multi:
        import subprocess
        for role in sorted(role_tracks):
            rsegs = [dict(sg) for sg in segs if sg.get("speaker") == role]
            # 该角色字幕：只保留属于它的句子组（srt 与 group 一一对应）
            rsrt = []
            for k, g in enumerate(order):
                if k < len(srt_out) and segs[groups[g][0]].get("speaker") == role:
                    rsrt.append(srt_out[k])
            rp = os.path.join(base, f"{stem}_声线{role}_时间轴.json")
            with open(rp, "w", encoding="utf-8") as f:
                json.dump({"duration": total, "speaker": role,
                           "voice": role_voices.get(role),
                           "segments": rsegs, "srt": rsrt},
                          f, ensure_ascii=False, indent=2)
            # 该角色纯音轨 wav + mp3（方便单独拿去换模型重配）
            rwav = os.path.join(work, f"dub_{role}_48k.wav")
            mux.write_wav(role_tracks[role], sr_out, rwav)
            rmp3 = os.path.join(base, f"{stem}_声线{role}_试听.mp3")
            try:
                subprocess.run([ffmpeg, "-y", "-v", "error", "-i", rwav,
                                "-codec:a", "libmp3lame", "-b:a", "192k", rmp3],
                               check=True)
            except Exception:
                rmp3 = ""
            export_paths["roles"][role] = {"timeline": rp, "mp3": rmp3, "wav": rwav}
            log(f"     导出资线 {role}：{rp}")

    # 顺手导出试听 mp3
    try:
        import subprocess
        mp3 = os.path.join(base, stem + "_试听.mp3")
        subprocess.run([ffmpeg, "-y", "-v", "error", "-i", wav_path,
                        "-codec:a", "libmp3lame", "-b:a", "192k", mp3], check=True)
    except Exception:
        mp3 = ""
        log("     MP3 试听导出跳过（不影响成品）")

    ck(100, f"完成：{out}")
    return {"output": out, "wav": wav_path, "srt": srt_path, "mp3": mp3,
            "verify": verify, "segments": segs, "group_texts": group_texts,
            "timeline": os.path.join(work, "timeline.json"),
            "multi_voice": multi, "role_voices": role_voices,
            "role_counts": role_counts, "role_exports": export_paths["roles"]}
