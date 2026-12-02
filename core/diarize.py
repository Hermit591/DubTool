"""============================================================================
【路牌 / HANDOFF】自动声线识别（speaker diarization）—— 尚未接入，留给后续 AI
============================================================================

状态：2026-12-02 目前「多角色配音」走的是【手动标注】路径：
      在时间轴 JSON 每段加 "speaker": "A"/"B"/"C"/"D"，或在台词前写 [A]/[B]。
      详见 core/speakers.py。

本文件是给之后接手这个项目的 AI / 开发者的**接入路牌**。用户明确要求：
保留自动识别功能，但目前先手动可改，自动识别这块做好标注/路牌，
告诉之后的 AI 应该怎么做。你（接手者）要做的见下方「接入步骤」。

-------------------------------------------------------------------------------
一、要解决的问题
-------------------------------------------------------------------------------
自动听出「哪一段是谁说的」，把每段台词归到 A/B/C/D，写入 seg["speaker"]。
输出必须与手动标注完全同构，这样下游 pipeline/align/UI 一行都不用改：

    segs[i]["speaker"] = "A" | "B" | "C" | "D"

-------------------------------------------------------------------------------
二、环境现状（已核实 2026-12-02）
-------------------------------------------------------------------------------
* Python:        <你的 Python，例如 python>
* sherpa-onnx:   2.0.1（已装；含 OfflineSpeakerDiarization / FastClusteringConfig）
* 缺：说话人分离模型文件（segmentation + embedding），需下载到 models/diarize/。
* 已验证 GitHub release 可连通（HEAD 返回 200），hf-mirror 的 pyannote bin 返 403，
  所以走 GitHub release 下载，不要走 hf-mirror。

-------------------------------------------------------------------------------
三、接入步骤（照做即可）
-------------------------------------------------------------------------------
STEP 1  下载两个模型到 <项目目录>/models/diarize/：

    # 说话人分段模型（pyannote segmentation 3.0）
    curl -L -o sherpa-onnx-pyannote-segmentation-3-0.tar.bz2 ^
      https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2
    tar -xjf sherpa-onnx-pyannote-segmentation-3-0.tar.bz2

    # 说话人声纹嵌入模型（3D-Speaker，中文，16k）
    curl -L -o 3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx ^
      https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
    注意官方 URL 里 "recongition" 是拼写错误的正确写法，别改成 recognition。

STEP 2  用 sherpa-onnx 官方 API 跑分离（已按 2.0.1 核实，完整可运行版本在官方文档
        https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/python.html
        和 https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speaker-diarization.py）：

        import sherpa_onnx, soundfile as sf, numpy as np
        cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model="models/diarize/sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
                    window_shift_ratio=0.1)),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model="models/diarize/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=n_roles,          # 已知角色数填 2~4；未知填 -1 用 threshold
                threshold=0.5),                # num_clusters=-1 时生效，越小分得越细
            min_duration_on=0.3, min_duration_off=0.5)
        sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        if not cfg.validate(): raise RuntimeError("模型路径不对")
        y, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        y = y[:, 0]
        if sr != sd.sample_rate: 用 librosa.resample 重采样到 sd.sample_rate
        result = sd.process(y).sort_by_start_time()
        # result 每项: r.start / r.end (秒) / r.speaker (int: 0,1,2...)

STEP 3  把 diarization 结果映射到角色字母（关键：按时间重心排序，保证同一个人
        跨全片始终是同一个字母，而不是每次聚类编号都变）：

        # 1) 收集每个 speaker_id 的所有发声时长，按时长降序 -> 主角色排前面
        dur = {}
        for r in result: dur[r.speaker] = dur.get(r.speaker, 0) + (r.end - r.start)
        ranked = [sid for sid, _ in sorted(dur.items(), key=lambda kv: -kv[1])]
        sid2role = {sid: ROLES[i] for i, sid in enumerate(ranked[:4])}

        # 2) 对每个时间轴段，找与它时间重叠最多的 diarization 区间，取其角色
        for s in segs:
            mid = (s["start"] + s["end"]) / 2.0
            hit = min(result, key=lambda r: 0 if r.start<=mid<=r.end else
                      min(abs(mid-r.start), abs(mid-r.end)))
            s["speaker"] = sid2role.get(hit.speaker, "A")

        # 3) 调用 speakers.normalize(segs) 统一/校验；用户手写的 [A]/[B] 前缀或
        #    显式 "speaker" 字段应优先保留 —— 自动结果只填没标注的段，
        #    这样「自动识别 + 手动可改」两者不冲突。

STEP 4  接线：把 assign_by_audio() 的实现补完（下方 TODO 处），然后在 pipeline
        的 speaker_mode=="auto" 分支调用它。UI 里「自动识别声线」按钮已预留，
        见 app.py 的 _auto_diarize（当前点开会提示未接入）。

-------------------------------------------------------------------------------
四、设计约束（改动时务必保持）
-------------------------------------------------------------------------------
* 下游 pipeline / align / mux 只认 seg["speaker"]，不关心它是手标还是自动来的。
* 最多 4 个角色（ROLES = A/B/C/D），超过就合并到 D 或提示用户。
* 自动结果绝不覆盖用户显式标注 —— 手动优先是硬规则。
* 模型下载失败/缺文件时抛清晰异常，不要静默退回单人，避免用户以为识别成功。
"""


ROLES = ("A", "B", "C", "D")
MODEL_DIR = None  # 接手者填 os.path.join(ROOT, "models", "diarize")


class DiarizationError(RuntimeError):
    """模型缺失或识别失败。"""


def models_ready(cfg=None):
    """检查分离模型是否已下载。未接入阶段恒定返回 False。"""
    return False


def assign_by_audio(audio_path, segs, n_roles=2, sample_rate=16000, log=print):
    """TODO(接手者实现)：自动识别每段说话人，写入 seg["speaker"]。

    当前为路牌占位：明确抛错告知未接入，不静默降级。
    实现请严格照本文件「三、接入步骤」的 STEP 1~4，尤其：
      - 自动只填没有 speaker 标注的段（手动优先）；
      - 用时长排名把 speaker_id 稳定映射到 A/B/C/D；
      - 返回统计 {"A": n, ...} 供 UI 显示。
    """
    raise DiarizationError(
        "自动声线识别尚未接入。请看 core/diarize.py 文件头的路牌，"
        "按 STEP 1~4 下载两个模型并实现本函数；目前请手动在台词前加 [A]/[B] 标注。")
