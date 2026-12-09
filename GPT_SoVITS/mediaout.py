# mediaout.py
"""语音生成结果的后处理工具。

主要职责：
1. 在代码里按中文标点（。？！……）切句，不再依赖 TTS 内部的切句逻辑；
2. 每句生成后立即切除首尾静音，再用 ASR 核对字数（标点不计）；
3. 字数差超过 20% 时按“最靠近句子中间的逗号”拆句重新生成；
4. 已不可再切、或字数差在 10%~20% 之间时重新生成一次，取字数差最小的版本；
5. 字数差在 2 个字以内视为无差异；
6. 把各段响度统一拉到平均响度（明显偏离的段直接剔除）；
7. 支持流式输出：合成完下一段后，把上一段按截至当前的平均响度提升，
   并做好段间补间再交给调用方发送。
"""

from dataclasses import dataclass
from pydub import AudioSegment
import numpy as np
import io
import math
import re
import unicodedata


@dataclass
class AudioPiece:
    """一段音频及其对应的原文，便于后续 ASR 校验。"""

    text: str
    segment: AudioSegment

# ---------------------------------------------------------------------------
# 文本切句
# ---------------------------------------------------------------------------

# 句末标点（省略号可能连续出现，如“……”，处理时会一并吞掉后续同类符号）
SENTENCE_END_CHARS = "。？！?!…"
# 用于二次拆句的逗号（全角、半角）
COMMA_CHARS = "，,"
# 仅由这些字符组成的片段视为空项
_PUNCT_CHARS = set(
    "。？！?!…，,、；;：:—~～.·\"'“”‘’（）()《》〈〉【】[]{} \t\r\n"
)

# 静音与 ASR 校验阈值
DEFAULT_SILENCE_DBFS = -45.0   # 低于该响度视为空白
DEFAULT_KEEP_SILENCE_MS = 50   # 切除首尾静音时保留的余量，避免切得太生硬
DEFAULT_MAX_SPLIT_DEPTH = 3    # 最多递归拆几层，避免无限拆分
DEFAULT_ASR_SPLIT_RATIO = 0.20  # 字数差超过 20% 时拆句
DEFAULT_ASR_RETRY_RATIO = 0.10  # 字数差超过 10% 时重新生成一次
DEFAULT_ASR_IGNORE_UNITS = 2.0  # 字数差在 2 个字以内视为无差异
DEFAULT_LOUDNESS_OUTLIER_DB = 12.0  # 低于响度中位数该值的段视为明显偏离，直接剔除
DEFAULT_TRANSITION_MS = 200        # 拼接时检测/渐变的首尾时长
DEFAULT_TRANSITION_MAX_DB = 6.0    # 拼接渐变的最大增益，避免过于突兀
DEFAULT_TRANSITION_MIN_DIFF_DB = 0.5  # 小于该响度差时不做渐变
DEFAULT_SENTENCE_GAP_MS = 300      # 同一段内容里句与句之间的静音
DEFAULT_SEGMENT_GAP_MS = 500       # 内容段与内容段之间的静音
DEFAULT_STREAM_MAX_GAIN_DB = 12.0  # 流式响度调整的最大增益，避免把噪声放大


def _clean(text: str) -> str:
    return (text or "").strip()


def _meaningful_chars(text: str) -> str:
    """去掉标点与空白后的有效字符，用于判断片段是否为空。"""
    return "".join(ch for ch in text if ch not in _PUNCT_CHARS and not ch.isspace())


# 汉字 / 日文假名 / 韩文音节 / 西文单词（含数字）
_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[.'’\-][A-Za-z0-9]+)*")


def count_text_units(text: str) -> float:
    """
    统计“字数”，用于比较输入文本与 ASR 识别结果。

    规则：
    - 英文/数字：一个单词算 1 个字；
    - 中文：一个汉字算 1 个字；
    - 日文：出现假名时按日文处理，假名和汉字合计每 2 个字符算 1 个字；
    - 韩文：一个音节算 1 个字。

    返回浮点数（日文可能出现 0.5）。
    """
    if not text:
        return 0.0

    text = unicodedata.normalize("NFKC", text)
    kana = len(_KANA_RE.findall(text))
    han = len(_HAN_RE.findall(text))
    hangul = len(_HANGUL_RE.findall(text))

    # 去掉汉/假名/韩文后再统计西文单词，避免重复计数
    rest = _HAN_RE.sub(" ", text)
    rest = _KANA_RE.sub(" ", rest)
    rest = _HANGUL_RE.sub(" ", rest)
    words = len(_WORD_RE.findall(rest))

    if kana > 0:
        # 日文：假名 + 汉字，两个字算一个字
        return (kana + han) / 2.0 + hangul + words
    return float(han + hangul + words)


def split_sentences(text: str) -> list:
    """
    按 。？！…… 等句末符号切句，保留标点，跳过空项。
    换行同样视为句子边界；只有标点或空白的片段会被丢弃。
    """
    if not text:
        return []

    sentences = []
    buf = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]

        if ch == "\r":
            i += 1
            continue

        if ch == "\n":
            sentence = _clean("".join(buf))
            if _meaningful_chars(sentence):
                sentences.append(sentence)
            buf = []
            i += 1
            continue

        buf.append(ch)
        if ch in SENTENCE_END_CHARS:
            # 连续标点（例如“？！”、“……”）归入同一句
            while i + 1 < n and text[i + 1] in SENTENCE_END_CHARS:
                i += 1
                buf.append(text[i])
            sentence = _clean("".join(buf))
            if _meaningful_chars(sentence):
                sentences.append(sentence)
            buf = []
        i += 1

    sentence = _clean("".join(buf))
    if _meaningful_chars(sentence):
        sentences.append(sentence)

    return sentences


def split_at_middle_comma(text: str, min_part_chars: int = 2):
    """
    在“最靠近句子中间”的逗号处把一句话拆成两句。
    前半句保留逗号（让 TTS 有自然的停顿），返回 (前一句, 后一句)；
    没有可用逗号时返回 None。
    """
    if not text:
        return None

    positions = [i for i, ch in enumerate(text) if ch in COMMA_CHARS]
    if not positions:
        return None

    center = (len(text) - 1) / 2.0
    for pos in sorted(positions, key=lambda p: abs(p - center)):
        left = _clean(text[: pos + 1])
        right = _clean(text[pos + 1:])
        if (
            len(_meaningful_chars(left)) >= min_part_chars
            and len(_meaningful_chars(right)) >= min_part_chars
        ):
            return left, right

    return None


# ---------------------------------------------------------------------------
# 音频空白检测
# ---------------------------------------------------------------------------


def _chunk_db(segment: AudioSegment, chunk_ms: float):
    """把音频按 chunk_ms 分块，返回每块的 dBFS、每块帧数与采样率。"""
    samples = np.asarray(segment.get_array_of_samples())
    if samples.size == 0:
        return np.empty(0, dtype=np.float64), 1, segment.frame_rate

    if segment.channels > 1:
        samples = samples.reshape(-1, segment.channels).mean(axis=1)

    max_amp = float(1 << (8 * segment.sample_width - 1))
    mono = samples.astype(np.float64) / max_amp

    chunk_frames = max(1, int(round(segment.frame_rate * chunk_ms / 1000.0)))
    n_chunks = mono.shape[0] // chunk_frames

    if n_chunks == 0:
        rms = math.sqrt(float(np.mean(mono ** 2)) + 1e-24)
        return np.array([20.0 * math.log10(max(rms, 1e-12))]), mono.shape[0], segment.frame_rate

    blocks = mono[: n_chunks * chunk_frames].reshape(n_chunks, chunk_frames)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1) + 1e-24)
    db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    return db, chunk_frames, segment.frame_rate


def silence_stats(segment: AudioSegment, silence_dbfs: float = DEFAULT_SILENCE_DBFS,
                  chunk_ms: float = 20) -> dict:
    """
    统计音频中的空白（静音）情况。

    返回 dict：
      duration_ms     总时长
      silent_ms       空白总时长
      silent_ratio    空白占比（0~1）
      lead_silent_ms  开头连续空白时长
      trail_silent_ms 结尾连续空白时长
    """
    db, chunk_frames, frame_rate = _chunk_db(segment, chunk_ms)
    duration_ms = float(len(segment))

    if db.size == 0:
        return {
            "duration_ms": duration_ms,
            "silent_ms": 0.0,
            "silent_ratio": 0.0,
            "lead_silent_ms": 0.0,
            "trail_silent_ms": 0.0,
        }

    chunk_ms_actual = chunk_frames * 1000.0 / frame_rate
    silent = db < silence_dbfs
    silent_chunks = int(np.count_nonzero(silent))

    if silent_chunks == 0:
        lead_chunks = trail_chunks = 0
    elif silent_chunks == db.size:
        lead_chunks = trail_chunks = int(db.size)
    else:
        lead_chunks = int(np.argmax(~silent))
        trail_chunks = int(np.argmax(~silent[::-1]))

    return {
        "duration_ms": duration_ms,
        "silent_ms": silent_chunks * chunk_ms_actual,
        "silent_ratio": silent_chunks / float(db.size),
        "lead_silent_ms": lead_chunks * chunk_ms_actual,
        "trail_silent_ms": trail_chunks * chunk_ms_actual,
    }


def trim_silence(segment: AudioSegment, silence_dbfs: float = DEFAULT_SILENCE_DBFS,
                 chunk_ms: float = 10, keep_ms: float = DEFAULT_KEEP_SILENCE_MS) -> AudioSegment:
    """截掉音频首尾的空白，保留 keep_ms 的余量。"""
    if len(segment) == 0:
        return segment

    stats = silence_stats(segment, silence_dbfs=silence_dbfs, chunk_ms=chunk_ms)
    start = max(0, int(stats["lead_silent_ms"] - keep_ms))
    end = len(segment) - max(0, int(stats["trail_silent_ms"] - keep_ms))

    if end <= start:
        return AudioSegment.empty()
    return segment[start:end]


# ---------------------------------------------------------------------------
# 生成流程：切句 -> 生成 -> 切除首尾静音 -> ASR 核对 -> 拆句/重生成
# ---------------------------------------------------------------------------


def _synthesize_segment(text, synthesize_fn, silence_dbfs, keep_silence_ms):
    """合成一句，并立即切除首尾静音；生成失败返回 None。"""
    try:
        audio_tuple = synthesize_fn(text)
        segment = numpy_to_audiosegment(audio_tuple)
    except Exception as exc:
        print(f"[mediaout] 生成失败: {text!r} ({exc})")
        return None

    original_ms = len(segment)
    segment = trim_silence(segment, silence_dbfs=silence_dbfs, keep_ms=keep_silence_ms)
    if len(segment) != original_ms:
        print(f"[mediaout] 切除首尾静音: {original_ms}ms -> {len(segment)}ms")
    return segment


@dataclass
class _AsrCheck:
    transcript: str
    expected: float
    got: float
    diff: float
    ratio: float


def _check_text(text, segment, recognize_fn):
    """ASR 识别并按字数计算差距；没有 ASR 或识别失败时返回 None。"""
    if recognize_fn is None:
        return None

    expected = count_text_units(text)
    if len(segment) == 0:
        # 整段空白，直接当作完全不匹配，避免被“2 字以内不算差”放过
        print(f"[mediaout] ASR: 音频为空，跳过识别 | 原文={text!r} 字数={expected:g}")
        return _AsrCheck("", expected, 0.0, expected, 1.0)

    try:
        transcript = recognize_fn(segment) or ""
    except Exception as exc:
        print(f"[mediaout] ASR 识别失败，跳过字数校验: {text!r} ({exc})")
        return None

    got = count_text_units(transcript)
    diff = abs(got - expected)
    if expected <= 0 or diff <= DEFAULT_ASR_IGNORE_UNITS:
        ratio = 0.0
    else:
        ratio = diff / expected

    print(
        f"[mediaout] ASR: 原文={text!r} | 识别={transcript!r} | "
        f"字数={got:g}/{expected:g} | 差={diff:g}（{ratio:.0%}）"
    )

    return _AsrCheck(transcript, expected, got, diff, ratio)


def _retry_pick_best(text, segment, check, synthesize_fn, recognize_fn,
                     silence_dbfs, keep_silence_ms):
    """重新生成一次，在原版本与重生成版本中取字数差更小的一个。"""
    print(f"[mediaout] 字数差 {check.diff:g}（{check.ratio:.0%}），重新生成一次: {text!r}")
    retry_segment = _synthesize_segment(text, synthesize_fn, silence_dbfs, keep_silence_ms)

    best_segment, best_diff = segment, check.diff
    if retry_segment is not None and len(retry_segment) > 0:
        retry_check = _check_text(text, retry_segment, recognize_fn)
        if retry_check is not None:
            print(f"[mediaout] 重新生成后字数差 {retry_check.diff:g}（{retry_check.ratio:.0%}）")
            if retry_check.diff < best_diff:
                best_segment, best_diff = retry_segment, retry_check.diff
                print(f"[mediaout] 采用重新生成的版本: {text!r}")

    if len(best_segment) == 0:
        print(f"[mediaout] 两次生成都没有有效音频，剔除: {text!r}")
        return []
    return [AudioPiece(text=text, segment=best_segment)]


def _generate_one(text, synthesize_fn, recognize_fn, depth, max_split_depth,
                  min_part_chars, silence_dbfs, keep_silence_ms):
    text = _clean(text)
    if not _meaningful_chars(text):
        return []

    segment = _synthesize_segment(text, synthesize_fn, silence_dbfs, keep_silence_ms)
    if segment is None:
        return []

    check = _check_text(text, segment, recognize_fn)
    if check is None:
        # 没有 ASR 可用时，只保留切除静音后的音频
        return [AudioPiece(text=text, segment=segment)] if len(segment) > 0 else []

    if check.ratio <= DEFAULT_ASR_RETRY_RATIO:
        return [AudioPiece(text=text, segment=segment)] if len(segment) > 0 else []

    # 字数差超过 20%：优先按最靠近中间的逗号拆成两句重新生成
    if check.ratio > DEFAULT_ASR_SPLIT_RATIO and depth < max_split_depth:
        parts = split_at_middle_comma(text, min_part_chars=min_part_chars)
        if parts:
            print(
                f"[mediaout] ASR 字数差 {check.diff:g}（{check.ratio:.0%}）超过 "
                f"{DEFAULT_ASR_SPLIT_RATIO:.0%}，拆句重试: {parts[0]!r} | {parts[1]!r}"
            )
            left = _generate_one(
                parts[0], synthesize_fn, recognize_fn, depth + 1, max_split_depth,
                min_part_chars, silence_dbfs, keep_silence_ms,
            )
            right = _generate_one(
                parts[1], synthesize_fn, recognize_fn, depth + 1, max_split_depth,
                min_part_chars, silence_dbfs, keep_silence_ms,
            )
            if left and right:
                return left + right
            print("[mediaout] 拆句后生成不完整，退回整句重新生成")

    # 已不可再切，或字数差在 10%~20% 之间：重新生成一次，取字数差最小的版本
    return _retry_pick_best(
        text, segment, check, synthesize_fn, recognize_fn, silence_dbfs, keep_silence_ms
    )


def generate_audio_segments(
    text: str,
    synthesize_fn,
    recognize_fn=None,
    *,
    max_split_depth: int = DEFAULT_MAX_SPLIT_DEPTH,
    min_part_chars: int = 2,
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
    keep_silence_ms: float = DEFAULT_KEEP_SILENCE_MS,
) -> list:
    """
    按标点切句后逐句生成：每句生成完立即切除首尾静音并跑 ASR 核对字数，
    字数差超过 20% 时按中间逗号拆句；不可再切或字数差在 10%~20% 时
    重新生成一次并取字数差最小的版本。

    :param text:          原始文本
    :param synthesize_fn: 合成回调，签名 synthesize_fn(text) -> (sample_rate, np.ndarray)
    :param recognize_fn:  ASR 回调，签名 recognize_fn(segment) -> str；为 None 时跳过校验
    :return: AudioPiece 列表（含原文与音频），按句子顺序排列
    """
    pieces = []
    for sentence in split_sentences(text):
        pieces.extend(
            _generate_one(
                sentence, synthesize_fn, recognize_fn, 0, max_split_depth,
                min_part_chars, silence_dbfs, keep_silence_ms,
            )
        )
    return pieces


# ---------------------------------------------------------------------------
# 响度统一：把所有片段拉到平均响度
# ---------------------------------------------------------------------------


def _segment_dbfs(segment):
    """整段音频的 RMS 响度（dBFS），静音/空音频返回 None。"""
    if len(segment) == 0:
        return None
    try:
        db = float(segment.dBFS)
    except Exception:
        return None
    if not math.isfinite(db):
        return None
    return db


def loudness_reference(levels, outlier_db: float = DEFAULT_LOUDNESS_OUTLIER_DB):
    """
    根据一组 RMS 响度计算目标响度。

    返回 (目标响度, 离群阈值)：
    - 目标响度取“剔除明显偏小的值”之后的平均值；
    - 低于阈值的片段视为明显偏离（近乎静音等），不参与平均，也不做增益。
    没有有效响度时返回 (None, None)。
    """
    if not levels:
        return None, None

    median = float(np.median(levels))
    threshold = median - outlier_db
    kept = [db for db in levels if db >= threshold]
    if not kept:
        kept = levels
        threshold = None
    return float(np.mean(kept)), threshold


def normalize_loudness(pieces, target_dbfs=None, outlier_db: float = DEFAULT_LOUDNESS_OUTLIER_DB):
    """
    计算所有片段的平均响度，只把偏小的片段提升到该响度。
    比平均响度大的片段保持原样（只提升、不降低）。
    明显偏离的段（近乎静音等）直接剔除：既不参与平均响度，也不做增益。

    :param pieces:      AudioPiece 列表，会被原地修改并返回
    :param target_dbfs: 指定目标响度；为 None 时取剔除离群值后的平均
    :param outlier_db:  低于中位数该值（dB）的片段视为明显偏离
    """
    levels = []
    for piece in pieces:
        db = _segment_dbfs(piece.segment)
        if db is not None:
            levels.append(db)

    if not levels:
        return pieces

    if target_dbfs is None:
        target, threshold = loudness_reference(levels, outlier_db)
        excluded = [db for db in levels if threshold is not None and db < threshold]
        if excluded:
            print(
                f"[mediaout] 剔除 {len(excluded)} 段明显偏离的音频"
                f"（低于中位数 {outlier_db:.0f}dB），不参与响度统一"
            )
    else:
        target = float(target_dbfs)
        threshold = None

    print(f"[mediaout] 平均响度 {target:.1f} dBFS，只提升偏小的音频响度")

    for piece in pieces:
        db = _segment_dbfs(piece.segment)
        if db is None:
            continue
        if threshold is not None and db < threshold:
            continue  # 近乎静音等明显偏离的段直接跳过
        gain = target - db
        if gain >= 0.05:  # 只提升，不降低
            piece.segment = piece.segment.apply_gain(gain)

    return pieces


# ---------------------------------------------------------------------------
# 段间响度过渡：避免前一段结尾和后一段开头音量跳变
# ---------------------------------------------------------------------------


def _slice_dbfs(segment, start_ms, end_ms):
    """取一段音频区间的 RMS 响度（dBFS），静音/空区间返回 None。"""
    start = max(0, int(start_ms))
    end = min(len(segment), int(end_ms))
    if end <= start:
        return None
    try:
        db = float(segment[start:end].dBFS)
    except Exception:
        return None
    return db if math.isfinite(db) else None


def _apply_gain_curve(segment, start_ms, length_ms, start_db, end_db):
    """在指定区间按 dB 线性变化施加增益。"""
    if segment.sample_width != 2:
        return segment  # 目前 TTS 输出都是 16bit，其他位宽直接跳过

    samples = np.asarray(segment.get_array_of_samples())
    if segment.channels > 1:
        samples = samples.reshape(-1, segment.channels)
        total_frames = samples.shape[0]
    else:
        total_frames = samples.shape[0]

    count = int(round(segment.frame_rate * length_ms / 1000.0))
    start = max(0, int(round(segment.frame_rate * start_ms / 1000.0)))
    count = min(count, total_frames - start)
    if count <= 0:
        return segment

    gains = np.power(10.0, np.linspace(start_db, end_db, count) / 20.0)
    if segment.channels > 1:
        gains = gains[:, None]

    work = samples.astype(np.float64)
    work[start:start + count] *= gains
    work = np.clip(work, -32768, 32767).astype(np.int16)

    return AudioSegment(
        data=work.tobytes(),
        sample_width=2,
        frame_rate=segment.frame_rate,
        channels=segment.channels,
    )


def smooth_loudness_transition(
    prev,
    nxt,
    transition_ms: int = DEFAULT_TRANSITION_MS,
    max_db: float = DEFAULT_TRANSITION_MAX_DB,
    min_diff_db: float = DEFAULT_TRANSITION_MIN_DIFF_DB,
):
    """
    检测前一段末尾与后一段的响度差，做一次轻微的渐变：
    - 前一段结尾比后一段轻：把前一段末尾逐渐提升到接近后一段响度；
    - 后一段比前一段轻：让后一段开头从前一段响度逐渐降到自身响度。
    返回 (处理后的前一段, 处理后的后一段)。
    """
    if len(prev) == 0 or len(nxt) == 0:
        return prev, nxt

    duration = int(min(transition_ms, len(prev), len(nxt)))
    if duration <= 0:
        return prev, nxt

    tail_db = _slice_dbfs(prev, len(prev) - duration, len(prev))
    next_db = _segment_dbfs(nxt)
    next_head_db = _slice_dbfs(nxt, 0, duration)
    if tail_db is None or next_db is None or next_head_db is None:
        return prev, nxt

    diff = next_db - tail_db
    if diff > min_diff_db:
        boost = min(diff, max_db)
        print(
            f"[mediaout] 段间响度渐变：上一段末尾提升 {boost:.1f}dB"
            f"（{duration}ms）"
        )
        prev = _apply_gain_curve(prev, len(prev) - duration, duration, 0.0, boost)
    elif -diff > min_diff_db:
        start_gain = min(max(tail_db - next_head_db, 0.0), max_db)
        if start_gain >= 0.05:
            print(
                f"[mediaout] 段间响度渐变：下一段开头由 +{start_gain:.1f}dB"
                f" 降到 0dB（{duration}ms）"
            )
            nxt = _apply_gain_curve(nxt, 0, duration, start_gain, 0.0)

    return prev, nxt


def _head_dbfs(segment, duration_ms: int = DEFAULT_TRANSITION_MS):
    """取一段音频开头的 RMS 响度（dBFS），空音频返回 None。"""
    return _slice_dbfs(segment, 0, min(duration_ms, len(segment)))


def _predicted_head_dbfs(segment, target_dbfs, max_gain_db):
    """
    预测“下一段”按目标响度调整后的开头响度。

    流式发送前一段时，下一段还没有做响度调整；这里按同一个目标响度预估它的
    增益，用来给前一段结尾做补间。
    """
    head_db = _head_dbfs(segment)
    db = _segment_dbfs(segment)
    if head_db is None or db is None or target_dbfs is None:
        return head_db
    # 与 boost_loudness 一致：只提升，不降低
    gain = min(max(target_dbfs - db, 0.0), max_gain_db)
    return head_db + gain


def transition_tail_loudness(
    segment,
    next_head_db,
    transition_ms: int = DEFAULT_TRANSITION_MS,
    max_db: float = DEFAULT_TRANSITION_MAX_DB,
    min_diff_db: float = DEFAULT_TRANSITION_MIN_DIFF_DB,
):
    """
    流式发送前对“前一段”的结尾做响度补间。

    在 transition_ms 内把结尾响度平滑地拉向下一段开头，避免播放到段间时音量
    突然跳变。与 smooth_loudness_transition 不同，这里只改前一段（下一段还没
    最终确定），因此结尾既可以升也可以降，变化幅度限制在 ±max_db。
    """
    if len(segment) == 0 or next_head_db is None:
        return segment

    duration = int(min(transition_ms, len(segment)))
    if duration <= 1:
        return segment

    tail_db = _slice_dbfs(segment, len(segment) - duration, len(segment))
    if tail_db is None:
        return segment

    diff = float(next_head_db) - tail_db
    if abs(diff) <= min_diff_db:
        return segment

    delta = max(-max_db, min(max_db, diff))
    if abs(delta) < 0.05:
        return segment
    print(
        f"[mediaout] 流式补间：上一段结尾 {tail_db:.1f} -> {tail_db + delta:.1f} dBFS"
        f"（{duration}ms，{delta:+.1f}dB）"
    )
    return _apply_gain_curve(segment, len(segment) - duration, duration, 0.0, delta)


# ---------------------------------------------------------------------------
# 基础音频工具
# ---------------------------------------------------------------------------


def numpy_to_audiosegment(audio_tuple: tuple) -> AudioSegment:
    """
    将 Gradio TTS 输出 (sample_rate, audio_array) 转换为 AudioSegment 对象。
    """
    sample_rate, audio_array = audio_tuple

    # 确定声道数与数据类型
    if audio_array.dtype != np.int16:
        audio_array = (audio_array * 32767).astype(np.int16)

    if audio_array.ndim == 1:
        channels = 1
    elif audio_array.ndim == 2:
        # 通常形状为 (声道数, 采样点数) 或 (采样点数, 声道数)
        channels = audio_array.shape[0] if audio_array.shape[0] < audio_array.shape[1] else audio_array.shape[1]
        # 若数据是 (采样点数, 声道数) 需转置为 pydub 期望的 (声道数, 采样点数) 布局
        if audio_array.shape[1] == channels:
            audio_array = audio_array.T
    else:
        raise ValueError("不支持的音频数组维度")

    return AudioSegment(
        data=audio_array.tobytes(),
        sample_width=2,               # int16 = 2 bytes
        frame_rate=sample_rate,
        channels=channels
    )


def concat_with_silence(
    segments: list,
    silence_ms: int = 500,
    smooth_transition: bool = True,
    transition_ms: int = DEFAULT_TRANSITION_MS,
    transition_max_db: float = DEFAULT_TRANSITION_MAX_DB,
    transition_min_diff_db: float = DEFAULT_TRANSITION_MIN_DIFF_DB,
) -> AudioSegment:
    """
    将多个 AudioSegment 按顺序拼接，每段之间插入指定时长的静音。
    拼接前会检测相邻两段的响度差并做轻微渐变，避免音量突然跳变。
    """
    segments = [seg for seg in (segments or []) if seg is not None and len(seg) > 0]
    if not segments:
        return AudioSegment.empty()

    if smooth_transition and len(segments) > 1:
        adjusted = [segments[0]]
        for next_segment in segments[1:]:
            prev_segment, next_segment = smooth_loudness_transition(
                adjusted[-1],
                next_segment,
                transition_ms=transition_ms,
                max_db=transition_max_db,
                min_diff_db=transition_min_diff_db,
            )
            adjusted[-1] = prev_segment
            adjusted.append(next_segment)
        segments = adjusted

    silence = AudioSegment.silent(duration=silence_ms)
    combined = segments[0]
    for seg in segments[1:]:
        combined += silence + seg
    return combined


# ---------------------------------------------------------------------------
# 流式输出：合成完下一段后，把上一段调好响度、做好补间，再交给调用方发送
# ---------------------------------------------------------------------------


def boost_loudness(
    segment: AudioSegment,
    target_dbfs,
    max_gain_db: float = DEFAULT_STREAM_MAX_GAIN_DB,
):
    """
    把一段音频的 RMS 响度提升到目标值；达到或超过目标的保持原样。
    与 normalize_loudness 一样只提升、不降低，避免把情绪较重的段压小；
    单次提升限制在 max_gain_db 内。
    """
    if target_dbfs is None or len(segment) == 0:
        return segment

    db = _segment_dbfs(segment)
    if db is None:
        return segment

    gain = min(target_dbfs - db, max_gain_db)
    if gain < 0.05:
        return segment
    return segment.apply_gain(gain)


class StreamingAssembler:
    """
    流式组包器：逐段喂入已合成的 AudioPiece 列表，按“截至目前”的平均响度
    把上一段调好并交出来。

    每段到达时：
    1. 记录这一段所有句子的原始响度；
    2. 把上一段（此时下一段已经合成完）偏小的句子提升到当前平均值；
    3. 段内按 sentence_gap_ms 拼接并做句间渐变；
    4. 用下一段开头的响度给上一段结尾做补间；
    5. 如果不是最后一段，末尾补上 segment_gap_ms，作为可发送的音频返回。

    最后一段没有“下一段”，在 finish() 时调好响度直接返回。
    这样调用方拿到一段就能立刻发送，而不用等整篇合成完。
    """

    def __init__(
        self,
        *,
        sentence_gap_ms: int = DEFAULT_SENTENCE_GAP_MS,
        segment_gap_ms: int = DEFAULT_SEGMENT_GAP_MS,
        transition_ms: int = DEFAULT_TRANSITION_MS,
        transition_max_db: float = DEFAULT_TRANSITION_MAX_DB,
        transition_min_diff_db: float = DEFAULT_TRANSITION_MIN_DIFF_DB,
        loudness_outlier_db: float = DEFAULT_LOUDNESS_OUTLIER_DB,
        max_gain_db: float = DEFAULT_STREAM_MAX_GAIN_DB,
    ):
        self.sentence_gap_ms = int(sentence_gap_ms)
        self.segment_gap_ms = int(segment_gap_ms)
        self.transition_ms = int(transition_ms)
        self.transition_max_db = float(transition_max_db)
        self.transition_min_diff_db = float(transition_min_diff_db)
        self.loudness_outlier_db = float(loudness_outlier_db)
        self.max_gain_db = float(max_gain_db)
        self._levels = []      # 已合成句子的原始响度，用于计算“至今的平均音量”
        self._pending = None   # 已合成、等下一段到达后再发送的段

    def add(self, pieces):
        """
        加入一段（AudioPiece 列表）。
        返回上一段处理好的 AudioSegment；还没有上一段时返回 None。
        """
        pieces = [
            piece for piece in (pieces or [])
            if piece is not None
            and piece.segment is not None
            and len(piece.segment) > 0
        ]
        if not pieces:
            return None

        for piece in pieces:
            db = _segment_dbfs(piece.segment)
            if db is not None:
                self._levels.append(db)

        previous, self._pending = self._pending, pieces
        if previous is None:
            return None
        return self._assemble(previous, next_pieces=pieces)

    def finish(self):
        """所有段都加入完后调用，返回最后一段处理好的 AudioSegment。"""
        previous, self._pending = self._pending, None
        if previous is None:
            return None
        return self._assemble(previous, next_pieces=None)

    def _assemble(self, pieces, next_pieces):
        target, threshold = loudness_reference(self._levels, self.loudness_outlier_db)
        if target is not None:
            print(f"[mediaout] 流式：当前平均响度 {target:.1f} dBFS，提升上一段偏小的句子")
            for piece in pieces:
                db = _segment_dbfs(piece.segment)
                if db is None:
                    continue
                if threshold is not None and db < threshold:
                    # 与 normalize_loudness 一致：明显偏小的段不参与、也不调整
                    continue
                piece.segment = boost_loudness(piece.segment, target, self.max_gain_db)

        # 段内多句：按句间静音拼接，并做句间响度渐变
        chunk = concat_with_silence(
            [piece.segment for piece in pieces],
            silence_ms=self.sentence_gap_ms,
            smooth_transition=True,
            transition_ms=self.transition_ms,
            transition_max_db=self.transition_max_db,
            transition_min_diff_db=self.transition_min_diff_db,
        )
        if len(chunk) == 0:
            return None

        if next_pieces:
            # 下一段还没调响度，按同一个目标响度预估它开头会落在多少 dBFS
            next_head_db = _predicted_head_dbfs(
                next_pieces[0].segment, target, self.max_gain_db
            )
            chunk = transition_tail_loudness(
                chunk,
                next_head_db,
                transition_ms=self.transition_ms,
                max_db=self.transition_max_db,
                min_diff_db=self.transition_min_diff_db,
            )
            if self.segment_gap_ms > 0:
                chunk += AudioSegment.silent(
                    duration=self.segment_gap_ms, frame_rate=chunk.frame_rate
                )

        return chunk


def stream_segments(
    segments,
    *,
    sentence_gap_ms: int = DEFAULT_SENTENCE_GAP_MS,
    segment_gap_ms: int = DEFAULT_SEGMENT_GAP_MS,
    transition_ms: int = DEFAULT_TRANSITION_MS,
    transition_max_db: float = DEFAULT_TRANSITION_MAX_DB,
    transition_min_diff_db: float = DEFAULT_TRANSITION_MIN_DIFF_DB,
    loudness_outlier_db: float = DEFAULT_LOUDNESS_OUTLIER_DB,
    max_gain_db: float = DEFAULT_STREAM_MAX_GAIN_DB,
):
    """
    流式整理逐段合成的音频。

    :param segments: 可迭代对象，每次产出一段的 AudioPiece 列表（生成器即可）
    :yield: 可以直接导出/发送的 AudioSegment，顺序与内容段一致

    每收到下一段，就产出上一段；最后一段在迭代结束时产出。
    """
    assembler = StreamingAssembler(
        sentence_gap_ms=sentence_gap_ms,
        segment_gap_ms=segment_gap_ms,
        transition_ms=transition_ms,
        transition_max_db=transition_max_db,
        transition_min_diff_db=transition_min_diff_db,
        loudness_outlier_db=loudness_outlier_db,
        max_gain_db=max_gain_db,
    )
    for pieces in segments:
        chunk = assembler.add(pieces)
        if chunk is not None:
            yield chunk
    chunk = assembler.finish()
    if chunk is not None:
        yield chunk


def export_as_mp3_bytes(audio_segment: AudioSegment) -> bytes:
    """将 AudioSegment 导出为 MP3 字节流。"""
    buffer = io.BytesIO()
    audio_segment.export(buffer, format="mp3")
    return buffer.getvalue()


# 保留原函数以兼容其他调用（若无其他调用可移除）
def save_audio_as_mp3(audio_tuple: tuple) -> bytes:
    seg = numpy_to_audiosegment(audio_tuple)
    return export_as_mp3_bytes(seg)
