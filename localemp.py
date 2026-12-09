# server.py
"""localemp WebSocket 语音合成服务。

请求示例（流式）：
{
  "reqid": "...",
  "params": {
    "chara": "角色目录名",
    "content": [{"emotion": "中立", "text": "第一段。", "speed": 1}],
    "stream": true
  }
}

content 每项的 speed 为可选语速倍率（默认 1，大于 1 更快、小于 1 更慢），
支持数字或字符串（如 "1.2"、"1.2倍"）；缺省或非法时按 1 处理。

角色的 meta.json 可配置 top_k / top_p / temperature / speed / text_language /
sentence_gap_ms / segment_gap_ms / use_asr，缺省时使用默认值；
每段最终语速 = meta.speed × content[i].speed。

stream 默认 false；也可以在 empconfig.json 的连接配置里写 "stream": true，
作为该连接的默认值。开启后：合成完下一段，就把上一段偏小的部分提升到当前
平均响度、做完段间补间并立即发送，最后一段在全部合成完后发送。

合成失败时（参数错误、角色资源缺失、模型加载失败、生成或导出异常等），
服务会向业务方回一个错误包，而不是静默不响应。错误包与音频走同一个
数据接口，只是 type=json：
{
  "type": "error",
  "reqid": "...",
  "error": {"code": "synthesis_failed", "message": "语音合成失败，请稍后重试。"}
}
错误包里的 code/message 是稳定的对外提示，不含异常堆栈、文件路径、模型名
等技术细节；这些细节只写入服务端日志，便于排查。
"""
import asyncio
import websockets
import json
import os
import re
import traceback
import requests
import inference_webui as inf
import mediaout
from asr_utils import get_asr_model, recognize_audio
from meta_params import read_synthesis_params

# 每段可选 speed 倍率的默认值与截断范围
_SPEED_DEFAULT = 1.0
_SPEED_MIN = 0.5
_SPEED_MAX = 2.0

# ---------------------------------------------------------------------------
# 错误包
# ---------------------------------------------------------------------------
# 对外只暴露稳定的错误码与提示语；技术细节（异常、路径、模型名等）只写日志。
ERROR_CODE_INVALID_REQUEST = "invalid_request"
ERROR_CODE_CHARACTER_UNAVAILABLE = "character_unavailable"
ERROR_CODE_MODEL_LOAD_FAILED = "model_load_failed"
ERROR_CODE_SYNTHESIS_FAILED = "synthesis_failed"

ERROR_MESSAGE_INVALID_REQUEST = "语音合成请求参数不正确。"
ERROR_MESSAGE_CHARACTER_UNAVAILABLE = "角色配置或参考音频不可用。"
ERROR_MESSAGE_MODEL_LOAD_FAILED = "语音模型加载失败，请稍后重试。"
ERROR_MESSAGE_SYNTHESIS_FAILED = "语音合成失败，请稍后重试。"

# 错误包走数据接口时使用的 type；服务端按这个值决定如何解析消息体。
# 如果业务方约定用别的类型，只需要改这里。
ERROR_PACKAGE_DATA_TYPE = "json"


class SynthesisError(Exception):
    """一次合成请求失败。

    public_message / code 会放进错误包，必须是稳定的、可展示给用户的文本；
    detail 用于保存原始异常信息，只记录到服务端日志。
    """

    def __init__(
        self,
        message=ERROR_MESSAGE_SYNTHESIS_FAILED,
        code=ERROR_CODE_SYNTHESIS_FAILED,
        detail=None,
    ):
        super().__init__(message)
        self.public_message = message
        self.code = code
        self.detail = detail


def build_error_package(reqid, message, code):
    """构造对外错误包；只包含可展示的提示，不包含任何技术细节。"""
    return {
        "type": "error",
        "reqid": reqid,
        "error": {
            "code": code,
            "message": message,
        },
    }


def send_error_package(response_url, token, reqid, message, code, timeout=15):
    """
    把错误包发给业务方。

    错误包与音频使用同一个数据接口，只是 type=json、消息体为 JSON；
    发送失败只记录日志，避免在错误处理路径上再次抛出异常。
    """
    package = build_error_package(reqid, message, code)
    try:
        response = requests.post(
            f"{response_url}/aichat/kh$localModelDeployData",
            params={"reqid": reqid, "type": ERROR_PACKAGE_DATA_TYPE},
            data=json.dumps(package, ensure_ascii=False).encode("utf-8"),
            headers={
                "authorization": f"Bearer {token}",
                "content-type": "application/json; charset=utf-8",
            },
            timeout=timeout,
        )
        print(
            f"发送错误包结束，reqid={reqid}，code={code}，"
            f"状态码: {response.status_code}"
        )
        return response
    except Exception as e:
        print(f"发送错误包失败，reqid={reqid}，code={code}: {e}")
        return None


# 全局消息队列，所有连接收到的有效消息都会放入此队列排队处理
message_queue = asyncio.Queue()

# 全局模型状态（可根据需要改为按配置独立，此处保持全局单一模型）
sovits = ""
gpt = ""

# 流式模式默认关闭。打开方式（优先级从高到低）：
#   1. 请求 params.stream / 顶层 stream；
#   2. empconfig.json 对应连接里的 "stream": true。
# 打开后：合成完下一段，才把上一段偏小的部分提升到“至今的平均音量”、
# 做完段间补间，然后立刻发送上一段；最后一段在全部合成完后发送。
_TRUE_VALUES = {"1", "true", "yes", "on", "y", "t"}
_FALSE_VALUES = {"", "0", "false", "no", "off", "n", "f"}


def _as_bool(value, default=False):
    """宽松解析请求里的布尔参数；无法识别时返回 default。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE_VALUES:
            return True
        if text in _FALSE_VALUES:
            return False
    return default


def _as_speed(value, default=_SPEED_DEFAULT):
    """
    宽松解析每段可选的 speed 倍率，支持数字和字符串。
    字符串里取第一个数字，例如 "1.2"、"1.2倍"、"speed=0.9"；
    缺省、非法或非正数按 1，超范围则截断到 0.5~2.0。
    """
    if value is None:
        return default
    if isinstance(value, str):
        matched = re.search(r"[-+]?[0-9]+(?:\.[0-9]+)?", value)
        if not matched:
            return default
        value = matched.group(0)
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return default
    if speed != speed or speed <= 0:  # NaN 或非正数
        return default
    return round(min(max(speed, _SPEED_MIN), _SPEED_MAX), 2)


def _has_speakable_text(text):
    """文本里是否有可朗读的字符（汉字、字母、数字等），纯标点/空白返回 False。"""
    if not isinstance(text, str):
        return False
    return bool(re.search(r"[^\W_]", text, re.UNICODE))


def _log_synthesis_error(reqid, exc):
    """把合成失败的完整技术细节写入日志；这些内容不会进入错误包。"""
    print(f"{reqid}:合成失败，code={exc.code}，对用户提示: {exc.public_message}")
    if exc.detail:
        print(f"{reqid}:失败详情: {exc.detail}")
    if exc.__cause__ is not None:
        traceback.print_exception(type(exc.__cause__), exc.__cause__, exc.__cause__.__traceback__)
    else:
        traceback.print_exception(type(exc), exc, exc.__traceback__)


def process_data(data, on_chunk=None, default_stream=False):
    """
    处理语音生成请求。

    :param data:           请求 JSON 数据
    :param on_chunk:       流式模式下每个片段的发送回调，参数为 MP3 字节
    :param default_stream: 请求没有指定 stream 时的默认值（来自 empconfig）
    :return: 非流式模式返回整段 MP3 字节；流式模式已通过 on_chunk 发送，返回 None
    :raises SynthesisError: 任一环节合成失败；错误信息已脱敏，可直接回给业务方
    """
    # 新协议把朗读参数放在 params 下；旧协议平铺在根上，这里两种都兼容。
    params = data.get("params")
    if not isinstance(params, dict):
        params = {}
    chara = params.get("chara", data.get("chara"))
    reqid = data.get("reqid") or params.get("reqid")
    content = params.get("content", data.get("content"))
    if not isinstance(chara, str) or not chara or not content or not isinstance(content, list):
        detail = "缺少 params.chara/content（或顶层 chara/content），或字段类型不正确"
        print(f"{reqid}:{detail}")
        raise SynthesisError(
            ERROR_MESSAGE_INVALID_REQUEST,
            code=ERROR_CODE_INVALID_REQUEST,
            detail=detail,
        )

    stream = _as_bool(
        params.get("stream", data.get("stream", default_stream)),
        default_stream,
    )

    base_dir = os.path.join("kh_models", chara)
    meta_path = os.path.join(base_dir, "meta.json")

    if not os.path.isfile(meta_path):
        detail = f"meta.json 不存在: {meta_path}"
        print(f"{reqid}:{detail}")
        raise SynthesisError(
            ERROR_MESSAGE_CHARACTER_UNAVAILABLE,
            code=ERROR_CODE_CHARACTER_UNAVAILABLE,
            detail=detail,
        )

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_content = json.load(f)
    except Exception as e:
        detail = f"读取 meta.json 失败: {e}"
        print(f"{reqid}:{detail}")
        raise SynthesisError(
            ERROR_MESSAGE_CHARACTER_UNAVAILABLE,
            code=ERROR_CODE_CHARACTER_UNAVAILABLE,
            detail=detail,
        ) from e

    if not isinstance(meta_content, dict):
        detail = "meta.json 的内容不是 JSON 对象"
        print(f"{reqid}:{detail}")
        raise SynthesisError(
            ERROR_MESSAGE_CHARACTER_UNAVAILABLE,
            code=ERROR_CODE_CHARACTER_UNAVAILABLE,
            detail=detail,
        )

    # meta.json 里的合成参数（top_k / top_p / temperature 等）作为本角色默认值
    synth = read_synthesis_params(
        meta_content,
        language_choices=list(inf.dict_language.keys()),
        default_language="中文",
    )
    top_k = synth["top_k"]
    top_p = synth["top_p"]
    temperature = synth["temperature"]
    base_speed = synth["speed"]
    text_language = synth["text_language"]
    sentence_gap_ms = synth["sentence_gap_ms"]
    segment_gap_ms = synth["segment_gap_ms"]

    # 切换模型权重（如需）
    global sovits, gpt
    try:
        if meta_content.get("sovits") != sovits:
            list(inf.change_sovits_weights(meta_content["sovits"], "中文", "中文"))
            sovits = meta_content["sovits"]
        if meta_content.get("gpt") != gpt:
            inf.change_gpt_weights(meta_content["gpt"])
            gpt = meta_content["gpt"]
    except Exception as e:
        detail = f"切换模型权重失败: {e}"
        print(f"{reqid}:{detail}")
        traceback.print_exc()
        raise SynthesisError(
            ERROR_MESSAGE_MODEL_LOAD_FAILED,
            code=ERROR_CODE_MODEL_LOAD_FAILED,
            detail=detail,
        ) from e

    # ASR 用于每句生成后核对字数；meta 关闭或模型加载失败则跳过校验
    recognize_fn = None
    if synth["use_asr"]:
        if get_asr_model() is not None:
            recognize_fn = recognize_audio
        else:
            print(f"{reqid}:ASR 模型不可用，跳过字数校验")

    def content_pieces():
        """按内容段逐段合成，每段产出 [AudioPiece, ...]，供整段或流式使用。"""
        for idx, item in enumerate(content):
            if not isinstance(item, dict):
                detail = f"content[{idx}] 不是 JSON 对象"
                print(f"{reqid}:{detail}")
                raise SynthesisError(
                    ERROR_MESSAGE_INVALID_REQUEST,
                    code=ERROR_CODE_INVALID_REQUEST,
                    detail=detail,
                )

            emotion = item.get("emotion")
            text = item.get("text")
            if not emotion or not isinstance(text, str) or not text.strip():
                detail = f"第 {idx} 项缺少 emotion 或有效的 text"
                print(f"{reqid}:{detail}")
                raise SynthesisError(
                    ERROR_MESSAGE_INVALID_REQUEST,
                    code=ERROR_CODE_INVALID_REQUEST,
                    detail=detail,
                )

            # 纯标点/空白没有可朗读内容，跳过即可，不算合成失败
            if not _has_speakable_text(text):
                print(f"{reqid}:第 {idx} 项没有可朗读内容，跳过")
                continue

            # 每段可选语速倍率，缺省 1；最终语速 = meta 基准语速 × 每段 speed
            speed = round(base_speed * _as_speed(item.get("speed")), 2)

            emote_path = os.path.join(base_dir, f"【{emotion}】.mp3")
            if not os.path.isfile(emote_path):
                detail = f"参考音频不存在: {emote_path}"
                print(f"{reqid}:{detail}")
                raise SynthesisError(
                    ERROR_MESSAGE_CHARACTER_UNAVAILABLE,
                    code=ERROR_CODE_CHARACTER_UNAVAILABLE,
                    detail=detail,
                )

            def synthesize(sentence, _emote_path=emote_path, _speed=speed):
                """单句合成：关闭 TTS 内部切句，切句与空白处理统一交给 mediaout。"""
                tts_gen = inf.get_tts_wav(
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    ref_wav_path=_emote_path,
                    prompt_text=None,
                    prompt_language="中文",
                    text_language=text_language,
                    text=sentence,
                    how_to_cut="不切",
                    speed=_speed,
                )
                return next(tts_gen)

            try:
                print(
                    f"{reqid}:生成语音片段 [{idx}]: emotion={emotion}, speed={speed:g}, "
                    f"top_k={top_k}, top_p={top_p:g}, temperature={temperature:g}, text={text}"
                )
                pieces = mediaout.generate_audio_segments(text, synthesize, recognize_fn)
            except SynthesisError:
                raise
            except Exception as e:
                detail = f"第 {idx} 项生成失败: {e}"
                print(f"{reqid}:{detail}")
                traceback.print_exc()
                raise SynthesisError(
                    ERROR_MESSAGE_SYNTHESIS_FAILED,
                    code=ERROR_CODE_SYNTHESIS_FAILED,
                    detail=detail,
                ) from e

            if not pieces:
                detail = f"第 {idx} 项没有生成有效音频"
                print(f"{reqid}:{detail}")
                raise SynthesisError(
                    ERROR_MESSAGE_SYNTHESIS_FAILED,
                    code=ERROR_CODE_SYNTHESIS_FAILED,
                    detail=detail,
                )
            yield pieces

    if stream and on_chunk is not None:
        print(f"{reqid}:流式模式开启（合成完下一段后发送上一段）")
        sent = 0
        try:
            for chunk in mediaout.stream_segments(
                content_pieces(),
                sentence_gap_ms=sentence_gap_ms,
                segment_gap_ms=segment_gap_ms,
            ):
                sent += 1
                print(f"{reqid}:流式发送第 {sent} 段，时长 {len(chunk)}ms")
                on_chunk(mediaout.export_as_mp3_bytes(chunk))
        except SynthesisError:
            raise
        except Exception as e:
            detail = f"流式生成或发送失败（已发送 {sent} 段）: {e}"
            print(f"{reqid}:{detail}")
            traceback.print_exc()
            raise SynthesisError(
                ERROR_MESSAGE_SYNTHESIS_FAILED,
                code=ERROR_CODE_SYNTHESIS_FAILED,
                detail=detail,
            ) from e

        if sent == 0:
            detail = "流式模式没有成功生成任何音频片段"
            print(f"{reqid}:{detail}")
            raise SynthesisError(
                ERROR_MESSAGE_SYNTHESIS_FAILED,
                code=ERROR_CODE_SYNTHESIS_FAILED,
                detail=detail,
            )
        return None

    if stream:
        print(f"{reqid}:流式模式需要发送回调，已退回整段发送")

    try:
        generated = list(content_pieces())
    except SynthesisError:
        raise
    except Exception as e:
        detail = f"整段合成失败: {e}"
        print(f"{reqid}:{detail}")
        traceback.print_exc()
        raise SynthesisError(
            ERROR_MESSAGE_SYNTHESIS_FAILED,
            code=ERROR_CODE_SYNTHESIS_FAILED,
            detail=detail,
        ) from e

    if not generated:
        detail = "没有成功生成任何音频片段"
        print(f"{reqid}:{detail}")
        raise SynthesisError(
            ERROR_MESSAGE_SYNTHESIS_FAILED,
            code=ERROR_CODE_SYNTHESIS_FAILED,
            detail=detail,
        )

    # 把所有内容段的音频响度统一拉到平均响度
    all_pieces = [piece for pieces in generated for piece in pieces]

    try:
        mediaout.normalize_loudness(all_pieces)

        # 同一段内容内部的多句、不同内容段之间，静音长度都取 meta 配置
        audio_segments = [
            mediaout.concat_with_silence(
                [piece.segment for piece in pieces], silence_ms=sentence_gap_ms
            )
            for pieces in generated
        ]
        combined = mediaout.concat_with_silence(
            audio_segments, silence_ms=segment_gap_ms
        )
        if len(combined) == 0:
            raise ValueError("拼接后的音频为空")
        mp3_bytes = mediaout.export_as_mp3_bytes(combined)
        if not mp3_bytes:
            raise ValueError("导出的 MP3 为空")
    except SynthesisError:
        raise
    except Exception as e:
        detail = f"音频后处理或导出失败: {e}"
        print(f"{reqid}:{detail}")
        traceback.print_exc()
        raise SynthesisError(
            ERROR_MESSAGE_SYNTHESIS_FAILED,
            code=ERROR_CODE_SYNTHESIS_FAILED,
            detail=detail,
        ) from e

    # 发送响应由调用方统一处理，这里只返回整段音频
    return mp3_bytes


async def message_processor():
    """
    从消息队列中取出消息并处理，确保串行处理。

    合成成功时发送音频；任一环节失败时发送统一的错误包，
    错误包中只包含脱敏后的提示，技术细节写到日志。
    """
    while True:
        item = await message_queue.get()
        if item is None:
            break  # 停止信号
        data, response_url, response_token, reqid, default_stream = item
        print(f"处理消息 reqid={reqid}，目标 URL={response_url}，默认流式={default_stream}")
        sent_chunks = 0

        def send_audio(mp3_bytes):
            """把一段 MP3 发给业务方；流式模式下会被调用多次。"""
            nonlocal sent_chunks
            # type 会被服务端当成音频格式，必须是 mp3/wav 这类扩展名，不能写 response
            response = requests.post(
                f"{response_url}/aichat/kh$localModelDeployData?reqid={reqid}&type=mp3",
                data=mp3_bytes,
                headers={"authorization": f"Bearer {response_token}"},
                timeout=60,
            )
            if response.status_code >= 400:
                raise RuntimeError(f"发送音频失败，HTTP {response.status_code}")
            sent_chunks += 1
            print(f"发送第 {sent_chunks} 段结束，reqid={reqid}，状态码: {response.status_code}")

        try:
            mp3_bytes = process_data(
                data, on_chunk=send_audio, default_stream=default_stream
            )
            if mp3_bytes is None:
                # 流式模式正常走 on_chunk；一段都没发出去视为合成失败
                if sent_chunks == 0:
                    raise SynthesisError(
                        ERROR_MESSAGE_SYNTHESIS_FAILED,
                        code=ERROR_CODE_SYNTHESIS_FAILED,
                        detail="流式模式没有发送任何音频片段",
                    )
            else:
                # 非流式模式：整段合成完后只发一次
                send_audio(mp3_bytes)
        except SynthesisError as e:
            _log_synthesis_error(reqid, e)
            send_error_package(
                response_url,
                response_token,
                reqid,
                e.public_message,
                e.code,
            )
        except Exception as e:
            # 兜底：未预料到的异常同样回错误包，技术细节只写日志
            print(f"reqid={reqid} 处理请求时发生未预期错误: {e}")
            traceback.print_exc()
            send_error_package(
                response_url,
                response_token,
                reqid,
                ERROR_MESSAGE_SYNTHESIS_FAILED,
                ERROR_CODE_SYNTHESIS_FAILED,
            )
        finally:
            message_queue.task_done()


async def websocket_listener(config):
    """
    单个 WebSocket 连接监听器，负责连接、重连，并将收到的有效消息放入全局队列。
    :param config: 字典，包含 url、token，以及可选的 stream 默认值
    """
    url = config["url"]
    token = config["token"]
    # 连接级默认值：请求里没有 stream 时按 empconfig 的配置走（默认关闭）
    default_stream = _as_bool(config.get("stream", False))
    reconnect_delay = 1

    while True:
        try:
            print(f"[{url}] 正在连接...")
            async with websockets.connect(
                url + "/aichat/kh$localModelDeploy?model_type=audio&client_id=gpt-sovits",
                extra_headers={"authorization": f"Bearer {token}"}
            ) as websocket:
                print(f"[{url}] 连接成功，等待消息...")
                async for message in websocket:
                    print(f"[{url}] 收到消息...")
                    try:
                        data = json.loads(message)
                    except json.JSONDecodeError:
                        print(f"[{url}] 收到非 JSON 格式消息，已忽略")
                        continue

                    if not isinstance(data, dict):
                        print(f"[{url}] 收到非对象格式消息，已忽略")
                        continue

                    if data.get("type") != "audio":
                        continue

                    reqid = data.get("reqid")
                    if not reqid:
                        print(f"[{url}] 消息缺少 reqid，忽略")
                        continue

                    # 构造用于发送响应的完整 URL 前缀（http 形式）
                    # 假设 config 中的 url 是 "ws://host:port" 格式，替换为 http
                    response_url = url.replace("ws://", "http://").replace("wss://", "https://").rstrip("/")
                    # 将消息放入队列，携带必要的发送信息
                    await message_queue.put(
                        (data, response_url, token, reqid, default_stream)
                    )
        except (websockets.exceptions.ConnectionClosed, ConnectionError, OSError) as e:
            print(f"[{url}] 连接断开: {e}，{reconnect_delay}秒后重试...")
        except KeyboardInterrupt:
            print(f"[{url}] 程序被用户中断")
            break
        except Exception as e:
            print(f"[{url}] 未预期错误: {e}，{reconnect_delay}秒后重试...")
        await asyncio.sleep(reconnect_delay)


async def main():
    # 启动消息处理器
    processor_task = asyncio.create_task(message_processor())
    CONFIGS = []
    with open("empconfig.json", "r", encoding="utf-8") as f:
        CONFIGS = json.load(f)
    # 为每个配置启动独立的监听任务
    listener_tasks = [
        asyncio.create_task(websocket_listener(cfg))
        for cfg in CONFIGS
    ]

    try:
        # 等待所有任务（实际上它们会一直运行）
        await asyncio.gather(*listener_tasks)
    except KeyboardInterrupt:
        print("正在停止所有任务...")
    finally:
        # 发送停止信号给处理器
        await message_queue.put(None)
        await processor_task
        for task in listener_tasks:
            task.cancel()
        await asyncio.gather(*listener_tasks, return_exceptions=True)

if __name__ == "__main__":
    asyncio.run(main())