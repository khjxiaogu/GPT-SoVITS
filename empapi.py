# empapi.py
"""单文件 HTTP 任务式语音合成服务（与 localemp.py 共用同一套合成逻辑）。

和 localemp.py 的区别：localemp 是“WebSocket 长连接 + 收到消息立即合成 + 回推”，
本服务改成“HTTP 请求 + 内置任务队列 + 轮询状态 + 下载结果”：

    1. 客户端 POST 创建任务，立刻拿到 task_id，任务进入队列排队；
    2. 服务端只有一个合成工作线程，严格按 FIFO 串行执行（切换模型权重是全局的，
       并发执行会互相踩权重与显存，必须串行）；
    3. 客户端用 task_id 轮询状态；
    4. 成功后可下载 MP3 结果；
    5. 已结束（成功或失败）的任务可以删除，会同时清掉结果文件。

四个业务端点（均以 /api 前缀；配置了 token 时需带 Bearer 鉴权）：

    POST   /api/tasks              创建任务，返回 202 + task_id
    GET    /api/tasks/{task_id}    查询任务状态
    GET    /api/tasks/{task_id}/result   下载任务结果（MP3）
    DELETE /api/tasks/{task_id}    删除已结束的任务及其结果

另有辅助端点 GET /healthz，供启动脚本/探活使用。

------------------------------------------------------------------------------
创建任务
------------------------------------------------------------------------------
POST /api/tasks
Content-Type: application/json

{
  "reqid": "可选，业务方自己的请求号，会原样回显",
  "params": {
    "chara": "ghf",
    "content": [
      {"emotion": "中立", "text": "第一段。", "speed": 1.1},
      {"emotion": "开心", "text": "第二段。", "speed": "0.9倍"}
    ]
  }
}

字段含义与 localemp 完全一致：
    - chara        kh_models 下的角色目录名（必填）
    - content      内容段数组（必填），每段 emotion + text，speed 可选
    - speed        相对该角色 meta.json 基准语速的倍率，0.5~2.0，缺省 1
    - stream       任务模式只产出整段 MP3，这里的 stream 会被忽略
为了兼容 localemp 的旧协议，chara / content / reqid 也可以直接放在 JSON 顶层。

成功返回 202：
{
  "task_id": "9f2c...",
  "status": "queued",
  "queue_position": 1,
  "created_at": "2026-12-09T06:00:00Z",
  "status_url": "/api/tasks/9f2c...",
  "result_url": "/api/tasks/9f2c.../result"
}

------------------------------------------------------------------------------
查询任务状态
------------------------------------------------------------------------------
GET /api/tasks/{task_id}

{
  "task_id": "...",
  "status": "queued|running|succeeded|failed",
  "queue_position": 2,                  // 仅 queued 时返回，1 表示下一个执行
  "created_at": "...", "started_at": "...", "ended_at": "...",
  "elapsed_seconds": 12.3,
  "reqid": "...", "chara": "ghf", "request": { ... 原始请求 ... },
  "result": {"download_url": "...", "bytes": 123456, "content_type": "audio/mpeg"},
  "error": {"code": "synthesis_failed", "message": "语音合成失败，请稍后重试。"}
}

------------------------------------------------------------------------------
下载结果 / 删除任务
------------------------------------------------------------------------------
GET    /api/tasks/{task_id}/result     成功时返回 200 + audio/mpeg，否则 409/410
DELETE /api/tasks/{task_id}             仅 succeeded/failed 可删，进行中返回 409

------------------------------------------------------------------------------
curl 示例
------------------------------------------------------------------------------
curl -X POST http://127.0.0.1:8999/api/tasks \
     -H "Content-Type: application/json" \
     -d "{\"params\":{\"chara\":\"ghf\",\"content\":[{\"emotion\":\"中立\",\"text\":\"你好。\"}]}}"

curl http://127.0.0.1:8999/api/tasks/<task_id>

curl -o out.mp3 http://127.0.0.1:8999/api/tasks/<task_id>/result

curl -X DELETE http://127.0.0.1:8999/api/tasks/<task_id>

------------------------------------------------------------------------------
启动
------------------------------------------------------------------------------
    python empapi.py                                # 默认 127.0.0.1:8999
    python empapi.py --host 0.0.0.0 --port 9000     # 对外提供服务，建议同时配 token
    python empapi.py --token 你的令牌               # 开启 Bearer 鉴权
    python empapi.py --dry-run                      # 调试用：不加载模型，返回假音频

也可以用环境变量配置：EMP_API_HOST / EMP_API_PORT / EMP_API_DATA_DIR /
EMP_API_TOKEN / EMP_API_MAX_QUEUE。

数据目录默认 <仓库根>/empapi_data：tasks.json 是任务索引（重启后恢复，
重启时未完成的任务标记为失败），results/ 下是结果 MP3。

注意：合成逻辑、错误码与提示语直接复用 localemp.py（import localemp），
因此本服务必须放在仓库根目录、和 localemp.py 同级；启动时会自动把仓库根和
GPT_SoVITS 加入 sys.path，并把工作目录切到仓库根（localemp 依赖相对路径）。
"""

import argparse
import hmac
import json
import os
import queue
import re
import signal
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# 基础常量
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VERSION = "1.0.0"

API_PREFIX = "/api/tasks"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8999
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "empapi_data")
DEFAULT_MAX_QUEUE = 100

MAX_BODY_BYTES = 8 * 1024 * 1024  # 单次请求体上限
DOWNLOAD_CHUNK = 64 * 1024
DRY_RUN_TASK_SECONDS = 0.5

# 对外错误码与提示语；与 localemp.py 保持同一套，便于客户端统一处理
ERROR_INVALID_REQUEST = ("invalid_request", "语音合成请求参数不正确。")
ERROR_CHARACTER_UNAVAILABLE = ("character_unavailable", "角色配置或参考音频不可用。")
ERROR_MODEL_LOAD_FAILED = ("model_load_failed", "语音模型加载失败，请稍后重试。")
ERROR_SYNTHESIS_FAILED = ("synthesis_failed", "语音合成失败，请稍后重试。")
ERROR_TASK_INTERRUPTED = ("task_interrupted", "服务重启，任务已中断。")
ERROR_RESULT_MISSING = ("result_missing", "任务结果文件不存在。")
ERROR_EMPTY_AUDIO = ("synthesis_failed", "没有生成有效音频。")

# 服务端自身（非合成）错误
ERROR_NOT_FOUND = ("not_found", "接口不存在。")
ERROR_TASK_NOT_FOUND = ("task_not_found", "任务不存在。")
ERROR_METHOD_NOT_ALLOWED = ("method_not_allowed", "请求方法不支持。")
ERROR_UNAUTHORIZED = ("unauthorized", "鉴权失败。")
ERROR_INVALID_JSON = ("invalid_json", "请求体不是合法的 JSON。")
ERROR_PAYLOAD_TOO_LARGE = ("payload_too_large", "请求体过大。")
ERROR_LENGTH_REQUIRED = ("length_required", "请求缺少 Content-Length。")
ERROR_QUEUE_FULL = ("queue_full", "任务队列已满，请稍后再试。")
ERROR_TASK_ACTIVE = ("task_active", "任务尚未结束，不能删除。")
ERROR_RESULT_BUSY = ("result_busy", "任务结果正在被下载，请稍后再试。")
ERROR_RESULT_DELETE_FAILED = ("result_delete_failed", "删除任务结果失败，请稍后重试。")
ERROR_INTERNAL = ("internal_error", "服务内部错误，请稍后重试。")

_CHARACTER_NAME_RE = re.compile(r"[^\\/:*?\"<>|\x00-\x1f]+")
_SPEAKABLE_RE = re.compile(r"[^\W_]", re.UNICODE)

# 日志统一前缀，方便在启动脚本重定向输出后过滤
__all__ = ["main"]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def utc_now_iso():
    """当前 UTC 时间，ISO-8601（秒级，带 Z）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(message):
    """带时间戳的服务日志；每条一行，便于重定向到文件。"""
    print(f"[{utc_now_iso()}] {message}", flush=True)


def _json_error(code, message):
    return {"error": {"code": code, "message": message}}


class APIError(Exception):
    """一次 HTTP 请求失败；直接映射成状态码 + 统一错误体。"""

    def __init__(self, status, code, message, headers=None):
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.public_message = message
        self.headers = headers or {}


class SynthesisFailure(Exception):
    """一次合成任务失败；code/message 是稳定对外文案，detail 只进日志。"""

    def __init__(self, code, message, detail=None):
        super().__init__(message)
        self.code = code
        self.public_message = message
        self.detail = detail


# ---------------------------------------------------------------------------
# 请求校验
# ---------------------------------------------------------------------------
def _normalize_request(body):
    """校验创建任务的请求体，返回 (规范化请求, chara, reqid)。

    规范化后的结构就是 localemp.process_data 需要的入参；任务模式强制
    stream=False（结果始终是整段 MP3）。
    """
    if not isinstance(body, dict):
        raise APIError(400, *ERROR_INVALID_REQUEST)

    params = body.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise APIError(400, *ERROR_INVALID_REQUEST)

    chara = params.get("chara", body.get("chara"))
    content = params.get("content", body.get("content"))
    reqid = body.get("reqid", params.get("reqid"))

    if reqid is not None and not isinstance(reqid, (str, int)):
        raise APIError(400, *ERROR_INVALID_REQUEST)
    reqid = None if reqid is None else str(reqid)[:200]

    if (
        not isinstance(chara, str)
        or not chara
        or chara in (".", "..")
        or not _CHARACTER_NAME_RE.fullmatch(chara)
    ):
        raise APIError(400, *ERROR_INVALID_REQUEST)
    if not isinstance(content, list) or not content:
        raise APIError(400, *ERROR_INVALID_REQUEST)

    speakable = False
    normalized = []
    for idx, item in enumerate(content):
        if not isinstance(item, dict):
            raise APIError(400, *ERROR_INVALID_REQUEST)
        emotion = item.get("emotion")
        text = item.get("text")
        if not isinstance(emotion, str) or not emotion.strip():
            raise APIError(400, *ERROR_INVALID_REQUEST)
        if not isinstance(text, str) or not text.strip():
            raise APIError(400, *ERROR_INVALID_REQUEST)
        if _SPEAKABLE_RE.search(text):
            speakable = True
        piece = {"emotion": emotion, "text": text}
        # speed 交给 localemp 做宽松解析（数字/字符串/非法值兜底），这里只透传
        if "speed" in item:
            piece["speed"] = item["speed"]
        normalized.append(piece)

    if not speakable:
        raise APIError(400, *ERROR_INVALID_REQUEST)

    # 角色资源缺失时直接拒绝，不占用队列
    meta_path = os.path.join("kh_models", chara, "meta.json")
    if not os.path.isfile(meta_path):
        raise APIError(400, *ERROR_CHARACTER_UNAVAILABLE)

    request = {
        "reqid": reqid,
        "params": {"chara": chara, "content": normalized, "stream": False},
    }
    return request, chara, reqid


# ---------------------------------------------------------------------------
# 合成引擎：真实模型跑 localemp.process_data；dry-run 走假数据
# ---------------------------------------------------------------------------
def _fake_mp3_bytes(frames=30):
    """调试模式用的占位 MP3：若干 MPEG-1 Layer3 帧（不依赖 ffmpeg）。"""
    header = b"\xff\xfb\x90\x64"  # 128kbps / 44.1kHz / mono
    frame = header + b"\x00" * (417 - len(header))
    return frame * frames


class SynthesisEngine:
    """包装 localemp 的合成函数，负责一次性加载与错误码统一。"""

    def __init__(self, dry_run=False):
        self.dry_run = bool(dry_run)
        self._process_data = None
        self._load_error = None
        self._ready = False

    def prepare(self):
        """预加载推理依赖；失败只记录，不阻断 HTTP 服务（任务会报 model_load_failed）。"""
        if self.dry_run:
            self._ready = True
            log("合成模式: dry-run（调试自检，不加载模型、不生成真实音频）")
            return
        log("正在加载合成引擎（首次启动需要初始化推理依赖，请稍候）...")
        started = time.perf_counter()
        try:
            import localemp  # noqa: F401  这里就是要复用它的 process_data
            self._process_data = localemp.process_data
            self._ready = True
            log(f"合成引擎已就绪（耗时 {time.perf_counter() - started:.1f} 秒）")
        except Exception as exc:  # 环境问题：缺依赖/模型目录不对等
            self._load_error = exc
            log(f"合成引擎加载失败: {exc}")
            traceback.print_exc()

    def status(self):
        if self.dry_run:
            return {"mode": "dry-run", "ready": True, "error": None}
        return {
            "mode": "model",
            "ready": self._ready,
            "error": None if self._load_error is None else "合成引擎加载失败，详见服务端日志",
        }

    def run(self, request):
        """执行一次合成，返回 MP3 字节；失败抛 SynthesisFailure。"""
        if self.dry_run:
            time.sleep(DRY_RUN_TASK_SECONDS)
            return _fake_mp3_bytes()

        if not self._ready:
            raise SynthesisFailure(*ERROR_MODEL_LOAD_FAILED)

        localemp = sys.modules["localemp"]
        try:
            # 任务模式没有流式回调；localemp 会走整段合成分支返回完整 MP3
            audio = self._process_data(request, on_chunk=None, default_stream=False)
        except localemp.SynthesisError as exc:
            raise SynthesisFailure(exc.code, exc.public_message, exc.detail) from exc
        except Exception as exc:
            raise SynthesisFailure(*ERROR_SYNTHESIS_FAILED, detail=repr(exc)) from exc

        if not audio:
            raise SynthesisFailure(*ERROR_EMPTY_AUDIO)
        return audio


# ---------------------------------------------------------------------------
# 任务队列
# ---------------------------------------------------------------------------
_ACTIVE_STATUSES = ("queued", "running")
_FINAL_STATUSES = ("succeeded", "failed")


class TaskManager:
    """单工作线程 FIFO 任务队列；任务状态与结果文件持久化。"""

    def __init__(self, data_dir, engine, max_queue=DEFAULT_MAX_QUEUE):
        self.data_dir = data_dir
        self.results_dir = os.path.join(data_dir, "results")
        self.index_path = os.path.join(data_dir, "tasks.json")
        self.max_queue = max(1, int(max_queue))
        self.engine = engine

        self._tasks = {}
        self._lock = threading.RLock()
        self._queue = queue.Queue()
        self._worker = threading.Thread(
            target=self._worker_loop, name="empapi-worker", daemon=True
        )
        self._started_at = time.time()

        os.makedirs(self.results_dir, exist_ok=True)
        self._cleanup_part_files()
        self._load_index()

    # ---- 生命周期 ---------------------------------------------------------
    def start(self):
        self._worker.start()

    def stop(self, timeout=10):
        """停止工作线程；正在执行的任务会等它结束（最多 timeout 秒）。"""
        self._queue.put(None)
        self._worker.join(timeout=timeout)
        with self._lock:
            self._save_index()
        if self._worker.is_alive():
            log("警告: 合成任务仍在执行，进程退出后该任务会保持 running 并在下次启动时标记中断")

    # ---- 对外操作 ---------------------------------------------------------
    def create(self, request, chara, reqid):
        with self._lock:
            active = sum(1 for t in self._tasks.values() if t["status"] in _ACTIVE_STATUSES)
            if active >= self.max_queue:
                raise APIError(
                    429, *ERROR_QUEUE_FULL, headers={"Retry-After": "30"}
                )

            task_id = uuid.uuid4().hex
            now = utc_now_iso()
            task = {
                "id": task_id,
                "status": "queued",
                "created_at": now,
                "created_ts": time.time(),
                "started_at": None,
                "ended_at": None,
                "chara": chara,
                "reqid": reqid,
                "request": request,
                "result": None,
                "error": None,
            }
            self._tasks[task_id] = task
            self._save_index()
            self._queue.put(task_id)
            log(f"任务已创建 {task_id}（角色 {chara}，当前排队 {self._count_queued_locked()} 个）")
            return self._public_view_locked(task_id)

    def status(self, task_id):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise APIError(404, *ERROR_TASK_NOT_FOUND)
            return self._public_view_locked(task_id)

    def result_path(self, task_id):
        """返回可下载的结果文件绝对路径；不满足条件时抛 APIError。"""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise APIError(404, *ERROR_TASK_NOT_FOUND)
            status = task["status"]
            if status in _ACTIVE_STATUSES:
                raise APIError(
                    HTTPStatus.CONFLICT,
                    "task_not_ready",
                    "任务尚未完成，请稍后重试。",
                    headers={"Retry-After": "5"},
                )
            if status == "failed":
                error = task.get("error") or {}
                raise APIError(
                    HTTPStatus.CONFLICT,
                    error.get("code", "task_failed"),
                    error.get("message", "任务已失败，没有可下载的结果。"),
                )
            result = task.get("result") or {}
            path = os.path.join(self.results_dir, result.get("file", task_id + ".mp3"))
            if not os.path.isfile(path):
                raise APIError(410, *ERROR_RESULT_MISSING)
            return path, task

    def delete(self, task_id):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise APIError(404, *ERROR_TASK_NOT_FOUND)
            if task["status"] not in _FINAL_STATUSES:
                raise APIError(
                    HTTPStatus.CONFLICT, "task_active", "任务尚未结束，不能删除。"
                )

            removed_file = False
            if task["status"] == "succeeded":
                path = os.path.join(
                    self.results_dir, (task.get("result") or {}).get("file", task_id + ".mp3")
                )
                if os.path.isfile(path):
                    try:
                        os.remove(path)
                        removed_file = True
                    except PermissionError as exc:
                        raise APIError(409, *ERROR_RESULT_BUSY) from exc
                    except OSError as exc:
                        raise APIError(500, *ERROR_RESULT_DELETE_FAILED) from exc

            del self._tasks[task_id]
            self._save_index()
            log(f"任务已删除 {task_id}（结果文件{'已删除' if removed_file else '无'}）")
            return {"task_id": task_id, "status": "deleted", "result_removed": removed_file}

    def health(self):
        with self._lock:
            counts = {status: 0 for status in ("queued", "running", "succeeded", "failed")}
            for task in self._tasks.values():
                counts[task["status"]] = counts.get(task["status"], 0) + 1
            return {
                "status": "ok",
                "version": VERSION,
                "uptime_seconds": round(time.time() - self._started_at, 1),
                "engine": self.engine.status(),
                "queue": {
                    "pending": counts["queued"],
                    "running": counts["running"],
                    "max": self.max_queue,
                    "worker_alive": self._worker.is_alive(),
                },
                "tasks": counts,
            }

    def counts(self):
        with self._lock:
            counts = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}
            for task in self._tasks.values():
                counts[task["status"]] = counts.get(task["status"], 0) + 1
            return counts

    # ---- 视图 -------------------------------------------------------------
    def _public_view_locked(self, task_id):
        task = self._tasks[task_id]
        status = task["status"]
        started_ts = task.get("created_ts", time.time())
        if task.get("started_at"):
            # elapsed 以 started_at 为准更直观；没有开始时间就按创建时间算
            started_ts = _iso_to_ts(task["started_at"]) or started_ts
        end_ts = _iso_to_ts(task["ended_at"]) if task.get("ended_at") else None
        elapsed = max(0.0, (end_ts or time.time()) - started_ts)

        view = {
            "task_id": task_id,
            "status": status,
            "created_at": task.get("created_at"),
            "started_at": task.get("started_at"),
            "ended_at": task.get("ended_at"),
            "elapsed_seconds": round(elapsed, 2),
            "reqid": task.get("reqid"),
            "chara": task.get("chara"),
            "request": task.get("request"),
        }
        if status == "queued":
            # 串行队列里，前面“排队中 + 正在执行”的任务都算在前面
            key = (task.get("created_ts", 0.0), task_id)
            position = 1 + sum(
                1
                for other in self._tasks.values()
                if other["status"] in _ACTIVE_STATUSES
                and (other.get("created_ts", 0.0), other["id"]) < key
            )
            view["queue_position"] = position

        result = task.get("result") or None
        if result and status == "succeeded":
            view["result"] = {
                "download_url": f"{API_PREFIX}/{task_id}/result",
                "bytes": result.get("bytes", 0),
                "content_type": result.get("content_type", "audio/mpeg"),
            }
        else:
            view["result"] = None

        view["error"] = task.get("error") or None
        return view

    # ---- 工作线程 ---------------------------------------------------------
    def _worker_loop(self):
        self.engine.prepare()
        log("任务工作线程已启动（串行执行队列）")
        while True:
            task_id = self._queue.get()
            if task_id is None:
                self._queue.task_done()
                break
            try:
                self._run_task(task_id)
            except Exception:
                # 兜底：不能让工作线程死掉，否则后续任务永远排队
                log(f"任务 {task_id} 处理时发生未预期错误")
                traceback.print_exc()
            finally:
                self._queue.task_done()

    def _run_task(self, task_id):
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or task["status"] != "queued":
                return
            task["status"] = "running"
            task["started_at"] = utc_now_iso()
            request = task["request"]
            chara = task["chara"]
            self._save_index()

        started = time.perf_counter()
        log(f"开始执行任务 {task_id}（角色 {chara}）")
        try:
            audio = self.engine.run(request)
        except SynthesisFailure as exc:
            self._fail_task(task_id, exc, started)
        except Exception as exc:  # 引擎外的意外异常
            failure = SynthesisFailure(*ERROR_SYNTHESIS_FAILED, detail=repr(exc))
            failure.__cause__ = exc
            self._fail_task(task_id, failure, started)
        else:
            self._complete_task(task_id, audio, started)

    def _complete_task(self, task_id, audio, started):
        path = os.path.join(self.results_dir, f"{task_id}.mp3")
        try:
            tmp_path = path + ".part"
            with open(tmp_path, "wb") as f:
                f.write(audio)
            os.replace(tmp_path, path)
        except Exception as exc:
            failure = SynthesisFailure(*ERROR_SYNTHESIS_FAILED, detail=f"写入结果文件失败: {exc}")
            failure.__cause__ = exc
            self._fail_task(task_id, failure, started)
            return

        elapsed = time.perf_counter() - started
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task["status"] = "succeeded"
            task["ended_at"] = utc_now_iso()
            task["result"] = {
                "file": f"{task_id}.mp3",
                "bytes": len(audio),
                "content_type": "audio/mpeg",
            }
            self._save_index()
        log(f"任务完成 {task_id}：{len(audio)} 字节，耗时 {elapsed:.1f} 秒")

    def _fail_task(self, task_id, failure, started):
        elapsed = time.perf_counter() - started
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task["status"] = "failed"
            task["ended_at"] = utc_now_iso()
            task["error"] = {"code": failure.code, "message": failure.public_message}
            task["result"] = None
            self._save_index()

        log(
            f"任务失败 {task_id}：code={failure.code}，提示={failure.public_message}，"
            f"耗时 {elapsed:.1f} 秒"
        )
        if failure.detail:
            log(f"任务失败详情 {task_id}: {failure.detail}")
        cause = failure.__cause__
        if cause is not None:
            traceback.print_exception(type(cause), cause, cause.__traceback__)

    # ---- 持久化 -----------------------------------------------------------
    def _save_index(self):
        """原子写索引；调用方需先持有 self._lock（RLock，可重入）。"""
        data = {"version": 1, "tasks": list(self._tasks.values())}
        tmp_path = self.index_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.index_path)
        except Exception as exc:
            log(f"保存任务索引失败: {exc}")

    def _load_index(self):
        if not os.path.isfile(self.index_path):
            return
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            raw = data.get("tasks", []) if isinstance(data, dict) else data
        except Exception as exc:
            log(f"任务索引损坏，已忽略并备份: {exc}")
            try:
                os.replace(self.index_path, self.index_path + ".bak")
            except OSError:
                pass
            return

        restored = 0
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            task_id = item.get("id")
            if not isinstance(task_id, str) or not re.fullmatch(r"[0-9a-f]{32}", task_id):
                continue
            status = item.get("status")
            if status not in _ACTIVE_STATUSES + _FINAL_STATUSES:
                continue
            request = item.get("request")
            if not isinstance(request, dict):
                continue

            task = {
                "id": task_id,
                "status": status,
                "created_at": item.get("created_at") or utc_now_iso(),
                "created_ts": float(item.get("created_ts") or time.time()),
                "started_at": item.get("started_at"),
                "ended_at": item.get("ended_at"),
                "chara": item.get("chara"),
                "reqid": item.get("reqid"),
                "request": request,
                "result": item.get("result") if isinstance(item.get("result"), dict) else None,
                "error": item.get("error") if isinstance(item.get("error"), dict) else None,
            }

            # 重启时还在排队/执行的任务，实际已经中断，如实标记失败
            if task["status"] in _ACTIVE_STATUSES:
                task["status"] = "failed"
                task["ended_at"] = task["ended_at"] or utc_now_iso()
                task["error"] = dict(zip(("code", "message"), ERROR_TASK_INTERRUPTED))
                task["result"] = None
            elif task["status"] == "succeeded":
                path = os.path.join(self.results_dir, task_id + ".mp3")
                if not os.path.isfile(path):
                    task["status"] = "failed"
                    task["ended_at"] = task["ended_at"] or utc_now_iso()
                    task["error"] = dict(zip(("code", "message"), ERROR_RESULT_MISSING))
                    task["result"] = None

            self._tasks[task_id] = task
            restored += 1

        if restored:
            log(f"已从 {self.index_path} 恢复 {restored} 条任务记录")
            self._save_index()

    def _cleanup_part_files(self):
        """启动时清掉上次写入中断留下的 .part 临时文件。"""
        try:
            for name in os.listdir(self.results_dir):
                if name.endswith(".part"):
                    try:
                        os.remove(os.path.join(self.results_dir, name))
                    except OSError:
                        pass
        except OSError:
            pass

    def _count_queued_locked(self):
        return sum(1 for t in self._tasks.values() if t["status"] == "queued")


def _iso_to_ts(value):
    """把本服务写出的 ISO 时间转回 epoch 秒；解析失败返回 None。"""
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        ).timestamp()
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# HTTP 服务
# ---------------------------------------------------------------------------
class AppContext:
    def __init__(self, manager, token=""):
        self.manager = manager
        self.token = token or ""
        self.started_at = time.time()


class EmpHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, app):
        super().__init__(server_address, handler_class)
        self.app = app

    def handle_error(self, request, client_address):
        """客户端中途断开（轮询/取消下载）是正常情况，不打印整段堆栈。"""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class EmpAPIRequestHandler(BaseHTTPRequestHandler):
    server_version = f"empapi/{VERSION}"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def version_string(self):
        # 不暴露 Python 版本，也不留 Server 头里的多余空格
        return self.server_version

    # ---- 入口 -------------------------------------------------------------
    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def do_DELETE(self):
        self._dispatch("DELETE")

    def do_PUT(self):
        self._method_not_allowed("PUT")

    def do_PATCH(self):
        self._method_not_allowed("PATCH")

    def do_HEAD(self):
        # 未实现 HEAD；给出 405 但不写响应体（HEAD 只允许头部）
        self.close_connection = True
        self._status = 405
        self.send_response(405)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", "0")
        self.send_header("Allow", "GET, POST, DELETE")
        self.end_headers()
        self._headers_sent = True

    def _method_not_allowed(self, method):
        self.close_connection = True
        self._status = 405
        self._send_json(
            405, _json_error(*ERROR_METHOD_NOT_ALLOWED), headers={"Allow": "GET, POST, DELETE"}
        )

    def _dispatch(self, method):
        started = time.perf_counter()
        self._status = 0
        self._headers_sent = False
        try:
            self._route(method)
        except APIError as exc:
            self._safe_error(exc.status, exc.code, exc.public_message, exc.headers)
            self._status = exc.status
            # POST 出错时请求体可能没读完，别在这个连接上继续复用
            if method in ("POST", "PUT", "PATCH"):
                self.close_connection = True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self._status = 499  # 客户端提前断开
        except Exception:
            log(f"处理请求时发生未预期错误: {method} {self.path}")
            traceback.print_exc()
            self._safe_error(500, *ERROR_INTERNAL)
            self._status = 500
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000
            log(
                f"[http] {self.client_address[0]} {method} {self.path} "
                f"-> {self._status or '-'} ({elapsed_ms:.0f}ms)"
            )

    # ---- 路由 -------------------------------------------------------------
    def _route(self, method):
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        segments = [seg for seg in path.split("/") if seg]

        if segments == ["healthz"]:
            if method != "GET":
                raise APIError(405, *ERROR_METHOD_NOT_ALLOWED, headers={"Allow": "GET"})
            self._send_json(200, self.server.app.manager.health())
            return

        if segments[:2] != ["api", "tasks"]:
            raise APIError(404, *ERROR_NOT_FOUND)

        self._require_auth()
        rest = segments[2:]

        if not rest:
            if method == "POST":
                self._handle_create()
                return
            if method == "GET":
                raise APIError(404, *ERROR_NOT_FOUND)
            raise APIError(405, *ERROR_METHOD_NOT_ALLOWED, headers={"Allow": "POST"})

        if len(rest) > 2:
            raise APIError(404, *ERROR_NOT_FOUND)

        task_id = rest[0]
        if not re.fullmatch(r"[0-9a-f]{32}", task_id):
            raise APIError(404, *ERROR_TASK_NOT_FOUND)

        if len(rest) == 1:
            if method == "GET":
                self._send_json(200, self.server.app.manager.status(task_id))
            elif method == "DELETE":
                self._send_json(200, self.server.app.manager.delete(task_id))
            else:
                raise APIError(405, *ERROR_METHOD_NOT_ALLOWED, headers={"Allow": "GET, DELETE"})
            return

        # len(rest) == 2，只支持 .../result
        if rest[1] != "result":
            raise APIError(404, *ERROR_NOT_FOUND)
        if method != "GET":
            raise APIError(405, *ERROR_METHOD_NOT_ALLOWED, headers={"Allow": "GET"})
        self._handle_download(task_id)

    def _handle_create(self):
        body = self._read_json_body()
        request, chara, reqid = _normalize_request(body)
        view = self.server.app.manager.create(request, chara, reqid)
        task_id = view["task_id"]
        payload = {
            "task_id": task_id,
            "status": view["status"],
            "queue_position": view.get("queue_position"),
            "created_at": view["created_at"],
            "status_url": f"{API_PREFIX}/{task_id}",
            "result_url": f"{API_PREFIX}/{task_id}/result",
        }
        self._send_json(202, payload)

    def _handle_download(self, task_id):
        path, task = self.server.app.manager.result_path(task_id)
        try:
            f = open(path, "rb")
        except OSError as exc:
            # 校验存在后文件被外部删掉/占用：按结果缺失返回，别发出半截响应
            raise APIError(410, *ERROR_RESULT_MISSING) from exc

        with f:
            size = os.fstat(f.fileno()).st_size
            filename = f"{(task.get('chara') or 'audio')}_{task_id[:8]}.mp3"
            filename = re.sub(r'[\\/:*?"<>|\r\n]', "_", filename)

            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Task-Id", task_id)
            self.end_headers()
            self._headers_sent = True
            self._status = 200

            while True:
                chunk = f.read(DOWNLOAD_CHUNK)
                if not chunk:
                    break
                self.wfile.write(chunk)

    # ---- 鉴权与请求体 -----------------------------------------------------
    def _require_auth(self):
        token = self.server.app.token
        if not token:
            return
        header = self.headers.get("Authorization", "") or ""
        supplied = ""
        if header.lower().startswith("bearer "):
            supplied = header[7:].strip()
        if not supplied:
            supplied = (self.headers.get("X-API-Token") or "").strip()
        try:
            allowed = hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8"))
        except (UnicodeEncodeError, TypeError):
            allowed = False
        if not allowed:
            raise APIError(401, *ERROR_UNAUTHORIZED, headers={"WWW-Authenticate": "Bearer"})

    def _read_json_body(self):
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise APIError(411, *ERROR_LENGTH_REQUIRED)
        try:
            length = int(raw_length)
        except (TypeError, ValueError):
            raise APIError(400, *ERROR_INVALID_REQUEST)
        if length <= 0:
            raise APIError(400, *ERROR_INVALID_REQUEST)
        if length > MAX_BODY_BYTES:
            raise APIError(413, *ERROR_PAYLOAD_TOO_LARGE)

        raw = self.rfile.read(length)
        if len(raw) != length:
            raise APIError(400, *ERROR_INVALID_REQUEST)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise APIError(400, *ERROR_INVALID_JSON)
        return body

    # ---- 响应 -------------------------------------------------------------
    def _send_json(self, status, payload, headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(body)
        self._headers_sent = True
        self._status = status

    def _safe_error(self, status, code, message, headers=None):
        """在响应尚未发出时补一个统一错误体；已发出（如下载中断）则忽略。"""
        if self._headers_sent:
            return
        try:
            self._send_json(status, _json_error(code, message), headers=headers)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def log_message(self, fmt, *args):
        # 访问日志由 _dispatch 统一输出，屏蔽 BaseHTTPRequestHandler 的默认格式
        pass


# ---------------------------------------------------------------------------
# 启动入口
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="empapi.py — 单文件 HTTP 任务式语音合成服务（复用 localemp 合成逻辑）",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("EMP_API_HOST", DEFAULT_HOST),
        help=f"监听地址，默认 {DEFAULT_HOST}（只建议本机访问）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("EMP_API_PORT", DEFAULT_PORT)),
        help=f"监听端口，默认 {DEFAULT_PORT}",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("EMP_API_DATA_DIR", DEFAULT_DATA_DIR),
        help=f"任务索引与结果目录，默认 {DEFAULT_DATA_DIR}",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("EMP_API_TOKEN", ""),
        help="可选 Bearer 鉴权令牌；为空则关闭鉴权",
    )
    parser.add_argument(
        "--max-queue",
        type=int,
        default=int(os.environ.get("EMP_API_MAX_QUEUE", DEFAULT_MAX_QUEUE)),
        help=f"排队上限（含执行中的任务），默认 {DEFAULT_MAX_QUEUE}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="调试自检模式：不加载模型，返回占位音频，用于验证接口与队列",
    )
    parser.add_argument("--version", action="version", version=f"empapi {VERSION}")
    return parser.parse_args(argv)


def _install_signal_handlers(httpd):
    """Ctrl+C / SIGTERM 时优雅停止；在独立线程里调 shutdown，避免自锁。"""

    def _handler(signum, frame):
        log(f"收到信号 {signum}，正在停止服务...")
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handler)
            except (OSError, ValueError):
                pass


def main(argv=None):
    args = parse_args(argv)

    # localemp / inference_webui 依赖仓库相对路径，必须先切到仓库根目录
    if os.path.abspath(os.getcwd()) != BASE_DIR:
        os.chdir(BASE_DIR)
    for path in (BASE_DIR, os.path.join(BASE_DIR, "GPT_SoVITS")):
        if path not in sys.path:
            sys.path.insert(0, path)

    data_dir = os.path.abspath(args.data_dir)
    try:
        os.makedirs(os.path.join(data_dir, "results"), exist_ok=True)
    except OSError as exc:
        print(f"[empapi] 无法创建数据目录 {data_dir}: {exc}", flush=True)
        return 2

    # numba（librosa 的依赖）默认把编译缓存写进 site-packages 下的 __pycache__。
    # 当那个目录不可写（只读安装、受限运行环境）时，临时文件创建会反复重试，
    # 让首次加载看起来像卡死。这里统一指到可写的数据目录，加速首次启动。
    numba_cache_dir = os.path.join(data_dir, "numba_cache")
    try:
        os.makedirs(numba_cache_dir, exist_ok=True)
        os.environ.setdefault("NUMBA_CACHE_DIR", numba_cache_dir)
    except OSError:
        pass

    engine = SynthesisEngine(dry_run=args.dry_run)
    manager = TaskManager(data_dir, engine, max_queue=args.max_queue)
    app = AppContext(manager, token=args.token)

    try:
        httpd = EmpHTTPServer((args.host, args.port), EmpAPIRequestHandler, app)
    except OSError as exc:
        print(f"[empapi] 无法监听 {args.host}:{args.port} - {exc}", flush=True)
        return 3

    manager.start()
    _install_signal_handlers(httpd)

    log(f"empapi {VERSION} 已启动")
    log(f"监听地址: http://{args.host}:{args.port}")
    log(f"数据目录: {data_dir}")
    log(f"队列上限: {manager.max_queue}（工作线程 1 个，任务串行执行）")
    log(f"鉴权: {'已开启（Bearer Token）' if app.token else '未开启（建议只监听 127.0.0.1）'}")
    log(f"合成模式: {'dry-run（调试自检）' if args.dry_run else '真实模型'}")
    log("接口: POST /api/tasks, GET /api/tasks/{id}, GET /api/tasks/{id}/result, "
        "DELETE /api/tasks/{id}, GET /healthz")

    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        log("收到 Ctrl+C，正在停止服务...")
    finally:
        httpd.server_close()
        manager.stop()
        log("服务已停止")
    return 0


if __name__ == "__main__":
    sys.exit(main())
