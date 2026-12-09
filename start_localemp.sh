#!/usr/bin/env bash
# =============================================================================
# 启动 localemp.py（WebSocket 语音合成服务）
#
# 本脚本会先把 GPT_SoVITS 加入 PYTHONPATH，并在仓库根目录启动 localemp.py；
# 这样 inference_webui / mediaout / asr_utils / meta_params 才能被导入。
#
# 可选环境变量：
#   EMP_PYTHON   指定 Python 解释器，优先于自动探测
#
# 解释器查找顺序：runtime -> .venv -> venv -> 已激活的 conda 环境
#                  -> GPTSoVits conda 环境 -> PATH 里的 python3/python
# =============================================================================
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

find_python() {
    for cand in "$@"; do
        [ -n "$cand" ] || continue
        [ -x "$cand" ] || continue
        if "$cand" -c 'import sys' >/dev/null 2>&1; then
            printf '%s' "$cand"
            return 0
        fi
    done
    return 1
}

PY="${EMP_PYTHON:-}"
if [ -z "$PY" ] && [ -n "${CONDA_PREFIX:-}" ]; then
    PY="$(find_python "$CONDA_PREFIX/bin/python")" || PY=""
fi
if [ -z "$PY" ]; then
    PY="$(find_python \
        "$SCRIPT_DIR/runtime/bin/python3" \
        "$SCRIPT_DIR/runtime/bin/python" \
        "$SCRIPT_DIR/runtime/python" \
        "$SCRIPT_DIR/.venv/bin/python" \
        "$SCRIPT_DIR/venv/bin/python" \
        "$HOME/.conda/envs/GPTSoVits/bin/python" \
        "$HOME/miniconda3/envs/GPTSoVits/bin/python" \
        "$HOME/anaconda3/envs/GPTSoVits/bin/python" \
        "/opt/conda/envs/GPTSoVits/bin/python")" || PY=""
fi

if [ -z "$PY" ]; then
    for cand in python3 python; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys' >/dev/null 2>&1; then
            PY="$cand"
            break
        fi
    done
fi

if [ -z "$PY" ]; then
    echo "[localemp] 未找到可用的 Python 解释器。"
    echo "           请安装 Python 3.10+，或用 EMP_PYTHON 指定解释器，例如："
    echo "             EMP_PYTHON=$HOME/miniconda3/envs/GPTSoVits/bin/python bash start_localemp.sh"
    exit 1
fi

if ! "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "[localemp] Python 解释器不可用或版本过低（需要 3.10+）: $PY"
    exit 1
fi

case "$PY" in
    */*)
        PY_DIR="$(cd "$(dirname "$PY")" && pwd)"
        PATH="$PY_DIR:$PY_DIR/Library/bin:$PY_DIR/../Library/bin:$PATH"
        export PATH
        ;;
esac
if [ -n "${CONDA_PREFIX:-}" ] && [ -d "$CONDA_PREFIX/Library/bin" ]; then
    PATH="$CONDA_PREFIX/Library/bin:$PATH"
    export PATH
fi

# 推理依赖和输出统一用 UTF-8；日志实时输出，方便重定向到文件
PYTHONUTF8=1
PYTHONUNBUFFERED=1
export PYTHONUTF8 PYTHONUNBUFFERED

# numba（librosa 依赖）默认把缓存写进 site-packages 的 __pycache__；当它是只读的
# （受限运行环境/系统级安装）时，临时文件创建会反复重试导致启动极慢。
# 统一指到仓库内可写的 TEMP 下，首次启动更稳。
if [ -z "${NUMBA_CACHE_DIR:-}" ]; then
    NUMBA_CACHE_DIR="$SCRIPT_DIR/TEMP/numba_cache"
    export NUMBA_CACHE_DIR
fi

PYTHONPATH="$SCRIPT_DIR:$SCRIPT_DIR/GPT_SoVITS${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

if [ ! -f "$SCRIPT_DIR/empconfig.json" ]; then
    echo "[localemp] 警告: 未找到 empconfig.json，缺少 WebSocket 连接配置，服务会启动失败。"
    echo "           示例内容: [{\"url\": \"ws://127.0.0.1:8998\", \"token\": \"你的令牌\"}]"
fi

echo "[localemp] 使用解释器: $PY"
echo "[localemp] 工作目录  : $SCRIPT_DIR"
exec "$PY" "$SCRIPT_DIR/localemp.py" "$@"
