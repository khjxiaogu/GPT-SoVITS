#!/usr/bin/env bash
# =============================================================================
# 启动 empapi.py（HTTP 任务式语音合成服务）
#
#   bash start_empapi.sh                    默认 127.0.0.1:8999
#   bash start_empapi.sh --port 9000        改端口
#   bash start_empapi.sh --host 0.0.0.0     对外监听（建议同时加 --token）
#   bash start_empapi.sh --token 你的令牌   开启 Bearer 鉴权
#   bash start_empapi.sh --dry-run          调试自检（不加载模型）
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
    echo "[empapi] 未找到可用的 Python 解释器。"
    echo "         请安装 Python 3.10+，或用 EMP_PYTHON 指定解释器，例如："
    echo "           EMP_PYTHON=$HOME/miniconda3/envs/GPTSoVits/bin/python bash start_empapi.sh"
    exit 1
fi

if ! "$PY" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "[empapi] Python 解释器不可用或版本过低（需要 3.10+）: $PY"
    exit 1
fi

# 解释器所在环境加入 PATH：conda 环境的 ffmpeg 等外部命令在 Library/bin 下，
# 只调用环境里的 python、不激活环境时也能找到。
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

echo "[empapi] 使用解释器: $PY"
echo "[empapi] 工作目录  : $SCRIPT_DIR"
exec "$PY" "$SCRIPT_DIR/empapi.py" "$@"
