@echo off
setlocal
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

rem ===========================================================================
rem 启动 localemp.py（WebSocket 语音合成服务）
rem
rem 本脚本会先把 GPT_SoVITS 加入 PYTHONPATH，在仓库根目录启动 localemp.py；
rem 这样 inference_webui / mediaout / asr_utils / meta_params 才能被导入。
rem
rem 可选环境变量：
rem   EMP_PYTHON      指定 Python 解释器，优先于自动探测
rem   EMP_NO_PAUSE=1  退出前不等待按键（便于自动化调用）
rem
rem 解释器查找顺序：runtime -> .venv -> venv -> 已激活的 conda 环境
rem                  -> GPTSoVits conda 环境 -> PATH 里的 python
rem ===========================================================================

set "PY="
if defined EMP_PYTHON set "PY=%EMP_PYTHON%"
if not defined PY if exist "%SCRIPT_DIR%\runtime\python.exe" set "PY=%SCRIPT_DIR%\runtime\python.exe"
if not defined PY if exist "%SCRIPT_DIR%\.venv\Scripts\python.exe" set "PY=%SCRIPT_DIR%\.venv\Scripts\python.exe"
if not defined PY if exist "%SCRIPT_DIR%\venv\Scripts\python.exe" set "PY=%SCRIPT_DIR%\venv\Scripts\python.exe"
if not defined PY if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "PY=%CONDA_PREFIX%\python.exe"
if not defined PY if exist "%USERPROFILE%\.conda\envs\GPTSoVits\python.exe" set "PY=%USERPROFILE%\.conda\envs\GPTSoVits\python.exe"
if not defined PY if exist "%USERPROFILE%\miniconda3\envs\GPTSoVits\python.exe" set "PY=%USERPROFILE%\miniconda3\envs\GPTSoVits\python.exe"
if not defined PY if exist "%ProgramData%\miniconda3\envs\GPTSoVits\python.exe" set "PY=%ProgramData%\miniconda3\envs\GPTSoVits\python.exe"
if not defined PY goto :find_in_path
goto :check_python

:find_in_path
for /f "delims=" %%P in ('where python 2^>nul') do (
    "%%P" -c "import sys" >nul 2>nul && set "PY=%%P" && goto :check_python
)
goto :no_python

:check_python
"%PY%" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
if errorlevel 1 goto :bad_python

for %%I in ("%PY%") do set "PY_DIR=%%~dpI"
if defined PY_DIR if exist "%PY_DIR%" set "PATH=%PY_DIR%;%PY_DIR%Library\bin;%PY_DIR%Scripts;%PY_DIR%..\Library\bin;%PATH%"
if defined CONDA_PREFIX set "PATH=%CONDA_PREFIX%\Library\bin;%PATH%"

set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONPATH=%SCRIPT_DIR%;%SCRIPT_DIR%\GPT_SoVITS;%PYTHONPATH%"

rem numba（librosa 依赖）默认把缓存写进 site-packages 的 __pycache__；当该目录
rem 只读（受限运行环境/系统级安装）时，临时文件创建会反复重试导致启动极慢。
rem 统一指到仓库内可写的 TEMP 下，首次启动更稳。
if not defined NUMBA_CACHE_DIR set "NUMBA_CACHE_DIR=%SCRIPT_DIR%\TEMP\numba_cache"

if not exist "%SCRIPT_DIR%\empconfig.json" (
    echo [localemp] 警告: 未找到 empconfig.json，缺少 WebSocket 连接配置，服务会启动失败。
    echo             示例内容: [{"url": "ws://127.0.0.1:8998", "token": "你的令牌"}]
)

echo [localemp] 使用解释器: %PY%
echo [localemp] 工作目录  : %SCRIPT_DIR%
"%PY%" "%SCRIPT_DIR%\localemp.py" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [localemp] 服务已退出，退出码 %CODE%
if not defined EMP_NO_PAUSE pause
exit /b %CODE%

:no_python
echo [localemp] 未找到可用的 Python 解释器。
echo           请先安装 Python 3.10+，或设置 EMP_PYTHON 指向解释器，例如：
echo             set EMP_PYTHON=C:\Users\Administrator\.conda\envs\GPTSoVits\python.exe
if not defined EMP_NO_PAUSE pause
exit /b 1

:bad_python
echo [localemp] Python 解释器不可用或版本过低（需要 3.10+）: %PY%
if not defined EMP_NO_PAUSE pause
exit /b 1
