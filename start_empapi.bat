@echo off
setlocal
chcp 65001 >nul
set "SCRIPT_DIR=%~dp0"
set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
cd /d "%SCRIPT_DIR%"

rem ===========================================================================
rem 启动 empapi.py（HTTP 任务式语音合成服务）
rem
rem   start_empapi.bat                       默认 127.0.0.1:8999
rem   start_empapi.bat --port 9000           改端口
rem   start_empapi.bat --host 0.0.0.0        对外监听（建议同时加 --token）
rem   start_empapi.bat --token 你的令牌      开启 Bearer 鉴权
rem   start_empapi.bat --dry-run             调试自检（不加载模型）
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

rem 把解释器所在环境的目录加入 PATH：conda 环境的 ffmpeg 等外部命令在
rem Library\bin 下，直接调用 python.exe 而不激活环境时会找不到。
for %%I in ("%PY%") do set "PY_DIR=%%~dpI"
if defined PY_DIR if exist "%PY_DIR%" set "PATH=%PY_DIR%;%PY_DIR%Library\bin;%PY_DIR%Scripts;%PY_DIR%..\Library\bin;%PATH%"
if defined CONDA_PREFIX set "PATH=%CONDA_PREFIX%\Library\bin;%PATH%"

rem 推理依赖和输出统一使用 UTF-8，避免中文日志乱码
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PYTHONPATH=%SCRIPT_DIR%;%SCRIPT_DIR%\GPT_SoVITS;%PYTHONPATH%"

echo [empapi] 使用解释器: %PY%
echo [empapi] 工作目录  : %SCRIPT_DIR%
"%PY%" "%SCRIPT_DIR%\empapi.py" %*
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo [empapi] 服务已退出，退出码 %CODE%
if not defined EMP_NO_PAUSE pause
exit /b %CODE%

:no_python
echo [empapi] 未找到可用的 Python 解释器。
echo          请先安装 Python 3.10+，或设置 EMP_PYTHON 指向解释器，例如：
echo            set EMP_PYTHON=C:\Users\Administrator\.conda\envs\GPTSoVits\python.exe
if not defined EMP_NO_PAUSE pause
exit /b 1

:bad_python
echo [empapi] Python 解释器不可用或版本过低（需要 3.10+）: %PY%
if not defined EMP_NO_PAUSE pause
exit /b 1
