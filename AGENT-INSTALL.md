# GPT-SoVITS 安装 Runbook（面向 agent）

目标：在**任意** OS / 硬件上把 `GPT-SoVITS` 装到可 `python webui.py` 运行。按顺序执行，每步失败先查第 5 节。不要改仓库源码，环境差异用 shim/依赖替换消化。

---

## 0. 约束

- 支持 Python 3.10–3.12（推荐 3.10；3.12 有轮子缺口，见 3.5）。
- 仓库要求 `numpy<2`、`pydantic<=2.10.6`、`transformers<=4.50`、`torchmetrics<=1.5`，这些已被 `requirements.txt` 钉住，别自行放宽。
- **torch 必须在 requirements 之后装**：`funasr`/`peft` 依赖 `torch>=1.13`，pip 解析会顺手把已装的 CUDA torch 换成 PyPI 上的 CPU 新版（白下大体积包，且失去 CUDA）。

---

## 1. 探测

```bash
uname -a; python3 -V; git --version; ffmpeg -version | head -1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv   # NVIDIA
rocm-smi --showproductname 2>/dev/null                                 # AMD
sysctl -n machdep.cpu.brand_string                                     # macOS
```

Windows 用 `$PSVersionTable`、`py -0p`、`nvidia-smi`。结论只需三件事：OS、GPU 厂商/算力、可用 Python。

---

## 2. 环境选型矩阵

| 环境 | Python | torch / torchaudio | index-url |
| --- | --- | --- | --- |
| NVIDIA 驱动 ≥ 550，算力 ≥ 7.5 | 3.10/3.11 | 2.5.1 | `.../whl/cu124` |
| NVIDIA 较新（cu126 驱动） | 3.11 | 2.6.0 | `.../whl/cu126` |
| NVIDIA 最新（cu128 驱动） | 3.11 | 2.7.0 | `.../whl/cu128` |
| NVIDIA 老卡/老驱动（算力 ≤ 7.0） | 3.9 | 2.0.1 | `.../whl/cu118` |
| AMD Linux | 3.10 | 2.5.1 | `.../whl/rocm6.2` |
| Apple Silicon | 3.10+ | 最新 CPU/MPS 版 | 默认 PyPI |
| 纯 CPU | 3.10 | 最新 | `.../whl/cpu` |

`index-url` 前缀均为 `https://download.pytorch.org`。6GB 显存可推理，训练会爆显存。

---

## 3. 步骤

### 3.1 克隆

```bash
git clone --depth 1 https://github.com/khjxiaogu/GPT-SoVITS.git
```

- 只克隆这个 fork，不要拉官方 `RVC-Boss/GPT-SoVITS`。
- 若当前工作目录已有 `GPT-SoVITS/`（`webui.py`、`GPT_SoVITS/` 存在），**直接跳过克隆**，不要 `pull`、不要检查更新、不要 `git fetch`。

GitHub 不通时：走本机代理 `git -c http.proxy=http://127.0.0.1:PORT ...`；Windows 若报 `schannel: AcquireCredentialsHandle failed`，加 `-c http.sslBackend=openssl`。再不行用 Gitee/ghproxy 镜像。

### 3.2 Python 与 venv

```bash
# Linux: 发行版或 deadsnakes / pyenv；macOS: brew install python@3.10
python3.10 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -U pip setuptools wheel
pip install "setuptools<81"        # 保 pkg_resources（pyopenjtalk 等仍依赖）
```

无 root/无安装器时，用便携版 Python 3.10（如 python-build-standalone）解压后建立 venv；也可用 `uv` 安装独立 Python。

### 3.3 pip 镜像（中国大陆必做）

```bash
pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple
pip config set global.trusted-host mirrors.cloud.tencent.com
```

被测源优先级：腾讯 > 华为云 > 阿里云 > 清华。别盲目用清华（部分网络会 RST）。换源前先用小文件试下载（见第 6 节）。

### 3.4 依赖（先于 torch）

```bash
pip install -r requirements.txt
```

`requirements.txt` 需就地改造（或在环境里补偿），见 3.5。装完立刻固定 torch：

```bash
pip install --no-deps --force-reinstall torch==2.5.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu124
```

（版本按第 2 节替换；`--no-deps` 防止再次拉 PYPI 的 CPU 版依赖。）

### 3.5 轮子缺口处置

| 包 | 症状 | 处置（择一） |
| --- | --- | --- |
| `--no-binary=opencc`（requirements 第 1 行） | 强制源码编译 opencc，缺 cmake/C++17 失败 | 删掉该行用 `opencc` 预编译 wheel；或先装 `cmake` 且有 C++ 工具链 |
| `pyopenjtalk>=0.4.1` | 全平台只有 sdist，编译需 cmake+C++ | ①`pip install pyopenjtalk-prebuilt`（cp≤3.11 有轮子，import 名相同）②conda：`conda install -c conda-forge pyopenjtalk` ③真编译 |
| `jieba_fast` | 2019 年后无轮子，cp310+ 需 Cython+编译器 | 用转发到 `jieba` 的兼容 shim（import 名不变，API 兼容，速度略慢） |
| `onnxruntime-gpu` | macOS/ARM 无 GPU 轮子 | 仓库已按平台标记；ARM 用 `onnxruntime` |
| `numpy<2` + 新 numba | 解析冲突 | 让 pip 自行回溯，勿手动升 numpy |
| `torch` 被换成 CPU 版 | 装完 `torch.cuda.is_available()` 为 False | 回到 3.4 的 `--no-deps --force-reinstall` |

默认支持中文、英文、日语、粤语；韩语需额外前端依赖，**默认不装**，不影响启动。

### 3.6 资产（模型/词典）

源统一用 ModelScope 的 `XXXXRT/GPT-SoVITS-Pretrained`，按下面的路径取文件；大文件建议断点续传，下载后校验完整性（zip 可用 `python -m zipfile -t`）。

#### A. 全量（仓库自带脚本）

`install.ps1`（Windows）/ `install.sh`（Linux/macOS）可选择设备和模型源，下载 `pretrained_models.zip` 整包（约 4.6GB，含 v3/v4/bigvgan 等当前用不到的基座）。

#### B. 精简（推荐：只拉 v2ProPlus 推理必需的子集，约 1.7 GB）

| ModelScope 路径 | 落地路径 |
| --- | --- |
| `pretrained_models/chinese-hubert-base/{config.json,preprocessor_config.json,pytorch_model.bin}` | `GPT_SoVITS/pretrained_models/chinese-hubert-base/` |
| `pretrained_models/chinese-roberta-wwm-ext-large/{config.json,tokenizer.json,pytorch_model.bin}` | `GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large/` |
| `pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt` | `GPT_SoVITS/pretrained_models/sv/` |
| `pretrained_models/v2Pro/s2Gv2ProPlus.pth` | `GPT_SoVITS/pretrained_models/v2Pro/` |
| `pretrained_models/fast_langdetect/lid.176.ftz` | `GPT_SoVITS/pretrained_models/fast_langdetect/` |
| `G2PWModel.zip` | 解压到 `GPT_SoVITS/text/`（得到 `G2PWModel/`） |
| `open_jtalk_dic_utf_8-1.11.tar.gz` | 解压进 `site-packages/pyopenjtalk/`，与 `__init__.py` 同级 |
| `nltk_data.zip` | 任意目录，`NLTK_DATA` 指向**含 `corpora/` 的父目录**（注意拉平包内多出的一层） |

**路径易错点**：ModelScope 里叫 `pretrained_models/...`，但代码读的是 **`GPT_SoVITS/pretrained_models/...`**。少写一层 `GPT_SoVITS/` 会在 `sv.py` 加载 SV 时报 `FileNotFoundError`。

各版本还需要的基座不同：v2 要 `gsv-v2final-pretrained/*`；v3 要 `s2Gv3.pth`+`models--nvidia--bigvgan...`；v4 要 `gsv-v4-pretrained/*`（含 vocoder）。用整包时这些都自带。

#### C. 角色模型

`kh_models/<角色>/meta.json` 里的 `sovits` / `gpt` 是相对**仓库根**的路径，权重放在仓库根的 `SoVITS_weights_*/`、`GPT_weights_*/` 下。`kh_models/<角色>/【情绪】.mp3` 是参考音频。

### 3.7 两档安装：推理所需 / 完整安装

仓库 `requirements.txt` 默认是**完整安装**；只做 TTS 推理时可以裁掉约一半。

#### A. 推理所需（WebUI / `localemp` / `empapi` / `api_v2` 的 TTS 路径）

```
torch torchaudio                                   # 按第 2 节选 index-url
numpy<2 librosa soundfile
transformers peft pytorch-lightning torchmetrics
gradio psutil PyYAML tqdm ffmpeg-python
onnxruntime-gpu opencc pypinyin cn2an jieba split-lang fast_langdetect
x_transformers openai-whisper                      # feature_extractor 模块级 import
funasr                                             # asr_utils 字数校验（use_asr 默认 true）
pydub                                              # mediaout 用；需 ffmpeg 二进制
g2p_en wordsegment pyopenjtalk-prebuilt ToJyutping # 英 / 日 / 粤
# 服务化（localemp / empapi）再加：websockets requests
```

```bash
pip install "numpy<2" librosa soundfile transformers peft "pytorch-lightning>=2.4" \
  "torchmetrics<=1.5" "gradio<5" psutil PyYAML tqdm ffmpeg-python onnxruntime-gpu \
  opencc pypinyin cn2an jieba split-lang "fast_langdetect>=0.3.1" x_transformers \
  openai-whisper funasr==1.0.27 \
  pydub g2p_en wordsegment pyopenjtalk-prebuilt ToJyutping
```

训练、UVR5、旧 ASR 工具和 API 层依赖不必装：`modelscope`、`tensorboard`、`rotary_embedding_torch`/`opencv-python`、`faster-whisper`/`ctranslate2`/`av`、`fastapi`/`uvicorn`/`pydantic`。韩语前端依赖也可不装。

`jieba_fast` 无可用轮子，按 3.5 用兼容 shim；中文 v2 的 G2P 走 `text.chinese2 → g2pw`，因此 `onnxruntime-gpu` + `opencc` 必须保留。

#### B. 完整安装

完整安装直接用 `requirements.txt`（含训练、UVR5、旧 ASR 与 API 层依赖）。两种装法都不要忘记 3.4 的 torch 强制覆盖。

#### C. 启动前提（与装什么包无关的硬约束）

- `sv.py:6-8` 用 `os.getcwd()` 拼 `GPT_SoVITS/eres2net`（`kaldi` 实现 `GPT_SoVITS/eres2net/kaldi.py` 在此目录），所以进程 **cwd 必须是仓库根目录**；cwd 落在 `GPT_SoVITS/` 子目录时会报 `No module named 'ERes2NetV2'`。
- `localemp.py` 还要能 `import inference_webui`，因此需把 `GPT_SoVITS` 放进 `PYTHONPATH`：

```bash
cd GPT-SoVITS && PYTHONPATH=GPT_SoVITS python localemp.py          # Linux/macOS
cd GPT-SoVITS; $env:PYTHONPATH="GPT_SoVITS"; python localemp.py    # Windows
```

### 3.8 校验（只跑一次，别循环）

```bash
python -c "import torch,torchaudio,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available(),torchaudio.__version__)"
python -c "import transformers,gradio,onnxruntime,funasr;print('deps ok')"
python -c "import sys;sys.path.insert(0,'GPT_SoVITS');from text import cleaner;print(cleaner.clean_text('你好，世界','zh')[0][:6])"
```

启动：`python webui.py`（Windows 亦可 `go-webui.ps1`）。

用 `TTS_infer_pack.TTS` 直接调用时注意：`TTS_Config` 只接受 `{"custom": {"version": "v2ProPlus", "t2s_weights_path": ..., "vits_weights_path": ...}}` 这种结构，传扁平 dict 会静默回退到 v2 默认权重（日志里出现 `fall back to default ...` 就说明结构传错了）。

---

## 4. 服务接口选型（HTTP / WebSocket）

装完只代表具备推理能力，对外怎么暴露取决于**部署形态**：智能体、harness、脚本或其它应用与推理服务**同机**运行时，默认用 `empapi.py`；推理机**独立部署（专用推理机）**、业务方已有 WS 网关时，用 `localemp.py`。`api_v2.py` 默认不推荐，`api.py` 仅兼容存量，WebUI 仅人工调试。

| 路径 | 形态 | 默认端口 | 队列与并发 | 结果获取 | 失败/重试 | 典型场景 |
| --- | --- | --- | --- | --- | --- | --- |
| `webui.py` | Gradio 网页 | 9874 | 人工操作 | 页面播放/下载 | 无 | 试听、调参、造参考音频 |
| `api_v2.py` `/tts` | 同步 HTTP（GET/POST） | 9880 | 无内置队列；并发请求共用同一个 TTS 实例 | 响应体直接返回音频 | 整段重发 | **默认不推荐**；仅同步短请求兜底 |
| `empapi.py` `/api/tasks` | 异步任务 HTTP | 8999 | 单 worker FIFO；`--max-queue` 限流，满了 429 | `GET .../result` 下载 MP3 | 轮询/重取结果，幂等 | 同机 agent/harness/应用、长文本、批量、多客户端 |
| `localemp.py` | WebSocket 客户端 + HTTP 回传 | 无监听端口（主动连业务方） | 内置单队列串行 | 分片或整段 POST 回业务 | 自动重连；业务按 `reqid` 去重 | 专用推理机、业务方 WS 网关、实时回推 |
| `TTS_infer_pack.TTS` | 进程内 Python API | 无 | 调用方自行控制 | 直接拿音频数组 | 调用方自行实现 | 同进程嵌入、自定义调度 |
| `api.py` | 旧版同步 HTTP | 9880 | 无 | 响应体 | 不推荐 | 仅兼容存量调用方 |

`api.py` 与 `api_v2.py` 默认都占 9880，二选一；新业务不要再接 `api.py`。人工调试用 WebUI，不参与线上选型。

### 4.1 先按部署形态选

```text
智能体 / harness / 脚本 / 其它应用与推理服务同机运行？
├─ 是 → empapi.py（默认：本机 HTTP，无需业务方 WS 网关/回调）
└─ 否（专用推理机独立部署）
        ├─ 业务方已有 WS 网关、需要主动回推 → localemp.py
        └─ 只能走 HTTP 调用 → empapi.py（远程访问，加 --token）

必须“一次 HTTP 请求同步返回音频”且文本很短 → api_v2.py（默认不推荐，仅兜底）
同进程 Python、不想走网络 → TTS_infer_pack.TTS
```

### 4.2 选 WebSocket（localemp.py，适合专用推理机）

适合：

- 推理机专门做推理、业务方（客服、数字人、游戏播报、直播场控）在另一台机器或集群，且已有 WS 网关。
- 需要“合成完一段就推一段”：`stream: true` 时，合成完下一段就把上一段提响度、做段间补间并立即回传，最后一段合成完再发。
- 一次播报拆成多段 `content`，业务按 `reqid` 把多个音频包拼回同一次播报。
- 失败需要结构化错误包（同一数据接口、`type=json`、稳定 `code/message`），而不是靠 HTTP 状态码判断。

前提与代价：

- localemp 是**主动外连的客户端**：业务方要提供 `empconfig.json` 里的 WS 入口（`/aichat/kh$localModelDeploy`）和数据回传接口（`/aichat/kh$localModelDeployData`，`type=mp3|json`）；不需要给推理机开入站端口，适合 NAT/内网。
- 断线重连、业务侧重发都可能造成重复音频；**必须按 `reqid` 去重**，并把“已接收/已处理”状态放在业务侧。
- 进程内仍是串行合成；同一实例不要既跑 localemp 又跑 empapi（见 4.6）。
- 同机的智能体/harness 优先用 empapi，不要把 localemp 当作本机调用入口。

### 4.3 同步 HTTP（api_v2.py `/tts`，默认不推荐）

只在这些情况兜底：

- 调用方强制要求一次 HTTP 请求同步拿到音频，且文本很短。
- 临时脚本/联调，能接受没有队列、没有任务 ID、没有鉴权。
- `streaming_mode: 2/3` 可降低首包延迟，但不改变下面的风险。

代价：

- 没有内置队列和串行保护：FastAPI 能接并发，但多个请求共用同一个 TTS 实例，同时推理会抢显存、甚至互相踩权重；生产上必须自己加信号量/队列/限流。
- 长文本容易撞上网关固定超时；超时后只能整段重发，没有任务 ID 可查。
- 默认绑 `127.0.0.1`、无鉴权，不要直接暴露公网。

### 4.4 选异步任务 HTTP（empapi.py，默认推荐）

适合：

- 智能体、harness、脚本或其它应用与推理服务同机运行：本机 HTTP 调用，不需要业务方提供 WS 网关或回调地址。
- 文本长、段数多，或一次提交一批任务，调用方不想占着连接等。
- 多客户端共享一台推理机，需要**服务端统一排队**和排队上限（满了 429），避免把 GPU 压垮。
- 网关/负载均衡有固定超时：创建任务是毫秒级，合成在后台队列执行，轮询与下载都是短请求。
- 需要断线后继续：任务索引和结果落盘（`empapi_data/`），进程重启后已完成任务仍可下载，未完成任务标记 `task_interrupted`。
- 结果要能重复下载、删除释放磁盘；调用方希望拿到稳定的 `task_id` 做审计。
- 与 localemp 共用同一套合成逻辑、参数和错误码，除 localemp 已有的依赖外不需要额外 pip 包，切换成本低。

代价与注意：

- 只产出整段 MP3，不提供逐段流式；首段音频要等整段合成完。
- 重复 `POST /api/tasks` 会创建新任务（`reqid` 只回显、不去重），客户端要自己保存 `task_id`。
- 结果文件占磁盘，批量跑完记得 `DELETE`；默认只监听 `127.0.0.1`，对外要加 `--token`。

### 4.5 选进程内（TTS_infer_pack.TTS）

适合服务和推理同进程、想省掉网络开销，或需要自定义 batch/调度。模型加载、并发、显存、超时全部由调用方管理；配置结构注意 3.8（传扁平 dict 会静默回退 v2）。

### 4.6 组合与反模式

1. **不要让 localemp 和 empapi 跑在同一张卡上**：两个进程各加载一份 GPT/SoVITS，显存翻倍且互相抢算力。同机应用用 empapi，专用推理机用 localemp；要同时支持两种接入，选一个进程 + 前置网关做协议转换，或分卡部署。
2. **不要把 api_v2 当默认接口**：无队列、无任务 ID、并发不安全；只用于同步短请求兜底。
3. **不要用 empapi 做逐字流式**：它的设计目标是可下载、可重取的完整结果。
4. **不要把 WebSocket 当 exactly-once**：按 `reqid` 去重；empapi 的 `task_id` 轮询/下载天然幂等。
5. **不要直接把 9880/8999 暴露公网**：至少给 empapi 加 `--token`，并在反代上限流、限制 body 大小、设置超时。

### 4.7 启动入口速查

| 服务 | 启动 | 说明 |
| --- | --- | --- |
| WebUI | `python webui.py` / `go-webui.ps1` | 人工试听、调参 |
| api_v2 | `python api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml` | **默认不推荐**；仅同步短请求兜底，依赖 fastapi/uvicorn |
| empapi | `start_empapi.bat` / `bash start_empapi.sh` | 同机应用默认；默认 8999；`--dry-run` 可先自检 |
| localemp | `start_localemp.bat` / `bash start_localemp.sh` | 专用推理机；读 `empconfig.json`；脚本已处理 cwd/PYTHONPATH/ffmpeg PATH |
| 进程内 | `from TTS_infer_pack.TTS import TTS` | 配置结构见 3.8 |

`start_*.bat/sh` 已把 3.7-C 的 cwd/PYTHONPATH 约束和解释器环境的 `Library\bin` 处理掉；手工启动时仍要自己保证 `cd` 到仓库根、`PYTHONPATH=GPT_SoVITS`。

---

## 5. 故障 → 处置

| 现象 | 原因 | 处置 |
| --- | --- | --- |
| `No module named 'pkg_resources'` | setuptools ≥81 移除了它 | `pip install "setuptools<81"`；仍报错就先卸载残留版本再装 |
| `Resource 'cmudict' not found` | NLTK_DATA 未设或层级错 | 指向含 `corpora/` 的目录 |
| 日语 `ModuleNotFoundError: pyopenjtalk` | sdist 未装成功 | 换 `pyopenjtalk-prebuilt` |
| `ValueError: max() arg is an empty sequence`（wordsegment） | 未 `wordsegment.load()` | 仓库 `english.py` 已调用，standalone 测试需先 load |
| CUDA False 且 torch 版本带 `+cpu` | pip 依赖解析替换 | 3.4 强制重装 |
| `No module named 'ERes2NetV2'` / `'kaldi'` | `sv.py` 用 `os.getcwd()` 拼 `GPT_SoVITS/eres2net`，cwd 不在仓库根 | cwd 切到仓库根，并把 `GPT_SoVITS` 加入 `PYTHONPATH`（见 3.7-C） |
| `zlib.error: invalid literal/length code`（装 wheel 时） | 下载中断续传导致包内字节错位 | 重新下载该 wheel，校验通过后再装，不要复用损坏文件 |
| git/curl/Invoke-WebRequest 报 `SEC_E_NO_CREDENTIALS` | Windows 沙箱/Schannel 受限 | git 用 `-c http.sslBackend=openssl`；HTTP 下载改用 Python `urllib`（走 OpenSSL） |
| pip 报 `~xxx.dist-info` incomplete removal | 上次安装中断 | 删除该目录后重试 |
| `CUDA out of memory` | 显存不足 | 降 `batch_size`/切 `v2` 小模型/CPU |

---

## 6. 镜像

PyPI 镜像可选用腾讯云、华为云、阿里云，以实际可用为准；torch 轮子可用官方源或国内镜像。
HF：`hf-mirror.com`；模型：ModelScope；GitHub：本机代理或镜像站。

换源前先用小文件试下载，确认可用再批量安装。

---

## 7. 禁止事项

1. **禁止先装 torch 再跑 `pip install -r requirements.txt`**：会把 CUDA torch 换成 PyPI 的 CPU 版。
2. **禁止用 conda 与 pip 交叉覆盖同一个包**（尤其 torch、ffmpeg、cmake）：版本判定会错乱。
3. **禁止为"求新"抬高版本**：不要升 `numpy>=2`、`transformers>4.50`、`pydantic>2.10.6`、`torchmetrics>1.5`；这些上限是仓库代码的实际兼容边界。
4. **禁止改仓库源码来绕轮子缺口**：用兼容包、shim 或 `--no-deps`，保持工作区与上游一致。
5. **禁止在 `--index-url` 指向 torch 源时同时装第三方包**：torch 源不代理 PyPI，会 404 或装出怪版本。
6. **禁止断点续传后不校验就安装 wheel**：先 `python -m zipfile -t` 或比 sha256，坏包留到安装阶段才炸。
7. **禁止在 `GPT_SoVITS/` 子目录里启动 `localemp.py` / `api.py`**：`sv.py` 用 `os.getcwd()` 拼 eres2net 路径，会先报 `No module named 'ERes2NetV2'`；启动时 cwd 留在仓库根，`GPT_SoVITS` 放 `PYTHONPATH`。
8. **禁止把模型/词典塞进随机路径**：`nltk_data`、`open_jtalk_dic_utf_8-1.11`、`pretrained_models` 都有固定落位（见 3.6）。
