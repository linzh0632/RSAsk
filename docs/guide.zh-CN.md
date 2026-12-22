# RSAsk 使用手册

[English](guide.md) · **简体中文** · [回到首页](../README.zh-CN.md)

- [配置自己的电脑](#配置自己的电脑)
- [配置 GPU 机器](#配置-gpu-机器)
- [一键启动、关闭](#一键启动关闭)
- [在命令行里问](#在命令行里问)
- [网页](#网页)
- [HTTP 接口](#http-接口)
- [模型服务](#模型服务)
- [评测](#评测)
- [测试](#测试)

RSAsk 分两部分：网页、后端和 Agent 运行在自己的电脑上，SAM 3 和 RemoteSAM 两个模型运行在 GPU 机器上，中间走 SSH 隧道。

## 配置自己的电脑

```bash
git clone https://github.com/linzh0632/RSAsk.git
cd RSAsk
conda create -n rsask -c conda-forge python=3.12
conda activate rsask
pip install -r requirements.txt
cp .env.example .env
```

然后填写 `.env`：

| 设置 | 填什么 |
| --- | --- |
| `OPENAI_API_KEY` | DeepSeek 的 API key |
| `OPENAI_BASE_URL` | DeepSeek 的接口地址，`https://api.deepseek.com` |
| `RSASK_SSH_HOST` | GPU 机器在 `~/.ssh/config` 里的名字 |
| `RSASK_REMOTE_DIR` | GPU 机器上 RSAsk 的位置，从家目录算起 |
| `RSASK_SAM3_URL`、`RSASK_REMOTESAM_URL` | 隧道在自己电脑这一端的地址，端口没被占就不用改 |

测过的版本：Python 3.12，openai 2.54.0，langgraph 1.2.24，langchain 1.5.2，langchain-deepseek 1.2.0，langchain-mcp-adapters 0.3.1，mcp 1.30.0，fastapi 0.165.0，httpx 0.28.1，numpy 2.5.5，pillow 13.0.0，pycocotools 2.0.11。`requirements.txt` 大多没有锁定版本，更新的版本出了问题就换回这些。

## 配置 GPU 机器

需要 Linux、NVIDIA 显卡、conda 和 tmux。两个模型各用一个 conda 环境，名字固定为 `sam3` 和 `remotesam`。

**1. 下载代码。** 位置要和 `.env` 里的 `RSASK_REMOTE_DIR` 一致：

```bash
git clone https://github.com/linzh0632/RSAsk.git ~/project/RSAsk
cd ~/project/RSAsk
```

**2. SAM 3 的环境。** 安装 [SAM 3](https://github.com/facebookresearch/sam3)（我们用的是 2026 年 11 月底的主分支）和服务用到的包：

```bash
conda create -n sam3 -c conda-forge --override-channels python=3.12
conda activate sam3
conda install -c conda-forge --override-channels "pytorch=2.10.0=cuda*" torchvision "numpy>=1.26,<2" "timm>=1.0.17" tqdm "ftfy=6.1.1" regex "iopath>=0.1.10" typing_extensions huggingface_hub matplotlib-base "opencv>=4,<5" pandas pycocotools scikit-image scikit-learn einops psutil "setuptools<81"
conda install -c conda-forge --override-channels fastapi-core uvicorn httpx pytest
git clone https://github.com/facebookresearch/sam3.git ../sam3
(cd ../sam3 && pip install -e . --no-deps --no-build-isolation)
```

**3. RemoteSAM 的环境和代码。** 在 `sam3` 的基础上加两个包：

```bash
conda create -n remotesam --clone sam3
conda install -n remotesam -c conda-forge --override-channels transformers=5.24 termcolor
git clone https://github.com/1e12Leon/RemoteSAM.git ../RemoteSAM
git -C ../RemoteSAM checkout ebb7bc2
```

RemoteSAM 的原仓库没有许可证，所以它的代码不在本仓库里，要克隆在 RSAsk 旁边；放在别处就设环境变量 `RSASK_REMOTESAM_DIR`。

克隆后改一处：把 `lib/backbone.py` 第 8 行的 `from .mmcv_custom import load_checkpoint` 挪进 `init_weights` 里 `if isinstance(pretrained, str):` 分支的开头。这个导入要用 mmcv 1.x，只在训练时读 Swin 预训练权重；推理走不到那里，挪走以后就不用装 mmcv。

**4. 权重。** 放在 `weights/` 下，这个目录不进 Git：

| 文件 | 来源 | 放到 |
| --- | --- | --- |
| `sam3.pt`（3.45 GB） | [facebook/sam3](https://huggingface.co/facebook/sam3)，要先申请，等人工批准 | `weights/sam3/` |
| `RemoteSAMv1.pth` | [1e12Leon/RemoteSAM](https://huggingface.co/1e12Leon/RemoteSAM) | `weights/remotesam/` |
| `config.json`、`vocab.txt`、`tokenizer_config.json`、`model.safetensors` | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `weights/bert-base-uncased/` |

SAM 3 批准后，可以在 `sam3` 环境里用命令下载：

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir weights/sam3
hf download 1e12Leon/RemoteSAM RemoteSAMv1.pth --local-dir weights/remotesam
hf download google-bert/bert-base-uncased config.json vocab.txt tokenizer_config.json model.safetensors --local-dir weights/bert-base-uncased
```

BERT 的权重只用来搭模型结构，随后会被 RemoteSAM 的检查点覆盖。

**5. 显卡。** SAM 3 约占 5.8 GB 显存，默认用 0 号卡；RemoteSAM 约占 2.3 GB，默认用 1 号卡。只有一张卡时，在 GPU 机器上这样启动：

```bash
RSASK_REMOTESAM_GPU=0 bash services/ctl.sh start
```

之后在自己的电脑上运行 `python scripts/rsask.py up`，它会发现服务已经在跑，直接接着用。我们只在两张 RTX 4090 上测过，单卡没有测过。

## 一键启动、关闭

在自己的电脑上，项目根目录，`rsask` 环境里：

```bash
python scripts/rsask.py up
```

它依次做三件事：

1. SSH 到 GPU 机器运行 `services/ctl.sh start`。模型服务已经在跑就跳过；没在跑就在 tmux 里启动，等两个都能回应。
2. 打开隧道，按每个端口回应的服务名核对没有接错。隧道断了会自动重连。
3. 启动后端，打开 <http://127.0.0.1:8000/>。加 `--no-browser` 就不打开网页。

关闭和查看：

- **Ctrl+C：** 关掉后端和隧道。模型服务留在 GPU 机器上，下次 `up` 几秒就好。
- **`python scripts/rsask.py down`：** 关掉 `up` 启动的后端和隧道，再停掉模型服务，让出显卡。GPU 机器是共用的话，不用了就运行一次。
- **`python scripts/rsask.py status`：** 看自己的电脑和 GPU 机器上各开着什么。

SSH 要能用密钥直接登录，不问密码。

如果全部都在一台 Linux GPU 机器上，就不需要隧道：运行 `bash services/ctl.sh start`，再到 `rsask` 环境里运行 `uvicorn backend.app:app --port 8000`。后端我们只在 macOS 上运行过，这种用法没有测过。

## 在命令行里问

不想开网页，也可以在终端里提问。模型服务和隧道要开着，`python scripts/rsask.py up` 开着就行。然后运行 `python -m agent.cli`，先加图再问：

```text
> /image path/to/image.jpg
> 图里有几架飞机？
```

`/new` 开新对话，`/quit` 退出。每一步都会打印调用了哪个工具、工具返回了什么，最后是耗时和 token（括号里是命中 DeepSeek 缓存的输入 token）。加 `--thinking` 会打开 DeepSeek 的思考模式。

## 网页

后端启动后，用浏览器打开 <http://127.0.0.1:8000/>。页面是 `web/` 下的三个文件，用原生 HTML、CSS、JavaScript 写成，不需要构建。后端把它们挂在 `/` 上，页面和接口同源，不用配 CORS。

- **上传：** 点“图片”，或者把图拖进页面，一问最多两张。浏览器会先检查类型（JPEG、PNG）和大小（15 MB），后端收到后再查一遍。
- **提问：** 回车发送，Shift+回车换行。用输入法选字时按的回车不会发送。
- **步骤：** 每一问下面列出调用了哪个工具、主要参数和一行结果，完整的参数和结果折叠着。标好的图显示在回答旁边，点任何缩略图，右边换成大图。
- **刷新：** 会话编号存在浏览器里，刷新后对话还在。正在回答时刷新，后端照样答完，答完后整段出现。后端重启后，会话就没了。
- **出错：** 上一问还没答完、图片不合格、模型服务连不上、后端出错，页面上都有中文说明。

## HTTP 接口

`python scripts/rsask.py up` 会启动后端。只启动后端的话，先开好隧道和模型服务，再运行 `fastapi dev backend/app.py` 或 `uvicorn backend.app:app --port 8000`。每个接口、每种步骤的字段都在 <http://127.0.0.1:8000/docs>。

| 接口 | 做什么 | 成功时 | 出错时 |
| --- | --- | --- | --- |
| `POST /images` | 上传一张图，表单字段叫 `file` | 200，`{image_id, width, height}` | 413 超过 15 MB（1500 万字节，模型服务收的上限）；400 不是图片，或者超过 4096×4096 像素；415 不是 JPEG、PNG |
| `GET /images/{image_id}` | 取原图 | 图片 | 404 |
| `GET /overlays/{overlay_id}` | 取标好的图，编号在 `tool_result` 的 `data.overlay_id` 里 | PNG | 404 |
| `POST /sessions` | 开一个会话 | 201，`{session_id}` | — |
| `GET /sessions/{session_id}` | 会话记录 | 200，`{steps, running}` | 404 这个会话还没问过；422 编号格式不对 |
| `POST /sessions/{session_id}/messages` | 提问，请求体 `{"text": "...", "image_ids": [...]}`，最多两张图 | 200，用 SSE 一步一步推回 | 409 这个会话还在答上一问；404 图片不存在；422 格式不对 |
| `GET /health` | 后端是否正常，列出工具 | 200，`{status, tools}` | — |
| `GET /` | 网页，`web/` 下的文件 | 200，HTML | — |

推回来的每个事件：`event:` 是步骤的 `type`，`data:` 是这一步的 JSON，中文不转义。

| `type` | 什么时候 | 字段 |
| --- | --- | --- |
| `tool_call` | 大模型要调用一个工具 | `id`、`name`、`args` |
| `tool_result` | 工具返回了 | `id`（和对应的 `tool_call` 一样）、`name`、`status`（`success` 或 `error`）、`text`（大模型看到的）、`data`（结构化的结果，比如 `result_id`、`count`、`overlay_id`；出错时是 `null`） |
| `text` | 大模型说的话 | `text`；`final` 为 `true` 是回答，为 `false` 是调用工具之前说的 |
| `done` | 这一问答完了，最后一个事件 | `seconds`、`llm_calls`、`input_tokens`、`cached_tokens`、`output_tokens` |
| `error` | 推送开始以后出了错；之后流就结束，没有 `done` | `error`（`too_many_steps`、`model_error`、`tool_server_down`、`internal_error`）、`message` |

- 会话记录的 `steps` 是同一套步骤，每一问前面多一个 `question`（`text`、`image_ids`）。`/docs` 里还有一种 `thinking`，只在命令行的思考模式下出现，后端不推。
- 客户端中途断开，这一问照样答完、存进会话；`GET /sessions/{session_id}` 的 `running` 变成 `false` 就是答完了。
- 会话存在后端进程的内存里，后端一重启就没了。

例子（前两条把编号存进变量，三条可以一起粘贴）：

```bash
IMAGE=$(curl -s -F file=@path/to/image.jpg http://127.0.0.1:8000/images | python -c 'import json, sys; print(json.load(sys.stdin)["image_id"])')
SESSION=$(curl -s -X POST http://127.0.0.1:8000/sessions | python -c 'import json, sys; print(json.load(sys.stdin)["session_id"])')
curl -N http://127.0.0.1:8000/sessions/$SESSION/messages -H 'Content-Type: application/json' -d '{"text": "图里有几架飞机？", "image_ids": ["'$IMAGE'"]}'
```

## 模型服务

平时用 `python scripts/rsask.py up` 和 `down`。在 GPU 机器上也可以直接运行 `bash services/ctl.sh start`、`stop`、`status`：每个服务一个 tmux 窗口（会话 `rsask`），输出追加到 `outputs/logs/sam3.log` 和 `outputs/logs/remotesam.log`。显卡、端口和 conda 的位置用环境变量改，见脚本开头。

下面是它背后的手动做法。两个服务都没有登录功能，只监听 127.0.0.1，在项目根目录、tmux 里启动：

| 服务 | conda 环境 | 启动 |
| --- | --- | --- |
| SAM 3：`POST /detect` | `sam3` | `CUDA_VISIBLE_DEVICES=0 uvicorn services.sam3.app:app --host 127.0.0.1 --port 8101` |
| RemoteSAM：`POST /ground` | `remotesam` | `CUDA_VISIBLE_DEVICES=1 uvicorn services.remotesam.app:app --host 127.0.0.1 --port 8102` |

自己的电脑经 SSH 隧道访问它们：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8101:127.0.0.1:8101 -L 127.0.0.1:8102:127.0.0.1:8102 <GPU 机器>
```

绑定地址写明 127.0.0.1，端口被占时 ssh 直接报错退出。不写的话，ssh 绑上 IPv6 的 `::1` 就照常运行，127.0.0.1 上的端口却可能是别的程序，比如 VS Code 的自动端口转发。遇到这种情况，关掉 VS Code 的 `remote.autoForwardPorts`。

## 评测

在 [Earth-Bench](https://huggingface.co/datasets/Sssunset/Earth-Bench)（Earth-Agent 论文的评测集）的 RGB 题上和 Earth-Agent 比。60 道 RGB 题去掉 14 道变化检测（RSAsk 没有这个工具），剩 46 道选择题。每题开一个新会话，用 RSAsk 自己的系统提示和工具；题目后面加一段答题格式，要求回答最后写 `<Answer>X<Answer>`。

**数据**放在 `data/` 下，不进 Git，版本都是固定的。先装下载工具：`conda install -n rsask -c conda-forge --override-channels huggingface_hub`。图从 Hugging Face 下载：

```bash
for n in $(seq 189 248); do hf download Sssunset/Earth-Bench --repo-type dataset --revision 49ce6b784c038b63b0817cbfa8211eb053b47e37 --include "question$n/*" --exclude "*.DS_Store" --local-dir data/earth_bench/images; done
```

题目、两份答案和 Earth-Agent 的逐题回答从它的仓库下载：

```bash
BASE=https://raw.githubusercontent.com/opendatalab/Earth-Agent/ca1dfaef750654331308a434966d307f1728fd90
curl -L --create-dirs -o data/earth_bench/question.json $BASE/benchmark/question.json
curl -L -o data/earth_bench/extracted_tool_calls_GT.json $BASE/extracted_tool_calls_GT.json
curl -L --create-dirs -o data/earth_bench/deepseek-V3_1_AP/results_summary.json $BASE/evaluate_langchain/deepseek-V3_1_AP/results_summary.json
curl -L -o data/earth_bench/deepseek-V3_1_AP/results_summary_polished.json $BASE/evaluate_langchain/deepseek-V3_1_AP/results_summary_polished.json
```

**运行**：模型服务和隧道开着（`python scripts/rsask.py up --no-browser`），在项目根目录：

```bash
python -m eval.earth_bench --out outputs/eval/run1.jsonl
```

- 答完一题写一行（JSONL）：回答、抽出的字母、每一步（带距提问的秒数 `t`）、耗时和 token。每次开跑先写一行，记录开始时间、提交号，以及有没有未提交的改动。
- 中断后再运行同一条命令，答过的题会跳过。`--only 190,233` 只跑这几题。
- 模型服务连不上就停下，这题不存；步数超过 50 或 DeepSeek 报错，记为 FAIL，照样算进分母。
- 一遍约 6 分钟。建议跑三遍，报平均和范围。

**算分**：

```bash
python -m eval.score outputs/eval/run1.jsonl outputs/eval/run2.jsonl outputs/eval/run3.jsonl
```

- 按题型打出每一遍对几题、平均和范围，旁边一列是 Earth-Agent。
- 两边用同一套规则：字母按作者的 `evaluate/end_to_end.py` 抽取；都读原始回答，不用 GPT-4o 润色；答案用 `question.json` 的，另列两份答案一致的 26 题。
- `--original` 先打出 Earth-Agent 的分数怎么从官方口径（59 题、润色后的回答、`extracted_tool_calls_GT.json` 的答案）一步步变到上面这套口径。

**看每题怎么答的**：`python -m eval.show outputs/eval/run1.jsonl --wrong` 只看答错的，`--only 233` 只看一题。

## 测试

```bash
python -m pytest tests -q
```

不需要显卡、模型权重和 API key。需要 PyTorch 的两个测试文件在没有 PyTorch 的电脑上会自动跳过；没有下载评测数据时，用到它的测试也会跳过。
