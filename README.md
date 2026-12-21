# RSAsk（遥问）

上传遥感影像、用中文自由提问的视觉 Agent。大模型理解问题、调度视觉工具，完成检测、计数、分割、按描述定位和看图问答，并把结果画回图上。

> 状态：2026-11-23 开始开发。现在能在网页上问（见下面“网页”），也能在命令行里问、通过后端的接口问（“在命令行里问”“后端”）。在 Earth-Bench 上和原版 Earth-Agent 比过，见“评测”。

## 首版能力（计划）

| 能力 | 背后的模型 |
| --- | --- |
| 检测、计数、分割：给一个类别名，找出图里所有这类目标 | SAM 3 |
| 按一句描述找目标 | RemoteSAM |
| 看图问答 | DeepSeek 识图（`deepseek-flash`） |

## 目录（计划，写到哪建到哪）

| 目录 | 内容 |
| --- | --- |
| `agent/` | 用 LangGraph 手写的 Agent 循环 |
| `tools/` | MCP 工具服务 |
| `services/` | 模型服务（SAM 3、RemoteSAM），部署在 GPU 服务器上；`ctl.sh` 启动、停止它们 |
| `backend/` | FastAPI：上传、会话、实时推送每一步 |
| `web/` | 网页：原生 HTML、CSS、JavaScript，由后端发出去（AI 生成） |
| `scripts/` | 一键启动、关闭：本机的后端和隧道，加上服务器上的模型服务（AI 生成） |
| `eval/` | 评测脚本：在 Earth-Bench 上跑题、算分（AI 生成） |

`private/` 放个人资料（规划、论文、学习记录），已写进 `.gitignore`，不会上传。

## 一键启动、关闭

后端跑在 Mac 上，两个模型服务跑在 GPU 服务器上，中间走 SSH 隧道。在 Mac 的项目根目录（`rsask` 环境）：

```bash
python scripts/rsask.py up
```

它依次做三件事：SSH 到服务器跑 `services/ctl.sh start`，模型服务已经在跑就跳过，没在跑就在 tmux 里起，等两个都能回应；开隧道，按每个端口回应的服务名核对没接错；起后端，打开 <http://127.0.0.1:8000/>。隧道断了会自己重连。

- **Ctrl+C：** 关掉后端和隧道。模型服务留在服务器上，下次 `up` 几秒就好。
- **`python scripts/rsask.py down`：** 关掉 `up` 起的后端和隧道，再停服务器上的模型服务，让出显卡。服务器是共用的，不用了就跑一次。
- **`python scripts/rsask.py status`：** 看本机和服务器上各开着什么。

设置在 `.env` 里（见 `.env.example`）：`RSASK_SSH_HOST` 是服务器在 `~/.ssh/config` 里的名字，`RSASK_REMOTE_DIR` 是服务器上项目的位置。SSH 要能用密钥直接登录，不问密码。服务器上的项目要更新到有 `services/ctl.sh` 的版本。这两个脚本由 AI 生成。

## 在命令行里问

在 Mac 上，项目根目录，装好 `requirements.txt` 里的包：

1. `cp .env.example .env`，填上大模型的 key 和地址（DeepSeek）。
2. GPU 服务器上两个模型服务起着，隧道开着：`python scripts/rsask.py up` 开着就行（它顺带起了后端，不影响）；手动的做法见“模型服务”。
3. 运行 `python -m agent.cli`，先加图再问：

   ```text
   > /image path/to/image.jpg
   > 图里有几架飞机？
   ```

   `/new` 开新对话，`/quit` 退出。每一步都打印调了哪个工具、工具返回了什么，最后是耗时和 token（括号里是命中 DeepSeek 缓存的输入 token）。

## 后端

前提和命令行一样：`.env` 填好，隧道开着，两个模型服务起着。一条命令起全部见“一键启动、关闭”；只起后端，在项目根目录：

```bash
fastapi dev backend/app.py
```

或者 `uvicorn backend.app:app --port 8000`。浏览器打开 <http://127.0.0.1:8000/> 是网页（见下面“网页”）；<http://127.0.0.1:8000/docs> 里有每个接口、每种步骤的字段。

| 接口 | 做什么 | 成功时 | 出错时 |
| --- | --- | --- | --- |
| `POST /images` | 上传一张图，表单字段叫 `file` | 200，`{image_id, width, height}` | 413 超过 15 MB（1500 万字节，模型服务收的上限）；400 不是图片，或者超过 4096×4096 像素；415 不是 JPEG、PNG |
| `GET /images/{image_id}` | 取原图 | 图片 | 404 |
| `GET /overlays/{overlay_id}` | 取叠加图，编号在 `tool_result` 的 `data.overlay_id` 里 | PNG | 404 |
| `POST /sessions` | 开一个会话 | 201，`{session_id}` | — |
| `GET /sessions/{session_id}` | 会话记录 | 200，`{steps, running}` | 404 这个会话还没问过；422 编号格式不对 |
| `POST /sessions/{session_id}/messages` | 提问，请求体 `{"text": "...", "image_ids": [...]}`，最多两张图 | 200，用 SSE 一步一步推回 | 409 这个会话还在答上一问；404 图片不存在；422 格式不对 |
| `GET /health` | 后端活着，列出工具 | 200，`{status, tools}` | — |
| `GET /` | 网页，`web/` 下的文件 | 200，HTML | — |

推回来的每个事件：`event:` 是步骤的 `type`，`data:` 是这一步的 JSON，中文不转义。

| `type` | 什么时候 | 字段 |
| --- | --- | --- |
| `tool_call` | 大模型要调一个工具 | `id`、`name`、`args` |
| `tool_result` | 工具返回了 | `id`（和对应的 `tool_call` 一样）、`name`、`status`（`success` 或 `error`）、`text`（大模型看到的）、`data`（结构化的结果，比如 `result_id`、`count`、`overlay_id`；出错时是 `null`） |
| `text` | 大模型说的话 | `text`；`final` 为 `true` 是回答，为 `false` 是调工具之前说的 |
| `done` | 这一问答完了，最后一个事件 | `seconds`、`llm_calls`、`input_tokens`、`cached_tokens`、`output_tokens` |
| `error` | 推送开始以后出了错；之后流就结束，没有 `done` | `error`（`too_many_steps`、`model_error`、`tool_server_down`、`internal_error`）、`message` |

- 会话记录的 `steps` 是同一套步骤，每一问前面多一个 `question`（`text`、`image_ids`）。`/docs` 里还有一种 `thinking`，只在命令行的思考模式下出现，后端不推。
- 客户端中途断开，这一问照样答完、存进会话；`GET /sessions/{session_id}` 的 `running` 变成 `false` 就是答完了。
- 会话存在后端进程的内存里，后端一重启就没了。

例子（前两条把编号存进变量，三条可以一起粘贴）：

```bash
IMAGE=$(curl -s -F file=@data/sam3_test/images/00008.jpg http://127.0.0.1:8000/images | python -c 'import json, sys; print(json.load(sys.stdin)["image_id"])')
SESSION=$(curl -s -X POST http://127.0.0.1:8000/sessions | python -c 'import json, sys; print(json.load(sys.stdin)["session_id"])')
curl -N http://127.0.0.1:8000/sessions/$SESSION/messages -H 'Content-Type: application/json' -d '{"text": "图里有几架飞机？", "image_ids": ["'$IMAGE'"]}'
```

## 网页

后端起来以后，浏览器打开 <http://127.0.0.1:8000/>。页面是 `web/` 下的三个文件，原生 HTML、CSS、JavaScript，不用构建；后端把它们挂在 `/` 上发出去，页面和接口同源，不用配 CORS。网页由 AI（Claude）生成。

- **上传：** 点“图片”或者把图拖进页面，一问最多两张。浏览器先查类型（JPEG、PNG）和大小（15 MB），省一次白传；后端照样再查。
- **提问：** 回车发送，Shift+回车换行；用输入法选字时按的回车不会发送。
- **步骤：** 每一问下面列出调了哪个工具、主要参数、结果的一行摘要，完整的参数和结果折叠着。叠加图显示在回答旁边，点任何缩略图，右边换成大图。
- **刷新：** 会话编号存在浏览器里，刷新后对话还在。正在答的时候刷新，后端照样答完，答完整段出现。后端重启后会话就没了。
- **出错：** 上一问还没答完（409）、图片不合格、模型服务连不上、后端出错，页面上都用中文说明。

## 模型服务（GPU 服务器）

平时用 `python scripts/rsask.py up`、`down`（见“一键启动、关闭”）。在服务器上也可以直接 `bash services/ctl.sh start`、`stop`、`status`：每个服务一个 tmux 窗口（会话 `rsask`），输出追加到 `outputs/logs/sam3.log`、`remotesam.log`；显卡、端口、conda 的位置用环境变量改，见脚本开头。下面是它背后的手动做法。

两个服务都只监听 127.0.0.1，在项目根目录、tmux 里启动；Mac 经 SSH 隧道访问：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8101:127.0.0.1:8101 -L 127.0.0.1:8102:127.0.0.1:8102 <服务器>
```

绑定地址写明 127.0.0.1，端口被占时 ssh 直接报错退出。不写的话，ssh 绑上 IPv6 的 `::1` 就照常运行，127.0.0.1 上的端口却可能是别的程序，比如 VS Code 的自动端口转发。

| 服务 | conda 环境 | 启动 |
| --- | --- | --- |
| SAM 3：`POST /detect` | `sam3` | `CUDA_VISIBLE_DEVICES=0 uvicorn services.sam3.app:app --host 127.0.0.1 --port 8101` |
| RemoteSAM：`POST /ground` | `remotesam` | `CUDA_VISIBLE_DEVICES=1 uvicorn services.remotesam.app:app --host 127.0.0.1 --port 8102` |

**RemoteSAM 的代码不在本仓库里。** 原仓库没有许可证，所以克隆在 RSAsk 旁边（`../RemoteSAM`；放别处就设环境变量 `RSASK_REMOTESAM_DIR`），用的是 `ebb7bc2`：

```bash
git clone https://github.com/1e12Leon/RemoteSAM.git ../RemoteSAM
git -C ../RemoteSAM checkout ebb7bc2
```

改了一处：`lib/backbone.py` 第 8 行 `from .mmcv_custom import load_checkpoint` 挪进 `init_weights` 里 `if isinstance(pretrained, str):` 分支的开头。这个导入要 mmcv 1.x，只在训练时读 Swin 预训练权重用；推理传 `pretrained=''`，走不到那里，所以不用装 mmcv。

**权重**（`weights/` 不进 Git）：

- `weights/remotesam/RemoteSAMv1.pth`：Hugging Face 上 `1e12Leon/RemoteSAM` 的检查点。
- `weights/bert-base-uncased/`：`google-bert/bert-base-uncased` 的 `config.json`、`vocab.txt`、`tokenizer_config.json`、`model.safetensors`。只用来建 BERT 的结构，权重随后被检查点里的覆盖。

## 评测

在 Earth-Bench（Earth-Agent 论文的评测集）的 RGB 题上和原版 Earth-Agent 比。60 道 RGB 题去掉 14 道变化检测（RSAsk 没有这个工具），剩 46 道选择题。每题开一个新会话，用 RSAsk 自己的系统提示和工具；题目后面加一段答题格式，要求回答最后写 `<Answer>X<Answer>`。评测脚本由 AI（Claude）生成。

**数据**（`data/` 不进 Git，版本都钉死）：先装下载工具 `conda install -n rsask -c conda-forge --override-channels huggingface_hub`。图从 Hugging Face 下：

```bash
for n in $(seq 189 248); do hf download Sssunset/Earth-Bench --repo-type dataset --revision 49ce6b784c038b63b0817cbfa8211eb053b47e37 --include "question$n/*" --exclude "*.DS_Store" --local-dir data/earth_bench/images; done
```

题目、两份答案、原版的逐题回答从 Earth-Agent 的仓库下：

```bash
BASE=https://raw.githubusercontent.com/opendatalab/Earth-Agent/ca1dfaef750654331308a434966d307f1728fd90
curl -L --create-dirs -o data/earth_bench/question.json $BASE/benchmark/question.json
curl -L -o data/earth_bench/extracted_tool_calls_GT.json $BASE/extracted_tool_calls_GT.json
curl -L --create-dirs -o data/earth_bench/deepseek-V3_1_AP/results_summary.json $BASE/evaluate_langchain/deepseek-V3_1_AP/results_summary.json
curl -L -o data/earth_bench/deepseek-V3_1_AP/results_summary_polished.json $BASE/evaluate_langchain/deepseek-V3_1_AP/results_summary_polished.json
```

**跑**：模型服务和隧道开着（`python scripts/rsask.py up --no-browser`），在项目根目录：

```bash
python -m eval.earth_bench --out outputs/eval/run1.jsonl
```

- 答完一题写一行（JSONL）：回答、抽出的字母、每一步（带距提问的秒数 `t`）、耗时和 token。每次开跑先写一行，记开始时间、提交号，有没有没提交的改动。
- 断了再跑同一条命令，答过的题跳过。`--only 190,233` 只跑这几题。
- 模型服务连不上就停下，这题不存；步数超过 50 或 DeepSeek 报错，记 FAIL，照样算进分母。
- 一遍约 6 分钟。跑三遍，报平均和范围。

**算分**：

```bash
python -m eval.score outputs/eval/run1.jsonl outputs/eval/run2.jsonl outputs/eval/run3.jsonl
```

- 按题型打出每一遍对几题、平均和范围，旁边一列是原版。
- 两边同一套规则：字母照作者的 `evaluate/end_to_end.py` 抽；都读原始回答，不用 GPT-4o 润色；答案用 `question.json` 的，另列两份答案一致的 26 题。
- `--original` 先打出原版的分数怎么从官方口径（59 题、润色后的回答、`extracted_tool_calls_GT.json` 的答案）一步步变到上面这套口径。

**看每题怎么答的**：`python -m eval.show outputs/eval/run1.jsonl --wrong` 只看答错的，`--only 233` 只看一题。

## 参考

- Earth-Agent（ICLR 2026）：<https://github.com/opendatalab/Earth-Agent>，论文 <https://arxiv.org/abs/2509.23141>
- Earth-Bench 数据集：<https://huggingface.co/datasets/Sssunset/Earth-Bench>
- RemoteSAM：<https://github.com/1e12Leon/RemoteSAM>（按描述定位用的模型，版本 `ebb7bc2`）
