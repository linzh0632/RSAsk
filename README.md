# RSAsk（遥问）

上传遥感影像、用中文自由提问的视觉 Agent。大模型理解问题、调度视觉工具，完成检测、计数、分割、按描述定位和看图问答，并把结果画回图上。

> 状态：2026-11-23 开始开发。现在能在命令行里问（见下面“在命令行里问”），网页还没做。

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
| `services/` | 模型服务（SAM 3、RemoteSAM），部署在 GPU 服务器上 |
| `backend/` | FastAPI：上传、会话、实时推送每一步 |
| `web/` | 前端页面 |
| `eval/` | 评测脚本 |

`private/` 放个人资料（规划、论文、学习记录），已写进 `.gitignore`，不会上传。

## 在命令行里问

在 Mac 上，项目根目录，装好 `requirements.txt` 里的包：

1. `cp .env.example .env`，填上大模型的 key 和地址（DeepSeek）。
2. GPU 服务器上两个模型服务起着，隧道开着（见下一节）。
3. 运行 `python -m agent.cli`，先加图再问：

   ```text
   > /image path/to/image.jpg
   > 图里有几架飞机？
   ```

   `/new` 开新对话，`/quit` 退出。每一步都打印调了哪个工具、工具返回了什么，最后是耗时和 token。

## 模型服务（GPU 服务器）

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

## 参考

- Earth-Agent（ICLR 2026）：<https://github.com/opendatalab/Earth-Agent>
- RemoteSAM：<https://github.com/1e12Leon/RemoteSAM>（按描述定位用的模型，版本 `ebb7bc2`）
