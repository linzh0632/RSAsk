# RSAsk（遥问）

上传遥感影像、用中文自由提问的视觉 Agent。大模型理解问题、调度视觉工具，完成检测、计数、分割、按描述定位和看图问答，并把结果画回图上。

> 状态：2026-11-23 开始开发，还没有代码。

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

## 参考

- Earth-Agent（ICLR 2026）：<https://github.com/opendatalab/Earth-Agent>
