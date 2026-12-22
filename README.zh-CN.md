# RSAsk（遥问）

[English](README.md) · **简体中文**

**用日常语言，向卫星和航拍影像提问。**

RSAsk 按你的问题找目标、数数量、量距离，并把结果标在图上。数字都来自图上看得见的检测结果，网页会列出得到答案的每一步。

![RSAsk 网页：对一张机场影像提问，列出三步过程和回答，图上标出七架飞机](docs/images/demo.jpg)

截图里问的是“图里有几架飞机？最大的是哪一架？都标出来。”RSAsk 先检测飞机，再量大小，最后标在图上，回答：共 7 架，最大的是 4 号。

## 可以问什么

| 想做的事 | 可以这样问 |
| --- | --- |
| 数数量 | 图里有几架飞机？ |
| 看有没有 | 图里有网球场吗？ |
| 找某一个目标 | 桥旁边那艘白色的船在哪？ |
| 量距离、量大小 | 相距最远的两架飞机隔多远？地面分辨率 0.14 米/像素。 |
| 了解场景 | 图里是什么类型的场景？ |
| 两张图一起看 | 哪张图里的储罐多？ |

问完可以接着追问，比如“只标出最大的那架”。一次最多带两张图，支持 JPEG 和 PNG，每张不超过 15 MB、约 1680 万像素（4096 × 4096）。

## 答案可以核对

- **数字由工具给出。** 大模型负责安排步骤和组织回答；数量、位置、距离和面积来自检测模型和几何计算，每个数都能对应到图上带编号的轮廓。
- **数量不可靠时会说明。** 飞机、船、体育场和储罐数得最准；车辆和球场找得到，但数量不可靠；桥、水坝和烟囱经常漏检。RSAsk 知道一类目标属于哪一档，并在回答里说明。
- **每一步都列在网页上。** 用了哪个工具、传入了什么、返回了什么，都能展开看。

## 工作原理

```mermaid
flowchart LR
    page["网页"] <--> backend["后端<br>FastAPI"]
    backend <--> agent["Agent<br>LangGraph + DeepSeek"]
    agent <-->|MCP| tools["工具服务"]
    tools --> sam3["SAM 3<br>在 GPU 机器上"]
    tools --> remotesam["RemoteSAM<br>在 GPU 机器上"]
    tools --> vision["DeepSeek<br>看图回答"]
    tools --> geometry["几何计算<br>和画图"]
```

Agent 是一个循环：大模型读问题、调用工具、看返回的结果，直到能回答为止。它有五个工具：

| 工具 | 做什么 | 背后是什么 |
| --- | --- | --- |
| `detect_objects` | 找出一类目标的全部实例，每个都有框和轮廓 | SAM 3 |
| `ground_object` | 按一句描述找到那一个目标 | RemoteSAM |
| `ask_image` | 回答关于整个场景的问题 | DeepSeek |
| `box_geometry` | 量大小和距离，找出最大、最近、最靠左的目标 | NumPy |
| `draw_overlay` | 把目标标在图上 | Pillow |

SAM 3 和 RemoteSAM 运行在你自己的 GPU 机器上。问题会发给 DeepSeek 的接口；只有 Agent 用到 `ask_image` 时，图片才会发过去。

## 测试结果

[Earth-Bench](https://huggingface.co/datasets/Sssunset/Earth-Bench) 是一套公开题目，用来测试处理对地观测数据的 Agent。RSAsk 回答了其中 46 道关于普通彩色影像的选择题，一共跑了三遍。对比对象是 [Earth-Agent](https://github.com/opendatalab/Earth-Agent)，也就是提出这套题的论文里的 Agent；它的成绩用作者公开的回答、按同一套代码算出。

| 题型 | 题数 | RSAsk（三遍平均） | Earth-Agent |
| --- | ---: | ---: | ---: |
| 场景识别 | 15 | 13.0 | 11 |
| 计数和排序 | 7 | 3.7 | 0 |
| 检测：距离、大小、框 | 14 | 8.0 | 5 |
| 分割：总面积 | 3 | 1.0 | 3 |
| 按描述定位 | 7 | 6.3 | 3 |
| **合计** | **46** | **32.0（69.6%）** | **22（47.8%）** |

一半的题在 6.6 秒内答完。

看这些数字时要注意：

- 两边用的大模型不同：RSAsk 用 `deepseek-flash`（DeepSeek-V4.1-Flash），Earth-Agent 公开的回答用的是 DeepSeek-V3.1，所以差距不全来自 Agent 的设计。
- 这套题里关于彩色影像的一共 60 道，去掉的 14 道问的是两个时期之间的变化，RSAsk 做不了。
- 46 道题不多，差一两道说明不了什么。计数题目前也只能对一半左右。

怎么重跑见[使用手册](docs/guide.zh-CN.md#评测)。

## 快速开始

需要准备：

- 一台运行网页和 Agent 的电脑，Python 3.12（在 macOS 上开发）
- 一台带 NVIDIA 显卡的 Linux 机器，运行 SAM 3 和 RemoteSAM，两个模型共占约 8 GB 显存（在两张 RTX 4090 上测过）
- [DeepSeek API](https://platform.deepseek.com/) 的 key
- [SAM 3 权重](https://huggingface.co/facebook/sam3)的下载权限，要在 Hugging Face 上申请

1. 下载代码，安装 Python 包：

   ```bash
   git clone https://github.com/linzh0632/RSAsk.git
   cd RSAsk
   conda create -n rsask -c conda-forge python=3.12
   conda activate rsask
   pip install -r requirements.txt
   ```

2. 运行 `cp .env.example .env`，填上 DeepSeek 的 key 和 GPU 机器的 SSH 名字。

3. 在 GPU 机器上装好两个模型，只需要做一次，步骤见[使用手册](docs/guide.zh-CN.md#配置-gpu-机器)。

4. 启动：

   ```bash
   python scripts/rsask.py up
   ```

   它通过 SSH 启动模型、打开隧道、启动后端，然后打开 <http://127.0.0.1:8000/>。Ctrl+C 关掉后端和隧道；`python scripts/rsask.py down` 会把模型也停掉，让出显卡。

## 目前的局限

- **检测会出错。** 飞机偶尔也会漏掉一架，用到数字之前先看一眼标出来的图。
- **换算成米需要地面分辨率。** 要在问题里说明一个像素是多少米，否则大小和距离以像素为单位。
- **只支持普通彩色影像。** 不能读 GeoTIFF，也不支持红外和雷达波段，不能找两个时期之间的变化。
- **供个人在自己的电脑上使用。** 没有登录功能，后端重启后对话就没了。

## 仓库里有什么

| 目录 | 内容 |
| --- | --- |
| `agent/` | Agent 循环，以及命令行对话 |
| `tools/` | 工具服务：检测、按描述定位、看图问答、几何计算、画图 |
| `services/` | 部署在 GPU 机器上的 SAM 3 和 RemoteSAM 服务 |
| `backend/` | 上传、会话，把每一步推送给网页 |
| `web/` | 网页，原生 HTML、CSS、JavaScript |
| `scripts/` | 一条命令启动、关闭 |
| `eval/` | 在 Earth-Bench 上的测试 |
| `tests/` | 单元测试，不需要显卡和 API key |
| `playground/` | 开发过程中的小实验 |
| `docs/` | [使用手册](docs/guide.zh-CN.md)：安装、命令行、HTTP 接口、评测 |

网页、启动脚本和评测脚本是用 AI 编程工具写的。

## 许可证和致谢

代码使用 [MIT 许可证](LICENSE)。用到的模型和数据各有自己的条款：

- [SAM 3](https://github.com/facebookresearch/sam3) 由 Meta 发布，使用 SAM License。
- [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) 没有许可证，所以本仓库不包含它的代码，需要自行下载。
- [Earth-Agent](https://github.com/opendatalab/Earth-Agent)（[论文](https://arxiv.org/abs/2509.23141)）和 Earth-Bench 用于测试。
- 截图里的机场影像来自 [DIOR](https://arxiv.org/abs/1909.00133) 数据集，不在 MIT 许可证的范围内。
