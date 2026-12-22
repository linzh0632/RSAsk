# RSAsk

**English** · [简体中文](README.zh-CN.md)

**Ask questions about satellite and aerial photos in everyday language.**

RSAsk finds, counts, measures and marks the things you ask about. Its numbers come from detections you can see on the photo, and the page shows every step behind an answer.

![The RSAsk page: a question about an airport photo, the three steps it took, the answer, and seven airplanes marked on the photo](docs/images/demo.jpg)

In the screenshot, the question is "How many airplanes are in the picture? Which one is the largest? Mark them all." RSAsk detects the airplanes, measures them, marks them and answers: seven, and number 4 is the largest.

## What you can ask

| To do this | Ask something like |
| --- | --- |
| Count | How many airplanes are in the picture? |
| Check whether something is there | Is there a tennis court? |
| Find one particular thing | Where is the white ship next to the bridge? |
| Measure | How far apart are the two farthest airplanes? One pixel is 0.14 m. |
| Understand the scene | What kind of place is this? |
| Look at two photos together | Which one has more storage tanks? |

You can then ask follow-up questions, such as "mark only the largest one". A question can include up to two photos, each a JPEG or PNG of up to 15 MB and about 16.8 million pixels (4096 × 4096).

## Answers you can check

- **Numbers come from tools.** The language model plans the steps and writes the answer. Counts, positions, distances and areas come from a detection model and simple geometry, so you can trace each one to a numbered outline on the photo.
- **It says when not to trust a count.** RSAsk counts airplanes, ships, stadiums and storage tanks best. It can find cars and sports courts but not count them reliably, and it often misses bridges, dams and chimneys. It knows which group a category is in and tells you.
- **Every step is on the page.** You can see which tool ran, what went in and what came back.

## How it works

```mermaid
flowchart LR
    page["Web page"] <--> backend["Backend<br>FastAPI"]
    backend <--> agent["Agent<br>LangGraph + DeepSeek"]
    agent <-->|MCP| tools["Tool server"]
    tools --> sam3["SAM 3<br>on a GPU machine"]
    tools --> remotesam["RemoteSAM<br>on a GPU machine"]
    tools --> vision["DeepSeek<br>reading the photo"]
    tools --> geometry["Geometry<br>and drawing"]
```

The agent is a loop: the language model reads your question, calls a tool, reads the result, and goes on until it can answer. It has five tools:

| Tool | What it does | Behind it |
| --- | --- | --- |
| `detect_objects` | Finds every object of one kind, with a box and an outline for each | SAM 3 |
| `ground_object` | Finds the one thing a sentence describes | RemoteSAM |
| `ask_image` | Answers questions about the scene as a whole | DeepSeek |
| `box_geometry` | Measures sizes and distances, and finds the largest, the nearest and the leftmost | NumPy |
| `draw_overlay` | Marks the objects on the photo | Pillow |

SAM 3 and RemoteSAM run on your own GPU machine. Your questions go to the DeepSeek API; a photo goes there only when the agent uses `ask_image`.

## Test results

[Earth-Bench](https://huggingface.co/datasets/Sssunset/Earth-Bench) is a public question set for agents that work with Earth observation data. RSAsk answered 46 of its multiple-choice questions about ordinary color photos, three times over. The table compares it with the published answers of [Earth-Agent](https://github.com/opendatalab/Earth-Agent), the agent from the paper that introduced the question set, scored by the same code.

| Question type | Questions | RSAsk, mean of 3 runs | Earth-Agent |
| --- | ---: | ---: | ---: |
| Recognizing the scene | 15 | 13.0 | 11 |
| Counting and ranking | 7 | 3.7 | 0 |
| Detection: distances, sizes, boxes | 14 | 8.0 | 5 |
| Segmentation: total areas | 3 | 1.0 | 3 |
| Locating by description | 7 | 6.3 | 3 |
| **All** | **46** | **32.0 (69.6%)** | **22 (47.8%)** |

Half of the questions took less than 6.6 seconds.

Read the numbers with care:

- The two agents use different language models: RSAsk uses `deepseek-flash` (DeepSeek-V4.1-Flash), and Earth-Agent's answers used DeepSeek-V3.1. The gap is not only about how the agents are built.
- The question set has 60 questions about color photos. The 14 left out are about changes between two dates, which RSAsk cannot find.
- 46 questions is a small test, so one or two questions either way mean little. Counting is still right only about half of the time.

[The guide](docs/guide.md#evaluation) explains how to repeat the test.

## Quick start

You need:

- a computer for the page and the agent, with Python 3.12 (developed on macOS)
- a Linux machine with an NVIDIA GPU for SAM 3 and RemoteSAM, which take about 8 GB of GPU memory together (tested on two RTX 4090 cards)
- a [DeepSeek API](https://platform.deepseek.com/) key
- access to the [SAM 3 weights](https://huggingface.co/facebook/sam3), which you request on Hugging Face

1. Get the code and the Python packages:

   ```bash
   git clone https://github.com/linzh0632/RSAsk.git
   cd RSAsk
   conda create -n rsask -c conda-forge python=3.12
   conda activate rsask
   pip install -r requirements.txt
   ```

2. Run `cp .env.example .env`, then fill in your DeepSeek key and the SSH name of your GPU machine.

3. Set up the two models on the GPU machine. You do this once; [the guide](docs/guide.md#set-up-the-gpu-machine) has the steps.

4. Start everything:

   ```bash
   python scripts/rsask.py up
   ```

   It starts the models over SSH, opens a tunnel to them, starts the backend and opens <http://127.0.0.1:8000/>. Ctrl+C stops the backend and the tunnel. `python scripts/rsask.py down` also stops the models and frees the GPU.

## Limits

- **The page and the answers are in Chinese,** even if you ask in English. For English answers, change `Answer in Chinese` to `Answer in English` in [`agent/graph.py`](agent/graph.py).
- **Detections can be wrong.** Even an airplane is missed now and then, so look at the marked photo before you rely on a number.
- **Meters need the ground resolution.** Say how many meters one pixel covers. Otherwise sizes and distances are in pixels.
- **Ordinary color photos only.** RSAsk does not read GeoTIFF files or infrared and radar bands, and it cannot find what changed between two dates.
- **Made for one person on their own computer.** There is no login, and conversations are gone once the backend restarts.

## What is in this repository

| Folder | Contents |
| --- | --- |
| `agent/` | The agent loop, and a chat for the command line |
| `tools/` | The tool server: detection, grounding, questions about a photo, geometry, drawing |
| `services/` | The SAM 3 and RemoteSAM services for the GPU machine |
| `backend/` | Uploads, conversations, and sending each step to the page |
| `web/` | The page, in plain HTML, CSS and JavaScript |
| `scripts/` | One command to start and stop everything |
| `eval/` | The Earth-Bench test |
| `tests/` | Tests that need no GPU and no API key |
| `playground/` | Small experiments from along the way |
| `docs/` | [The guide](docs/guide.md): setup, command line, HTTP API, evaluation |

The web page, the start scripts and the evaluation scripts were written with AI coding tools.

## License and credits

The code is under the [MIT License](LICENSE). The models and data have terms of their own:

- [SAM 3](https://github.com/facebookresearch/sam3) by Meta is under the SAM License.
- [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) comes without a license, so its code is not in this repository. You download it yourself.
- [Earth-Agent](https://github.com/opendatalab/Earth-Agent) ([paper](https://arxiv.org/abs/2509.23141)) and Earth-Bench are used for the test.
- The airport photo in the screenshot is from the [DIOR](https://arxiv.org/abs/1909.00133) dataset and is not covered by the MIT License.
