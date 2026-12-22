# RSAsk guide

**English** · [简体中文](guide.zh-CN.md) · [Back to the README](../README.md)

- [Set up your computer](#set-up-your-computer)
- [Set up the GPU machine](#set-up-the-gpu-machine)
- [Start and stop](#start-and-stop)
- [Ask from the command line](#ask-from-the-command-line)
- [The web page](#the-web-page)
- [HTTP API](#http-api)
- [Model services](#model-services)
- [Evaluation](#evaluation)
- [Tests](#tests)

RSAsk runs in two places. The web page, the backend and the agent run on your computer. The two models, SAM 3 and RemoteSAM, run on a GPU machine. An SSH tunnel joins them.

## Set up your computer

```bash
git clone https://github.com/linzh0632/RSAsk.git
cd RSAsk
conda create -n rsask -c conda-forge python=3.12
conda activate rsask
pip install -r requirements.txt
cp .env.example .env
```

Then fill in `.env`:

| Setting | Value |
| --- | --- |
| `OPENAI_API_KEY` | Your DeepSeek API key |
| `OPENAI_BASE_URL` | DeepSeek's address, `https://api.deepseek.com` |
| `RSASK_SSH_HOST` | The GPU machine's name in `~/.ssh/config` |
| `RSASK_REMOTE_DIR` | Where RSAsk is on the GPU machine, from its home directory |
| `RSASK_SAM3_URL`, `RSASK_REMOTESAM_URL` | Your computer's end of the tunnel; change these only if a port is taken |

Tested with Python 3.12, openai 2.54.0, langgraph 1.2.24, langchain 1.5.2, langchain-deepseek 1.2.0, langchain-mcp-adapters 0.3.1, mcp 1.30.0, fastapi 0.165.0, httpx 0.28.1, numpy 2.5.5, pillow 13.0.0 and pycocotools 2.0.11. `requirements.txt` leaves most versions open, so go back to these if a newer release causes trouble.

## Set up the GPU machine

You need Linux, an NVIDIA GPU, conda and tmux. Each model has its own conda environment, and the names have to be `sam3` and `remotesam`.

**1. Get the code.** Put it where `RSASK_REMOTE_DIR` in `.env` says:

```bash
git clone https://github.com/linzh0632/RSAsk.git ~/project/RSAsk
cd ~/project/RSAsk
```

**2. The SAM 3 environment.** This installs [SAM 3](https://github.com/facebookresearch/sam3) (we used its main branch from late November 2026) and what the service needs:

```bash
conda create -n sam3 -c conda-forge --override-channels python=3.12
conda activate sam3
conda install -c conda-forge --override-channels "pytorch=2.10.0=cuda*" torchvision "numpy>=1.26,<2" "timm>=1.0.17" tqdm "ftfy=6.1.1" regex "iopath>=0.1.10" typing_extensions huggingface_hub matplotlib-base "opencv>=4,<5" pandas pycocotools scikit-image scikit-learn einops psutil "setuptools<81"
conda install -c conda-forge --override-channels fastapi-core uvicorn httpx pytest
git clone https://github.com/facebookresearch/sam3.git ../sam3
(cd ../sam3 && pip install -e . --no-deps --no-build-isolation)
```

**3. The RemoteSAM environment and code.** It is the `sam3` environment plus two packages:

```bash
conda create -n remotesam --clone sam3
conda install -n remotesam -c conda-forge --override-channels transformers=5.24 termcolor
git clone https://github.com/1e12Leon/RemoteSAM.git ../RemoteSAM
git -C ../RemoteSAM checkout ebb7bc2
```

RemoteSAM's repository has no license, so its code is not included here. Clone it next to RSAsk, or put it elsewhere and set `RSASK_REMOTESAM_DIR`.

Then make one change. In `lib/backbone.py`, move line 8, `from .mmcv_custom import load_checkpoint`, into `init_weights`, to the start of the `if isinstance(pretrained, str):` branch. The import needs mmcv 1.x and only matters when training starts from Swin weights. RSAsk never gets there, so once the line is moved you don't need mmcv.

**4. The weights.** They go under `weights/`, which Git ignores:

| Files | From | Put them in |
| --- | --- | --- |
| `sam3.pt` (3.45 GB) | [facebook/sam3](https://huggingface.co/facebook/sam3); request access first and wait for approval | `weights/sam3/` |
| `RemoteSAMv1.pth` | [1e12Leon/RemoteSAM](https://huggingface.co/1e12Leon/RemoteSAM) | `weights/remotesam/` |
| `config.json`, `vocab.txt`, `tokenizer_config.json`, `model.safetensors` | [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `weights/bert-base-uncased/` |

Once you have access to SAM 3, you can download them in the `sam3` environment:

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir weights/sam3
hf download 1e12Leon/RemoteSAM RemoteSAMv1.pth --local-dir weights/remotesam
hf download google-bert/bert-base-uncased config.json vocab.txt tokenizer_config.json model.safetensors --local-dir weights/bert-base-uncased
```

BERT's weights only help build the model. RemoteSAM's checkpoint then replaces them.

**5. GPUs.** SAM 3 takes about 5.8 GB of GPU memory and runs on GPU 0. RemoteSAM takes about 2.3 GB and runs on GPU 1. With a single GPU, start them on the GPU machine like this:

```bash
RSASK_REMOTESAM_GPU=0 bash services/ctl.sh start
```

After that, `python scripts/rsask.py up` on your computer finds them running and uses them. We have only tested two RTX 4090 cards, not a single GPU.

## Start and stop

On your computer, in the project folder and the `rsask` environment:

```bash
python scripts/rsask.py up
```

It does three things:

1. It runs `services/ctl.sh start` on the GPU machine over SSH. Models that are already running are left alone. The others start in tmux, and it waits until both answer.
2. It opens the tunnel and checks that the right service answers on each port. If the tunnel drops, it reconnects.
3. It starts the backend and opens <http://127.0.0.1:8000/>. Add `--no-browser` to skip the page.

To stop, or to see what is running:

- **Ctrl+C** stops the backend and the tunnel. The models keep running, so the next `up` takes seconds.
- **`python scripts/rsask.py down`** stops the backend and the tunnel that `up` started, then the models, which frees the GPUs. If you share the GPU machine, run it when you are done.
- **`python scripts/rsask.py status`** shows what is running on both machines.

SSH has to work with a key, without asking for a password. The script's messages are in Chinese.

If everything is on one Linux GPU machine, you need no tunnel: run `bash services/ctl.sh start`, then `uvicorn backend.app:app --port 8000` in the `rsask` environment. We have only run the backend on macOS, so this is untested.

## Ask from the command line

You can also ask in a terminal. The models and the tunnel have to be running, and `python scripts/rsask.py up` takes care of that. Then run `python -m agent.cli`, add a photo and ask:

```text
> /image path/to/image.jpg
> How many airplanes are in the picture?
```

`/new` starts a new conversation and `/quit` leaves. It prints each tool call and its result, then the time and the tokens. The number in parentheses is how many input tokens came from DeepSeek's cache. `--thinking` turns on DeepSeek's thinking mode.

## The web page

Once the backend is running, open <http://127.0.0.1:8000/>. The page is three files in `web/`, in plain HTML, CSS and JavaScript with no build step. The backend serves them at `/`, so the page and the API share one origin and need no CORS settings.

- **Adding photos:** click 图片 (photo) or drag a photo onto the page, up to two for each question. The browser checks the type (JPEG, PNG) and the size (15 MB) first, and the backend checks again.
- **Asking:** Enter sends, Shift+Enter starts a new line. Enter pressed while choosing characters in an input method does not send.
- **Steps:** under each question you see which tools ran, their main arguments and a one-line result. The full arguments and results are folded. The marked photo appears next to the answer, and clicking any thumbnail shows it large on the right.
- **Reloading:** the browser remembers the conversation, so it is still there after a reload. If you reload while an answer is being written, the backend finishes it and it appears in full. Conversations are gone once the backend restarts.
- **Errors:** the page explains, in Chinese, when the last question is still being answered, a photo cannot be used, the models cannot be reached or the backend fails.

## HTTP API

`python scripts/rsask.py up` starts the backend. To start only the backend, open the tunnel and start the models first, then run `fastapi dev backend/app.py` or `uvicorn backend.app:app --port 8000`. <http://127.0.0.1:8000/docs> lists every endpoint and the fields of every step.

| Endpoint | What it does | On success | On error |
| --- | --- | --- | --- |
| `POST /images` | Uploads one photo in the form field `file` | 200, `{image_id, width, height}` | 413 over 15 MB (15,000,000 bytes, the most the model services take); 400 not an image, or over 4096×4096 pixels; 415 not a JPEG or PNG |
| `GET /images/{image_id}` | Returns the photo | The photo | 404 |
| `GET /overlays/{overlay_id}` | Returns a marked photo; the id is `data.overlay_id` of a `tool_result` | PNG | 404 |
| `POST /sessions` | Starts a conversation | 201, `{session_id}` | — |
| `GET /sessions/{session_id}` | Returns the conversation so far | 200, `{steps, running}` | 404 nothing asked in it yet; 422 malformed id |
| `POST /sessions/{session_id}/messages` | Asks a question; the body is `{"text": "...", "image_ids": [...]}` with up to two photos | 200, the steps one by one over SSE | 409 the last question is still being answered; 404 no such photo; 422 malformed body |
| `GET /health` | Says whether the backend is up and lists the tools | 200, `{status, tools}` | — |
| `GET /` | The web page, from `web/` | 200, HTML | — |

In each event, `event:` is the step's `type` and `data:` is the step as JSON. Chinese text is not escaped.

| `type` | When | Fields |
| --- | --- | --- |
| `tool_call` | The language model calls a tool | `id`, `name`, `args` |
| `tool_result` | The tool has returned | `id` (the same as its `tool_call`), `name`, `status` (`success` or `error`), `text` (what the language model sees), `data` (the structured result, such as `result_id`, `count` or `overlay_id`; `null` after an error) |
| `text` | The language model says something | `text`; `final` is `true` for the answer and `false` for what it says before calling a tool |
| `done` | The question is answered; always the last event | `seconds`, `llm_calls`, `input_tokens`, `cached_tokens`, `output_tokens` |
| `error` | Something failed after the stream began; the stream then ends without `done` | `error` (`too_many_steps`, `model_error`, `tool_server_down`, `internal_error`), `message` |

- `steps` in a conversation holds the same steps, with a `question` (`text`, `image_ids`) in front of each question's steps. `/docs` also lists `thinking`, which only the command line's thinking mode produces.
- If the client disconnects halfway, the question is still answered and saved. It is done when `running` in `GET /sessions/{session_id}` turns `false`.
- Conversations live in the backend's memory and are gone once it restarts.

An example; you can paste all three lines at once, and the first two keep the ids in variables:

```bash
IMAGE=$(curl -s -F file=@path/to/image.jpg http://127.0.0.1:8000/images | python -c 'import json, sys; print(json.load(sys.stdin)["image_id"])')
SESSION=$(curl -s -X POST http://127.0.0.1:8000/sessions | python -c 'import json, sys; print(json.load(sys.stdin)["session_id"])')
curl -N http://127.0.0.1:8000/sessions/$SESSION/messages -H 'Content-Type: application/json' -d '{"text": "How many airplanes are in the picture?", "image_ids": ["'$IMAGE'"]}'
```

## Model services

`python scripts/rsask.py up` and `down` are usually enough. On the GPU machine you can also run `bash services/ctl.sh start`, `stop` or `status`. Each service gets a window in the tmux session `rsask`, and its output is appended to `outputs/logs/sam3.log` or `outputs/logs/remotesam.log`. Environment variables set the GPUs, the ports and where conda is; the top of the script lists them.

Here is how to do the same by hand. The services have no login and listen only on 127.0.0.1. Start them in the project folder, inside tmux:

| Service | conda environment | Command |
| --- | --- | --- |
| SAM 3: `POST /detect` | `sam3` | `CUDA_VISIBLE_DEVICES=0 uvicorn services.sam3.app:app --host 127.0.0.1 --port 8101` |
| RemoteSAM: `POST /ground` | `remotesam` | `CUDA_VISIBLE_DEVICES=1 uvicorn services.remotesam.app:app --host 127.0.0.1 --port 8102` |

Your computer reaches them through an SSH tunnel:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8101:127.0.0.1:8101 -L 127.0.0.1:8102:127.0.0.1:8102 <gpu-machine>
```

Keep the 127.0.0.1 in front of each port. With it, ssh stops with an error if the port is taken. Without it, ssh carries on once it has the IPv6 address `::1`, while 127.0.0.1 may belong to another program, such as VS Code's automatic port forwarding. If that happens, turn off `remote.autoForwardPorts` in VS Code.

## Evaluation

This compares RSAsk with Earth-Agent on the RGB questions of [Earth-Bench](https://huggingface.co/datasets/Sssunset/Earth-Bench), the question set from the Earth-Agent paper. Of the 60 RGB questions, 14 are about change detection, which RSAsk has no tool for. That leaves 46 multiple-choice questions. Each one gets a new conversation with RSAsk's own system prompt and tools. A note after the question asks for the answer to end with `<Answer>X<Answer>`.

**Data** goes under `data/`, which Git ignores, and every version is fixed. Install the download tool first: `conda install -n rsask -c conda-forge --override-channels huggingface_hub`. The images come from Hugging Face:

```bash
for n in $(seq 189 248); do hf download Sssunset/Earth-Bench --repo-type dataset --revision 49ce6b784c038b63b0817cbfa8211eb053b47e37 --include "question$n/*" --exclude "*.DS_Store" --local-dir data/earth_bench/images; done
```

The questions, both answer keys and Earth-Agent's answers come from its repository:

```bash
BASE=https://raw.githubusercontent.com/opendatalab/Earth-Agent/ca1dfaef750654331308a434966d307f1728fd90
curl -L --create-dirs -o data/earth_bench/question.json $BASE/benchmark/question.json
curl -L -o data/earth_bench/extracted_tool_calls_GT.json $BASE/extracted_tool_calls_GT.json
curl -L --create-dirs -o data/earth_bench/deepseek-V3_1_AP/results_summary.json $BASE/evaluate_langchain/deepseek-V3_1_AP/results_summary.json
curl -L -o data/earth_bench/deepseek-V3_1_AP/results_summary_polished.json $BASE/evaluate_langchain/deepseek-V3_1_AP/results_summary_polished.json
```

**Run it** in the project folder, with the models and the tunnel up (`python scripts/rsask.py up --no-browser`):

```bash
python -m eval.earth_bench --out outputs/eval/run1.jsonl
```

- Each answered question adds one JSONL line: the answer, the letter taken from it, every step with `t` (seconds since the question), the time and the tokens. Each start adds a line with the time, the commit and whether there were uncommitted changes.
- If it stops, run the same command again; answered questions are skipped. `--only 190,233` runs just those questions.
- If the models cannot be reached, it stops without saving that question. A question that takes more than 50 steps, or fails because of a DeepSeek error, counts as FAIL and stays in the total.
- One run takes about 6 minutes. Do three and report the mean and the range.

**Score it:**

```bash
python -m eval.score outputs/eval/run1.jsonl outputs/eval/run2.jsonl outputs/eval/run3.jsonl
```

- It prints how many questions each run got right by type, with the mean and the range, next to Earth-Agent's.
- Both agents are scored by the same rules. Letters are taken as in the authors' `evaluate/end_to_end.py`, from the raw answers rather than the ones polished by GPT-4o. The answer key is `question.json`. A separate row covers the 26 questions where both answer keys agree.
- `--original` first shows how Earth-Agent's score moves, step by step, from the official rules (59 questions, polished answers, the key in `extracted_tool_calls_GT.json`) to the rules above.

**See how each question went:** `python -m eval.show outputs/eval/run1.jsonl --wrong` shows only the wrong answers, and `--only 233` shows one question.

## Tests

```bash
python -m pytest tests -q
```

The tests need no GPU, no model weights and no API key. The two files that need PyTorch are skipped where it is missing, and so are the tests that need the evaluation data.
