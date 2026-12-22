// RSAsk web page: upload images, ask in Chinese, and watch each step of the answer
// arrive. Written by Claude (AI) in week 5; the backend's interface is in
// docs/guide.md ("HTTP API"). Plain JavaScript with no build step: the backend serves
// this folder at "/".
//
// 1. Reading the event stream   2. Drawing one step   3. Asking
// 4. Restoring after a reload   5. Uploads            6. Page setup

const MAX_IMAGES = 2; // the backend takes at most two image ids per question
const MAX_BYTES = 15_000_000; // its upload limit, the model services'; above it, 413
const IMAGE_TYPES = ["image/jpeg", "image/png"];
const SESSION_KEY = "rsask.session"; // keeps the session id through a reload
const POLL_MS = 1000;

const TOOL_NAMES = {
  detect_objects: "检测",
  ground_object: "按描述定位",
  box_geometry: "几何量算",
  draw_overlay: "画叠加图",
  ask_image: "看图问答",
};

// detect_objects' reliability levels (tools/categories.py)
const RELIABILITY = {
  count: "计数可靠",
  presence: "只能判断有没有和大概位置，个数不可靠",
  unreliable: "常漏检，没找到不等于没有",
  unverified: "没在遥感图上测过",
};

// The error step's codes (agent/steps.py)
const RUN_ERRORS = {
  too_many_steps: "步骤太多，停下了；可以换个问法接着问。",
  model_error: "大模型接口出错，稍后再试。",
  tool_server_down: "工具服务断了，要重启后端。",
  internal_error: "后端出错，看后端终端的日志。",
};

const $ = (id) => document.getElementById(id);
const page = {
  conversation: $("conversation"),
  empty: $("empty"),
  composer: $("composer"),
  notice: $("notice"),
  attachments: $("attachments"),
  file: $("file"),
  question: $("question"),
  send: $("send"),
  health: $("health"),
  newSession: $("new-session"),
  big: $("big"),
  bigCaption: $("big-caption"),
  drop: $("drop"),
};

const state = {
  session: null, // this page's session id, also kept in localStorage
  generation: 0, // goes up on "新对话", so whatever the old session still draws is dropped
  busy: false, // a question is being answered
  uploading: 0, // uploads still on the way
  attached: [], // images for the next question: { id, name }
  abort: null, // stops reading the current answer's stream
};

// ---- 1. Reading the event stream -------------------------------------------------
// The same steps as the console snippet in week 5, step 1. The backend ends each line
// with "\n" and each event with an empty line (fastapi/sse.py). Lines starting with
// ":" are keep-alive comments and "event:" repeats the step's type, so only "data:"
// lines count.

async function readSteps(response, onStep) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder(); // one decoder for the whole stream
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    // A chunk is not an event: it can end inside an event, or inside a character.
    // stream: true keeps half a character for the next chunk.
    buffer += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, cut); // one whole event
      buffer = buffer.slice(cut + 2);
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data: "))
        .map((line) => line.slice(6))
        .join("\n");
      if (data) onStep(JSON.parse(data));
    }
  }
}

// ---- 2. Drawing one step -----------------------------------------------------------
// Live answers and restored history both go through drawStep, so they look the same.
// Whatever the model or a tool wrote is set as text (textContent), never as HTML: it
// can repeat what an image or a user wrote, such as <img src=x onerror=...>.

function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

// The model's **bold** and `code`, built from text nodes; CSS keeps the line breaks.
function richText(text) {
  const box = el("div", "rich");
  for (const part of text.split(/(\*\*[^*\n]+\*\*|`[^`\n]+`)/)) {
    if (/^\*\*[^*\n]+\*\*$/.test(part)) box.append(el("strong", "", part.slice(2, -2)));
    else if (/^`[^`\n]+`$/.test(part)) box.append(el("code", "", part.slice(1, -1)));
    else if (part) box.append(document.createTextNode(part));
  }
  return box;
}

function thumb(src, caption) {
  const image = el("img", "thumb");
  image.src = src;
  image.alt = caption;
  image.title = caption;
  image.addEventListener("click", () => showBig(src, caption));
  return image;
}

function showBig(src, caption) {
  page.big.src = src;
  page.big.alt = caption;
  page.big.hidden = false;
  page.bigCaption.textContent = caption;
}

function folded(label, text) {
  const box = el("details", "folded");
  box.append(el("summary", "", label), el("pre", "", text));
  return box;
}

// One question and everything that answers it.
function newTurn(question) {
  page.empty.hidden = true;
  const turn = {
    node: el("article", "turn"),
    steps: el("details", "steps"),
    title: el("summary", "", "步骤"),
    list: el("ol", "step-list"),
    answer: el("div", "answer"),
    overlays: el("div", "thumbs"),
    status: el("p", "status"),
    calls: new Map(), // tool call id -> its item in the list, where the result goes
  };
  const asked = el("div", "question");
  asked.append(el("p", "question-text", question.text));
  if (question.image_ids.length) {
    const row = el("div", "thumbs");
    for (const id of question.image_ids) row.append(thumb(`/images/${id}`, `原图 ${id}`));
    asked.append(row);
  }
  turn.steps.open = true;
  turn.steps.hidden = true; // until its first step
  turn.steps.append(turn.title, turn.list);
  turn.node.append(asked, turn.steps, turn.answer, turn.overlays, turn.status);
  page.conversation.append(turn.node);
  return turn;
}

function addItem(turn, kind, label, text = "") {
  const item = el("li", kind);
  item.append(el("span", "label", label));
  if (text) item.append(el("span", "", text));
  turn.list.append(item);
  turn.steps.hidden = false;
  turn.title.textContent = `步骤（${turn.list.children.length}）`;
  return item;
}

function drawStep(turn, step) {
  switch (step.type) {
    case "thinking": // only the command line's thinking mode makes these
      addItem(turn, "note", "思考", step.text);
      break;
    case "text":
      if (step.final) turn.answer.append(richText(step.text));
      else addItem(turn, "note", "说明", step.text); // said before calling tools
      break;
    case "tool_call": {
      const name = TOOL_NAMES[step.name] ?? step.name;
      const item = addItem(turn, "call", name, mainArgument(step));
      item.append(folded("参数", JSON.stringify(step.args, null, 2)));
      turn.calls.set(step.id, item);
      break;
    }
    case "tool_result":
      drawResult(turn, step);
      break;
    case "done":
      turn.status.textContent = usage(step);
      break;
    case "error":
      drawFailure(turn, RUN_ERRORS[step.error] ?? "出错了。", step.message);
      break;
  }
  page.conversation.scrollTop = page.conversation.scrollHeight;
}

function mainArgument({ name, args }) {
  if (name === "detect_objects") return args.category;
  if (name === "ground_object") return args.description;
  if (name === "ask_image") return args.question;
  if (!args.result_id) return "";
  const which = args.indices?.length ? `，编号 ${args.indices.join("、")}` : "";
  return `${args.result_id}${which}`;
}

function drawResult(turn, step) {
  const name = TOOL_NAMES[step.name] ?? step.name;
  const item = turn.calls.get(step.id) ?? addItem(turn, "call", name);
  if (step.status !== "success") {
    item.append(el("div", "result failed", `失败：${step.text}`));
    return;
  }
  const data = dataOf(step);
  const summary = summarize(step.name, data, step.text);
  item.append(el("div", "result", summary), folded("完整结果", step.text));
  const overlayId = data?.overlay_id;
  if (step.name === "draw_overlay" && overlayId) {
    const src = `/overlays/${overlayId}`;
    const caption = `叠加图 ${overlayId}，画了 ${data.count} 个`;
    item.append(thumb(src, caption));
    turn.overlays.append(thumb(src, caption)); // next to the answer as well
    showBig(src, caption); // the newest overlay goes to the big view
  }
}

// The structured result (docs/guide.md, "HTTP API": tool_result's data). A tool that
// sends none still sends the same JSON as text, which is what the model reads.
function dataOf(step) {
  if (step.data) return step.data;
  try {
    const parsed = JSON.parse(step.text);
    return parsed && typeof parsed === "object" ? parsed : null;
  } catch {
    return null; // plain text, such as ask_image's answer
  }
}

// One line per tool, from its structured result.
function summarize(name, data, text) {
  if (!data) return text.split("\n")[0];
  switch (name) {
    case "detect_objects": {
      const reliability = RELIABILITY[data.reliability] ?? data.reliability_meaning;
      return `${data.category}：${data.count} 个（${reliability}）`;
    }
    case "ground_object":
      return data.found
        ? `“${data.description}”：找到 ${data.regions.length} 处`
        : `“${data.description}”：没找到`;
    case "box_geometry": {
      const parts = [`${data.count} 个目标`];
      if (data.largest) {
        parts.push(`最大是 ${data.largest.index} 号，${data.largest.area} ${data.area_unit}`);
      }
      if (data.farthest) {
        const [a, b] = data.farthest.indices;
        parts.push(`最远是 ${a} 号和 ${b} 号，${data.farthest.distance} ${data.distance_unit}`);
      }
      return parts.join("；");
    }
    case "draw_overlay":
      return `画了 ${data.count} 个`;
    case "ask_image":
      return data.result;
    default:
      return text.split("\n")[0];
  }
}

function usage(done) {
  const tokens = `输入 ${done.input_tokens}（缓存 ${done.cached_tokens}）· 输出 ${done.output_tokens}`;
  return `${done.seconds} 秒 · ${done.llm_calls} 次模型调用 · ${tokens}`;
}

function drawFailure(turn, message, detail) {
  const box = el("div", "failure");
  box.append(el("strong", "", message));
  if (detail) box.append(el("span", "", detail));
  turn.answer.append(box);
}

// ---- 3. Asking ---------------------------------------------------------------------
// POST with a JSON body, so the browser's EventSource (GET only) cannot be used: fetch
// sends it and readSteps reads the answer. Every 4xx comes before the stream starts.

async function ask(text) {
  const generation = state.generation;
  const imageIds = state.attached.map((image) => image.id);
  state.abort = new AbortController();
  setBusy(true);
  let response;
  try {
    response = await fetch(`/sessions/${state.session}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, image_ids: imageIds }),
      signal: state.abort.signal,
    });
  } catch {
    if (generation === state.generation) {
      notify("后端连不上，看看后端起了没有。");
      setBusy(false);
      checkHealth();
    }
    return;
  }
  if (!response.ok) {
    // Refused (409, 404, 422): nothing was asked, so the text and images stay put.
    notify(await refusal(response));
    setBusy(false);
    return;
  }
  page.question.value = "";
  clearAttached();
  const turn = newTurn({ text, image_ids: imageIds });
  let finished = false;
  try {
    await readSteps(response, (step) => {
      drawStep(turn, step);
      finished ||= step.type === "done" || step.type === "error";
    });
  } catch {
    // The connection dropped, or "新对话" stopped the reading. Either way the backend
    // answers on in the background (week 4).
  }
  if (generation !== state.generation) return; // the page moved to a new session
  if (!finished) {
    turn.status.textContent = "连接断了；后端还在答的话，答完会显示在这里…";
    await waitUntilDone(generation);
  }
  if (generation === state.generation) setBusy(false);
}

async function refusal(response) {
  const detail = await detailOf(response);
  if (response.status === 409) {
    return "上一问还在答（也可能是另一个标签页在问），等它答完再问。";
  }
  if (response.status === 404) return `图片不在了：${detail}`;
  if (response.status === 422) return `请求的格式不对：${detail}`;
  return `出错了（${response.status}）：${detail}`;
}

// FastAPI puts a message in "detail": a string, or a list of field errors for 422.
async function detailOf(response) {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map((error) => error.msg).join("；");
  } catch {
    // not JSON
  }
  return response.statusText;
}

// ---- 4. Restoring after a reload ---------------------------------------------------
// GET /sessions/{id} gives every step so far. 404 means nothing was asked yet (POST
// /sessions stores nothing) or the backend restarted and lost the sessions it keeps in
// memory. A question still running goes on in the background, so the page polls until
// it is done; its steps then appear at once, since the backend cannot resend a stream.

async function restore() {
  const generation = state.generation;
  const history = await fetchHistory();
  if (generation !== state.generation || history === null) return;
  drawHistory(history.steps);
  if (history.running) {
    setBusy(true);
    lastStatus("还在答…答完会整段显示。");
    await waitUntilDone(generation);
    if (generation === state.generation) setBusy(false);
  }
}

async function fetchHistory() {
  const response = await fetch(`/sessions/${state.session}`);
  if (response.status === 404) return null;
  if (!response.ok) throw new Error(`GET /sessions: ${response.status}`);
  return response.json();
}

async function waitUntilDone(generation) {
  for (;;) {
    await sleep(POLL_MS);
    if (generation !== state.generation) return;
    let history;
    try {
      history = await fetchHistory();
    } catch {
      lastStatus("后端连不上，过几秒再查…");
      await sleep(4 * POLL_MS);
      continue;
    }
    if (generation !== state.generation) return;
    if (history === null) {
      clearConversation();
      notify("后端重启过，这个会话没了；接着问会从头开始。");
      return;
    }
    if (!history.running) {
      drawHistory(history.steps);
      return;
    }
  }
}

function drawHistory(steps) {
  clearConversation();
  let turn = null;
  for (const step of steps) {
    if (step.type === "question") turn = newTurn(step);
    else if (turn) drawStep(turn, step);
  }
}

function lastStatus(text) {
  const all = page.conversation.querySelectorAll(".turn .status");
  if (all.length) all[all.length - 1].textContent = text;
  else notify(text);
}

function clearConversation() {
  page.conversation.querySelectorAll(".turn").forEach((node) => node.remove());
  page.empty.hidden = false;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// ---- 5. Uploads --------------------------------------------------------------------
// Checked here only to spare a pointless upload; the backend's checks are the ones
// that count, since anything can call it.

function attach(files) {
  for (const file of files) {
    if (state.attached.length + state.uploading >= MAX_IMAGES) {
      notify(`一问最多 ${MAX_IMAGES} 张图。`);
      return;
    }
    if (!IMAGE_TYPES.includes(file.type)) notify(`只支持 JPEG 和 PNG：${file.name}`);
    else if (file.size > MAX_BYTES) notify(`图片超过 15 MB：${file.name}`);
    else upload(file);
  }
}

async function upload(file) {
  state.uploading += 1;
  updateSend();
  const chip = el("div", "chip uploading", `${file.name} 上传中…`);
  page.attachments.append(chip);
  try {
    const form = new FormData();
    form.append("file", file);
    const response = await fetch("/images", { method: "POST", body: form });
    if (!response.ok) {
      chip.remove();
      notify(await uploadRefusal(response, file.name));
      return;
    }
    const { image_id: id } = await response.json();
    if (state.attached.some((image) => image.id === id)) {
      chip.remove(); // the same bytes give the same id
      notify(`这张图已经加上了：${file.name}`);
      return;
    }
    state.attached.push({ id, name: file.name });
    const caption = `原图 ${id}（${file.name}）`;
    const remove = el("button", "remove", "×");
    remove.type = "button";
    remove.title = "这一问不带这张图";
    remove.addEventListener("click", () => {
      state.attached = state.attached.filter((image) => image.id !== id);
      chip.remove();
    });
    chip.className = "chip";
    chip.textContent = "";
    chip.append(thumb(`/images/${id}`, caption), el("span", "", file.name), remove);
    showBig(`/images/${id}`, caption);
  } catch {
    chip.remove();
    notify(`上传失败，后端连不上：${file.name}`);
  } finally {
    state.uploading -= 1;
    updateSend();
  }
}

async function uploadRefusal(response, name) {
  const detail = await detailOf(response);
  if (response.status === 413) return `图片超过 15 MB：${name}`;
  if (response.status === 415) return `只支持 JPEG 和 PNG：${name}`;
  if (response.status === 400) {
    return `读不出这张图，或者像素超过 4096×4096：${name}（${detail}）`;
  }
  return `上传出错（${response.status}）：${name}（${detail}）`;
}

function clearAttached() {
  state.attached = [];
  page.attachments.querySelectorAll(".chip:not(.uploading)").forEach((chip) => chip.remove());
}

// ---- 6. Page setup -----------------------------------------------------------------

function setBusy(busy) {
  state.busy = busy;
  updateSend();
}

function updateSend() {
  page.send.disabled = state.busy || state.uploading > 0;
  if (state.busy) page.send.textContent = "答题中…";
  else if (state.uploading > 0) page.send.textContent = "上传中…";
  else page.send.textContent = "发送";
}

let noticeTimer = 0;
function notify(text) {
  page.notice.textContent = text;
  page.notice.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => (page.notice.hidden = true), 8000);
}

async function checkHealth() {
  try {
    const { tools } = await (await fetch("/health")).json();
    page.health.textContent = `后端正常 · ${tools.length} 个工具`;
    page.health.title = `${tools.join("、")}（点一下重新检查）`;
    page.health.className = "health ok";
  } catch {
    page.health.textContent = "后端连不上";
    page.health.title = "点一下重新检查";
    page.health.className = "health down";
  }
}

async function newSession() {
  state.generation += 1; // drops whatever the old session still draws
  state.abort?.abort(); // stops reading its stream; the backend answers on regardless
  setBusy(false);
  clearConversation();
  try {
    const response = await fetch("/sessions", { method: "POST" });
    state.session = (await response.json()).session_id;
    localStorage.setItem(SESSION_KEY, state.session);
  } catch {
    notify("后端连不上，开不了新对话。");
  }
}

async function start() {
  checkHealth();
  const saved = localStorage.getItem(SESSION_KEY) ?? "";
  if (!/^[0-9a-f]{32}$/.test(saved)) return newSession();
  state.session = saved;
  try {
    await restore();
  } catch {
    notify("后端连不上，刷新页面再试。");
  }
}

page.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = page.question.value.trim();
  if (!text || page.send.disabled) return;
  if (!state.session) return notify("还没有会话：后端连上以后点“新对话”。");
  ask(text);
});

page.question.addEventListener("keydown", (event) => {
  // Enter sends and Shift+Enter starts a new line. While an input method is composing
  // (typing pinyin), Enter only picks a candidate; Safari reports it as keyCode 229.
  if (event.key !== "Enter" || event.shiftKey) return;
  if (event.isComposing || event.keyCode === 229) return;
  event.preventDefault();
  page.composer.requestSubmit();
});

page.file.addEventListener("change", () => {
  attach([...page.file.files]);
  page.file.value = ""; // so the same file can be picked again
});

page.newSession.addEventListener("click", newSession);
page.health.addEventListener("click", checkHealth);
page.big.addEventListener("click", () => window.open(page.big.src, "_blank"));

// Images dropped anywhere on the page are attached.
let dragDepth = 0; // dragenter and dragleave also fire for every child element
const carriesFiles = (event) => event.dataTransfer?.types.includes("Files");
window.addEventListener("dragenter", (event) => {
  if (!carriesFiles(event)) return;
  dragDepth += 1;
  page.drop.hidden = false;
});
window.addEventListener("dragleave", (event) => {
  if (!carriesFiles(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) page.drop.hidden = true;
});
window.addEventListener("dragover", (event) => {
  if (carriesFiles(event)) event.preventDefault(); // allows the drop
});
window.addEventListener("drop", (event) => {
  if (!carriesFiles(event)) return;
  event.preventDefault(); // or the browser opens the file itself
  dragDepth = 0;
  page.drop.hidden = true;
  attach([...event.dataTransfer.files]);
});

start();
