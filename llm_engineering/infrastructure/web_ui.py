"""The chat page served at GET / by the RAG API.

One self-contained HTML page (no build step, no external scripts): it calls POST /rag on the same origin,
turns the [n] citations into links to the source cards, and shows how long the answer took. Kept as a Python
string so the Modal image, which only copies Python sources, ships it without extra configuration.
"""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Twin RAG: ask the LLM engineering articles</title>
<style>
  :root {
    --bg: #f7f7f5; --card: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e4e4df;
    --accent: #2f5bd3; --accent-soft: #e8eefc; --error: #b42318; --error-soft: #fdecea;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #141413; --card: #1e1e1c; --text: #ececea; --muted: #9a9a94; --line: #2e2e2b;
      --accent: #7c9cf0; --accent-soft: #1f2840; --error: #f08a80; --error-soft: #3a1d1a;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  main { max-width: 760px; margin: 0 auto; padding: 40px 20px 80px; }
  header h1 { font-size: 1.6rem; margin: 0 0 6px; letter-spacing: -0.01em; }
  header p { margin: 0; color: var(--muted); }
  .pills { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 0; padding: 0; list-style: none; }
  .pills li { font-size: 0.8rem; color: var(--muted); border: 1px solid var(--line); border-radius: 999px; padding: 2px 10px; }
  form { margin-top: 28px; display: flex; gap: 10px; }
  textarea {
    flex: 1; resize: vertical; min-height: 52px; max-height: 200px; padding: 13px 14px;
    font: inherit; color: var(--text); background: var(--card);
    border: 1px solid var(--line); border-radius: 12px;
  }
  textarea:focus, button:focus-visible, .chip:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  button[type=submit] {
    padding: 0 22px; font: inherit; font-weight: 600; color: #fff; background: var(--accent);
    border: 0; border-radius: 12px; cursor: pointer;
  }
  button[disabled] { opacity: 0.55; cursor: wait; }
  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .chip {
    font: inherit; font-size: 0.85rem; color: var(--accent); background: var(--accent-soft);
    border: 0; border-radius: 999px; padding: 5px 12px; cursor: pointer;
  }
  .status { margin-top: 22px; color: var(--muted); font-size: 0.9rem; min-height: 1.4em; }
  .card { margin-top: 14px; background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 20px 22px; }
  .card h2 { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin: 0 0 10px; }
  .question { font-weight: 600; margin: 0 0 12px; }
  .answer { white-space: pre-wrap; margin: 0; }
  .cite {
    display: inline-block; min-width: 1.4em; padding: 0 4px; margin: 0 1px; font-size: 0.75em; font-weight: 600;
    line-height: 1.5; text-align: center; vertical-align: super; color: var(--accent); background: var(--accent-soft);
    border-radius: 6px; text-decoration: none;
  }
  .sources { list-style: none; margin: 0; padding: 0; }
  .sources li { display: flex; gap: 12px; padding: 10px 0; border-top: 1px solid var(--line); }
  .sources li:first-child { border-top: 0; padding-top: 0; }
  .sources li:target { background: var(--accent-soft); border-radius: 8px; }
  .num { flex: none; font-weight: 700; color: var(--accent); width: 2em; }
  .sources a { color: var(--text); word-break: break-all; }
  .meta { color: var(--muted); font-size: 0.85rem; }
  .error { color: var(--error); background: var(--error-soft); border-color: transparent; }
  footer { margin-top: 40px; color: var(--muted); font-size: 0.85rem; }
  footer a { color: var(--muted); }
  .spinner {
    display: inline-block; width: 12px; height: 12px; margin-right: 8px; vertical-align: -1px;
    border: 2px solid var(--line); border-top-color: var(--accent); border-radius: 50%; animation: spin 0.8s linear infinite;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (max-width: 560px) { form { flex-direction: column; } button[type=submit] { padding: 12px; } }
</style>
</head>
<body>
<main>
  <header>
    <h1>Ask the LLM engineering articles</h1>
    <p>A production RAG system: every answer is built only from retrieved articles and cites its sources.</p>
    <ul class="pills" aria-label="How it works">
      <li>Hybrid search: BM25 + dense (RRF)</li>
      <li>Cross-encoder reranking</li>
      <li>Self-query + query expansion</li>
      <li>Prompt-injection defence</li>
      <li>Groq gpt-oss-120b</li>
    </ul>
  </header>

  <form id="ask">
    <textarea id="q" name="query" maxlength="1000" required aria-label="Your question"
      placeholder="Ask about RAG, fine-tuning, LLMOps... (Enter to send, Shift+Enter for a new line)"></textarea>
    <button type="submit" id="send">Ask</button>
  </form>
  <div class="chips" aria-label="Example questions">
    <button class="chip" type="button">What is query expansion in RAG?</button>
    <button class="chip" type="button">How does hybrid search work?</button>
    <button class="chip" type="button">Why use a reranker after retrieval?</button>
    <button class="chip" type="button">What is the difference between SFT and DPO?</button>
  </div>

  <div class="status" id="status" role="status" aria-live="polite"></div>
  <div id="result"></div>

  <footer>
    API docs: <a href="/docs">/docs</a> ·
    Code: <a href="https://github.com/ahmed-elsayed1611/Twin_project">github.com/ahmed-elsayed1611/Twin_project</a><br>
    The first question after a quiet period can take up to a minute while the server starts.
  </footer>
</main>

<script>
const form = document.getElementById("ask");
const input = document.getElementById("q");
const send = document.getElementById("send");
const statusBox = document.getElementById("status");
const result = document.getElementById("result");

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  for (const c of [].concat(children)) node.append(c);
  return node;
}

// Builds the answer as DOM nodes, never as HTML, so nothing the model writes can run in the page.
function answerWithCitations(text, ids) {
  const p = el("p", { class: "answer" });
  let last = 0;
  for (const m of text.matchAll(/\\[(\\d+)\\]/g)) {
    p.append(text.slice(last, m.index));
    const n = m[1];
    p.append(ids.has(Number(n)) ? el("a", { class: "cite", href: "#src-" + n, title: "Source " + n }, n) : m[0]);
    last = m.index + m[0].length;
  }
  p.append(text.slice(last));
  return p;
}

function safeLink(url) {
  try { const u = new URL(url); return u.protocol === "https:" || u.protocol === "http:" ? u.href : null; }
  catch { return null; }
}

function render(question, data, seconds) {
  const ids = new Set((data.sources || []).map(s => s.id));
  const answerCard = el("section", { class: "card" }, [
    el("h2", {}, "Answer"),
    el("p", { class: "question" }, question),
    answerWithCitations(data.answer || "", ids),
    el("p", { class: "meta" }, "Answered in " + seconds.toFixed(1) + " s"),
  ]);
  const list = el("ol", { class: "sources" });
  for (const s of data.sources || []) {
    const href = safeLink(s.link);
    list.append(el("li", { id: "src-" + s.id }, [
      el("span", { class: "num" }, "[" + s.id + "]"),
      el("div", {}, [
        el("div", {}, href ? el("a", { href, target: "_blank", rel: "noopener noreferrer" }, s.link) : (s.link || "")),
        el("div", { class: "meta" }, [s.author, s.platform].filter(Boolean).join(" · ")),
      ]),
    ]));
  }
  result.replaceChildren(answerCard);
  if (list.children.length) result.append(el("section", { class: "card" }, [el("h2", {}, "Sources"), list]));
}

function showError(message) {
  result.replaceChildren(el("section", { class: "card error", role: "alert" }, message));
}

async function ask(question) {
  send.disabled = true;
  input.disabled = true;
  const started = performance.now();
  const spinner = el("span", { class: "spinner", "aria-hidden": "true" });
  const label = el("span", {}, "Searching the articles...");
  statusBox.replaceChildren(spinner, label);
  const timer = setInterval(() => {
    const s = (performance.now() - started) / 1000;
    label.textContent = s > 15 ? "Still working (" + s.toFixed(0) + " s): the server may be waking up..." : "Searching the articles... " + s.toFixed(0) + " s";
  }, 1000);
  try {
    const res = await fetch("/rag", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: question }),
    });
    const seconds = (performance.now() - started) / 1000;
    if (res.status === 429) {
      const wait = res.headers.get("Retry-After");
      showError("Too many questions in a minute. Please wait" + (wait ? " " + wait + " s" : " a moment") + " and try again.");
    } else if (res.status === 504) {
      showError("The language model took too long to answer. Please try again.");
    } else if (!res.ok) {
      showError("Something went wrong on the server (HTTP " + res.status + "). Please try again.");
    } else {
      render(question, await res.json(), seconds);
    }
  } catch {
    showError("Could not reach the server. Check your connection and try again.");
  } finally {
    clearInterval(timer);
    statusBox.replaceChildren();
    send.disabled = false;
    input.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (question) ask(question);
});
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});
for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => { input.value = chip.textContent; form.requestSubmit(); });
}
</script>
</body>
</html>
"""


# The private twin chat page (GET /twin). Not linked from PAGE. The page itself holds nothing secret: every message
# goes to POST /reply with the owner's key, which is kept in sessionStorage (gone when the tab closes), never in
# the URL or localStorage. Replies are added as DOM text, never as HTML.
TWIN_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>Twin (private)</title>
<style>
  :root {
    --bg: #f7f7f5; --card: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e4e4df;
    --accent: #2f5bd3; --accent-soft: #e8eefc; --error: #b42318; --error-soft: #fdecea;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #141413; --card: #1e1e1c; --text: #ececea; --muted: #9a9a94; --line: #2e2e2b;
      --accent: #7c9cf0; --accent-soft: #1f2840; --error: #f08a80; --error-soft: #3a1d1a;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 640px; margin: 0 auto; padding: 32px 20px 60px; }
  h1 { font-size: 1.4rem; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 20px; font-size: 0.9rem; }
  .row { display: flex; gap: 10px; }
  input, textarea {
    flex: 1; font: inherit; color: var(--text); background: var(--card);
    border: 1px solid var(--line); border-radius: 12px; padding: 12px 14px;
  }
  textarea { resize: none; min-height: 48px; }
  button {
    font: inherit; font-weight: 600; color: #fff; background: var(--accent); border: 0; border-radius: 12px;
    padding: 0 18px; cursor: pointer;
  }
  button.ghost { color: var(--muted); background: transparent; font-weight: 400; padding: 0 6px; }
  button[disabled] { opacity: 0.55; cursor: wait; }
  input:focus, textarea:focus, button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  #chat { display: flex; flex-direction: column; gap: 10px; margin: 20px 0; min-height: 120px; }
  .msg { max-width: 80%; padding: 9px 14px; border-radius: 16px; white-space: pre-wrap; unicode-bidi: plaintext; }
  .me { align-self: flex-end; background: var(--accent); color: #fff; border-bottom-right-radius: 4px; }
  .twin { align-self: flex-start; background: var(--card); border: 1px solid var(--line); border-bottom-left-radius: 4px; }
  .meta { color: var(--muted); font-size: 0.75rem; margin-top: 2px; }
  .error { align-self: stretch; color: var(--error); background: var(--error-soft); border-radius: 10px; padding: 9px 14px; }
  .status { color: var(--muted); font-size: 0.85rem; min-height: 1.4em; }
  [hidden] { display: none !important; }
</style>
</head>
<body>
<main>
  <h1>Twin</h1>
  <p class="sub">My fine-tuned Egyptian-Arabic chat model (NileChat-3B, LoRA SFT + DPO). Private: needs the owner's key.</p>

  <form id="keyForm" class="row">
    <input id="key" type="password" autocomplete="off" placeholder="Owner key" aria-label="Owner key" required>
    <button type="submit">Unlock</button>
  </form>

  <section id="chatBox" hidden>
    <div id="chat" aria-live="polite"></div>
    <div class="status" id="status" role="status"></div>
    <form id="msgForm" class="row">
      <textarea id="msg" dir="auto" maxlength="500" required aria-label="Message" placeholder="اكتب رسالة..."></textarea>
      <button type="submit" id="send">Send</button>
    </form>
    <button class="ghost" type="button" id="lock">Lock (forget key)</button>
  </section>
</main>

<script>
const KEY = "twin-key";
// The chat so far, sent along so the twin knows what came before. Only in this page's memory: a reload, closing the
// tab or Lock forgets it. The server picks how many of these turns the twin sees.
const MAX_TURNS = 20;
let turns = [];
const keyForm = document.getElementById("keyForm");
const chatBox = document.getElementById("chatBox");
const chat = document.getElementById("chat");
const statusBox = document.getElementById("status");
const msgForm = document.getElementById("msgForm");
const msg = document.getElementById("msg");
const send = document.getElementById("send");

function show(unlocked) {
  keyForm.hidden = unlocked;
  chatBox.hidden = !unlocked;
  (unlocked ? msg : document.getElementById("key")).focus();
}

function bubble(cls, text, meta) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.setAttribute("dir", "auto");
  div.textContent = text;
  if (meta) {
    const m = document.createElement("div");
    m.className = "meta";
    m.textContent = meta;
    div.append(m);
  }
  chat.append(div);
  div.scrollIntoView({ block: "end" });
}

function error(text) {
  const div = document.createElement("div");
  div.className = "error";
  div.setAttribute("role", "alert");
  div.textContent = text;
  chat.append(div);
}

keyForm.addEventListener("submit", (e) => {
  e.preventDefault();
  sessionStorage.setItem(KEY, document.getElementById("key").value.trim());
  document.getElementById("key").value = "";
  show(true);
});

document.getElementById("lock").addEventListener("click", () => {
  sessionStorage.removeItem(KEY);
  turns = [];
  chat.replaceChildren();
  show(false);
});

async function talk(text) {
  const current = turns;  // Lock replaces the list, so a reply that arrives after it belongs to a forgotten chat
  send.disabled = true;
  const started = performance.now();
  const timer = setInterval(() => {
    const s = (performance.now() - started) / 1000;
    statusBox.textContent = s > 10
      ? "Waking up the GPU (" + s.toFixed(0) + " s). The first reply after a quiet period takes 30-90 s..."
      : "Typing... " + s.toFixed(0) + " s";
  }, 1000);
  try {
    const res = await fetch("/reply", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-API-Key": sessionStorage.getItem(KEY) || "" },
      body: JSON.stringify({ message: text, history: turns.slice(-MAX_TURNS) }),
    });
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    if (current !== turns) return;
    if (res.status === 401) {
      sessionStorage.removeItem(KEY);
      error("Wrong key. Unlock again.");
      show(false);
    } else if (res.status === 503) {
      error("The twin is switched off on the server (no key is configured).");
    } else if (res.status === 429) {
      const wait = res.headers.get("Retry-After");
      error("Too many messages in a minute. Wait" + (wait ? " " + wait + " s" : " a moment") + ".");
    } else if (res.status === 504) {
      error("The model took too long. Try again: the GPU should be awake now.");
    } else if (!res.ok) {
      error("Server error (HTTP " + res.status + "). Try again.");
    } else {
      const data = await res.json();
      if (current !== turns) return;
      const reply = data.reply || "";
      bubble("twin", reply, seconds + " s");
      // Only answered messages count: one that failed never reached the twin.
      turns.push({ role: "user", content: text }, { role: "assistant", content: reply });
    }
  } catch {
    error("Could not reach the server.");
  } finally {
    clearInterval(timer);
    statusBox.textContent = "";
    send.disabled = false;
    msg.focus();
  }
}

msgForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = msg.value.trim();
  if (!text || send.disabled) return;  // one message at a time, or the turns would mix
  bubble("me", text);
  msg.value = "";
  talk(text);
});
msg.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); msgForm.requestSubmit(); }
});

show(Boolean(sessionStorage.getItem(KEY)));
</script>
</body>
</html>
"""
