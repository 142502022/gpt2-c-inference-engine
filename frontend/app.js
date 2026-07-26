// State
let tokens = [];
let stepLog = [];
let lastTopK = [];
let lastTiming = null;
let lastAttention = null;
let generatedCount = 0;
let generatedInBatch = 0;
let promptTokenCount = 0;
let maxNewTokens = 10;
let generationStart = 0;
let heatmapLayout = null;

const $id = id => document.getElementById(id);

const timeline = $id("timeline");
const outputDiv = $id("output");
const topList = $id("topTokens");
const logDiv = $id("log");
const statusMsg = $id("statusMsg");
const canvas = $id("attentionCanvas");
const tooltip = $id("heatmapTooltip");
const headSelect = $id("headSelect");

const toMs = seconds => `${Math.round((seconds || 0) * 1000)} ms`;
const toPct = value => `${((value || 0) * 100).toFixed(2)}%`;

function setStatus(html, cls = "") {
  statusMsg.innerHTML = html;
  statusMsg.className = `card-status ${cls}`;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function printableToken(text) {
  const clean = String(text ?? "").replace(/\n/g, "\\n").replace(/\t/g, "\\t");
  return clean.trim() ? clean : "space";
}

async function fetchStepPreview() {
  const res = await fetch("/step", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tokens: tokens.map(t => t.id) })
  });

  if (!res.ok) throw new Error("step error");
  const data = await res.json();
  lastTopK = data.top_k || [];
  lastTiming = data.timing || null;
  lastAttention = data.attention || null;

  renderTopK(lastTopK);
  renderDistChart(lastTopK);
  renderTiming();
  renderAttention();
  return data;
}

function appendDecidedToken(token, source = "model") {
  if (!token) return;

  tokens.push({ id: token.id, text: token.text });
  generatedCount += 1;
  generatedInBatch += 1;

  const candidate = lastTopK.find(item => item.token === token.id);
  stepLog.push({
    step: stepLog.length + 1,
    text: token.text,
    id: token.id,
    prob: candidate?.prob ?? token.prob ?? 0,
    source,
    timing: lastTiming || { python_time: 0, c_time: 0, total: 0 }
  });

  renderTimeline();
  renderOutput(true);
  renderLog();
  renderTiming();
}

async function generateModelBatch() {
  generatedInBatch = 0;
  topList.innerHTML = '<li class="placeholder">— generating batch —</li>';
  $id("distChart").innerHTML = '<span class="placeholder" style="width:100%;text-align:center;">— generating —</span>';

  while (generatedInBatch < maxNewTokens) {
    setStatus(`<span class="spinner"></span>generating ${generatedInBatch + 1}/${maxNewTokens}…`, "running");
    const data = await fetchStepPreview();
    if (!data.top_k?.length) break;

    appendDecidedToken({
      id: data.next_token,
      text: data.next_text,
      prob: data.top_k[0]?.prob ?? 0
    }, "model");
  }

  setStatus('<span class="spinner"></span>previewing next choice…', "running");
  await fetchStepPreview();
  setStatus(`paused after ${maxNewTokens} tokens · choose next`, "done");
}

async function decideToken(token, source = "user") {
  if (!token) return;
  appendDecidedToken(token, source);

  setStatus('<span class="spinner"></span>previewing next choice…', "running");
  await fetchStepPreview();
  setStatus("manual mode · choose next", "done");
}

function renderOutput(highlightLast = false) {
  outputDiv.innerHTML = "";
  if (!tokens.length) {
    outputDiv.innerHTML = '<span class="placeholder">— awaiting generation —</span>';
    return;
  }

  tokens.forEach((t, index) => {
    const span = document.createElement("span");
    if (highlightLast && index === tokens.length - 1) span.className = "tok-new";
    span.textContent = t.text;
    outputDiv.appendChild(span);
  });

  const generatedLabel = generatedCount === 1 ? "1 generated token" : `${generatedCount} generated tokens`;
  $id("outputMeta").textContent = `${tokens.length} total · ${generatedLabel}`;
}

function renderTimeline() {
  timeline.innerHTML = "";
  if (!tokens.length) {
    timeline.innerHTML = '<span class="placeholder">— tokens appear here —</span>';
    return;
  }

  tokens.forEach((token, index) => {
    const chip = document.createElement("div");
    chip.className = "tok-chip";
    chip.textContent = token.text;

    const generatedIndex = index - promptTokenCount;
    const log = generatedIndex >= 0 ? stepLog[generatedIndex] : null;
    if (log) {
      const tip = document.createElement("span");
      tip.className = "chip-tip";
      tip.textContent = `${log.source} · ${toPct(log.prob)}`;
      chip.appendChild(tip);
    }

    timeline.appendChild(chip);
  });
}

function renderTopK(topk) {
  topList.innerHTML = "";
  if (!topk.length) {
    topList.innerHTML = '<li class="placeholder">— awaiting step —</li>';
    return;
  }

  const max = topk[0]?.prob || 1;
  topk.forEach((item, index) => {
    const li = document.createElement("li");
    li.className = "topk-item";
    li.innerHTML = `
      <span class="topk-rank">${index + 1}</span>
      <span class="topk-word ${index === 0 ? "first" : ""}">"${escapeHtml(printableToken(item.text))}"</span>
      <span class="topk-pct">${toPct(item.prob)}</span>
      <div class="topk-bar-wrap">
        <div class="topk-bar ${index === 0 ? "first" : ""}" style="width:${((item.prob / max) * 100).toFixed(1)}%"></div>
      </div>`;
    li.onclick = () => decideToken({ id: item.token, text: item.text, prob: item.prob }, "user");
    topList.appendChild(li);
  });
}

function renderDistChart(topk) {
  const chart = $id("distChart");
  chart.innerHTML = "";
  if (!topk.length) {
    chart.innerHTML = '<span class="placeholder" style="width:100%;text-align:center;">— no data —</span>';
    return;
  }

  const max = topk[0].prob || 1;
  topk.forEach((item, index) => {
    const col = document.createElement("div");
    col.className = "dist-col";
    const height = Math.max(4, Math.round((item.prob / max) * 78));
    col.innerHTML = `
      <div class="dist-bar ${index === 0 ? "first" : ""}" style="height:${height}px"
           title="${escapeHtml(printableToken(item.text))}: ${toPct(item.prob)}"></div>
      <div class="dist-lbl">${escapeHtml(printableToken(item.text)).substring(0, 7)}</div>`;
    col.onclick = () => decideToken({ id: item.token, text: item.text, prob: item.prob }, "user");
    chart.appendChild(col);
  });
}

function timingTotals() {
  const totals = stepLog.reduce((acc, row) => {
    acc.python += row.timing?.python_time || 0;
    acc.c += row.timing?.c_time || 0;
    acc.engine += row.timing?.total || 0;
    return acc;
  }, { python: 0, c: 0, engine: 0 });

  const count = Math.max(1, stepLog.length);
  const wall = generationStart ? (performance.now() - generationStart) / 1000 : totals.engine;
  return {
    pyAvg: totals.python / count,
    cAvg: totals.c / count,
    total: stepLog.length ? wall : 0,
    pyTotal: totals.python,
    cTotal: totals.c
  };
}

function flashPerfCards() {
  document.querySelectorAll(".perf-cell").forEach(cell => {
    cell.classList.remove("updated");
    void cell.offsetWidth;
    cell.classList.add("updated");
  });
}

function renderTiming() {
  const totals = timingTotals();
  $id("pyTimeVal").textContent = stepLog.length ? `Python (avg): ${toMs(totals.pyAvg)}` : "—";
  $id("cTimeVal").textContent = stepLog.length ? `C Engine (avg): ${toMs(totals.cAvg)}` : "—";
  $id("totalTimeVal").textContent = stepLog.length ? `Total: ${toMs(totals.total)}` : "—";

  const engineTotal = Math.max(totals.pyTotal + totals.cTotal, 0.000001);
  const pyPct = totals.pyTotal ? (totals.pyTotal / engineTotal) * 100 : 0;
  const cPct = totals.cTotal ? (totals.cTotal / engineTotal) * 100 : 0;

  $id("pyBar").style.width = `${pyPct.toFixed(1)}%`;
  $id("cBar").style.width = `${cPct.toFixed(1)}%`;
  $id("totalBar").style.width = stepLog.length ? "100%" : "0%";
  $id("pyBarNum").textContent = stepLog.length ? toMs(totals.pyTotal) : "—";
  $id("cBarNum").textContent = stepLog.length ? toMs(totals.cTotal) : "—";
  $id("totalBarNum").textContent = stepLog.length ? toMs(totals.total) : "—";

  if (stepLog.length) flashPerfCards();
}

function renderLog() {
  logDiv.innerHTML = "";
  if (!stepLog.length) {
    logDiv.innerHTML = '<div class="placeholder" style="text-align:center;padding:14px 0;">— no steps yet —</div>';
    return;
  }

  [...stepLog].reverse().forEach(row => {
    const el = document.createElement("div");
    el.className = "log-row";
    el.innerHTML = `
  <span class="log-step">${row.step}</span>
  <span class="log-word">"${escapeHtml(printableToken(row.text))}"</span>
  <span class="log-id">${row.id}</span>
  <span class="log-time">${toMs(row.timing?.c_time || 0)}</span>
  <span class="log-time">${toMs(row.timing?.python_time || 0)}</span>
  <span class="log-prob">${toPct(row.prob)}</span>`
    logDiv.appendChild(el);
  });
}

function ensureHeadOptions(headCount) {
  const count = Math.max(1, headCount || 1);
  if (headSelect.options.length === count) return;

  const current = Math.min(parseInt(headSelect.value || "0", 10), count - 1);
  headSelect.innerHTML = "";
  for (let i = 0; i < count; i += 1) {
    const option = document.createElement("option");
    option.value = String(i);
    option.textContent = `Head ${i}`;
    headSelect.appendChild(option);
  }
  headSelect.value = String(current);
}

function colorForWeight(value) {
  const stops = [
    [0, 7, 19, 61],
    [0.52, 8, 217, 246],
    [1, 255, 240, 38]
  ];

  const [a, b] = value <= stops[1][0] ? [stops[0], stops[1]] : [stops[1], stops[2]];
  const span = b[0] - a[0];
  const t = span ? (value - a[0]) / span : 0;
  const r = Math.round(a[1] + (b[1] - a[1]) * t);
  const g = Math.round(a[2] + (b[2] - a[2]) * t);
  const bl = Math.round(a[3] + (b[3] - a[3]) * t);
  return `rgb(${r}, ${g}, ${bl})`;
}

function trimLabel(text, max = 7) {
  const label = printableToken(text);
  return label.length > max ? `${label.slice(0, max - 1)}…` : label;
}

function renderAttention() {
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(320, Math.floor(rect.width || canvas.offsetWidth || 640));
  const height = Math.max(260, Math.floor(width * 0.58));
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  canvas.style.height = `${height}px`;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const heads = lastAttention?.heads || [];
  ensureHeadOptions(heads.length || 1);
  const headIndex = Math.min(parseInt(headSelect.value || "0", 10), Math.max(0, heads.length - 1));
  const matrix = heads[headIndex] || [];
  const labels = (lastAttention?.tokens || tokens).map(t => t.text ?? "");
  const size = Math.min(matrix.length, labels.length, 24);

  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  if (size < 2) {
    heatmapLayout = null;
    ctx.fillStyle = "#64748b";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("Attention heatmap appears after at least two tokens.", width / 2, height / 2);
    return;
  }

  const leftPad = Math.min(128, Math.max(72, width * 0.16));
  const topPad = 66;
  const rightPad = 20;
  const bottomPad = 22;
  const gridMaxW = width - leftPad - rightPad;
  const gridMaxH = height - topPad - bottomPad;
  const gap = Math.max(1, Math.floor(Math.min(gridMaxW, gridMaxH) / size * 0.06));
  const cell = Math.floor((Math.min(gridMaxW, gridMaxH) - gap * (size - 1)) / size);
  const gridW = cell * size + gap * (size - 1);
  const gridH = gridW;
  const startX = Math.round(leftPad + (gridMaxW - gridW) / 2);
  const startY = topPad;

  const values = matrix.slice(0, size).flatMap(row => row.slice(0, size));
  const maxValue = Math.max(...values, 0.000001);

  ctx.font = "10px monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";

  for (let row = 0; row < size; row += 1) {
    const y = startY + row * (cell + gap);
    ctx.fillStyle = "#334155";
    ctx.fillText(trimLabel(labels[row]), startX - 9, y + cell / 2);

    for (let col = 0; col < size; col += 1) {
      const x = startX + col * (cell + gap);
      const raw = matrix[row]?.[col] || 0;
      const scaled = raw / maxValue;
      ctx.fillStyle = colorForWeight(Math.max(0, Math.min(1, scaled)));
      ctx.fillRect(x, y, cell, cell);
      ctx.strokeStyle = "rgba(255,255,255,.75)";
      ctx.lineWidth = 1;
      ctx.strokeRect(x + .5, y + .5, cell - 1, cell - 1);
    }
  }

  ctx.save();
  ctx.translate(0, 0);
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#334155";
  for (let col = 0; col < size; col += 1) {
    const x = startX + col * (cell + gap) + cell / 2;
    ctx.save();
    ctx.translate(x, startY - 9);
    ctx.rotate(-Math.PI / 4);
    ctx.fillText(trimLabel(labels[col]), 0, 0);
    ctx.restore();
  }
  ctx.restore();

  ctx.fillStyle = "#64748b";
  ctx.font = "11px monospace";
  ctx.textAlign = "center";
  ctx.fillText("Target tokens", startX + gridW / 2, 18);
  ctx.save();
  ctx.translate(14, startY + gridH / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Source tokens", 0, 0);
  ctx.restore();

  heatmapLayout = { startX, startY, cell, gap, size, matrix, labels };
}

function showHeatmapTooltip(event) {
  if (!heatmapLayout) return;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  const { startX, startY, cell, gap, size, matrix, labels } = heatmapLayout;
  const pitch = cell + gap;
  const col = Math.floor((x - startX) / pitch);
  const row = Math.floor((y - startY) / pitch);
  const insideCell = col >= 0 && col < size && row >= 0 && row < size
    && (x - startX - col * pitch) <= cell
    && (y - startY - row * pitch) <= cell;

  if (!insideCell) {
    tooltip.style.display = "none";
    return;
  }

  const weight = matrix[row]?.[col] || 0;
  tooltip.innerHTML = `
    <div>Source: "${escapeHtml(printableToken(labels[row]))}"</div>
    <div>Target: "${escapeHtml(printableToken(labels[col]))}"</div>
    <div>Attention: ${weight.toFixed(4)}</div>`;
  tooltip.style.left = `${event.clientX + 14}px`;
  tooltip.style.top = `${event.clientY + 14}px`;
  tooltip.style.display = "block";
}

$id("generateBtn").onclick = async () => {
  const text = $id("prompt").value.trim();
  maxNewTokens = parseInt($id("maxTokens").value, 10);
  if (!text) return;

  tokens = [];
  stepLog = [];
  lastTopK = [];
  lastTiming = null;
  lastAttention = null;
  generatedCount = 0;
  generatedInBatch = 0;
  promptTokenCount = 0;
  generationStart = performance.now();

  outputDiv.innerHTML = '<span class="placeholder">initializing…</span>';
  timeline.innerHTML = '<span class="placeholder">—</span>';
  logDiv.innerHTML = '<div class="placeholder" style="text-align:center;padding:12px 0;">loading…</div>';
  topList.innerHTML = '<li class="placeholder">—</li>';
  $id("distChart").innerHTML = '<span class="placeholder" style="width:100%;text-align:center;">—</span>';
  $id("generateBtn").disabled = true;
  setStatus('<span class="spinner"></span>tokenising…', "running");

  try {
    const res = await fetch("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, max_tokens: maxNewTokens })
    });

    if (!res.ok) throw new Error("generate failed");

    const data = await res.json();
    tokens = data.tokens || [];
    promptTokenCount = tokens.length;

    renderTimeline();
    renderOutput();
    renderLog();
    renderTiming();

    await generateModelBatch();
  } catch (e) {
    setStatus(`error: ${e.message}`, "error");
    console.error(e);
  } finally {
    $id("generateBtn").disabled = false;
  }
};

$id("maxTokens").addEventListener("input", () => {
  $id("maxVal").textContent = $id("maxTokens").value;
});

headSelect.addEventListener("change", renderAttention);
canvas.addEventListener("mousemove", showHeatmapTooltip);
canvas.addEventListener("mouseleave", () => { tooltip.style.display = "none"; });
window.addEventListener("resize", () => renderAttention());

ensureHeadOptions(1);
renderAttention();
