const DATA_URL = new URL("data/atlas.json", document.baseURI);
const palette = ["#b8ef74", "#65c7ad", "#879ae8", "#e5ae60", "#d47b9a", "#b48de0"];
const modelColors = {
  "ornith9b": "#b8ef74",
  "ornith9b-nvfp4-base": "#b8ef74",
  "q36a3b-nvfp4-base": "#65c7ad",
  "swift27b-bf16-base": "#879ae8",
  "swift27b-nvfp4-base-ukisai": "#e5ae60",
  "ornith9b-bf16-base": "#b8ef74",
};
const colorsByKey = new Map();
let atlas;

const esc = (value) => String(value ?? "—").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (n, digits = 1) => n == null || Number.isNaN(Number(n)) ? "—" : `${(Number(n) * 100).toFixed(digits)}%`;
const fixed = (n, digits = 2) => n == null || Number.isNaN(Number(n)) ? "—" : Number(n).toFixed(digits);
const short = (value, max = 47) => String(value ?? "").length > max ? `${String(value).slice(0, max - 1)}…` : value;
const friendly = (id) => {
  const key = String(id ?? "").split(".")[0];
  const names = {
    "q36a3b-nvfp4-base": "Qwen3.6 · 35B-A3B · NVFP4",
    "qwen359b-bf16-base": "Qwen3.5 · 9B · BF16",
    "swiftv127b-bf16-base": "Swift-1.5 · Qwen3.8 · 27B",
    "nemo74b-iq2-base": "Nemotron · 74B · IQ2",
    "ornith9b-bf16-base": "Swift-1.5 · Ornith · 9B · BF16",
    "qwen36a3b-fp8-base": "Qwen3.6 · 35B-A3B · FP8",
    "swift27b-nvfp4-base-ukisai": "Swift-1.5 · Qwen3.8 · 27B · NVFP4",
    "gemma4a4b-bf16-base": "Gemma 4 · 26B-A4B · BF16",
    "gemma431b-gguf_ud_q4_k_xl-base": "Gemma 4 · 31B · GGUF Q4_K_XL",
    "gemma431b-bf16-qlora": "Gemma 4 · 31B · BF16 QLoRA",
    "qwen3827b-fp8-base": "Qwen3.8 · 27B · FP8",
    "swift27b-bf16-base": "Swift-1.5 · Qwen3.8 · 27B · BF16",
    "gemma431b-w4a16-base": "Gemma 4 · 31B · W4A16",
    "gemma431b-bf16-base": "Gemma 4 · 31B · BF16",
    "ornith9b-nvfp4-base": "Ornith · 9B · NVFP4",
    "ornith9bsmoke-bf16-qlora": "Ornith · 9B · smoke QLoRA",
    "gemma431b-w4a16-qlora": "Gemma 4 · 31B · W4A16 QLoRA",
    "gemma4e2b-bf16-base": "Gemma 4 · E2B · BF16",
    "gemma4e2b-bf16-qlora": "Gemma 4 · E2B · smoke QLoRA",
    "ornith35a3b-nvfp4-base": "Ornith 1.5 · 35B-A3B · NVFP4",
    "nemo35lightning30b-nvfp4-base": "Nemotron 3.5 Lightning · 30B-A3B",
    "qwen354b-bf16-base": "Qwen 3.5 · 4B · BF16",
    "ministral38b-fp8-base": "Ministral 3 · 8B · FP8",
    "granite418b-fp8-base": "Granite 4.1 · 8B · FP8",
    "granite418b-bf16-base": "Granite 4.1 · 8B · BF16",
    "gptoss20b-mxfp4-base": "GPT-OSS · 20B · MXFP4",
    "ornith15native9b-bf16-base": "Ornith 1.5 · 9B · BF16",
    "gemma4e4b-bf16-base": "Gemma 4 · E4B · BF16",
    "gemma4e4b-w4a16-base": "Gemma 4 · E4B · W4A16",
    "lfm2524ba2b-bf16-base": "LFM 2.5 · 24B-A2B · BF16",
    "lfm2524ba2b-fp8-base": "LFM 2.5 · 24B-A2B · FP8",
    "lfm2526b-bf16-base": "LFM 2.5 · 6B · BF16",
    "llama3370b-nvfp4-base": "Llama 3.3 · 70B · NVFP4",
    "gptoss120b-mxfp4-base": "GPT-OSS · 120B · MXFP4",
    "mistralsmall4119b-nvfp4-base": "Mistral Small 4 · 119B · NVFP4",
    "deepseekr105288b-bf16-base": "DeepSeek R1 · 0528 · Qwen3 8B",
    "phi4reasoning14b-bf16-base": "Phi-4 Reasoning · 14B",
    "ornith35a3b-fp8-base": "Ornith 1.5 · 35B-A3B · FP8",
    "gemma4-26b-a4b": "Gemma 4 · 26B-A4B",
    "gemma4-31b": "Gemma 4 · 31B",
    "gemma4-31b-qat": "Gemma 4 · 31B · QAT",
    "qwen35-9b": "Qwen 3.5 · 9B",
    "qwen36-35b-a3b-fp8": "Qwen 3.6 · 35B-A3B · FP8",
    "qwen38-27b-fp8": "Qwen 3.8 · 27B · FP8",
    "swift-ornith-9b": "Swift-1.5 · Ornith · 9B",
    "swift-qwen38-27b": "Swift-1.5 · Qwen3.8 · 27B",
    "nemo74b-iq2-base": "Nemotron 3.5 Bolt · 74B-A9B · IQ2",
  };
  if (names[key]) return names[key];
  return key.replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
};
const colorFor = (key) => {
  if (!colorsByKey.has(key)) colorsByKey.set(key, modelColors[key] || palette[colorsByKey.size % palette.length]);
  return colorsByKey.get(key);
};
const num = (row, key) => Number(row[key]);
const corePoints = () => atlas.storedSweep.frontier.filter((r) => r.mtp_k === 0 && r.eval_score != null && r.p90_total_s != null && r.serving_mem_gib != null && r.max_students != null);

function renderOverview() {
  const h = atlas.headline;
  const cards = [
    ["FULL EVALUATIONS", h.storedEvalConfigurations, "stored-model configurations", "/ 37"],
    ["NEW CANDIDATES", h.additionalModelResults, "selected model artifacts", "/ 19"],
    ["MTP AGREEMENT", atlas.storedSweep.validation.mtpAgreementChecks, "50-question exact checks", "verified"],
    ["CAPACITY RAMPS", atlas.storedSweep.validation.capacityRamps, "per-config closed-loop ramps", "verified"],
  ];
  document.querySelector("#metric-grid").innerHTML = cards.map(([label, value, detail, note]) => `<article class="metric-card"><div class="metric-label">${label}<span>${note}</span></div><div class="metric-value">${value}</div><div class="metric-detail">${detail}</div></article>`).join("");
  document.querySelector("#sweep-validation").innerHTML = [
    ["37", "full greedy score rows"], ["80 / 80", "MTP agreement checks"], ["80 / 80", "capacity ramps"], ["20 / 20", "depth decisions"], ["0", "missing / integrity errors"],
  ].map(([v, l]) => `<div class="validation-cell"><b>${v}</b><span>${l}</span></div>`).join("");
  document.querySelector("#updated-date").textContent = new Date(`${atlas.updated}T12:00:00Z`).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric", timeZone: "UTC" });
}

function plotSvg(container, kind) {
  const points = corePoints();
  const cfg = {
    latency: { key: "p90_total_s", layer: "layer_latency", min: 0, max: 205, ticks: [0, 50, 100, 150, 200], format: (n) => `${n}`, axis: "P90 FULL ANSWER · SECONDS", preferred: "low" },
    capacity: { key: "max_students", layer: "layer_capacity", min: 0, max: 48, ticks: [0, 10, 20, 30, 40], format: (n) => `${n}`, axis: "PASSING STUDENTS", preferred: "high" },
    memory: { key: "serving_mem_gib", layer: "layer_memory", min: 42, max: 98, ticks: [45, 60, 75, 90], format: (n) => `${n}`, axis: "SERVING MEMORY · GIB", preferred: "low" },
  }[kind];
  const width = 360, height = 210, left = 42, right = 13, top = 13, bottom = 33;
  const plotW = width - left - right, plotH = height - top - bottom;
  const ymin = 0.9, ymax = 1.0;
  const x = (n) => left + ((n - cfg.min) / (cfg.max - cfg.min)) * plotW;
  const y = (n) => top + (1 - (n - ymin) / (ymax - ymin)) * plotH;
  const yTicks = [0.9, 0.95, 1.0];
  const lines = yTicks.map((v) => `<g><line class="gridline" x1="${left}" x2="${width - right}" y1="${y(v)}" y2="${y(v)}"/><text class="tick-label" text-anchor="end" x="${left - 6}" y="${y(v) + 3}">${Math.round(v * 100)}%</text></g>`).join("");
  const xticks = cfg.ticks.map((v) => `<g><line class="axis" x1="${x(v)}" x2="${x(v)}" y1="${top + plotH}" y2="${top + plotH + 4}"/><text class="tick-label" text-anchor="middle" x="${x(v)}" y="${height - 17}">${cfg.format(v)}</text></g>`).join("");
  let target = "";
  if (kind === "latency") target = `<line class="target-line" x1="${x(30)}" x2="${x(30)}" y1="${top}" y2="${top + plotH}"/><text x="${x(30) + 4}" y="${top + 10}" fill="#e8ac58" font-family="DM Mono,monospace" font-size="7">30 s</text>`;
  const frontier = points.filter((p) => Number(p[cfg.layer]) === 1).sort((a, b) => x(num(a, cfg.key)) - x(num(b, cfg.key)));
  const linePath = frontier.length > 1 ? `<polyline class="pareto-line" points="${frontier.map((p) => `${x(num(p, cfg.key))},${y(num(p, "eval_score"))}`).join(" ")}"/>` : "";
  const dots = points.map((p) => {
    const key = p.ckpt_key;
    const col = colorFor(key);
    const layer = Number(p[cfg.layer]);
    const tip = `${friendly(`${p.ckpt_key}.${p.level}.mtp0`)}\n${p.level} reasoning · ${Math.round(p.eval_score * 72)}/72 correct\np90 ${fixed(p.p90_total_s, 2)} s · ${p.max_students} students · ${fixed(p.serving_mem_gib, 1)} GiB\nPareto layer ${layer}`;
    const tx = x(num(p, cfg.key)), ty = y(num(p, "eval_score"));
    return `<g tabindex="0" role="button" aria-label="${esc(tip.replace(/\n/g, ", "))}" class="pareto-point ${layer === 1 ? "first-layer" : ""}" data-tip="${esc(tip)}" data-config="${esc(p.config_id)}" opacity="${layer === 1 ? 1 : 0.56}"><circle class="halo" cx="${tx}" cy="${ty}" r="7.5"/><circle cx="${tx}" cy="${ty}" r="4.2" fill="${col}" stroke="#18231f"/></g>`;
  }).join("");
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${kind} Pareto frontier. Higher vertical position means higher accuracy."><g>${lines}</g>${target}${linePath}<line class="axis" x1="${left}" x2="${left}" y1="${top}" y2="${top + plotH}"/><line class="axis" x1="${left}" x2="${width - right}" y1="${top + plotH}" y2="${top + plotH}"/>${xticks}${dots}<text class="axis-label" text-anchor="middle" x="${left + plotW / 2}" y="${height - 3}">${cfg.axis}</text></svg>`;
}

function renderPareto() {
  const charts = [["latency", "plot-latency"], ["capacity", "plot-capacity"], ["memory", "plot-memory"]];
  for (const [kind, id] of charts) document.getElementById(id).innerHTML = plotSvg(id, kind);
  const pts = corePoints();
  for (const name of ["latency", "capacity", "memory"]) document.getElementById(`${name}-count`).textContent = `${pts.length} points`;
  const keys = [...new Set(pts.map((p) => p.ckpt_key))];
  document.getElementById("chart-legend").innerHTML = keys.map((key) => `<span class="legend-item"><i class="legend-dot" style="background:${colorFor(key)}"></i>${esc(friendly(`${key}.off.mtp0`).replace(/ · (BF16|NVFP4)$/, ""))}</span>`).join("");
  document.querySelector("#frontier-table tbody").innerHTML = pts.map((p) => `<tr id="frontier-${esc(p.config_id)}"><td>${esc(friendly(`${p.ckpt_key}.${p.level}.mtp0`))}</td><td>${esc(p.level)}</td><td>${Math.round(p.eval_score * 72)} / 72</td><td>${fixed(p.p90_total_s, 2)}</td><td>${p.max_students}</td><td>${fixed(p.serving_mem_gib, 2)}</td><td><span class="layer-tag">${p.layer_latency} / ${p.layer_capacity} / ${p.layer_memory}</span></td></tr>`).join("");
  const scr = atlas.additionalScreen.rows;
  const width = 600, height = 180, left = 38, right = 12, top = 12, bottom = 28, xmax = 500, ymin = 0, ymax = 1;
  const x = (n) => left + (Math.log(Math.max(1, n)) - Math.log(5)) / (Math.log(xmax) - Math.log(5)) * (width - left - right);
  const y = (n) => top + (1 - (n - ymin) / (ymax - ymin)) * (height - top - bottom);
  const xticks = [10, 30, 100, 300].map((n) => `<g><line class="axis" x1="${x(n)}" x2="${x(n)}" y1="${height - bottom}" y2="${height - bottom + 4}"/><text class="tick-label" fill="#82938a" text-anchor="middle" x="${x(n)}" y="${height - 10}">${n}</text></g>`).join("");
  const yticks = [0.2, 0.4, 0.6, 0.8, 1].map((n) => `<g><line class="gridline" x1="${left}" x2="${width - right}" y1="${y(n)}" y2="${y(n)}"/><text class="tick-label" text-anchor="end" x="${left - 5}" y="${y(n) + 3}">${Math.round(n * 100)}%</text></g>`).join("");
  const circles = scr.map((p) => {
    const name = String(p.key).replace(/([a-z])([0-9])/gi, "$1 $2").replace(/-/g, " ");
    const tip = `${p.key}\n${p.correct}/${p.questions} correct · ${fixed(p.p90_total_s, 2)} s p90\n${fixed(p.serving_memory_gib, 1)} GiB · ${p.profile}${p.caveats ? `\n${p.caveats}` : ""}`;
    return `<circle tabindex="0" role="img" aria-label="${esc(tip.replace(/\n/g, ", "))}" class="scatter-point" data-tip="${esc(tip)}" cx="${x(p.p90_total_s)}" cy="${y(p.score)}" r="${p.key === "gptoss20b-mxfp4-base" ? 5.5 : 3.4}" fill="${p.key === "gptoss20b-mxfp4-base" ? "#b8ef74" : "#73bfa3"}"/>`;
  }).join("");
  document.getElementById("screen-scatter").innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Single-seed candidate screening accuracy against p90 latency. The horizontal axis is logarithmic.">${yticks}<line class="axis" x1="${left}" x2="${left}" y1="${top}" y2="${height - bottom}"/><line class="axis" x1="${left}" x2="${width - right}" y1="${height - bottom}" y2="${height - bottom}"/>${xticks}${circles}<text class="axis-label" text-anchor="middle" x="${(left + width - right) / 2}" y="${height - 1}">P90 TOTAL LATENCY · SECONDS · LOG SCALE</text></svg>`;
  attachChartInteractions();
}

function attachChartInteractions() {
  const tooltip = document.getElementById("chart-tooltip");
  const reveal = (node, event) => {
    const text = node.dataset.tip;
    if (!text) return;
    const [title, ...lines] = text.split("\n");
    tooltip.innerHTML = `<strong>${esc(title)}</strong>${lines.map(esc).join("<br>")}`;
    tooltip.style.display = "block";
    const point = event?.clientX ? { x: event.clientX, y: event.clientY } : node.getBoundingClientRect();
    tooltip.style.left = `${Math.min(window.innerWidth - 270, Math.max(10, point.x + 14))}px`;
    tooltip.style.top = `${Math.min(window.innerHeight - 110, Math.max(10, point.y + 14))}px`;
  };
  document.querySelectorAll("[data-tip]").forEach((node) => {
    node.addEventListener("mouseenter", (event) => reveal(node, event));
    node.addEventListener("mousemove", (event) => reveal(node, event));
    node.addEventListener("mouseleave", () => tooltip.style.display = "none");
    node.addEventListener("focus", () => reveal(node));
    node.addEventListener("blur", () => tooltip.style.display = "none");
    node.addEventListener("click", () => {
      const id = node.dataset.config;
      if (id) document.getElementById(`frontier-${id}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  });
}

function renderStoredTable() {
  const search = document.getElementById("stored-search").value.toLowerCase().trim();
  const level = document.getElementById("stored-level").value;
  const sort = document.getElementById("stored-sort").value;
  const rows = atlas.storedSweep.scores.filter((r) => (level === "all" || r.level === level) && (!search || `${r.config_id} ${friendly(r.config_id)}`.toLowerCase().includes(search)));
  rows.sort((a, b) => sort === "speed" ? a.p90_total_s - b.p90_total_s : sort === "name" ? a.config_id.localeCompare(b.config_id) : b.accuracy - a.accuracy || a.p90_total_s - b.p90_total_s);
  document.getElementById("stored-count").textContent = `${rows.length} / 37 rows`;
  document.querySelector("#stored-table tbody").innerHTML = rows.map((r) => `<tr><td title="${esc(r.config_id)}">${esc(friendly(r.config_id))}${r.fmt ? `<span class="base-tag">${esc(r.fmt)}</span>` : ""}</td><td>${esc(r.level)}</td><td>${r.correct} / ${r.questions}</td><td><span class="accuracy-bar">${pct(r.accuracy)}<span class="accuracy-track"><i style="width:${Math.max(0, Math.min(100, r.accuracy * 100))}%"></i></span></span></td><td>${fixed(r.p90_total_s, 2)}</td><td>${r.errors}</td><td>${esc(r.runtime)}</td></tr>`).join("") || `<tr><td colspan="7">No matching configurations.</td></tr>`;
}

function renderCategories() {
  const select = document.getElementById("category-config");
  const configs = [...new Set(atlas.storedSweep.categoryScores.map((r) => r.config_id))].sort();
  select.innerHTML = configs.map((c) => `<option value="${esc(c)}">${esc(friendly(c))}</option>`).join("");
  const update = () => {
    const rows = atlas.storedSweep.categoryScores.filter((r) => r.config_id === select.value);
    document.getElementById("category-grid").innerHTML = rows.map((r) => `<div class="category-tile"><span>${esc(r.category.replace(/_/g, " "))}</span><b>${r.n_pass} / ${r.n_graded}<small> · ${pct(r.accuracy)}</small></b><small>${r.numeric_questions} numeric · ${r.choice_questions} choice</small></div>`).join("");
  };
  select.addEventListener("change", update);
  update();
}

function renderConfirmations() {
  document.getElementById("confirmation-cards").innerHTML = atlas.storedSweep.confirmations.map((r) => `<article class="confirm-card"><span>${esc(r.sampling.toUpperCase())} SAMPLING · 3 SEEDS</span><h4>${esc(friendly(`${r.config_id}.off.mtp0`))}</h4><div class="confirm-stats"><div><b>${r.correct} / ${r.samples}</b><small>correct final answers</small></div><div><b>${fixed(r.p90_total_s, 2)} s</b><small>p90 full answer</small></div><div><b>${r.errors}</b><small>request errors</small></div></div></article>`).join("");
  document.getElementById("supplemental-stress").innerHTML = atlas.storedSweep.supplementalStress.map((r) => `<div class="stress-mini"><strong>${esc(r.model)}</strong><span>2k context <b>${r.largestPassing2kStudents}</b> students · 8k context <b>${r.largestPassing8kStudents}</b> · open loop <b>${r.largestPassingOpenLoopRequestsPerSecond} req/s</b>${r.openLoopHighestTested ? " (highest tested)" : r.twoRpsFailedLatency ? " (2 req/s missed latency)" : ""}</span></div>`).join("");
}

function renderScreenTable() {
  const search = document.getElementById("screen-search").value.toLowerCase().trim();
  const profile = document.getElementById("screen-profile").value;
  const sort = document.getElementById("screen-sort").value;
  const rows = atlas.additionalScreen.rows.filter((r) => (profile === "all" || r.profile === profile) && (!search || `${r.key} ${r.repo_id} ${r.caveats}`.toLowerCase().includes(search)));
  rows.sort((a, b) => sort === "speed" ? a.p90_total_s - b.p90_total_s : sort === "memory" ? a.serving_memory_gib - b.serving_memory_gib : b.score - a.score || a.p90_total_s - b.p90_total_s);
  document.getElementById("screen-count").textContent = `${rows.length} / 19 rows`;
  document.querySelector("#screen-table tbody").innerHTML = rows.map((r) => {
    const profileClass = r.profile.toLowerCase() === "nightly fallback" ? "nightly" : r.profile.toLowerCase() === "card sampling" ? "card" : "";
    const profileLabel = r.profile.toLowerCase().replace("pinned runtime", "pinned");
    const caveat = r.caveats || "—";
    return `<tr><td title="${esc(r.repo_id)} · ${esc(r.revision)}"><span>${esc(friendly(r.key))}</span><small class="rev-cell" title="${esc(r.revision)}">${esc(r.repo_id)} · ${esc(r.revision.slice(0, 8))}</small></td><td><span class="profile-tag ${profileClass}">${esc(profileLabel)}</span><small style="display:block;margin-top:3px;color:#909a94;font-size:8px">${esc(r.measured_mode)} · ${esc(r.sampling)}</small></td><td>${r.correct} / ${r.questions}</td><td>${pct(r.score)}</td><td>${fixed(r.p90_total_s, 2)}</td><td>${fixed(r.serving_memory_gib, 2)}</td><td>${r.cap_hits} / ${r.request_errors}</td><td class="caveat-cell" title="${esc(caveat)}">${esc(short(caveat, 65))}</td></tr>`;
  }).join("") || `<tr><td colspan="8">No matching models.</td></tr>`;
  const bolt = atlas.storedSweep.bolt;
  document.getElementById("bolt-status").innerHTML = `<div class="bolt-head"><div><span class="table-label">NVIDIA BOLT · ALREADY IN THE STORED INVENTORY</span><strong>${esc(bolt.name)}</strong><small>${esc(bolt.asOf)} Revision <code>${esc(bolt.revision.slice(0, 8))}</code></small></div><p>${esc(bolt.runtime)}</p></div><div class="bolt-modes">${bolt.rows.map((r) => `<div><span>${esc(r.level)}</span><b>${r.correct}/72</b><small>${fixed(r.p90_total_s, 2)} s p90</small></div>`).join("")}</div>`;
}

function renderExperimentCards() {
  document.getElementById("experiment-status").innerHTML = atlas.experimentStatus.map((s) => {
    const state = s.status.toLowerCase().includes("partial") ? "partial" : s.status.toLowerCase().includes("not complete") ? "open" : "";
    return `<article class="status-card"><div class="status-top">${esc(s.name.slice(0, 27).toUpperCase())}<b class="${state}">${esc(s.status.toUpperCase())}</b></div><p>${esc(s.detail)}</p></article>`;
  }).join("");
  document.getElementById("mtp-summary").textContent = atlas.storedSweep.summary;
  const v = atlas.storedSweep.validation;
  document.getElementById("mtp-numbers").innerHTML = [[v.mtpAgreementChecks, "50-Q AGREEMENT"], [v.capacityRamps, "CAPACITY RAMPS"], [v.depthSelections, "DEPTH DECISIONS"]].map(([n, label]) => `<div class="probe-stat"><b>${n}</b><span>${label}</span></div>`).join("");
  document.getElementById("phase0-probes").innerHTML = atlas.phase0.groups.map((g) => {
    const probe = g.outputs[0] || {};
    const acceptance = probe.mtpAcceptance == null ? "baseline" : `${pct(probe.mtpAcceptance, 0)} accepted`;
    const match = g.answerOnlyMatchVsJob825 ? `${g.answerOnlyMatchVsJob825.matches}/${g.answerOnlyMatchVsJob825.n} exact` : "—";
    return `<div class="probe"><b>JOB ${g.jobId}</b><span>${esc(g.title)} · ${probe.n || 0} questions · ${acceptance}</span><strong>${match}</strong></div>`;
  }).join("");
  const gate = atlas.mtpGrid.refreshGate;
  document.getElementById("mtp-refresh-summary").innerHTML = `<strong>MTP HEAD-REFRESH GATE · INSUFFICIENT EVIDENCE</strong><span>Observed draft-acceptance change: ${fixed(gate.observedDropPercentagePoints, 2)} percentage points against a ${fixed(gate.thresholdPercentagePoints, 0)}-point trigger. Only six requests per side were captured; ${gate.base.lengthStops} baseline and ${gate.tuned.lengthStops} tuned requests ended at the token cap. The gate is ineligible and no refresh was run.</span>`;
  document.getElementById("quant-summary").textContent = atlas.quantization.summary;
  const q = atlas.quantization.nvfp4Smoke;
  document.getElementById("quant-metrics").innerHTML = [[`${q.candidateCorrect} / ${q.questions}`, "NVFP4 SCORE"], [pct(q.mtpAcceptance), "DRAFT ACCEPTANCE"], [`${q.startupSeconds}s`, "STARTUP*"], [`${q.servingMemoryGiB} GiB`, "SERVING MEMORY"]].map(([v, l]) => `<div class="quant-metric"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
  document.getElementById("qat-warning").innerHTML = `<strong>PROVENANCE CONFLICT — DO NOT USE AS A WINNER</strong>${esc(atlas.quantization.qatComparison.integrityWarning)}`;
}

function renderTraining() {
  const rows = atlas.training.runs;
  const metrics = [
    ["Format strictly followed", (r) => [r.base.strictFormat, r.adapter.strictFormat], (v) => pct(v)],
    ["No answer leakage", (r) => [r.base.noLeak, r.adapter.noLeak], (v) => pct(v)],
    ["Fictional lab-fact recall", (r) => [r.base.labFactRecall, r.adapter.labFactRecall], (v) => pct(v)],
    ["Mean response length", (r) => [r.base.meanWords, r.adapter.meanWords], (v) => `${Math.round(v)} words`],
  ];
  const table = `<table><thead><tr><th>Base model</th><th>Train time</th><th>Peak CUDA alloc.</th><th>Adapter size</th>${metrics.map(([m]) => `<th>${esc(m)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr><td>${esc(r.model)}</td><td>${r.trainMinutes} min</td><td>${r.cudaPeakAllocatedGiB} GiB</td><td>${r.adapterSizeMiB} MiB</td>${metrics.map(([,get,fmt]) => { const [a,b] = get(r); return `<td class="metric-pair">${fmt(a)} <span style="color:#9aa59d">→</span> <b>${fmt(b)}</b><div class="mini-bar"><i style="width:${Math.max(0,Math.min(100,b*100))}%"></i></div></td>`; }).join("")}</tr>`).join("")}</tbody></table>`;
  document.getElementById("training-runs").innerHTML = table;
  const serveRows = atlas.training.servingRuns.flatMap((run) => run.modes.map((m) => ({ ...m, campaign: run.tag, promptExact: `${run.promptTokensIdentical}/${run.promptChecks}` })));
  document.getElementById("adapter-serving-runs").innerHTML = `<table><thead><tr><th>Campaign / served adapter</th><th>Mean answer · s</th><th>Aggregate tok/s</th><th>Strict format</th><th>Fictional fact recall</th><th>No leakage</th><th>Exact prompt render</th></tr></thead><tbody>${serveRows.map((r) => `<tr><td>${esc(r.campaign)} · <b>${esc(r.name)}</b></td><td>${fixed(r.meanAnswerSeconds,2)}</td><td>${fixed(r.aggregateTokensPerSecond,1)}</td><td>${pct(r.strictFormat)}</td><td>${pct(r.factRecall)}</td><td>${pct(r.noLeak)}</td><td>${esc(r.promptExact)}</td></tr>`).join("")}</tbody></table>`;
  document.getElementById("adapter-serving-warning").innerHTML = `<strong>INPUT RENDER CHECK</strong> The E2B vLLM run matched the Hugging Face reference prompt on ${atlas.training.servingRuns[0].promptTokensIdentical}/${atlas.training.servingRuns[0].promptChecks} held-out cases; the server added one token from its automatic chat-template format. The 31B W4A16 run matched ${atlas.training.servingRuns[1].promptTokensIdentical}/${atlas.training.servingRuns[1].promptChecks}. Treat the E2B base-versus-adapter serving comparison as a useful smoke, with that prompt mismatch attached.`;
}

function renderMtpGrid() {
  const rows = atlas.mtpGrid.rows;
  const model = document.getElementById("mtp-model");
  const keys = [...new Set(rows.map((r) => r.ckpt_key))].sort();
  model.innerHTML += keys.map((key) => `<option value="${esc(key)}">${esc(friendly(`${key}.off.mtp0`))}</option>`).join("");
  const render = () => {
    const chosenModel = model.value;
    const depth = document.getElementById("mtp-depth").value;
    const level = document.getElementById("mtp-level").value;
    const filtered = rows.filter((r) => (chosenModel === "all" || r.ckpt_key === chosenModel) && (depth === "all" || r.mtp_k === Number(depth)) && (level === "all" || r.level === level));
    document.getElementById("mtp-count").textContent = `${filtered.length} / 80 combinations`;
    document.querySelector("#mtp-table tbody").innerHTML = filtered.map((r) => {
      const layerStatus = r.selected ? `Selected k=${r.selectedDepth}` : r.strictAgreementPass ? "Exact match · not selected" : "Rejected · answer mismatch";
      const passClass = r.selected ? "selected-depth" : r.strictAgreementPass ? "eligible-depth" : "rejected-depth";
      return `<tr><td>${esc(friendly(`${r.ckpt_key}.${r.level}.mtp0`))}<small style="display:block;color:#89958e;font-size:8px">${esc(r.level)} reasoning</small></td><td>k=${r.mtp_k}</td><td>${r.agreementMatches} / ${r.agreementQuestions} <small>· ${pct(r.exact_match_vs_mtp0)}</small></td><td>${fixed(r.agreementP90Seconds,2)}</td><td>${r.capacityMaxStudents}</td><td>${esc(r.capacityEndRule || "complete")}</td><td><span class="${passClass}">${esc(layerStatus)}</span></td></tr>`;
    }).join("") || `<tr><td colspan="7">No matching grid rows.</td></tr>`;
  };
  [model, document.getElementById("mtp-depth"), document.getElementById("mtp-level")].forEach((el) => el.addEventListener("change", render));
  render();
}

function renderServing() {
  const models = atlas.serving.models;
  document.getElementById("serving-summary").innerHTML = [[models.length, "MODEL PROFILES"], [atlas.serving.workloads.length, "AGGREGATE CELLS"], ["2k / 4k / 8k", "PROMPT CONTEXTS"], ["1 / 4 / 8", "CLOSED-LOOP LOADS"]].map(([v,l]) => `<div class="validation-cell"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");
  document.getElementById("serving-models").innerHTML = models.map((m) => `<article class="model-profile"><h4>${esc(friendly(m.engine))}</h4><small>${esc(m.hf_id)}</small><div class="profile-metrics"><div><b>${fixed(m.weights_gib,1)} GiB</b><span>WEIGHTS IN MEMORY</span></div><div><b>${fixed(m.startup_s,0)} s</b><span>COLD STARTUP</span></div><div><b>${fixed(m.serving_gib,1)} GiB</b><span>SERVING DELTA</span></div><div><b>${fixed(m.max_conc_12k,0)}</b><span>12K TOKEN SLOTS*</span></div></div></article>`).join("");
  const modelSelect = document.getElementById("loadgen-model");
  modelSelect.innerHTML = `<option value="all">All models</option>${models.map((m) => `<option value="${esc(m.engine)}">${esc(friendly(m.engine))}</option>`).join("")}`;
  const renderRows = () => {
    const model = modelSelect.value;
    const mode = document.getElementById("loadgen-mode").value;
    const context = document.getElementById("loadgen-context").value;
    const rows = atlas.serving.workloads.filter((r) => (model === "all" || r.engine === model) && (mode === "all" || r.mode === mode) && (context === "all" || r.workload === context));
    document.getElementById("loadgen-count").textContent = `${rows.length} cells`;
    document.querySelector("#loadgen-table tbody").innerHTML = rows.map((r) => {
      const level = r.mode === "open" ? `rate ${r.rate_frac ?? "—"}×` : `level ${r.level}`;
      return `<tr><td>${esc(friendly(r.engine))}</td><td>${esc(r.mode)} · ${esc(level)}</td><td>${esc(String(r.workload).replace("ctx", ""))}</td><td>${r.ok} / ${r.n}</td><td>${fixed(r.e2e_p90, 2)}</td><td>${fixed(r.ttft_p90, 2)}</td><td>${fixed(r.agg_tok_s, 1)}</td><td>${fixed(r.req_s, 3)}</td><td>${r.errors}</td></tr>`;
    }).join("") || `<tr><td colspan="9">No matching workload cells.</td></tr>`;
  };
  [modelSelect, document.getElementById("loadgen-mode"), document.getElementById("loadgen-context")].forEach((el) => el.addEventListener("change", renderRows));
  renderRows();
}

function attachNavState() {
  const links = [...document.querySelectorAll(".nav-link")];
  const sections = links.map((link) => document.querySelector(link.getAttribute("href"))).filter(Boolean);
  const observer = new IntersectionObserver((entries) => {
    const visible = entries.filter((e) => e.isIntersecting).sort((a,b) => b.intersectionRatio-a.intersectionRatio)[0];
    if (!visible) return;
    links.forEach((link) => link.classList.toggle("active", link.getAttribute("href") === `#${visible.target.id}`));
  }, { rootMargin: "-15% 0px -70% 0px", threshold: [0, .2, .5] });
  sections.forEach((s) => observer.observe(s));
}

async function init() {
  const response = await fetch(DATA_URL);
  if (!response.ok) throw new Error(`Data request failed (${response.status})`);
  atlas = await response.json();
  renderOverview();
  renderPareto();
  renderStoredTable();
  renderCategories();
  renderConfirmations();
  renderScreenTable();
  renderExperimentCards();
  renderMtpGrid();
  renderTraining();
  renderServing();
  attachNavState();
  for (const id of ["stored-search", "stored-level", "stored-sort"]) document.getElementById(id).addEventListener(id === "stored-search" ? "input" : "change", renderStoredTable);
  for (const id of ["screen-search", "screen-profile", "screen-sort"]) document.getElementById(id).addEventListener(id === "screen-search" ? "input" : "change", renderScreenTable);
}

init().catch((error) => {
  console.error(error);
  document.querySelector("main").insertAdjacentHTML("afterbegin", `<div style="padding:18px;background:#fff0e9;color:#853c2a">Experiment data could not load. Reload the page or download the atlas JSON for the current data.</div>`);
});
