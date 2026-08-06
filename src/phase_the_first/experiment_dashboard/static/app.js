const state = {
  revision: -1,
  runs: [],
  selected: new Set(),
  payload: { runs: [] },
  charts: new Map(),
  runColors: new Map(),
};

const elements = {
  chartCount: document.querySelector("#chart-count"),
  chartGrid: document.querySelector("#chart-grid"),
  comparisonBody: document.querySelector("#comparison-body"),
  comparisonHead: document.querySelector("#comparison-head"),
  comparisonNote: document.querySelector("#comparison-note"),
  connection: document.querySelector("#connection-state"),
  currentRun: document.querySelector("#current-run"),
  dot: document.querySelector("#live-dot"),
  headline: document.querySelector("#headline"),
  lastRefresh: document.querySelector("#last-refresh"),
  metricCount: document.querySelector("#metric-count"),
  metricGrid: document.querySelector("#metric-grid"),
  metricPreset: document.querySelector("#metric-preset"),
  rawTail: document.querySelector("#raw-tail"),
  runFilter: document.querySelector("#run-filter"),
  runCount: document.querySelector("#run-count"),
  runList: document.querySelector("#run-list"),
  selectActive: document.querySelector("#select-active"),
  selectNone: document.querySelector("#select-none"),
  selectPeers: document.querySelector("#select-peers"),
};

const palette = ["#63e6d3", "#72a7ff", "#ffb86b", "#f47fa9", "#b997ff", "#badb68"];

const metricTitles = new Map([
  ["bpb/train", "Training BPB"],
  ["bpb/validation_iid", "Validation BPB · IID"],
  ["bpb/validation_ood", "Validation BPB · OOD"],
  ["performance/targets_per_training_second", "Throughput · targets/s"],
  ["optimization/gradient_norm", "Gradient norm"],
  ["optimization/learning_rate", "Learning rate"],
  ["data/effective_passes", "Effective training-corpus passes"],
  ["data/target_bytes_per_parameter", "Target bytes / parameter"],
  ["data/targets_seen", "Target bytes seen"],
  ["distance/soft_hamming/train", "Soft Hamming · train"],
  ["distance/soft_hamming/validation_iid", "Soft Hamming · IID"],
  ["distance/soft_hamming/validation_ood", "Soft Hamming · OOD"],
  ["distance/hard_hamming/train", "Hard Hamming · train"],
  ["distance/bit_error_rate/train", "Bit error rate · train"],
  ["distance/bit_error_rate/validation_iid", "Bit error rate · IID"],
  ["distance/exact_byte_accuracy/train", "Exact-byte accuracy · train"],
  ["distance/exact_byte_accuracy/validation_iid", "Exact-byte accuracy · IID"],
]);

const metricOrder = [...metricTitles.keys()];

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function compactNumber(value) {
  if (!Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  if (magnitude >= 1e6) return value.toLocaleString(undefined, { maximumSignificantDigits: 4 });
  if (magnitude > 0 && magnitude < 1e-3) return value.toExponential(3);
  return value.toLocaleString(undefined, { maximumSignificantDigits: 5 });
}

function runSearchText(run) {
  return JSON.stringify(run).toLowerCase();
}

function colorForRun(runId) {
  if (!state.runColors.has(runId)) {
    state.runColors.set(runId, palette[state.runColors.size % palette.length]);
  }
  return state.runColors.get(runId);
}

function groupRuns(runs) {
  const grouped = new Map();
  for (const run of runs) {
    if (!grouped.has(run.group)) grouped.set(run.group, []);
    grouped.get(run.group).push(run);
  }
  return grouped;
}

function objectiveFamily(run) {
  if (run.metrics?.includes("bpb/train")) return "bpb";
  return run.metrics?.includes("distance/soft_hamming/train") ? "distance" : "other";
}

function currentRun() {
  return state.runs.find((run) => run.state === "active") ?? state.runs[0];
}

function renderCurrentRun() {
  const run = currentRun();
  if (!run) {
    elements.currentRun.innerHTML = "<span>No journals found</span>";
    return;
  }
  const planned = run.config?.steps ?? run.last_step;
  const progress = planned ? Math.min(100, (100 * run.last_step) / planned) : 0;
  elements.currentRun.innerHTML = `
    <span class="eyebrow">${run.state === "active" ? "Running now" : "Newest journal"}</span>
    <strong title="${escapeHtml(run.id)}">${escapeHtml(run.name)}</strong>
    <div><span>step ${run.last_step.toLocaleString()} / ${Number(planned).toLocaleString()}</span><b>${escapeHtml(run.state)}</b></div>
    <progress value="${progress}" max="100"></progress>`;
}

function renderRunList() {
  const filter = elements.runFilter.value.trim().toLowerCase();
  const visible = state.runs.filter((run) => runSearchText(run).includes(filter));
  const grouped = groupRuns(visible);
  elements.runCount.textContent = `${visible.length}`;
  elements.runList.replaceChildren();
  for (const [group, runs] of grouped) {
    const section = document.createElement("details");
    section.open = runs.some((run) => state.selected.has(run.id) || run.state === "active");
    const summary = document.createElement("summary");
    summary.innerHTML = `<span>${escapeHtml(group)}</span><small>${runs.length}</small>`;
    section.append(summary);
    for (const run of runs) {
      const label = document.createElement("label");
      label.className = "run-row";
      label.title = run.id;
      label.innerHTML = `
        <input type="checkbox" value="${escapeHtml(run.id)}" ${state.selected.has(run.id) ? "checked" : ""}>
        <span class="run-copy">
          <strong>${escapeHtml(run.name)}</strong>
          <small>step ${run.last_step.toLocaleString()} / ${Number(run.config?.steps ?? run.last_step).toLocaleString()} · seed ${escapeHtml(run.config?.seed ?? "—")}</small>
        </span>
        <span class="state ${escapeHtml(run.state)}">${escapeHtml(run.state)}</span>`;
      label.querySelector("input").addEventListener("change", (event) => {
        if (event.target.checked) state.selected.add(run.id);
        else state.selected.delete(run.id);
        persistSelection();
        void fetchSeries();
      });
      section.append(label);
    }
    elements.runList.append(section);
  }
}

function persistSelection() {
  const url = new URL(window.location.href);
  url.searchParams.delete("run");
  for (const run of state.selected) url.searchParams.append("run", run);
  history.replaceState(null, "", url);
}

function restoreSelection() {
  const requested = new URL(window.location.href).searchParams.getAll("run");
  if (requested.length) {
    const resolved = requested.filter((id) => state.runs.some((run) => run.id === id));
    const families = new Set(resolved.map((id) => objectiveFamily(state.runs.find((run) => run.id === id))));
    if (resolved.length && resolved.length <= 4 && families.size === 1) {
      state.selected = new Set(resolved);
      return;
    }
  }
  selectActiveAndPeers();
  persistSelection();
}

function meaningfulPeers() {
  const current = currentRun();
  if (!current) return [];
  const peers = state.runs.filter(
    (run) => run.id !== current.id
      && run.group === current.group
      && objectiveFamily(run) === objectiveFamily(current),
  );
  const currentEncoding = current.config?.token_encoding;
  const currentScale = current.config?.residual_output_initialization;
  const candidates = [
    peers.find((run) => run.config?.token_encoding === currentEncoding
      && run.config?.residual_output_initialization !== currentScale
      && run.last_step >= 1000),
    peers.find((run) => run.config?.token_encoding === currentEncoding
      && run.config?.residual_output_initialization === currentScale),
    peers.find((run) => run.config?.token_encoding !== currentEncoding
      && run.config?.residual_output_initialization === currentScale),
  ].filter(Boolean);
  return [current, ...new Map(candidates.map((run) => [run.id, run])).values()].slice(0, 4);
}

function selectActiveAndPeers() {
  state.selected = new Set(meaningfulPeers().map((run) => run.id));
}

function setSelection(runIds) {
  state.selected = new Set(runIds);
  persistSelection();
  renderRunList();
  void fetchSeries();
}

function latestValue(series) {
  return series?.values?.at(-1);
}

function latestStep(series) {
  return series?.steps?.at(-1) ?? 0;
}

function latestCommonDifference(left, right) {
  if (!left?.steps?.length || !right?.steps?.length) return Number.NaN;
  const rightByStep = new Map(right.steps.map((step, index) => [step, right.values[index]]));
  for (let index = left.steps.length - 1; index >= 0; index -= 1) {
    const step = left.steps[index];
    if (rightByStep.has(step)) return left.values[index] - rightByStep.get(step);
  }
  return Number.NaN;
}

function metricTitle(metric) {
  return metricTitles.get(metric) ?? metric.replaceAll("_", " ");
}

function orderedMetrics(runs) {
  const names = [...new Set(runs.flatMap((run) => Object.keys(run.series ?? {})))];
  return names.sort((left, right) => {
    const leftIndex = metricOrder.indexOf(left);
    const rightIndex = metricOrder.indexOf(right);
    if (leftIndex >= 0 || rightIndex >= 0) {
      return (leftIndex < 0 ? metricOrder.length : leftIndex)
        - (rightIndex < 0 ? metricOrder.length : rightIndex);
    }
    return left.localeCompare(right);
  });
}

function visibleMetrics(runs) {
  const available = orderedMetrics(runs);
  if (elements.metricPreset.value === "all") return available;
  if (elements.metricPreset.value === "optimization") {
    return available.filter(
      (metric) => metric.startsWith("optimization/")
        || metric.startsWith("performance/")
        || metric.startsWith("data/"),
    );
  }
  const hasBpb = runs.some((run) => run.series?.["bpb/train"]);
  const core = hasBpb
    ? [
        "bpb/train",
        "bpb/validation_iid",
        "bpb/validation_ood",
        "distance/exact_byte_accuracy/validation_iid",
      ]
    : [
        "distance/soft_hamming/train",
        "distance/soft_hamming/validation_iid",
        "distance/soft_hamming/validation_ood",
      ];
  return core.filter((metric) => available.includes(metric));
}

function selectedSummary(runId) {
  return state.runs.find((run) => run.id === runId);
}

function renderComparison(runs) {
  if (!runs.length) {
    elements.comparisonHead.replaceChildren();
    elements.comparisonBody.replaceChildren();
    elements.comparisonNote.textContent = "Select runs to compare";
    return;
  }
  const hasBpb = runs.some((run) => run.series?.["bpb/train"]);
  const columns = hasBpb
    ? [
        ["Train BPB", "bpb/train"],
        ["IID BPB", "bpb/validation_iid"],
        ["OOD BPB", "bpb/validation_ood"],
        ["IID exact", "distance/exact_byte_accuracy/validation_iid"],
        ["Passes", "data/effective_passes"],
        ["B / param", "data/target_bytes_per_parameter"],
      ]
    : [
        ["Train soft H", "distance/soft_hamming/train"],
        ["IID soft H", "distance/soft_hamming/validation_iid"],
        ["OOD soft H", "distance/soft_hamming/validation_ood"],
      ];
  elements.comparisonHead.innerHTML = `<tr><th>Treatment</th><th>Step</th>${columns
    .map(([label]) => `<th>${escapeHtml(label)}</th>`)
    .join("")}${hasBpb ? "<th>IID − train</th>" : ""}</tr>`;
  elements.comparisonBody.innerHTML = runs.map((run) => {
    const summary = selectedSummary(run.id);
    const planned = summary?.config?.steps ?? run.last_step;
    const values = columns.map(([, metric]) => `<td>${compactNumber(latestValue(run.series?.[metric]))}</td>`).join("");
    const generalizationGap = latestCommonDifference(
      run.series?.["bpb/validation_iid"],
      run.series?.["bpb/train"],
    );
    return `<tr>
      <th title="${escapeHtml(run.id)}"><i style="--run-color:${colorForRun(run.id)}"></i>${escapeHtml(run.name)} <span class="state ${escapeHtml(run.state)}">${escapeHtml(run.state)}</span></th>
      <td>${run.last_step.toLocaleString()} / ${Number(planned).toLocaleString()}</td>
      ${values}
      ${hasBpb ? `<td>${compactNumber(generalizationGap)}</td>` : ""}
    </tr>`;
  }).join("");
  elements.comparisonNote.textContent = hasBpb
    ? "lower BPB is better; exact accuracy is secondary"
    : "lower distance is better";
}

function nearestIndex(steps, target) {
  let low = 0;
  let high = steps.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (steps[middle] < target) low = middle + 1;
    else high = middle;
  }
  if (low > 0 && Math.abs(steps[low - 1] - target) < Math.abs(steps[low] - target)) {
    return low - 1;
  }
  return low;
}

class MetricChart {
  constructor(card, canvas, tooltip) {
    this.card = card;
    this.canvas = canvas;
    this.tooltip = tooltip;
    this.metric = "";
    this.lines = [];
    this.hoverStep = null;
    this.bounds = null;
    this.resizeObserver = new ResizeObserver(() => this.draw());
    this.resizeObserver.observe(canvas);
    canvas.addEventListener("pointermove", (event) => this.pointerMove(event));
    canvas.addEventListener("pointerleave", () => {
      this.hoverStep = null;
      this.tooltip.hidden = true;
      this.draw();
    });
  }

  update(metric, runs) {
    this.metric = metric;
    this.lines = runs
      .map((run) => ({
        id: run.id,
        name: run.name,
        color: colorForRun(run.id),
        series: run.series?.[metric],
      }))
      .filter((line) => line.series?.steps?.length);
    this.card.querySelector("h3").textContent = metricTitle(metric);
    this.card.querySelector(".chart-legend").innerHTML = this.lines
      .map((line) => `
        <span title="${escapeHtml(line.id)}">
          <i style="--run-color:${line.color}"></i>
          ${escapeHtml(line.name)}
          <strong>${compactNumber(latestValue(line.series))}</strong>
        </span>`)
      .join("");
    this.draw();
  }

  pointerMove(event) {
    if (!this.bounds) return;
    const rectangle = this.canvas.getBoundingClientRect();
    const x = event.clientX - rectangle.left;
    const { left, right, xMin, xMax } = this.bounds;
    if (x < left || x > right) {
      this.hoverStep = null;
      this.tooltip.hidden = true;
      this.draw();
      return;
    }
    this.hoverStep = xMin + ((x - left) / (right - left)) * (xMax - xMin);
    const rows = this.lines.map((line) => {
      const index = nearestIndex(line.series.steps, this.hoverStep);
      return {
        ...line,
        step: line.series.steps[index],
        value: line.series.values[index],
      };
    });
    const nearestStep = rows[0]?.step ?? Math.round(this.hoverStep);
    this.tooltip.innerHTML = `<strong>step ${nearestStep.toLocaleString()}</strong>${rows
      .map((row) => `<span><i style="--run-color:${row.color}"></i>${escapeHtml(row.name)}<b>${compactNumber(row.value)}</b></span>`)
      .join("")}`;
    this.tooltip.hidden = false;
    this.tooltip.style.left = `${Math.min(Math.max(x + 12, 8), rectangle.width - 230)}px`;
    this.tooltip.style.top = `${Math.max(event.clientY - rectangle.top - 20, 8)}px`;
    this.draw();
  }

  draw() {
    const rectangle = this.canvas.getBoundingClientRect();
    if (rectangle.width < 1 || rectangle.height < 1 || !this.lines.length) return;
    const scale = window.devicePixelRatio || 1;
    const width = Math.round(rectangle.width * scale);
    const height = Math.round(rectangle.height * scale);
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    const context = this.canvas.getContext("2d");
    context.setTransform(scale, 0, 0, scale, 0, 0);
    context.clearRect(0, 0, rectangle.width, rectangle.height);

    const left = 58;
    const right = rectangle.width - 28;
    const top = 13;
    const bottom = rectangle.height - 31;
    const steps = this.lines.flatMap((line) => line.series.steps);
    const values = this.lines.flatMap((line) => line.series.values).filter(Number.isFinite);
    const xMin = Math.min(0, ...steps);
    const xMax = Math.max(1, ...steps);
    let yMin = Math.min(...values);
    let yMax = Math.max(...values);
    const yPadding = Math.max((yMax - yMin) * 0.08, Math.abs(yMax) * 0.005, 1e-9);
    yMin -= yPadding;
    yMax += yPadding;
    this.bounds = { left, right, top, bottom, xMin, xMax, yMin, yMax };

    const projectX = (step) => left + ((step - xMin) / (xMax - xMin)) * (right - left);
    const projectY = (value) => bottom - ((value - yMin) / (yMax - yMin)) * (bottom - top);

    context.font = "10px ui-monospace, SFMono-Regular, Consolas, monospace";
    context.lineWidth = 1;
    context.strokeStyle = "#263545";
    context.fillStyle = "#71859b";
    for (let index = 0; index <= 4; index += 1) {
      const fraction = index / 4;
      const y = top + fraction * (bottom - top);
      const value = yMax - fraction * (yMax - yMin);
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.textAlign = "right";
      context.fillText(compactNumber(value), left - 8, y + 3);
    }
    for (let index = 0; index <= 5; index += 1) {
      const fraction = index / 5;
      const x = left + fraction * (right - left);
      const step = xMin + fraction * (xMax - xMin);
      context.beginPath();
      context.moveTo(x, top);
      context.lineTo(x, bottom);
      context.stroke();
      context.textAlign = index === 0 ? "left" : index === 5 ? "right" : "center";
      context.fillText(Math.round(step).toLocaleString(), x, bottom + 19);
    }

    context.save();
    context.beginPath();
    context.rect(left, top, right - left, bottom - top);
    context.clip();
    for (const line of this.lines) {
      context.beginPath();
      line.series.steps.forEach((step, index) => {
        const x = projectX(step);
        const y = projectY(line.series.values[index]);
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.strokeStyle = line.color;
      context.lineWidth = 1.7;
      context.globalAlpha = 0.92;
      context.stroke();
      if (line.series.steps.length <= 24) {
        for (let index = 0; index < line.series.steps.length; index += 1) {
          context.beginPath();
          context.arc(projectX(line.series.steps[index]), projectY(line.series.values[index]), 2.5, 0, Math.PI * 2);
          context.fillStyle = line.color;
          context.fill();
        }
      }
    }
    context.restore();
    context.globalAlpha = 1;

    if (this.hoverStep !== null) {
      const hoverX = projectX(this.hoverStep);
      context.strokeStyle = "#dbe8f477";
      context.beginPath();
      context.moveTo(hoverX, top);
      context.lineTo(hoverX, bottom);
      context.stroke();
    }
  }

  destroy() {
    this.resizeObserver.disconnect();
  }
}

function renderCharts(runs, metricNames) {
  const desired = new Set(metricNames);
  for (const [metric, chart] of state.charts) {
    if (!desired.has(metric)) {
      chart.destroy();
      chart.card.remove();
      state.charts.delete(metric);
    }
  }
  for (const metric of metricNames) {
    let chart = state.charts.get(metric);
    if (!chart) {
      const card = document.createElement("article");
      card.className = "chart-card";
      card.innerHTML = `
        <h3></h3>
        <div class="chart-legend"></div>
        <div class="chart-frame">
          <canvas aria-label="${escapeHtml(metricTitle(metric))}"></canvas>
          <div class="chart-tooltip" hidden></div>
        </div>`;
      elements.chartGrid.append(card);
      chart = new MetricChart(card, card.querySelector("canvas"), card.querySelector(".chart-tooltip"));
      state.charts.set(metric, chart);
    }
    chart.update(metric, runs);
  }
  elements.chartCount.textContent = `${metricNames.length} plots · raw points · no smoothing`;
}

function renderPayload() {
  const runs = state.payload.runs ?? [];
  if (!runs.length) {
    elements.headline.innerHTML = `
      <article class="empty-state">
        <span>No run resolved</span>
        <strong>Choose “Current + controls”</strong>
      </article>`;
    elements.rawTail.textContent = "No selected run resolved. Choose Current + controls.";
    renderComparison([]);
    renderCharts([], []);
    elements.metricCount.textContent = "0 visible metrics";
    elements.metricGrid.replaceChildren();
    return;
  }
  const primary = runs[0];
  const hasBpb = Boolean(primary?.series?.["bpb/train"]);
  const headlineMetrics = hasBpb
    ? [
        ["step", primary?.last_step],
        ["train BPB", latestValue(primary?.series?.["bpb/train"])],
        ["IID BPB", latestValue(primary?.series?.["bpb/validation_iid"])],
        ["OOD BPB", latestValue(primary?.series?.["bpb/validation_ood"])],
        [
          "IID − train",
          latestCommonDifference(
            primary?.series?.["bpb/validation_iid"],
            primary?.series?.["bpb/train"],
          ),
        ],
        ["effective passes", latestValue(primary?.series?.["data/effective_passes"])],
        [
          "bytes / parameter",
          latestValue(primary?.series?.["data/target_bytes_per_parameter"]),
        ],
      ]
    : [
        ["step", primary?.last_step],
        ["train distance", latestValue(primary?.series?.["distance/soft_hamming/train"])],
        ["IID distance", latestValue(primary?.series?.["distance/soft_hamming/validation_iid"])],
        ["OOD distance", latestValue(primary?.series?.["distance/soft_hamming/validation_ood"])],
      ];
  elements.headline.innerHTML = headlineMetrics
    .map(([name, value]) => `<article><span>${name}</span><strong>${compactNumber(value)}</strong></article>`)
    .join("");

  elements.rawTail.textContent = primary?.raw_tail?.join("\n") ?? "Select a run to see its journal.";
  elements.rawTail.scrollTop = elements.rawTail.scrollHeight;
  renderComparison(runs);

  const metricNames = visibleMetrics(runs);
  renderCharts(runs, metricNames);
  elements.metricCount.textContent = `${metricNames.length} visible metrics`;
  elements.metricGrid.innerHTML = metricNames
    .map((metric) => {
      const rows = runs.map((run) => {
        const series = run.series[metric];
        return `<div><span title="${escapeHtml(run.id)}">${escapeHtml(run.name)}</span><strong>${compactNumber(latestValue(series))}</strong><small>@ ${latestStep(series).toLocaleString()}</small></div>`;
      }).join("");
      return `<article><h3>${escapeHtml(metric)}</h3>${rows}</article>`;
    })
    .join("");
}

async function fetchRuns() {
  const response = await fetch("/api/runs", { cache: "no-store" });
  if (!response.ok) throw new Error(`run index returned ${response.status}`);
  const payload = await response.json();
  const firstLoad = state.runs.length === 0;
  state.runs = payload.runs;
  if (firstLoad) restoreSelection();
  renderCurrentRun();
  renderRunList();
  if (payload.revision !== state.revision) {
    state.revision = payload.revision;
    await fetchSeries();
  }
}

async function fetchSeries() {
  const query = new URLSearchParams();
  for (const run of state.selected) query.append("run", run);
  const response = await fetch(`/api/series?${query}`, { cache: "no-store" });
  if (!response.ok) throw new Error(`series endpoint returned ${response.status}`);
  state.payload = await response.json();
  renderPayload();
}

async function poll() {
  try {
    await fetchRuns();
    elements.connection.textContent = "Live";
    elements.dot.classList.add("connected");
    elements.lastRefresh.textContent = new Date().toLocaleTimeString();
  } catch (error) {
    elements.connection.textContent = error instanceof Error ? error.message : "Disconnected";
    elements.dot.classList.remove("connected");
  }
}

elements.runFilter.addEventListener("input", renderRunList);
elements.selectPeers.addEventListener("click", () => setSelection(meaningfulPeers().map((run) => run.id)));
elements.selectActive.addEventListener("click", () => {
  const current = currentRun();
  setSelection(current ? [current.id] : []);
});
elements.selectNone.addEventListener("click", () => setSelection([]));
elements.metricPreset.addEventListener("change", renderPayload);

void poll();
setInterval(() => void poll(), 750);
