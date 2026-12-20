const dataPaths = {
  returns: "../portfolio_rl/results/fair_oos/tables/walk_forward_net_returns.csv",
  metrics: "../portfolio_rl/results/fair_oos/tables/publication_key_metrics.csv",
  pairwise: "../portfolio_rl/results/fair_oos/tables/pairwise_superiority_tests.csv",
  claims: "../portfolio_rl/results/fair_oos/tables/key_claims.json",
};

const preferredStrategies = [
  "HRP Alpha Tilt",
  "Validation-Gated Alpha Tilt",
  "Robust Meta Alpha Tilt",
  "HRP",
  "Equal Weight",
  "Risk Parity",
  "Minimum Variance",
  "Alpha Forecast Sparse",
  "Dynamic Graph Alpha Tilt",
  "Real NIFTY50 Index",
];

const state = {
  returns: [],
  metrics: [],
  pairwise: [],
  claims: {},
};

function parseCsv(text) {
  const rows = [];
  let row = [];
  let value = "";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    const next = text[i + 1];
    if (ch === '"' && quoted && next === '"') {
      value += '"';
      i += 1;
    } else if (ch === '"') {
      quoted = !quoted;
    } else if (ch === "," && !quoted) {
      row.push(value);
      value = "";
    } else if ((ch === "\n" || ch === "\r") && !quoted) {
      if (ch === "\r" && next === "\n") i += 1;
      row.push(value);
      if (row.some((cell) => cell.trim() !== "")) rows.push(row);
      row = [];
      value = "";
    } else {
      value += ch;
    }
  }
  if (value || row.length) {
    row.push(value);
    rows.push(row);
  }
  const headers = rows.shift() || [];
  return rows.map((cells) => {
    const item = {};
    headers.forEach((header, index) => {
      item[header] = cells[index] ?? "";
    });
    return item;
  });
}

async function fetchText(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.text();
}

async function fetchCsv(path) {
  return parseCsv(await fetchText(path));
}

async function fetchJson(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.json();
}

function asNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function formatMoney(value, symbol) {
  const abs = Math.abs(value);
  const digits = abs >= 1_000_000 ? 0 : 2;
  return `${symbol}${value.toLocaleString("en-IN", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  })}`;
}

function formatPct(value, digits = 2) {
  if (!Number.isFinite(value)) return "-";
  return `${(value * 100).toFixed(digits)}%`;
}

function formatSignedPct(value, digits = 2) {
  if (!Number.isFinite(value)) return "-";
  const sign = value > 0 ? "+" : "";
  return `${sign}${(value * 100).toFixed(digits)}%`;
}

function formatNumber(value, digits = 3) {
  return Number.isFinite(value) ? value.toFixed(digits) : "-";
}

function strategyColumns() {
  if (!state.returns.length) return [];
  return Object.keys(state.returns[0]).filter((key) => key !== "date");
}

function availableStrategies() {
  const cols = strategyColumns();
  const preferred = preferredStrategies.filter((name) => cols.includes(name));
  const rest = cols.filter((name) => !preferred.includes(name)).sort();
  return [...preferred, ...rest];
}

function byStrategy(name) {
  return state.metrics.find((row) => row.Strategy === name);
}

function dailyRows(strategy, benchmark, startDate, endDate) {
  return state.returns
    .filter((row) => row.date >= startDate && row.date <= endDate)
    .map((row) => ({
      date: row.date,
      strategyReturn: asNumber(row[strategy], null),
      benchmarkReturn: asNumber(row[benchmark], null),
    }))
    .filter((row) => row.strategyReturn !== null && row.benchmarkReturn !== null);
}

function wealthSeries(rows, amount, key) {
  let wealth = amount;
  return rows.map((row) => {
    wealth *= 1 + row[key];
    return { date: row.date, value: wealth };
  });
}

function maxDrawdownFromWealth(series) {
  let peak = -Infinity;
  let minDrawdown = 0;
  series.forEach((point) => {
    peak = Math.max(peak, point.value);
    if (peak > 0) minDrawdown = Math.min(minDrawdown, point.value / peak - 1);
  });
  return minDrawdown;
}

function stats(rows, amount, key) {
  const series = wealthSeries(rows, amount, key);
  const returns = rows.map((row) => row[key]).filter(Number.isFinite);
  const finalValue = series.length ? series[series.length - 1].value : amount;
  const totalReturn = finalValue / amount - 1;
  const years = Math.max(returns.length / 252, 1 / 252);
  const cagr = Math.pow(finalValue / amount, 1 / years) - 1;
  const mean = returns.reduce((sum, value) => sum + value, 0) / Math.max(returns.length, 1);
  const variance =
    returns.reduce((sum, value) => sum + Math.pow(value - mean, 2), 0) /
    Math.max(returns.length - 1, 1);
  const volDaily = Math.sqrt(Math.max(variance, 0));
  const rfDaily = 0.065 / 252;
  const sharpe = volDaily > 1e-12 ? ((mean - rfDaily) / volDaily) * Math.sqrt(252) : 0;
  const maxDrawdown = maxDrawdownFromWealth(series);
  const hitRate = returns.filter((value) => value > 0).length / Math.max(returns.length, 1);
  return { series, finalValue, totalReturn, cagr, sharpe, maxDrawdown, hitRate, observations: returns.length };
}

function annualReturns(rows, strategy, benchmark) {
  const grouped = new Map();
  rows.forEach((row) => {
    const year = row.date.slice(0, 4);
    if (!grouped.has(year)) grouped.set(year, []);
    grouped.get(year).push(row);
  });
  return [...grouped.entries()].map(([year, items]) => {
    const strat = items.reduce((wealth, row) => wealth * (1 + row.strategyReturn), 1) - 1;
    const bench = items.reduce((wealth, row) => wealth * (1 + row.benchmarkReturn), 1) - 1;
    return {
      Year: year,
      [strategy]: strat,
      [benchmark]: bench,
      Difference: strat - bench,
    };
  });
}

function setHtml(id, html) {
  const element = document.getElementById(id);
  if (element) element.innerHTML = html;
}

function fillSelect(select, options, selected) {
  select.innerHTML = options.map((option) => `<option value="${option}">${option}</option>`).join("");
  if (selected && options.includes(selected)) select.value = selected;
}

function setupControls() {
  const strategies = availableStrategies();
  fillSelect(document.getElementById("strategySelect"), strategies, "HRP Alpha Tilt");
  fillSelect(document.getElementById("benchmarkSelect"), strategies, "Real NIFTY50 Index");
  const dates = state.returns.map((row) => row.date).sort();
  document.getElementById("startDate").value = dates[0];
  document.getElementById("endDate").value = dates[dates.length - 1];
  document.querySelectorAll(".quick-buttons button").forEach((button) => {
    button.addEventListener("click", () => {
      const model = button.dataset.model;
      if (strategies.includes(model)) {
        document.getElementById("strategySelect").value = model;
        runSimulation();
      }
    });
  });
  document.getElementById("runButton").addEventListener("click", runSimulation);
  ["amountInput", "currency", "strategySelect", "benchmarkSelect", "startDate", "endDate"].forEach((id) => {
    document.getElementById(id).addEventListener("change", runSimulation);
  });
}

function renderKpis(strategy, benchmark, amount, symbol, strategyStats, benchmarkStats) {
  const profit = strategyStats.finalValue - amount;
  const benchmarkProfit = benchmarkStats.finalValue - amount;
  const finalDelta = strategyStats.finalValue - benchmarkStats.finalValue;
  const html = [
    ["Final Value", formatMoney(strategyStats.finalValue, symbol), `${strategy}: ${formatSignedPct(strategyStats.totalReturn)}`],
    ["Profit / Loss", formatMoney(profit, symbol), `benchmark P/L: ${formatMoney(benchmarkProfit, symbol)}`],
    ["Outperformance", formatMoney(finalDelta, symbol), `${strategy} minus ${benchmark}`],
    ["Sharpe", formatNumber(strategyStats.sharpe), `benchmark: ${formatNumber(benchmarkStats.sharpe)}`],
  ]
    .map(
      ([label, value, detail]) => `
        <article class="kpi">
          <span>${label}</span>
          <strong>${value}</strong>
          <small>${detail}</small>
        </article>
      `,
    )
    .join("");
  setHtml("kpiGrid", html);
}

function statLines(statsObject, amount, symbol) {
  const profit = statsObject.finalValue - amount;
  return [
    ["Final Value", formatMoney(statsObject.finalValue, symbol)],
    ["Profit", formatMoney(profit, symbol)],
    ["Total Return", formatPct(statsObject.totalReturn)],
    ["CAGR", formatPct(statsObject.cagr)],
    ["Sharpe", formatNumber(statsObject.sharpe)],
    ["Max Drawdown", formatPct(statsObject.maxDrawdown)],
    ["Hit Rate", formatPct(statsObject.hitRate)],
  ]
    .map(([label, value]) => `<div class="stat-line"><span>${label}</span><strong>${value}</strong></div>`)
    .join("");
}

function renderEvidence(strategy, benchmark, strategyStats, benchmarkStats) {
  const pair = state.pairwise.find((row) => row.Strategy === strategy && row.Baseline === benchmark);
  const metricRow = byStrategy(strategy);
  const benchMetric = byStrategy(benchmark);
  const sharpeDiff = asNumber(metricRow?.Sharpe, strategyStats.sharpe) - asNumber(benchMetric?.Sharpe, benchmarkStats.sharpe);
  const nwP = pair ? asNumber(pair["Newey-West p approx"], NaN) : NaN;
  const bootP = pair ? asNumber(pair["Bootstrap p one-sided"], NaN) : NaN;
  const text = pair
    ? `
      <p><strong>Pairwise test available.</strong></p>
      <p>Sharpe difference: <strong>${formatNumber(sharpeDiff)}</strong></p>
      <p>Newey-West p-value: <strong>${formatNumber(nwP, 3)}</strong></p>
      <p>Bootstrap p-value: <strong>${formatNumber(bootP, 3)}</strong></p>
    `
    : `
      <p><strong>No direct pairwise row for this exact selection.</strong></p>
      <p>Computed Sharpe difference over selected period: <strong>${formatNumber(strategyStats.sharpe - benchmarkStats.sharpe)}</strong></p>
      <p>Use HRP Alpha Tilt vs Real NIFTY50 for the strongest supported paper claim.</p>
    `;
  setHtml("evidenceBox", text);
}

function renderVerdict(strategy, benchmark, strategyStats, benchmarkStats) {
  const badge = document.getElementById("verdictBadge");
  const won = strategyStats.finalValue > benchmarkStats.finalValue;
  const sharpeWon = strategyStats.sharpe > benchmarkStats.sharpe;
  badge.className = `verdict ${won && sharpeWon ? "win" : won ? "neutral" : "loss"}`;
  badge.textContent = won && sharpeWon ? "Model wins" : won ? "Return wins" : "Benchmark wins";
  document.getElementById("resultTitle").textContent = `${strategy} vs ${benchmark}`;
}

function drawChart(strategySeries, benchmarkSeries, strategy, benchmark, symbol) {
  const canvas = document.getElementById("wealthChart");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = Math.max(320, Math.floor(rect.width * dpr));
  canvas.height = Math.floor(280 * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  const width = canvas.width / dpr;
  const height = canvas.height / dpr;
  ctx.clearRect(0, 0, width, height);
  const pad = { left: 58, right: 18, top: 24, bottom: 38 };
  const allValues = [...strategySeries, ...benchmarkSeries].map((point) => point.value);
  const min = Math.min(...allValues);
  const max = Math.max(...allValues);
  const range = Math.max(max - min, 1);
  const x = (index, n) => pad.left + (index / Math.max(n - 1, 1)) * (width - pad.left - pad.right);
  const y = (value) => pad.top + (1 - (value - min) / range) * (height - pad.top - pad.bottom);

  ctx.strokeStyle = "#d7ded4";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, height - pad.bottom);
  ctx.lineTo(width - pad.right, height - pad.bottom);
  ctx.stroke();

  function line(series, color) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    series.forEach((point, index) => {
      const px = x(index, series.length);
      const py = y(point.value);
      if (index === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();
  }

  line(benchmarkSeries, "#9b6b2f");
  line(strategySeries, "#1d6f77");

  ctx.fillStyle = "#17211c";
  ctx.font = "12px system-ui";
  ctx.fillText(`${strategy}`, pad.left, 16);
  ctx.fillStyle = "#9b6b2f";
  ctx.fillText(`${benchmark}`, pad.left + 170, 16);

  ctx.fillStyle = "#68736c";
  ctx.fillText(formatMoney(max, symbol), 8, pad.top + 8);
  ctx.fillText(formatMoney(min, symbol), 8, height - pad.bottom);
}

function renderTable(id, rows, columns, formatters = {}) {
  const head = `<thead><tr>${columns.map((col) => `<th>${col.label}</th>`).join("")}</tr></thead>`;
  const body = rows
    .map(
      (row) => `
        <tr>
          ${columns
            .map((col) => {
              const formatter = formatters[col.key];
              return `<td>${formatter ? formatter(row[col.key], row) : row[col.key]}</td>`;
            })
            .join("")}
        </tr>
      `,
    )
    .join("");
  setHtml(id, `${head}<tbody>${body}</tbody>`);
}

function renderAnnual(rows, strategy, benchmark) {
  renderTable(
    "annualTable",
    annualReturns(rows, strategy, benchmark),
    [
      { key: "Year", label: "Year" },
      { key: strategy, label: strategy },
      { key: benchmark, label: benchmark },
      { key: "Difference", label: "Diff" },
    ],
    {
      [strategy]: formatPct,
      [benchmark]: formatPct,
      Difference: formatSignedPct,
    },
  );
}

function renderLeaderboard() {
  const rows = state.metrics
    .filter((row) => preferredStrategies.includes(row.Strategy))
    .sort((a, b) => asNumber(b.Sharpe) - asNumber(a.Sharpe));
  renderTable(
    "leaderboardTable",
    rows,
    [
      { key: "Strategy", label: "Strategy" },
      { key: "CAGR", label: "CAGR" },
      { key: "Sharpe", label: "Sharpe" },
      { key: "Max Drawdown", label: "Max DD" },
      { key: "Avg Turnover", label: "Turnover" },
    ],
    {
      CAGR: formatPct,
      Sharpe: formatNumber,
      "Max Drawdown": formatPct,
      "Avg Turnover": formatPct,
    },
  );
}

function runSimulation() {
  const strategy = document.getElementById("strategySelect").value;
  const benchmark = document.getElementById("benchmarkSelect").value;
  const startDate = document.getElementById("startDate").value;
  const endDate = document.getElementById("endDate").value;
  const symbol = document.getElementById("currency").value;
  const amount = Math.max(1, asNumber(document.getElementById("amountInput").value, 100000));
  const rows = dailyRows(strategy, benchmark, startDate, endDate);
  const strategyStats = stats(rows, amount, "strategyReturn");
  const benchmarkStats = stats(rows, amount, "benchmarkReturn");

  document.getElementById("chartRange").textContent = `${startDate} to ${endDate} | ${strategyStats.observations} trading days`;
  renderVerdict(strategy, benchmark, strategyStats, benchmarkStats);
  renderKpis(strategy, benchmark, amount, symbol, strategyStats, benchmarkStats);
  setHtml("strategyStats", statLines(strategyStats, amount, symbol));
  setHtml("benchmarkStats", statLines(benchmarkStats, amount, symbol));
  renderEvidence(strategy, benchmark, strategyStats, benchmarkStats);
  drawChart(strategyStats.series, benchmarkStats.series, strategy, benchmark, symbol);
  renderAnnual(rows, strategy, benchmark);
}

async function boot() {
  const [returns, metrics, pairwise, claims] = await Promise.all([
    fetchCsv(dataPaths.returns),
    fetchCsv(dataPaths.metrics),
    fetchCsv(dataPaths.pairwise),
    fetchJson(dataPaths.claims),
  ]);
  state.returns = returns;
  state.metrics = metrics;
  state.pairwise = pairwise;
  state.claims = claims;
  const allowedClaim = document.getElementById("allowedClaim");
  const forbiddenClaim = document.getElementById("forbiddenClaim");
  if (allowedClaim) {
    allowedClaim.textContent = claims.allowed_claim || "The final model beats NIFTY50 in this frozen experiment.";
  }
  if (forbiddenClaim) {
    forbiddenClaim.textContent = claims.forbidden_claim || "Do not claim universal future superiority.";
  }
  setupControls();
  runSimulation();
}

boot().catch((error) => {
  document.body.innerHTML = `
    <main class="app">
      <section class="output-panel">
        <h1>Simulator failed to load</h1>
        <p>${error.message}</p>
        <p>Run a local HTTP server from the project root and open /frontend/index.html.</p>
      </section>
    </main>
  `;
});
