/* ==========================================================================
   Student Academic Performance Prediction - Interactive Frontend (Plotly.js)
   Talks to FastAPI backend at /api/* (Vercel Serverless Functions)
   ========================================================================== */

const state = {
  overview: null,
  dataset: null,
  eda: null,
  preprocessing: null,
  metrics: { A: null, B: null },
  currentModelExp: "A",
  sortCol: null,
  sortAsc: true,
  activeSection: "overview",
  dark: localStorage.getItem("student_ml_theme") === "dark",
};

// Escape HTML to avoid XSS when injecting values into table cells
function esc(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showError(msg) {
  const el = document.getElementById("globalError");
  el.textContent = msg;
  el.style.display = "block";
}

function clearError() {
  const el = document.getElementById("globalError");
  el.style.display = "none";
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body.detail) detail = body.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

// Compute simple OLS regression line y = m*x + b
function computeOLS(xs, ys) {
  const n = xs.length;
  if (n < 2) return null;
  let sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;
  for (let i = 0; i < n; i++) {
    sumX += xs[i];
    sumY += ys[i];
    sumXY += xs[i] * ys[i];
    sumXX += xs[i] * xs[i];
  }
  const denom = n * sumXX - sumX * sumX;
  if (Math.abs(denom) < 1e-12) return null;
  const slope = (n * sumXY - sumX * sumY) / denom;
  const intercept = (sumY - slope * sumX) / n;
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  return {
    x: [minX, maxX],
    y: [slope * minX + intercept, slope * maxX + intercept],
    slope,
    intercept,
  };
}

function mean(arr) {
  return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
}

function getPlotlyLayout(extra = {}) {
  const isDark = state.dark;
  const bg = isDark ? "#131c31" : "#ffffff";
  const fg = isDark ? "#e2e8f0" : "#0f172a";
  const grid = isDark ? "#253352" : "#e2e8f0";
  return {
    paper_bgcolor: bg,
    plot_bgcolor: bg,
    font: { color: fg, family: "Inter, system-ui, sans-serif", size: 12 },
    margin: { l: 55, r: 28, t: 54, b: 50 },
    xaxis: { gridcolor: grid, zerolinecolor: grid, ...(extra.xaxis || {}) },
    yaxis: { gridcolor: grid, zerolinecolor: grid, ...(extra.yaxis || {}) },
    ...Object.fromEntries(
      Object.entries(extra).filter(([k]) => k !== "xaxis" && k !== "yaxis")
    ),
  };
}

const PLOT_CFG = { responsive: true, displayModeBar: false };

// --------------------------------------------------------------------------
// Theme & Navigation
// --------------------------------------------------------------------------
function applyTheme() {
  document.body.classList.toggle("dark", state.dark);
  const btn = document.getElementById("themeToggle");
  btn.textContent = state.dark ? "☀️ Switch to Light Mode" : "🌙 Switch to Dark Mode";
  localStorage.setItem("student_ml_theme", state.dark ? "dark" : "light");
}

function reRenderActiveCharts() {
  if (state.activeSection === "overview" && state.overview) renderOverviewPlot();
  if (state.activeSection === "eda" && state.eda) renderEdaChart();
  if (state.activeSection === "models" && state.metrics[state.currentModelExp]) {
    renderModelCompPlot(state.metrics[state.currentModelExp]);
  }
  if (state.activeSection === "importance") loadFeatureImportance();
  if (state.activeSection === "diagnostics") loadDiagnostics();
}

function switchSection(section) {
  state.activeSection = section;
  clearError();
  document.querySelectorAll(".nav-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.section === section);
  });
  document.querySelectorAll(".page-section").forEach((s) => {
    s.classList.toggle("active", s.id === `sec-${section}`);
  });
  document.getElementById("sidebar").classList.remove("open");
  window.scrollTo({ top: 0, behavior: "smooth" });

  // Lazy-load section data
  if (section === "overview") loadOverview();
  else if (section === "explorer") loadExplorer();
  else if (section === "eda") loadEda();
  else if (section === "preprocessing") loadPreprocessing();
  else if (section === "models") loadModels(state.currentModelExp);
  else if (section === "importance") loadFeatureImportance();
  else if (section === "predict") buildPredictionForm();
  else if (section === "diagnostics") loadDiagnostics();
}

// --------------------------------------------------------------------------
// 1. Overview
// --------------------------------------------------------------------------
async function loadOverview() {
  try {
    if (!state.overview) {
      state.overview = await fetchJson("/api/overview");
    }
    const s = state.overview.stats;
    document.getElementById("ovZeroText").textContent =
      `${s.zero_grade_count} students (${s.zero_grade_rate}%)`;

    document.getElementById("overviewKpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Total Students</div>
        <div class="kpi-value">${s.total_students}</div>
        <div class="kpi-sub">UCI secondary records</div>
      </div>
      <div class="kpi-card teal">
        <div class="kpi-label">Total Features</div>
        <div class="kpi-value">${s.total_features}</div>
        <div class="kpi-sub">All columns included</div>
      </div>
      <div class="kpi-card green">
        <div class="kpi-label">Missing Values</div>
        <div class="kpi-value">${s.missing_values}</div>
        <div class="kpi-sub">100% complete dataset</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Average Grade</div>
        <div class="kpi-value">${s.avg_final_grade}</div>
        <div class="kpi-sub">Std: ${s.std_final_grade} / 20</div>
      </div>
      <div class="kpi-card amber">
        <div class="kpi-label">Highest Grade</div>
        <div class="kpi-value">${s.max_final_grade}</div>
        <div class="kpi-sub">Pass rate: ${s.pass_rate}%</div>
      </div>
      <div class="kpi-card rose">
        <div class="kpi-label">Lowest Grade</div>
        <div class="kpi-value">${s.min_final_grade}</div>
        <div class="kpi-sub">${s.zero_grade_count} zero scores</div>
      </div>
    `;
    renderOverviewPlot();
  } catch (err) {
    showError(`Failed to load overview: ${err.message}`);
  }
}

function renderOverviewPlot() {
  const s = state.overview.stats;
  const g3 = state.overview.g3_values;
  Plotly.newPlot(
    "overviewG3Plot",
    [
      {
        x: g3,
        type: "histogram",
        xbins: { start: -0.5, end: 20.5, size: 1 },
        marker: { color: "#2563eb", opacity: 0.85 },
        name: "Students",
      },
    ],
    getPlotlyLayout({
      title: "Final Mathematics Grade Distribution (G3)",
      xaxis: { title: "Final Grade (0–20 Scale)", dtick: 2, range: [-0.5, 20.5] },
      yaxis: { title: "Number of Students" },
      shapes: [
        { type: "line", x0: 10, x1: 10, y0: 0, y1: 1, yref: "paper", line: { color: "#e11d48", dash: "dash", width: 2 } },
        { type: "line", x0: s.avg_final_grade, x1: s.avg_final_grade, y0: 0, y1: 1, yref: "paper", line: { color: "#10b981", dash: "dot", width: 2 } },
        { type: "line", x0: s.median_final_grade, x1: s.median_final_grade, y0: 0, y1: 1, yref: "paper", line: { color: "#f59e0b", dash: "dashdot", width: 2 } },
      ],
      annotations: [
        { x: 10, y: 1.0, yref: "paper", text: "Pass (10)", showarrow: false, font: { color: "#e11d48", size: 11 }, yanchor: "bottom", xanchor: "right" },
        { x: s.avg_final_grade, y: 0.94, yref: "paper", text: `Mean: ${s.avg_final_grade}`, showarrow: false, font: { color: "#10b981", size: 11 }, xanchor: "left" },
        { x: s.median_final_grade, y: 0.86, yref: "paper", text: `Median: ${s.median_final_grade}`, showarrow: false, font: { color: "#f59e0b", size: 11 }, xanchor: "left" },
      ],
    }),
    PLOT_CFG
  );
}

// --------------------------------------------------------------------------
// 2. Dataset Explorer
// --------------------------------------------------------------------------
async function loadExplorer() {
  try {
    if (!state.dataset) {
      state.dataset = await fetchJson("/api/dataset");
    }
    renderDatasetTable();
    renderDictionary();
    renderDescStats();
    renderQuality();
  } catch (err) {
    showError(`Failed to load dataset: ${err.message}`);
  }
}

function renderDatasetTable() {
  const ds = state.dataset;
  if (!ds) return;

  const query = document.getElementById("filterSearch").value.trim().toLowerCase();
  const school = document.getElementById("filterSchool").value;
  const sex = document.getElementById("filterSex").value;
  const minG3 = parseInt(document.getElementById("filterMinG3").value, 10) || 0;
  const viewMode = document.getElementById("filterView").value;
  document.getElementById("minG3Val").textContent = String(minG3);

  let rows = ds.records.filter((r) => {
    if (school !== "ALL" && r.school !== school) return false;
    if (sex !== "ALL" && r.sex !== sex) return false;
    if (Number(r.G3) < minG3) return false;
    if (query) {
      const joined = Object.values(r).join(" ").toLowerCase();
      if (!joined.includes(query)) return false;
    }
    return true;
  });

  if (state.sortCol) {
    const col = state.sortCol;
    const asc = state.sortAsc ? 1 : -1;
    rows = [...rows].sort((a, b) => {
      const va = a[col], vb = b[col];
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * asc;
      return String(va).localeCompare(String(vb)) * asc;
    });
  }

  const totalFiltered = rows.length;
  if (viewMode === "HEAD") rows = rows.slice(0, 5);
  else if (viewMode === "TAIL") rows = rows.slice(-5);

  document.getElementById("filterCount").textContent =
    `Showing ${rows.length} of ${totalFiltered} filtered records (${ds.total_rows} total)`;

  const thead = document.querySelector("#datasetTable thead");
  const tbody = document.querySelector("#datasetTable tbody");

  thead.innerHTML =
    "<tr>" +
    ds.columns
      .map((c) => {
        const arrow = state.sortCol === c ? (state.sortAsc ? " ▲" : " ▼") : "";
        return `<th class="sortable" data-col="${esc(c)}">${esc(c)}${arrow}</th>`;
      })
      .join("") +
    "</tr>";

  thead.querySelectorAll("th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const c = th.dataset.col;
      if (state.sortCol === c) state.sortAsc = !state.sortAsc;
      else {
        state.sortCol = c;
        state.sortAsc = true;
      }
      renderDatasetTable();
    });
  });

  tbody.innerHTML = rows
    .map(
      (r) =>
        "<tr>" + ds.columns.map((c) => `<td>${esc(r[c])}</td>`).join("") + "</tr>"
    )
    .join("");
}

function renderDictionary() {
  const ds = state.dataset;
  document.querySelector("#dictTable tbody").innerHTML = ds.column_details
    .map(
      (d) => `
      <tr>
        <td><code><strong>${esc(d["Column Name"])}</strong></code></td>
        <td>${esc(d["Group"])}</td>
        <td>${esc(d["Data Type"])}</td>
        <td>${esc(d["Unique Count"])}</td>
        <td>${esc(d["Sample Values"])}</td>
        <td class="wrap">${esc(d["Description"])}</td>
      </tr>`
    )
    .join("");

  const groupHtml = Object.entries(ds.feature_groups)
    .map(([groupName, cols]) => {
      const items = cols
        .map((c) => {
          const m = ds.feature_metadata[c] || {};
          return `<li><code><strong>${esc(c)}</strong></code> (${esc(m.type || "")}): ${esc(m.description || "")}</li>`;
        })
        .join("");
      return `<details><summary>📁 ${esc(groupName)} (${cols.length} features)</summary><ul style="margin:6px 0 0;padding-left:20px;">${items}</ul></details>`;
    })
    .join("");
  document.getElementById("groupCards").innerHTML = groupHtml;
}

function renderDescStats() {
  const stats = state.dataset.descriptive_stats;
  if (!stats.length) return;
  const cols = Object.keys(stats[0]);
  document.querySelector("#descStatsTable thead").innerHTML =
    "<tr>" + cols.map((c) => `<th>${esc(c)}</th>`).join("") + "</tr>";
  document.querySelector("#descStatsTable tbody").innerHTML = stats
    .map(
      (row) =>
        "<tr>" +
        cols
          .map((c) => {
            const v = row[c];
            return `<td>${typeof v === "number" ? v.toFixed(2) : esc(v)}</td>`;
          })
          .join("") +
        "</tr>"
    )
    .join("");
}

function renderQuality() {
  const ds = state.dataset;
  document.getElementById("qualityCards").innerHTML = `
    <div class="kpi-card green">
      <div class="kpi-label">Missing Values</div>
      <div class="kpi-value">${ds.missing_values}</div>
      <div class="kpi-sub">${ds.missing_values === 0 ? "Clean — no NaN values" : "Imputation needed"}</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-label">Duplicate Rows</div>
      <div class="kpi-value">${ds.duplicate_records}</div>
      <div class="kpi-sub">${ds.duplicate_records === 0 ? "All 395 students unique" : "Duplicates detected"}</div>
    </div>
    <div class="kpi-card rose">
      <div class="kpi-label">Zero Final Grades (G3 = 0)</div>
      <div class="kpi-value">${ds.zero_grade_count}</div>
      <div class="kpi-sub">${ds.zero_grade_rate}% of students</div>
    </div>
  `;
}

// --------------------------------------------------------------------------
// 3. Exploratory Data Analysis (All 12 Charts)
// --------------------------------------------------------------------------
async function loadEda() {
  try {
    if (!state.eda) {
      state.eda = await fetchJson("/api/eda");
    }
    renderEdaChart();
  } catch (err) {
    showError(`Failed to load EDA data: ${err.message}`);
  }
}

function renderEdaChart() {
  if (!state.eda) return;
  const choice = document.getElementById("edaSelect").value;
  const recs = state.eda.records;
  const h = state.eda.highlights;
  const expEl = document.getElementById("edaExplanation");
  const passLine = { type: "line", x0: 0, x1: 1, xref: "paper", y0: 10, y1: 10, line: { color: "#e11d48", dash: "dash", width: 1.8 } };

  let traces = [];
  let layout = {};
  let text = "";

  if (choice === "1") {
    traces = [{
      x: recs.map((r) => r.G3),
      type: "histogram",
      xbins: { start: -0.5, end: 20.5, size: 1 },
      marker: { color: "#2563eb", opacity: 0.85 },
    }];
    layout = {
      title: "1. Final Mathematics Grade Distribution (G3)",
      xaxis: { title: "Final Grade (0–20)", dtick: 2, range: [-0.5, 20.5] },
      yaxis: { title: "Number of Students" },
      shapes: [
        { type: "line", x0: 10, x1: 10, y0: 0, y1: 1, yref: "paper", line: { color: "#e11d48", dash: "dash", width: 2 } },
        { type: "line", x0: h.mean_g3, x1: h.mean_g3, y0: 0, y1: 1, yref: "paper", line: { color: "#10b981", dash: "dot", width: 2 } },
      ],
    };
    text = `Most passing students cluster around 10–12 (mean = ${h.mean_g3}, median = ${h.median_g3}). However, ${h.zero_g3_count} students (${h.zero_g3_pct}%) have G3 = 0, reflecting exam absences or course withdrawals.`;
  } else if (choice === "2") {
    const labels = { 1: "1: < 2 hrs", 2: "2: 2–5 hrs", 3: "3: 5–10 hrs", 4: "4: > 10 hrs" };
    const colors = ["#6366f1", "#2563eb", "#0d9488", "#10b981"];
    traces = [1, 2, 3, 4].map((k, idx) => ({
      y: recs.filter((r) => r.studytime === k).map((r) => r.G3),
      type: "box",
      name: labels[k],
      boxpoints: "all",
      jitter: 0.35,
      pointpos: -1.5,
      marker: { color: colors[idx], size: 5, opacity: 0.65 },
    }));
    layout = { title: "2. Weekly Study Time vs Final Grade (G3)", yaxis: { title: "Final Grade (G3)" }, shapes: [passLine], showlegend: false };
    text = "Students who report studying more hours per week tend to show slightly higher median grades, though wide overlap proves study quality and prior background also matter.";
  } else if (choice === "3") {
    const xs = recs.map((r) => r.absences);
    const ys = recs.map((r) => r.G3);
    const ols = computeOLS(xs, ys);
    traces = [{
      x: xs, y: ys, mode: "markers", type: "scatter", name: "Students",
      marker: { color: ys, colorscale: "Viridis", size: 8, opacity: 0.8 },
    }];
    if (ols) traces.push({ x: ols.x, y: ols.y, mode: "lines", name: "OLS Trendline", line: { color: "#e11d48", width: 2.5 } });
    layout = { title: "3. School Absences vs Final Grade (G3)", xaxis: { title: "Number of Absences" }, yaxis: { title: "Final Grade (G3)" }, shapes: [passLine] };
    text = `Most students have fewer than 10 absences. The Pearson correlation with G3 is r = ${h.absences_g3_corr}, showing only a weak linear pattern because several zero-absence students still received G3 = 0.`;
  } else if (choice === "4") {
    const map = { 0: "0 Failures", 1: "1 Failure", 2: "2 Failures", 3: "3+ Failures" };
    const colors = ["#10b981", "#f59e0b", "#f97316", "#e11d48"];
    traces = [0, 1, 2, 3].map((k, idx) => ({
      y: recs.filter((r) => (k < 3 ? r.failures === k : r.failures >= 3)).map((r) => r.G3),
      type: "violin",
      name: map[k],
      box: { visible: true },
      points: "all",
      marker: { color: colors[idx], size: 4, opacity: 0.6 },
    }));
    layout = { title: "4. Previous Class Failures vs Final Grade (G3)", yaxis: { title: "Final Grade (G3)" }, shapes: [passLine], showlegend: false };
    text = `Past class failures show one of the strongest negative associations with G3 (r = ${h.failures_g3_corr}). Students with 0 past failures achieve noticeably higher median grades than those with 1, 2, or 3+ failures.`;
  } else if (choice === "5") {
    const ages = [...new Set(recs.map((r) => r.age))].sort((a, b) => a - b);
    traces = ages.map((a) => ({
      y: recs.filter((r) => r.age === a).map((r) => r.G3),
      type: "box",
      name: `Age ${a}`,
      boxpoints: "all",
      jitter: 0.3,
      marker: { size: 5, opacity: 0.65 },
    }));
    layout = { title: "5. Student Age vs Final Grade (G3)", yaxis: { title: "Final Grade (G3)" }, shapes: [passLine], showlegend: false };
    text = "Most students are aged 15–18. Older students (19–22) are fewer in number and often have repeated grades, which coincides with lower average scores in this sample.";
  } else if (choice === "6") {
    const levels = ["0", "1", "2", "3", "4"];
    const lbl = ["0: None", "1: 4th Grade", "2: 5th–9th", "3: Secondary", "4: Higher"];
    traces = [
      {
        x: lbl,
        y: levels.map((k) => state.eda.parental_edu_means.Medu[k] ?? null),
        type: "bar",
        name: "Mother (Medu)",
        marker: { color: "#2563eb" },
        text: levels.map((k) => state.eda.parental_edu_means.Medu[k] ?? ""),
        textposition: "auto",
      },
      {
        x: lbl,
        y: levels.map((k) => state.eda.parental_edu_means.Fedu[k] ?? null),
        type: "bar",
        name: "Father (Fedu)",
        marker: { color: "#0d9488" },
        text: levels.map((k) => state.eda.parental_edu_means.Fedu[k] ?? ""),
        textposition: "auto",
      },
    ];
    layout = { title: "6. Parental Education Level vs Average Final Grade (G3)", barmode: "group", yaxis: { title: "Mean Final Grade (G3)" }, shapes: [passLine] };
    text = "Higher parental education levels (especially level 4: higher education) are associated with higher average student grades, though very few parents fall in level 0.";
  } else if (choice === "7") {
    const xs = recs.map((r) => r.G1);
    const ys = recs.map((r) => r.G3);
    const ols = computeOLS(xs, ys);
    traces = [
      { x: xs, y: ys, mode: "markers", type: "scatter", name: "Students", marker: { color: recs.map((r) => r.failures), colorscale: "Plasma", size: 8, opacity: 0.85, colorbar: { title: "Failures" } } },
      { x: [0, 20], y: [0, 20], mode: "lines", name: "y = x", line: { color: "#94a3b8", dash: "dot" } },
    ];
    if (ols) traces.push({ x: ols.x, y: ols.y, mode: "lines", name: "OLS Trendline", line: { color: "#2563eb", width: 2.5 } });
    layout = { title: "7. First-Period Grade (G1) vs Final Grade (G3)", xaxis: { title: "G1 Grade (0–20)", range: [-0.5, 20.5] }, yaxis: { title: "G3 Grade (0–20)", range: [-0.5, 20.5] } };
    text = `G1 has a very strong positive correlation with G3 (r = ${h.g1_g3_corr}). Students who perform well in the first period usually maintain strong final grades.`;
  } else if (choice === "8") {
    const xs = recs.map((r) => r.G2);
    const ys = recs.map((r) => r.G3);
    const ols = computeOLS(xs, ys);
    traces = [
      { x: xs, y: ys, mode: "markers", type: "scatter", name: "Students", marker: { color: recs.map((r) => r.studytime), colorscale: "Viridis", size: 8, opacity: 0.85, colorbar: { title: "Studytime" } } },
      { x: [0, 20], y: [0, 20], mode: "lines", name: "y = x", line: { color: "#94a3b8", dash: "dot" } },
    ];
    if (ols) traces.push({ x: ols.x, y: ols.y, mode: "lines", name: "OLS Trendline", line: { color: "#0d9488", width: 2.5 } });
    layout = { title: "8. Second-Period Grade (G2) vs Final Grade (G3)", xaxis: { title: "G2 Grade (0–20)", range: [-0.5, 20.5] }, yaxis: { title: "G3 Grade (0–20)", range: [-0.5, 20.5] } };
    text = `G2 has the strongest linear correlation with G3 (r = ${h.g2_g3_corr}). This explains why adding G1 and G2 in Experiment B dramatically improves prediction accuracy.`;
  } else if (choice === "9") {
    const cm = state.eda.correlation_matrix;
    traces = [{
      x: cm.labels,
      y: cm.labels,
      z: cm.z,
      type: "heatmap",
      colorscale: "RdBu",
      reversescale: true,
      zmin: -1,
      zmax: 1,
      text: cm.z.map((row) => row.map((v) => v.toFixed(2))),
      texttemplate: "%{text}",
      textfont: { size: 9 },
    }];
    layout = {
      title: "9. Pearson Correlation Heatmap (Numerical & Ordinal Features)",
      xaxis: { tickangle: -45 },
      yaxis: { autorange: "reversed" },
      margin: { l: 80, r: 20, t: 54, b: 85 },
    };
    text = "Red indicates positive correlation and blue indicates negative correlation. G1 and G2 correlate most strongly with G3; past failures show the strongest negative correlation.";
  } else if (choice === "10") {
    const fVals = recs.filter((r) => r.sex === "F").map((r) => r.G3);
    const mVals = recs.filter((r) => r.sex === "M").map((r) => r.G3);
    traces = [
      { y: fVals, type: "box", name: `Female (F, avg ${mean(fVals).toFixed(2)})`, boxpoints: "all", jitter: 0.35, marker: { color: "#ec4899", size: 5, opacity: 0.6 } },
      { y: mVals, type: "box", name: `Male (M, avg ${mean(mVals).toFixed(2)})`, boxpoints: "all", jitter: 0.35, marker: { color: "#3b82f6", size: 5, opacity: 0.6 } },
    ];
    layout = { title: "10. Gender-Wise Academic Performance (G3)", yaxis: { title: "Final Grade (G3)" }, shapes: [passLine], showlegend: false };
    text = `Both groups show broadly overlapping distributions (Female avg = ${mean(fVals).toFixed(2)}, Male avg = ${mean(mVals).toFixed(2)}), with individual student variation far larger than the group difference.`;
  } else if (choice === "11") {
    const uVals = recs.filter((r) => r.address === "U").map((r) => r.G3);
    const rVals = recs.filter((r) => r.address === "R").map((r) => r.G3);
    traces = [
      { y: uVals, type: "box", name: `Urban (U, avg ${mean(uVals).toFixed(2)})`, boxpoints: "all", jitter: 0.35, marker: { color: "#10b981", size: 5, opacity: 0.6 } },
      { y: rVals, type: "box", name: `Rural (R, avg ${mean(rVals).toFixed(2)})`, boxpoints: "all", jitter: 0.35, marker: { color: "#f59e0b", size: 5, opacity: 0.6 } },
    ];
    layout = { title: "11. Urban vs Rural Student Performance (G3)", yaxis: { title: "Final Grade (G3)" }, shapes: [passLine], showlegend: false };
    text = `Urban students average ${mean(uVals).toFixed(2)} compared to ${mean(rVals).toFixed(2)} for rural students. Longer travel times and resource differences are possible contextual factors.`;
  } else if (choice === "12") {
    const gpVals = recs.filter((r) => r.school === "GP").map((r) => r.G3);
    const msVals = recs.filter((r) => r.school === "MS").map((r) => r.G3);
    traces = [
      { y: gpVals, type: "box", name: `Gabriel Pereira (GP, n=${gpVals.length})`, boxpoints: "all", jitter: 0.35, marker: { color: "#8b5cf6", size: 5, opacity: 0.6 } },
      { y: msVals, type: "box", name: `Mousinho da Silveira (MS, n=${msVals.length})`, boxpoints: "all", jitter: 0.35, marker: { color: "#06b6d4", size: 5, opacity: 0.6 } },
    ];
    layout = { title: "12. School-Wise Academic Performance (G3)", yaxis: { title: "Final Grade (G3)" }, shapes: [passLine], showlegend: false };
    text = `Gabriel Pereira (n=${gpVals.length}) makes up most of the sample (avg = ${mean(gpVals).toFixed(2)}) compared to Mousinho da Silveira (n=${msVals.length}, avg = ${mean(msVals).toFixed(2)}). Because sample sizes differ strongly, comparisons should be interpreted cautiously.`;
  }

  Plotly.newPlot("edaPlot", traces, getPlotlyLayout(layout), PLOT_CFG);
  expEl.innerHTML = `<strong>Simple English Explanation:</strong> ${esc(text)}`;
}

// --------------------------------------------------------------------------
// 4. Preprocessing
// --------------------------------------------------------------------------
async function loadPreprocessing() {
  try {
    if (!state.preprocessing) {
      state.preprocessing = await fetchJson("/api/preprocessing");
    }
    const p = state.preprocessing;
    const pills = (arr) => `<div class="pill-list">${arr.map((x) => `<span class="pill">${esc(x)}</span>`).join("")}</div>`;

    document.getElementById("prepFeatureCards").innerHTML = `
      <div class="card">
        <h3>🔲 Binary Categorical (${p.binary_features.length})</h3>
        <p style="font-size:0.84rem;color:var(--text-muted);margin:0;">Encoded with <code>OneHotEncoder(drop='first')</code> to avoid multicollinearity.</p>
        ${pills(p.binary_features)}
      </div>
      <div class="card">
        <h3>🏷️ Nominal Multi-Class (${p.nominal_features.length})</h3>
        <p style="font-size:0.84rem;color:var(--text-muted);margin:0;">Encoded with <code>OneHotEncoder(handle_unknown='ignore')</code> so no false ordering is imposed.</p>
        ${pills(p.nominal_features)}
      </div>
      <div class="card">
        <h3>📏 Ordinal &amp; Numerical</h3>
        <p style="font-size:0.84rem;color:var(--text-muted);margin:0;">Standardized via <code>StandardScaler</code> fitted strictly on training data (<code>X_train</code>).</p>
        <p style="font-size:0.78rem;font-weight:700;margin:10px 0 2px;">Ordinal:</p>
        ${pills(p.ordinal_features)}
        <p style="font-size:0.78rem;font-weight:700;margin:10px 0 2px;">Continuous (Exp B adds G1, G2):</p>
        ${pills(p.numerical_exp_b)}
      </div>
    `;

    document.querySelector("#outlierTable tbody").innerHTML = p.outliers
      .map(
        (o) => `
        <tr>
          <td><code><strong>${esc(o.feature)}</strong></code></td>
          <td>${o.Q1}</td>
          <td>${o.Q3}</td>
          <td>${o.IQR}</td>
          <td>${o.lower_bound}</td>
          <td>${o.upper_bound}</td>
          <td>${o.outlier_count}</td>
          <td>${o.outlier_percentage}%</td>
          <td>${esc(JSON.stringify(o.outlier_values))}</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    showError(`Failed to load preprocessing info: ${err.message}`);
  }
}

// --------------------------------------------------------------------------
// 5. Model Training & Comparison
// --------------------------------------------------------------------------
async function loadModels(exp) {
  state.currentModelExp = exp;
  document.querySelectorAll("#modelExpSwitch .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.exp === exp);
  });
  try {
    if (!state.metrics[exp]) {
      state.metrics[exp] = await fetchJson(`/api/metrics?experiment=${exp}`);
    }
    const data = state.metrics[exp];
    document.getElementById("modelExpTitle").textContent =
      `Performance Comparison Table — Experiment ${exp}: ${data.description}`;

    document.querySelector("#modelCompTable tbody").innerHTML = data.comparison_table
      .map(
        (r, i) => `
        <tr>
          <td>${i === 0 ? '<span class="badge badge-best">#1 Best</span>' : i + 1}</td>
          <td><strong>${esc(r["Model"])}</strong></td>
          <td>${Number(r["MAE (Test)"]).toFixed(3)}</td>
          <td>${Number(r["RMSE (Test)"]).toFixed(3)}</td>
          <td>${Number(r["R² Score (Test)"]).toFixed(3)}</td>
          <td>${esc(r["MAE (5-Fold CV)"])}</td>
          <td>${Number(r["R² (Train)"]).toFixed(3)}</td>
        </tr>`
      )
      .join("");

    renderModelCompPlot(data);

    const best = data.comparison_table[0];
    document.getElementById("modelInsight").innerHTML =
      exp === "A"
        ? `<strong>Experiment A Insight (No G1 &amp; G2):</strong> Best model is <strong>${esc(best.Model)}</strong> (RMSE = ${best["RMSE (Test)"]}, MAE = ${best["MAE (Test)"]}, R² = ${best["R² Score (Test)"]}). Predicting final grades solely from background, lifestyle, and attendance is naturally noisy, yet tree ensembles clearly outperform the mean baseline.`
        : `<strong>Experiment B Insight (With G1 &amp; G2):</strong> Best model is <strong>${esc(best.Model)}</strong> (RMSE = ${best["RMSE (Test)"]}, MAE = ${best["MAE (Test)"]}, R² = ${best["R² Score (Test)"]}). Adding prior exam grades cuts MAE by more than half and dramatically increases explained variance (R²).`;
  } catch (err) {
    showError(`Failed to load model metrics: ${err.message}`);
  }
}

function renderModelCompPlot(data) {
  const rows = [...data.comparison_table].reverse();
  const models = rows.map((r) => r.Model);
  const gridColor = state.dark ? "#253352" : "#e2e8f0";
  Plotly.newPlot(
    "modelCompPlot",
    [
      { y: models, x: rows.map((r) => r["MAE (Test)"]), type: "bar", orientation: "h", name: "MAE ↓", marker: { color: "#3b82f6" }, xaxis: "x", yaxis: "y", text: rows.map((r) => Number(r["MAE (Test)"]).toFixed(2)), textposition: "auto" },
      { y: models, x: rows.map((r) => r["RMSE (Test)"]), type: "bar", orientation: "h", name: "RMSE ↓", marker: { color: "#e11d48" }, xaxis: "x2", yaxis: "y", text: rows.map((r) => Number(r["RMSE (Test)"]).toFixed(2)), textposition: "auto" },
      { y: models, x: rows.map((r) => r["R² Score (Test)"]), type: "bar", orientation: "h", name: "R² ↑", marker: { color: "#10b981" }, xaxis: "x3", yaxis: "y", text: rows.map((r) => Number(r["R² Score (Test)"]).toFixed(2)), textposition: "auto" },
    ],
    getPlotlyLayout({
      title: `Experiment ${data.experiment}: Test MAE, RMSE & R² Across All Models`,
      xaxis: { domain: [0, 0.29], title: "MAE (Lower is Better)" },
      xaxis2: { domain: [0.35, 0.64], title: "RMSE (Lower is Better)", gridcolor: gridColor, zerolinecolor: gridColor },
      xaxis3: { domain: [0.70, 1.0], title: "R² (Higher is Better)", gridcolor: gridColor, zerolinecolor: gridColor },
      yaxis: { automargin: true },
      margin: { l: 215, r: 20, t: 54, b: 54 },
      showlegend: false,
    }),
    PLOT_CFG
  );
}

// --------------------------------------------------------------------------
// 6. Feature Importance
// --------------------------------------------------------------------------
async function loadFeatureImportance() {
  const exp = document.getElementById("fiExp").value;
  const model = document.getElementById("fiModel").value;
  try {
    const data = await fetchJson(
      `/api/feature-importance?experiment=${encodeURIComponent(exp)}&model_name=${encodeURIComponent(model)}`
    );
    document.getElementById("fiMethodBadge").innerHTML =
      `Method Used: <span class="badge">${esc(data.method)}</span>`;

    const top = [...data.top_features].reverse();
    Plotly.newPlot(
      "fiPlot",
      [
        {
          y: top.map((t) => t.feature),
          x: top.map((t) => t.importance),
          type: "bar",
          orientation: "h",
          marker: { color: top.map((t) => t.importance), colorscale: "Blues" },
          text: top.map((t) => `${t.relative_pct.toFixed(1)}%`),
          textposition: "auto",
        },
      ],
      getPlotlyLayout({
        title: `Top 10 Predictive Features — ${model} (Exp ${exp})`,
        xaxis: { title: "Importance Score" },
        margin: { l: 170, r: 25, t: 54, b: 50 },
      }),
      PLOT_CFG
    );

    document.querySelector("#fiTable tbody").innerHTML = data.top_features
      .map(
        (t) => `
        <tr>
          <td>#${t.rank}</td>
          <td><code><strong>${esc(t.feature)}</strong></code></td>
          <td>${t.importance.toFixed(4)}</td>
          <td>${t.relative_pct.toFixed(2)}%</td>
        </tr>`
      )
      .join("");

    document.querySelector("#fiGroupedTable tbody").innerHTML = data.grouped_features
      .map(
        (g) => `
        <tr>
          <td><code><strong>${esc(g.base_feature)}</strong></code></td>
          <td>${g.cumulative_importance.toFixed(4)}</td>
          <td>${g.importance_pct.toFixed(2)}%</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    showError(`Failed to load feature importance: ${err.message}`);
  }
}

// --------------------------------------------------------------------------
// 7. Student Grade Prediction Simulator
// --------------------------------------------------------------------------
const FORM_SCHEMA = [
  {
    title: "A. Student Information",
    fields: [
      { name: "school", label: "School", type: "select", def: "GP", opts: [["GP", "Gabriel Pereira (GP)"], ["MS", "Mousinho da Silveira (MS)"]] },
      { name: "sex", label: "Sex", type: "select", def: "F", opts: [["F", "Female (F)"], ["M", "Male (M)"]] },
      { name: "age", label: "Age (Years)", type: "range", min: 15, max: 22, def: 17 },
      { name: "address", label: "Address Zone", type: "select", def: "U", opts: [["U", "Urban (U)"], ["R", "Rural (R)"]] },
      { name: "famsize", label: "Family Size", type: "select", def: "GT3", opts: [["GT3", "> 3 Members (GT3)"], ["LE3", "≤ 3 Members (LE3)"]] },
      { name: "Pstatus", label: "Parents' Cohabitation", type: "select", def: "T", opts: [["T", "Living Together (T)"], ["A", "Apart (A)"]] },
      { name: "reason", label: "Reason for School", type: "select", def: "course", opts: [["course", "Course preference"], ["reputation", "Reputation"], ["home", "Close to home"], ["other", "Other"]] },
      { name: "guardian", label: "Guardian", type: "select", def: "mother", opts: [["mother", "Mother"], ["father", "Father"], ["other", "Other"]] },
    ],
  },
  {
    title: "B. Family Background",
    fields: [
      { name: "Medu", label: "Mother's Education (Medu)", type: "select", def: "2", isNum: true, opts: [["0", "0 - None"], ["1", "1 - Primary (4th)"], ["2", "2 - 5th to 9th"], ["3", "3 - Secondary"], ["4", "4 - Higher"]] },
      { name: "Fedu", label: "Father's Education (Fedu)", type: "select", def: "2", isNum: true, opts: [["0", "0 - None"], ["1", "1 - Primary (4th)"], ["2", "2 - 5th to 9th"], ["3", "3 - Secondary"], ["4", "4 - Higher"]] },
      { name: "Mjob", label: "Mother's Job", type: "select", def: "other", opts: [["teacher", "Teacher"], ["health", "Health"], ["services", "Civil services"], ["at_home", "At home"], ["other", "Other"]] },
      { name: "Fjob", label: "Father's Job", type: "select", def: "other", opts: [["teacher", "Teacher"], ["health", "Health"], ["services", "Civil services"], ["at_home", "At home"], ["other", "Other"]] },
      { name: "famrel", label: "Family Relationship (1–5)", type: "range", min: 1, max: 5, def: 4 },
      { name: "traveltime", label: "Travel Time (1–4)", type: "range", min: 1, max: 4, def: 1 },
      { name: "famsup", label: "Family Educational Support", type: "select", def: "no", opts: [["yes", "Yes"], ["no", "No"]] },
      { name: "schoolsup", label: "Extra School Support", type: "select", def: "no", opts: [["no", "No"], ["yes", "Yes"]] },
    ],
  },
  {
    title: "C. Academic Information & Habits",
    fields: [
      { name: "studytime", label: "Weekly Study Time (1–4)", type: "range", min: 1, max: 4, def: 2 },
      { name: "failures", label: "Past Class Failures (0–4)", type: "range", min: 0, max: 4, def: 0 },
      { name: "paid", label: "Extra Paid Math Classes", type: "select", def: "no", opts: [["no", "No"], ["yes", "Yes"]] },
      { name: "higher", label: "Desire for Higher Ed", type: "select", def: "yes", opts: [["yes", "Yes"], ["no", "No"]] },
      { name: "absences", label: "School Absences (0–93)", type: "range", min: 0, max: 93, def: 4 },
      { name: "activities", label: "Extracurricular Activities", type: "select", def: "no", opts: [["no", "No"], ["yes", "Yes"]] },
      { name: "nursery", label: "Attended Nursery School", type: "select", def: "yes", opts: [["yes", "Yes"], ["no", "No"]] },
      { name: "internet", label: "Home Internet Access", type: "select", def: "yes", opts: [["yes", "Yes"], ["no", "No"]] },
    ],
  },
  {
    title: "D. Lifestyle & Health",
    fields: [
      { name: "freetime", label: "Free Time After School (1–5)", type: "range", min: 1, max: 5, def: 3 },
      { name: "goout", label: "Going Out (1–5)", type: "range", min: 1, max: 5, def: 3 },
      { name: "Dalc", label: "Weekday Alcohol (1–5)", type: "range", min: 1, max: 5, def: 1 },
      { name: "Walc", label: "Weekend Alcohol (1–5)", type: "range", min: 1, max: 5, def: 1 },
      { name: "health", label: "Health Status (1–5)", type: "range", min: 1, max: 5, def: 4 },
      { name: "romantic", label: "Romantic Relationship", type: "select", def: "no", opts: [["no", "No"], ["yes", "Yes"]] },
    ],
  },
];

let formBuilt = false;

function buildPredictionForm() {
  const container = document.getElementById("predFormFields");
  const exp = document.getElementById("predExp").value;

  if (!formBuilt) {
    let html = "";
    FORM_SCHEMA.forEach((group) => {
      html += `<div class="form-group-title">${esc(group.title)}</div><div class="grid-4">`;
      group.fields.forEach((f) => {
        if (f.type === "select") {
          const opts = f.opts
            .map(([v, label]) => `<option value="${esc(v)}" ${v === String(f.def) ? "selected" : ""}>${esc(label)}</option>`)
            .join("");
          html += `<div><label for="f_${f.name}">${esc(f.label)}</label><select id="f_${f.name}" name="${f.name}" data-num="${f.isNum ? 1 : 0}">${opts}</select></div>`;
        } else {
          html += `<div><div class="slider-row"><span>${esc(f.label)}</span><span class="slider-val" id="v_${f.name}">${f.def}</span></div><input type="range" id="f_${f.name}" name="${f.name}" min="${f.min}" max="${f.max}" value="${f.def}" data-num="1" /></div>`;
        }
      });
      html += `</div>`;
    });

    html += `<div id="expBGradesBlock" style="display:none;">
      <div class="form-group-title">E. Prior Examination Grades (Experiment B Only)</div>
      <div class="grid-2">
        <div><div class="slider-row"><span>First-Period Grade — G1 (0–20)</span><span class="slider-val" id="v_G1">11</span></div><input type="range" id="f_G1" name="G1" min="0" max="20" value="11" data-num="1" /></div>
        <div><div class="slider-row"><span>Second-Period Grade — G2 (0–20)</span><span class="slider-val" id="v_G2">11</span></div><input type="range" id="f_G2" name="G2" min="0" max="20" value="11" data-num="1" /></div>
      </div>
    </div>`;

    container.innerHTML = html;
    container.querySelectorAll('input[type="range"]').forEach((inp) => {
      inp.addEventListener("input", () => {
        const lbl = document.getElementById(`v_${inp.name}`);
        if (lbl) lbl.textContent = inp.value;
      });
    });
    formBuilt = true;
  }

  document.getElementById("expBGradesBlock").style.display = exp === "B" ? "block" : "none";
}

async function handlePredictSubmit(e) {
  e.preventDefault();
  clearError();
  const exp = document.getElementById("predExp").value;
  const modelName = document.getElementById("predModel").value;
  const btn = document.getElementById("predSubmitBtn");
  const resultEl = document.getElementById("predResultContainer");

  const features = {};
  document.querySelectorAll("#predFormFields input, #predFormFields select").forEach((el) => {
    if (exp === "A" && (el.name === "G1" || el.name === "G2")) return;
    features[el.name] = el.dataset.num === "1" ? Number(el.value) : el.value;
  });

  btn.disabled = true;
  btn.textContent = "⏳ Predicting…";
  try {
    const res = await fetchJson("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ experiment: exp, model_name: modelName, features }),
    });

    const clampNote = res.was_clamped
      ? `<p style="color:#fde68a;font-size:0.86rem;margin:6px 0 0;">⚠️ Raw model output was <strong>${res.raw_prediction.toFixed(2)}</strong>, bounded to the valid 0–20 grade range.</p>`
      : "";

    const pct = Math.max(0, Math.min(100, (res.predicted_grade / 20) * 100));
    resultEl.innerHTML = `
      <div class="pred-result">
        <div style="font-size:0.85rem;text-transform:uppercase;letter-spacing:0.06em;color:#93c5fd;font-weight:700;">
          Predicted Final Mathematics Grade (G3)
        </div>
        <div class="pred-score">${res.predicted_grade.toFixed(2)} <span>/ 20.0</span></div>
        <div style="font-size:1.15rem;font-weight:700;color:${esc(res.classification_color)};">
          ${esc(res.classification)}
        </div>
        <p style="margin:6px 0 0;color:#cbd5e1;font-size:0.93rem;">${esc(res.classification_description)}</p>
        ${clampNote}
        <div class="pred-bar">
          <div class="pred-bar-fill" style="width:${pct}%;background:${esc(res.classification_color)};"></div>
        </div>
        <div style="font-size:0.82rem;color:#94a3b8;">
          Experiment <strong>${esc(res.experiment)}</strong> &middot;
          Model: <strong>${esc(res.model_name)}</strong> &middot;
          Test MAE Margin: <strong>±${res.model_mae}</strong> pts &middot;
          Raw Output: <strong>${res.raw_prediction.toFixed(2)}</strong>
        </div>
      </div>

      <div class="grid-2" style="margin-top:16px;">
        <div class="card" style="margin-bottom:0;">
          <h3>🟢 Favorable Indicators</h3>
          <ul style="padding-left:18px;margin:0;font-size:0.89rem;">
            ${res.favorable_indicators.map((i) => `<li>${esc(i)}</li>`).join("")}
          </ul>
        </div>
        <div class="card" style="margin-bottom:0;">
          <h3>🟡 Areas for Attention / Risk Factors</h3>
          <ul style="padding-left:18px;margin:0;font-size:0.89rem;">
            ${res.risk_factors.map((i) => `<li>${esc(i)}</li>`).join("")}
          </ul>
        </div>
      </div>
      <p style="font-size:0.78rem;color:var(--text-muted);margin-top:10px;">
        Disclaimer: Machine learning predictions are probabilistic estimates based on historical data and are <strong>not guaranteed outcomes</strong>.
      </p>
    `;
    resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    showError(`Prediction failed: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 Predict Final Mathematics Grade";
  }
}

// --------------------------------------------------------------------------
// 8. Actual vs Predicted Diagnostics
// --------------------------------------------------------------------------
async function loadDiagnostics() {
  const exp = document.getElementById("diagExp").value;
  const model = document.getElementById("diagModel").value;
  try {
    const d = await fetchJson(
      `/api/diagnostics?experiment=${encodeURIComponent(exp)}&model_name=${encodeURIComponent(model)}`
    );

    document.getElementById("diagKpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Test MAE</div><div class="kpi-value">${d.MAE.toFixed(3)}</div><div class="kpi-sub">Avg absolute error</div></div>
      <div class="kpi-card rose"><div class="kpi-label">Test RMSE</div><div class="kpi-value">${d.RMSE.toFixed(3)}</div><div class="kpi-sub">Penalizes big errors</div></div>
      <div class="kpi-card green"><div class="kpi-label">Test R²</div><div class="kpi-value">${d.R2.toFixed(3)}</div><div class="kpi-sub">Train R²: ${d.Train_R2.toFixed(3)}</div></div>
      <div class="kpi-card teal"><div class="kpi-label">5-Fold CV MAE</div><div class="kpi-value">${d.CV_MAE.toFixed(3)}</div><div class="kpi-sub">± ${d.CV_MAE_STD.toFixed(3)}</div></div>
    `;

    const ols = computeOLS(d.y_test, d.y_test_pred);
    const scatterTraces = [
      { x: d.y_test, y: d.y_test_pred, mode: "markers", type: "scatter", name: "Test Students", marker: { color: "#2563eb", size: 8, opacity: 0.8 } },
      { x: [0, 20], y: [0, 20], mode: "lines", name: "Perfect (y = x)", line: { color: "#e11d48", dash: "dash", width: 2 } },
    ];
    if (ols) scatterTraces.push({ x: ols.x, y: ols.y, mode: "lines", name: "OLS Fit", line: { color: "#10b981", width: 2 } });

    Plotly.newPlot(
      "diagScatterPlot",
      scatterTraces,
      getPlotlyLayout({
        title: `Actual vs Predicted Grades — ${model} (Exp ${exp})`,
        xaxis: { title: "Actual G3 Grade", range: [-1, 21], dtick: 2 },
        yaxis: { title: "Predicted G3 Grade", range: [-1, 21], dtick: 2 },
      }),
      PLOT_CFG
    );

    Plotly.newPlot(
      "diagHistPlot",
      [{ x: d.residuals, type: "histogram", nbinsx: 20, marker: { color: "#6366f1", opacity: 0.85 } }],
      getPlotlyLayout({
        title: "Residual Error Distribution",
        xaxis: { title: "Residual (Actual − Predicted)" },
        yaxis: { title: "Count" },
        shapes: [{ type: "line", x0: 0, x1: 0, y0: 0, y1: 1, yref: "paper", line: { color: "#e11d48", width: 2 } }],
      }),
      PLOT_CFG
    );

    Plotly.newPlot(
      "diagResPlot",
      [{ x: d.y_test_pred, y: d.residuals, mode: "markers", type: "scatter", marker: { color: "#0d9488", size: 8, opacity: 0.8 } }],
      getPlotlyLayout({
        title: "Residuals vs Predicted Values",
        xaxis: { title: "Predicted Grade" },
        yaxis: { title: "Residual (Actual − Predicted)" },
        shapes: [{ type: "line", x0: 0, x1: 1, xref: "paper", y0: 0, y1: 0, line: { color: "#e11d48", dash: "dash", width: 2 } }],
      }),
      PLOT_CFG
    );
  } catch (err) {
    showError(`Failed to load diagnostics: ${err.message}`);
  }
}

// --------------------------------------------------------------------------
// Wire Events & Boot
// --------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", () => {
  applyTheme();

  // Sidebar navigation
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  // Mobile drawer
  document.getElementById("mobileMenuBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  // Theme toggle
  document.getElementById("themeToggle").addEventListener("click", () => {
    state.dark = !state.dark;
    applyTheme();
    reRenderActiveCharts();
  });

  // Tabs inside Dataset Explorer
  document.querySelectorAll(".tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const parent = btn.closest(".page-section");
      parent.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      parent.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(btn.dataset.tab).classList.add("active");
    });
  });

  // Explorer filters
  ["filterSearch", "filterSchool", "filterSex", "filterView", "filterMinG3"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderDatasetTable);
    document.getElementById(id).addEventListener("change", renderDatasetTable);
  });

  // EDA selector
  document.getElementById("edaSelect").addEventListener("change", renderEdaChart);

  // Model comparison experiment toggle
  document.querySelectorAll("#modelExpSwitch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadModels(btn.dataset.exp));
  });

  // Feature importance selectors
  document.getElementById("fiExp").addEventListener("change", loadFeatureImportance);
  document.getElementById("fiModel").addEventListener("change", loadFeatureImportance);

  // Prediction form
  document.getElementById("predExp").addEventListener("change", buildPredictionForm);
  document.getElementById("predictionForm").addEventListener("submit", handlePredictSubmit);

  // Diagnostics selectors
  document.getElementById("diagExp").addEventListener("change", loadDiagnostics);
  document.getElementById("diagModel").addEventListener("change", loadDiagnostics);

  // Initial page load
  loadOverview();
});
