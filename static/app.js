const PRESETS = {
  commute: {
    date: "2012-06-15",
    hr: 8,
    weathersit: 1,
    temp_c: 22,
    atemp_c: 24,
    humidity: 60,
    windspeed_kmh: 12,
    holiday: 0,
    yr: 1,
  },
  weekend: {
    date: "2012-06-16",
    hr: 14,
    weathersit: 1,
    temp_c: 28,
    atemp_c: 30,
    humidity: 48,
    windspeed_kmh: 10,
    holiday: 0,
    yr: 1,
  },
  rainy: {
    date: "2012-11-12",
    hr: 21,
    weathersit: 3,
    temp_c: 12,
    atemp_c: 11,
    humidity: 88,
    windspeed_kmh: 24,
    holiday: 0,
    yr: 1,
  },
};

function setupTabs() {
  const buttons = Array.from(document.querySelectorAll(".tab-btn"));
  const panels = Array.from(document.querySelectorAll(".tab-panel"));

  function activateTab(targetName) {
    buttons.forEach((btn) => {
      const active = btn.dataset.tab === targetName;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    panels.forEach((panel) => {
      const active = panel.id === `panel-${targetName}`;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
  }

  buttons.forEach((btn, index) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        const next = buttons[(index + 1) % buttons.length];
        next.focus();
        activateTab(next.dataset.tab);
      } else if (e.key === "ArrowLeft") {
        const prev = buttons[(index - 1 + buttons.length) % buttons.length];
        prev.focus();
        activateTab(prev.dataset.tab);
      }
    });
  });
}

function populateHours() {
  const hrSelect = document.getElementById("hr");
  for (let h = 0; h < 24; h += 1) {
    const opt = document.createElement("option");
    opt.value = String(h);
    opt.textContent = `${String(h).padStart(2, "0")}:00`;
    if (h === 17) opt.selected = true;
    hrSelect.appendChild(opt);
  }
}

function renderOverview(data) {
  const strip = document.getElementById("overview-strip");
  const best = data.models.find((m) => m.model === data.best_model) || data.models[0];
  strip.innerHTML = `
    <div class="kpi-item">
      <span class="k">Total Observasi</span>
      <span class="v">${data.dataset.rows.toLocaleString("id-ID")} jam</span>
    </div>
    <div class="kpi-item">
      <span class="k">Model Terbaik</span>
      <span class="v">${data.best_model}</span>
    </div>
    <div class="kpi-item">
      <span class="k">RMSE Data Uji</span>
      <span class="v">${best.rmse.toFixed(2)}</span>
    </div>
    <div class="kpi-item">
      <span class="k">R² Score</span>
      <span class="v">${best.r2.toFixed(4)}</span>
    </div>
  `;

  const modelsContainer = document.getElementById("models-container");
  const rowsHtml = data.models
    .map((m) => {
      const isBest = m.model === data.best_model;
      return `
        <tr class="${isBest ? "best-row" : ""}">
          <td>${m.model}${isBest ? " (Terbaik)" : ""}</td>
          <td>${m.mae.toFixed(2)}</td>
          <td>${m.rmse.toFixed(2)}</td>
          <td>${m.r2.toFixed(4)}</td>
        </tr>
      `;
    })
    .join("");

  modelsContainer.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Algoritma</th>
          <th>MAE</th>
          <th>RMSE</th>
          <th>R² Score</th>
        </tr>
      </thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;

  renderHourlyChart(data.patterns);
}

function renderHourlyChart(patterns) {
  const container = document.getElementById("chart-container");
  const work = patterns.hourly_workingday;
  const off = patterns.hourly_non_workingday;
  const hours = Array.from({ length: 24 }, (_, i) => i);

  const values = hours.flatMap((h) => [work[String(h)] || 0, off[String(h)] || 0]);
  const maxVal = Math.max(...values, 10);

  const w = 820;
  const h = 300;
  const pad = { top: 20, right: 20, bottom: 36, left: 48 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const xPos = (hr) => pad.left + (hr / 23) * innerW;
  const yPos = (val) => pad.top + innerH - (val / maxVal) * innerH;

  const toPath = (series) =>
    hours
      .map((hr, idx) => `${idx === 0 ? "M" : "L"}${xPos(hr).toFixed(1)},${yPos(series[String(hr)] || 0).toFixed(1)}`)
      .join(" ");

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => Math.round(maxVal * t));
  const gridLines = yTicks
    .map(
      (tick) => `
      <line x1="${pad.left}" y1="${yPos(tick).toFixed(1)}" x2="${w - pad.right}" y2="${yPos(tick).toFixed(1)}" stroke="#26313f" stroke-width="1" />
      <text x="${pad.left - 8}" y="${(yPos(tick) + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#9aa7b6">${tick}</text>
    `
    )
    .join("");

  const xTicks = [0, 3, 6, 9, 12, 15, 18, 21, 23]
    .map(
      (hr) => `
      <text x="${xPos(hr).toFixed(1)}" y="${h - 10}" text-anchor="middle" font-size="11" fill="#9aa7b6">${String(hr).padStart(2, "0")}:00</text>
    `
    )
    .join("");

  container.innerHTML = `
    <div class="chart-legend">
      <span class="legend-item"><span class="legend-swatch" style="background:#14b886"></span>Hari Kerja (Workingday = 1)</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#f59e0b"></span>Akhir Pekan / Libur (Workingday = 0)</span>
    </div>
    <svg viewBox="0 0 ${w} ${h}" width="100%" role="img" aria-label="Grafik rata-rata penyewaan sepeda per jam">
      ${gridLines}
      ${xTicks}
      <path d="${toPath(work)}" fill="none" stroke="#14b886" stroke-width="2.5" />
      <path d="${toPath(off)}" fill="none" stroke="#f59e0b" stroke-width="2.5" />
    </svg>
  `;
}

function renderPrediction(res) {
  const resultBody = document.getElementById("result-body");
  resultBody.className = "";

  const modelItems = Object.entries(res.all_models)
    .map(
      ([name, val]) => `
      <li class="${name === res.best_model ? "is-best" : ""}">
        <span>${name}${name === res.best_model ? " (Utama)" : ""}</span>
        <span>${val} sepeda/jam</span>
      </li>
    `
    )
    .join("");

  const featureItems = Object.entries(res.normalized_features)
    .map(([k, v]) => `<div><strong>${k}</strong>: ${v}</div>`)
    .join("");

  resultBody.innerHTML = `
    <div class="hero-prediction">
      <span class="pred-label">Estimasi Model Terbaik (${res.best_model})</span>
      <div class="pred-row">
        <div>
          <span class="pred-value">${res.predicted_count}</span>
          <span class="pred-unit">sepeda / jam</span>
        </div>
        <span class="tier-tag">Permintaan ${res.demand_tier}</span>
      </div>
    </div>

    <div class="sub-heading">Perbandingan Prediksi Semua Model</div>
    <ul class="model-list">${modelItems}</ul>

    <details class="feature-details">
      <summary>Lihat 14 fitur ter-normalisasi yang dikirim ke model</summary>
      <div class="feature-kv">${featureItems}</div>
    </details>
  `;
}

function renderPredictionError(message) {
  const resultBody = document.getElementById("result-body");
  resultBody.className = "error-box";
  resultBody.innerHTML = `
    <p class="state-title">Prediksi gagal diproses</p>
    <p class="state-desc">${message}</p>
  `;
}

async function submitPrediction() {
  const submitBtn = document.getElementById("submit-btn");
  const resultBody = document.getElementById("result-body");
  submitBtn.disabled = true;
  submitBtn.textContent = "Menghitung prediksi...";
  resultBody.className = "loading-box";
  resultBody.textContent = "Menjalankan inferensi pada 4 model regresi...";

  const payload = {
    date: document.getElementById("date").value,
    hr: Number(document.getElementById("hr").value),
    weathersit: Number(document.getElementById("weathersit").value),
    temp_c: Number(document.getElementById("temp_c").value),
    atemp_c: Number(document.getElementById("atemp_c").value),
    humidity: Number(document.getElementById("humidity").value),
    windspeed_kmh: Number(document.getElementById("windspeed_kmh").value),
    holiday: Number(document.getElementById("holiday").value),
    yr: Number(document.getElementById("yr").value),
  };

  try {
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => `${d.loc.join(".")}: ${d.msg}`).join("; ")
        : data.detail || "Terjadi kesalahan validasi input.";
      throw new Error(detail);
    }
    renderPrediction(data);
  } catch (err) {
    renderPredictionError(err.message || "Gagal menghubungi server.");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Jalankan Prediksi";
  }
}

async function loadOverview() {
  try {
    const resp = await fetch("/api/overview");
    if (!resp.ok) throw new Error("Gagal memuat ringkasan model dari server.");
    const data = await resp.json();
    renderOverview(data);
  } catch (err) {
    document.getElementById("overview-strip").innerHTML = `<div class="error-box">${err.message}</div>`;
    document.getElementById("models-container").innerHTML = `<div class="error-box">${err.message}</div>`;
    document.getElementById("chart-container").innerHTML = `<div class="error-box">${err.message}</div>`;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  setupTabs();
  populateHours();
  loadOverview();

  document.getElementById("predict-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitPrediction();
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = PRESETS[btn.dataset.preset];
      if (!preset) return;
      Object.entries(preset).forEach(([key, val]) => {
        const el = document.getElementById(key);
        if (el) el.value = String(val);
      });
      submitPrediction();
    });
  });
});
