const API_BASE = "";

document.addEventListener("DOMContentLoaded", () => {
  initializeApp();
});

async function initializeApp() {
  setupPredictionForm();
  setupNavigation();
  setupMetricsControls();
  setupResearchTabs();
  await loadMetrics();
  await checkBackendHealth();
}

function setupNavigation() {
  const links = document.querySelectorAll('a[href^="#"], [data-scroll], .nav-link');

  links.forEach((link) => {
    link.addEventListener("click", (event) => {
      const href = link.getAttribute("href");
      const targetId = link.dataset.scroll || (href && href.startsWith("#") ? href.slice(1) : "");

      if (!targetId) return;

      const target = document.getElementById(targetId);
      if (target) {
        event.preventDefault();
        target.scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }
    });
  });
}

function setupResearchTabs() {
  const tabBtns = document.querySelectorAll(".res-tab-btn");
  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      tabBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");

      const targetTab = btn.dataset.tab;
      const panels = document.querySelectorAll(".research-panel");
      panels.forEach((p) => {
        if (p.id === targetTab) {
          p.classList.remove("hidden");
        } else {
          p.classList.add("hidden");
        }
      });
    });
  });
}

function setupMetricsControls() {
  const refreshBtn = document.getElementById("loadMetrics");
  if (refreshBtn && !refreshBtn.dataset.bound) {
    refreshBtn.dataset.bound = "true";
    refreshBtn.addEventListener("click", async (event) => {
      event.preventDefault();
      refreshBtn.disabled = true;
      try {
        await loadMetrics();
      } finally {
        refreshBtn.disabled = false;
      }
    });
  }
}

function setupPredictionForm() {
  const form = document.getElementById("predictForm");
  if (!form) return;

  if (form.dataset.bound) return;
  form.dataset.bound = "true";

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    event.stopPropagation();

    const submitButton = form.querySelector('button[type="submit"]');
    const submitLabel = document.getElementById("submitLabel");
    const originalLabel = submitLabel ? submitLabel.textContent : "Predict PCE";

    if (submitButton) submitButton.disabled = true;
    if (submitLabel) submitLabel.textContent = "Calculating...";

    updatePredictStatus("Generating prediction...", "info");

    try {
      const formData = new FormData(form);
      const payload = {};

      const textFields = [
        "cell_architecture",
        "perovskite_composition_short_form",
        "etl_stack_sequence",
        "htl_stack_sequence",
        "backcontact_stack_sequence",
      ];
      for (const field of textFields) {
        const value = formData.get(field);
        if (value !== null && value !== undefined) {
          payload[field] = String(value).trim();
        }
      }

      const numericFields = ["annealing_temperature", "annealing_time"];
      for (const field of numericFields) {
        const value = formData.get(field);
        if (value !== null && value !== undefined && value !== "") {
          const num = Number(value);
          payload[field] = Number.isFinite(num) ? num : 0;
        }
      }

      const thicknessValue = formData.get("perovskite_thickness");
      if (thicknessValue !== null && thicknessValue !== undefined && thicknessValue !== "") {
        const num = Number(thicknessValue);
        payload.perovskite_thickness = Number.isFinite(num) ? num : null;
      } else {
        payload.perovskite_thickness = null;
      }

      const encapEl = form.querySelector('input[name="encapsulation"]');
      payload.encapsulation = encapEl ? Boolean(encapEl.checked) : false;

      const response = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || data.error || "Prediction failed.");
      }

      displayPrediction(data);
      updatePredictStatus("Prediction generated successfully.", "success");
    } catch (error) {
      console.error("Prediction error:", error);
      updatePredictStatus(error.message || "Could not connect to the prediction API.", "error");
    } finally {
      if (submitButton) submitButton.disabled = false;
      if (submitLabel) submitLabel.textContent = originalLabel;
    }
  });
}

function displayPrediction(data) {
  const resultContainer = document.getElementById("predictionResult");
  const emptyContainer = document.getElementById("predictionEmpty");

  const pce = data.predicted_pce_percent ?? data.prediction ?? data.predicted_pce;
  if (pce === undefined || pce === null || !Number.isFinite(Number(pce))) {
    updatePredictStatus("Prediction received, but PCE value was not found.", "error");
    return;
  }

  const formattedPCE = `${Number(pce).toFixed(3)}%`;
  const modelName = data.model || "XGBoost";
  const warningText = data.warning || "Prototype estimate based on dataset patterns; not a lab-validated measurement.";

  if (emptyContainer) emptyContainer.classList.add("hidden");

  if (resultContainer) {
    resultContainer.classList.remove("hidden");
    resultContainer.hidden = false;

    const valueEl = document.getElementById("pceValue");
    if (valueEl) valueEl.textContent = formattedPCE;

    const modelEl = document.getElementById("pceModel");
    if (modelEl) modelEl.textContent = modelName;

    const warnEl = document.getElementById("pceWarning");
    if (warnEl) warnEl.textContent = warningText;

    // Archetype Tag
    const tagEl = document.getElementById("archetypeTag");
    if (tagEl) {
      if (data.material_archetype && data.material_archetype.name) {
        tagEl.innerHTML = `· <span class="badge-tag badge-champion">${escapeHtml(data.material_archetype.name)}</span>`;
      } else {
        tagEl.innerHTML = "";
      }
    }

    // Uncertainty Interval
    const uncContainer = document.getElementById("uncertaintyContainer");
    if (uncContainer) {
      if (data.uncertainty_interval_90) {
        const u = data.uncertainty_interval_90;
        uncContainer.innerHTML = `
          <div class="uncertainty-pill">
            <span>±</span> 90% Conformal Interval: [${u.lower_bound_pce.toFixed(2)}% – ${u.upper_bound_pce.toFixed(2)}%] (margin ±${u.margin.toFixed(2)}%)
          </div>
        `;
      } else {
        uncContainer.innerHTML = "";
      }
    }

    // Multi-Output JV Breakdown
    const jvContainer = document.getElementById("jvContainer");
    if (jvContainer) {
      if (data.electrical_parameters) {
        const jv = data.electrical_parameters;
        jvContainer.innerHTML = `
          <div class="jv-grid">
            <div class="jv-item"><small>Voc</small><strong>${jv.predicted_voc_volts.toFixed(3)} V</strong></div>
            <div class="jv-item"><small>Jsc</small><strong>${jv.predicted_jsc_ma_cm2.toFixed(2)} mA/cm²</strong></div>
            <div class="jv-item"><small>FF</small><strong>${jv.predicted_ff.toFixed(3)}</strong></div>
            <div class="jv-item"><small>Voc·Jsc·FF</small><strong>${jv.calculated_pce_from_jv.toFixed(2)}%</strong></div>
          </div>
        `;
      } else {
        jvContainer.innerHTML = "";
      }
    }

    // Out-of-Distribution Status
    const oodContainer = document.getElementById("oodContainer");
    if (oodContainer) {
      if (data.ood_analysis) {
        const ood = data.ood_analysis;
        if (ood.is_ood) {
          oodContainer.innerHTML = `
            <div class="safety-badge warn">
              <span>⚠</span> Out-of-Distribution Formulation (Risk: ${ood.ood_risk_score.toFixed(2)})
            </div>
          `;
        } else {
          oodContainer.innerHTML = `
            <div class="safety-badge ok">
              <span>✓</span> In-Distribution Formulation (OOD Risk: ${ood.ood_risk_score.toFixed(2)})
            </div>
          `;
        }
      } else {
        oodContainer.innerHTML = "";
      }
    }

    // Local Feature Attribution
    const expContainer = document.getElementById("explanationContainer");
    if (expContainer) {
      if (data.local_explanation && data.local_explanation.top_contributions) {
        const contribs = data.local_explanation.top_contributions.slice(0, 4);
        const rows = contribs.map((c) => {
          const sign = c.impact > 0 ? "+" : "";
          const cls = c.impact > 0 ? "pos" : "neg";
          return `
            <div class="local-exp-row">
              <span>${escapeHtml(c.feature)}</span>
              <span class="${cls}">${sign}${c.impact.toFixed(3)}%</span>
            </div>
          `;
        }).join("");

        expContainer.innerHTML = `
          <div class="local-exp-box">
            <div class="local-exp-title">TOP FEATURE ATTRIBUTIONS (SAABAS DECOMPOSITION)</div>
            <div class="local-exp-list">${rows}</div>
          </div>
        `;
      } else {
        expContainer.innerHTML = "";
      }
    }

    const badge = document.getElementById("resultStatusBadge");
    if (badge) badge.innerHTML = "<i></i> ESTIMATED";

    resultContainer.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

async function loadMetrics() {
  try {
    const response = await fetch(`${API_BASE}/api/metrics`);
    if (!response.ok) throw new Error(`Metrics failed (${response.status})`);
    const data = await response.json();
    displayMetrics(data);
  } catch (error) {
    console.error("Could not load model metrics:", error);
  }
}

function displayMetrics(data) {
  const metricsObj = data.metrics || data;
  const models = [];

  const rfData = metricsObj["Random Forest"] || metricsObj.random_forest;
  if (rfData) models.push({ name: "Random Forest", ...rfData });

  const xgbData = metricsObj["XGBoost"] || metricsObj.xgboost;
  if (xgbData) models.push({ name: "XGBoost", ...xgbData });

  if (data.all_candidate_metrics) {
    for (const [k, v] of Object.entries(data.all_candidate_metrics)) {
      if (!models.some((m) => m.name === k)) {
        models.push({ name: k, ...v });
      }
    }
  }

  const summarySource = rfData || xgbData;
  if (summarySource) {
    const maeEl = document.getElementById("metricMae");
    const rmseEl = document.getElementById("metricRmse");
    const r2El = document.getElementById("metricR2");
    if (maeEl) maeEl.textContent = formatMetric(summarySource.MAE ?? summarySource.mae);
    if (rmseEl) rmseEl.textContent = formatMetric(summarySource.RMSE ?? summarySource.rmse);
    if (r2El) r2El.textContent = formatMetric(summarySource.R2 ?? summarySource.r2);
  }

  const modelTable = document.getElementById("modelTable");
  if (modelTable && models.length > 0) {
    let bestR2 = -Infinity;
    models.forEach((m) => {
      const r2 = Number(m.R2 ?? m.r2 ?? -Infinity);
      if (r2 > bestR2) bestR2 = r2;
    });

    const rowsHtml = models
      .map((model) => {
        const r2 = Number(model.R2 ?? model.r2);
        const isBest = Number.isFinite(r2) && Math.abs(r2 - bestR2) < 1e-4;
        return `
          <tr class="${isBest ? "best-model" : ""}">
            <td>${escapeHtml(model.name || "Model")}</td>
            <td>${formatMetric(model.MAE ?? model.mae)}</td>
            <td>${formatMetric(model.RMSE ?? model.rmse)}</td>
            <td>${formatMetric(r2)}</td>
          </tr>
        `;
      })
      .join("");

    modelTable.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Model Architecture</th>
            <th>MAE</th>
            <th>RMSE</th>
            <th>R²</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }
}

async function checkBackendHealth() {
  const statusChip = document.getElementById("apiStatusChip");
  const statusText = document.getElementById("apiStatusText");

  try {
    const response = await fetch(`${API_BASE}/api/health`);
    if (!response.ok) throw new Error("Backend health check failed");
    const data = await response.json();
    if (data.status === "ok") {
      if (statusText) statusText.textContent = "Prediction & Research API connected";
      if (statusChip) statusChip.classList.remove("status-offline");
    }
  } catch (error) {
    if (statusText) statusText.textContent = "Prediction API offline";
    if (statusChip) statusChip.classList.add("status-offline");
  }
}

function formatMetric(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return String(value ?? "—");
  return number.toFixed(3);
}

function updatePredictStatus(message, type = "info") {
  const statusElement = document.getElementById("predictStatus");
  if (!statusElement) return;
  statusElement.textContent = message;
  if (type === "error") statusElement.style.color = "#b03a2e";
  else if (type === "success") statusElement.style.color = "var(--green, #236b45)";
  else statusElement.style.removeProperty("color");
}

function escapeHtml(text) {
  if (text === null || text === undefined) return "";
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}
