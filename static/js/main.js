/* ═══════════════════════════════════════════════════════════════
   Crop Recommendation System — Frontend JS
   Premier University | CSE 4312
═══════════════════════════════════════════════════════════════ */

const SAMPLE_DATA = [
  { N: 90,  P: 42,  K: 43, temperature: 20.9, humidity: 82, ph: 6.5, rainfall: 202.9,  crop: "Rice (Boro)"  },
  { N: 85,  P: 58,  K: 41, temperature: 21.8, humidity: 65, ph: 7.0, rainfall:  82.0,  crop: "Wheat"        },
  { N: 15,  P: 48,  K: 35, temperature: 17.2, humidity: 65, ph: 7.2, rainfall:  55.0,  crop: "Lentil"       },
  { N: 120, P: 55,  K: 90, temperature: 26.0, humidity: 80, ph: 6.5, rainfall: 300.0,  crop: "Banana"       },
  { N: 80,  P: 30,  K: 50, temperature: 28.0, humidity: 72, ph: 6.8, rainfall: 160.0,  crop: "Jute"         },
  { N: 95,  P: 60,  K: 35, temperature: 18.0, humidity: 62, ph: 7.0, rainfall:  70.0,  crop: "Mustard"      },
  { N: 110, P: 50,  K: 80, temperature: 17.0, humidity: 65, ph: 6.0, rainfall:  80.0,  crop: "Potato"       },
  { N: 85,  P: 32,  K: 40, temperature: 28.0, humidity: 80, ph: 6.3, rainfall: 100.0,  crop: "Tea"          },
];

let sampleIdx = 0;

// ── Fill sample data ──────────────────────────────────────────────
function fillSample() {
  const s = SAMPLE_DATA[sampleIdx % SAMPLE_DATA.length];
  sampleIdx++;
  document.getElementById("N").value           = s.N;
  document.getElementById("P").value           = s.P;
  document.getElementById("K").value           = s.K;
  document.getElementById("temperature").value = s.temperature;
  document.getElementById("humidity").value    = s.humidity;
  document.getElementById("ph").value          = s.ph;
  document.getElementById("rainfall").value    = s.rainfall;
}

// ── Clear result ──────────────────────────────────────────────────
function clearResult() {
  const panel = document.getElementById("result-panel");
  if (panel) panel.style.display = "none";
}

// ── Show loading ──────────────────────────────────────────────────
function showLoading() {
  const panel = document.getElementById("result-panel");
  panel.style.display = "block";
  document.getElementById("result-content").innerHTML = `
    <div class="loading">
      <div class="spinner"></div>
      <p>Analyzing soil and climate data…</p>
    </div>`;
}

// ── Render result ─────────────────────────────────────────────────
function renderResult(data) {
  const altChips = data.alternatives.map(a =>
    `<span class="alt-chip">${a.emoji} ${a.crop} (${a.confidence}%)</span>`
  ).join("");

  return `
    <div class="result-header">
      <div class="result-emoji">${data.emoji}</div>
      <div class="result-crop">${data.crop}</div>
      <div class="result-conf">✅ Confidence: ${data.confidence}%</div>
    </div>

    <div class="result-info">
      <div class="result-row"><strong>📅 Season</strong> <span>${data.season}</span></div>
      <div class="result-row"><strong>📍 Regions</strong> <span>${data.regions}</span></div>
    </div>

    <div class="result-desc">📖 ${data.description}</div>
    <div class="result-tips">💡 <strong>Farming Tip:</strong> ${data.tips}</div>

    <div class="alt-title">🔄 Alternative Recommendations</div>
    <div class="alt-chips">${altChips}</div>`;
}

// ── Form submit ───────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  const form = document.getElementById("predict-form");
  if (!form) return;

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    showLoading();

    const payload = {
      N:           parseFloat(document.getElementById("N").value),
      P:           parseFloat(document.getElementById("P").value),
      K:           parseFloat(document.getElementById("K").value),
      temperature: parseFloat(document.getElementById("temperature").value),
      humidity:    parseFloat(document.getElementById("humidity").value),
      ph:          parseFloat(document.getElementById("ph").value),
      rainfall:    parseFloat(document.getElementById("rainfall").value),
    };

    try {
      const res  = await fetch("/predict", {
        method:  "POST",
        headers: { "Content-Type": "application/json" },
        body:    JSON.stringify(payload),
      });
      const data = await res.json();
      const panel = document.getElementById("result-panel");

      if (data.success) {
        document.getElementById("result-content").innerHTML = renderResult(data);
        panel.style.display = "block";
        panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
      } else {
        document.getElementById("result-content").innerHTML = `
          <div class="loading">
            <p style="color:#c62828;">❌ Error: ${data.error}</p>
          </div>`;
      }
    } catch (err) {
      document.getElementById("result-content").innerHTML = `
        <div class="loading">
          <p style="color:#c62828;">❌ Network error. Please try again.</p>
        </div>`;
    }
  });
});
