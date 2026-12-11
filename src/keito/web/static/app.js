/**
 * KEITO Studio — Zero-Build Vanilla ES Module Client
 * Matches `keito.models.yarn.YarnConfig` schema 1:1 with strictly exclusive
 * 3-mode Thickness/Gauge/Mechanics state machine and modular Color controller.
 */

import { createChartEditor } from "/static/chart_editor.js?v=20261211e";

let chartEditor = null;

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------------------
// Physics / Gauge Constants (1:1 synced with `keito.models.yarn`)
// ---------------------------------------------------------------------------
const STANDARD_DIAMETER_TO_WIDTH_RATIO = 0.52;
const AUTO_GAUGE_LAMBDA = 8.07;
const PLUMP_AUTO_GAUGE_LAMBDA = 7.52;
const AUTO_GAUGE_ASPECT = 0.74;

const DEFAULT_STANDARD_COMP = 0.35;
const DEFAULT_PLUMP_COMP = 0.82;
const DEFAULT_ELASTICITY = 0.72;

// Exact 1:1 match with `SIMPLE_STYLE_SPECS` in `src/keito/models/yarn.py`
const SIMPLE_STYLE_SPECS = {
  crisp: {
    label: "すっきり強撚",
    fill_ratio: 0.48,
    compressibility: 0.18,
    elasticity: 0.45,
    plump: false,
  },
  standard: {
    label: "標準",
    fill_ratio: 0.52,
    compressibility: 0.38,
    elasticity: 0.72,
    plump: false,
  },
  bulky: {
    label: "ふっくらバルキー",
    fill_ratio: 0.58,
    compressibility: 0.82,
    elasticity: 0.80,
    plump: true,
  },
};

const SPEC_MODE_LABELS = {
  label: "市販ラベルから",
  simple: "かんたんゲージ",
  manual: "カスタム手動",
};

const JAPANESE_WEIGHT_PRESETS = {
  fingering: { label: "中細", stitches: 26.0, rows: 35.0 },
  sport_dk: { label: "合太", stitches: 22.5, rows: 30.5 },
  worsted: { label: "並太", stitches: 19.0, rows: 26.0 },
  aran: { label: "アラン", stitches: 16.5, rows: 22.0 },
  bulky: { label: "極太", stitches: 13.5, rows: 18.0 },
};

const FIBER_OPTIONS = [
  { value: "wool", label: "ウール (羊毛)" },
  { value: "acrylic", label: "アクリル" },
  { value: "cotton", label: "コットン (綿)" },
  { value: "alpaca", label: "アルパカ" },
  { value: "mohair", label: "モヘア" },
  { value: "linen", label: "リネン (麻)" },
  { value: "silk", label: "シルク (絹)" },
  { value: "nylon", label: "ナイロン" },
];

const BLEND_PRESETS = {
  wool100: {
    style: "standard",
    fibers: [{ fiber: "wool", percent: 100 }],
  },
  bulky_acrylic: {
    style: "bulky",
    fibers: [
      { fiber: "acrylic", percent: 85 },
      { fiber: "wool", percent: 15 },
    ],
  },
  cotton100: {
    style: "crisp",
    fibers: [{ fiber: "cotton", percent: 100 }],
  },
  wool_alpaca: {
    style: "standard",
    fibers: [
      { fiber: "wool", percent: 70 },
      { fiber: "alpaca", percent: 30 },
    ],
  },
  wool_mohair: {
    style: "bulky",
    fibers: [
      { fiber: "wool", percent: 60 },
      { fiber: "mohair", percent: 40 },
    ],
  },
};

const QUALITY_PRESETS = {
  fast: { samples: 32, width: 640, iterations: 350 },
  standard: { samples: 48, width: 768, iterations: 450 },
  high: { samples: 64, width: 1024, iterations: 500 },
};

const FUZZ_PRESETS = {
  clean: { density: 0.08, length_mm: 0.8 },
  wool: { density: 0.14, length_mm: 1.1 },
  mohair: { density: 0.85, length_mm: 3.4 },
};

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------
const state = {
  yarns: [],
  patches: [],
  selectedRecord: null, // { id, source, config, normalized_gauge, ... }

  // Strictly exclusive Card 3 mode: "label" | "simple" | "manual"
  specMode: "simple",

  // Mode A ("label") state
  labelFibers: [{ fiber: "wool", percent: 100 }],
  labelOverrideDiameter: false,
  labelManualDiameterMm: 2.74,
  labelLoadedFallback: null, // { diameter_mm, compressibility, elasticity } during initial async estimate
  lastLabelEstimate: null,
  labelEstimateSeq: 0,
  labelTimer: null,

  // Mode B ("simple") state
  simpleStyle: "standard", // "crisp" | "standard" | "bulky"

  // Mode C ("manual") state
  manualDiameterMm: 2.6,
  manualGaugeMode: "absolute", // "absolute" | "auto" | "relative"
  physCompOverride: null, // float | null
  physElasOverride: null, // float | null
  manualLoadedPlump: false, // preserves legacy YAML plump when physCompOverride is null

  // Shared derived / transient state
  lastNormalizedGauge: null,
  idManuallyEdited: false,
  lastValidatedYaml: "",
  lastSwatchResult: null,
  activeView: "split",
  activeEventSource: null,
  strandTimer: null,
  strandBlobUrl: null,
  strandAbort: null,
};

// ---------------------------------------------------------------------------
// General Helpers
// ---------------------------------------------------------------------------
async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const detail =
      data && data.detail
        ? typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail)
        : `HTTP ${res.status}`;
    throw new Error(detail);
  }
  return data;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function normalizeHex(val, fallback = "#888888") {
  const trimmed = String(val || "").trim();
  if (/^#[0-9a-fA-F]{6}$/.test(trimmed)) return trimmed.toLowerCase();
  if (/^[0-9a-fA-F]{6}$/.test(trimmed)) return `#${trimmed.toLowerCase()}`;
  return fallback;
}

function numOr(val, fallback) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function round2(v) {
  return Math.round(v * 100) / 100;
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function weightHintForDiameter(d) {
  if (d < 1.5) return "極細（レース〜合細）";
  if (d < 1.8) return "合細（棒針1〜2号目安）";
  if (d < 2.15) return "中細（棒針3〜4号目安）";
  if (d < 2.55) return "合太（棒針5〜6号目安）";
  if (d < 3.0) return "並太（棒針6〜8号目安）";
  if (d < 3.55) return "アラン（棒針8〜10号目安）";
  if (d < 4.4) return "極太（棒針11〜13号目安）";
  return "超極太（ジャンボ針目安）";
}

function computeSimpleGaugeSpec(stitchesPer10cm, style = "standard") {
  const safeStyle = SIMPLE_STYLE_SPECS[style] ? style : "standard";
  const spec = SIMPLE_STYLE_SPECS[safeStyle];
  const sts = clamp(numOr(stitchesPer10cm, 19.0), 4.0, 80.0);
  const stitchWidthMm = 100.0 / sts;
  const diameterMm = clamp(round2(stitchWidthMm * spec.fill_ratio), 0.5, 12.0);
  return {
    style: safeStyle,
    diameter_mm: diameterMm,
    fill_ratio: spec.fill_ratio,
    compressibility: spec.compressibility,
    elasticity: spec.elasticity,
    plump: spec.plump,
  };
}

function recommendedStandardDiameterForStitches(stitchesPer10cm) {
  const sts = clamp(numOr(stitchesPer10cm, 19.0), 4.0, 80.0);
  const stitchWidthMm = 100.0 / sts;
  return clamp(round2(stitchWidthMm * STANDARD_DIAMETER_TO_WIDTH_RATIO), 0.5, 12.0);
}

function showToast(msg, isError = false) {
  const el = $("saveToast");
  el.textContent = msg;
  el.style.color = isError ? "var(--danger)" : "var(--success)";
  clearTimeout(el._timer);
  el._timer = setTimeout(() => {
    el.textContent = "";
  }, 4000);
}

function showValidationError(msg) {
  const el = $("validationAlert");
  if (!msg) {
    el.hidden = true;
    el.textContent = "";
  } else {
    el.hidden = false;
    el.textContent = `入力エラー: ${msg}`;
  }
}

function appendLog(event) {
  const box = $("logConsole");
  const line = document.createElement("div");
  const stageClass = `stage-${String(event?.stage || "job").toLowerCase()}`;
  const isErr = event?.level === "ERROR";
  line.className = `log-line ${isErr ? "log-error" : ""}`;
  const pct = typeof event?.progress === "number" ? ` (${Math.round(event.progress * 100)}%)` : "";
  line.innerHTML =
    `<span class="log-ts">[${event?.timestamp || "--:--:--"}]</span>` +
    `<span class="log-stage ${stageClass}">[${String(event?.stage || "INFO").toUpperCase()}]</span>` +
    `<span class="log-msg">${escapeHtml(event?.message || "")}${pct}</span>`;
  box.appendChild(line);
  box.scrollTop = box.scrollHeight;
}

// ---------------------------------------------------------------------------
// Card 2: Modular Color Controller (Solid / Melange / Tweed / Gradient)
// ---------------------------------------------------------------------------
function hexToRgb01(hex) {
  const clean = normalizeHex(hex, "#cccccc").slice(1);
  return [
    parseInt(clean.slice(0, 2), 16) / 255.0,
    parseInt(clean.slice(2, 4), 16) / 255.0,
    parseInt(clean.slice(4, 6), 16) / 255.0,
  ];
}

function srgbToLinearScalar(c) {
  const v = clamp(c, 0.0, 1.0);
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function linearToSrgbScalar(c) {
  const v = clamp(c, 0.0, 1.0);
  return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1.0 / 2.4) - 0.055;
}

function hexToOklab(hex) {
  const [sr, sg, sb] = hexToRgb01(hex);
  const r = srgbToLinearScalar(sr);
  const g = srgbToLinearScalar(sg);
  const b = srgbToLinearScalar(sb);
  const l = Math.cbrt(Math.max(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b));
  const m = Math.cbrt(Math.max(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b));
  const s = Math.cbrt(Math.max(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b));
  return [
    0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
  ];
}

function oklabToSrgb255(L, a, b) {
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.2914855480 * b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  const rLin = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const gLin = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const bLin = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s;
  return [
    Math.round(linearToSrgbScalar(rLin) * 255),
    Math.round(linearToSrgbScalar(gLin) * 255),
    Math.round(linearToSrgbScalar(bLin) * 255),
  ];
}

const DEFAULT_GRADIENT_PALETTE = [
  "#c85a3b",
  "#dfa149",
  "#5a867b",
  "#35536b",
  "#8b5d7a",
  "#c97a63",
  "#7b9669",
  "#4c6c8a",
  "#d2b06b",
  "#6e4b5e",
];

function createColorController({ onChange }) {
  const colorState = {
    pattern: "solid",
    melangeItems: [
      { color: "#3b5249", weight: 0.55 },
      { color: "#5e7a6e", weight: 0.30 },
      { color: "#a7b8ae", weight: 0.15 },
    ],
    tweedNeps: ["#7a3b2e", "#2f4858", "#c48f36"],
    tweedNepWeights: null, // preserved from YAML when nep_colors length is unchanged
    gradientStops: [
      { color: "#c85a3b", length_m: 3.5 },
      { color: "#dfa149", length_m: 3.5 },
      { color: "#5a867b", length_m: 3.5 },
      { color: "#35536b", length_m: 3.5 },
    ],
    gradientRepeatMode: "cycle", // "cycle" | "ping_pong" | "clamp"
  };

  function effectiveGradientStops() {
    const base = colorState.gradientStops.map((s) => ({
      color: normalizeHex(s.color, "#cccccc"),
      length_m: clamp(numOr(s.length_m, 1.0), 0.01, 2000.0),
    }));
    if (colorState.gradientRepeatMode === "ping_pong" && base.length >= 3) {
      return [...base, ...base.slice(1, -1).reverse()];
    }
    return base;
  }

  function updateGradientSummaryAndRibbon() {
    const rawStops = colorState.gradientStops;
    const rawTotal = rawStops.reduce((acc, s) => acc + clamp(numOr(s.length_m, 1.0), 0.01, 2000.0), 0);
    const effStops = effectiveGradientStops();
    const effTotal = effStops.reduce((acc, s) => acc + s.length_m, 0) || 1.0;

    const modeLabels = {
      cycle: "循環",
      ping_pong: "折り返し",
      clamp: "片道・1玉完結",
    };
    const modeLabel = modeLabels[colorState.gradientRepeatMode] || "循環";
    if (colorState.gradientRepeatMode === "ping_pong" && rawStops.length >= 3) {
      $("gradientTotalSummary").textContent =
        `1サイクル合計: ${effTotal.toFixed(1)} m（${rawStops.length}色・${modeLabel} / 片道 ${rawTotal.toFixed(1)} m）`;
    } else {
      $("gradientTotalSummary").textContent =
        `1サイクル合計: ${effTotal.toFixed(1)} m（${rawStops.length}色・${modeLabel}）`;
    }

    drawGradientRibbon(effStops, effTotal);
  }

  function drawGradientRibbon(effStops, totalLen) {
    const canvas = $("gradientRibbonCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const m = effStops.length;
    if (m < 2 || totalLen <= 0) return;

    const tau = clamp(numOr(parseFloat($("gradientTransition").value), 45) / 100.0, 0.0, 1.0);
    const startOff = clamp(numOr(parseFloat($("gradientStartOffset").value), 0) / 100.0, 0.0, 0.99);
    const periodic = colorState.gradientRepeatMode !== "clamp";

    const labs = effStops.map((s) => hexToOklab(s.color));
    const lens = effStops.map((s) => s.length_m);
    const ends = [];
    let acc = 0;
    for (let i = 0; i < m; i++) {
      acc += lens[i];
      ends.push(acc);
    }

    const evalOklabAt = (uPos) => {
      let u = periodic ? ((uPos % totalLen) + totalLen) % totalLen : clamp(uPos, 0, totalLen);
      let seg = m - 1;
      for (let i = 0; i < m; i++) {
        if (u <= ends[i]) {
          seg = i;
          break;
        }
      }
      let out = labs[seg];
      if (tau > 1e-6) {
        for (let i = 0; i < m - 1; i++) {
          const b = ends[i];
          const wL = 0.5 * tau * lens[i];
          const wR = 0.5 * tau * lens[i + 1];
          const span = wL + wR;
          if (span > 1e-9 && u >= b - wL && u <= b + wR) {
            const t = clamp((u - (b - wL)) / span, 0, 1);
            const f = t * t * (3 - 2 * t);
            return [
              (1 - f) * labs[i][0] + f * labs[i + 1][0],
              (1 - f) * labs[i][1] + f * labs[i + 1][1],
              (1 - f) * labs[i][2] + f * labs[i + 1][2],
            ];
          }
        }
        if (periodic) {
          const wL = 0.5 * tau * lens[m - 1];
          const wR = 0.5 * tau * lens[0];
          const span = wL + wR;
          if (span > 1e-9) {
            if (u >= totalLen - wL) {
              const t = clamp((u - (totalLen - wL)) / span, 0, 1);
              const f = t * t * (3 - 2 * t);
              return [
                (1 - f) * labs[m - 1][0] + f * labs[0][0],
                (1 - f) * labs[m - 1][1] + f * labs[0][1],
                (1 - f) * labs[m - 1][2] + f * labs[0][2],
              ];
            }
            if (u <= wR) {
              const t = clamp((u + wL) / span, 0, 1);
              const f = t * t * (3 - 2 * t);
              return [
                (1 - f) * labs[m - 1][0] + f * labs[0][0],
                (1 - f) * labs[m - 1][1] + f * labs[0][1],
                (1 - f) * labs[m - 1][2] + f * labs[0][2],
              ];
            }
          }
        }
      }
      return out;
    };

    const imgData = ctx.createImageData(w, h);
    const data = imgData.data;
    for (let x = 0; x < w; x++) {
      const frac = x / Math.max(1, w - 1);
      const uPos = frac * totalLen;
      const [L, a, b] = evalOklabAt(uPos);
      const [R, G, B] = oklabToSrgb255(L, a, b);
      for (let y = 0; y < h; y++) {
        const p = (y * w + x) * 4;
        data[p] = R;
        data[p + 1] = G;
        data[p + 2] = B;
        data[p + 3] = 255;
      }
    }
    ctx.putImageData(imgData, 0, 0);

    // Subtle boundary ticks
    ctx.strokeStyle = "rgba(15, 17, 22, 0.35)";
    ctx.lineWidth = 1;
    for (let i = 0; i < m - 1; i++) {
      const bx = Math.round((ends[i] / totalLen) * w) + 0.5;
      ctx.beginPath();
      ctx.moveTo(bx, h - 6);
      ctx.lineTo(bx, h);
      ctx.stroke();
    }

    // Start offset marker (crisp vertical needle + top triangle)
    const sx = Math.round(startOff * (w - 2)) + 1;
    ctx.fillStyle = "#0f1116";
    ctx.fillRect(sx - 1.5, 0, 3, h);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(sx - 0.5, 0, 1.5, h);
    ctx.beginPath();
    ctx.moveTo(sx, 7);
    ctx.lineTo(sx - 5, 0);
    ctx.lineTo(sx + 5, 0);
    ctx.closePath();
    ctx.fill();

    $("gradientRibbonCaption").textContent =
      `1サイクル配色（0m → ${totalLen.toFixed(1)}m）｜ 白線＝編み始め位置 (${Math.round(startOff * 100)}%)`;
  }

  function setGradientRepeatMode(mode) {
    const safe = ["cycle", "ping_pong", "clamp"].includes(mode) ? mode : "cycle";
    colorState.gradientRepeatMode = safe;
    document.querySelectorAll("#gradientRepeatSeg .seg-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.repeat === safe);
    });
    updateGradientSummaryAndRibbon();
  }

  function renderGradientStopList() {
    const wrap = $("gradientStopList");
    wrap.innerHTML = "";
    const count = colorState.gradientStops.length;
    colorState.gradientStops.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "gradient-stop-row";
      const safeHex = normalizeHex(item.color, "#cccccc");
      const safeLen = clamp(numOr(item.length_m, 3.0), 0.01, 2000.0);
      row.innerHTML = `
        <input type="color" class="color-picker" value="${safeHex}" />
        <input type="text" class="text-input mono hex-input" value="${safeHex}" />
        <input type="number" class="text-input mono len-input" min="0.01" max="2000" step="0.1" value="${Number(safeLen.toFixed(2))}" />
        <span class="sub-label">m</span>
        <div class="gradient-stop-actions">
          <button type="button" class="btn btn-xs btn-ghost grad-up" title="上へ" ${idx === 0 ? "disabled" : ""}>↑</button>
          <button type="button" class="btn btn-xs btn-ghost grad-dn" title="下へ" ${idx === count - 1 ? "disabled" : ""}>↓</button>
          <button type="button" class="btn btn-xs btn-ghost grad-del" title="削除" ${count <= 2 ? "disabled" : ""}>×</button>
        </div>
      `;
      const picker = row.querySelector('input[type="color"]');
      const hex = row.querySelector('input[type="text"]');
      const lenInp = row.querySelector('input[type="number"]');
      const upBtn = row.querySelector(".grad-up");
      const dnBtn = row.querySelector(".grad-dn");
      const delBtn = row.querySelector(".grad-del");

      picker.addEventListener("input", () => {
        colorState.gradientStops[idx].color = picker.value;
        hex.value = picker.value;
        updateGradientSummaryAndRibbon();
        onChange();
      });
      hex.addEventListener("change", () => {
        const clean = normalizeHex(hex.value, colorState.gradientStops[idx].color);
        colorState.gradientStops[idx].color = clean;
        hex.value = clean;
        picker.value = clean;
        updateGradientSummaryAndRibbon();
        onChange();
      });
      lenInp.addEventListener("input", () => {
        const parsed = parseFloat(lenInp.value);
        if (Number.isFinite(parsed) && parsed >= 0.01 && parsed <= 2000.0) {
          colorState.gradientStops[idx].length_m = parsed;
          updateGradientSummaryAndRibbon();
          onChange();
        }
      });
      upBtn.addEventListener("click", () => {
        if (idx > 0) {
          const tmp = colorState.gradientStops[idx - 1];
          colorState.gradientStops[idx - 1] = colorState.gradientStops[idx];
          colorState.gradientStops[idx] = tmp;
          renderGradientStopList();
          onChange();
        }
      });
      dnBtn.addEventListener("click", () => {
        if (idx < colorState.gradientStops.length - 1) {
          const tmp = colorState.gradientStops[idx + 1];
          colorState.gradientStops[idx + 1] = colorState.gradientStops[idx];
          colorState.gradientStops[idx] = tmp;
          renderGradientStopList();
          onChange();
        }
      });
      delBtn.addEventListener("click", () => {
        if (colorState.gradientStops.length > 2) {
          colorState.gradientStops.splice(idx, 1);
          renderGradientStopList();
          onChange();
        }
      });
      wrap.appendChild(row);
    });
    $("btnAddGradientStop").disabled = colorState.gradientStops.length >= 10;
    updateGradientSummaryAndRibbon();
  }

  function normalizedMelangeWeights() {
    const raw = colorState.melangeItems.map((i) => Math.max(0.01, numOr(i.weight, 0.25)));
    const total = raw.reduce((a, b) => a + b, 0) || 1;
    return raw.map((w) => w / total);
  }

  function refreshMelangePercents() {
    const norm = normalizedMelangeWeights();
    const spans = $("melangeList").querySelectorAll(".melange-pct");
    spans.forEach((sp, i) => {
      sp.textContent = `${Math.round((norm[i] || 0) * 100)}%`;
    });
  }

  function renderMelangeList() {
    const wrap = $("melangeList");
    wrap.innerHTML = "";
    const norm = normalizedMelangeWeights();
    colorState.melangeItems.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "color-item";
      const safeHex = normalizeHex(item.color);
      const pct = Math.round((norm[idx] || 0) * 100);
      row.innerHTML = `
        <input type="color" class="color-picker" value="${safeHex}" />
        <input type="text" class="text-input mono hex-input" value="${safeHex}" />
        <input type="range" class="weight-slider" min="0.05" max="1.0" step="0.05" value="${numOr(item.weight, 0.33)}" />
        <span class="mono val-sm melange-pct">${pct}%</span>
        <button type="button" class="btn btn-xs btn-ghost" ${colorState.melangeItems.length <= 2 ? "disabled" : ""}>×</button>
      `;
      const picker = row.querySelector('input[type="color"]');
      const hex = row.querySelector('input[type="text"]');
      const slider = row.querySelector('input[type="range"]');
      const delBtn = row.querySelector("button");

      picker.addEventListener("input", () => {
        colorState.melangeItems[idx].color = picker.value;
        hex.value = picker.value;
        onChange();
      });
      hex.addEventListener("change", () => {
        const clean = normalizeHex(hex.value, colorState.melangeItems[idx].color);
        colorState.melangeItems[idx].color = clean;
        hex.value = clean;
        picker.value = clean;
        onChange();
      });
      slider.addEventListener("input", () => {
        colorState.melangeItems[idx].weight = parseFloat(slider.value);
        refreshMelangePercents();
        onChange();
      });
      delBtn.addEventListener("click", () => {
        if (colorState.melangeItems.length > 2) {
          colorState.melangeItems.splice(idx, 1);
          renderMelangeList();
          onChange();
        }
      });
      wrap.appendChild(row);
    });
    $("btnAddMelangeColor").disabled = colorState.melangeItems.length >= 4;
  }

  function renderTweedNepList() {
    const wrap = $("tweedNepList");
    wrap.innerHTML = "";
    colorState.tweedNeps.forEach((hexVal, idx) => {
      const safeHex = normalizeHex(hexVal);
      const row = document.createElement("div");
      row.className = "color-item";
      row.innerHTML = `
        <input type="color" class="color-picker" value="${safeHex}" />
        <input type="text" class="text-input mono hex-input" value="${safeHex}" />
        <span style="flex:1"></span>
        <button type="button" class="btn btn-xs btn-ghost" ${colorState.tweedNeps.length <= 1 ? "disabled" : ""}>×</button>
      `;
      const picker = row.querySelector('input[type="color"]');
      const hex = row.querySelector('input[type="text"]');
      const delBtn = row.querySelector("button");

      picker.addEventListener("input", () => {
        colorState.tweedNeps[idx] = picker.value;
        hex.value = picker.value;
        onChange();
      });
      hex.addEventListener("change", () => {
        const clean = normalizeHex(hex.value, colorState.tweedNeps[idx]);
        colorState.tweedNeps[idx] = clean;
        hex.value = clean;
        picker.value = clean;
        onChange();
      });
      delBtn.addEventListener("click", () => {
        if (colorState.tweedNeps.length > 1) {
          colorState.tweedNeps.splice(idx, 1);
          // Length changed -> drop stale custom nep_weights so backend normalizes evenly
          colorState.tweedNepWeights = null;
          renderTweedNepList();
          onChange();
        }
      });
      wrap.appendChild(row);
    });
    $("btnAddTweedNep").disabled = colorState.tweedNeps.length >= 3;
  }

  function setPattern(pattern) {
    const safePattern = ["solid", "melange", "tweed", "gradient"].includes(pattern)
      ? pattern
      : "solid";
    colorState.pattern = safePattern;
    document.querySelectorAll("#colorPatternSeg .seg-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.pattern === safePattern);
    });
    $("colorSolidBox").hidden = safePattern !== "solid";
    $("colorMelangeBox").hidden = safePattern !== "melange";
    $("colorTweedBox").hidden = safePattern !== "tweed";
    $("colorGradientBox").hidden = safePattern !== "gradient";
    $("strandCycleHint").hidden = safePattern !== "gradient";
    if (safePattern === "gradient") {
      updateGradientSummaryAndRibbon();
    }
  }

  function reset() {
    colorState.pattern = "solid";
    colorState.melangeItems = [
      { color: "#3b5249", weight: 0.55 },
      { color: "#5e7a6e", weight: 0.30 },
      { color: "#a7b8ae", weight: 0.15 },
    ];
    colorState.tweedNeps = ["#7a3b2e", "#2f4858", "#c48f36"];
    colorState.tweedNepWeights = null;
    colorState.gradientStops = [
      { color: "#c85a3b", length_m: 3.5 },
      { color: "#dfa149", length_m: 3.5 },
      { color: "#5a867b", length_m: 3.5 },
      { color: "#35536b", length_m: 3.5 },
    ];
    colorState.gradientRepeatMode = "cycle";

    $("solidBaseColor").value = "#efe6d5";
    $("solidBaseHex").value = "#efe6d5";
    $("solidVariation").value = "0.05";
    $("solidVariationVal").textContent = "0.05";

    $("melangeGranularity").value = "0.35";
    $("melangeGranularityVal").textContent = "0.35";

    $("tweedBaseColor").value = "#c9bda6";
    $("tweedBaseHex").value = "#c9bda6";
    $("tweedBaseVariation").value = "0.04";
    $("tweedBaseVariationVal").textContent = "0.04";
    $("tweedNepSize").value = "1.5";
    $("tweedNepSizeVal").textContent = "1.5 mm";
    $("tweedNepFreq").value = "0.25";
    $("tweedNepFreqVal").textContent = "0.25";

    $("gradientTransition").value = "45";
    $("gradientTransitionVal").textContent = "45%";
    $("gradientStartOffset").value = "0";
    $("gradientStartOffsetVal").textContent = "0%";
    $("gradientVariation").value = "0.04";
    $("gradientVariationVal").textContent = "0.04";
    $("gradientPreviewScale").value = "auto";

    renderMelangeList();
    renderTweedNepList();
    renderGradientStopList();
    setGradientRepeatMode("cycle");
    setPattern("solid");
  }

  function populate(colorCfg) {
    reset();
    const c = colorCfg || { pattern: "solid", base_color: "#efe6d5" };
    setPattern(c.pattern);
    if (c.pattern === "solid") {
      const hex = normalizeHex(c.base_color, "#efe6d5");
      $("solidBaseColor").value = hex;
      $("solidBaseHex").value = hex;
      const v = numOr(c.variation, 0.05);
      $("solidVariation").value = String(v);
      $("solidVariationVal").textContent = v.toFixed(2);
    } else if (c.pattern === "melange") {
      const cols =
        Array.isArray(c.colors) && c.colors.length >= 2 ? c.colors.slice(0, 4) : ["#3b5249", "#a7b8ae"];
      const wts =
        Array.isArray(c.weights) && c.weights.length === cols.length
          ? c.weights
          : cols.map(() => 1 / cols.length);
      colorState.melangeItems = cols.map((col, i) => ({
        color: normalizeHex(col),
        weight: Number(numOr(wts[i], 1 / cols.length).toFixed(4)),
      }));
      renderMelangeList();
      const gran = numOr(c.granularity, 0.35);
      $("melangeGranularity").value = String(gran);
      $("melangeGranularityVal").textContent = gran.toFixed(2);
    } else if (c.pattern === "tweed") {
      const hex = normalizeHex(c.base_color, "#c9bda6");
      $("tweedBaseColor").value = hex;
      $("tweedBaseHex").value = hex;
      const neps =
        Array.isArray(c.nep_colors) && c.nep_colors.length >= 1 ? c.nep_colors.slice(0, 3) : ["#7a3b2e"];
      colorState.tweedNeps = neps.map((n) => normalizeHex(n));
      // Preserve explicit nep_weights from YAML when valid and matching nep_colors length
      if (Array.isArray(c.nep_weights) && c.nep_weights.length === colorState.tweedNeps.length) {
        colorState.tweedNepWeights = c.nep_weights.map((w) => numOr(w, 1 / colorState.tweedNeps.length));
      } else {
        colorState.tweedNepWeights = null;
      }
      renderTweedNepList();
      const bv = numOr(c.base_variation, 0.04);
      $("tweedBaseVariation").value = String(bv);
      $("tweedBaseVariationVal").textContent = bv.toFixed(2);
      const ns = numOr(c.nep_size_mm, 1.5);
      $("tweedNepSize").value = String(ns);
      $("tweedNepSizeVal").textContent = `${ns.toFixed(1)} mm`;
      const nf = numOr(c.nep_frequency, 0.25);
      $("tweedNepFreq").value = String(nf);
      $("tweedNepFreqVal").textContent = nf.toFixed(2);
    } else if (c.pattern === "gradient") {
      const stops =
        Array.isArray(c.stops) && c.stops.length >= 2
          ? c.stops.slice(0, 10).map((s) => ({
              color: normalizeHex(s.color, "#cccccc"),
              length_m: clamp(numOr(s.length_m, 3.0), 0.01, 2000.0),
            }))
          : [
              { color: "#c85a3b", length_m: 3.5 },
              { color: "#35536b", length_m: 3.5 },
            ];
      colorState.gradientStops = stops;
      const transPct = Math.round(clamp(numOr(c.transition, 0.45), 0.0, 1.0) * 100);
      $("gradientTransition").value = String(transPct);
      $("gradientTransitionVal").textContent = `${transPct}%`;
      const offPct = Math.round(clamp(numOr(c.start_offset, 0.0), 0.0, 0.99) * 100);
      $("gradientStartOffset").value = String(offPct);
      $("gradientStartOffsetVal").textContent = `${offPct}%`;
      const gv = clamp(numOr(c.variation, 0.04), 0.0, 0.25);
      $("gradientVariation").value = String(gv);
      $("gradientVariationVal").textContent = gv.toFixed(2);
      setGradientRepeatMode(c.repeat_mode || "cycle");
      renderGradientStopList();
    }
  }

  function buildPayload() {
    if (colorState.pattern === "solid") {
      return {
        pattern: "solid",
        base_color: normalizeHex($("solidBaseHex").value, "#efe6d5"),
        variation: numOr(parseFloat($("solidVariation").value), 0.05),
      };
    }
    if (colorState.pattern === "melange") {
      const items = colorState.melangeItems.slice(0, 4);
      const normWeights = normalizedMelangeWeights().slice(0, items.length);
      return {
        pattern: "melange",
        colors: items.map((i) => normalizeHex(i.color)),
        weights: normWeights.map((w) => Number(w.toFixed(4))),
        granularity: numOr(parseFloat($("melangeGranularity").value), 0.35),
      };
    }
    if (colorState.pattern === "gradient") {
      const stops = colorState.gradientStops.slice(0, 10).map((s) => ({
        color: normalizeHex(s.color, "#cccccc"),
        length_m: clamp(round2(numOr(s.length_m, 1.0)), 0.01, 2000.0),
      }));
      return {
        pattern: "gradient",
        stops,
        transition: round2(clamp(numOr(parseFloat($("gradientTransition").value), 45) / 100.0, 0.0, 1.0)),
        repeat_mode: colorState.gradientRepeatMode,
        start_offset: round2(
          clamp(numOr(parseFloat($("gradientStartOffset").value), 0) / 100.0, 0.0, 0.99)
        ),
        variation: round2(clamp(numOr(parseFloat($("gradientVariation").value), 0.04), 0.0, 0.5)),
      };
    }
    const neps = colorState.tweedNeps.slice(0, 3);
    const out = {
      pattern: "tweed",
      base_color: normalizeHex($("tweedBaseHex").value, "#c9bda6"),
      base_variation: numOr(parseFloat($("tweedBaseVariation").value), 0.04),
      nep_colors: neps.map((c) => normalizeHex(c)),
      nep_size_mm: Math.max(0.1, numOr(parseFloat($("tweedNepSize").value), 1.5)),
      nep_frequency: numOr(parseFloat($("tweedNepFreq").value), 0.25),
    };
    if (
      Array.isArray(colorState.tweedNepWeights) &&
      colorState.tweedNepWeights.length === neps.length
    ) {
      out.nep_weights = colorState.tweedNepWeights.map((w) => Number(w.toFixed(4)));
    }
    return out;
  }

  function bindEvents() {
    document.querySelectorAll("#colorPatternSeg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setPattern(btn.dataset.pattern);
        if (btn.dataset.pattern === "melange") renderMelangeList();
        if (btn.dataset.pattern === "tweed") renderTweedNepList();
        if (btn.dataset.pattern === "gradient") renderGradientStopList();
        onChange();
      });
    });

    const syncColorPair = (pickerId, hexId) => {
      $(pickerId).addEventListener("input", () => {
        $(hexId).value = $(pickerId).value;
        onChange();
      });
      $(hexId).addEventListener("change", () => {
        const clean = normalizeHex($(hexId).value, $(pickerId).value);
        $(hexId).value = clean;
        $(pickerId).value = clean;
        onChange();
      });
    };
    syncColorPair("solidBaseColor", "solidBaseHex");
    syncColorPair("tweedBaseColor", "tweedBaseHex");

    $("btnAddMelangeColor").addEventListener("click", () => {
      if (colorState.melangeItems.length < 4) {
        colorState.melangeItems.push({ color: "#9aa5b1", weight: 0.25 });
        renderMelangeList();
        onChange();
      }
    });
    $("btnAddTweedNep").addEventListener("click", () => {
      if (colorState.tweedNeps.length < 3) {
        colorState.tweedNeps.push("#d97757");
        colorState.tweedNepWeights = null;
        renderTweedNepList();
        onChange();
      }
    });

    // Gradient stop add, equalize, repeat mode, and live sliders (0ms ribbon update)
    $("btnAddGradientStop").addEventListener("click", () => {
      if (colorState.gradientStops.length < 10) {
        const nextCol =
          DEFAULT_GRADIENT_PALETTE[colorState.gradientStops.length % DEFAULT_GRADIENT_PALETTE.length];
        const avgLen =
          colorState.gradientStops.reduce((a, s) => a + numOr(s.length_m, 3.0), 0) /
          Math.max(1, colorState.gradientStops.length);
        colorState.gradientStops.push({
          color: nextCol,
          length_m: Math.max(0.01, round2(avgLen)),
        });
        renderGradientStopList();
        onChange();
      }
    });
    $("btnGradientEqualize").addEventListener("click", () => {
      const n = colorState.gradientStops.length;
      if (n < 2) return;
      const total = colorState.gradientStops.reduce(
        (acc, s) => acc + clamp(numOr(s.length_m, 1.0), 0.01, 2000.0),
        0
      );
      const each = Math.max(0.01, round2(total / n));
      colorState.gradientStops.forEach((s) => {
        s.length_m = each;
      });
      renderGradientStopList();
      onChange();
    });
    document.querySelectorAll("#gradientRepeatSeg .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setGradientRepeatMode(btn.dataset.repeat);
        onChange();
      });
    });

    const bindColorSlider = (inputId, outId, fmt, extraFn = null) => {
      $(inputId).addEventListener("input", () => {
        $(outId).textContent = fmt(parseFloat($(inputId).value));
        if (extraFn) extraFn();
        onChange();
      });
    };
    bindColorSlider("solidVariation", "solidVariationVal", (v) => v.toFixed(2));
    bindColorSlider("melangeGranularity", "melangeGranularityVal", (v) => v.toFixed(2));
    bindColorSlider("tweedBaseVariation", "tweedBaseVariationVal", (v) => v.toFixed(2));
    bindColorSlider("tweedNepSize", "tweedNepSizeVal", (v) => `${v.toFixed(1)} mm`);
    bindColorSlider("tweedNepFreq", "tweedNepFreqVal", (v) => v.toFixed(2));
    bindColorSlider(
      "gradientTransition",
      "gradientTransitionVal",
      (v) => `${Math.round(v)}%`,
      updateGradientSummaryAndRibbon
    );
    bindColorSlider(
      "gradientStartOffset",
      "gradientStartOffsetVal",
      (v) => `${Math.round(v)}%`,
      updateGradientSummaryAndRibbon
    );
    bindColorSlider("gradientVariation", "gradientVariationVal", (v) => v.toFixed(2));
  }

  return {
    bindEvents,
    reset,
    populate,
    buildPayload,
    setPattern,
  };
}

const colorController = createColorController({
  onChange: () => scheduleLiveUpdate(),
});

// ---------------------------------------------------------------------------
// Card 1 / Header Save Badge
// ---------------------------------------------------------------------------
function updateSaveButtonUI() {
  const rec = state.selectedRecord;
  const isUser = Boolean(rec && rec.source === "user");
  const saveBtn = $("btnSave");
  const delBtn = $("btnDelete");
  const badge = $("yarnSourceBadge");

  if (isUser) {
    saveBtn.textContent = "上書き保存";
    badge.textContent = "★ マイ糸（保存済み）";
    badge.className = "pill pill-user";
    delBtn.disabled = false;
  } else if (rec && rec.source === "preset") {
    saveBtn.textContent = "別名でマイ糸に保存";
    badge.textContent = "📦 プリセット（編集すると別名保存）";
    badge.className = "pill pill-muted";
    delBtn.disabled = true;
  } else {
    saveBtn.textContent = "マイ糸として保存";
    badge.textContent = "✦ 未保存の新規マイ糸";
    badge.className = "pill pill-accent";
    delBtn.disabled = true;
  }
}

// ---------------------------------------------------------------------------
// Card 3: Strictly Exclusive 3-Mode Spec Helpers
// ---------------------------------------------------------------------------
function getActiveSnapshot() {
  if (state.specMode === "label") {
    const sts = clamp(numOr(parseFloat($("labelGaugeStitches").value), 19.0), 4.0, 80.0);
    const rows = clamp(numOr(parseFloat($("labelGaugeRows").value), 26.0), 4.0, 120.0);
    const style = ["crisp", "standard", "bulky"].includes($("labelSpinningStyle").value)
      ? $("labelSpinningStyle").value
      : "standard";
    const fallbackSpec = computeSimpleGaugeSpec(sts, style);
    const est = state.lastLabelEstimate;
    const loaded = state.labelLoadedFallback;
    const recD = est?.recommended_diameter_mm ?? loaded?.diameter_mm ?? fallbackSpec.diameter_mm;
    const diameter = state.labelOverrideDiameter
      ? clamp(round2(state.labelManualDiameterMm), 0.5, 12.0)
      : round2(recD);
    const comp = est?.compressibility ?? loaded?.compressibility ?? fallbackSpec.compressibility;
    const elas = est?.elasticity ?? loaded?.elasticity ?? fallbackSpec.elasticity;
    return { sts, rows, diameter, comp, elas, plump: comp >= 0.65 };
  }

  if (state.specMode === "simple") {
    const sts = clamp(numOr(parseFloat($("simpleGaugeStitches").value), 19.0), 4.0, 80.0);
    const rows = clamp(numOr(parseFloat($("simpleGaugeRows").value), 26.0), 4.0, 120.0);
    const spec = computeSimpleGaugeSpec(sts, state.simpleStyle);
    return {
      sts,
      rows,
      diameter: spec.diameter_mm,
      comp: spec.compressibility,
      elas: spec.elasticity,
      plump: spec.compressibility >= 0.65,
    };
  }

  // "manual"
  const diameter = clamp(round2(state.manualDiameterMm), 0.5, 12.0);
  const ng = state.lastNormalizedGauge;
  const sts =
    state.manualGaugeMode === "absolute"
      ? clamp(numOr(parseFloat($("gaugeStitches").value), 18.0), 4.0, 80.0)
      : ng?.stitches_per_10cm || 18.0;
  const rows =
    state.manualGaugeMode === "absolute"
      ? clamp(numOr(parseFloat($("gaugeRows").value), 24.0), 4.0, 120.0)
      : ng?.rows_per_10cm || 24.0;
  const comp =
    state.physCompOverride != null
      ? state.physCompOverride
      : state.manualLoadedPlump
      ? DEFAULT_PLUMP_COMP
      : DEFAULT_STANDARD_COMP;
  const elas = state.physElasOverride != null ? state.physElasOverride : DEFAULT_ELASTICITY;
  const plump = state.physCompOverride != null ? comp >= 0.65 : state.manualLoadedPlump;
  return { sts, rows, diameter, comp, elas, plump };
}

function setSpecModeUI(mode) {
  const safeMode = ["label", "simple", "manual"].includes(mode) ? mode : "simple";
  state.specMode = safeMode;
  document.querySelectorAll("#specModeSeg .seg-btn").forEach((btn) => {
    const active = btn.dataset.specMode === safeMode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $("specPanelLabel").hidden = safeMode !== "label";
  $("specPanelSimple").hidden = safeMode !== "simple";
  $("specPanelManual").hidden = safeMode !== "manual";
  $("specModeBadge").textContent = SPEC_MODE_LABELS[safeMode];
}

function setManualDiameterUI(d) {
  const exact = clamp(round2(numOr(d, 2.6)), 0.5, 12.0);
  state.manualDiameterMm = exact;
  $("diameterSlider").value = String(clamp(exact, 0.8, 6.0));
  $("manualDiameterInput").value = exact.toFixed(2);
  $("weightHint").textContent = weightHintForDiameter(exact);
  return exact;
}

function setManualGaugeModeUI(mode) {
  const safeMode = ["absolute", "auto", "relative"].includes(mode) ? mode : "absolute";
  state.manualGaugeMode = safeMode;
  document.querySelectorAll("#manualGaugeModeSeg .seg-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.gmode === safeMode);
  });
  $("manualGaugeAbsoluteBox").hidden = safeMode !== "absolute";
  $("manualGaugeRelativeBox").hidden = safeMode !== "relative";
}

function syncManualMechanicsUI() {
  const effComp =
    state.physCompOverride != null
      ? state.physCompOverride
      : state.manualLoadedPlump
      ? DEFAULT_PLUMP_COMP
      : DEFAULT_STANDARD_COMP;
  const effElas = state.physElasOverride != null ? state.physElasOverride : DEFAULT_ELASTICITY;
  $("physCompressibility").value = String(round2(effComp));
  $("physCompressibilityVal").textContent = effComp.toFixed(2);
  $("physElasticity").value = String(round2(effElas));
  $("physElasticityVal").textContent = effElas.toFixed(2);
  if (state.physCompOverride != null || state.physElasOverride != null) {
    $("physModeHint").textContent = `カスタム物性を適用中（plump=${effComp >= 0.65 ? "ON" : "OFF"}自動連動）`;
  } else if (state.manualLoadedPlump) {
    $("physModeHint").textContent = "ふっくら標準値 (0.82 / 0.72)";
  } else {
    $("physModeHint").textContent = "標準デフォルト値 (0.35 / 0.72)";
  }
}

function setSimpleStyleUI(style) {
  const safeStyle = SIMPLE_STYLE_SPECS[style] ? style : "standard";
  state.simpleStyle = safeStyle;
  document.querySelectorAll("#simpleStyleSeg .seg-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.simpleStyle === safeStyle);
  });
  updateSimpleSummaryUI();
}

function updateSimpleSummaryUI() {
  const sts = clamp(numOr(parseFloat($("simpleGaugeStitches").value), 19.0), 4.0, 80.0);
  const spec = computeSimpleGaugeSpec(sts, state.simpleStyle);
  const styleInfo = SIMPLE_STYLE_SPECS[spec.style];
  $("simpleSummaryDiameter").textContent = `有効太さ: ${spec.diameter_mm.toFixed(2)} mm（${weightHintForDiameter(spec.diameter_mm)}）`;
  $("simpleSummaryMechanics").textContent = `潰れやすさ: ${spec.compressibility.toFixed(2)} ／ 弾性・戻り: ${spec.elasticity.toFixed(2)}（${styleInfo.label}）`;
  $("simpleSummaryFill").textContent = `1目幅あたり充填率: ${Math.round(spec.fill_ratio * 100)}%`;
}

function setLabelOverrideUI(enabled, diameterMm = null) {
  state.labelOverrideDiameter = Boolean(enabled);
  $("labelOverrideDiameter").checked = state.labelOverrideDiameter;
  $("labelOverrideBox").hidden = !state.labelOverrideDiameter;
  if (diameterMm != null && Number.isFinite(diameterMm)) {
    const exact = clamp(round2(diameterMm), 0.5, 12.0);
    state.labelManualDiameterMm = exact;
    $("labelDiameterSlider").value = String(clamp(exact, 0.8, 6.0));
    $("labelDiameterInput").value = exact.toFixed(2);
  }
  updateLabelDiameterSummaryUI();
}

function updateLabelDiameterSummaryUI() {
  const est = state.lastLabelEstimate;
  const rec = est?.recommended_diameter_mm;
  if (rec == null) {
    $("labelDiameterSummary").textContent = state.labelOverrideDiameter
      ? `微調整 ${state.labelManualDiameterMm.toFixed(2)} mm`
      : "推奨太さを計算中...";
    return;
  }
  if (state.labelOverrideDiameter) {
    $("labelDiameterSummary").textContent = `推奨 ${rec.toFixed(2)} mm → 微調整 ${state.labelManualDiameterMm.toFixed(2)} mm`;
  } else {
    $("labelDiameterSummary").textContent = `推奨 ${rec.toFixed(2)} mm（自動適用）`;
    $("labelDiameterSlider").value = String(clamp(rec, 0.8, 6.0));
    $("labelDiameterInput").value = rec.toFixed(2);
    state.labelManualDiameterMm = round2(rec);
  }
}

function updateTightnessHintNow(ngOverride = null) {
  const snap = getActiveSnapshot();
  const ng = ngOverride || state.lastNormalizedGauge;

  let stitchWidthMm = null;
  let stsPer10cm = null;
  if (state.specMode === "label" || state.specMode === "simple" || state.manualGaugeMode === "absolute") {
    stsPer10cm = snap.sts;
    if (stsPer10cm > 0) stitchWidthMm = 100.0 / stsPer10cm;
  } else if (ng && ng.stitch_width_mm > 0) {
    stitchWidthMm = ng.stitch_width_mm;
    stsPer10cm = ng.stitches_per_10cm;
  }
  if (!stitchWidthMm || !stsPer10cm) return;

  const fillRatio = snap.diameter / Math.max(stitchWidthMm, 0.1);
  const fillPct = Math.round(fillRatio * 100);
  const bulkyFactor = clamp((snap.comp - 0.35) / 0.5, 0, 1);
  const lowThr = 0.40 + 0.04 * bulkyFactor;
  const highThr = 0.62 + 0.08 * bulkyFactor;
  const recD = recommendedStandardDiameterForStitches(stsPer10cm);

  const hintEl = $("gaugeTightnessHint");
  hintEl.hidden = false;
  if (fillRatio < lowThr) {
    hintEl.className = "tightness-hint is-warn";
    hintEl.textContent =
      `💡 ゲージに対して糸が細め（詰まり率 ${fillPct}%）のため、ローゲージ風の透け感が出ます（標準目安: 約 ${recD.toFixed(2)}mm）。`;
  } else if (fillRatio > highThr) {
    hintEl.className = "tightness-hint is-warn";
    hintEl.textContent =
      `💡 ゲージに対して糸がかなり太め（詰まり率 ${fillPct}%）のため、目が強く詰まった厚手の仕上がりになります（標準目安: 約 ${recD.toFixed(2)}mm）。`;
  } else {
    hintEl.className = "tightness-hint is-ok";
    hintEl.textContent =
      snap.comp >= 0.65
        ? `✓ ふっくらバルキーな詰まり具合（詰まり率 ${fillPct}%・空気を含んだぷっくり仕上がり）`
        : `✓ 標準的な目の詰まり具合（詰まり率 ${fillPct}%・すっきり自然な仕上がり）`;
  }
}

function switchSpecMode(nextMode) {
  if (!["label", "simple", "manual"].includes(nextMode) || nextMode === state.specMode) return;
  const snap = getActiveSnapshot();

  if (nextMode === "label") {
    $("labelGaugeStitches").value = String(Number(snap.sts.toFixed(1)));
    $("labelGaugeRows").value = String(Number(snap.rows.toFixed(1)));
    state.labelLoadedFallback = null;
    setLabelOverrideUI(false, snap.diameter);
    setSpecModeUI("label");
    runLabelEstimate();
    return;
  }

  // Leaving "label" mode always discards transient label estimate so label_spec is null
  state.lastLabelEstimate = null;
  state.labelLoadedFallback = null;
  clearTimeout(state.labelTimer);

  if (nextMode === "simple") {
    $("simpleGaugeStitches").value = String(Number(snap.sts.toFixed(1)));
    $("simpleGaugeRows").value = String(Number(snap.rows.toFixed(1)));
    const inferredStyle =
      snap.comp <= 0.28 ? "crisp" : snap.comp >= 0.62 ? "bulky" : "standard";
    setSpecModeUI("simple");
    setSimpleStyleUI(inferredStyle);
    updateTightnessHintNow();
    scheduleLiveUpdate(true);
    return;
  }

  // Switching to "manual": carry over active effective values smoothly
  setManualDiameterUI(snap.diameter);
  $("gaugeStitches").value = String(Number(snap.sts.toFixed(1)));
  $("gaugeRows").value = String(Number(snap.rows.toFixed(1)));
  setManualGaugeModeUI("absolute");
  state.physCompOverride = round2(snap.comp);
  state.physElasOverride = round2(snap.elas);
  state.manualLoadedPlump = snap.comp >= 0.65;
  syncManualMechanicsUI();
  setSpecModeUI("manual");
  updateTightnessHintNow();
  scheduleLiveUpdate(true);
}

// ---------------------------------------------------------------------------
// Mode A: Commercial Yarn Label Fiber Blend UI & Live Estimation
// ---------------------------------------------------------------------------
function refreshLabelFiberPercents() {
  const totalPct =
    state.labelFibers.reduce((acc, f) => acc + Math.max(0.1, numOr(f.percent, 0)), 0) || 100;
  const spans = $("labelFiberList").querySelectorAll(".fiber-pct-label");
  state.labelFibers.forEach((item, idx) => {
    if (spans[idx]) {
      const normPct = Math.round((Math.max(0.1, numOr(item.percent, 0)) / totalPct) * 100);
      spans[idx].textContent = `${normPct}%`;
    }
  });
}

function renderLabelFiberList() {
  const wrap = $("labelFiberList");
  wrap.innerHTML = "";
  const totalPct =
    state.labelFibers.reduce((acc, f) => acc + Math.max(0.1, numOr(f.percent, 0)), 0) || 100;

  state.labelFibers.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "fiber-row";
    const optsHtml = FIBER_OPTIONS.map(
      (o) => `<option value="${o.value}" ${o.value === item.fiber ? "selected" : ""}>${o.label}</option>`
    ).join("");
    const normPct = Math.round((Math.max(0.1, numOr(item.percent, 0)) / totalPct) * 100);
    row.innerHTML = `
      <select class="select-input compact-select">${optsHtml}</select>
      <input type="number" class="text-input mono compact-input" min="1" max="100" step="1" value="${numOr(item.percent, 50)}" />
      <span class="mono val-sm fiber-pct-label">${normPct}%</span>
      <button type="button" class="btn btn-xs btn-ghost" ${state.labelFibers.length <= 1 ? "disabled" : ""}>×</button>
    `;
    const sel = row.querySelector("select");
    const inp = row.querySelector("input");
    const delBtn = row.querySelector("button");

    sel.addEventListener("change", () => {
      state.labelFibers[idx].fiber = sel.value;
      scheduleLabelEstimate();
    });
    inp.addEventListener("input", () => {
      const parsed = parseFloat(inp.value);
      if (Number.isFinite(parsed) && parsed > 0) {
        state.labelFibers[idx].percent = clamp(parsed, 1, 100);
        refreshLabelFiberPercents();
        scheduleLabelEstimate();
      }
    });
    delBtn.addEventListener("click", () => {
      if (state.labelFibers.length > 1) {
        state.labelFibers.splice(idx, 1);
        renderLabelFiberList();
        scheduleLabelEstimate();
      }
    });
    wrap.appendChild(row);
  });
  $("btnAddLabelFiber").disabled = state.labelFibers.length >= 4;
}

function buildLabelSpecFromForm() {
  if (state.specMode !== "label") return null;
  const weightG = Math.max(0.5, numOr(parseFloat($("labelWeightG").value), 25));
  const lengthM = Math.max(0.5, numOr(parseFloat($("labelLengthM").value), 44));
  const style = ["crisp", "standard", "bulky"].includes($("labelSpinningStyle").value)
    ? $("labelSpinningStyle").value
    : "standard";
  const fibers = state.labelFibers
    .slice(0, 4)
    .map((f) => ({ fiber: f.fiber, percent: Math.max(1, numOr(f.percent, 10)) }));
  return {
    ball_weight_g: weightG,
    ball_length_m: lengthM,
    fibers,
    spinning_style: style,
  };
}

function renderLabelPhysicsBadge(est) {
  const badge = $("labelPhysicsBadge");
  if (!est) {
    badge.textContent = "市販ラベルの線密度・純繊維径・空気含有率を計算中...";
    return;
  }
  const airPct = (est.air_fraction * 100).toFixed(1);
  const catLabel =
    est.air_category === "bulky"
      ? "高バルキー"
      : est.air_category === "dense"
      ? "高密度・すっきり"
      : "標準ウール系";
  const recD = numOr(est.recommended_diameter_mm, est.estimated_diameter_mm);
  badge.textContent =
    `${est.meters_per_gram.toFixed(2)} m/g (${Math.round(est.tex)} tex) ｜ ` +
    `純繊維径 ${est.core_diameter_mm.toFixed(2)}mm ｜ ` +
    `空気含有率 ${airPct}%（${catLabel}）｜ ` +
    `潰れ ${est.compressibility.toFixed(2)} / 弾性 ${est.elasticity.toFixed(2)} ｜ 推奨太さ ${recD.toFixed(2)}mm`;
}

function scheduleLabelEstimate({ immediate = false } = {}) {
  if (state.specMode !== "label") return;
  clearTimeout(state.labelTimer);
  state.labelTimer = setTimeout(() => {
    runLabelEstimate();
  }, immediate ? 0 : 120);
}

async function runLabelEstimate({ initialSavedDiameter = null } = {}) {
  if (state.specMode !== "label") return null;
  const spec = buildLabelSpecFromForm();
  if (!spec) return null;

  const sts = clamp(numOr(parseFloat($("labelGaugeStitches").value), 19.0), 4.0, 80.0);
  const rows = clamp(numOr(parseFloat($("labelGaugeRows").value), 26.0), 4.0, 120.0);
  const overrideD =
    initialSavedDiameter != null
      ? initialSavedDiameter
      : state.labelOverrideDiameter
      ? state.labelManualDiameterMm
      : null;

  const seq = ++state.labelEstimateSeq;
  try {
    const est = await apiJson("/api/yarns/estimate-label", {
      method: "POST",
      body: JSON.stringify({
        label_spec: spec,
        stitches_per_10cm: sts,
        rows_per_10cm: rows,
        diameter_mm: overrideD,
      }),
    });
    // Ignore stale async responses if user changed mode or triggered another estimate
    if (seq !== state.labelEstimateSeq || state.specMode !== "label") return null;

    state.lastLabelEstimate = est;
    state.labelLoadedFallback = null;

    if (initialSavedDiameter != null) {
      const recD = numOr(est.recommended_diameter_mm, est.estimated_diameter_mm);
      const isOverridden = Math.abs(initialSavedDiameter - recD) > 0.02;
      setLabelOverrideUI(isOverridden, isOverridden ? initialSavedDiameter : recD);
    } else {
      updateLabelDiameterSummaryUI();
    }

    renderLabelPhysicsBadge(est);
    updateTightnessHintNow();
    scheduleLiveUpdate(true);
    return est;
  } catch (err) {
    if (seq === state.labelEstimateSeq) {
      showValidationError(err.message);
    }
    return null;
  }
}

async function handleApplyLabelSurfaceToCard4() {
  if (state.specMode !== "label") return;
  let est = state.lastLabelEstimate;
  if (!est) {
    est = await runLabelEstimate();
  }
  if (!est) return;

  $("fuzzDensity").value = String(est.fuzz_density);
  $("fuzzDensityVal").textContent = est.fuzz_density.toFixed(2);
  $("fuzzLength").value = String(est.fuzz_length_mm);
  $("fuzzLengthVal").textContent = `${est.fuzz_length_mm.toFixed(1)} mm`;

  $("lusterRoughness").value = String(est.roughness);
  $("lusterRoughnessVal").textContent = est.roughness.toFixed(2);
  $("lusterSheen").value = String(est.sheen);
  $("lusterSheenVal").textContent = est.sheen.toFixed(2);

  $("twistDef").value = String(est.twist_definition);
  $("twistDefVal").textContent = est.twist_definition.toFixed(2);

  showToast(
    `素材混率から表面質感をセットしました（毛羽 ${est.fuzz_density.toFixed(2)} / マット ${est.roughness.toFixed(2)} / 撚り凹凸 ${est.twist_definition.toFixed(2)}）`
  );
  scheduleLiveUpdate(true);
}

// ---------------------------------------------------------------------------
// Card 4: Slub Master Toggle & Visual Badge
// ---------------------------------------------------------------------------
function updateSurfaceVisualBadge() {
  const badge = $("surfaceVisualBadge");
  const affectsPhysics = $("slubEnabled").checked && $("slubAffectPhysics").checked;
  if (affectsPhysics) {
    badge.textContent = "物理キャッシュ対象（スラブ当たり判定ON）";
    badge.className = "pill pill-warn-soft";
  } else {
    badge.textContent = "見た目専用・物理キャッシュ再利用";
    badge.className = "pill pill-visual";
  }
}

function setSlubEnabledUI(enabled) {
  const isOn = Boolean(enabled);
  $("slubEnabled").checked = isOn;
  $("slubControlsGroup").classList.toggle("is-disabled", !isOn);
  $("slubAmp").disabled = !isOn;
  $("slubPitch").disabled = !isOn;
  $("slubIrreg").disabled = !isOn;
  $("slubAffectPhysics").disabled = !isOn;
  if (!isOn) {
    $("slubAmpVal").textContent = "0.00";
  } else {
    const amp = numOr(parseFloat($("slubAmp").value), 0.25);
    $("slubAmpVal").textContent = amp.toFixed(2);
  }
  updateSurfaceVisualBadge();
}

// ---------------------------------------------------------------------------
// Clean Reset + Serialize / Populate Form <-> YarnConfig JSON
// ---------------------------------------------------------------------------
function resetTransientEditorState() {
  clearTimeout(state.labelTimer);
  state.labelEstimateSeq += 1;
  state.lastLabelEstimate = null;
  state.labelLoadedFallback = null;
  state.labelOverrideDiameter = false;
  state.labelManualDiameterMm = 2.74;
  state.labelFibers = [{ fiber: "wool", percent: 100 }];

  $("labelWeightG").value = "25";
  $("labelLengthM").value = "44";
  $("labelSpinningStyle").value = "standard";
  $("labelGaugeStitches").value = "19";
  $("labelGaugeRows").value = "26";
  renderLabelFiberList();
  renderLabelPhysicsBadge(null);
  setLabelOverrideUI(false, 2.74);

  state.simpleStyle = "standard";
  $("simpleGaugeStitches").value = "19";
  $("simpleGaugeRows").value = "26";

  state.manualDiameterMm = 2.6;
  state.manualGaugeMode = "absolute";
  state.physCompOverride = null;
  state.physElasOverride = null;
  state.manualLoadedPlump = false;
  state.lastNormalizedGauge = null;
  state.idManuallyEdited = false;

  colorController.reset();
  setSlubEnabledUI(false);
  $("slubAmp").value = "0.25";
  $("slubAmpVal").textContent = "0.00";
  $("slubPitch").value = "30";
  $("slubPitchVal").textContent = "30 mm";
  $("slubIrreg").value = "0.30";
  $("slubIrregVal").textContent = "0.30";
  $("slubAffectPhysics").checked = false;
  updateSurfaceVisualBadge();
}

function buildYarnPayloadFromForm() {
  const colorObj = colorController.buildPayload();

  let diameter = 2.6;
  let comp = null;
  let elas = null;
  let plump = false;
  let gaugeObj;
  let labelSpec = null;

  if (state.specMode === "label") {
    const snap = getActiveSnapshot();
    diameter = snap.diameter;
    comp = round2(snap.comp);
    elas = round2(snap.elas);
    plump = comp >= 0.65;
    gaugeObj = {
      mode: "absolute",
      stitches_per_10cm: snap.sts,
      rows_per_10cm: snap.rows,
    };
    labelSpec = buildLabelSpecFromForm();
  } else if (state.specMode === "simple") {
    const sts = clamp(numOr(parseFloat($("simpleGaugeStitches").value), 19.0), 4.0, 80.0);
    const rows = clamp(numOr(parseFloat($("simpleGaugeRows").value), 26.0), 4.0, 120.0);
    const spec = computeSimpleGaugeSpec(sts, state.simpleStyle);
    diameter = spec.diameter_mm;
    comp = spec.compressibility;
    elas = spec.elasticity;
    plump = comp >= 0.65;
    gaugeObj = {
      mode: "absolute",
      stitches_per_10cm: sts,
      rows_per_10cm: rows,
    };
    labelSpec = null;
  } else {
    // "manual"
    diameter = clamp(round2(state.manualDiameterMm), 0.5, 12.0);
    comp = state.physCompOverride;
    elas = state.physElasOverride;
    plump = comp != null ? comp >= 0.65 : state.manualLoadedPlump;
    const effComp = comp != null ? comp : plump ? DEFAULT_PLUMP_COMP : DEFAULT_STANDARD_COMP;

    if (state.manualGaugeMode === "absolute") {
      gaugeObj = {
        mode: "absolute",
        stitches_per_10cm: clamp(numOr(parseFloat($("gaugeStitches").value), 18.0), 4.0, 80.0),
        rows_per_10cm: clamp(numOr(parseFloat($("gaugeRows").value), 24.0), 4.0, 120.0),
      };
    } else if (state.manualGaugeMode === "relative") {
      gaugeObj = {
        mode: "relative",
        loop_length_ratio: Math.max(4.0, numOr(parseFloat($("gaugeLoopRatio").value), AUTO_GAUGE_LAMBDA)),
        aspect_ratio: Math.max(0.25, numOr(parseFloat($("gaugeAspect").value), AUTO_GAUGE_ASPECT)),
      };
    } else {
      // "auto"
      gaugeObj = {
        mode: "relative",
        loop_length_ratio: effComp >= 0.65 ? PLUMP_AUTO_GAUGE_LAMBDA : AUTO_GAUGE_LAMBDA,
        aspect_ratio: AUTO_GAUGE_ASPECT,
      };
    }
    labelSpec = null;
  }

  const slubOn = Boolean($("slubEnabled").checked);
  const slubObj = {
    amplitude: slubOn ? Math.max(0.02, numOr(parseFloat($("slubAmp").value), 0.25)) : 0.0,
    pitch_mm: Math.max(1.0, numOr(parseFloat($("slubPitch").value), 30.0)),
    irregularity: numOr(parseFloat($("slubIrreg").value), 0.3),
    affect_physics: slubOn ? Boolean($("slubAffectPhysics").checked) : false,
  };

  const idVal = $("yarnId").value.trim();

  return {
    schema_version: 1,
    id: idVal || null,
    name: $("yarnName").value.trim() || "マイ毛糸",
    description: $("yarnDescription").value.trim(),
    thickness: {
      diameter_mm: diameter,
      plump,
      compressibility: comp,
      elasticity: elas,
      slub: slubObj,
    },
    gauge: gaugeObj,
    color: colorObj,
    surface: {
      twist: {
        plies: clamp(parseInt($("twistPlies").value, 10) || 4, 1, 12),
        direction: $("twistDirection").value === "Z" ? "Z" : "S",
        pitch_mm: Math.max(0.5, numOr(parseFloat($("twistPitch").value), 7.5)),
        definition: numOr(parseFloat($("twistDef").value), 0.7),
      },
      fuzz: {
        density: numOr(parseFloat($("fuzzDensity").value), 0.12),
        length_mm: numOr(parseFloat($("fuzzLength").value), 0.9),
      },
      luster: {
        roughness: numOr(parseFloat($("lusterRoughness").value), 0.78),
        sheen: numOr(parseFloat($("lusterSheen").value), 0.55),
      },
    },
    label_spec: labelSpec,
  };
}

function detectSimpleStyleMatch(diameter, sts, comp, elas) {
  if (comp == null || elas == null) return null;
  for (const styleKey of ["crisp", "standard", "bulky"]) {
    const spec = computeSimpleGaugeSpec(sts, styleKey);
    if (
      Math.abs(diameter - spec.diameter_mm) <= 0.015 &&
      Math.abs(comp - spec.compressibility) <= 0.015 &&
      Math.abs(elas - spec.elasticity) <= 0.015
    ) {
      return styleKey;
    }
  }
  return null;
}

function populateFormFromRecord(rec) {
  resetTransientEditorState();
  state.selectedRecord = rec;
  const cfg = rec?.config || {};
  const ng = rec?.normalized_gauge || null;
  state.lastNormalizedGauge = ng;

  // Card 1: Basic Info
  $("yarnName").value = cfg.name || "";
  $("yarnId").value = rec?.source === "user" ? rec.id || cfg.id || "" : "";
  $("yarnDescription").value = cfg.description || "";
  updateSaveButtonUI();

  // Card 2: Color
  colorController.populate(cfg.color);

  // Card 3: Thickness, Gauge & Mechanics — Zero-drift mode auto-detection
  const thick = cfg.thickness || {};
  const diameter = round2(
    numOr(
      thick.diameter_mm != null
        ? thick.diameter_mm
        : thick.radius_mm != null
        ? thick.radius_mm * 2
        : 2.6,
      2.6
    )
  );
  const compVal = thick.compressibility != null ? numOr(thick.compressibility, null) : null;
  const elasVal = thick.elasticity != null ? numOr(thick.elasticity, null) : null;

  const g = cfg.gauge || {};
  const isAbs = g.mode === "absolute" || (g.mode == null && g.stitches_per_10cm != null);
  const sts = numOr(g.stitches_per_10cm ?? ng?.stitches_per_10cm, 18.0);
  const rows = numOr(g.rows_per_10cm ?? ng?.rows_per_10cm, 24.0);
  const lam = numOr(g.loop_length_ratio ?? ng?.loop_length_ratio, AUTO_GAUGE_LAMBDA);
  const asp = numOr(g.aspect_ratio ?? ng?.aspect_ratio, AUTO_GAUGE_ASPECT);

  // Pre-seed all 3 mode controls cleanly so manual switching carries values over
  $("labelGaugeStitches").value = String(Number(sts.toFixed(1)));
  $("labelGaugeRows").value = String(Number(rows.toFixed(1)));
  $("simpleGaugeStitches").value = String(Number(sts.toFixed(1)));
  $("simpleGaugeRows").value = String(Number(rows.toFixed(1)));
  $("gaugeStitches").value = String(Number(sts.toFixed(1)));
  $("gaugeRows").value = String(Number(rows.toFixed(1)));
  $("gaugeLoopRatio").value = String(Number(lam.toFixed(2)));
  $("gaugeAspect").value = String(Number(asp.toFixed(2)));
  setManualDiameterUI(diameter);

  state.physCompOverride = compVal;
  state.physElasOverride = elasVal;
  state.manualLoadedPlump = Boolean(thick.plump);
  syncManualMechanicsUI();

  const targetAutoLam = Boolean(thick.plump) ? PLUMP_AUTO_GAUGE_LAMBDA : AUTO_GAUGE_LAMBDA;
  if (isAbs) {
    setManualGaugeModeUI("absolute");
  } else if (
    (Math.abs(lam - targetAutoLam) < 0.06 || Math.abs(lam - AUTO_GAUGE_LAMBDA) < 0.06) &&
    Math.abs(asp - AUTO_GAUGE_ASPECT) < 0.03
  ) {
    setManualGaugeModeUI("auto");
  } else {
    setManualGaugeModeUI("relative");
  }

  // Decide initial exclusive specMode without changing any YAML value
  const lbl = cfg.label_spec || null;
  if (lbl) {
    $("labelWeightG").value = String(numOr(lbl.ball_weight_g, 25));
    $("labelLengthM").value = String(numOr(lbl.ball_length_m, 44));
    $("labelSpinningStyle").value = ["crisp", "standard", "bulky"].includes(lbl.spinning_style)
      ? lbl.spinning_style
      : "standard";
    state.labelFibers =
      Array.isArray(lbl.fibers) && lbl.fibers.length > 0
        ? lbl.fibers.map((f) => ({ fiber: f.fiber || "wool", percent: numOr(f.percent, 100) }))
        : [{ fiber: "wool", percent: 100 }];
    renderLabelFiberList();
    state.labelLoadedFallback = {
      diameter_mm: diameter,
      compressibility: compVal,
      elasticity: elasVal,
    };
    setSpecModeUI("label");
    setLabelOverrideUI(false, diameter);
  } else {
    const matchedSimple = isAbs ? detectSimpleStyleMatch(diameter, sts, compVal, elasVal) : null;
    if (matchedSimple) {
      setSpecModeUI("simple");
      setSimpleStyleUI(matchedSimple);
    } else {
      setSpecModeUI("manual");
    }
  }

  // Card 4: Surface (fuzz / luster / twist / slub)
  const surf = cfg.surface || {};
  const fuzz = surf.fuzz || {};
  const luster = surf.luster || {};
  const twist = surf.twist || {};

  const fDens = numOr(fuzz.density, 0.12);
  const fLen = numOr(fuzz.length_mm, 0.9);
  $("fuzzDensity").value = String(fDens);
  $("fuzzDensityVal").textContent = fDens.toFixed(2);
  $("fuzzLength").value = String(fLen);
  $("fuzzLengthVal").textContent = `${fLen.toFixed(1)} mm`;

  const rough = numOr(luster.roughness, 0.78);
  const sheen = numOr(luster.sheen, 0.55);
  $("lusterRoughness").value = String(rough);
  $("lusterRoughnessVal").textContent = rough.toFixed(2);
  $("lusterSheen").value = String(sheen);
  $("lusterSheenVal").textContent = sheen.toFixed(2);

  $("twistPlies").value = String(numOr(twist.plies, 4));
  $("twistDirection").value = twist.direction === "Z" ? "Z" : "S";
  const tPitch = numOr(twist.pitch_mm, 7.5);
  const tDef = numOr(twist.definition, 0.7);
  $("twistPitch").value = String(tPitch);
  $("twistPitchVal").textContent = `${tPitch.toFixed(1)} mm`;
  $("twistDef").value = String(tDef);
  $("twistDefVal").textContent = tDef.toFixed(2);

  const slub = thick.slub || {};
  const slubAmp = numOr(slub.amplitude, 0.0);
  const slubPitch = numOr(slub.pitch_mm, 30.0);
  const slubIrreg = numOr(slub.irregularity, 0.3);
  $("slubPitch").value = String(slubPitch);
  $("slubPitchVal").textContent = `${Math.round(slubPitch)} mm`;
  $("slubIrreg").value = String(slubIrreg);
  $("slubIrregVal").textContent = slubIrreg.toFixed(2);
  $("slubAffectPhysics").checked = Boolean(slub.affect_physics);
  if (slubAmp > 0) {
    $("slubAmp").value = String(clamp(slubAmp, 0.02, 0.65));
    setSlubEnabledUI(true);
  } else {
    $("slubAmp").value = "0.25";
    setSlubEnabledUI(false);
  }

  updateTightnessHintNow(ng);

  if (lbl) {
    runLabelEstimate({ initialSavedDiameter: diameter });
  } else {
    scheduleLiveUpdate(true);
  }
}

// ---------------------------------------------------------------------------
// Live Debounced Validation + Fast Strand Preview
// ---------------------------------------------------------------------------
function scheduleLiveUpdate(immediate = false) {
  clearTimeout(state.strandTimer);
  const delay = immediate ? 10 : 120;
  state.strandTimer = setTimeout(() => {
    runLiveValidationAndStrand();
  }, delay);
}

async function runLiveValidationAndStrand() {
  const payload = buildYarnPayloadFromForm();
  const patchId = $("patchSelect").value || null;
  const refKey = state.lastSwatchResult ? state.lastSwatchResult.yarn_physics_cache_key : null;

  if (state.strandAbort) {
    state.strandAbort.abort();
  }
  const controller = new AbortController();
  state.strandAbort = controller;

  try {
    const [valData, strandRes] = await Promise.all([
      apiJson("/api/yarns/validate", {
        method: "POST",
        body: JSON.stringify({ yarn: payload, patch_id: patchId, reference_key: refKey }),
        signal: controller.signal,
      }),
      fetch("/api/preview/strand", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ yarn: payload }),
        signal: controller.signal,
      }),
    ]);

    showValidationError(null);
    state.lastValidatedYaml = valData.yaml_text || "";

    // Update human-friendly gauge readout & stitch density tightness hint
    const ng = valData.normalized_gauge;
    if (ng) {
      state.lastNormalizedGauge = ng;
      let prefix = "指定ゲージ";
      if (state.specMode === "label") {
        prefix = "市販ラベル指定";
      } else if (state.specMode === "simple") {
        prefix = "かんたんゲージ";
      } else if (state.manualGaugeMode === "auto") {
        prefix = "太さ自動比例";
      } else if (state.manualGaugeMode === "relative") {
        prefix = "無次元比率 (λ・α)";
      }
      $("gaugeReadout").textContent =
        `${prefix}: 約 ${ng.stitches_per_10cm.toFixed(1)}目 × ${ng.rows_per_10cm.toFixed(1)}段 / 10cm` +
        `（1目 ${ng.stitch_width_mm.toFixed(2)}mm × ${ng.stitch_height_mm.toFixed(2)}mm）`;
      updateTightnessHintNow(ng);
    }

    if (state.specMode === "label" && valData.label_physics) {
      state.lastLabelEstimate = valData.label_physics;
      renderLabelPhysicsBadge(valData.label_physics);
      updateLabelDiameterSummaryUI();
    }

    // Update cache compatibility badge
    const cache = valData.cache;
    const badge = $("cacheStatusBadge");
    if (cache?.can_reuse_physics) {
      badge.className = "pill pill-hit";
      badge.textContent = "⚡ 物理キャッシュ再利用可（着せ替え高速）";
    } else {
      badge.className = "pill pill-miss";
      badge.textContent = "🧮 初回のみ物理計算が必要";
    }
    badge.title = cache?.reason || "";
    $("physicsKeyDisplay").textContent = (valData.physics_cache_key || "—").slice(0, 12);

    // Update strand preview image safely (only unhide once blob is ready)
    if (strandRes.ok) {
      const renderMs = strandRes.headers.get("X-Render-Ms");
      if (renderMs) {
        $("strandLatencyBadge").textContent = `${renderMs} ms`;
        $("strandLatencyBadge").hidden = false;
      }
      const blob = await strandRes.blob();
      const nextUrl = URL.createObjectURL(blob);
      const img = $("strandPreviewImg");
      img.onload = () => {
        $("strandPlaceholder").hidden = true;
        img.hidden = false;
      };
      img.src = nextUrl;
      if (state.strandBlobUrl) {
        URL.revokeObjectURL(state.strandBlobUrl);
      }
      state.strandBlobUrl = nextUrl;
    }
  } catch (err) {
    if (err.name === "AbortError") return;
    showValidationError(err.message);
  }
}

// ---------------------------------------------------------------------------
// Yarn Library CRUD
// ---------------------------------------------------------------------------
async function loadYarnLibrary(selectId = null) {
  const data = await apiJson("/api/yarns");
  state.yarns = data.yarns || [];
  const select = $("yarnSelect");
  select.innerHTML = "";

  const userYarns = state.yarns.filter((y) => y.source === "user");
  const presetYarns = state.yarns
    .filter((y) => y.source === "preset")
    .sort((a, b) => {
      const ra = Number(
        a.config?.thickness?.radius_mm ?? (a.config?.thickness?.diameter_mm ?? 0) * 0.5,
      );
      const rb = Number(
        b.config?.thickness?.radius_mm ?? (b.config?.thickness?.diameter_mm ?? 0) * 0.5,
      );
      return rb - ra || String(a.id).localeCompare(String(b.id));
    });

  if (userYarns.length > 0) {
    const grp = document.createElement("optgroup");
    grp.label = "★ マイ糸（保存済み）";
    for (const y of userYarns) {
      const opt = document.createElement("option");
      opt.value = `user:${y.id}`;
      opt.textContent = `${y.config.name}`;
      grp.appendChild(opt);
    }
    select.appendChild(grp);
  }

  const pGrp = document.createElement("optgroup");
  pGrp.label = "📦 プリセット糸";
  for (const y of presetYarns) {
    const opt = document.createElement("option");
    opt.value = `preset:${y.id}`;
    opt.textContent = `${y.config.name}`;
    pGrp.appendChild(opt);
  }
  select.appendChild(pGrp);

  let target = null;
  if (selectId) {
    target = state.yarns.find((y) => `${y.source}:${y.id}` === selectId || y.id === selectId);
  }
  if (!target) {
    target =
      state.yarns.find((y) => y.id === "undyed_heather_bulky") ||
      state.yarns.find((y) => y.id === "wool_solid_aran") ||
      state.yarns[0] ||
      null;
  }
  if (target) {
    select.value = `${target.source}:${target.id}`;
    populateFormFromRecord(target);
  }
  if (chartEditor) {
    chartEditor.refreshYarns();
  }
}

async function handleSaveYarn() {
  const payload = buildYarnPayloadFromForm();
  const isEditingPreset = state.selectedRecord?.source === "preset";
  const explicitId = $("yarnId").value.trim();

  let saveId = explicitId || null;
  if (isEditingPreset && !state.idManuallyEdited) {
    saveId = null;
    payload.id = state.selectedRecord.id;
    if (payload.name === state.selectedRecord.config?.name) {
      payload.name = `${payload.name}（カスタム）`;
      $("yarnName").value = payload.name;
    }
  }

  try {
    const saved = await apiJson("/api/yarns", {
      method: "POST",
      body: JSON.stringify({ yarn: payload, yarn_id: saveId, overwrite: true }),
    });
    showValidationError(null);
    showToast(`マイ糸「${saved.config?.name || saved.id}」を保存しました`);
    await loadYarnLibrary(`user:${saved.id}`);
  } catch (err) {
    showValidationError(err.message);
    showToast("保存に失敗しました（上のエラー内容を確認してください）", true);
  }
}

async function handleDeleteYarn() {
  if (!state.selectedRecord || state.selectedRecord.source !== "user") return;
  const id = state.selectedRecord.id;
  const displayName = state.selectedRecord.config?.name || id;
  if (!window.confirm(`マイ糸「${displayName}」を削除してもよろしいですか？`)) return;
  try {
    await apiJson(`/api/yarns/${encodeURIComponent(id)}`, { method: "DELETE" });
    showToast(`マイ糸「${displayName}」を削除しました`);
    await loadYarnLibrary();
  } catch (err) {
    showToast(err.message, true);
  }
}

function handleDuplicateYarn() {
  const baseName = $("yarnName").value.trim() || "マイ毛糸";
  $("yarnName").value = baseName.endsWith("（コピー）") ? baseName : `${baseName}（コピー）`;
  $("yarnId").value = "";
  state.selectedRecord = null;
  state.idManuallyEdited = false;
  updateSaveButtonUI();
  showToast("コピーを作成しました。調整後に「マイ糸として保存」を押してください。");
  scheduleLiveUpdate(true);
}

// ---------------------------------------------------------------------------
// Patches & 3D Swatch Preview (with SSE Log Streaming)
// ---------------------------------------------------------------------------
async function loadPatches() {
  const data = await apiJson("/api/patches");
  state.patches = data.patches || [];

  const select = $("patchSelect");
  const prevVal = select.value;
  select.innerHTML = "";

  const userPatches = state.patches.filter((p) => p.source === "user");
  const presetPatches = state.patches.filter((p) => p.source !== "user");

  if (userPatches.length > 0) {
    const grp = document.createElement("optgroup");
    grp.label = "★ マイ編み図（保存済み）";
    for (const p of userPatches) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = `${p.name} (${p.num_cols}目×${p.num_rows}段${p.has_cables ? "・なわ編み" : ""})`;
      grp.appendChild(opt);
    }
    select.appendChild(grp);
  }

  const pGrp = document.createElement("optgroup");
  pGrp.label = "📦 サンプル編み図";
  for (const p of presetPatches) {
    const opt = document.createElement("option");
    opt.value = p.id;
    const label = p.name || p.id;
    const hasDims = label.includes("目") && label.includes("段");
    opt.textContent = hasDims
      ? label
      : `${label} (${p.num_cols}目×${p.num_rows}段${p.has_cables ? "・なわ編み" : ""})`;
    pGrp.appendChild(opt);
  }
  select.appendChild(pGrp);

  if (prevVal && state.patches.some((p) => p.id === prevVal)) {
    select.value = prevVal;
  } else {
    const preferred =
      state.patches.find((p) => p.id === "aran_twin_cables_14x10") ||
      state.patches.find((p) => p.id === "aran_diamond_15x12") ||
      state.patches[0];
    if (preferred) {
      select.value = preferred.id;
    }
  }
}

function openLightbox(src, caption = "レンダリング拡大表示") {
  if (!src) return;
  $("lightboxImg").src = src;
  $("lightboxCaption").textContent = caption;
  const dlg = $("imageLightboxModal");
  if (!dlg.open) dlg.showModal();
}

function updateYarnViewerLabels(result) {
  const isCirc = Boolean(result && result.knitting_mode === "circular");
  const hasTop = Boolean(result && result.top_url);
  $("yarnTabFront").textContent = isCirc ? "正面" : "表";
  $("yarnTabAngled").textContent = "斜め";
  $("yarnTabBack").textContent = isCirc ? "背面" : "裏";
  $("yarnTabTop").hidden = !(isCirc || hasTop);
  $("swatchFrontCap").textContent = isCirc ? "正面（手前側）" : "表（編み図比較）";
  $("swatchAngledCap").textContent = isCirc ? "斜め俯瞰（立体形状）" : "斜め（立体凹凸）";
  $("swatchBackCap").textContent = isCirc ? "背面（180°反対側・段切替）" : "裏（裏面）";
  $("swatchTopCap").textContent = "真上（頭頂・上口）";
}

function setActiveSwatchView(view) {
  const res = state.lastSwatchResult;
  const hasFront = Boolean(res && res.front_url);
  const hasAngled = Boolean(res && res.angled_url);
  const hasBack = Boolean(res && res.back_url);
  const hasTop = Boolean(res && res.top_url);
  const hasGlb = Boolean(res && res.glb_url);

  let effView = view;
  if (effView === "top" && !hasTop && res) {
    effView = "split";
  }
  state.activeView = effView;
  document.querySelectorAll("#yarnViewerTabs .vtab").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.view === effView);
  });

  const isSplit = effView === "split";
  const showFront = hasFront && (isSplit || effView === "front");
  const showAngled = hasAngled && (isSplit || effView === "angled");
  const showBack = hasBack && (isSplit || effView === "back");
  const showTop = hasTop && (isSplit || effView === "top");
  const showGlb = hasGlb && effView === "glb";
  const visibleCount = [showFront, showAngled, showBack, showTop].filter(Boolean).length;
  const showMedia = visibleCount > 0;

  const mediaGrid = $("swatchMediaGrid");
  mediaGrid.hidden = !showMedia;
  mediaGrid.classList.toggle("is-split", isSplit && visibleCount === 2);
  mediaGrid.classList.toggle("is-split-3", isSplit && visibleCount === 3);
  mediaGrid.classList.toggle("is-split-4", isSplit && visibleCount >= 4);

  $("swatchFrontFigure").hidden = !showFront;
  $("swatchFrontImg").hidden = !showFront;
  $("swatchAngledFigure").hidden = !showAngled;
  $("swatchAngledImg").hidden = !showAngled;
  $("swatchBackFigure").hidden = !showBack;
  $("swatchBackImg").hidden = !showBack;
  $("swatchTopFigure").hidden = !showTop;
  $("swatchTopImg").hidden = !showTop;
  const mv = $("swatchModelViewer");
  const isCircGlb = Boolean(res && res.knitting_mode === "circular");
  mv.setAttribute("shadow-intensity", isCircGlb ? "0.75" : "0");
  mv.hidden = !showGlb;
  if (showGlb) {
    mv.cameraOrbit = "0deg 90deg auto";
    mv.fieldOfView = "22deg";
    if (typeof mv.jumpCameraToGoal === "function") mv.jumpCameraToGoal();
  }
  $("swatchPlaceholder").hidden = showMedia || showGlb;
}

function withCacheBuster(url, token) {
  if (!url) return "";
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}t=${encodeURIComponent(String(token))}`;
}

function renderSwatchResult(result) {
  state.lastSwatchResult = result;
  const ts = Date.now();
  if (result.front_url) $("swatchFrontImg").src = withCacheBuster(result.front_url, ts);
  else $("swatchFrontImg").removeAttribute("src");
  if (result.angled_url) $("swatchAngledImg").src = withCacheBuster(result.angled_url, ts);
  else $("swatchAngledImg").removeAttribute("src");
  if (result.back_url) $("swatchBackImg").src = withCacheBuster(result.back_url, ts);
  else $("swatchBackImg").removeAttribute("src");
  if (result.top_url) $("swatchTopImg").src = withCacheBuster(result.top_url, ts);
  else $("swatchTopImg").removeAttribute("src");
  const mv = $("swatchModelViewer");
  const isCirc = Boolean(result && result.knitting_mode === "circular");
  mv.setAttribute("shadow-intensity", isCirc ? "0.75" : "0");
  if (result.glb_url) {
    mv.cameraOrbit = "0deg 90deg auto";
    mv.fieldOfView = "22deg";
    mv.setAttribute("src", withCacheBuster(result.glb_url, ts));
    if (typeof mv.jumpCameraToGoal === "function") mv.jumpCameraToGoal();
  } else {
    mv.removeAttribute("src");
  }

  updateYarnViewerLabels(result);
  setActiveSwatchView(state.activeView);

  const banner = $("gradientPreviewBanner");
  if (result.gradient_plan && result.gradient_plan.summary_label) {
    banner.hidden = false;
    banner.classList.toggle("is-clipped", Boolean(result.gradient_plan.clipped_to_max));
    banner.textContent = `🧶 ${result.gradient_plan.summary_label}`;
  } else {
    banner.hidden = true;
    banner.textContent = "";
    banner.classList.remove("is-clipped");
  }

  const m = result.metrics || {};
  const cacheTag = result.reused_physics_cache ? "⚡ CACHE HIT" : "🧮 NEW RELAX";
  const drawIn =
    typeof m.core_draw_in_ratio === "number" ? `${(m.core_draw_in_ratio * 100).toFixed(1)}%` : "—";
  const minDist = typeof m.final_min_dist_r === "number" ? `${m.final_min_dist_r.toFixed(2)}r` : "—";
  const yarnLenTag =
    typeof result.estimated_yarn_length_m === "number" && result.estimated_yarn_length_m > 0
      ? `<span>消費糸長: 約 ${result.estimated_yarn_length_m.toFixed(2)}m</span>`
      : "";

  const tel = $("swatchTelemetry");
  tel.hidden = false;
  tel.innerHTML = `
    <span>${cacheTag}</span>
    ${yarnLenTag}
    <span>合計: ${result.total_seconds.toFixed(2)}s</span>
    <span>物理緩和: ${result.relax_seconds.toFixed(2)}s</span>
    <span>Blender (${result.cycles_backend || "CYCLES"}): ${result.render_seconds.toFixed(2)}s</span>
    <span>横縮み: ${drawIn}</span>
    <span>最小クリアランス: ${minDist}</span>
  `;

  scheduleLiveUpdate(true);
}

function setRenderButtonsDisabled(disabled) {
  $("btnRenderSwatch").disabled = disabled;
  $("btnRenderGradientCycle").disabled = disabled;
}

function streamSwatchJobEvents(jobId) {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/events`);
  state.activeEventSource = es;

  es.addEventListener("log", (ev) => {
    const logEv = JSON.parse(ev.data);
    appendLog(logEv);
    if (typeof logEv.progress === "number") {
      const pct = Math.max(2, Math.min(100, Math.round(logEv.progress * 100)));
      $("swatchProgressBar").style.width = `${pct}%`;
      $("swatchProgressPct").textContent = `${pct}%`;
    }
    $("swatchProgressLabel").textContent = `[${String(logEv.stage).toUpperCase()}] ${logEv.message}`;
  });

  es.addEventListener("done", (ev) => {
    const snap = JSON.parse(ev.data);
    es.close();
    state.activeEventSource = null;
    setRenderButtonsDisabled(false);
    $("swatchProgressBar").style.width = "100%";
    $("swatchProgressPct").textContent = "100%";
    $("swatchProgressLabel").textContent = "プレビュー生成完了";
    $("logStatusPill").textContent = "完了";
    $("logStatusPill").className = "pill pill-hit";
    if (snap.result) {
      renderSwatchResult(snap.result);
    }
  });

  es.addEventListener("error", (ev) => {
    let msg = "ジョブ実行中にエラーが発生しました";
    if (ev.data) {
      try {
        const snap = JSON.parse(ev.data);
        msg = snap.error || msg;
      } catch {
        // ignore
      }
    }
    es.close();
    state.activeEventSource = null;
    setRenderButtonsDisabled(false);
    $("swatchProgressLabel").textContent = `エラー: ${msg}`;
    $("logStatusPill").textContent = "エラー";
    $("logStatusPill").className = "pill pill-miss";
    appendLog({ stage: "job", level: "ERROR", message: msg });
  });
}

async function handleStartSwatchRender() {
  const patchId = $("patchSelect").value;
  if (!patchId) return;

  const yarnPayload = buildYarnPayloadFromForm();
  const q = QUALITY_PRESETS[$("qualitySelect").value] || QUALITY_PRESETS.standard;

  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }

  setRenderButtonsDisabled(true);
  $("swatchProgressWrap").hidden = false;
  $("swatchProgressBar").style.width = "2%";
  $("swatchProgressPct").textContent = "2%";
  $("swatchProgressLabel").textContent = "ジョブを送信中...";
  $("logStatusPill").textContent = "実行中";
  $("logStatusPill").className = "pill pill-accent";

  try {
    const started = await apiJson("/api/preview/swatch", {
      method: "POST",
      body: JSON.stringify({
        patch_id: patchId,
        yarn: yarnPayload,
        samples: q.samples,
        width: q.width,
        iterations: q.iterations,
        render_angled: true,
        export_glb: true,
      }),
    });
    streamSwatchJobEvents(started.job_id);
  } catch (err) {
    setRenderButtonsDisabled(false);
    $("swatchProgressWrap").hidden = true;
    $("logStatusPill").textContent = "エラー";
    showValidationError(err.message);
    appendLog({ stage: "job", level: "ERROR", message: err.message });
  }
}

async function handleStartGradientCycleRender() {
  const yarnPayload = buildYarnPayloadFromForm();
  if (yarnPayload.color?.pattern !== "gradient") {
    showToast("カラー表現で「段染め・グラデ」を選択してください", true);
    return;
  }
  const scaleMode = $("gradientPreviewScale").value || "auto";
  const q = QUALITY_PRESETS[$("qualitySelect").value] || QUALITY_PRESETS.standard;

  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }

  setRenderButtonsDisabled(true);
  $("swatchProgressWrap").hidden = false;
  $("swatchProgressBar").style.width = "2%";
  $("swatchProgressPct").textContent = "2%";
  $("swatchProgressLabel").textContent = "1サイクル・メリヤスプレビューを計画中...";
  $("logStatusPill").textContent = "実行中";
  $("logStatusPill").className = "pill pill-accent";

  try {
    const started = await apiJson("/api/preview/gradient-cycle", {
      method: "POST",
      body: JSON.stringify({
        yarn: yarnPayload,
        scale_mode: scaleMode,
        samples: q.samples,
        width: q.width,
        iterations: q.iterations,
        render_angled: true,
        export_glb: true,
      }),
    });
    if (started.plan && started.plan.summary_label) {
      const banner = $("gradientPreviewBanner");
      banner.hidden = false;
      banner.classList.toggle("is-clipped", Boolean(started.plan.clipped_to_max));
      banner.textContent = `🧶 ${started.plan.summary_label}`;
      $("swatchProgressLabel").textContent = started.plan.summary_label;
    }
    streamSwatchJobEvents(started.job_id);
  } catch (err) {
    setRenderButtonsDisabled(false);
    $("swatchProgressWrap").hidden = true;
    $("logStatusPill").textContent = "エラー";
    showValidationError(err.message);
    appendLog({ stage: "job", level: "ERROR", message: err.message });
  }
}

// ---------------------------------------------------------------------------
// Hardware Health & Workspace Tabs
// ---------------------------------------------------------------------------
async function loadHealth() {
  try {
    const h = await apiJson("/api/health");
    const el = $("hwStatus");
    const parts = [];
    parts.push(h.cuda_available ? `GPU: ${h.gpu_name}` : "CPUモード");
    parts.push(h.blender_available ? "Blender Ready" : "Blender未検出");
    $("hwStatusText").textContent = parts.join(" · ");
    el.classList.toggle("is-ready", Boolean(h.blender_available));
  } catch {
    $("hwStatusText").textContent = "サーバー未接続";
  }
}

function switchWorkspaceTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  $("panelYarn").classList.toggle("is-active", tabName === "yarn");
  $("panelChart").classList.toggle("is-active", tabName === "chart");
}

// ---------------------------------------------------------------------------
// Event Wiring & Bootstrap
// ---------------------------------------------------------------------------
function bindEvents() {
  // Top workspace tabs
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchWorkspaceTab(btn.dataset.tab));
  });

  // Yarn selector & library actions
  $("yarnSelect").addEventListener("change", () => {
    const val = $("yarnSelect").value;
    const rec = state.yarns.find((y) => `${y.source}:${y.id}` === val);
    if (rec) populateFormFromRecord(rec);
  });
  $("btnSave").addEventListener("click", handleSaveYarn);
  $("btnDelete").addEventListener("click", handleDeleteYarn);
  $("btnDuplicate").addEventListener("click", handleDuplicateYarn);

  // Card 1: Basic Info
  $("yarnId").addEventListener("input", () => {
    state.idManuallyEdited = $("yarnId").value.trim().length > 0;
    scheduleLiveUpdate();
  });
  ["yarnName", "yarnDescription"].forEach((id) => {
    $(id).addEventListener("input", () => scheduleLiveUpdate());
    $(id).addEventListener("change", () => scheduleLiveUpdate());
  });

  // YAML modal
  $("btnYamlModal").addEventListener("click", () => {
    $("yamlCode").textContent = state.lastValidatedYaml || "# YAMLを生成中...";
    $("yamlModal").showModal();
  });
  $("btnCloseYaml").addEventListener("click", () => $("yamlModal").close());
  $("btnCopyYaml").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(state.lastValidatedYaml);
      showToast("YAMLをクリップボードにコピーしました");
    } catch {
      showToast("コピーに失敗しました", true);
    }
  });
  $("btnDownloadYaml").addEventListener("click", () => {
    const blob = new Blob([state.lastValidatedYaml], { type: "text/yaml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${$("yarnId").value.trim() || state.selectedRecord?.id || "keito_yarn"}.yaml`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // Card 2: Color module events
  colorController.bindEvents();

  // Card 3: 3-Mode Exclusive Selector
  document.querySelectorAll("#specModeSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSpecMode(btn.dataset.specMode));
  });

  // Card 3 — Mode A (Label) events: BOTH stitches & rows trigger re-estimate!
  [
    "labelGaugeStitches",
    "labelGaugeRows",
    "labelWeightG",
    "labelLengthM",
    "labelSpinningStyle",
  ].forEach((id) => {
    $(id).addEventListener("input", () => scheduleLabelEstimate());
    $(id).addEventListener("change", () => scheduleLabelEstimate());
  });
  $("btnAddLabelFiber").addEventListener("click", () => {
    if (state.labelFibers.length < 4) {
      const used = new Set(state.labelFibers.map((f) => f.fiber));
      const nextFiber = (FIBER_OPTIONS.find((o) => !used.has(o.value)) || FIBER_OPTIONS[0]).value;
      state.labelFibers.push({ fiber: nextFiber, percent: 20 });
      renderLabelFiberList();
      scheduleLabelEstimate();
    }
  });
  document.querySelectorAll(".chip-btn[data-blend-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = BLEND_PRESETS[btn.dataset.blendPreset];
      if (!preset) return;
      $("labelSpinningStyle").value = preset.style;
      state.labelFibers = preset.fibers.map((f) => ({ ...f }));
      renderLabelFiberList();
      scheduleLabelEstimate({ immediate: true });
    });
  });
  $("labelOverrideDiameter").addEventListener("change", () => {
    const checked = $("labelOverrideDiameter").checked;
    const baseD =
      state.lastLabelEstimate?.recommended_diameter_mm ?? state.labelManualDiameterMm;
    setLabelOverrideUI(checked, checked ? state.labelManualDiameterMm : baseD);
    scheduleLabelEstimate({ immediate: true });
  });
  $("labelDiameterSlider").addEventListener("input", () => {
    const v = clamp(round2(parseFloat($("labelDiameterSlider").value)), 0.5, 12.0);
    state.labelManualDiameterMm = v;
    $("labelDiameterInput").value = v.toFixed(2);
    updateLabelDiameterSummaryUI();
    scheduleLabelEstimate();
  });
  $("labelDiameterInput").addEventListener("input", () => {
    const parsed = parseFloat($("labelDiameterInput").value);
    if (!Number.isFinite(parsed) || parsed < 0.5 || parsed > 12.0) return;
    const v = round2(parsed);
    state.labelManualDiameterMm = v;
    $("labelDiameterSlider").value = String(clamp(v, 0.8, 6.0));
    updateLabelDiameterSummaryUI();
    scheduleLabelEstimate();
  });
  $("btnLabelResetDiameter").addEventListener("click", () => {
    const rec = state.lastLabelEstimate?.recommended_diameter_mm ?? state.labelManualDiameterMm;
    setLabelOverrideUI(false, rec);
    showToast(`有効太さをラベル推奨値（${rec.toFixed(2)}mm）に戻しました`);
    scheduleLabelEstimate({ immediate: true });
  });
  $("btnApplyLabelSurface").addEventListener("click", handleApplyLabelSurfaceToCard4);

  // Card 3 — Mode B (Simple Gauge) events
  document.querySelectorAll(".chip-btn[data-weight-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = JAPANESE_WEIGHT_PRESETS[btn.dataset.weightPreset];
      if (!preset) return;
      $("simpleGaugeStitches").value = String(preset.stitches);
      $("simpleGaugeRows").value = String(preset.rows);
      updateSimpleSummaryUI();
      updateTightnessHintNow();
      const spec = computeSimpleGaugeSpec(preset.stitches, state.simpleStyle);
      showToast(
        `${preset.label}（${SIMPLE_STYLE_SPECS[state.simpleStyle].label}）: ${preset.stitches}目×${preset.rows}段 → 有効太さ ${spec.diameter_mm.toFixed(2)}mm`
      );
      scheduleLiveUpdate(true);
    });
  });
  ["simpleGaugeStitches", "simpleGaugeRows"].forEach((id) => {
    $(id).addEventListener("input", () => {
      updateSimpleSummaryUI();
      updateTightnessHintNow();
      scheduleLiveUpdate();
    });
    $(id).addEventListener("change", () => {
      updateSimpleSummaryUI();
      updateTightnessHintNow();
      scheduleLiveUpdate();
    });
  });
  document.querySelectorAll("#simpleStyleSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setSimpleStyleUI(btn.dataset.simpleStyle);
      updateTightnessHintNow();
      scheduleLiveUpdate(true);
    });
  });

  // Card 3 — Mode C (Manual Custom) events
  $("diameterSlider").addEventListener("input", () => {
    const v = clamp(round2(parseFloat($("diameterSlider").value)), 0.5, 12.0);
    state.manualDiameterMm = v;
    $("manualDiameterInput").value = v.toFixed(2);
    $("weightHint").textContent = weightHintForDiameter(v);
    updateTightnessHintNow();
    scheduleLiveUpdate();
  });
  $("manualDiameterInput").addEventListener("input", () => {
    const parsed = parseFloat($("manualDiameterInput").value);
    if (!Number.isFinite(parsed) || parsed < 0.5 || parsed > 12.0) return;
    const v = round2(parsed);
    state.manualDiameterMm = v;
    $("diameterSlider").value = String(clamp(v, 0.8, 6.0));
    $("weightHint").textContent = weightHintForDiameter(v);
    updateTightnessHintNow();
    scheduleLiveUpdate();
  });
  document.querySelectorAll("#manualGaugeModeSeg .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      setManualGaugeModeUI(btn.dataset.gmode);
      updateTightnessHintNow();
      scheduleLiveUpdate(true);
    });
  });
  ["gaugeStitches", "gaugeRows", "gaugeLoopRatio", "gaugeAspect"].forEach((id) => {
    $(id).addEventListener("input", () => {
      updateTightnessHintNow();
      scheduleLiveUpdate();
    });
    $(id).addEventListener("change", () => {
      updateTightnessHintNow();
      scheduleLiveUpdate();
    });
  });
  $("btnFitDiameterToGauge").addEventListener("click", () => {
    const sts = clamp(numOr(parseFloat($("gaugeStitches").value), 18.0), 4.0, 80.0);
    const rec = recommendedStandardDiameterForStitches(sts);
    setManualDiameterUI(rec);
    updateTightnessHintNow();
    showToast(`${sts}目/10cm に合わせて標準有効太さ ${rec.toFixed(2)}mm をセットしました`);
    scheduleLiveUpdate(true);
  });
  $("physCompressibility").addEventListener("input", () => {
    state.physCompOverride = round2(parseFloat($("physCompressibility").value));
    state.manualLoadedPlump = state.physCompOverride >= 0.65;
    syncManualMechanicsUI();
    updateTightnessHintNow();
    scheduleLiveUpdate();
  });
  $("physElasticity").addEventListener("input", () => {
    state.physElasOverride = round2(parseFloat($("physElasticity").value));
    syncManualMechanicsUI();
    scheduleLiveUpdate();
  });
  $("btnResetPhysMechanics").addEventListener("click", () => {
    state.physCompOverride = null;
    state.physElasOverride = null;
    state.manualLoadedPlump = false;
    syncManualMechanicsUI();
    updateTightnessHintNow();
    scheduleLiveUpdate(true);
  });

  // Card 4: Surface, Twist & Slub
  document.querySelectorAll(".chip-btn[data-fuzz-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = FUZZ_PRESETS[btn.dataset.fuzzPreset];
      if (!preset) return;
      $("fuzzDensity").value = String(preset.density);
      $("fuzzDensityVal").textContent = preset.density.toFixed(2);
      $("fuzzLength").value = String(preset.length_mm);
      $("fuzzLengthVal").textContent = `${preset.length_mm.toFixed(1)} mm`;
      scheduleLiveUpdate();
    });
  });

  const bindSlider = (inputId, outId, fmt) => {
    $(inputId).addEventListener("input", () => {
      $(outId).textContent = fmt(parseFloat($(inputId).value));
      scheduleLiveUpdate();
    });
  };
  bindSlider("fuzzDensity", "fuzzDensityVal", (v) => v.toFixed(2));
  bindSlider("fuzzLength", "fuzzLengthVal", (v) => `${v.toFixed(1)} mm`);
  bindSlider("lusterRoughness", "lusterRoughnessVal", (v) => v.toFixed(2));
  bindSlider("lusterSheen", "lusterSheenVal", (v) => v.toFixed(2));
  bindSlider("twistPitch", "twistPitchVal", (v) => `${v.toFixed(1)} mm`);
  bindSlider("twistDef", "twistDefVal", (v) => v.toFixed(2));
  bindSlider("slubAmp", "slubAmpVal", (v) => v.toFixed(2));
  bindSlider("slubPitch", "slubPitchVal", (v) => `${Math.round(v)} mm`);
  bindSlider("slubIrreg", "slubIrregVal", (v) => v.toFixed(2));

  ["twistPlies", "twistDirection"].forEach((id) => {
    $(id).addEventListener("input", () => scheduleLiveUpdate());
    $(id).addEventListener("change", () => scheduleLiveUpdate());
  });

  $("slubEnabled").addEventListener("change", () => {
    setSlubEnabledUI($("slubEnabled").checked);
    scheduleLiveUpdate(true);
  });
  $("slubAffectPhysics").addEventListener("change", () => {
    updateSurfaceVisualBadge();
    scheduleLiveUpdate(true);
  });

  // Patch selection updates cache compatibility badge
  $("patchSelect").addEventListener("change", () => scheduleLiveUpdate(true));

  // Swatch preview button, 1-cycle gradient preview button, view tabs & lightbox zoom
  $("btnRenderSwatch").addEventListener("click", handleStartSwatchRender);
  $("btnRenderGradientCycle").addEventListener("click", handleStartGradientCycleRender);
  document.querySelectorAll("#yarnViewerTabs .vtab").forEach((btn) => {
    btn.addEventListener("click", () => setActiveSwatchView(btn.dataset.view));
  });
  $("swatchFrontImg").addEventListener("click", () => {
    if ($("swatchFrontImg").src) {
      openLightbox($("swatchFrontImg").src, `3D編み地プレビュー — ${$("swatchFrontCap").textContent}`);
    }
  });
  $("swatchAngledImg").addEventListener("click", () => {
    if ($("swatchAngledImg").src) {
      openLightbox($("swatchAngledImg").src, `3D編み地プレビュー — ${$("swatchAngledCap").textContent}`);
    }
  });
  $("swatchBackImg").addEventListener("click", () => {
    if ($("swatchBackImg").src) {
      openLightbox($("swatchBackImg").src, `3D編み地プレビュー — ${$("swatchBackCap").textContent}`);
    }
  });
  $("swatchTopImg").addEventListener("click", () => {
    if ($("swatchTopImg").src) {
      openLightbox($("swatchTopImg").src, `3D編み地プレビュー — ${$("swatchTopCap").textContent}`);
    }
  });
  $("btnCloseLightbox").addEventListener("click", () => $("imageLightboxModal").close());
  $("imageLightboxModal").addEventListener("click", (ev) => {
    if (ev.target === $("imageLightboxModal")) $("imageLightboxModal").close();
  });

  // Clear logs
  $("btnClearLogs").addEventListener("click", () => {
    $("logConsole").innerHTML = "";
  });
}

async function init() {
  bindEvents();
  chartEditor = createChartEditor({
    apiJson,
    escapeHtml,
    getYarns: () => state.yarns,
    openLightbox,
    onPatchesMutated: async () => {
      await loadPatches();
    },
  });
  await Promise.all([loadHealth(), loadPatches()]);
  await loadYarnLibrary();
  await chartEditor.init();
}

init().catch((err) => {
  showValidationError(`初期化エラー: ${err.message}`);
});
