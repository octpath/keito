/**
 * Perceptual Oklab color space & yarn color evaluation (solid / melange / tweed / gradient).
 * 1:1 port of `keito.render.textures` and `keito/web/static/app.js`.
 */

import type { ColorConfig, GradientColorConfig, GradientStop } from "./yarn.ts";

export type RGB3 = [number, number, number];

export function posMod(a: number, m: number): number {
  return ((a % m) + m) % m;
}

export function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function normalizeHex(val: string, fallback = "#888888"): string {
  const trimmed = String(val ?? "").trim();
  if (/^#[0-9a-fA-F]{6}$/.test(trimmed)) return trimmed.toUpperCase();
  if (/^[0-9a-fA-F]{6}$/.test(trimmed)) return `#${trimmed.toUpperCase()}`;
  return fallback.toUpperCase();
}

export function hexToRgb01(hex: string): RGB3 {
  const clean = normalizeHex(hex, "#CCCCCC").slice(1);
  return [
    parseInt(clean.slice(0, 2), 16) / 255.0,
    parseInt(clean.slice(2, 4), 16) / 255.0,
    parseInt(clean.slice(4, 6), 16) / 255.0,
  ];
}

export function srgbToLinearScalar(c: number): number {
  const v = clamp(c, 0.0, 1.0);
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

export function linearToSrgbScalar(c: number): number {
  const v = clamp(c, 0.0, 1.0);
  return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1.0 / 2.4) - 0.055;
}

export function linearRgbToOklab(r: number, g: number, b: number): RGB3 {
  const l = Math.cbrt(Math.max(0.0, 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b));
  const m = Math.cbrt(Math.max(0.0, 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b));
  const s = Math.cbrt(Math.max(0.0, 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b));
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

export function oklabToLinearRgb(L: number, a: number, b: number): RGB3 {
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.291485548 * b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    clamp(+4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, 0.0, 1.0),
    clamp(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, 0.0, 1.0),
    clamp(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s, 0.0, 1.0),
  ];
}

export function hexToOklab(hex: string): RGB3 {
  const [sr, sg, sb] = hexToRgb01(hex);
  return linearRgbToOklab(
    srgbToLinearScalar(sr),
    srgbToLinearScalar(sg),
    srgbToLinearScalar(sb),
  );
}

export function oklabToSrgb01(L: number, a: number, b: number): RGB3 {
  const [rl, gl, bl] = oklabToLinearRgb(L, a, b);
  return [linearToSrgbScalar(rl), linearToSrgbScalar(gl), linearToSrgbScalar(bl)];
}

export function oklabToSrgb255(L: number, a: number, b: number): RGB3 {
  const [r, g, bl] = oklabToSrgb01(L, a, b);
  return [Math.round(r * 255), Math.round(g * 255), Math.round(bl * 255)];
}

export function getEffectiveGradientStops(cfg: GradientColorConfig): readonly GradientStop[] {
  if (cfg.repeat_mode === "ping_pong" && cfg.stops.length >= 3) {
    return [...cfg.stops, ...cfg.stops.slice(1, -1).reverse()];
  }
  return cfg.stops;
}

export function getEffectiveCycleLengthM(cfg: GradientColorConfig): number {
  return getEffectiveGradientStops(cfg).reduce((acc, s) => acc + s.length_m, 0);
}

/**
 * Evaluate perceptual Oklab-blended linear RGB (length = 3 * N) along yarn arc length (mm).
 * Matches `keito.render.textures.evaluate_gradient_linear_rgb` 1:1.
 */
export function evaluateGradientLinearRgb(
  arcLengthsMm: ArrayLike<number>,
  colorCfg: GradientColorConfig,
  options: { jitterPhase?: ArrayLike<number>; jitterFraction?: number } = {},
): Float32Array {
  const effStops = getEffectiveGradientStops(colorCfg);
  const m = effStops.length;
  const lengthsMm = new Float64Array(m);
  const ends = new Float64Array(m);
  let totalMm = 0;
  for (let i = 0; i < m; i++) {
    lengthsMm[i] = effStops[i].length_m * 1000.0;
    totalMm += lengthsMm[i];
    ends[i] = totalMm;
  }
  const stopLabs: RGB3[] = effStops.map((s) => hexToOklab(s.color));

  const n = arcLengthsMm.length;
  const out = new Float32Array(n * 3);
  const periodic = colorCfg.repeat_mode === "cycle" || colorCfg.repeat_mode === "ping_pong";
  const tau = colorCfg.transition;
  const offsetMm = colorCfg.start_offset * totalMm;
  const jitter = options.jitterPhase;
  const jitterFrac = options.jitterFraction ?? 0.08;

  const findSeg = (u: number): number => {
    for (let i = 0; i < m; i++) {
      if (u < ends[i]) return i;
    }
    return m - 1;
  };

  for (let k = 0; k < n; k++) {
    const sRaw = arcLengthsMm[k] + offsetMm;
    let u = periodic ? posMod(sRaw, totalMm) : clamp(sRaw, 0.0, totalMm);

    if (jitter && tau > 1e-6 && jitterFrac > 0.0) {
      const baseSeg = findSeg(u);
      const deltaS = jitterFrac * tau * lengthsMm[baseSeg] * jitter[k];
      u = periodic ? posMod(u + deltaS, totalMm) : clamp(u + deltaS, 0.0, totalMm);
    }

    const segIdx = findSeg(u);
    let L = stopLabs[segIdx][0];
    let A = stopLabs[segIdx][1];
    let B = stopLabs[segIdx][2];

    if (tau > 1e-6) {
      let blended = false;
      for (let i = 0; i < m - 1; i++) {
        const b = ends[i];
        const wL = 0.5 * tau * lengthsMm[i];
        const wR = 0.5 * tau * lengthsMm[i + 1];
        const width = wL + wR;
        if (width <= 1e-9) continue;
        const lo = b - wL;
        const hi = b + wR;
        if (u >= lo && u <= hi) {
          const t = clamp((u - lo) / width, 0.0, 1.0);
          const f = t * t * (3.0 - 2.0 * t);
          L = (1.0 - f) * stopLabs[i][0] + f * stopLabs[i + 1][0];
          A = (1.0 - f) * stopLabs[i][1] + f * stopLabs[i + 1][1];
          B = (1.0 - f) * stopLabs[i][2] + f * stopLabs[i + 1][2];
          blended = true;
          break;
        }
      }
      if (!blended && periodic) {
        const wL = 0.5 * tau * lengthsMm[m - 1];
        const wR = 0.5 * tau * lengthsMm[0];
        const width = wL + wR;
        if (width > 1e-9) {
          const loWrap = totalMm - wL;
          if (u >= loWrap) {
            const t = clamp((u - loWrap) / width, 0.0, 1.0);
            const f = t * t * (3.0 - 2.0 * t);
            L = (1.0 - f) * stopLabs[m - 1][0] + f * stopLabs[0][0];
            A = (1.0 - f) * stopLabs[m - 1][1] + f * stopLabs[0][1];
            B = (1.0 - f) * stopLabs[m - 1][2] + f * stopLabs[0][2];
          } else if (u <= wR) {
            const t = clamp((u + wL) / width, 0.0, 1.0);
            const f = t * t * (3.0 - 2.0 * t);
            L = (1.0 - f) * stopLabs[m - 1][0] + f * stopLabs[0][0];
            A = (1.0 - f) * stopLabs[m - 1][1] + f * stopLabs[0][1];
            B = (1.0 - f) * stopLabs[m - 1][2] + f * stopLabs[0][2];
          }
        }
      }
    }

    const [rl, gl, bl] = oklabToLinearRgb(L, A, B);
    out[k * 3] = rl;
    out[k * 3 + 1] = gl;
    out[k * 3 + 2] = bl;
  }
  return out;
}

export function evaluateGradientSrgb(
  arcLengthsMm: ArrayLike<number>,
  colorCfg: GradientColorConfig,
  options: { jitterPhase?: ArrayLike<number>; jitterFraction?: number } = {},
): Float32Array {
  const lin = evaluateGradientLinearRgb(arcLengthsMm, colorCfg, options);
  for (let i = 0; i < lin.length; i++) {
    lin[i] = linearToSrgbScalar(lin[i]);
  }
  return lin;
}

/**
 * Deterministic lightweight hash in [0, 1) for procedural fiber/nep variation along arc length.
 */
function hash01(x: number): number {
  const s = Math.sin(x * 12.9898 + 78.233) * 43758.5453123;
  return s - Math.floor(s);
}

/**
 * Compute per-centerline-vertex linear RGB (3 * N floats) for Three.js yarn tube rendering.
 * Handles all 4 patterns: `solid`, `melange`, `tweed`, and `gradient`.
 */
export function evaluateYarnVertexLinearRgb(
  arcLengthsMm: ArrayLike<number>,
  colorCfg: ColorConfig,
  twistPitchMm = 8.0,
): Float32Array {
  const n = arcLengthsMm.length;
  if (colorCfg.pattern === "gradient") {
    const jitter = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      jitter[i] = Math.sin((2.0 * Math.PI * arcLengthsMm[i]) / Math.max(twistPitchMm, 1.0));
    }
    const base = evaluateGradientLinearRgb(arcLengthsMm, colorCfg, {
      jitterPhase: jitter,
      jitterFraction: 0.06,
    });
    const v = colorCfg.variation;
    if (v > 0) {
      for (let i = 0; i < n; i++) {
        const mod = 1.0 + (hash01(arcLengthsMm[i] * 0.37) * 2.0 - 1.0) * v * 0.6;
        base[i * 3] = clamp(base[i * 3] * mod, 0, 1);
        base[i * 3 + 1] = clamp(base[i * 3 + 1] * mod, 0, 1);
        base[i * 3 + 2] = clamp(base[i * 3 + 2] * mod, 0, 1);
      }
    }
    return base;
  }

  const out = new Float32Array(n * 3);

  if (colorCfg.pattern === "solid") {
    const [sr, sg, sb] = hexToRgb01(colorCfg.base_color);
    const r0 = srgbToLinearScalar(sr);
    const g0 = srgbToLinearScalar(sg);
    const b0 = srgbToLinearScalar(sb);
    const v = colorCfg.variation;
    for (let i = 0; i < n; i++) {
      const s = arcLengthsMm[i];
      const wave =
        0.6 * Math.sin(s * 0.31) + 0.4 * Math.cos(s * 0.87 + 1.1);
      const gain = 1.0 + wave * v * 0.55;
      out[i * 3] = clamp(r0 * gain, 0, 1);
      out[i * 3 + 1] = clamp(g0 * gain, 0, 1);
      out[i * 3 + 2] = clamp(b0 * gain, 0, 1);
    }
    return out;
  }

  if (colorCfg.pattern === "melange") {
    const cols = colorCfg.colors.map((c) => {
      const [sr, sg, sb] = hexToRgb01(c);
      return [srgbToLinearScalar(sr), srgbToLinearScalar(sg), srgbToLinearScalar(sb)] as RGB3;
    });
    const rawW = colorCfg.weights ?? cols.map(() => 1.0 / cols.length);
    const sumW = rawW.reduce((a, b) => a + b, 0) || 1.0;
    const weights = rawW.map((w) => w / sumW);
    const mean: RGB3 = [0, 0, 0];
    for (let c = 0; c < cols.length; c++) {
      mean[0] += cols[c][0] * weights[c];
      mean[1] += cols[c][1] * weights[c];
      mean[2] += cols[c][2] * weights[c];
    }
    // CDF for granular strand selection
    const cdf: number[] = [];
    let acc = 0;
    for (const w of weights) {
      acc += w;
      cdf.push(acc);
    }
    const gran = colorCfg.granularity;
    const pitch = Math.max(2.0, twistPitchMm * (0.45 + 0.65 * gran));
    for (let i = 0; i < n; i++) {
      const s = arcLengthsMm[i];
      const u = 0.5 + 0.5 * Math.sin((2.0 * Math.PI * s) / pitch + hash01(Math.floor(s / pitch)) * 2.1);
      let pick = cols.length - 1;
      for (let c = 0; c < cdf.length; c++) {
        if (u <= cdf[c]) {
          pick = c;
          break;
        }
      }
      const mix = 0.2 + 0.65 * gran;
      out[i * 3] = clamp(mean[0] * (1 - mix) + cols[pick][0] * mix, 0, 1);
      out[i * 3 + 1] = clamp(mean[1] * (1 - mix) + cols[pick][1] * mix, 0, 1);
      out[i * 3 + 2] = clamp(mean[2] * (1 - mix) + cols[pick][2] * mix, 0, 1);
    }
    return out;
  }

  // Tweed
  const [sr, sg, sb] = hexToRgb01(colorCfg.base_color);
  const baseLin: RGB3 = [srgbToLinearScalar(sr), srgbToLinearScalar(sg), srgbToLinearScalar(sb)];
  const nepCols = colorCfg.nep_colors.map((c) => {
    const [nr, ng, nb] = hexToRgb01(c);
    return [srgbToLinearScalar(nr), srgbToLinearScalar(ng), srgbToLinearScalar(nb)] as RGB3;
  });
  const rawNW = colorCfg.nep_weights ?? nepCols.map(() => 1.0 / nepCols.length);
  const sumNW = rawNW.reduce((a, b) => a + b, 0) || 1.0;
  const nepCdf: number[] = [];
  let nAcc = 0;
  for (const w of rawNW) {
    nAcc += w / sumNW;
    nepCdf.push(nAcc);
  }
  const cellLen = Math.max(1.2, colorCfg.nep_size_mm * 1.4);
  const prob = clamp(colorCfg.nep_frequency * 0.42, 0.0, 0.55);

  for (let i = 0; i < n; i++) {
    const s = arcLengthsMm[i];
    const cell = Math.floor(s / cellLen);
    const rRoll = hash01(cell * 1.73 + 3.1);
    if (rRoll < prob && nepCols.length > 0) {
      const cRoll = hash01(cell * 5.17 + 11.3);
      let pick = nepCols.length - 1;
      for (let c = 0; c < nepCdf.length; c++) {
        if (cRoll <= nepCdf[c]) {
          pick = c;
          break;
        }
      }
      out[i * 3] = nepCols[pick][0];
      out[i * 3 + 1] = nepCols[pick][1];
      out[i * 3 + 2] = nepCols[pick][2];
    } else {
      const gain = 1.0 + (hash01(s * 0.41) * 2.0 - 1.0) * colorCfg.base_variation * 0.6;
      out[i * 3] = clamp(baseLin[0] * gain, 0, 1);
      out[i * 3 + 1] = clamp(baseLin[1] * gain, 0, 1);
      out[i * 3 + 2] = clamp(baseLin[2] * gain, 0, 1);
    }
  }
  return out;
}
