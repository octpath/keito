/**
 * Ultra-fast browser single-strand horizontal yarn preview renderer.
 * Pure TypeScript pixel engine + optional Canvas 2D wispy tangent stray hair overlay.
 * Mirrors desktop `src/keito/services/strand_preview.py` in 10-25ms with zero Blender/server deps.
 */

import {
  evaluateGradientSrgb,
  getEffectiveCycleLengthM,
  hexToRgb01,
  posMod,
} from "../core/models/color.ts";
import {
  getEffectiveCompressibility,
  type YarnConfig,
} from "../core/models/yarn.ts";
import { computeSlubRadii } from "../core/topology/resample.ts";

function normalizeWeights(weights: readonly number[] | null | undefined, n: number): number[] {
  if (n <= 0) return [];
  if (!weights || weights.length !== n) {
    return Array.from({ length: n }, () => 1.0 / n);
  }
  const sum = weights.reduce((a, b) => a + Math.max(0, b), 0);
  if (sum <= 1e-9) return Array.from({ length: n }, () => 1.0 / n);
  return weights.map((w) => Math.max(0, w) / sum);
}

const TAU = 2.0 * Math.PI;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function fract(x: number): number {
  return x - Math.floor(x);
}

function hash21(px: number, py: number): number {
  let x = fract(px * 0.1031);
  let y = fract(py * 0.1031);
  let z = fract(px * 0.1031);
  const d = x * (y + 33.33) + y * (z + 33.33) + z * (x + 33.33);
  x += d;
  y += d;
  z += d;
  return fract((x + y) * z);
}

function fiberStreak(u: number, vPitch: number, twistSign: number, plies: number): number {
  const a1 = TAU * (plies * 5.0 * u + twistSign * plies * 1.0 * vPitch) + 0.41;
  const a2 = TAU * (plies * 9.0 * u + twistSign * plies * 2.0 * vPitch) + 1.87;
  const a3 = TAU * (plies * 15.0 * u - twistSign * plies * 3.0 * vPitch) + 3.12;
  const a4 = TAU * (plies * 23.0 * u + twistSign * plies * 5.0 * vPitch) + 5.03;
  return clamp(0.42 * Math.sin(a1) + 0.28 * Math.sin(a2) + 0.19 * Math.sin(a3) + 0.11 * Math.sin(a4), -1, 1);
}

function yarnHaloSrgb01(yarn: YarnConfig): [number, number, number] {
  const c = yarn.color;
  let base: [number, number, number];
  if (c.pattern === "solid") {
    base = hexToRgb01(c.base_color);
  } else if (c.pattern === "melange") {
    const w = normalizeWeights(c.weights, c.colors.length);
    let r = 0;
    let g = 0;
    let b = 0;
    for (let i = 0; i < c.colors.length; i++) {
      const col = hexToRgb01(c.colors[i]);
      const wi = w[i] ?? 1 / c.colors.length;
      r += col[0] * wi;
      g += col[1] * wi;
      b += col[2] * wi;
    }
    base = [r, g, b];
  } else if (c.pattern === "tweed") {
    base = hexToRgb01(c.base_color);
  } else {
    base = hexToRgb01(c.stops[0]?.color ?? "#cccccc");
  }
  return [
    clamp(0.68 * base[0] + 0.32, 0, 1),
    clamp(0.68 * base[1] + 0.32, 0, 1),
    clamp(0.68 * base[2] + 0.32, 0, 1),
  ];
}

export interface StrandPreviewMetrics {
  readonly width: number;
  readonly height: number;
  readonly spanMm: number;
  readonly elapsedMs: number;
}

/**
 * Pure, DOM-free single-strand RGBA pixel buffer renderer (`Uint8ClampedArray` of length `4 * W * H`).
 * Directly unit-testable in Node/Vitest.
 */
export function renderStrandPreviewRgba(
  yarn: YarnConfig,
  width = 360,
  height = 104,
  spanMm = 54.0,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(width * height * 4);
  const mmPerPx = spanMm / width;

  // Precompute x-axis geometry (S-wave centerline + slub radii)
  const xMm = new Float64Array(width);
  const yWave = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const xm = (x + 0.5) * mmPerPx;
    xMm[x] = xm;
    yWave[x] = 0.85 * Math.sin((TAU * xm) / spanMm);
  }
  const radiiX = computeSlubRadii(xMm, yarn);

  // Precompute tick marks every 5mm (major every 10mm)
  const tickHeight = new Uint8Array(width);
  for (let mmMark = 5; mmMark < Math.floor(spanMm); mmMark += 5) {
    const px = Math.round(mmMark / mmPerPx);
    if (px >= 0 && px < width) {
      tickHeight[px] = mmMark % 10 === 0 ? 7 : 4;
    }
  }

  // Yarn twist & compressibility softening parameters (matching textures.py)
  const twist = yarn.surface.twist;
  const plies = Math.max(1, Math.min(12, twist.plies));
  const pitchMm = Math.max(1.0, twist.pitch_mm);
  const twistSign = twist.direction === "Z" ? 1.0 : -1.0;

  const effComp = getEffectiveCompressibility(yarn.thickness);
  const soft = clamp((effComp - 0.35) / 0.65, -0.45, 1.0);
  const ridgeExp = clamp(0.55 - 0.14 * soft, 0.38, 0.64);
  const defScale = clamp(1.0 - 0.32 * soft, 0.68, 1.15);
  const effDef = clamp(twist.definition * defScale, 0.0, 1.15);
  const aoStrength = 0.14 + 0.18 * effDef;
  const bumpAmp = (0.24 + 0.58 * effDef) * 0.55;

  const rough = clamp(yarn.surface.luster.roughness, 0.3, 0.96);
  const sheen = clamp(yarn.surface.luster.sheen, 0.0, 1.0);
  const shininess = 4.0 + 44.0 * (1.0 - rough) * (1.0 - rough);
  const specWeight = 0.04 + 0.34 * Math.pow(1.0 - rough, 1.6);

  // Pre-normalize studio 3-point light directions matching desktop strand_preview.py
  const norm3 = (x: number, y: number, z: number): [number, number, number] => {
    const inv = 1.0 / Math.hypot(x, y, z);
    return [x * inv, y * inv, z * inv];
  };
  const keyL = norm3(-0.42, -0.58, 0.70);
  const fillL = norm3(0.55, 0.40, 0.73);
  const rimL = norm3(0.25, -0.82, 0.52);
  const halfL = norm3(-0.42, -0.58, 1.70);

  // Prepare color mode palettes
  const cCfg = yarn.color;
  let solidBase: [number, number, number] = [0.7, 0.7, 0.7];
  let colorVar = 0.04;
  let melPalette: Array<[number, number, number]> = [];
  let melCumW: number[] = [];
  let melGran = 0.35;
  let tweedBase: [number, number, number] = [0.5, 0.5, 0.5];
  let nepPalette: Array<[number, number, number]> = [];
  let nepCumW: number[] = [];
  let nepSizeMm = 1.4;
  let nepFreq = 0.0;

  // For gradient yarns: condense 1 full effective cycle across `spanMm`
  let gradArcMm: Float64Array | null = null;
  let gradBaseRow: Float32Array | null = null;
  let gradHaloRow: Float32Array | null = null;

  if (cCfg.pattern === "solid") {
    solidBase = hexToRgb01(cCfg.base_color);
    colorVar = cCfg.variation;
  } else if (cCfg.pattern === "melange") {
    melPalette = cCfg.colors.map(hexToRgb01);
    const w = normalizeWeights(cCfg.weights, cCfg.colors.length);
    let acc = 0;
    melCumW = w.map((wi: number, idx: number) => {
      acc += wi;
      return idx === w.length - 1 ? 1.0 : Math.min(1.0, acc);
    });
    melGran = clamp(cCfg.granularity, 0, 1);
  } else if (cCfg.pattern === "tweed") {
    tweedBase = hexToRgb01(cCfg.base_color);
    colorVar = cCfg.base_variation;
    nepPalette = cCfg.nep_colors.map(hexToRgb01);
    const w = normalizeWeights(cCfg.nep_weights, cCfg.nep_colors.length);
    let acc = 0;
    nepCumW = w.map((wi: number, idx: number) => {
      acc += wi;
      return idx === w.length - 1 ? 1.0 : Math.min(1.0, acc);
    });
    nepSizeMm = Math.max(0.35, cCfg.nep_size_mm);
    nepFreq = clamp(cCfg.nep_frequency, 0, 1);
  } else {
    colorVar = cCfg.variation;
    const cycleMm = Math.max(getEffectiveCycleLengthM(cCfg) * 1000.0, 10.0);
    gradArcMm = new Float64Array(width);
    for (let x = 0; x < width; x++) {
      gradArcMm[x] = (xMm[x] / spanMm) * cycleMm;
    }
    gradBaseRow = evaluateGradientSrgb(gradArcMm, cCfg);
    gradHaloRow = new Float32Array(width * 3);
    for (let x = 0; x < width; x++) {
      gradHaloRow[x * 3] = clamp(0.68 * gradBaseRow[x * 3] + 0.32, 0, 1);
      gradHaloRow[x * 3 + 1] = clamp(0.68 * gradBaseRow[x * 3 + 1] + 0.32, 0, 1);
      gradHaloRow[x * 3 + 2] = clamp(0.68 * gradBaseRow[x * 3 + 2] + 0.32, 0, 1);
    }
  }

  const staticHalo = yarnHaloSrgb01(yarn);
  const fuzz = yarn.surface.fuzz;
  const hasFuzz = fuzz.density > 0.005 && fuzz.length_mm > 0.02;
  const highFuzz = clamp((fuzz.density - 0.20) / 0.80, 0, 1);
  const haloReach = Math.max(0.35, fuzz.length_mm * (0.55 + 0.55 * fuzz.density));
  const haloStrength = 0.12 + 0.54 * Math.pow(highFuzz, 0.85);
  const aaMm = 1.2 * mmPerPx;
  const fibU = Math.max(14.0, plies * 7.0);
  const fibV = Math.max(3.5, plies * 1.8);

  // Per-pixel scanline rendering
  for (let y = 0; y < height; y++) {
    const gy = height > 1 ? y / (height - 1) : 0;
    const bgR0 = 0.13 * (1 - gy) + 0.085 * gy;
    const bgG0 = 0.145 * (1 - gy) + 0.095 * gy;
    const bgB0 = 0.175 * (1 - gy) + 0.115 * gy;
    const yMm = (y + 0.5 - 0.5 * height) * mmPerPx;

    for (let x = 0; x < width; x++) {
      let r = bgR0;
      let g = bgG0;
      let b = bgB0;

      // Subtle bottom millimeter ruler ticks
      const th = tickHeight[x];
      if (th > 0 && y >= height - th && y < height - 1) {
        r = Math.min(1, r + 0.09);
        g = Math.min(1, g + 0.09);
        b = Math.min(1, b + 0.09);
      }

      const rad = radiiX[x];
      const dy = yMm - yWave[x];
      const absDy = Math.abs(dy);

      // Drop shadow beneath the strand
      const sDy = yMm - (yWave[x] + 0.55 * rad + 1.1);
      const sSig = Math.max(0.85 * rad, 1.2);
      const shadow = Math.exp(-0.5 * (sDy / sSig) * (sDy / sSig));
      const shadowMul = 1.0 - 0.36 * shadow;
      r *= shadowMul;
      g *= shadowMul;
      b *= shadowMul;

      const hR = gradHaloRow ? gradHaloRow[x * 3] : staticHalo[0];
      const hG = gradHaloRow ? gradHaloRow[x * 3 + 1] : staticHalo[1];
      const hB = gradHaloRow ? gradHaloRow[x * 3 + 2] : staticHalo[2];

      // 1. Soft brushed outer fuzz halo veil
      if (hasFuzz) {
        const distOut = Math.max(0.0, absDy - 0.85 * rad);
        const invIn = distOut / (0.34 * haloReach);
        const invOut = distOut / (0.72 * haloReach);
        const haloEnv = 0.65 * Math.exp(-0.5 * invIn * invIn) + 0.35 * Math.exp(-0.5 * invOut * invOut);
        const outerFade = clamp((absDy - 0.72 * rad) / Math.max(0.35 * rad, 0.25), 0, 1);
        const xNorm = xMm[x] / spanMm;
        const organic =
          0.92 + 0.05 * Math.sin(TAU * (3.0 * xNorm + 0.17)) + 0.03 * Math.cos(TAU * (7.0 * xNorm - 0.41));
        const haloAlpha = clamp(haloEnv * outerFade * organic * haloStrength, 0, 0.64);
        if (haloAlpha > 0.002) {
          const invA = 1.0 - haloAlpha;
          r = r * invA + hR * haloAlpha;
          g = g * invA + hG * haloAlpha;
          b = b * invA + hB * haloAlpha;
        }
      }

      // 2. Cylindrical yarn body with real-scale ply grooves & dark-safe sheen
      const bodyAlpha = clamp((rad + 0.5 * aaMm - absDy) / aaMm, 0, 1);
      if (bodyAlpha > 0.001) {
        const sinT = clamp(dy / Math.max(rad, 1e-4), -0.999, 0.999);
        const cosT = Math.sqrt(Math.max(1.0 - sinT * sinT, 1e-5));
        const theta = Math.asin(sinT);
        const u = theta / TAU + 0.25;
        const xm = xMm[x];
        const vPitch = xm / pitchMm;

        // Ply ridge height & analytical derivatives
        const phi = TAU * plies * (u + twistSign * vPitch);
        const base01 = Math.max(0.5 * (1.0 + Math.cos(phi)), 1e-4);
        const plyRidge = Math.pow(base01, ridgeExp);
        const dRidgeDPhi = -0.5 * ridgeExp * Math.pow(base01, ridgeExp - 1.0) * Math.sin(phi);
        const dPhiDu = TAU * plies;
        const dPhiDv = TAU * plies * twistSign;

        const fPhi = TAU * (fibU * u - twistSign * fibV * vPitch);
        const dFib = Math.cos(fPhi);
        const dhDu = 0.82 * dRidgeDPhi * dPhiDu + 0.18 * 0.14 * dFib * TAU * fibU;
        const dhDv = 0.82 * dRidgeDPhi * dPhiDv - 0.18 * 0.14 * dFib * TAU * twistSign * fibV;

        const invCirc = 1.0 / Math.max(TAU * rad, 2.0);
        const txN = -dhDu * invCirc * bumpAmp;
        const tyN = -(dhDv / pitchMm) * bumpAmp;
        const tzN = 1.0;

        // Transform tangent-space normal to view-space cylinder normal
        let nx = tyN;
        let ny = txN * cosT + tzN * sinT;
        let nz = -txN * sinT + tzN * cosT;
        const invN = 1.0 / Math.hypot(nx, ny, nz);
        nx *= invN;
        ny *= invN;
        nz *= invN;

        const streak = fiberStreak(u, vPitch, twistSign, plies);
        let albR: number;
        let albG: number;
        let albB: number;

        if (cCfg.pattern === "solid") {
          const mod = 1.0 + colorVar * streak;
          albR = solidBase[0] * mod;
          albG = solidBase[1] * mod;
          albB = solidBase[2] * mod;
        } else if (cCfg.pattern === "melange") {
          const fineN = fiberStreak(u * 1.4 + 0.17, vPitch * 1.35, -twistSign, Math.max(2, plies));
          const fineT = clamp(0.5 + 0.52 * fineN, 0, 0.999);
          const plyC = posMod(u + twistSign * vPitch + 0.05 * streak, 1.0);
          const mixT = posMod((1.0 - melGran) * fineT + melGran * plyC, 1.0);
          const softness = 0.06 + 0.09 * (1.0 - melGran);
          let accR = 0;
          let accG = 0;
          let accB = 0;
          let accW = 0;
          let prevEdge = 0;
          for (let ci = 0; ci < melPalette.length; ci++) {
            const edge = melCumW[ci];
            const center = 0.5 * (prevEdge + edge);
            const halfW = Math.max(0.5 * (edge - prevEdge), 0.001);
            const circDelta = Math.abs(posMod(mixT - center + 0.5, 1.0) - 0.5);
            const distBox = Math.max(0, circDelta - halfW);
            const w = Math.exp(-0.5 * (distBox / softness) * (distBox / softness));
            accR += w * melPalette[ci][0];
            accG += w * melPalette[ci][1];
            accB += w * melPalette[ci][2];
            accW += w;
            prevEdge = edge;
          }
          const invW = (1.0 + 0.06 * streak) / Math.max(accW, 1e-5);
          albR = accR * invW;
          albG = accG * invW;
          albB = accB * invW;
        } else if (cCfg.pattern === "tweed") {
          const mod = 1.0 + colorVar * streak;
          albR = tweedBase[0] * mod;
          albG = tweedBase[1] * mod;
          albB = tweedBase[2] * mod;

          if (nepPalette.length > 0 && nepFreq > 0.001) {
            const circMm = Math.max(TAU * rad, 3.0);
            const cellSize = Math.max(1.6, nepSizeMm * 2.15);
            const nCellsU = Math.max(3, Math.round(circMm / cellSize));
            const cellU = u * nCellsU;
            const cellS = xm / cellSize;
            const iu0 = Math.floor(cellU);
            const is0 = Math.floor(cellS);
            const spawnProb = clamp(0.08 + 0.52 * nepFreq, 0.05, 0.72);
            const radU = clamp((0.36 * nepSizeMm) / (circMm / nCellsU), 0.14, 0.44);
            const radS = clamp((0.54 * nepSizeMm) / cellSize, 0.16, 0.46);

            let bestMask = 0;
            let chosenNep = nepPalette[0];
            for (let ds = -1; ds <= 1; ds++) {
              for (let du = -1; du <= 1; du++) {
                const cu = posMod(iu0 + du, nCellsU);
                const cs = is0 + ds;
                if (hash21(cu + 17.3, cs + 41.7) > spawnProb) continue;
                const jx = hash21(cu + 3.1, cs + 9.7);
                const jy = hash21(cu + 19.4, cs + 27.2);
                const ldu = cellU - (iu0 + du) - (0.18 + 0.64 * jx);
                const lds = cellS - cs - (0.18 + 0.64 * jy);
                const duRot = ldu - 0.28 * twistSign * lds;
                const scaleJ = 0.72 + 0.52 * hash21(cu + 71.1, cs + 13.4);
                const eq =
                  (duRot / (radU * scaleJ)) * (duRot / (radU * scaleJ)) +
                  (lds / (radS * scaleJ)) * (lds / (radS * scaleJ));
                if (eq < 1.0) {
                  const m = Math.pow(1.0 - eq, 0.36);
                  if (m > bestMask) {
                    bestMask = m;
                    const rc = hash21(cu + 53.9, cs + 29.2);
                    let pick = 0;
                    for (let ni = 0; ni < nepCumW.length - 1; ni++) {
                      if (rc > nepCumW[ni]) pick = ni + 1;
                    }
                    chosenNep = nepPalette[pick];
                  }
                }
              }
            }
            if (bestMask > 0) {
              const blend = bestMask * 0.92;
              albR = albR * (1 - blend) + chosenNep[0] * blend;
              albG = albG * (1 - blend) + chosenNep[1] * blend;
              albB = albB * (1 - blend) + chosenNep[2] * blend;
            }
          }
        } else {
          // Gradient: condensed 1-cycle Oklab + subtle ply-phase fiber grain
          const plyGrain = 0.045 * cCfg.transition * Math.sin(phi + 0.8 * streak);
          const mod = clamp(1.0 + colorVar * streak + plyGrain, 0.72, 1.28);
          const bx = x * 3;
          albR = (gradBaseRow ? gradBaseRow[bx] : 0.7) * mod;
          albG = (gradBaseRow ? gradBaseRow[bx + 1] : 0.7) * mod;
          albB = (gradBaseRow ? gradBaseRow[bx + 2] : 0.7) * mod;
        }

        // Ply-groove ambient occlusion
        const ao = 1.0 - aoStrength * (1.0 - plyRidge);
        albR = clamp(albR * ao, 0, 1);
        albG = clamp(albG * ao, 0, 1);
        albB = clamp(albB * ao, 0, 1);

        // Studio 3-point diffuse + Blinn-Phong specular + dark-safe tinted wool sheen
        const keyDiff = Math.max(0, nx * keyL[0] + ny * keyL[1] + nz * keyL[2]);
        const fillDiff = Math.max(0, nx * fillL[0] + ny * fillL[1] + nz * fillL[2]);
        const rimDiff = Math.max(0, nx * rimL[0] + ny * rimL[1] + nz * rimL[2]);
        const ndoth = Math.max(0, nx * halfL[0] + ny * halfL[1] + nz * halfL[2]);
        const spec = specWeight * Math.pow(ndoth, shininess);

        const grazing = Math.pow(clamp(1.0 - Math.max(nz, 0), 0, 1), 2.2);
        const sheenTerm = sheen * 0.40 * grazing * (0.45 + 0.55 * rimDiff);
        const diffGain = 0.22 + 0.88 * keyDiff + 0.24 * fillDiff;

        let litR = albR * diffGain + spec * 1.0 + sheenTerm * (0.72 * albR + 0.28);
        let litG = albG * diffGain + spec * 0.98 + sheenTerm * (0.72 * albG + 0.28);
        let litB = albB * diffGain + spec * 0.95 + sheenTerm * (0.72 * albB + 0.28);

        // Soft ACES-like shoulder tone mapping
        litR = clamp(litR / (0.85 + 0.35 * litR), 0, 1);
        litG = clamp(litG / (0.85 + 0.35 * litG), 0, 1);
        litB = clamp(litB / (0.85 + 0.35 * litB), 0, 1);

        const invBody = 1.0 - bodyAlpha;
        r = r * invBody + litR * bodyAlpha;
        g = g * invBody + litG * bodyAlpha;
        b = b * invBody + litB * bodyAlpha;

        // Translucent surface haze on plush brushed yarns
        if (fuzz.density > 0.30 && fuzz.length_mm > 0.01) {
          const hf = clamp((fuzz.density - 0.30) / 0.70, 0, 1);
          const edgeVeil = bodyAlpha * Math.pow(grazing, 1.2) * (0.28 * hf);
          if (edgeVeil > 0.002) {
            r = r * (1 - edgeVeil) + hR * edgeVeil;
            g = g * (1 - edgeVeil) + hG * edgeVeil;
            b = b * (1 - edgeVeil) + hB * edgeVeil;
          }
        }
      }

      const off = (y * width + x) * 4;
      out[off] = Math.round(clamp(r, 0, 1) * 255);
      out[off + 1] = Math.round(clamp(g, 0, 1) * 255);
      out[off + 2] = Math.round(clamp(b, 0, 1) * 255);
      out[off + 3] = 255;
    }
  }

  return out;
}

/**
 * Render the single-strand preview directly onto a browser `<canvas>` element,
 * including crisp wispy tangent stray hair strokes along the silhouette for fuzzy yarns.
 */
export function renderStrandPreview(
  canvas: HTMLCanvasElement,
  yarn: YarnConfig,
  options: { spanMm?: number } = {},
): StrandPreviewMetrics {
  const t0 = performance.now();
  const width = Math.max(120, canvas.width || 360);
  const height = Math.max(48, canvas.height || 104);
  const spanMm = options.spanMm ?? 54.0;

  const ctx = canvas.getContext("2d");
  if (!ctx) {
    return { width, height, spanMm, elapsedMs: performance.now() - t0 };
  }

  const rgba = renderStrandPreviewRgba(yarn, width, height, spanMm);
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);

  // Overlay delicate wispy tangent stray fibers along top & bottom edges when fuzz is active
  const fuzz = yarn.surface.fuzz;
  if (fuzz.density >= 0.04 && fuzz.length_mm >= 0.15) {
    const pxPerMm = width / spanMm;
    const xMm = new Float64Array(width);
    for (let x = 0; x < width; x++) xMm[x] = (x + 0.5) / pxPerMm;
    const radiiX = computeSlubRadii(xMm, yarn);

    const isGrad = yarn.color.pattern === "gradient";
    let gradRow: Float32Array | null = null;
    if (isGrad && yarn.color.pattern === "gradient") {
      const cycleMm = Math.max(getEffectiveCycleLengthM(yarn.color) * 1000.0, 10.0);
      const arcs = new Float64Array(width);
      for (let x = 0; x < width; x++) arcs[x] = (xMm[x] / spanMm) * cycleMm;
      gradRow = evaluateGradientSrgb(arcs, yarn.color);
    }
    const staticHalo = yarnHaloSrgb01(yarn);
    const numHairs = Math.round(clamp(28 + 150 * fuzz.density, 28, 180));
    const dNorm = clamp((fuzz.density - 0.04) / 0.96, 0, 1);

    let s = 0x243f6a88 ^ Math.round(fuzz.density * 1000) ^ Math.round(fuzz.length_mm * 100);
    const rand = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296.0;
    };

    ctx.save();
    ctx.lineCap = "round";
    for (let i = 0; i < numHairs; i++) {
      const xPx = 6 + rand() * (width - 12);
      const xi = clamp(Math.floor(xPx), 0, width - 1);
      const radPx = radiiX[xi] * pxPerMm;
      const wavePx = 0.85 * Math.sin((TAU * xMm[xi]) / spanMm) * pxPerMm;
      const side = rand() < 0.5 ? -1 : 1; // top or bottom silhouette
      const dirX = rand() < 0.5 ? 1 : -1;

      const y0 = 0.5 * height + wavePx + side * radPx * (0.82 + 0.16 * rand());
      const lenPx = fuzz.length_mm * pxPerMm * (0.48 + 0.65 * rand());
      // Shallow grazing tangent angle (8°-22°)
      const liftPx = lenPx * (0.14 + 0.24 * rand()) * side;
      const dxPx = dirX * lenPx * 0.92;

      const cx = xPx + dxPx * 0.52;
      const cy = y0 + liftPx * 0.42;
      const x1 = xPx + dxPx;
      const y1 = y0 + liftPx;

      let cr = staticHalo[0];
      let cg = staticHalo[1];
      let cb = staticHalo[2];
      if (gradRow) {
        cr = clamp(0.68 * gradRow[xi * 3] + 0.32, 0, 1);
        cg = clamp(0.68 * gradRow[xi * 3 + 1] + 0.32, 0, 1);
        cb = clamp(0.68 * gradRow[xi * 3 + 2] + 0.32, 0, 1);
      }
      const alpha = (0.16 + 0.28 * dNorm) * (0.55 + 0.45 * rand());
      ctx.strokeStyle = `rgba(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)}, ${alpha.toFixed(3)})`;
      ctx.lineWidth = 0.55 + 0.45 * rand();
      ctx.beginPath();
      ctx.moveTo(xPx, y0);
      ctx.quadraticCurveTo(cx, cy, x1, y1);
      ctx.stroke();
    }
    ctx.restore();
  }

  return {
    width,
    height,
    spanMm,
    elapsedMs: performance.now() - t0,
  };
}
