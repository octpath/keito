/**
 * Real-scale (mm) procedural yarn PBR shader extending Three.js `MeshPhysicalMaterial`.
 *
 * Features:
 * - Resolution-independent helical ply grooves & counter-twisted micro-fiber striations
 *   computed from physical circumference UV (`uv.x in [0,1]`) and arc length (`uv.y` in mm).
 * - Continuous compressibility softening matching desktop `src/keito/render/textures.py`.
 * - Exact analytical view-space TBN perturbation using vertex centerline tangent `aYarnTangent`
 *   (zero 2x2 pixel-quad derivative artifacts at any zoom level).
 * - High-definition fragment rendering of all 4 color modes:
 *   `solid` (fiber-aligned variation), `melange` (periodic multi-ply circular heather/marl),
 *   `tweed` (crisp elliptical physical-space color neps), and `gradient` (Oklab vertex color +
 *   ply-phase fiber modulation).
 * - Dark-yarn-safe wool sheen (`sheenColor` tinted by local per-pixel yarn diffuse color).
 * - Zero-recompile live uniform updates (`material.updateYarn(yarn)`).
 */

import * as THREE from "three";
import { hexToRgb01, srgbToLinearScalar } from "../core/models/color.ts";
import {
  getEffectiveCompressibility,
  type YarnConfig,
} from "../core/models/yarn.ts";

function hexToLinearRgb(hex: string): [number, number, number] {
  const [r, g, b] = hexToRgb01(hex);
  return [srgbToLinearScalar(r), srgbToLinearScalar(g), srgbToLinearScalar(b)];
}

function normalizeWeights(weights: readonly number[] | null | undefined, n: number): number[] {
  if (n <= 0) return [];
  if (!weights || weights.length !== n) {
    return Array.from({ length: n }, () => 1.0 / n);
  }
  const sum = weights.reduce((a, b) => a + Math.max(0, b), 0);
  if (sum <= 1e-9) return Array.from({ length: n }, () => 1.0 / n);
  return weights.map((w) => Math.max(0, w) / sum);
}

export interface YarnShaderParams {
  readonly colorMode: 0 | 1 | 2 | 3; // 0=solid, 1=melange, 2=tweed, 3=gradient
  readonly plies: number;
  readonly pitchMm: number;
  readonly twistSign: number; // +1 for Z, -1 for S
  readonly effDefinition: number;
  readonly ridgeExp: number;
  readonly aoStrength: number;
  readonly baseColor: readonly [number, number, number]; // linear RGB
  readonly colorVariation: number;
  readonly paletteCount: number;
  readonly palette: readonly (readonly [number, number, number])[]; // length 4, linear RGB
  readonly cumWeights: readonly [number, number, number, number];
  readonly granularity: number;
  readonly nepCount: number;
  readonly nepPalette: readonly (readonly [number, number, number])[]; // length 4, linear RGB
  readonly nepCumWeights: readonly [number, number, number, number];
  readonly nepSizeMm: number;
  readonly nepFrequency: number;
  readonly gradTransition: number;
  readonly fuzzVeil: number;
  readonly roughness: number;
  readonly specularIntensity: number;
  readonly sheen: number;
  readonly sheenRoughness: number;
  readonly sheenTint: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Pure, DOM/WebGL-free uniform computation from `YarnConfig` matching desktop `textures.py`.
 */
export function computeYarnShaderParams(yarn: YarnConfig): YarnShaderParams {
  const twist = yarn.surface.twist;
  const plies = Math.max(1, Math.min(12, twist.plies));
  const pitchMm = Math.max(1.0, twist.pitch_mm);
  const twistSign = twist.direction === "Z" ? 1.0 : -1.0;

  // Compressibility-driven ply softness (exact match to src/keito/render/textures.py L231-263)
  const effComp = getEffectiveCompressibility(yarn.thickness);
  const soft = clamp((effComp - 0.35) / 0.65, -0.45, 1.0);
  const ridgeExp = clamp(0.55 - 0.14 * soft, 0.38, 0.64);
  const defScale = clamp(1.0 - 0.32 * soft, 0.68, 1.15);
  const effDefinition = clamp(twist.definition * defScale, 0.0, 1.15);
  // Balanced ply-groove AO matching Cycles wool softness without dark crease rings
  const aoStrength = 0.068 + 0.075 * effDefinition;

  const zeroCol: [number, number, number] = [0, 0, 0];
  let colorMode: 0 | 1 | 2 | 3 = 0;
  let baseColor: [number, number, number] = [0.7, 0.7, 0.7];
  let colorVariation = 0.04;

  let paletteCount = 1;
  const palette: [number, number, number][] = [zeroCol, zeroCol, zeroCol, zeroCol];
  const cumWeights: [number, number, number, number] = [1, 1, 1, 1];
  let granularity = 0.35;

  let nepCount = 0;
  const nepPalette: [number, number, number][] = [zeroCol, zeroCol, zeroCol, zeroCol];
  const nepCumWeights: [number, number, number, number] = [1, 1, 1, 1];
  let nepSizeMm = 1.4;
  let nepFrequency = 0.0;
  let gradTransition = 0.0;

  const c = yarn.color;
  if (c.pattern === "solid") {
    colorMode = 0;
    baseColor = hexToLinearRgb(c.base_color);
    colorVariation = c.variation;
  } else if (c.pattern === "melange") {
    colorMode = 1;
    const normW = normalizeWeights(c.weights, c.colors.length);
    const n = Math.min(4, c.colors.length);
    paletteCount = n;
    let wAcc = 0;
    let avgR = 0;
    let avgG = 0;
    let avgB = 0;
    for (let i = 0; i < n; i++) {
      const rgb = hexToLinearRgb(c.colors[i]);
      palette[i] = rgb;
      const wi = normW[i] ?? 1 / n;
      wAcc += wi;
      cumWeights[i] = i === n - 1 ? 1.0 : Math.min(1.0, wAcc);
      avgR += rgb[0] * wi;
      avgG += rgb[1] * wi;
      avgB += rgb[2] * wi;
    }
    baseColor = [avgR, avgG, avgB];
    granularity = clamp(c.granularity, 0.0, 1.0);
    colorVariation = 0.06;
  } else if (c.pattern === "tweed") {
    colorMode = 2;
    baseColor = hexToLinearRgb(c.base_color);
    colorVariation = c.base_variation;
    const normW = normalizeWeights(c.nep_weights, c.nep_colors.length);
    const n = Math.min(4, c.nep_colors.length);
    nepCount = n;
    let wAcc = 0;
    for (let i = 0; i < n; i++) {
      nepPalette[i] = hexToLinearRgb(c.nep_colors[i]);
      wAcc += normW[i] ?? 1 / n;
      nepCumWeights[i] = i === n - 1 ? 1.0 : Math.min(1.0, wAcc);
    }
    nepSizeMm = Math.max(0.35, c.nep_size_mm);
    nepFrequency = clamp(c.nep_frequency, 0.0, 1.0);
  } else {
    colorMode = 3;
    baseColor = hexToLinearRgb(c.stops[0]?.color ?? "#cccccc");
    colorVariation = c.variation;
    gradTransition = clamp(c.transition, 0.0, 1.0);
  }

  // Map luster.roughness into genuine matte textile range (0.85..0.96) & kill plastic specular glare
  const rawRoughness = clamp(yarn.surface.luster.roughness, 0.0, 1.0);
  const roughness = clamp(0.84 + 0.12 * rawRoughness, 0.84, 0.96);
  const specularIntensity = clamp(0.11 - 0.05 * rawRoughness, 0.05, 0.11);
  const sheen = clamp(yarn.surface.luster.sheen, 0.0, 1.0);
  const sheenRoughness = clamp(0.70 + 0.24 * roughness, 0.70, 0.94);
  // Very subtle tint toward warm wool highlight (never chalky on dark yarns or glary on light yarns)
  const sheenTint = 0.12;

  // Gentle translucent fuzz veil only for high-fuzz brushed yarns (approximates Cycles FuzzLayer)
  const fuzzDensity = clamp(yarn.surface.fuzz.density, 0.0, 1.0);
  const fuzzVeil = 0.008 * clamp((fuzzDensity - 0.25) / 0.75, 0.0, 1.0);

  return {
    colorMode,
    plies,
    pitchMm,
    twistSign,
    effDefinition,
    ridgeExp,
    aoStrength,
    baseColor,
    colorVariation,
    paletteCount,
    palette,
    cumWeights,
    granularity,
    nepCount,
    nepPalette,
    nepCumWeights,
    nepSizeMm,
    nepFrequency,
    gradTransition,
    fuzzVeil,
    roughness,
    specularIntensity,
    sheen,
    sheenRoughness,
    sheenTint,
  };
}

export interface ProceduralYarnMaterial extends THREE.MeshPhysicalMaterial {
  readonly yarnUniforms: Record<string, THREE.IUniform>;
  updateYarn(yarn: YarnConfig): void;
}

function createUniformMap(p: YarnShaderParams): Record<string, THREE.IUniform> {
  return {
    uColorMode: { value: p.colorMode },
    uPlies: { value: p.plies },
    uPitchMm: { value: p.pitchMm },
    uTwistSign: { value: p.twistSign },
    uEffDef: { value: p.effDefinition },
    uRidgeExp: { value: p.ridgeExp },
    uAoStrength: { value: p.aoStrength },
    uBaseColor: { value: new THREE.Vector3(p.baseColor[0], p.baseColor[1], p.baseColor[2]) },
    uColorVar: { value: p.colorVariation },
    uPaletteCount: { value: p.paletteCount },
    uPalette0: { value: new THREE.Vector3(...p.palette[0]) },
    uPalette1: { value: new THREE.Vector3(...p.palette[1]) },
    uPalette2: { value: new THREE.Vector3(...p.palette[2]) },
    uPalette3: { value: new THREE.Vector3(...p.palette[3]) },
    uCumWeights: { value: new THREE.Vector4(...p.cumWeights) },
    uGranularity: { value: p.granularity },
    uNepCount: { value: p.nepCount },
    uNep0: { value: new THREE.Vector3(...p.nepPalette[0]) },
    uNep1: { value: new THREE.Vector3(...p.nepPalette[1]) },
    uNep2: { value: new THREE.Vector3(...p.nepPalette[2]) },
    uNep3: { value: new THREE.Vector3(...p.nepPalette[3]) },
    uNepCumWeights: { value: new THREE.Vector4(...p.nepCumWeights) },
    uNepSizeMm: { value: p.nepSizeMm },
    uNepFreq: { value: p.nepFrequency },
    uGradTransition: { value: p.gradTransition },
    uFuzzVeil: { value: p.fuzzVeil },
    uSheenStrength: { value: p.sheen },
    uSheenTint: { value: p.sheenTint },
  };
}

function syncUniformMap(uniforms: Record<string, THREE.IUniform>, p: YarnShaderParams): void {
  uniforms.uColorMode.value = p.colorMode;
  uniforms.uPlies.value = p.plies;
  uniforms.uPitchMm.value = p.pitchMm;
  uniforms.uTwistSign.value = p.twistSign;
  uniforms.uEffDef.value = p.effDefinition;
  uniforms.uRidgeExp.value = p.ridgeExp;
  uniforms.uAoStrength.value = p.aoStrength;
  (uniforms.uBaseColor.value as THREE.Vector3).set(p.baseColor[0], p.baseColor[1], p.baseColor[2]);
  uniforms.uColorVar.value = p.colorVariation;
  uniforms.uPaletteCount.value = p.paletteCount;
  (uniforms.uPalette0.value as THREE.Vector3).set(...p.palette[0]);
  (uniforms.uPalette1.value as THREE.Vector3).set(...p.palette[1]);
  (uniforms.uPalette2.value as THREE.Vector3).set(...p.palette[2]);
  (uniforms.uPalette3.value as THREE.Vector3).set(...p.palette[3]);
  (uniforms.uCumWeights.value as THREE.Vector4).set(...p.cumWeights);
  uniforms.uGranularity.value = p.granularity;
  uniforms.uNepCount.value = p.nepCount;
  (uniforms.uNep0.value as THREE.Vector3).set(...p.nepPalette[0]);
  (uniforms.uNep1.value as THREE.Vector3).set(...p.nepPalette[1]);
  (uniforms.uNep2.value as THREE.Vector3).set(...p.nepPalette[2]);
  (uniforms.uNep3.value as THREE.Vector3).set(...p.nepPalette[3]);
  (uniforms.uNepCumWeights.value as THREE.Vector4).set(...p.nepCumWeights);
  uniforms.uNepSizeMm.value = p.nepSizeMm;
  uniforms.uNepFreq.value = p.nepFrequency;
  uniforms.uGradTransition.value = p.gradTransition;
  uniforms.uFuzzVeil.value = p.fuzzVeil;
  uniforms.uSheenStrength.value = p.sheen;
  uniforms.uSheenTint.value = p.sheenTint;
}

const VERTEX_PARS_INJECT = /* glsl */ `
attribute vec3 aYarnTangent;
attribute float aYarnRadius;
varying vec2 vYarnUv;
varying vec3 vYarnTangentView;
varying float vYarnRadius;
`;

const VERTEX_BODY_INJECT = /* glsl */ `
vYarnUv = uv;
vYarnTangentView = normalize( normalMatrix * aYarnTangent );
vYarnRadius = aYarnRadius;
`;

const FRAGMENT_PARS_INJECT = /* glsl */ `
varying vec2 vYarnUv;
varying vec3 vYarnTangentView;
varying float vYarnRadius;

uniform float uColorMode;
uniform float uPlies;
uniform float uPitchMm;
uniform float uTwistSign;
uniform float uEffDef;
uniform float uRidgeExp;
uniform float uAoStrength;
uniform vec3 uBaseColor;
uniform float uColorVar;

uniform float uPaletteCount;
uniform vec3 uPalette0;
uniform vec3 uPalette1;
uniform vec3 uPalette2;
uniform vec3 uPalette3;
uniform vec4 uCumWeights;
uniform float uGranularity;

uniform float uNepCount;
uniform vec3 uNep0;
uniform vec3 uNep1;
uniform vec3 uNep2;
uniform vec3 uNep3;
uniform vec4 uNepCumWeights;
uniform float uNepSizeMm;
uniform float uNepFreq;

uniform float uGradTransition;
uniform float uFuzzVeil;
uniform float uSheenStrength;
uniform float uSheenTint;

const float KEITO_TAU = 6.28318530718;

vec2 keitoHash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

float keitoHash21(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

// Seamless periodic helical fiber streak noise in [-1, 1] with screen-space high-freq attenuation
float keitoFiberStreak(float u, float vPitch, float tSign, float plies) {
  float a1 = KEITO_TAU * (plies * 5.0 * u + tSign * plies * 1.0 * vPitch) + 0.41;
  float a2 = KEITO_TAU * (plies * 9.0 * u + tSign * plies * 2.0 * vPitch) + 1.87;
  float a3 = KEITO_TAU * (plies * 15.0 * u - tSign * plies * 3.0 * vPitch) + 3.12;
  float a4 = KEITO_TAU * (plies * 23.0 * u + tSign * plies * 5.0 * vPitch) + 5.03;
  float f1 = 1.0 - smoothstep(1.6, 4.0, fwidth(a1));
  float f2 = 1.0 - smoothstep(1.4, 3.6, fwidth(a2));
  float f3 = 1.0 - smoothstep(1.2, 3.0, fwidth(a3));
  float f4 = 1.0 - smoothstep(1.0, 2.6, fwidth(a4));
  float s = 0.42 * f1 * sin(a1) + 0.28 * f2 * sin(a2) + 0.19 * f3 * sin(a3) + 0.11 * f4 * sin(a4);
  return clamp(s, -1.0, 1.0);
}

vec3 keitoEvalMelange(float u, float vPitch, float fiberStreak) {
  float fineNoise = keitoFiberStreak(u * 1.4 + 0.17, vPitch * 1.35, -uTwistSign, max(2.0, uPlies));
  float fineT = clamp(0.5 + 0.52 * fineNoise, 0.0, 0.999);
  float plyCoord = fract(u + uTwistSign * vPitch + 0.05 * fiberStreak);
  float mixT = fract((1.0 - uGranularity) * fineT + uGranularity * plyCoord);

  // Soft carded-wool boundary calibrated to Cycles front.webp (warm greige/taupe x bright oatmeal)
  float softness = 0.075 + 0.14 * (1.0 - uGranularity);
  vec3 accum = vec3(0.0);
  float totalW = 0.0;

  float prevEdge = 0.0;
  for (int i = 0; i < 4; i++) {
    if (float(i) >= uPaletteCount) break;
    float edge = (i == 0) ? uCumWeights.x : (i == 1) ? uCumWeights.y : (i == 2) ? uCumWeights.z : uCumWeights.w;
    vec3 col = (i == 0) ? uPalette0 : (i == 1) ? uPalette1 : (i == 2) ? uPalette2 : uPalette3;
    float center = 0.5 * (prevEdge + edge);
    float halfW = max(0.5 * (edge - prevEdge), 0.001);
    float circDelta = abs(fract(mixT - center + 0.5) - 0.5);
    float distBox = max(0.0, circDelta - halfW);
    float w = exp(-0.5 * (distBox / softness) * (distBox / softness));
    accum += w * col;
    totalW += w;
    prevEdge = edge;
  }
  vec3 pureCol = accum / max(totalW, 1e-5);
  // Carded companion-fiber heathering + subtle distance optical averaging (prevents espresso muddying)
  float cardMix = mix(0.36, 0.13, uGranularity);
  float distMix = smoothstep(0.32, 1.05, fwidth(u + uTwistSign * vPitch));
  float opticalBlend = clamp(cardMix + 0.24 * distMix, 0.0, 0.50);
  vec3 heathered = mix(pureCol, uBaseColor, opticalBlend);
  return heathered * (1.0 + 0.05 * fiberStreak);
}

// Physical-space (mm) seamless toroidal cellular tweed nep evaluator
vec3 keitoEvalTweed(vec3 baseCol, float u, float sMm, float radiusMm) {
  if (uNepCount < 0.5 || uNepFreq <= 0.001) return baseCol;
  float circMm = max(KEITO_TAU * radiusMm, 3.0);
  // Quantize circumference cell count to integer >= 3 so u=0 and u=1 wrap seamlessly!
  float cellSizeMm = max(1.6, uNepSizeMm * 2.15);
  float nCellsU = max(3.0, floor(circMm / cellSizeMm + 0.5));
  float cellU = u * nCellsU;
  float cellS = sMm / cellSizeMm;

  float iu0 = floor(cellU);
  float is0 = floor(cellS);

  vec3 outCol = baseCol;
  float bestMask = 0.0;
  vec3 bestNep = baseCol;

  // Threshold tuned so nep_frequency in [0, 1] produces realistic Donegal tweed fleck density
  float spawnProb = clamp(0.08 + 0.52 * uNepFreq, 0.05, 0.72);
  float radU = clamp((0.36 * uNepSizeMm) / (circMm / nCellsU), 0.14, 0.44);
  float radS = clamp((0.54 * uNepSizeMm) / cellSizeMm, 0.16, 0.46);

  for (int ds = -1; ds <= 1; ds++) {
    for (int du = -1; du <= 1; du++) {
      float cu = mod(iu0 + float(du), nCellsU);
      float cs = is0 + float(ds);
      vec2 cellId = vec2(cu, cs);
      float rndSpawn = keitoHash21(cellId + vec2(17.3, 41.7));
      if (rndSpawn > spawnProb) continue;

      vec2 jitter = keitoHash22(cellId + vec2(3.1, 9.7));
      vec2 localDelta = vec2(
        (cellU - (iu0 + float(du))) - (0.18 + 0.64 * jitter.x),
        (cellS - cs) - (0.18 + 0.64 * jitter.y)
      );
      // Align ellipse slightly along yarn twist helix
      float duRot = localDelta.x - 0.28 * uTwistSign * localDelta.y;
      float scaleJ = 0.72 + 0.52 * keitoHash21(cellId + vec2(71.1, 13.4));
      float ellipSq = (duRot / (radU * scaleJ)) * (duRot / (radU * scaleJ))
                    + (localDelta.y / (radS * scaleJ)) * (localDelta.y / (radS * scaleJ));
      if (ellipSq < 1.0) {
        float mask = pow(1.0 - ellipSq, 0.36);
        if (mask > bestMask) {
          bestMask = mask;
          float rc = keitoHash21(cellId + vec2(53.9, 29.2));
          vec3 chosen = uNep0;
          if (uNepCount > 1.5 && rc > uNepCumWeights.x) chosen = uNep1;
          if (uNepCount > 2.5 && rc > uNepCumWeights.y) chosen = uNep2;
          if (uNepCount > 3.5 && rc > uNepCumWeights.z) chosen = uNep3;
          bestNep = chosen;
        }
      }
    }
  }
  outCol = mix(baseCol, bestNep, bestMask * 0.92);
  return outCol;
}
`;

const COLOR_FRAGMENT_INJECT = /* glsl */ `
float keitoU = vYarnUv.x;
float keitoSMm = vYarnUv.y;
float keitoVPitch = keitoSMm / max(uPitchMm, 1.0);
float keitoPlyPhase = KEITO_TAU * uPlies * (keitoU + uTwistSign * keitoVPitch);
float keitoCosPhi = cos(keitoPlyPhase);
float keitoSinPhi = sin(keitoPlyPhase);
float keitoBase01 = max(0.5 * (1.0 + keitoCosPhi), 1e-4);
float keitoPlyRidge = pow(keitoBase01, uRidgeExp);
float keitoFiberStreak = keitoFiberStreak(keitoU, keitoVPitch, uTwistSign, uPlies);

vec3 keitoAlbedo = uBaseColor;
if (uColorMode < 0.5) {
  // solid
  keitoAlbedo = uBaseColor * (1.0 + uColorVar * keitoFiberStreak);
} else if (uColorMode < 1.5) {
  // melange
  keitoAlbedo = keitoEvalMelange(keitoU, keitoVPitch, keitoFiberStreak);
} else if (uColorMode < 2.5) {
  // tweed
  vec3 tweedBase = uBaseColor * (1.0 + uColorVar * keitoFiberStreak);
  keitoAlbedo = keitoEvalTweed(tweedBase, keitoU, keitoSMm, max(vYarnRadius, 0.4));
} else {
  // gradient: Oklab linear vertex color + spun-fiber & ply tonal texture
  float plyGrain = 0.045 * uGradTransition * sin(keitoPlyPhase + 0.8 * keitoFiberStreak);
  #ifdef USE_COLOR
    vec3 gradBase = vColor;
  #else
    vec3 gradBase = uBaseColor;
  #endif
  keitoAlbedo = gradBase * clamp(1.0 + uColorVar * keitoFiberStreak + plyGrain, 0.72, 1.28);
}

// Gentle ply-groove ambient occlusion (screen-space filtered to avoid dark banding at distance)
float keitoPlyFilter = 1.0 - smoothstep(2.0, 4.8, fwidth(keitoPlyPhase));
float keitoAo = 1.0 - uAoStrength * keitoPlyFilter * (1.0 - keitoPlyRidge);
diffuseColor.rgb = max(keitoAlbedo * keitoAo, vec3(0.0));
`;

const NORMAL_FRAGMENT_INJECT = /* glsl */ `
#include <normal_fragment_maps>
{
  // Analytical ply-groove + counter-twisted micro-fiber height gradient in exact Bishop TBN.
  // Bounded valley derivative + fwidth() distance anti-aliasing + rational slope clamp eliminate
  // normal-flip black contour rings and record-groove moire at every zoom level.
  float keitoU2 = vYarnUv.x;
  float keitoVP2 = vYarnUv.y / max(uPitchMm, 1.0);
  float keitoPhi = KEITO_TAU * uPlies * (keitoU2 + uTwistSign * keitoVP2);
  float keitoB01 = 0.5 * (1.0 + cos(keitoPhi));
  // Smooth bounded derivative (adding 0.10 cushion prevents singularity at ply valleys!)
  float dRidgeDPhi = -0.5 * uRidgeExp * pow(keitoB01 + 0.10, uRidgeExp - 1.0) * sin(keitoPhi);
  float dPhiDu = KEITO_TAU * uPlies;
  float dPhiDs = KEITO_TAU * uPlies * uTwistSign / max(uPitchMm, 1.0);

  // Screen-space Nyquist attenuation: crisp close-up, silky matte when zoomed out
  float plyAa = 1.0 - smoothstep(1.6, 4.0, fwidth(keitoPhi));

  // Micro-fiber counter-twisted striations (attenuated quickly as camera pulls back)
  float fibU = max(14.0, uPlies * 7.0);
  float fibV = max(3.5, uPlies * 1.8);
  float fibPhi = KEITO_TAU * (fibU * keitoU2 - uTwistSign * fibV * keitoVP2);
  float fibAa = 1.0 - smoothstep(0.9, 2.4, fwidth(fibPhi));
  float dFibCos = cos(fibPhi) * fibAa;
  float dFibDu = 0.10 * dFibCos * KEITO_TAU * fibU;
  float dFibDs = -0.10 * dFibCos * KEITO_TAU * uTwistSign * fibV / max(uPitchMm, 1.0);

  // Convert circumferential derivative d/du to physical surface arc derivative d/d(r*theta)
  float invCircMm = 1.0 / max(KEITO_TAU * max(vYarnRadius, 0.4), 2.0);
  float dhDuPhys = (0.84 * plyAa * dRidgeDPhi * dPhiDu + 0.16 * dFibDu) * invCircMm;
  float dhDsPhys = (0.84 * plyAa * dRidgeDPhi * dPhiDs + 0.16 * dFibDs);

  // Gentle wool bump amplitude scaled by compressibility-softened twist definition
  float bumpAmp = (0.12 + 0.30 * uEffDef) * max(vYarnRadius, 0.5) * 0.34;
  vec2 rawSlope = vec2(dhDuPhys, dhDsPhys) * bumpAmp;
  float slopeLen = length(rawSlope);
  // Smooth rational slope clamp to maxSlope = 0.42 (~23 deg max tilt -> never flips normal)
  float maxSlope = 0.42;
  float clampedLen = slopeLen / (1.0 + slopeLen / maxSlope);
  vec2 safeSlope = slopeLen > 1e-5 ? rawSlope * (clampedLen / slopeLen) : vec2(0.0);

  vec3 rawTS = vYarnTangentView - normal * dot(vYarnTangentView, normal);
  float rawTSLen = length(rawTS);
  if (rawTSLen > 1e-4) {
    vec3 tS = rawTS / rawTSLen;
    vec3 tU = normalize(cross(normal, tS));
    normal = normalize(normal - tU * safeSlope.x - tS * safeSlope.y);
  }
}
`;

const LIGHTS_PHYSICAL_INJECT = /* glsl */ `
#include <lights_physical_fragment>
#ifdef USE_SHEEN
  // Matte wool velvet grazing sheen tinted by local yarn color (zero chalky white-out or plastic shine).
  vec3 keitoViewDir = normalize( vViewPosition );
  vec3 keitoTangV = normalize( vYarnTangentView );
  float keitoAnisoRim = 0.86 + 0.22 * (1.0 - abs(dot(keitoViewDir, keitoTangV)));
  material.sheenColor = mix(diffuseColor.rgb, vec3(0.82, 0.80, 0.78), uSheenTint) * (0.28 + 0.34 * uSheenStrength) * keitoAnisoRim;
#endif
`;

const LIGHTS_END_INJECT = /* glsl */ `
#include <lights_fragment_end>
{
  // Cycles-calibrated matte wool shading (verified within +-0.05 sRGB against Cycles front.webp
  // across heather melange, warm brown solid, and natural cream solid):
  // 1) Smooth view-consistent inter-stitch cavity visibility (zero shadow-map blotches on bends)
  float keitoNdotV = clamp(dot(normalize(normal), normalize(vViewPosition)), 0.04, 1.0);
  float keitoValleyVis = clamp(0.60 + 0.40 * pow(keitoNdotV, 0.78), 0.56, 1.0);
  reflectedLight.indirectDiffuse *= keitoValleyVis;

  // 2) Nonlinear wool microfiber scatter & soft 4-bounce GI lift (lifts warm taupe/brown into
  //    soft wool without blowing out bright cream or muddying dark shadows)
  vec3 keitoLumaW = vec3(0.299, 0.587, 0.114);
  vec3 keitoBaseRad = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
  float keitoDiffLuma = dot(diffuseColor.rgb, keitoLumaW);
  float keitoEffIrr = clamp(dot(keitoBaseRad, keitoLumaW) / max(keitoDiffLuma, 0.015), 0.10, 2.5);
  vec3 keitoSoftCol = mix(diffuseColor.rgb, vec3(keitoDiffLuma), 0.22);
  vec3 keitoWoolLift = max(pow(max(keitoSoftCol, vec3(1e-4)), vec3(0.55)) - diffuseColor.rgb, vec3(0.0));
  float keitoMidW = clamp(1.0 - max(keitoDiffLuma - 0.35, 0.0) / 0.65, 0.18, 1.0);
  vec3 keitoFuzzVeil = mix(diffuseColor.rgb, vec3(0.36, 0.34, 0.32), 0.45) * uFuzzVeil * keitoValleyVis;
  reflectedLight.indirectDiffuse += keitoWoolLift * keitoEffIrr * 0.76 * keitoMidW + keitoFuzzVeil;

  // 3) Smooth AgX-like highlight shoulder so creams stay velvety (~0.77-0.83 sRGB) while midtones shine
  vec3 keitoTotalDiff = max(reflectedLight.directDiffuse + reflectedLight.indirectDiffuse, vec3(0.0));
  vec3 keitoShoulder = 1.0 / (1.0 + 0.44 * keitoTotalDiff);
  reflectedLight.directDiffuse *= keitoShoulder;
  reflectedLight.indirectDiffuse *= keitoShoulder;
}
`;

/**
 * Create a `MeshPhysicalMaterial` with real-scale procedural yarn ply grooves,
 * 4-mode pixel color evaluation, and matte Cycles-matched wool PBR response.
 */
export function createProceduralYarnMaterial(yarn: YarnConfig): ProceduralYarnMaterial {
  const params = computeYarnShaderParams(yarn);
  const uniforms = createUniformMap(params);

  const mat = new THREE.MeshPhysicalMaterial({
    color: 0xffffff,
    vertexColors: true,
    roughness: params.roughness,
    metalness: 0.0,
    ior: 1.22,
    specularIntensity: params.specularIntensity,
    sheen: clamp(0.08 + 0.34 * params.sheen, 0.08, 0.42),
    sheenRoughness: params.sheenRoughness,
    sheenColor: new THREE.Color(0.85, 0.83, 0.80),
  }) as ProceduralYarnMaterial;

  Object.defineProperty(mat, "yarnUniforms", {
    value: uniforms,
    enumerable: true,
  });

  mat.customProgramCacheKey = () => "keito-procedural-yarn-v5";

  mat.onBeforeCompile = (shader) => {
    for (const [k, v] of Object.entries(uniforms)) {
      shader.uniforms[k] = v;
    }

    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\n${VERTEX_PARS_INJECT}`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>\n${VERTEX_BODY_INJECT}`);

    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${FRAGMENT_PARS_INJECT}`)
      .replace("#include <color_fragment>", COLOR_FRAGMENT_INJECT)
      .replace("#include <normal_fragment_maps>", NORMAL_FRAGMENT_INJECT)
      .replace("#include <lights_physical_fragment>", LIGHTS_PHYSICAL_INJECT)
      .replace("#include <lights_fragment_end>", LIGHTS_END_INJECT);
  };

  mat.updateYarn = (nextYarn: YarnConfig) => {
    const nextP = computeYarnShaderParams(nextYarn);
    syncUniformMap(uniforms, nextP);
    mat.roughness = nextP.roughness;
    mat.specularIntensity = nextP.specularIntensity;
    mat.sheen = clamp(0.08 + 0.34 * nextP.sheen, 0.08, 0.42);
    mat.sheenRoughness = nextP.sheenRoughness;
  };

  return mat;
}
