/**
 * Yarn domain models, gauge normalization, commercial label physics inversion, and YAML I/O.
 * 1:1 TypeScript port of `src/keito/models/yarn.py` & `src/keito/parsers/yarn_parser.py`.
 */

import YAML from "yaml";
import { clamp, normalizeHex } from "./color.ts";

export const MIN_LOOP_LENGTH_RATIO = 2.0 + Math.PI / 2.0;

export const STANDARD_DIAMETER_TO_WIDTH_RATIO = 0.52;
export const PLUMP_DIAMETER_TO_WIDTH_RATIO = 0.58;
export const STANDARD_ASPECT_RATIO = 0.74;
export const STANDARD_LOOP_LENGTH_RATIO = 8.07;
export const PLUMP_LOOP_LENGTH_RATIO = 7.52;

export const DEFAULT_STANDARD_COMPRESSIBILITY = 0.35;
export const DEFAULT_PLUMP_COMPRESSIBILITY = 0.82;
export const DEFAULT_ELASTICITY = 0.72;

export type FiberType =
  | "wool"
  | "acrylic"
  | "cotton"
  | "alpaca"
  | "mohair"
  | "linen"
  | "silk"
  | "nylon";

export type SpinningStyle = "crisp" | "standard" | "bulky";
export type GradientRepeatMode = "cycle" | "ping_pong" | "clamp";

export interface SimpleStyleSpec {
  readonly fill_ratio: number;
  readonly compressibility: number;
  readonly elasticity: number;
  readonly plump: boolean;
}

export const SIMPLE_STYLE_SPECS: Record<SpinningStyle, SimpleStyleSpec> = {
  crisp: { fill_ratio: 0.48, compressibility: 0.18, elasticity: 0.45, plump: false },
  standard: { fill_ratio: 0.52, compressibility: 0.38, elasticity: 0.72, plump: false },
  bulky: { fill_ratio: 0.58, compressibility: 0.82, elasticity: 0.80, plump: true },
};

export const FIBER_DENSITY_G_CM3: Record<FiberType, number> = {
  cotton: 1.54,
  linen: 1.50,
  silk: 1.34,
  wool: 1.31,
  alpaca: 1.31,
  mohair: 1.31,
  acrylic: 1.17,
  nylon: 1.14,
};

// (compressibility, elasticity, fuzz_density, fuzz_length_mm, roughness, sheen, twist_definition)
const FIBER_PRIORS: Record<FiberType, readonly [number, number, number, number, number, number, number]> = {
  wool: [0.45, 0.84, 0.13, 0.95, 0.78, 0.52, 0.70],
  acrylic: [0.62, 0.74, 0.14, 1.00, 0.76, 0.58, 0.62],
  cotton: [0.16, 0.20, 0.03, 0.35, 0.70, 0.38, 0.88],
  alpaca: [0.58, 0.42, 0.42, 2.10, 0.74, 0.76, 0.48],
  mohair: [0.72, 0.55, 0.86, 3.50, 0.82, 0.90, 0.32],
  linen: [0.12, 0.12, 0.04, 0.40, 0.64, 0.58, 0.86],
  silk: [0.22, 0.32, 0.02, 0.25, 0.34, 0.88, 0.82],
  nylon: [0.30, 0.72, 0.04, 0.35, 0.54, 0.72, 0.78],
};

export interface FiberBlendItem {
  readonly fiber: FiberType;
  readonly percent: number;
}

export interface LabelSpecConfig {
  readonly ball_weight_g: number;
  readonly ball_length_m: number;
  readonly fibers: readonly FiberBlendItem[];
  readonly spinning_style: SpinningStyle;
}

export interface LabelPhysicsEstimate {
  readonly tex: number;
  readonly meters_per_gram: number;
  readonly avg_fiber_density_g_cm3: number;
  readonly core_diameter_mm: number;
  readonly recommended_diameter_mm: number;
  readonly estimated_diameter_mm: number;
  readonly air_fraction: number;
  readonly air_category: "dense" | "standard" | "bulky";
  readonly fill_ratio: number;
  readonly plump: boolean;
  readonly compressibility: number;
  readonly elasticity: number;
  readonly fuzz_density: number;
  readonly fuzz_length_mm: number;
  readonly roughness: number;
  readonly sheen: number;
  readonly twist_definition: number;
  readonly recommended_stitches_per_10cm: number;
  readonly recommended_rows_per_10cm: number;
}

export interface SolidColorConfig {
  readonly pattern: "solid";
  readonly base_color: string;
  readonly variation: number;
}

export interface MelangeColorConfig {
  readonly pattern: "melange";
  readonly colors: readonly string[];
  readonly weights?: readonly number[] | null;
  readonly granularity: number;
}

export interface TweedColorConfig {
  readonly pattern: "tweed";
  readonly base_color: string;
  readonly base_variation: number;
  readonly nep_colors: readonly string[];
  readonly nep_weights?: readonly number[] | null;
  readonly nep_size_mm: number;
  readonly nep_frequency: number;
}

export interface GradientStop {
  readonly color: string;
  readonly length_m: number;
}

export interface GradientColorConfig {
  readonly pattern: "gradient";
  readonly stops: readonly GradientStop[];
  readonly transition: number;
  readonly repeat_mode: GradientRepeatMode;
  readonly start_offset: number;
  readonly variation: number;
}

export type ColorConfig =
  | SolidColorConfig
  | MelangeColorConfig
  | TweedColorConfig
  | GradientColorConfig;

export interface SlubConfig {
  readonly amplitude: number;
  readonly pitch_mm: number;
  readonly irregularity: number;
  readonly affect_physics: boolean;
}

export interface ThicknessConfig {
  readonly radius_mm: number;
  readonly plump: boolean;
  readonly compressibility: number | null;
  readonly elasticity: number | null;
  readonly slub: SlubConfig;
}

export interface AbsoluteGaugeConfig {
  readonly mode: "absolute";
  readonly stitches_per_10cm: number;
  readonly rows_per_10cm: number;
}

export interface RelativeGaugeConfig {
  readonly mode: "relative";
  readonly loop_length_ratio: number;
  readonly aspect_ratio: number;
}

export type GaugeConfig = AbsoluteGaugeConfig | RelativeGaugeConfig;

export interface NormalizedGauge {
  readonly loop_length_ratio: number;
  readonly aspect_ratio: number;
  readonly stitch_width_ratio: number;
  readonly stitch_height_ratio: number;
  readonly stitch_width_mm: number;
  readonly stitch_height_mm: number;
  readonly loop_length_mm: number;
  readonly stitches_per_10cm: number;
  readonly rows_per_10cm: number;
}

export interface FuzzConfig {
  readonly density: number;
  readonly length_mm: number;
}

export interface LusterConfig {
  readonly roughness: number;
  readonly sheen: number;
}

export interface TwistConfig {
  readonly plies: number;
  readonly pitch_mm: number;
  readonly direction: "S" | "Z";
  readonly definition: number;
}

export interface SurfaceTextureConfig {
  readonly fuzz: FuzzConfig;
  readonly luster: LusterConfig;
  readonly twist: TwistConfig;
}

export interface YarnConfig {
  readonly schema_version: 1;
  readonly name: string;
  readonly id?: string | null;
  readonly description: string;
  readonly color: ColorConfig;
  readonly thickness: ThicknessConfig;
  readonly gauge: GaugeConfig;
  readonly surface: SurfaceTextureConfig;
  readonly label_spec?: LabelSpecConfig | null;
}

export class YarnConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "YarnConfigError";
  }
}

function roundN(v: number, digits: number): number {
  const f = Math.pow(10, digits);
  return Math.round(v * f) / f;
}

export function getYarnDiameterMm(yarn: YarnConfig): number {
  return yarn.thickness.radius_mm * 2.0;
}

export function getEffectiveCompressibility(thickness: ThicknessConfig): number {
  if (thickness.compressibility !== null && thickness.compressibility !== undefined) {
    return thickness.compressibility;
  }
  return thickness.plump ? DEFAULT_PLUMP_COMPRESSIBILITY : DEFAULT_STANDARD_COMPRESSIBILITY;
}

export function getEffectiveElasticity(thickness: ThicknessConfig): number {
  if (thickness.elasticity !== null && thickness.elasticity !== undefined) {
    return thickness.elasticity;
  }
  return DEFAULT_ELASTICITY;
}

export function isSlubEnabled(slub: SlubConfig): boolean {
  return slub.amplitude > 0.0;
}

export function computeSimpleGaugeSpec(
  stitchesPer10cm: number,
  style: SpinningStyle = "standard",
): {
  diameter_mm: number;
  fill_ratio: number;
  compressibility: number;
  elasticity: number;
  plump: boolean;
} {
  if (!(stitchesPer10cm > 0)) {
    throw new YarnConfigError("stitches_per_10cm must be strictly positive.");
  }
  const spec = SIMPLE_STYLE_SPECS[style];
  const stitchWidthMm = 100.0 / stitchesPer10cm;
  const diameterMm = roundN(clamp(stitchWidthMm * spec.fill_ratio, 0.5, 12.0), 2);
  return {
    diameter_mm: diameterMm,
    fill_ratio: spec.fill_ratio,
    compressibility: spec.compressibility,
    elasticity: spec.elasticity,
    plump: spec.plump,
  };
}

export function recommendedDiameterForGauge(
  stitchesPer10cm: number,
  options: { plump?: boolean; compressibility?: number | null } = {},
): number {
  if (!(stitchesPer10cm > 0)) {
    throw new YarnConfigError("stitches_per_10cm must be strictly positive.");
  }
  const stitchWidthMm = 100.0 / stitchesPer10cm;
  let ratio: number;
  if (options.compressibility !== undefined && options.compressibility !== null) {
    const t = clamp((options.compressibility - 0.15) / 0.7, 0.0, 1.0);
    ratio = 0.48 + 0.11 * t;
  } else {
    ratio = options.plump ? PLUMP_DIAMETER_TO_WIDTH_RATIO : STANDARD_DIAMETER_TO_WIDTH_RATIO;
  }
  return roundN(stitchWidthMm * ratio, 2);
}

export function normalizeGauge(gauge: GaugeConfig, diameterMm: number): NormalizedGauge {
  if (!(diameterMm > 0)) {
    throw new YarnConfigError("diameter_mm must be strictly positive.");
  }
  if (gauge.mode === "absolute") {
    const wMm = 100.0 / gauge.stitches_per_10cm;
    const hMm = 100.0 / gauge.rows_per_10cm;
    const wHat = wMm / diameterMm;
    const hHat = hMm / diameterMm;
    const alpha = hMm / wMm;
    const lam = 2.0 * Math.hypot(hHat, 1.0) + (Math.PI / 2.0) * wHat + Math.PI / 2.0;
    return {
      loop_length_ratio: lam,
      aspect_ratio: alpha,
      stitch_width_ratio: wHat,
      stitch_height_ratio: hHat,
      stitch_width_mm: wMm,
      stitch_height_mm: hMm,
      loop_length_mm: lam * diameterMm,
      stitches_per_10cm: gauge.stitches_per_10cm,
      rows_per_10cm: gauge.rows_per_10cm,
    };
  }
  const lam = gauge.loop_length_ratio;
  const alpha = gauge.aspect_ratio;
  const c = lam - Math.PI / 2.0;
  if (c <= 2.0) {
    throw new YarnConfigError(
      `loop_length_ratio (${lam}) must exceed geometric minimum (${MIN_LOOP_LENGTH_RATIO.toFixed(4)}).`,
    );
  }
  const dTerm = c * c - 4.0;
  const disc = 16.0 * alpha * alpha * dTerm + 4.0 * Math.PI * Math.PI;
  const wHat = (2.0 * dTerm) / (Math.PI * c + Math.sqrt(disc));
  const hHat = alpha * wHat;
  const wMm = wHat * diameterMm;
  const hMm = hHat * diameterMm;
  return {
    loop_length_ratio: lam,
    aspect_ratio: alpha,
    stitch_width_ratio: wHat,
    stitch_height_ratio: hHat,
    stitch_width_mm: wMm,
    stitch_height_mm: hMm,
    loop_length_mm: lam * diameterMm,
    stitches_per_10cm: 100.0 / wMm,
    rows_per_10cm: 100.0 / hMm,
  };
}

export function getNormalizedGauge(yarn: YarnConfig): NormalizedGauge {
  return normalizeGauge(yarn.gauge, getYarnDiameterMm(yarn));
}

export function normalizeFiberBlend(fibers: readonly FiberBlendItem[]): Map<FiberType, number> {
  const totals = new Map<FiberType, number>();
  let grand = 0;
  for (const item of fibers) {
    const prev = totals.get(item.fiber) ?? 0;
    totals.set(item.fiber, prev + item.percent);
    grand += item.percent;
  }
  const out = new Map<FiberType, number>();
  for (const [k, v] of totals) {
    out.set(k, v / (grand || 1));
  }
  return out;
}

export function computeLabelPhysics(
  label: LabelSpecConfig,
  options: {
    stitches_per_10cm?: number | null;
    rows_per_10cm?: number | null;
    diameter_mm?: number | null;
  } = {},
): LabelPhysicsEstimate {
  const tex = (label.ball_weight_g / label.ball_length_m) * 1000.0;
  const mPerG = label.ball_length_m / label.ball_weight_g;
  const blend = normalizeFiberBlend(label.fibers);

  let invRho = 0;
  let fComp = 0;
  let fElas = 0;
  let fFuzzD = 0;
  let fFuzzL = 0;
  let fRough = 0;
  let fSheen = 0;
  let fTwist = 0;
  for (const [fiber, w] of blend) {
    invRho += w / FIBER_DENSITY_G_CM3[fiber];
    const p = FIBER_PRIORS[fiber];
    fComp += w * p[0];
    fElas += w * p[1];
    fFuzzD += w * p[2];
    fFuzzL += w * p[3];
    fRough += w * p[4];
    fSheen += w * p[5];
    fTwist += w * p[6];
  }
  const avgRho = 1.0 / Math.max(invRho, 1e-6);
  const dCore = 2.0 * Math.sqrt(tex / (1000.0 * Math.PI * avgRho));

  const style = label.spinning_style;
  const styleFill = { crisp: 0.48, standard: 0.52, bulky: 0.58 }[style];
  const styleDefaultLoft = { crisp: 3.5, standard: 3.85, bulky: 4.95 }[style];
  const styleMaxLoft = { crisp: 4.2, standard: 4.8, bulky: 6.0 }[style];
  const minPhysDiam = Math.max(0.5, 1.35 * dCore);

  const stsIn = options.stitches_per_10cm ?? null;
  const rowsIn = options.rows_per_10cm ?? null;
  const diamIn = options.diameter_mm ?? null;

  let wMm: number;
  let recDEff: number;
  if (stsIn !== null && stsIn > 0.0) {
    wMm = 100.0 / stsIn;
    recDEff = Math.max(minPhysDiam, Math.min(wMm * styleFill, styleMaxLoft * dCore));
  } else {
    recDEff = Math.max(minPhysDiam, dCore * styleDefaultLoft);
    wMm = recDEff / styleFill;
  }
  recDEff = roundN(clamp(recDEff, 0.5, 12.0), 2);

  let dEff: number;
  if (diamIn !== null && diamIn > 0.0) {
    dEff = roundN(clamp(Math.max(minPhysDiam, diamIn), 0.5, 12.0), 2);
    if (stsIn === null || stsIn <= 0.0) {
      wMm = dEff / styleFill;
    }
  } else {
    dEff = recDEff;
  }

  const fillRatio = dEff / Math.max(wMm, 1e-6);
  const airFraction = clamp(1.0 - Math.pow(dCore / Math.max(dEff, 1e-6), 2), 0.0, 0.99);

  const porositySignal = clamp((airFraction - 0.9) / 0.075, 0.0, 1.0);
  const styleCompBias = { crisp: -0.18, standard: 0.0, bulky: 0.24 }[style];
  const compressibility = clamp(0.55 * fComp + 0.45 * porositySignal + styleCompBias, 0.05, 0.98);

  const styleElasBias = { crisp: -0.05, standard: 0.0, bulky: 0.05 }[style];
  const elasticity = clamp(fElas + styleElasBias, 0.05, 0.98);

  const styleFuzzMul = { crisp: 0.65, standard: 1.0, bulky: 1.15 }[style];
  const styleTwistBias = { crisp: 0.08, standard: 0.0, bulky: -0.14 }[style];
  const styleRoughBias = { crisp: -0.04, standard: 0.0, bulky: 0.04 }[style];

  const fuzzDensity = clamp(fFuzzD * styleFuzzMul, 0.0, 1.0);
  const fuzzLengthMm = clamp(fFuzzL * styleFuzzMul, 0.0, 8.0);
  const roughness = clamp(fRough + styleRoughBias, 0.15, 0.98);
  const sheen = clamp(fSheen, 0.0, 1.0);
  const twistDefinition = clamp(fTwist + styleTwistBias, 0.1, 1.0);

  const plump = style === "bulky" || compressibility >= 0.65;
  let airCategory: "dense" | "standard" | "bulky";
  if (airFraction >= 0.945 || style === "bulky") airCategory = "bulky";
  else if (airFraction <= 0.92 || style === "crisp") airCategory = "dense";
  else airCategory = "standard";

  const recSts = stsIn !== null && stsIn > 0.0 ? roundN(stsIn, 1) : roundN(100.0 / wMm, 1);
  const recRows =
    rowsIn !== null && rowsIn > 0.0 ? roundN(rowsIn, 1) : roundN(recSts / STANDARD_ASPECT_RATIO, 1);

  return {
    tex: roundN(tex, 1),
    meters_per_gram: roundN(mPerG, 2),
    avg_fiber_density_g_cm3: roundN(avgRho, 3),
    core_diameter_mm: roundN(dCore, 3),
    recommended_diameter_mm: recDEff,
    estimated_diameter_mm: dEff,
    air_fraction: roundN(airFraction, 4),
    air_category: airCategory,
    fill_ratio: roundN(fillRatio, 3),
    plump,
    compressibility: roundN(compressibility, 3),
    elasticity: roundN(elasticity, 3),
    fuzz_density: roundN(fuzzDensity, 3),
    fuzz_length_mm: roundN(fuzzLengthMm, 2),
    roughness: roundN(roughness, 2),
    sheen: roundN(sheen, 2),
    twist_definition: roundN(twistDefinition, 2),
    recommended_stitches_per_10cm: recSts,
    recommended_rows_per_10cm: recRows,
  };
}

// ---------------------------------------------------------------------------
// Strict Runtime Validation & YAML Parse / Export (100% Desktop KEITO Compat)
// ---------------------------------------------------------------------------

const VALID_FIBERS = new Set<string>(Object.keys(FIBER_DENSITY_G_CM3));
const VALID_STYLES = new Set<string>(["crisp", "standard", "bulky"]);

function asRecord(val: unknown, label: string): Record<string, unknown> {
  if (!val || typeof val !== "object" || Array.isArray(val)) {
    throw new YarnConfigError(`Expected mapping for '${label}'.`);
  }
  return val as Record<string, unknown>;
}

function asPosNum(val: unknown, label: string, min = 0, max = Infinity): number {
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new YarnConfigError(`'${label}' must be a finite number.`);
  }
  if (val <= min || val > max) {
    throw new YarnConfigError(`'${label}' (${val}) out of range (${min}, ${max}].`);
  }
  return val;
}

function asRangeNum(val: unknown, label: string, min: number, max: number, fallback: number): number {
  if (val === undefined || val === null) return fallback;
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new YarnConfigError(`'${label}' must be a finite number.`);
  }
  if (val < min || val > max) {
    throw new YarnConfigError(`'${label}' (${val}) out of range [${min}, ${max}].`);
  }
  return val;
}

function validateHexStrict(val: unknown, label: string): string {
  if (typeof val !== "string" || !/^#[0-9A-Fa-f]{6}$/.test(val.trim())) {
    throw new YarnConfigError(`Invalid hex color for '${label}': ${String(val)}`);
  }
  return normalizeHex(val);
}

function parseColor(raw: unknown): ColorConfig {
  const c = asRecord(raw, "color");
  const pattern = c.pattern;
  if (pattern === "solid") {
    return {
      pattern: "solid",
      base_color: validateHexStrict(c.base_color, "color.base_color"),
      variation: asRangeNum(c.variation, "color.variation", 0.0, 0.5, 0.05),
    };
  }
  if (pattern === "melange") {
    if (!Array.isArray(c.colors) || c.colors.length < 2 || c.colors.length > 4) {
      throw new YarnConfigError("color.colors must contain 2..4 hex colors.");
    }
    const colors = c.colors.map((x, i) => validateHexStrict(x, `color.colors[${i}]`));
    let weights: number[] | null = null;
    if (c.weights !== undefined && c.weights !== null) {
      if (!Array.isArray(c.weights) || c.weights.length !== colors.length) {
        throw new YarnConfigError("color.weights length must match color.colors.");
      }
      weights = c.weights.map((w, i) => asPosNum(w, `color.weights[${i}]`));
    }
    return {
      pattern: "melange",
      colors,
      weights,
      granularity: asRangeNum(c.granularity, "color.granularity", 0.0, 1.0, 0.5),
    };
  }
  if (pattern === "tweed") {
    if (!Array.isArray(c.nep_colors) || c.nep_colors.length < 1 || c.nep_colors.length > 3) {
      throw new YarnConfigError("color.nep_colors must contain 1..3 hex colors.");
    }
    const nepColors = c.nep_colors.map((x, i) => validateHexStrict(x, `color.nep_colors[${i}]`));
    let nepWeights: number[] | null = null;
    if (c.nep_weights !== undefined && c.nep_weights !== null) {
      if (!Array.isArray(c.nep_weights) || c.nep_weights.length !== nepColors.length) {
        throw new YarnConfigError("color.nep_weights length must match color.nep_colors.");
      }
      nepWeights = c.nep_weights.map((w, i) => asPosNum(w, `color.nep_weights[${i}]`));
    }
    return {
      pattern: "tweed",
      base_color: validateHexStrict(c.base_color, "color.base_color"),
      base_variation: asRangeNum(c.base_variation, "color.base_variation", 0.0, 0.5, 0.04),
      nep_colors: nepColors,
      nep_weights: nepWeights,
      nep_size_mm:
        c.nep_size_mm === undefined ? 1.5 : asPosNum(c.nep_size_mm, "color.nep_size_mm", 0, 15.0),
      nep_frequency: asRangeNum(c.nep_frequency, "color.nep_frequency", 0.0, 1.0, 0.25),
    };
  }
  if (pattern === "gradient") {
    if (!Array.isArray(c.stops) || c.stops.length < 2 || c.stops.length > 10) {
      throw new YarnConfigError("color.stops must contain 2..10 entries.");
    }
    const stops: GradientStop[] = c.stops.map((s, i) => {
      const sr = asRecord(s, `color.stops[${i}]`);
      return {
        color: validateHexStrict(sr.color, `color.stops[${i}].color`),
        length_m: asRangeNum(sr.length_m, `color.stops[${i}].length_m`, 0.01, 2000.0, 1.0),
      };
    });
    const rm = (c.repeat_mode ?? "cycle") as GradientRepeatMode;
    if (rm !== "cycle" && rm !== "ping_pong" && rm !== "clamp") {
      throw new YarnConfigError(`Invalid color.repeat_mode '${String(rm)}'.`);
    }
    const startOffset = asRangeNum(c.start_offset, "color.start_offset", 0.0, 0.9999, 0.0);
    return {
      pattern: "gradient",
      stops,
      transition: asRangeNum(c.transition, "color.transition", 0.0, 1.0, 0.45),
      repeat_mode: rm,
      start_offset: startOffset,
      variation: asRangeNum(c.variation, "color.variation", 0.0, 0.5, 0.04),
    };
  }
  throw new YarnConfigError(`Unknown color.pattern '${String(pattern)}'.`);
}

function parseThickness(raw: unknown): ThicknessConfig {
  const t = asRecord(raw, "thickness");
  const hasRadius = t.radius_mm !== undefined && t.radius_mm !== null;
  const hasDiameter = t.diameter_mm !== undefined && t.diameter_mm !== null;
  if (hasRadius && hasDiameter) {
    throw new YarnConfigError("Specify either 'radius_mm' or 'diameter_mm', not both.");
  }
  let radiusMm: number;
  if (hasDiameter) {
    radiusMm = asPosNum(t.diameter_mm, "thickness.diameter_mm", 0, 40.0) / 2.0;
  } else if (hasRadius) {
    radiusMm = asPosNum(t.radius_mm, "thickness.radius_mm", 0, 20.0);
  } else {
    throw new YarnConfigError("thickness requires 'radius_mm' or 'diameter_mm'.");
  }
  const slubRaw = t.slub ? asRecord(t.slub, "thickness.slub") : {};
  const slubAmp = asRangeNum(slubRaw.amplitude, "thickness.slub.amplitude", 0.0, 0.8999, 0.0);
  const slub: SlubConfig = {
    amplitude: slubAmp,
    pitch_mm:
      slubRaw.pitch_mm === undefined
        ? 30.0
        : asPosNum(slubRaw.pitch_mm, "thickness.slub.pitch_mm", 0, 500.0),
    irregularity: asRangeNum(slubRaw.irregularity, "thickness.slub.irregularity", 0.0, 1.0, 0.3),
    affect_physics: Boolean(slubRaw.affect_physics ?? false),
  };
  return {
    radius_mm: radiusMm,
    plump: Boolean(t.plump ?? false),
    compressibility:
      t.compressibility === undefined || t.compressibility === null
        ? null
        : asRangeNum(t.compressibility, "thickness.compressibility", 0.0, 1.0, 0.35),
    elasticity:
      t.elasticity === undefined || t.elasticity === null
        ? null
        : asRangeNum(t.elasticity, "thickness.elasticity", 0.0, 1.0, 0.72),
    slub,
  };
}

function parseGauge(raw: unknown): GaugeConfig {
  const g = asRecord(raw, "gauge");
  if (g.mode === "absolute") {
    return {
      mode: "absolute",
      stitches_per_10cm: asPosNum(g.stitches_per_10cm, "gauge.stitches_per_10cm", 0, 200.0),
      rows_per_10cm: asPosNum(g.rows_per_10cm, "gauge.rows_per_10cm", 0, 300.0),
    };
  }
  if (g.mode === "relative") {
    return {
      mode: "relative",
      loop_length_ratio: asPosNum(g.loop_length_ratio, "gauge.loop_length_ratio", 3.6, 40.0),
      aspect_ratio:
        g.aspect_ratio === undefined
          ? 0.75
          : asPosNum(g.aspect_ratio, "gauge.aspect_ratio", 0.2, 3.0),
    };
  }
  throw new YarnConfigError(`Unknown gauge.mode '${String(g.mode)}'.`);
}

function parseSurface(raw: unknown): SurfaceTextureConfig {
  const s = raw ? asRecord(raw, "surface") : {};
  const f = s.fuzz ? asRecord(s.fuzz, "surface.fuzz") : {};
  const l = s.luster ? asRecord(s.luster, "surface.luster") : {};
  const tw = s.twist ? asRecord(s.twist, "surface.twist") : {};
  const dir = (tw.direction ?? "S") as "S" | "Z";
  if (dir !== "S" && dir !== "Z") {
    throw new YarnConfigError(`Invalid twist.direction '${String(dir)}'.`);
  }
  const plies = tw.plies === undefined ? 4 : Number(tw.plies);
  if (!Number.isInteger(plies) || plies < 1 || plies > 12) {
    throw new YarnConfigError(`Invalid twist.plies '${String(tw.plies)}'.`);
  }
  return {
    fuzz: {
      density: asRangeNum(f.density, "surface.fuzz.density", 0.0, 1.0, 0.12),
      length_mm: asRangeNum(f.length_mm, "surface.fuzz.length_mm", 0.0, 15.0, 0.9),
    },
    luster: {
      roughness: asRangeNum(l.roughness, "surface.luster.roughness", 0.0, 1.0, 0.75),
      sheen: asRangeNum(l.sheen, "surface.luster.sheen", 0.0, 1.0, 0.6),
    },
    twist: {
      plies,
      pitch_mm: tw.pitch_mm === undefined ? 8.0 : asPosNum(tw.pitch_mm, "surface.twist.pitch_mm", 0, 100.0),
      direction: dir,
      definition: asRangeNum(tw.definition, "surface.twist.definition", 0.0, 1.0, 0.6),
    },
  };
}

function parseLabelSpec(raw: unknown): LabelSpecConfig | null {
  if (raw === undefined || raw === null) return null;
  const ls = asRecord(raw, "label_spec");
  let fibers: FiberBlendItem[];
  if (Array.isArray(ls.fibers)) {
    fibers = ls.fibers.map((it, i) => {
      const r = asRecord(it, `label_spec.fibers[${i}]`);
      const fib = String(r.fiber ?? "");
      if (!VALID_FIBERS.has(fib)) {
        throw new YarnConfigError(`Unknown fiber type '${fib}'.`);
      }
      return {
        fiber: fib as FiberType,
        percent: asPosNum(r.percent, `label_spec.fibers[${i}].percent`, 0, 100.0),
      };
    });
  } else if (ls.fibers && typeof ls.fibers === "object") {
    fibers = Object.entries(ls.fibers as Record<string, unknown>)
      .filter(([, v]) => typeof v === "number" && v > 0)
      .map(([k, v]) => {
        if (!VALID_FIBERS.has(k)) throw new YarnConfigError(`Unknown fiber type '${k}'.`);
        return { fiber: k as FiberType, percent: asPosNum(v, `label_spec.fibers.${k}`, 0, 100.0) };
      });
  } else {
    throw new YarnConfigError("label_spec.fibers is required.");
  }
  if (fibers.length < 1 || fibers.length > 6) {
    throw new YarnConfigError("label_spec.fibers must have 1..6 items.");
  }
  const style = String(ls.spinning_style ?? "standard");
  if (!VALID_STYLES.has(style)) {
    throw new YarnConfigError(`Unknown spinning_style '${style}'.`);
  }
  return {
    ball_weight_g: asPosNum(ls.ball_weight_g, "label_spec.ball_weight_g", 0, 2000.0),
    ball_length_m: asPosNum(ls.ball_length_m, "label_spec.ball_length_m", 0, 10000.0),
    fibers,
    spinning_style: style as SpinningStyle,
  };
}

export function validateYarnObject(raw: unknown): YarnConfig {
  const obj = asRecord(raw, "yarn");
  const schemaVersion = obj.schema_version ?? 1;
  if (schemaVersion !== 1) {
    throw new YarnConfigError(`Unsupported schema_version: ${String(schemaVersion)}`);
  }
  const name = typeof obj.name === "string" ? obj.name.trim() : "";
  if (!name) throw new YarnConfigError("'name' must be a non-empty string.");
  const id = obj.id === undefined || obj.id === null ? null : String(obj.id);
  const description = typeof obj.description === "string" ? obj.description : "";

  const yarn: YarnConfig = {
    schema_version: 1,
    name,
    id,
    description,
    color: parseColor(obj.color),
    thickness: parseThickness(obj.thickness),
    gauge: parseGauge(obj.gauge),
    surface: parseSurface(obj.surface),
    label_spec: parseLabelSpec(obj.label_spec),
  };
  // Ensure gauge is geometrically valid against diameter
  getNormalizedGauge(yarn);
  return yarn;
}

export function parseYarnYaml(yamlText: string): YarnConfig {
  let parsed: unknown;
  try {
    parsed = YAML.parse(yamlText);
  } catch (err) {
    throw new YarnConfigError(`YAML syntax error: ${err instanceof Error ? err.message : String(err)}`);
  }
  return validateYarnObject(parsed);
}

/**
 * Serialize a YarnConfig into canonical YAML compatible with Desktop KEITO.
 */
export function exportYarnYaml(yarn: YarnConfig): string {
  const thicknessOut: Record<string, unknown> = {
    diameter_mm: roundN(yarn.thickness.radius_mm * 2.0, 4),
    plump: yarn.thickness.plump,
    slub: {
      amplitude: yarn.thickness.slub.amplitude,
      pitch_mm: yarn.thickness.slub.pitch_mm,
      irregularity: yarn.thickness.slub.irregularity,
      affect_physics: yarn.thickness.slub.affect_physics,
    },
  };
  if (yarn.thickness.compressibility !== null) {
    thicknessOut.compressibility = yarn.thickness.compressibility;
  }
  if (yarn.thickness.elasticity !== null) {
    thicknessOut.elasticity = yarn.thickness.elasticity;
  }

  const colorOut: Record<string, unknown> = { ...yarn.color };
  if (colorOut.weights === null) delete colorOut.weights;
  if (colorOut.nep_weights === null) delete colorOut.nep_weights;

  const doc: Record<string, unknown> = {
    schema_version: 1,
    name: yarn.name,
  };
  if (yarn.id) doc.id = yarn.id;
  if (yarn.description) doc.description = yarn.description;
  doc.color = colorOut;
  doc.thickness = thicknessOut;
  doc.gauge = { ...yarn.gauge };
  doc.surface = {
    fuzz: { ...yarn.surface.fuzz },
    luster: { ...yarn.surface.luster },
    twist: { ...yarn.surface.twist },
  };
  if (yarn.label_spec) {
    doc.label_spec = {
      ball_weight_g: yarn.label_spec.ball_weight_g,
      ball_length_m: yarn.label_spec.ball_length_m,
      spinning_style: yarn.label_spec.spinning_style,
      fibers: yarn.label_spec.fibers.map((f) => ({ fiber: f.fiber, percent: f.percent })),
    };
  }
  return YAML.stringify(doc, { lineWidth: 0 });
}
