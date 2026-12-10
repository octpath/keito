/**
 * Pure deterministic logic for the 4-Card Exclusive 3-Mode Yarn Editor:
 * - Zero-drift 3-mode auto-detection (`label` | `simple` | `manual`)
 * - 1-cycle gradient stockinette swatch auto-scaling planner (`planGradientCycleSwatch`)
 * - 0ms Oklab gradient ribbon canvas renderer
 * - Japanese commercial yarn weight & fiber blend presets
 */

import {
  computeLabelPhysics,
  computeSimpleGaugeSpec,
  evaluateGradientSrgb,
  getEffectiveCompressibility,
  getEffectiveCycleLengthM,
  getEffectiveElasticity,
  getNormalizedGauge,
  getYarnDiameterMm,
  gridToCsv,
  parsePatchText,
  PLUMP_LOOP_LENGTH_RATIO,
  STANDARD_ASPECT_RATIO,
  STANDARD_LOOP_LENGTH_RATIO,
  type FiberBlendItem,
  type FiberType,
  type GradientColorConfig,
  type GradientStop,
  type LabelPhysicsEstimate,
  type Patch,
  type SpinningStyle,
  type YarnConfig,
} from "../core/index.ts";
import { createBlankGrid, MAX_CHART_COLS, MAX_CHART_ROWS } from "./chartOps.ts";

export type YarnSpecMode = "label" | "simple" | "manual";
export type ManualGaugeMode = "absolute" | "auto" | "relative";

export interface DetectedYarnMode {
  readonly specMode: YarnSpecMode;
  readonly simpleStyle: SpinningStyle;
  readonly manualGaugeMode: ManualGaugeMode;
  readonly labelOverrideDiameter: boolean;
  readonly labelPhysics: LabelPhysicsEstimate | null;
}

export const JAPANESE_WEIGHT_PRESETS: ReadonlyArray<{
  readonly id: string;
  readonly label: string;
  readonly stitches: number;
  readonly rows: number;
}> = [
  { id: "fingering", label: "中細", stitches: 26.0, rows: 35.0 },
  { id: "sport_dk", label: "合太", stitches: 22.5, rows: 30.5 },
  { id: "worsted", label: "並太", stitches: 19.0, rows: 26.0 },
  { id: "aran", label: "アラン", stitches: 16.5, rows: 22.0 },
  { id: "bulky", label: "極太", stitches: 13.5, rows: 18.0 },
];

export const FIBER_OPTIONS: ReadonlyArray<{ readonly value: FiberType; readonly label: string }> = [
  { value: "wool", label: "ウール (羊毛)" },
  { value: "acrylic", label: "アクリル" },
  { value: "cotton", label: "コットン (綿)" },
  { value: "alpaca", label: "アルパカ" },
  { value: "mohair", label: "モヘア" },
  { value: "linen", label: "リネン (麻)" },
  { value: "silk", label: "シルク (絹)" },
  { value: "nylon", label: "ナイロン" },
];

export const BLEND_PRESETS: ReadonlyArray<{
  readonly id: string;
  readonly label: string;
  readonly style: SpinningStyle;
  readonly fibers: readonly FiberBlendItem[];
}> = [
  { id: "wool100", label: "ウール100%", style: "standard", fibers: [{ fiber: "wool", percent: 100 }] },
  {
    id: "bulky_acrylic",
    label: "バルキー混",
    style: "bulky",
    fibers: [
      { fiber: "acrylic", percent: 85 },
      { fiber: "wool", percent: 15 },
    ],
  },
  { id: "cotton100", label: "コットン100%", style: "crisp", fibers: [{ fiber: "cotton", percent: 100 }] },
  {
    id: "wool_alpaca",
    label: "アルパカ混",
    style: "standard",
    fibers: [
      { fiber: "wool", percent: 70 },
      { fiber: "alpaca", percent: 30 },
    ],
  },
  {
    id: "wool_mohair",
    label: "モヘア混",
    style: "bulky",
    fibers: [
      { fiber: "wool", percent: 60 },
      { fiber: "mohair", percent: 40 },
    ],
  },
];

export const FUZZ_PRESETS = {
  clean: { label: "すっきり", density: 0.03, length_mm: 0.12 },
  wool: { label: "標準ウール", density: 0.14, length_mm: 1.1 },
  mohair: { label: "モヘア起毛", density: 0.85, length_mm: 3.4 },
} as const;

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

/**
 * Zero-drift auto-detection of which exclusive Card 3 mode (`label` / `simple` / `manual`)
 * losslessly represents a loaded `YarnConfig` without mutating any stored YAML value.
 */
export function detectYarnSpecMode(yarn: YarnConfig): DetectedYarnMode {
  const diameter = round2(getYarnDiameterMm(yarn));
  const compVal = yarn.thickness.compressibility;
  const elasVal = yarn.thickness.elasticity;
  const ng = getNormalizedGauge(yarn);
  const isAbs = yarn.gauge.mode === "absolute";
  const sts = isAbs ? yarn.gauge.stitches_per_10cm : ng.stitches_per_10cm;
  const rows = isAbs ? yarn.gauge.rows_per_10cm : ng.rows_per_10cm;

  // Determine manual gauge sub-mode
  let manualGaugeMode: ManualGaugeMode = "absolute";
  if (!isAbs) {
    const lam = yarn.gauge.loop_length_ratio;
    const asp = yarn.gauge.aspect_ratio;
    const targetAutoLam = yarn.thickness.plump ? PLUMP_LOOP_LENGTH_RATIO : STANDARD_LOOP_LENGTH_RATIO;
    if (
      (Math.abs(lam - targetAutoLam) < 0.06 || Math.abs(lam - STANDARD_LOOP_LENGTH_RATIO) < 0.06) &&
      Math.abs(asp - STANDARD_ASPECT_RATIO) < 0.03
    ) {
      manualGaugeMode = "auto";
    } else {
      manualGaugeMode = "relative";
    }
  }

  // 1. If `label_spec` exists -> strictly `label` mode
  if (yarn.label_spec) {
    const est = computeLabelPhysics(yarn.label_spec, {
      stitches_per_10cm: sts,
      rows_per_10cm: rows,
      diameter_mm: diameter,
    });
    const overridden = Math.abs(diameter - est.recommended_diameter_mm) > 0.025;
    return {
      specMode: "label",
      simpleStyle: yarn.label_spec.spinning_style,
      manualGaugeMode,
      labelOverrideDiameter: overridden,
      labelPhysics: est,
    };
  }

  // 2. If absolute gauge matches one of the 3 simple presets within tolerance -> `simple` mode
  if (isAbs && compVal !== null && compVal !== undefined && elasVal !== null && elasVal !== undefined) {
    for (const style of ["crisp", "standard", "bulky"] as const) {
      const spec = computeSimpleGaugeSpec(sts, style);
      if (
        Math.abs(diameter - spec.diameter_mm) <= 0.015 &&
        Math.abs(compVal - spec.compressibility) <= 0.015 &&
        Math.abs(elasVal - spec.elasticity) <= 0.015
      ) {
        return {
          specMode: "simple",
          simpleStyle: style,
          manualGaugeMode,
          labelOverrideDiameter: false,
          labelPhysics: null,
        };
      }
    }
  }

  // 3. Otherwise -> `manual` mode (preserves exact YAML diameter, gauge, and mechanics with zero drift!)
  const effComp = getEffectiveCompressibility(yarn.thickness);
  const effElas = getEffectiveElasticity(yarn.thickness);
  const guessStyle: SpinningStyle =
    effComp >= 0.65 ? "bulky" : effComp <= 0.25 && effElas <= 0.55 ? "crisp" : "standard";

  return {
    specMode: "manual",
    simpleStyle: guessStyle,
    manualGaugeMode,
    labelOverrideDiameter: false,
    labelPhysics: null,
  };
}

export interface GradientCyclePlan {
  readonly actualCycleLengthM: number;
  readonly targetYarnLengthM: number;
  readonly scaleDenominator: number;
  readonly scaledCycleLengthM: number;
  readonly scaledTargetLengthM: number;
  readonly stitchLengthMm: number;
  readonly estimatedStitchesNeeded: number;
  readonly cols: number;
  readonly rows: number;
  readonly clippedToMax: boolean;
  readonly summaryLabel: string;
  readonly previewYarn: YarnConfig;
  readonly previewPatch: Patch;
}

const AUTO_GRADIENT_MAX_STITCHES = 1200;
const AUTO_GRADIENT_MAX_COLS = 44;
const AUTO_GRADIENT_MAX_ROWS = 32;
const AUTO_GRADIENT_MIN_COLS = 12;
const AUTO_GRADIENT_MIN_ROWS = 10;
const CLEAN_SCALE_DIVISORS = [1, 2, 5, 10, 20, 50, 100, 200, 500] as const;

/**
 * 1:1 TypeScript port of `plan_gradient_cycle_swatch` (`src/keito/services/swatch_service.py`).
 * Never mutates the original `yarn`; returns a scaled preview yarn + temporary stockinette patch
 * so even 375m long-pitch cake yarns preview smoothly in seconds.
 */
export function planGradientCycleSwatch(
  yarn: YarnConfig,
  scaleMode: "auto" | number = "auto",
): GradientCyclePlan {
  if (yarn.color.pattern !== "gradient") {
    throw new Error("1サイクルプレビューは段染め・グラデーション糸のみ対応しています。");
  }
  const colorCfg = yarn.color;
  const ng = getNormalizedGauge(yarn);
  const stitchLenMm = Math.max(ng.loop_length_mm, 1.0);
  const actualCycleM = getEffectiveCycleLengthM(colorCfg);
  const cycleMult = colorCfg.repeat_mode === "clamp" ? 1.0 : 1.08;
  const targetM = actualCycleM * cycleMult;

  const isAuto = scaleMode === "auto";
  let scaleDenom: number;
  if (isAuto) {
    scaleDenom = CLEAN_SCALE_DIVISORS[CLEAN_SCALE_DIVISORS.length - 1];
    let found = false;
    for (const d of CLEAN_SCALE_DIVISORS) {
      const stsNeeded = Math.ceil(((targetM * 1000.0) / d) / stitchLenMm);
      if (stsNeeded <= AUTO_GRADIENT_MAX_STITCHES) {
        scaleDenom = d;
        found = true;
        break;
      }
    }
    if (!found) {
      scaleDenom = Math.max(
        1,
        Math.ceil((targetM * 1000.0) / (AUTO_GRADIENT_MAX_STITCHES * stitchLenMm)),
      );
    }
  } else {
    scaleDenom = Math.max(1, Math.min(1000, Math.round(scaleMode)));
  }

  const scaledCycleM = actualCycleM / scaleDenom;
  const scaledTargetM = targetM / scaleDenom;
  const estStitches = Math.max(
    AUTO_GRADIENT_MIN_COLS * AUTO_GRADIENT_MIN_ROWS,
    Math.ceil((scaledTargetM * 1000.0) / stitchLenMm),
  );

  let cols: number;
  let rows: number;
  let clipped = false;
  const rawCols = Math.round(Math.sqrt(estStitches * 1.25));

  if (isAuto) {
    cols = Math.max(AUTO_GRADIENT_MIN_COLS, Math.min(AUTO_GRADIENT_MAX_COLS, rawCols));
    rows = Math.max(AUTO_GRADIENT_MIN_ROWS, Math.ceil(estStitches / cols));
    if (rows > AUTO_GRADIENT_MAX_ROWS) {
      rows = AUTO_GRADIENT_MAX_ROWS;
      cols = Math.max(AUTO_GRADIENT_MIN_COLS, Math.min(AUTO_GRADIENT_MAX_COLS, Math.ceil(estStitches / rows)));
    }
  } else {
    cols = Math.max(AUTO_GRADIENT_MIN_COLS, Math.min(MAX_CHART_COLS, rawCols));
    rows = Math.max(AUTO_GRADIENT_MIN_ROWS, Math.ceil(estStitches / cols));
    if (rows > MAX_CHART_ROWS) {
      cols = MAX_CHART_COLS;
      rows = MAX_CHART_ROWS;
      clipped = true;
    }
  }

  let previewYarn: YarnConfig;
  if (scaleDenom === 1) {
    previewYarn = yarn;
  } else {
    const scaledStops: GradientStop[] = colorCfg.stops.map((s) => ({
      color: s.color,
      length_m: Math.max(0.01, Math.round((s.length_m / scaleDenom) * 10000) / 10000),
    }));
    previewYarn = {
      ...yarn,
      color: {
        ...colorCfg,
        stops: scaledStops,
      },
    };
  }

  const stockCsv = gridToCsv(createBlankGrid(rows, cols, "k"), {
    name: `${yarn.name} 1サイクル (${cols}×${rows})`,
    knittingMode: "flat",
    bottomEdge: "open",
    topEdge: "open",
  });
  const previewPatch = parsePatchText(stockCsv);

  const scaleTag = scaleDenom === 1 ? "実寸 1/1" : `1/${scaleDenom} 縮小`;
  const summaryLabel = `${scaleTag} · ${cols}目×${rows}段 (1サイクル ${actualCycleM.toFixed(1)}m → 表示 ${scaledCycleM.toFixed(1)}m)`;

  return {
    actualCycleLengthM: actualCycleM,
    targetYarnLengthM: targetM,
    scaleDenominator: scaleDenom,
    scaledCycleLengthM: scaledCycleM,
    scaledTargetLengthM: scaledTargetM,
    stitchLengthMm: stitchLenMm,
    estimatedStitchesNeeded: estStitches,
    cols,
    rows,
    clippedToMax: clipped,
    summaryLabel,
    previewYarn,
    previewPatch,
  };
}

/**
 * Draw a crisp 0ms Oklab gradient color ribbon onto a `<canvas>`.
 */
export function drawGradientRibbon(canvas: HTMLCanvasElement, colorCfg: GradientColorConfig): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = Math.max(60, canvas.width || 300);
  const h = Math.max(12, canvas.height || 24);
  const cycleMm = Math.max(getEffectiveCycleLengthM(colorCfg) * 1000.0, 10.0);
  const arcs = new Float64Array(w);
  for (let x = 0; x < w; x++) {
    arcs[x] = ((x + 0.5) / w) * cycleMm;
  }
  const srgb = evaluateGradientSrgb(arcs, colorCfg);
  const img = ctx.createImageData(w, h);
  const data = img.data;
  for (let x = 0; x < w; x++) {
    const r = Math.round(srgb[x * 3] * 255);
    const g = Math.round(srgb[x * 3 + 1] * 255);
    const b = Math.round(srgb[x * 3 + 2] * 255);
    for (let y = 0; y < h; y++) {
      const o = (y * w + x) * 4;
      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
      data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
