/**
 * Arc-length uniform resampling, slub radius profile, rest-length calibration, and
 * visible yarn length computation.
 * 1:1 TypeScript port of `src/keito/solver/resample.py` & `compute_visible_arc_lengths_mm`.
 */

import { clamp } from "../models/color.ts";
import type { CableDirection, CableLayer } from "../models/jisSymbols.ts";
import type { BottomEdgeMode, KnittingMode, TopEdgeMode } from "../models/patch.ts";
import { getNormalizedGauge, isSlubEnabled, type YarnConfig } from "../models/yarn.ts";
import type { BobbleMarker, YarnTopology } from "./types.ts";

export interface ResampledCenterline {
  readonly numPoints: number;
  readonly points: Float64Array; // flat (3 * N)
  readonly arcLengths: Float64Array; // (N) cumulative initial arc length (mm)
  readonly visibleArcLengths: Float64Array; // (N) cumulative visible (isDummy == 0) arc length (mm)
  readonly estimatedYarnLengthM: number;
  readonly restLengths: Float64Array; // (N - 1) target rest length (mm)
  readonly radiiMm: Float64Array; // (N) local visual/slub radius (mm)
  readonly collisionRadiiMm: Float64Array; // (N - 1) per-segment collision radius (mm)
  readonly isDummy: Uint8Array;
  readonly isPinned: Uint8Array;
  readonly paddedRow: Int32Array;
  readonly paddedCol: Int32Array;
  readonly patchRow: Int32Array;
  readonly patchCol: Int32Array;
  readonly symbol: readonly string[];
  readonly pointKind: readonly string[];
  readonly cableLayer: readonly (CableLayer | null)[];
  readonly cableDirection: readonly (CableDirection | null)[];
  readonly bobbleMarkers: readonly BobbleMarker[];

  readonly origRows: number;
  readonly origCols: number;
  readonly paddedRows: number;
  readonly paddedCols: number;
  readonly padLeft: number;
  readonly padRight: number;
  readonly padBottom: number;
  readonly padTop: number;
  readonly pitchX: number;
  readonly pitchY: number;
  readonly depthZ: number;
  readonly yarnRadiusMm: number;
  readonly patchName: string | null;
  readonly yarnName: string | null;
  readonly knittingMode: KnittingMode;
  readonly bottomEdge: BottomEdgeMode;
  readonly topEdge: TopEdgeMode;
  readonly crownGather: boolean;
}

export interface ResampleOptions {
  readonly spacingRadiusScale?: number;
  readonly restLengthScale?: number;
  readonly cableExtraSlackPerCol?: number;
}

export function computeSlubRadii(arcLengthsMm: Float64Array, yarn: YarnConfig): Float64Array {
  const n = arcLengthsMm.length;
  const r0 = yarn.thickness.radius_mm;
  const slub = yarn.thickness.slub;
  const out = new Float64Array(n);
  if (!isSlubEnabled(slub)) {
    out.fill(r0);
    return out;
  }
  const pitch = slub.pitch_mm;
  const irreg = slub.irregularity;
  const twoPi = 2.0 * Math.PI;
  const peak = Math.max(1.0 + 0.8 * irreg, 1e-6);
  for (let i = 0; i < n; i++) {
    const s = arcLengthsMm[i];
    const wave =
      Math.sin((twoPi * s) / pitch) +
      0.5 * irreg * Math.sin((twoPi * s) / (0.61803398875 * pitch) + 1.3) +
      0.3 * irreg * Math.cos((twoPi * s) / (1.73205080757 * pitch) + 2.7);
    const r = r0 * (1.0 + slub.amplitude * (wave / peak));
    out[i] = clamp(r, 0.25 * r0, 2.5 * r0);
  }
  return out;
}

export function computeVisibleArcLengthsMm(
  points: Float64Array | Float32Array,
  isDummy: Uint8Array,
): Float64Array {
  const n = Math.floor(points.length / 3);
  const out = new Float64Array(n);
  if (n <= 1) return out;

  let anyVisible = false;
  for (let i = 0; i < n - 1; i++) {
    if (isDummy[i] === 0 && isDummy[i + 1] === 0) {
      anyVisible = true;
      break;
    }
  }
  let acc = 0.0;
  for (let i = 0; i < n - 1; i++) {
    const dx = points[(i + 1) * 3] - points[i * 3];
    const dy = points[(i + 1) * 3 + 1] - points[i * 3 + 1];
    const dz = points[(i + 1) * 3 + 2] - points[i * 3 + 2];
    const segLen = Math.hypot(dx, dy, dz);
    if (!anyVisible || (isDummy[i] === 0 && isDummy[i + 1] === 0)) {
      acc += segLen;
    }
    out[i + 1] = acc;
  }
  return out;
}

type SegGroupKey = string;

function makeGroupKey(kind: string, a: number, b: number): SegGroupKey {
  return `${kind}|${a}|${b}`;
}

export function resampleTopology(
  topology: YarnTopology,
  yarn: YarnConfig,
  options: ResampleOptions = {},
): ResampledCenterline {
  const spacingRadiusScale = options.spacingRadiusScale ?? 0.80;
  const restLengthScale = options.restLengthScale ?? 0.90;
  const cableExtraSlackPerCol = options.cableExtraSlackPerCol ?? 0.11;

  const ptsIn = topology.points;
  const nIn = topology.numPoints;
  const r0 = yarn.thickness.radius_mm;
  const dsTarget = spacingRadiusScale * r0;
  const loopLengthMm = getNormalizedGauge(yarn).loop_length_mm * restLengthScale;

  // Pass 1: count exact total output points so we can pre-allocate TypedArrays cleanly
  const segSubs = new Int32Array(Math.max(0, nIn - 1));
  const segLensRaw = new Float64Array(Math.max(0, nIn - 1));
  let totalOut = 1;
  for (let k = 0; k < nIn - 1; k++) {
    const dx = ptsIn[(k + 1) * 3] - ptsIn[k * 3];
    const dy = ptsIn[(k + 1) * 3 + 1] - ptsIn[k * 3 + 1];
    const dz = ptsIn[(k + 1) * 3 + 2] - ptsIn[k * 3 + 2];
    const len = Math.hypot(dx, dy, dz);
    segLensRaw[k] = len;
    const sub = Math.max(1, Math.ceil(len / Math.max(dsTarget, 1e-6)));
    segSubs[k] = sub;
    totalOut += sub;
  }

  const points = new Float64Array(totalOut * 3);
  const isDummy = new Uint8Array(totalOut);
  const isPinned = new Uint8Array(totalOut);
  const paddedRow = new Int32Array(totalOut);
  const paddedCol = new Int32Array(totalOut);
  const patchRow = new Int32Array(totalOut);
  const patchCol = new Int32Array(totalOut);
  const symbol: string[] = new Array(totalOut);
  const pointKind: string[] = new Array(totalOut);
  const cableLayer: (CableLayer | null)[] = new Array(totalOut);
  const cableDirection: (CableDirection | null)[] = new Array(totalOut);

  const numSegs = totalOut - 1;
  const segGroupKeys: SegGroupKey[] = new Array(numSegs);
  const segGroupKinds: string[] = new Array(numSegs);
  const initLens = new Float64Array(numSegs);

  let outIdx = 0;
  for (let k = 0; k < nIn - 1; k++) {
    const sub = segSubs[k];
    const segLen = segLensRaw[k];
    const subLen = segLen / sub;

    const r0Idx = topology.paddedRow[k];
    const c0Idx = topology.paddedCol[k];
    const r1Idx = topology.paddedRow[k + 1];
    const c1Idx = topology.paddedCol[k + 1];
    const kind0 = topology.pointKind[k];
    const kind1 = topology.pointKind[k + 1];

    let gKind: string;
    let gA: number;
    let gB: number;
    if (kind0 === "crown_gather" && kind1 === "crown_gather") {
      gKind = "crown_gather";
      gA = Math.max(r0Idx, r1Idx);
      gB = -2;
    } else if (kind0 === "crown_gather_lead" || kind1 === "crown_gather_lead") {
      gKind = "crown_gather_lead";
      gA = Math.max(r0Idx, r1Idx);
      gB = -3;
    } else if (kind0 === "crown_gather" || kind1 === "crown_gather") {
      gKind = "crown_gather";
      gA = Math.max(r0Idx, r1Idx);
      gB = -2;
    } else if (kind0 === "cast_on_join" || kind1 === "cast_on_join") {
      gKind = "cast_on_join";
      gA = -1;
      gB = -5;
    } else if (kind0 === "cast_on" && kind1 === "cast_on") {
      gKind = "cast_on";
      gA = -1;
      gB = c0Idx === c1Idx ? c0Idx : -5;
    } else if (kind0 === "cast_on" || kind1 === "cast_on") {
      gKind = "cast_on_join";
      gA = -1;
      gB = -5;
    } else if (kind0 === "bind_off" && kind1 === "bind_off") {
      gKind = "bind_off";
      gA = Math.max(r0Idx, r1Idx);
      gB = c0Idx === c1Idx ? c0Idx : -6;
    } else if (kind0 === "bor_step" || kind1 === "bor_step") {
      gKind = "bor_step";
      gA = Math.max(r0Idx, r1Idx);
      gB = -4;
    } else if (kind0 === "selvedge" || kind1 === "selvedge") {
      gKind = "selvedge";
      gA = Math.max(r0Idx, r1Idx);
      gB = -1;
    } else if (kind0 === "bind_off" || kind1 === "bind_off") {
      gKind = "bind_off";
      gA = Math.max(r0Idx, r1Idx);
      gB = -6;
    } else if (r0Idx === r1Idx && c0Idx === c1Idx) {
      if (kind0 === "float" || kind1 === "float") gKind = "float";
      else if (kind0 === "eyelet" || kind1 === "eyelet") gKind = "eyelet";
      else gKind = "stitch";
      gA = r0Idx;
      gB = c0Idx;
    } else {
      gKind = "sinker";
      gA = r0Idx;
      gB = Math.min(c0Idx, c1Idx);
    }
    const gKey = makeGroupKey(gKind, gA, gB);

    const isStitchFloatBridge = gKind === "sinker" && (kind0 === "float") !== (kind1 === "float");
    const stitchEnd = kind0 !== "float" ? k : k + 1;
    const isSelvedgeBridge = gKind === "selvedge" && (kind0 === "selvedge") !== (kind1 === "selvedge");
    const selvedgeEnd = kind0 === "selvedge" ? k : k + 1;
    const isBorBridge = gKind === "bor_step" && (kind0 === "bor_step") !== (kind1 === "bor_step");
    const borEnd = kind0 === "bor_step" ? k : k + 1;
    const isCastOnJoinBridge = (kind0 === "cast_on_join") !== (kind1 === "cast_on_join");
    const castOnJoinEnd = kind0 === "cast_on_join" ? k : k + 1;
    const isGatherLeadBridge = (kind0 === "crown_gather_lead") !== (kind1 === "crown_gather_lead");
    const gatherLeadEnd = kind0 === "crown_gather_lead" ? k : k + 1;
    const isGatherRingSeg = kind0 === "crown_gather" && kind1 === "crown_gather";

    const x0 = ptsIn[k * 3];
    const y0 = ptsIn[k * 3 + 1];
    const z0 = ptsIn[k * 3 + 2];
    const dx = ptsIn[(k + 1) * 3] - x0;
    const dy = ptsIn[(k + 1) * 3 + 1] - y0;
    const dz = ptsIn[(k + 1) * 3 + 2] - z0;

    for (let s = 0; s < sub; s++) {
      const t = s / sub;
      const nearest = t < 0.5 ? k : k + 1;
      let src: number;
      if (isStitchFloatBridge && s > 0) src = stitchEnd;
      else if (isSelvedgeBridge && s > 0) src = selvedgeEnd;
      else if (isBorBridge && s > 0) src = borEnd;
      else if (isCastOnJoinBridge && s > 0) src = castOnJoinEnd;
      else if (isGatherLeadBridge && s > 0) src = gatherLeadEnd;
      else if (isGatherRingSeg) src = k;
      else src = nearest;

      points[outIdx * 3] = x0 + t * dx;
      points[outIdx * 3 + 1] = y0 + t * dy;
      points[outIdx * 3 + 2] = z0 + t * dz;
      isDummy[outIdx] = topology.isDummy[src];
      isPinned[outIdx] = topology.isPinned[src];
      paddedRow[outIdx] = topology.paddedRow[src];
      paddedCol[outIdx] = topology.paddedCol[src];
      patchRow[outIdx] = topology.patchRow[src];
      patchCol[outIdx] = topology.patchCol[src];
      symbol[outIdx] = topology.symbol[src];
      pointKind[outIdx] = topology.pointKind[src];
      cableLayer[outIdx] = topology.cableLayer[src];
      cableDirection[outIdx] = topology.cableDirection[src];

      segGroupKeys[outIdx] = gKey;
      segGroupKinds[outIdx] = gKind;
      initLens[outIdx] = subLen;
      outIdx += 1;
    }
  }

  // Final endpoint
  const last = nIn - 1;
  points[outIdx * 3] = ptsIn[last * 3];
  points[outIdx * 3 + 1] = ptsIn[last * 3 + 1];
  points[outIdx * 3 + 2] = ptsIn[last * 3 + 2];
  isDummy[outIdx] = topology.isDummy[last];
  isPinned[outIdx] = topology.isPinned[last];
  paddedRow[outIdx] = topology.paddedRow[last];
  paddedCol[outIdx] = topology.paddedCol[last];
  patchRow[outIdx] = topology.patchRow[last];
  patchCol[outIdx] = topology.patchCol[last];
  symbol[outIdx] = topology.symbol[last];
  pointKind[outIdx] = topology.pointKind[last];
  cableLayer[outIdx] = topology.cableLayer[last];
  cableDirection[outIdx] = topology.cableDirection[last];

  const arcLengths = new Float64Array(totalOut);
  for (let i = 0; i < numSegs; i++) {
    arcLengths[i + 1] = arcLengths[i] + initLens[i];
  }

  const groupTotalLen = new Map<SegGroupKey, number>();
  const groupSpan = new Map<
    SegGroupKey,
    [number, number, number, number, number, number]
  >();
  const isCircular = topology.knittingMode === "circular";

  for (let i = 0; i < numSegs; i++) {
    const gKey = segGroupKeys[i];
    const gKind = segGroupKinds[i];
    groupTotalLen.set(gKey, (groupTotalLen.get(gKey) ?? 0.0) + initLens[i]);
    if (gKind === "stitch" || gKind === "eyelet") {
      const xa = points[i * 3];
      const ya = points[i * 3 + 1];
      const za = points[i * 3 + 2];
      const xb = points[(i + 1) * 3];
      const yb = points[(i + 1) * 3 + 1];
      const zb = points[(i + 1) * 3 + 2];
      const sp = groupSpan.get(gKey);
      if (!sp) {
        groupSpan.set(gKey, [
          Math.min(xa, xb),
          Math.max(xa, xb),
          Math.min(ya, yb),
          Math.max(ya, yb),
          Math.min(za, zb),
          Math.max(za, zb),
        ]);
      } else {
        sp[0] = Math.min(sp[0], xa, xb);
        sp[1] = Math.max(sp[1], xa, xb);
        sp[2] = Math.min(sp[2], ya, yb);
        sp[3] = Math.max(sp[3], ya, yb);
        sp[4] = Math.min(sp[4], za, zb);
        sp[5] = Math.max(sp[5], za, zb);
      }
    }
  }

  const nominalSinkerMm = 0.20 * topology.pitchX;
  const restLengths = new Float64Array(numSegs);

  for (let i = 0; i < numSegs; i++) {
    const gKey = segGroupKeys[i];
    const gKind = segGroupKinds[i];
    const lInit = initLens[i];
    const gTot = Math.max(groupTotalLen.get(gKey) ?? 0.0, 1e-6);

    if (gKind === "stitch" || gKind === "eyelet") {
      const sp = groupSpan.get(gKey)!;
      const horizSpan = isCircular
        ? Math.hypot(sp[1] - sp[0], sp[5] - sp[4])
        : sp[1] - sp[0];
      const colJump = Math.max(0.0, horizSpan / topology.pitchX - 0.90);
      const rowSpan = Math.max(1.0, (sp[3] - sp[2]) / topology.pitchY - 0.45);
      const baseLoop = Math.max(0.5 * loopLengthMm, loopLengthMm - nominalSinkerMm);
      const eyeletSlack = gKind === "eyelet" ? 1.12 : 1.0;
      const targetStitchLen =
        baseLoop *
        eyeletSlack *
        (1.0 +
          cableExtraSlackPerCol * Math.min(colJump, 4.0) +
          0.30 * Math.max(0.0, rowSpan - 1.0));
      let scale = targetStitchLen / gTot;
      if (isCircular && topology.crownGather) {
        scale = Math.min(scale, 0.98);
      }
      restLengths[i] = Math.max(0.15 * r0, lInit * scale);
    } else if (gKind === "sinker") {
      const targetSinker = Math.min(gTot, nominalSinkerMm);
      restLengths[i] = Math.max(0.15 * r0, lInit * (targetSinker / gTot));
    } else if (gKind === "float") {
      const targetFloat = 0.92 * topology.pitchX;
      restLengths[i] = Math.max(0.15 * r0, lInit * (targetFloat / gTot));
    } else if (gKind === "cast_on") {
      restLengths[i] = Math.max(0.18 * r0, 0.965 * lInit);
    } else if (gKind === "cast_on_join") {
      restLengths[i] = Math.max(0.18 * r0, 0.88 * lInit);
    } else if (gKind === "bind_off") {
      restLengths[i] = Math.max(0.18 * r0, 1.00 * lInit);
    } else if (gKind === "crown_gather") {
      restLengths[i] = Math.max(0.20 * r0, 0.90 * lInit);
    } else if (gKind === "crown_gather_lead") {
      restLengths[i] = Math.max(0.20 * r0, 0.96 * lInit);
    } else if (gKind === "bor_step") {
      restLengths[i] = Math.max(0.20 * r0, 1.12 * lInit);
    } else {
      const isVisSelv = isDummy[i] === 0 && isDummy[i + 1] === 0;
      const selvScale = isVisSelv ? 0.58 : 0.92;
      restLengths[i] = Math.max(0.15 * r0, selvScale * lInit);
    }
  }

  const radiiMm = computeSlubRadii(arcLengths, yarn);
  const collisionRadiiMm = new Float64Array(numSegs);
  if (yarn.thickness.slub.affect_physics && isSlubEnabled(yarn.thickness.slub)) {
    for (let i = 0; i < numSegs; i++) {
      collisionRadiiMm[i] = 0.5 * (radiiMm[i] + radiiMm[i + 1]);
    }
  } else {
    collisionRadiiMm.fill(r0);
  }

  const visibleArcLengths = computeVisibleArcLengthsMm(points, isDummy);
  const estimatedYarnLengthM = totalOut > 0 ? visibleArcLengths[totalOut - 1] / 1000.0 : 0.0;

  return {
    numPoints: totalOut,
    points,
    arcLengths,
    visibleArcLengths,
    estimatedYarnLengthM,
    restLengths,
    radiiMm,
    collisionRadiiMm,
    isDummy,
    isPinned,
    paddedRow,
    paddedCol,
    patchRow,
    patchCol,
    symbol,
    pointKind,
    cableLayer,
    cableDirection,
    bobbleMarkers: topology.bobbleMarkers,
    origRows: topology.origRows,
    origCols: topology.origCols,
    paddedRows: topology.paddedRows,
    paddedCols: topology.paddedCols,
    padLeft: topology.padLeft,
    padRight: topology.padRight,
    padBottom: topology.padBottom,
    padTop: topology.padTop,
    pitchX: topology.pitchX,
    pitchY: topology.pitchY,
    depthZ: topology.depthZ,
    yarnRadiusMm: r0,
    patchName: topology.patchName,
    yarnName: topology.yarnName,
    knittingMode: topology.knittingMode,
    bottomEdge: topology.bottomEdge,
    topEdge: topology.topEdge,
    crownGather: topology.crownGather,
  };
}
