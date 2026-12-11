/**
 * Pre-compiler converting `ResampledCenterline` + `YarnConfig` + `SolverConfig` into a flat,
 * zero-string, zero-object TypedArray structure (`CompiledRelaxationProblem`) suitable for both
 * Web Worker CPU execution and WebGPU storage buffer upload.
 *
 * 1:1 port of problem setup in `src/keito/solver/relax.py` (L246-252, L698-1245, L1445-1468).
 */

import {
  getEffectiveCompressibility,
  getEffectiveElasticity,
  getNormalizedGauge,
  isSlubEnabled,
  type YarnConfig,
} from "../models/yarn.ts";
import { patchToGrid, type Patch } from "../models/patch.ts";
import type { ResampledCenterline } from "../topology/resample.ts";
import {
  DEFAULT_SOLVER_CONFIG,
  QUALITY_ITERATIONS,
  type SolverConfig,
  type SolverQualityPreset,
} from "./types.ts";

export interface CompiledRelaxationProblem {
  readonly numPoints: number;
  readonly numSegments: number;
  readonly isCircular: boolean;
  readonly r0: number;
  readonly invR: number;
  readonly zContactScale: number;
  readonly exclusionArcLen: number;
  readonly neighborMargin: number;
  readonly maxDisp: number;
  readonly lrBase: number;
  readonly config: SolverConfig;

  // Core geometry & segment parameters
  readonly posInit: Float32Array; // 3 * N
  readonly restLens: Float32Array; // M
  readonly dualLens: Float32Array; // max(0, M - 1)
  readonly segColRadiiXy: Float32Array; // M
  readonly segArcMid: Float32Array; // M
  readonly isDummy: Uint8Array; // N

  // Circular ring closure stretch springs (cast-on, bind-off, crown_gather rings)
  readonly ringClosureA: Int32Array;
  readonly ringClosureB: Int32Array;
  readonly ringClosureLen: Float32Array;

  // Bidirectional distance tether springs: 0.5 * (k / r0) * (||x_a - x_b|| - dist)^2
  // Combines edge_interlock (k_edge_interlock) and crown_eyelet (k_crown_eyelet)
  readonly tetherA: Int32Array;
  readonly tetherB: Int32Array;
  readonly tetherDist: Float32Array;
  readonly tetherK: Float32Array;

  // Per-vertex diagonal anchors on disp = pos - posInit:
  // 0.5 * invR * (wX * dx^2 + wY * dy^2 + wZ * dz^2)
  readonly anchorIdx: Int32Array;
  readonly anchorWeights: Float32Array; // 3 * numAnchors (wX, wY, wZ)

  // Flat free selvedge Z=0 anchors: 0.5 * invR * (0.65 * kBlockMatZ) * z^2
  readonly freeSelvedgeIdx: Int32Array;

  // Translation-invariant bind-off Y-leveling (flat & circular):
  // 0.5 * invR * kBoLevelY * sum_i ((dy_i - mean(dy_bo))^2)  (net Y force === 0)
  readonly bindOffLevelYIdx: Int32Array;

  // Circular ring tangential & radial anchors (circ_pin + circ_cast_on):
  // 0.5 * invR * (wTang * (dx*tx + dz*tz)^2 + wRad * (sqrt(x^2 + z^2 + 1e-8) - r0_i)^2)
  readonly circRingIdx: Int32Array;
  readonly circRingTangent: Float32Array; // 2 * numCircRing (tx, tz)
  readonly circRingR0: Float32Array;
  readonly circRingWTang: Float32Array;
  readonly circRingWRad: Float32Array;

  // Crown gather radial cinch: 0.5 * invR * (beta * kCrownGather) * relu(r - targetR)^2
  readonly crownGatherIdx: Int32Array;
  readonly crownCinchTargetR: number;

  // Global centering: 0.5 * invR * (wX * mean(x)^2 + wZ * mean(z)^2)
  readonly globalCenterWeightX: number;
  readonly globalCenterWeightZ: number;

  // Flat plain-cell blocking mat & same-stitch Z flatness
  readonly numPlainCells: number;
  readonly plainPtIdx: Int32Array;
  readonly plainCellIdx: Int32Array;
  readonly plainCellCounts: Float32Array;
  readonly samePairA: Int32Array;
  readonly samePairB: Int32Array;

  // Flat in-stitch left/right 4-quadrant anti-roll
  readonly numRollCells: number;
  readonly rollLeftPt: Int32Array;
  readonly rollLeftCid: Int32Array;
  readonly rollLeftCounts: Float32Array;
  readonly rollRightPt: Int32Array;
  readonly rollRightCid: Int32Array;
  readonly rollRightCounts: Float32Array;

  // Circular BOR jogless seam leveling
  readonly numBorRows: number;
  readonly borFirstPt: Int32Array;
  readonly borFirstRid: Int32Array;
  readonly borFirstCounts: Float32Array;
  readonly borLastPt: Int32Array;
  readonly borLastRid: Int32Array;
  readonly borLastCounts: Float32Array;

  // Flat finished-edge rectangular blocking column X alignment (draw-in- & translation-invariant)
  readonly numEdgeColGroups: number;
  readonly edgeColAPt: Int32Array;
  readonly edgeColAGid: Int32Array;
  readonly edgeColACounts: Float32Array;
  readonly edgeColBPt: Int32Array;
  readonly edgeColBGid: Int32Array;
  readonly edgeColBCounts: Float32Array;
  readonly edgeColWeights: Float32Array;
}

const SHAPING_KINDS = new Set<string>([
  "bobble",
  "cable_cross",
  "float",
  "eyelet",
  "decrease_front",
  "decrease_mid",
  "decrease_back",
  "crown_gather",
  "cast_on",
  "cast_on_join",
  "bind_off",
]);

const SHAPING_SYMS = new Set<string>([
  "yo",
  "k2tog",
  "skp",
  "cdd",
  "k3tog",
  "sk2p",
  "p2tog",
  "ssp",
  "p3tog_c",
  "p3tog",
  "sssp",
  "m1r",
  "m1l",
  "m1rp",
  "m1lp",
  "m1_loop",
]);

const SHAPING_PREFIXES = ["inc_r", "inc_l", "pinc_r", "pinc_l", "inc3"];

function roundN(v: number, digits: number): number {
  const f = Math.pow(10, digits);
  return Math.round(v * f) / f;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function dist3(pts: Float64Array, a: number, b: number): number {
  const dx = pts[a * 3] - pts[b * 3];
  const dy = pts[a * 3 + 1] - pts[b * 3 + 1];
  const dz = pts[a * 3 + 2] - pts[b * 3 + 2];
  return Math.hypot(dx, dy, dz);
}

/**
 * Exact 1:1 port of Python fiber continuous physics scaling (`relax.py` L1445-1468).
 */
export function resolveSolverConfigForYarn(
  yarn: YarnConfig,
  overrides?: Partial<SolverConfig>,
  quality?: SolverQualityPreset,
): SolverConfig {
  const base: SolverConfig = {
    ...DEFAULT_SOLVER_CONFIG,
    ...(quality ? { iterations: QUALITY_ITERATIONS[quality] } : {}),
    ...overrides,
  };

  const effComp = getEffectiveCompressibility(yarn.thickness);
  const effElas = getEffectiveElasticity(yarn.thickness);
  const deltaC = effComp - 0.35;
  const deltaE = effElas - 0.72;

  if (Math.abs(deltaC) > 1e-4 || Math.abs(deltaE) > 1e-4) {
    const compScale = clamp(1.0 - 0.24 * deltaC, 0.84, 1.03);
    const kContactScale = clamp(1.0 - 0.42 * deltaC, 0.70, 1.08);
    const restScale = clamp(base.restLengthScale * (1.0 - 0.04 * deltaE), 0.86, 0.95);
    const bendScale = clamp(1.0 + 0.35 * deltaE, 0.75, 1.20);
    const matScale = clamp(1.0 - 0.22 * deltaE, 0.80, 1.20);

    return {
      ...base,
      contactCompression: roundN(clamp(base.contactCompression * compScale, 0.55, 1.05), 4),
      coreCompression: roundN(clamp(base.coreCompression * compScale, 0.45, 0.95), 4),
      kContact: roundN(base.kContact * kContactScale, 3),
      restLengthScale: roundN(restScale, 4),
      kBend: roundN(base.kBend * bendScale, 4),
      kBlockMatZ: roundN(base.kBlockMatZ * matScale, 4),
    };
  }
  return base;
}

/**
 * C^1 smooth, strictly monotonic `tanh` soft cap keeping radii below `cap` (`relax.py` L246-252).
 */
export function softCapRadii(
  radii: Float64Array | Float32Array,
  cap: number,
  kneeRatio = 0.85,
): Float32Array {
  const n = radii.length;
  const out = new Float32Array(n);
  const knee = kneeRatio * cap;
  const span = Math.max((1.0 - kneeRatio) * cap, 1e-6);
  for (let i = 0; i < n; i++) {
    const r = radii[i];
    if (r <= knee) {
      out[i] = r;
    } else {
      out[i] = knee + span * Math.tanh((r - knee) / span);
    }
  }
  return out;
}

/**
 * Compute cumulative visible arc length (in meters) directly from flat Float32Array/Float64Array.
 */
export function computeVisibleYarnLengthM(
  positions: Float32Array | Float64Array,
  isDummy: Uint8Array,
): number {
  const n = isDummy.length;
  if (n <= 1) return 0;
  let anyVisible = false;
  for (let i = 0; i < n; i++) {
    if (isDummy[i] === 0) {
      anyVisible = true;
      break;
    }
  }
  let accMm = 0;
  for (let i = 0; i < n - 1; i++) {
    if (!anyVisible || (isDummy[i] === 0 && isDummy[i + 1] === 0)) {
      const dx = positions[(i + 1) * 3] - positions[i * 3];
      const dy = positions[(i + 1) * 3 + 1] - positions[i * 3 + 1];
      const dz = positions[(i + 1) * 3 + 2] - positions[i * 3 + 2];
      accMm += Math.hypot(dx, dy, dz);
    }
  }
  return accMm / 1000.0;
}

/**
 * Compile `ResampledCenterline` + `YarnConfig` + `SolverConfig` into flat TypedArrays.
 * Note: callers passing `alreadyResolvedConfig = true` can pass an exact `SolverConfig`
 * (e.g., when testing specific weights or when `resolveSolverConfigForYarn` was already run
 * before `resampleTopology` so `restLengthScale` matches!).
 */
export function compileRelaxationProblem(
  resampled: ResampledCenterline,
  yarn: YarnConfig,
  options: {
    config?: Partial<SolverConfig>;
    quality?: SolverQualityPreset;
    alreadyResolvedConfig?: boolean;
  } = {},
): CompiledRelaxationProblem {
  const cfg = options.alreadyResolvedConfig
    ? { ...DEFAULT_SOLVER_CONFIG, ...options.config }
    : resolveSolverConfigForYarn(yarn, options.config, options.quality);

  const n = resampled.numPoints;
  const m = Math.max(0, n - 1);
  const r0 = resampled.yarnRadiusMm;
  const invR = 1.0 / r0;
  const isCircular = resampled.knittingMode === "circular";

  const posInit = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) posInit[i] = resampled.points[i];

  const restLens = new Float32Array(m);
  for (let i = 0; i < m; i++) restLens[i] = resampled.restLengths[i];

  const dualCount = Math.max(0, m - 1);
  const dualLens = new Float32Array(dualCount);
  for (let i = 0; i < dualCount; i++) {
    dualLens[i] = 0.5 * (restLens[i] + restLens[i + 1]);
  }

  const segArcMid = new Float32Array(m);
  for (let i = 0; i < m; i++) {
    segArcMid[i] = 0.5 * (resampled.arcLengths[i] + resampled.arcLengths[i + 1]);
  }

  const isDummy = new Uint8Array(resampled.isDummy);

  // Soft-capped collision radii (exact match to relax.py L704-761)
  let segColRadiiXy: Float32Array;
  let zContactScale = 1.0;

  if (isCircular) {
    const capIso = Math.min(0.205 * resampled.pitchX, 0.255 * resampled.pitchY);
    segColRadiiXy = softCapRadii(resampled.collisionRadiiMm, capIso);

    if (resampled.crownGather) {
      const courseCols = new Map<number, Set<number>>();
      for (let iPt = 0; iPt < n; iPt++) {
        const pk = resampled.pointKind[iPt];
        if (
          pk === "crown_gather" ||
          pk === "crown_gather_lead" ||
          pk === "bor_step" ||
          pk === "cast_on" ||
          pk === "cast_on_join" ||
          pk === "bind_off"
        ) {
          continue;
        }
        const pc = resampled.paddedCol[iPt];
        if (pc >= 0) {
          const pr = resampled.paddedRow[iPt];
          let set = courseCols.get(pr);
          if (!set) {
            set = new Set<number>();
            courseCols.set(pr, set);
          }
          set.add(pc);
        }
      }
      const courseN = new Map<number, number>();
      for (const [pr, cols] of courseCols) {
        courseN.set(pr, Math.max(1, cols.size));
      }
      const topRowIdx = resampled.paddedRows - 1;
      for (let s = 0; s < m; s++) {
        const pk = resampled.pointKind[s];
        if (pk === "cast_on" || pk === "cast_on_join" || pk === "bind_off") {
          continue;
        }
        const pr =
          pk === "crown_gather" || pk === "crown_gather_lead" ? topRowIdx : resampled.paddedRow[s];
        const nR = courseN.get(pr) ?? Math.max(1, resampled.origCols);
        const natCirc = Math.max(nR * resampled.pitchX, 1e-6);
        const mx = 0.5 * (resampled.points[s * 3] + resampled.points[(s + 1) * 3]);
        const mz = 0.5 * (resampled.points[s * 3 + 2] + resampled.points[(s + 1) * 3 + 2]);
        const segRInit = Math.hypot(mx, mz);
        const packI = Math.min(1.0, (2.0 * Math.PI * segRInit) / natCirc);
        const packFactor = clamp(Math.pow(packI / 0.65, 0.75), 0.36, 1.0);
        segColRadiiXy[s] = segColRadiiXy[s] * packFactor;
      }
    }
    zContactScale = 1.0;
  } else {
    const capXy = Math.min(
      cfg.maxContactXyPitchXRatio * resampled.pitchX,
      cfg.maxContactXyPitchYRatio * resampled.pitchY,
    );
    const capZ = cfg.maxContactZPitchXRatio * resampled.pitchX;
    segColRadiiXy = softCapRadii(resampled.collisionRadiiMm, capXy);
    const segColRadiiZ = softCapRadii(resampled.collisionRadiiMm, capZ);
    let sumXy = 0;
    let sumZ = 0;
    for (let i = 0; i < m; i++) {
      sumXy += segColRadiiXy[i];
      sumZ += segColRadiiZ[i];
    }
    const rXyMean = m > 0 ? sumXy / m : r0;
    const rZMean = m > 0 ? sumZ / m : r0;
    zContactScale = Math.min(1.0, rXyMean / Math.max(rZMean, 1e-6));
  }
  if (resampled.topEdge === "bind_off") {
    for (let s = 0; s < m; s++) {
      if (resampled.pointKind[s] === "bind_off" || resampled.pointKind[s + 1] === "bind_off") {
        segColRadiiXy[s] = segColRadiiXy[s] * 0.92;
      }
    }
  }

  // Accumulate per-vertex diagonal displacement anchors (wX, wY, wZ on disp = pos - posInit)
  const diagWX = new Float64Array(n);
  const diagWY = new Float64Array(n);
  const diagWZ = new Float64Array(n);

  const ringClosureAList: number[] = [];
  const ringClosureBList: number[] = [];
  const ringClosureLenList: number[] = [];

  const tetherAList: number[] = [];
  const tetherBList: number[] = [];
  const tetherDistList: number[] = [];
  const tetherKList: number[] = [];

  const circRingIdxList: number[] = [];
  const circRingTxList: number[] = [];
  const circRingTzList: number[] = [];
  const circRingR0List: number[] = [];
  const circRingWTangList: number[] = [];
  const circRingWRadList: number[] = [];

  const crownGatherIdxList: number[] = [];
  let crownCinchTargetR = 0.0;

  const borFirstPtList: number[] = [];
  const borFirstRidList: number[] = [];
  const borLastPtList: number[] = [];
  const borLastRidList: number[] = [];
  let numBorRows = 0;

  const freeSelvedgeList: number[] = [];
  const bindOffLevelYList: number[] = [];

  const edgeColAPtList: number[] = [];
  const edgeColAGidList: number[] = [];
  const edgeColBPtList: number[] = [];
  const edgeColBGidList: number[] = [];
  const edgeColWeightList: number[] = [];
  let numEdgeColGroups = 0;

  let globalCenterWeightX = 0.0;
  let globalCenterWeightZ = 0.0;

  const hasCastOn = resampled.bottomEdge === "cast_on";
  const hasBindOff = resampled.topEdge === "bind_off";

  if (isCircular) {
    globalCenterWeightX = 0.25;
    globalCenterWeightZ = 0.25;

    // Circular pin dummy ring
    for (let i = 0; i < n; i++) {
      if (resampled.isPinned[i] !== 0) {
        const px = resampled.points[i * 3];
        const pz = resampled.points[i * 3 + 2];
        const rPin = Math.hypot(px, pz);
        const theta = Math.atan2(px, pz);
        diagWY[i] += cfg.kPinY;
        circRingIdxList.push(i);
        circRingTxList.push(Math.cos(theta));
        circRingTzList.push(-Math.sin(theta));
        circRingR0List.push(rPin);
        circRingWTangList.push(0.18 * cfg.kPinY);
        circRingWRadList.push(0.02 * cfg.kPinY);
      }
    }

    // BOR jogless seam-leveling index lists (relax.py L810-851)
    const roundColsPts = new Map<number, Map<number, number[]>>();
    for (let iPt = 0; iPt < n; iPt++) {
      if (resampled.isPinned[iPt] !== 0) continue;
      const pk = resampled.pointKind[iPt];
      if (
        pk === "crown_gather" ||
        pk === "crown_gather_lead" ||
        pk === "bor_step" ||
        pk === "cast_on_join"
      ) {
        continue;
      }
      const pc = resampled.paddedCol[iPt];
      if (pc < 0) continue;
      const pr = resampled.paddedRow[iPt];
      let colMap = roundColsPts.get(pr);
      if (!colMap) {
        colMap = new Map<number, number[]>();
        roundColsPts.set(pr, colMap);
      }
      let ptsList = colMap.get(pc);
      if (!ptsList) {
        ptsList = [];
        colMap.set(pc, ptsList);
      }
      ptsList.push(iPt);
    }

    const sortedPr = Array.from(roundColsPts.keys()).sort((a, b) => a - b);
    for (const pr of sortedPr) {
      const colMap = roundColsPts.get(pr)!;
      if (colMap.size < 2) continue;
      let cMin = Infinity;
      let cMax = -Infinity;
      for (const c of colMap.keys()) {
        if (c < cMin) cMin = c;
        if (c > cMax) cMax = c;
      }
      for (const idxP of colMap.get(cMin)!) {
        borFirstPtList.push(idxP);
        borFirstRidList.push(numBorRows);
      }
      for (const idxP of colMap.get(cMax)!) {
        borLastPtList.push(idxP);
        borLastRidList.push(numBorRows);
      }
      numBorRows++;
    }

    // Crown gather drawstring + bidirectional eyelets (relax.py L852-913)
    if (resampled.crownGather) {
      const gatherByCol = new Map<number, number>();
      const topRowIdx = resampled.paddedRows - 1;
      const topStitchPts = new Map<number, number[]>();

      for (let iPt = 0; iPt < n; iPt++) {
        const pk = resampled.pointKind[iPt];
        if (pk === "crown_gather") {
          crownGatherIdxList.push(iPt);
        }
        const pc = resampled.paddedCol[iPt];
        if (pc < 0) continue;
        if (pk === "crown_gather") {
          if (!gatherByCol.has(pc)) {
            gatherByCol.set(pc, iPt);
          }
        } else if (
          resampled.paddedRow[iPt] === topRowIdx &&
          pk !== "crown_gather_lead" &&
          pk !== "bor_step" &&
          pk !== "float"
        ) {
          let list = topStitchPts.get(pc);
          if (!list) {
            list = [];
            topStitchPts.set(pc, list);
          }
          list.push(iPt);
        }
      }

      const sortedCols = Array.from(gatherByCol.keys()).sort((a, b) => a - b);
      for (const colK of sortedCols) {
        const gIdx = gatherByCol.get(colK)!;
        const sPts = topStitchPts.get(colK);
        if (!sPts || sPts.length === 0) continue;
        const lo = Math.floor(sPts.length / 4);
        const hi = Math.max(lo + 1, Math.floor((3 * sPts.length) / 4));
        let bestIdx = sPts[lo];
        let bestD = Infinity;
        for (let k = lo; k < hi; k++) {
          const d = dist3(resampled.points, sPts[k], gIdx);
          if (d < bestD) {
            bestD = d;
            bestIdx = sPts[k];
          }
        }
        tetherAList.push(bestIdx);
        tetherBList.push(gIdx);
        tetherDistList.push(clamp(bestD, 0.45 * r0, 1.45 * r0));
        tetherKList.push(cfg.kCrownEyelet);
      }

      if (sortedCols.length >= 2) {
        crownCinchTargetR = Math.max(1.65 * r0, 0.055 * sortedCols.length * r0);
        const firstIdx = gatherByCol.get(sortedCols[0])!;
        const lastIdx = gatherByCol.get(sortedCols[sortedCols.length - 1])!;
        const dRingInit = dist3(resampled.points, lastIdx, firstIdx);
        ringClosureAList.push(firstIdx);
        ringClosureBList.push(lastIdx);
        ringClosureLenList.push(Math.max(0.25 * r0, 0.90 * dRingInit));
      }
    }
  } else {
    // Flat mode pin & dummy masks (relax.py L773-777, L490-510)
    const lastRow = resampled.paddedRows - 1;
    const lastCol = resampled.paddedCols - 1;
    for (let i = 0; i < n; i++) {
      const pinned = resampled.isPinned[i] !== 0;
      const dummy = resampled.isDummy[i] !== 0;
      const pr = resampled.paddedRow[i];
      const pc = resampled.paddedCol[i];

      if (pinned && (pr === 0 || pr === lastRow)) {
        diagWX[i] += 0.04 * cfg.kPinXLr;
        diagWY[i] += cfg.kPinY;
        diagWZ[i] += cfg.kPinZ;
      }
      if (pinned && (pc === 0 || pc === lastCol || pc === -1)) {
        diagWX[i] += cfg.kPinXLr;
        diagWY[i] += 0.25 * cfg.kPinY;
        diagWZ[i] += cfg.kPinZ;
      }
      if (dummy && !pinned) {
        diagWZ[i] += cfg.kInnerDummyZ;
      }
    }
  }

  // Finished cast-on / bind-off edge interlock tethers, blocking masks & circular edge rings (relax.py L926-1073)
  if (hasCastOn || hasBindOff) {
    if (hasCastOn) {
      const coByCol = new Map<number, number[]>();
      const r0ByCol = new Map<number, number[]>();
      const coAllIdx: number[] = [];

      for (let iPt = 0; iPt < n; iPt++) {
        const pk = resampled.pointKind[iPt];
        const pc = resampled.paddedCol[iPt];
        if (pk === "cast_on") {
          coAllIdx.push(iPt);
          if (pc >= 0) {
            let list = coByCol.get(pc);
            if (!list) {
              list = [];
              coByCol.set(pc, list);
            }
            list.push(iPt);
          }
        } else if (
          resampled.paddedRow[iPt] === 0 &&
          pc >= 0 &&
          pk !== "cast_on_join" &&
          pk !== "bor_step" &&
          pk !== "selvedge" &&
          pk !== "float"
        ) {
          let list = r0ByCol.get(pc);
          if (!list) {
            list = [];
            r0ByCol.set(pc, list);
          }
          list.push(iPt);
        }
      }

      const sortedCoCols = Array.from(coByCol.keys()).sort((a, b) => a - b);
      for (const colK of sortedCoCols) {
        const coPts = coByCol.get(colK)!;
        const r0Pts = r0ByCol.get(colK);
        if (!r0Pts || r0Pts.length === 0) continue;
        // Highest-Y vertex of cast-on stitch k is its upward foundation arch apex
        // cradling Row 1's V-root; pair symmetrically with both entry and exit legs.
        let coMid = coPts[0];
        let bestY = resampled.points[coMid * 3 + 1];
        for (let k = 1; k < coPts.length; k++) {
          const idx = coPts[k];
          const y = resampled.points[idx * 3 + 1];
          if (y > bestY) {
            bestY = y;
            coMid = idx;
          }
        }
        const halfR0 = Math.max(1, Math.floor(r0Pts.length / 2));
        let r0Left = r0Pts[0];
        let bestDL = Infinity;
        for (let k = 0; k < halfR0; k++) {
          const idx = r0Pts[k];
          const d = dist3(resampled.points, idx, coMid);
          if (d < bestDL) {
            bestDL = d;
            r0Left = idx;
          }
        }
        let r0Right = r0Pts[halfR0 < r0Pts.length ? halfR0 : 0];
        let bestDR = Infinity;
        for (let k = halfR0 < r0Pts.length ? halfR0 : 0; k < r0Pts.length; k++) {
          const idx = r0Pts[k];
          const d = dist3(resampled.points, idx, coMid);
          if (d < bestDR) {
            bestDR = d;
            r0Right = idx;
          }
        }
        for (const [r0Anchor, dInit] of [
          [r0Left, bestDL],
          [r0Right, bestDR],
        ] as const) {
          tetherAList.push(coMid);
          tetherBList.push(r0Anchor);
          tetherDistList.push(clamp(dInit, 0.85 * r0, 1.85 * r0));
          tetherKList.push(cfg.kEdgeInterlock);
        }
      }

      if (isCircular && coAllIdx.length > 0) {
        for (const idx of coAllIdx) {
          const px = resampled.points[idx * 3];
          const pz = resampled.points[idx * 3 + 2];
          const rCo = Math.hypot(px, pz);
          const theta = Math.atan2(px, pz);
          diagWY[idx] += 0.75 * cfg.kPinY;
          circRingIdxList.push(idx);
          circRingTxList.push(Math.cos(theta));
          circRingTzList.push(-Math.sin(theta));
          circRingR0List.push(rCo);
          circRingWTangList.push(0.14 * cfg.kPinY);
          circRingWRadList.push(0.015 * cfg.kPinY);
        }
        if (coAllIdx.length >= 2) {
          const dClose = dist3(resampled.points, coAllIdx[coAllIdx.length - 1], coAllIdx[0]);
          ringClosureAList.push(coAllIdx[0]);
          ringClosureBList.push(coAllIdx[coAllIdx.length - 1]);
          ringClosureLenList.push(Math.max(0.30 * r0, 0.94 * dClose));
        }
      }
    }

    if (hasBindOff) {
      const boByCol = new Map<number, number[]>();
      const topByCol = new Map<number, number[]>();
      const boAllIdx: number[] = [];
      const topPr = resampled.paddedRows - 1;

      for (let iPt = 0; iPt < n; iPt++) {
        const pk = resampled.pointKind[iPt];
        const pc = resampled.paddedCol[iPt];
        if (pk === "bind_off") {
          boAllIdx.push(iPt);
          if (pc >= 0) {
            let list = boByCol.get(pc);
            if (!list) {
              list = [];
              boByCol.set(pc, list);
            }
            list.push(iPt);
          }
        } else if (
          resampled.paddedRow[iPt] === topPr &&
          pc >= 0 &&
          pk !== "bor_step" &&
          pk !== "selvedge" &&
          pk !== "float"
        ) {
          let list = topByCol.get(pc);
          if (!list) {
            list = [];
            topByCol.set(pc, list);
          }
          list.push(iPt);
        }
      }

      let rXySumBo = 0;
      for (let s = 0; s < m; s++) rXySumBo += segColRadiiXy[s];
      const rXyMeanBo = m > 0 ? rXySumBo / m : r0;
      const dCoreXyBo = 2.0 * cfg.coreCompression * cfg.betaEnd * rXyMeanBo;
      const boInterlockMin = Math.max(1.12 * r0, 0.88 * dCoreXyBo);
      const boInterlockMax = 1.85 * r0;

      const sortedBoCols = Array.from(boByCol.keys()).sort((a, b) => a - b);
      for (const colK of sortedBoCols) {
        const boPts = boByCol.get(colK)!;
        const topPts = topByCol.get(colK);
        if (!topPts || topPts.length === 0) continue;
        const loT = Math.floor(topPts.length / 4);
        const hiT = Math.max(loT + 1, Math.floor((3 * topPts.length) / 4));
        let cAnchor = topPts[loT];
        let bestY = resampled.points[cAnchor * 3 + 1];
        for (let k = loT + 1; k < hiT; k++) {
          const yk = resampled.points[topPts[k] * 3 + 1];
          if (yk > bestY) {
            bestY = yk;
            cAnchor = topPts[k];
          }
        }
        const nBoK = boPts.length;
        const inEnd = Math.max(1, Math.floor(nBoK / 3));
        const outStart = Math.min(nBoK - 1, Math.floor((2 * nBoK) / 3));
        let boIn = boPts[0];
        let bestInD = dist3(resampled.points, boIn, cAnchor);
        for (let k = 1; k < inEnd; k++) {
          const d = dist3(resampled.points, boPts[k], cAnchor);
          if (d < bestInD) {
            bestInD = d;
            boIn = boPts[k];
          }
        }
        let boOut = boPts[outStart];
        let bestOutD = dist3(resampled.points, boOut, cAnchor);
        for (let k = outStart + 1; k < nBoK; k++) {
          const d = dist3(resampled.points, boPts[k], cAnchor);
          if (d < bestOutD) {
            bestOutD = d;
            boOut = boPts[k];
          }
        }
        tetherAList.push(cAnchor);
        tetherBList.push(boIn);
        tetherDistList.push(clamp(bestInD, boInterlockMin, boInterlockMax));
        tetherKList.push(cfg.kEdgeInterlock);

        tetherAList.push(cAnchor);
        tetherBList.push(boOut);
        tetherDistList.push(clamp(bestOutD, boInterlockMin, boInterlockMax));
        tetherKList.push(cfg.kEdgeInterlock);
      }

      if (boAllIdx.length > 0) {
        for (const idx of boAllIdx) {
          bindOffLevelYList.push(idx);
        }
        if (isCircular && boAllIdx.length >= 2) {
          const dClose = dist3(resampled.points, boAllIdx[boAllIdx.length - 1], boAllIdx[0]);
          ringClosureAList.push(boAllIdx[0]);
          ringClosureBList.push(boAllIdx[boAllIdx.length - 1]);
          ringClosureLenList.push(Math.max(1.05 * r0, 0.94 * dClose));
        }
      }
    }

    if (!isCircular) {
      let anyFinished = false;
      for (let i = 0; i < n; i++) {
        const pk = resampled.pointKind[i];
        if (pk === "cast_on" || pk === "cast_on_join" || pk === "bind_off") {
          diagWY[i] += (pk === "bind_off" ? 0.02 : 1.0) * cfg.kEdgeY;
          diagWZ[i] += (pk === "bind_off" || pk === "cast_on" ? 0.06 : 0.15) * cfg.kEdgeZ;
          anyFinished = true;
        }
        if (pk === "selvedge" && resampled.isPinned[i] === 0) {
          freeSelvedgeList.push(i);
        }
      }
      if (anyFinished) {
        globalCenterWeightX = 0.25;
      }

      // Rectangular wet-blocking column alignment for constant-width flat finished pieces
      if (resampled.origRows >= 4) {
        const midPr = resampled.padBottom + Math.floor(resampled.origRows / 2);
        const rowColPts = new Map<number, Map<number, number[]>>();
        for (let iPt = 0; iPt < n; iPt++) {
          if (resampled.isDummy[iPt] !== 0) continue;
          const pk = resampled.pointKind[iPt];
          const pc = resampled.paddedCol[iPt];
          if (pc < 0) continue;
          if (
            pk === "cast_on" ||
            pk === "bind_off" ||
            pk === "selvedge" ||
            pk === "bor_step" ||
            pk === "cast_on_join"
          ) {
            continue;
          }
          const pr = resampled.paddedRow[iPt];
          let colMap = rowColPts.get(pr);
          if (!colMap) {
            colMap = new Map<number, number[]>();
            rowColPts.set(pr, colMap);
          }
          let list = colMap.get(pc);
          if (!list) {
            list = [];
            colMap.set(pc, list);
          }
          list.push(iPt);
        }

        const refMap = rowColPts.get(midPr);
        if (refMap && refMap.size >= 2) {
          const refCols = [...refMap.keys()].sort((a, b) => a - b);
          const sameColSet = (mMap: Map<number, number[]> | undefined): boolean => {
            if (!mMap || mMap.size !== refCols.length) return false;
            for (const c of refCols) {
              if (!mMap.has(c)) return false;
            }
            return true;
          };
          const addColPairs = (srcMap: Map<number, number[]> | undefined, kW: number) => {
            if (!sameColSet(srcMap)) return;
            for (const c of refCols) {
              const aList = srcMap!.get(c)!;
              const bList = refMap.get(c)!;
              if (aList.length === 0 || bList.length === 0) continue;
              for (const idxA of aList) {
                edgeColAPtList.push(idxA);
                edgeColAGidList.push(numEdgeColGroups);
              }
              for (const idxB of bList) {
                edgeColBPtList.push(idxB);
                edgeColBGidList.push(numEdgeColGroups);
              }
              edgeColWeightList.push(kW);
              numEdgeColGroups++;
            }
          };

          if (hasCastOn) {
            const rBot = resampled.padBottom;
            addColPairs(rowColPts.get(rBot), 48.0);
            if (rBot + 1 < midPr) {
              addColPairs(rowColPts.get(rBot + 1), 24.0);
            }
          }
          if (hasBindOff) {
            const rTop = resampled.padBottom + resampled.origRows - 1;
            addColPairs(rowColPts.get(rTop), 64.0);
            if (rTop - 1 > midPr) {
              addColPairs(rowColPts.get(rTop - 1), 36.0);
            }
          }
        }
      }
    }
  }

  // Flat plain-cell blocking mat & same-stitch flatness + 4-quadrant anti-roll (relax.py L1107-1235)
  const cellToId = new Map<string, number>();
  const cellCoords: Array<[number, number]> = [];
  const plainPtList: number[] = [];
  const plainCellList: number[] = [];
  const sameAList: number[] = [];
  const sameBList: number[] = [];

  const rollToId = new Map<string, number>();
  const rollLPts: number[] = [];
  const rollLCids: number[] = [];
  const rollRPts: number[] = [];
  const rollRCids: number[] = [];

  if (!isCircular) {
    const cableOrBobbleCells = new Set<string>();
    const twistedCells = new Set<string>();
    const paddedSign = new Map<string, number>();
    const cellXSum = new Map<string, number>();
    const cellYSum = new Map<string, number>();
    const cellXCnt = new Map<string, number>();

    for (let idx = 0; idx < n; idx++) {
      const pc = resampled.paddedCol[idx];
      if (pc < 0) continue;
      const pr = resampled.paddedRow[idx];
      const key = `${pr},${pc}`;
      const sym = resampled.symbol[idx];
      const pk = resampled.pointKind[idx];
      if (
        resampled.cableLayer[idx] !== null ||
        SHAPING_KINDS.has(pk) ||
        SHAPING_SYMS.has(sym) ||
        SHAPING_PREFIXES.some((p) => sym.startsWith(p))
      ) {
        cableOrBobbleCells.add(key);
      }
      if (sym === "kt" || sym === "pt") {
        twistedCells.add(key);
      }
      if (!paddedSign.has(key)) {
        paddedSign.set(key, sym === "p" || sym === "pt" || sym === "dummy:p" ? -1 : 1);
      }
      if (resampled.isPinned[idx] === 0) {
        cellXSum.set(key, (cellXSum.get(key) ?? 0) + resampled.points[idx * 3]);
        cellYSum.set(key, (cellYSum.get(key) ?? 0) + resampled.points[idx * 3 + 1]);
        cellXCnt.set(key, (cellXCnt.get(key) ?? 0) + 1);
      }
    }

    for (let idx = 0; idx < n; idx++) {
      if (resampled.isPinned[idx] !== 0) continue;
      const pc = resampled.paddedCol[idx];
      if (pc < 0) continue;
      const pr = resampled.paddedRow[idx];
      const key = `${pr},${pc}`;
      if (cableOrBobbleCells.has(key)) continue;

      let cid = cellToId.get(key);
      if (cid === undefined) {
        cid = cellToId.size;
        cellToId.set(key, cid);
        cellCoords.push([pr, pc]);
      }
      plainPtList.push(idx);
      plainCellList.push(cid);

      const sMe = paddedSign.get(key) ?? 1;
      const leftK = `${pr},${pc - 1}`;
      const rightK = `${pr},${pc + 1}`;
      if (
        !twistedCells.has(key) &&
        !cableOrBobbleCells.has(leftK) &&
        !cableOrBobbleCells.has(rightK) &&
        paddedSign.get(leftK) === sMe &&
        paddedSign.get(rightK) === sMe
      ) {
        const cnt = Math.max(1, cellXCnt.get(key) ?? 1);
        const xc = (cellXSum.get(key) ?? 0) / cnt;
        const yc = (cellYSum.get(key) ?? 0) / cnt;
        const xVal = resampled.points[idx * 3];
        if (Math.abs(xVal - xc) <= 0.02 * resampled.pitchX) continue;
        const yVal = resampled.points[idx * 3 + 1];
        const zInitVal = resampled.points[idx * 3 + 2];
        const band = (yVal < yc ? 0 : 1) + (zInitVal >= 0.0 ? 0 : 2);
        const rkey = `${pr},${pc},${band}`;
        let rcid = rollToId.get(rkey);
        if (rcid === undefined) {
          rcid = rollToId.size;
          rollToId.set(rkey, rcid);
        }
        if (xVal < xc) {
          rollLPts.push(idx);
          rollLCids.push(rcid);
        } else {
          rollRPts.push(idx);
          rollRCids.push(rcid);
        }
      }
    }

    for (let cid = 0; cid < cellCoords.length; cid++) {
      const [pr, pc] = cellCoords[cid];
      const sMe = paddedSign.get(`${pr},${pc}`);
      const rightKey = `${pr},${pc + 1}`;
      const rightCid = cellToId.get(rightKey);
      if (rightCid !== undefined && paddedSign.get(rightKey) === sMe) {
        sameAList.push(cid);
        sameBList.push(rightCid);
      }
      const upKey = `${pr + 1},${pc}`;
      const upCid = cellToId.get(upKey);
      if (upCid !== undefined && paddedSign.get(upKey) === sMe) {
        sameAList.push(cid);
        sameBList.push(upCid);
      }
    }
  }

  // Pack sparse diagonal anchors
  const anchorIdxList: number[] = [];
  const anchorWList: number[] = [];
  for (let i = 0; i < n; i++) {
    if (diagWX[i] !== 0 || diagWY[i] !== 0 || diagWZ[i] !== 0) {
      anchorIdxList.push(i);
      anchorWList.push(diagWX[i], diagWY[i], diagWZ[i]);
    }
  }

  // Pack circular ring arrays
  const numCircRing = circRingIdxList.length;
  const circRingTangent = new Float32Array(numCircRing * 2);
  for (let i = 0; i < numCircRing; i++) {
    circRingTangent[i * 2] = circRingTxList[i];
    circRingTangent[i * 2 + 1] = circRingTzList[i];
  }

  // Compute group counts (clamped to min 1.0 matching torch.bincount(...).clamp(min=1.0))
  const numPlainCells = cellToId.size;
  const plainCellCounts = new Float32Array(numPlainCells);
  for (const cid of plainCellList) plainCellCounts[cid] += 1;
  for (let c = 0; c < numPlainCells; c++) {
    if (plainCellCounts[c] < 1) plainCellCounts[c] = 1;
  }

  const numRollCells = rollToId.size;
  const rollLeftCounts = new Float32Array(numRollCells);
  const rollRightCounts = new Float32Array(numRollCells);
  for (const rcid of rollLCids) rollLeftCounts[rcid] += 1;
  for (const rcid of rollRCids) rollRightCounts[rcid] += 1;
  for (let c = 0; c < numRollCells; c++) {
    if (rollLeftCounts[c] < 1) rollLeftCounts[c] = 1;
    if (rollRightCounts[c] < 1) rollRightCounts[c] = 1;
  }

  const borFirstCounts = new Float32Array(numBorRows);
  const borLastCounts = new Float32Array(numBorRows);
  for (const rid of borFirstRidList) borFirstCounts[rid] += 1;
  for (const rid of borLastRidList) borLastCounts[rid] += 1;
  for (let r = 0; r < numBorRows; r++) {
    if (borFirstCounts[r] < 1) borFirstCounts[r] = 1;
    if (borLastCounts[r] < 1) borLastCounts[r] = 1;
  }

  const maxDisp = cfg.maxDispRadiusScale * r0;
  let maxColR = 0;
  for (let i = 0; i < m; i++) {
    if (resampled.collisionRadiiMm[i] > maxColR) maxColR = resampled.collisionRadiiMm[i];
  }
  const neighborMargin =
    2.0 * cfg.betaEnd * cfg.contactCompression * maxColR +
    2.2 * cfg.neighborUpdateInterval * maxDisp;

  return {
    numPoints: n,
    numSegments: m,
    isCircular,
    r0,
    invR,
    zContactScale,
    exclusionArcLen: cfg.exclusionArcScale * r0,
    neighborMargin,
    maxDisp,
    lrBase: cfg.lrRadiusScale * r0,
    config: cfg,

    posInit,
    restLens,
    dualLens,
    segColRadiiXy,
    segArcMid,
    isDummy,

    ringClosureA: Int32Array.from(ringClosureAList),
    ringClosureB: Int32Array.from(ringClosureBList),
    ringClosureLen: Float32Array.from(ringClosureLenList),

    tetherA: Int32Array.from(tetherAList),
    tetherB: Int32Array.from(tetherBList),
    tetherDist: Float32Array.from(tetherDistList),
    tetherK: Float32Array.from(tetherKList),

    anchorIdx: Int32Array.from(anchorIdxList),
    anchorWeights: Float32Array.from(anchorWList),

    freeSelvedgeIdx: Int32Array.from(freeSelvedgeList),
    bindOffLevelYIdx: Int32Array.from(bindOffLevelYList),

    circRingIdx: Int32Array.from(circRingIdxList),
    circRingTangent,
    circRingR0: Float32Array.from(circRingR0List),
    circRingWTang: Float32Array.from(circRingWTangList),
    circRingWRad: Float32Array.from(circRingWRadList),

    crownGatherIdx: Int32Array.from(crownGatherIdxList),
    crownCinchTargetR,

    globalCenterWeightX,
    globalCenterWeightZ,

    numPlainCells,
    plainPtIdx: Int32Array.from(plainPtList),
    plainCellIdx: Int32Array.from(plainCellList),
    plainCellCounts,
    samePairA: Int32Array.from(sameAList),
    samePairB: Int32Array.from(sameBList),

    numRollCells,
    rollLeftPt: Int32Array.from(rollLPts),
    rollLeftCid: Int32Array.from(rollLCids),
    rollLeftCounts,
    rollRightPt: Int32Array.from(rollRPts),
    rollRightCid: Int32Array.from(rollRCids),
    rollRightCounts,

    numBorRows,
    borFirstPt: Int32Array.from(borFirstPtList),
    borFirstRid: Int32Array.from(borFirstRidList),
    borFirstCounts,
    borLastPt: Int32Array.from(borLastPtList),
    borLastRid: Int32Array.from(borLastRidList),
    borLastCounts,

    numEdgeColGroups,
    edgeColAPt: Int32Array.from(edgeColAPtList),
    edgeColAGid: Int32Array.from(edgeColAGidList),
    edgeColACounts: (() => {
      const cnt = new Float32Array(numEdgeColGroups);
      for (let k = 0; k < edgeColAGidList.length; k++) cnt[edgeColAGidList[k]] += 1.0;
      for (let g = 0; g < numEdgeColGroups; g++) if (cnt[g] < 1.0) cnt[g] = 1.0;
      return cnt;
    })(),
    edgeColBPt: Int32Array.from(edgeColBPtList),
    edgeColBGid: Int32Array.from(edgeColBGidList),
    edgeColBCounts: (() => {
      const cnt = new Float32Array(numEdgeColGroups);
      for (let k = 0; k < edgeColBGidList.length; k++) cnt[edgeColBGidList[k]] += 1.0;
      for (let g = 0; g < numEdgeColGroups; g++) if (cnt[g] < 1.0) cnt[g] = 1.0;
      return cnt;
    })(),
    edgeColWeights: Float32Array.from(edgeColWeightList),
  };
}

/**
 * Fast deterministic 64-bit FNV-1a hex hash (sync, zero crypto overhead).
 */
function fnv1a64Hex(str: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x050c5d1f;
  for (let i = 0; i < str.length; i++) {
    const ch = str.charCodeAt(i);
    h1 ^= ch & 0xff;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= (ch >>> 8) ^ (ch & 0xff);
    h2 = Math.imul(h2, 0x01000193);
  }
  return (h1 >>> 0).toString(16).padStart(8, "0") + (h2 >>> 0).toString(16).padStart(8, "0");
}

/**
 * Deterministic physics cache key covering ONLY geometry/physics-affecting parameters.
 * Changing yarn color, gradient, twist, fuzz, or luster produces the EXACT same key -> 0ms re-skin!
 */
export function computePhysicsCacheKey(
  patch: Patch,
  yarn: YarnConfig,
  quality: SolverQualityPreset,
  overrides?: Partial<SolverConfig>,
): string {
  const ng = getNormalizedGauge(yarn);
  const cfg = resolveSolverConfigForYarn(yarn, overrides, quality);
  const slubOn = isSlubEnabled(yarn.thickness.slub) && yarn.thickness.slub.affect_physics;
  const slubSig = slubOn
    ? `${yarn.thickness.slub.amplitude.toFixed(4)}|${yarn.thickness.slub.pitch_mm.toFixed(2)}|${yarn.thickness.slub.irregularity.toFixed(4)}`
    : "no-slub";

  const rowsSig = patchToGrid(patch)
    .map((r) => r.join(","))
    .join("\n");

  const payload = [
    "v9",
    patch.knittingMode,
    patch.bottomEdge,
    patch.topEdge,
    rowsSig,
    `r=${yarn.thickness.radius_mm.toFixed(4)}`,
    `g=${ng.stitch_width_mm.toFixed(4)}x${ng.stitch_height_mm.toFixed(4)}x${ng.loop_length_mm.toFixed(4)}`,
    `phys=${getEffectiveCompressibility(yarn.thickness).toFixed(4)}:${getEffectiveElasticity(yarn.thickness).toFixed(4)}:${yarn.thickness.plump ? 1 : 0}`,
    `slub=${slubSig}`,
    `q=${quality}`,
    `it=${cfg.iterations}`,
    `kc=${cfg.kContact}:${cfg.contactCompression}:${cfg.coreCompression}`,
    `kb=${cfg.kBend}:${cfg.restLengthScale}:${cfg.kBlockMatZ}`,
  ].join(";");

  return fnv1a64Hex(payload);
}

/**
 * Simple in-memory LRU cache for relaxed 3D coordinates keyed by `physicsCacheKey`.
 */
export interface CachedRelaxationEntry {
  readonly key: string;
  readonly positions: Float32Array;
  readonly backend: string;
  readonly iterations: number;
  readonly elapsedMs: number;
  readonly initialEnergy: number;
  readonly finalEnergy: number;
  readonly estimatedYarnLengthM: number;
}

export class RelaxationLruCache {
  private readonly maxEntries: number;
  private readonly map = new Map<string, CachedRelaxationEntry>();

  constructor(maxEntries = 16) {
    this.maxEntries = Math.max(1, maxEntries);
  }

  get(key: string): CachedRelaxationEntry | undefined {
    const found = this.map.get(key);
    if (!found) return undefined;
    // Refresh recency
    this.map.delete(key);
    this.map.set(key, found);
    return found;
  }

  set(entry: CachedRelaxationEntry): void {
    if (this.map.has(entry.key)) {
      this.map.delete(entry.key);
    }
    this.map.set(entry.key, entry);
    while (this.map.size > this.maxEntries) {
      const oldestKey = this.map.keys().next().value;
      if (oldestKey === undefined) break;
      this.map.delete(oldestKey);
    }
  }

  clear(): void {
    this.map.clear();
  }

  get size(): number {
    return this.map.size;
  }
}
