/**
 * Exact analytical energy & gradient kernels for ALL physical relaxation terms:
 *  1. Stretch (segments + circular edge ring closures)
 *  2. Discrete elastic rod bending (tangent Jacobian projection)
 *  3. Ellipsoidal two-stage segment-to-segment contact (Envelope Theorem)
 *  4. Soft blocking boundaries (edge interlocks, eyelets, pins, circular rings,
 *     crown gather, BOR leveling, blocking mat Z, same-stitch flatness, 4-quadrant anti-roll)
 *
 * Works with both Float32Array (production) and Float64Array (central-difference gradient tests)
 * with zero per-step heap allocations via `EnergyWorkspace`.
 */

import type { CompiledRelaxationProblem } from "./compiler.ts";
import { SpatialHashGrid } from "./spatialHash.ts";

export type FloatArray = Float32Array | Float64Array;

export interface EnergyBreakdown {
  total: number;
  stretch: number;
  bend: number;
  contact: number;
  bound: number;
}

export interface EnergyTermMask {
  readonly stretch?: boolean;
  readonly bend?: boolean;
  readonly contact?: boolean;
  readonly bound?: boolean;
}

/**
 * Reusable zero-allocation scratch buffers for analytical energy + gradient passes.
 */
export class EnergyWorkspace {
  readonly segLens: Float64Array;
  readonly tangents: Float64Array; // 3 * M
  readonly gradT: Float64Array; // 3 * M
  readonly plainZMean: Float64Array;
  readonly plainZGrad: Float64Array;
  readonly rollLeftY: Float64Array;
  readonly rollLeftZ: Float64Array;
  readonly rollRightY: Float64Array;
  readonly rollRightZ: Float64Array;
  readonly borFirstY: Float64Array;
  readonly borLastY: Float64Array;
  readonly edgeColAX: Float64Array;
  readonly edgeColBX: Float64Array;

  constructor(problem: CompiledRelaxationProblem) {
    const m = problem.numSegments;
    this.segLens = new Float64Array(m);
    this.tangents = new Float64Array(m * 3);
    this.gradT = new Float64Array(m * 3);
    this.plainZMean = new Float64Array(problem.numPlainCells);
    this.plainZGrad = new Float64Array(problem.numPlainCells);
    this.rollLeftY = new Float64Array(problem.numRollCells);
    this.rollLeftZ = new Float64Array(problem.numRollCells);
    this.rollRightY = new Float64Array(problem.numRollCells);
    this.rollRightZ = new Float64Array(problem.numRollCells);
    this.borFirstY = new Float64Array(problem.numBorRows);
    this.borLastY = new Float64Array(problem.numBorRows);
    this.edgeColAX = new Float64Array(problem.numEdgeColGroups);
    this.edgeColBX = new Float64Array(problem.numEdgeColGroups);
  }
}

/**
 * Compute exact clamped closest-point parameters (s, t) in [0, 1]^2 for two 3D segments
 * P(s) = p0 + s*(p1 - p0) and Q(t) = q0 + t*(q1 - q0).
 * Writes result into outPair[0] = sc, outPair[1] = tc (zero allocation).
 */
export function closestSegmentParamsOut(
  p0x: number,
  p0y: number,
  p0z: number,
  p1x: number,
  p1y: number,
  p1z: number,
  q0x: number,
  q0y: number,
  q0z: number,
  q1x: number,
  q1y: number,
  q1z: number,
  outPair: Float64Array,
): void {
  const ux = p1x - p0x;
  const uy = p1y - p0y;
  const uz = p1z - p0z;
  const vx = q1x - q0x;
  const vy = q1y - q0y;
  const vz = q1z - q0z;
  const wx = p0x - q0x;
  const wy = p0y - q0y;
  const wz = p0z - q0z;

  const a = ux * ux + uy * uy + uz * uz;
  const b = ux * vx + uy * vy + uz * vz;
  const c = vx * vx + vy * vy + vz * vz;
  const d = ux * wx + uy * wy + uz * wz;
  const e = vx * wx + vy * wy + vz * wz;

  const eps = 1e-10;
  const denom = a * c - b * b;

  let sN: number;
  let sD: number;
  let tN: number;
  let tD: number;

  if (denom < eps) {
    sN = 0.0;
    sD = 1.0;
    tN = e;
    tD = c;
  } else {
    sN = b * e - c * d;
    sD = denom;
    tN = a * e - b * d;
    tD = denom;

    if (sN < 0.0) {
      sN = 0.0;
      tN = e;
      tD = c;
    } else if (sN > sD) {
      sN = sD;
      tN = e + b;
      tD = c;
    }
  }

  if (tN < 0.0) {
    tN = 0.0;
    const negD = -d;
    if (negD < 0.0) {
      sN = 0.0;
    } else if (negD > a) {
      sN = sD;
    } else {
      sN = negD;
      sD = a;
    }
  } else if (tN > tD) {
    tN = tD;
    const bMinusD = b - d;
    if (bMinusD < 0.0) {
      sN = 0.0;
    } else if (bMinusD > a) {
      sN = sD;
    } else {
      sN = bMinusD;
      sD = a;
    }
  }

  let sc = sD > eps ? sN / sD : 0.0;
  let tc = tD > eps ? tN / tD : 0.0;
  if (sc < 0.0) sc = 0.0;
  else if (sc > 1.0) sc = 1.0;
  if (tc < 0.0) tc = 0.0;
  else if (tc > 1.0) tc = 1.0;
  outPair[0] = sc;
  outPair[1] = tc;
}

const _stScratch = new Float64Array(2);

/**
 * Evaluate energy AND accumulate exact analytical gradients into `grad` (which is zeroed first).
 * If `grad === null`, computes energies only (useful for numerical finite-difference checks).
 */
export function evaluateEnergyAndGradient(
  problem: CompiledRelaxationProblem,
  pos: FloatArray,
  grad: FloatArray | null,
  pairI: Int32Array,
  pairJ: Int32Array,
  pairCount: number,
  beta: number,
  ws: EnergyWorkspace,
  outEnergy: EnergyBreakdown,
  termMask?: EnergyTermMask,
): void {
  const doStretch = termMask?.stretch ?? true;
  const doBend = termMask?.bend ?? true;
  const doContact = termMask?.contact ?? true;
  const doBound = termMask?.bound ?? true;

  const n = problem.numPoints;
  const m = problem.numSegments;
  const cfg = problem.config;
  const r0 = problem.r0;
  const invR = problem.invR;

  if (grad !== null) {
    grad.fill(0);
  }

  let eStretch = 0.0;
  let eBend = 0.0;
  let eContact = 0.0;
  let eBound = 0.0;

  const restLens = problem.restLens;
  const segLens = ws.segLens;
  const tangents = ws.tangents;

  // -------------------------------------------------------------------------
  // 1. Stretch energy + tangent precompute for bending
  // -------------------------------------------------------------------------
  if (doStretch || (doBend && cfg.kBend > 0.0)) {
    const kStretch = cfg.kStretch;
    for (let i = 0; i < m; i++) {
      const i3 = i * 3;
      const dx = pos[i3 + 3] - pos[i3];
      const dy = pos[i3 + 4] - pos[i3 + 1];
      const dz = pos[i3 + 5] - pos[i3 + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-10);
      const invLen = 1.0 / len;
      const tx = dx * invLen;
      const ty = dy * invLen;
      const tz = dz * invLen;

      segLens[i] = len;
      tangents[i3] = tx;
      tangents[i3 + 1] = ty;
      tangents[i3 + 2] = tz;

      if (doStretch) {
        const l0 = restLens[i];
        const err = len - l0;
        eStretch += 0.5 * kStretch * ((err * err) / l0);
        if (grad !== null) {
          const factor = kStretch * (err / l0);
          const gx = factor * tx;
          const gy = factor * ty;
          const gz = factor * tz;
          grad[i3] -= gx;
          grad[i3 + 1] -= gy;
          grad[i3 + 2] -= gz;
          grad[i3 + 3] += gx;
          grad[i3 + 4] += gy;
          grad[i3 + 5] += gz;
        }
      }
    }

    // Circular edge ring closures (cast-on, bind-off, crown_gather)
    if (doStretch && problem.ringClosureA.length > 0) {
      const rcA = problem.ringClosureA;
      const rcB = problem.ringClosureB;
      const rcL = problem.ringClosureLen;
      for (let k = 0; k < rcA.length; k++) {
        const a3 = rcA[k] * 3;
        const b3 = rcB[k] * 3;
        const l0 = rcL[k];
        const dx = pos[b3] - pos[a3];
        const dy = pos[b3 + 1] - pos[a3 + 1];
        const dz = pos[b3 + 2] - pos[a3 + 2];
        const len = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-10);
        const err = len - l0;
        eStretch += 0.5 * kStretch * ((err * err) / l0);
        if (grad !== null) {
          const factor = (kStretch * (err / l0)) / len;
          const gx = factor * dx;
          const gy = factor * dy;
          const gz = factor * dz;
          grad[a3] -= gx;
          grad[a3 + 1] -= gy;
          grad[a3 + 2] -= gz;
          grad[b3] += gx;
          grad[b3 + 1] += gy;
          grad[b3 + 2] += gz;
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // 2. Length-normalized discrete elastic rod bending energy
  //    E = 0.5 * k_bend_eff * sum_i ||t_{i+1} - t_i||^2 / dual_len_i
  //    d(t_k)/d(e_k) = (1 / len_k) * (I - t_k t_k^T)
  // -------------------------------------------------------------------------
  if (doBend && cfg.kBend > 0.0 && m >= 2) {
    const kBendEff = cfg.kBend * r0 * r0;
    const dualLens = problem.dualLens;
    const gradT = ws.gradT;
    if (grad !== null) {
      gradT.fill(0);
    }

    for (let i = 0; i < m - 1; i++) {
      const i3 = i * 3;
      const dtx = tangents[i3 + 3] - tangents[i3];
      const dty = tangents[i3 + 4] - tangents[i3 + 1];
      const dtz = tangents[i3 + 5] - tangents[i3 + 2];
      const invDual = 1.0 / dualLens[i];
      eBend += 0.5 * kBendEff * (dtx * dtx + dty * dty + dtz * dtz) * invDual;

      if (grad !== null) {
        const w = kBendEff * invDual;
        const wx = w * dtx;
        const wy = w * dty;
        const wz = w * dtz;
        gradT[i3] -= wx;
        gradT[i3 + 1] -= wy;
        gradT[i3 + 2] -= wz;
        gradT[i3 + 3] += wx;
        gradT[i3 + 4] += wy;
        gradT[i3 + 5] += wz;
      }
    }

    if (grad !== null) {
      for (let i = 0; i < m; i++) {
        const i3 = i * 3;
        const gtx = gradT[i3];
        const gty = gradT[i3 + 1];
        const gtz = gradT[i3 + 2];
        const tx = tangents[i3];
        const ty = tangents[i3 + 1];
        const tz = tangents[i3 + 2];
        const dot = gtx * tx + gty * ty + gtz * tz;
        const invLen = 1.0 / segLens[i];
        const gex = (gtx - dot * tx) * invLen;
        const gey = (gty - dot * ty) * invLen;
        const gez = (gtz - dot * tz) * invLen;
        grad[i3] -= gex;
        grad[i3 + 1] -= gey;
        grad[i3 + 2] -= gez;
        grad[i3 + 3] += gex;
        grad[i3 + 4] += gey;
        grad[i3 + 5] += gez;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 3. Ellipsoidal two-stage segment-to-segment contact repulsion
  // -------------------------------------------------------------------------
  if (doContact && pairCount > 0 && cfg.kContact > 0.0) {
    const sz = problem.zContactScale;
    const segRadii = problem.segColRadiiXy;
    const outerScale = beta * cfg.contactCompression;
    const coreScale = beta * cfg.coreCompression;
    const coreMult = cfg.kContactCoreMultiplier;
    const kContactOverR3 = cfg.kContact / (r0 * r0 * r0);

    for (let p = 0; p < pairCount; p++) {
      const i = pairI[p];
      const j = pairJ[p];
      const i3 = i * 3;
      const j3 = j * 3;

      const p0x = pos[i3];
      const p0y = pos[i3 + 1];
      const p0z = pos[i3 + 2] * sz;
      const p1x = pos[i3 + 3];
      const p1y = pos[i3 + 4];
      const p1z = pos[i3 + 5] * sz;

      const q0x = pos[j3];
      const q0y = pos[j3 + 1];
      const q0z = pos[j3 + 2] * sz;
      const q1x = pos[j3 + 3];
      const q1y = pos[j3 + 4];
      const q1z = pos[j3 + 5] * sz;

      closestSegmentParamsOut(p0x, p0y, p0z, p1x, p1y, p1z, q0x, q0y, q0z, q1x, q1y, q1z, _stScratch);
      const sc = _stScratch[0];
      const tc = _stScratch[1];

      const dx = p0x + sc * (p1x - p0x) - (q0x + tc * (q1x - q0x));
      const dy = p0y + sc * (p1y - p0y) - (q0y + tc * (q1y - q0y));
      const dz = p0z + sc * (p1z - p0z) - (q0z + tc * (q1z - q0z));
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-10);

      const rSum = segRadii[i] + segRadii[j];
      const dOuter = outerScale * rSum;
      if (dist >= dOuter) continue;

      const penOuter = dOuter - dist;
      const dCore = coreScale * rSum;
      const penCore = dist < dCore ? dCore - dist : 0.0;
      const weight = kContactOverR3 * restLens[i] * restLens[j];

      eContact += 0.5 * weight * (penOuter * penOuter + coreMult * penCore * penCore);

      if (grad !== null) {
        const dEdDist = -weight * (penOuter + coreMult * penCore);
        const factor = dEdDist / dist;
        const gx = factor * dx;
        const gy = factor * dy;
        const gz = factor * dz * sz; // chain rule for metric-scaled Z

        const w0 = 1.0 - sc;
        const w1 = sc;
        const u0 = 1.0 - tc;
        const u1 = tc;

        grad[i3] += w0 * gx;
        grad[i3 + 1] += w0 * gy;
        grad[i3 + 2] += w0 * gz;
        grad[i3 + 3] += w1 * gx;
        grad[i3 + 4] += w1 * gy;
        grad[i3 + 5] += w1 * gz;

        grad[j3] -= u0 * gx;
        grad[j3 + 1] -= u0 * gy;
        grad[j3 + 2] -= u0 * gz;
        grad[j3 + 3] -= u1 * gx;
        grad[j3 + 4] -= u1 * gy;
        grad[j3 + 5] -= u1 * gz;
      }
    }
  }

  // -------------------------------------------------------------------------
  // 4. Soft blocking boundaries & structural tethers
  // -------------------------------------------------------------------------
  if (doBound) {
    const posInit = problem.posInit;

    // 4a. Bidirectional tethers (edge_interlock + crown_eyelet)
    const tA = problem.tetherA;
    const tB = problem.tetherB;
    const tD = problem.tetherDist;
    const tK = problem.tetherK;
    for (let k = 0; k < tA.length; k++) {
      const kk = tK[k];
      if (kk <= 0.0) continue;
      const a3 = tA[k] * 3;
      const b3 = tB[k] * 3;
      const dx = pos[a3] - pos[b3];
      const dy = pos[a3 + 1] - pos[b3 + 1];
      const dz = pos[a3 + 2] - pos[b3 + 2];
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz + 1e-10);
      const err = dist - tD[k];
      const w = invR * kk;
      eBound += 0.5 * w * err * err;
      if (grad !== null) {
        const factor = (w * err) / dist;
        const gx = factor * dx;
        const gy = factor * dy;
        const gz = factor * dz;
        grad[a3] += gx;
        grad[a3 + 1] += gy;
        grad[a3 + 2] += gz;
        grad[b3] -= gx;
        grad[b3 + 1] -= gy;
        grad[b3 + 2] -= gz;
      }
    }

    // 4b. Sparse diagonal displacement anchors on (pos - posInit)
    const aIdx = problem.anchorIdx;
    const aW = problem.anchorWeights;
    for (let k = 0; k < aIdx.length; k++) {
      const i3 = aIdx[k] * 3;
      const k3 = k * 3;
      const wx = aW[k3] * invR;
      const wy = aW[k3 + 1] * invR;
      const wz = aW[k3 + 2] * invR;
      const dx = pos[i3] - posInit[i3];
      const dy = pos[i3 + 1] - posInit[i3 + 1];
      const dz = pos[i3 + 2] - posInit[i3 + 2];
      eBound += 0.5 * (wx * dx * dx + wy * dy * dy + wz * dz * dz);
      if (grad !== null) {
        grad[i3] += wx * dx;
        grad[i3 + 1] += wy * dy;
        grad[i3 + 2] += wz * dz;
      }
    }

    // 4c. Free selvedge Z=0 mat support (flat finished pieces)
    if (problem.freeSelvedgeIdx.length > 0 && cfg.kBlockMatZ > 0.0) {
      const wSelv = invR * 0.65 * cfg.kBlockMatZ;
      const sIdx = problem.freeSelvedgeIdx;
      for (let k = 0; k < sIdx.length; k++) {
        const zOff = sIdx[k] * 3 + 2;
        const z = pos[zOff];
        eBound += 0.5 * wSelv * z * z;
        if (grad !== null) {
          grad[zOff] += wSelv * z;
        }
      }
    }

    // 4d. Circular azimuthal + radial ring springs (circ_pin + circ_cast_on)
    if (problem.circRingIdx.length > 0) {
      const crIdx = problem.circRingIdx;
      const crTang = problem.circRingTangent;
      const crR0 = problem.circRingR0;
      const crWT = problem.circRingWTang;
      const crWR = problem.circRingWRad;
      for (let k = 0; k < crIdx.length; k++) {
        const i3 = crIdx[k] * 3;
        const px = pos[i3];
        const pz = pos[i3 + 2];
        const dx = px - posInit[i3];
        const dz = pz - posInit[i3 + 2];
        const tx = crTang[k * 2];
        const tz = crTang[k * 2 + 1];

        const tangErr = dx * tx + dz * tz;
        const wt = invR * crWT[k];
        eBound += 0.5 * wt * tangErr * tangErr;

        const rCur = Math.sqrt(px * px + pz * pz + 1e-8);
        const rErr = rCur - crR0[k];
        const wr = invR * crWR[k];
        eBound += 0.5 * wr * rErr * rErr;

        if (grad !== null) {
          const rf = (wr * rErr) / rCur;
          grad[i3] += wt * tangErr * tx + rf * px;
          grad[i3 + 2] += wt * tangErr * tz + rf * pz;
        }
      }
    }

    // 4e. Crown gather radial cinch (circular hats)
    if (problem.crownGatherIdx.length > 0 && cfg.kCrownGather > 0.0) {
      const cgIdx = problem.crownGatherIdx;
      const targetR = problem.crownCinchTargetR;
      const wCg = invR * beta * cfg.kCrownGather;
      for (let k = 0; k < cgIdx.length; k++) {
        const i3 = cgIdx[k] * 3;
        const px = pos[i3];
        const pz = pos[i3 + 2];
        const rCur = Math.sqrt(px * px + pz * pz + 1e-8);
        if (rCur > targetR) {
          const ex = rCur - targetR;
          eBound += 0.5 * wCg * ex * ex;
          if (grad !== null) {
            const f = (wCg * ex) / rCur;
            grad[i3] += f * px;
            grad[i3 + 2] += f * pz;
          }
        }
      }
    }

    // 4f. Global XZ centering
    if (n > 0 && (problem.globalCenterWeightX > 0.0 || problem.globalCenterWeightZ > 0.0)) {
      let sumX = 0.0;
      let sumZ = 0.0;
      for (let i = 0; i < n; i++) {
        sumX += pos[i * 3];
        sumZ += pos[i * 3 + 2];
      }
      const invN = 1.0 / n;
      const meanX = sumX * invN;
      const meanZ = sumZ * invN;
      if (problem.globalCenterWeightX > 0.0) {
        const wx = invR * problem.globalCenterWeightX;
        eBound += 0.5 * wx * meanX * meanX;
        if (grad !== null) {
          const gx = wx * meanX * invN;
          for (let i = 0; i < n; i++) grad[i * 3] += gx;
        }
      }
      if (problem.globalCenterWeightZ > 0.0) {
        const wz = invR * problem.globalCenterWeightZ;
        eBound += 0.5 * wz * meanZ * meanZ;
        if (grad !== null) {
          const gz = wz * meanZ * invN;
          for (let i = 0; i < n; i++) grad[i * 3 + 2] += gz;
        }
      }
    }

    // 4g. Flat plain-cell blocking mat Z & same-stitch Z flatness
    if (problem.numPlainCells > 0 && (cfg.kBlockMatZ > 0.0 || cfg.kSameStitchZ > 0.0)) {
      const numCells = problem.numPlainCells;
      const zMean = ws.plainZMean;
      const zGrad = ws.plainZGrad;
      const counts = problem.plainCellCounts;
      const ptIdx = problem.plainPtIdx;
      const cellIdx = problem.plainCellIdx;

      zMean.fill(0);
      for (let k = 0; k < ptIdx.length; k++) {
        zMean[cellIdx[k]] += pos[ptIdx[k] * 3 + 2];
      }
      for (let c = 0; c < numCells; c++) {
        zMean[c] /= counts[c];
      }

      if (grad !== null) zGrad.fill(0);

      if (cfg.kBlockMatZ > 0.0) {
        const wMat = invR * cfg.kBlockMatZ;
        for (let c = 0; c < numCells; c++) {
          const zm = zMean[c];
          const cnt = counts[c];
          eBound += 0.5 * wMat * cnt * zm * zm;
          if (grad !== null) {
            zGrad[c] += wMat * cnt * zm;
          }
        }
      }

      if (cfg.kSameStitchZ > 0.0 && problem.samePairA.length > 0) {
        const wSame = invR * cfg.kSameStitchZ;
        const pairA = problem.samePairA;
        const pairB = problem.samePairB;
        for (let k = 0; k < pairA.length; k++) {
          const a = pairA[k];
          const b = pairB[k];
          const pw = 0.5 * (counts[a] + counts[b]);
          const dz = zMean[a] - zMean[b];
          eBound += 0.5 * wSame * pw * dz * dz;
          if (grad !== null) {
            const g = wSame * pw * dz;
            zGrad[a] += g;
            zGrad[b] -= g;
          }
        }
      }

      if (grad !== null) {
        for (let k = 0; k < ptIdx.length; k++) {
          const c = cellIdx[k];
          grad[ptIdx[k] * 3 + 2] += zGrad[c] / counts[c];
        }
      }
    }

    // 4h. Flat in-stitch 4-quadrant left/right anti-roll
    if (problem.numRollCells > 0 && cfg.kStitchRollZ > 0.0) {
      const numRoll = problem.numRollCells;
      const ly = ws.rollLeftY;
      const lz = ws.rollLeftZ;
      const ry = ws.rollRightY;
      const rz = ws.rollRightZ;
      const lCnt = problem.rollLeftCounts;
      const rCnt = problem.rollRightCounts;
      const lPt = problem.rollLeftPt;
      const lCid = problem.rollLeftCid;
      const rPt = problem.rollRightPt;
      const rCid = problem.rollRightCid;

      ly.fill(0);
      lz.fill(0);
      ry.fill(0);
      rz.fill(0);

      for (let k = 0; k < lPt.length; k++) {
        const p3 = lPt[k] * 3;
        const c = lCid[k];
        ly[c] += pos[p3 + 1];
        lz[c] += pos[p3 + 2];
      }
      for (let k = 0; k < rPt.length; k++) {
        const p3 = rPt[k] * 3;
        const c = rCid[k];
        ry[c] += pos[p3 + 1];
        rz[c] += pos[p3 + 2];
      }

      const wRoll = invR * cfg.kStitchRollZ;
      for (let c = 0; c < numRoll; c++) {
        const lInv = 1.0 / lCnt[c];
        const rInv = 1.0 / rCnt[c];
        const dy = ly[c] * lInv - ry[c] * rInv;
        const dz = lz[c] * lInv - rz[c] * rInv;
        const wCell = wRoll * (lCnt[c] + rCnt[c]);
        eBound += 0.5 * wCell * (dy * dy + dz * dz);
        // Reuse ly/lz as per-cell gradients (gY, gZ)
        ly[c] = wCell * dy;
        lz[c] = wCell * dz;
      }

      if (grad !== null) {
        for (let k = 0; k < lPt.length; k++) {
          const p3 = lPt[k] * 3;
          const c = lCid[k];
          const invC = 1.0 / lCnt[c];
          grad[p3 + 1] += ly[c] * invC;
          grad[p3 + 2] += lz[c] * invC;
        }
        for (let k = 0; k < rPt.length; k++) {
          const p3 = rPt[k] * 3;
          const c = rCid[k];
          const invC = 1.0 / rCnt[c];
          grad[p3 + 1] -= ly[c] * invC;
          grad[p3 + 2] -= lz[c] * invC;
        }
      }
    }

    // 4i. Circular jogless BOR seam leveling
    if (problem.numBorRows > 0 && cfg.kBorLevel > 0.0) {
      const numBor = problem.numBorRows;
      const fy = ws.borFirstY;
      const ly = ws.borLastY;
      const fCnt = problem.borFirstCounts;
      const lCnt = problem.borLastCounts;
      const fPt = problem.borFirstPt;
      const fRid = problem.borFirstRid;
      const lPt = problem.borLastPt;
      const lRid = problem.borLastRid;

      fy.fill(0);
      ly.fill(0);
      for (let k = 0; k < fPt.length; k++) {
        fy[fRid[k]] += pos[fPt[k] * 3 + 1];
      }
      for (let k = 0; k < lPt.length; k++) {
        ly[lRid[k]] += pos[lPt[k] * 3 + 1];
      }

      const wBor = invR * cfg.kBorLevel;
      for (let r = 0; r < numBor; r++) {
        const dy = fy[r] / fCnt[r] - ly[r] / lCnt[r];
        const wRow = wBor * 0.5 * (fCnt[r] + lCnt[r]);
        eBound += 0.5 * wRow * dy * dy;
        fy[r] = wRow * dy; // reuse fy as row gradient
      }

      if (grad !== null) {
        for (let k = 0; k < fPt.length; k++) {
          const r = fRid[k];
          grad[fPt[k] * 3 + 1] += fy[r] / fCnt[r];
        }
        for (let k = 0; k < lPt.length; k++) {
          const r = lRid[k];
          grad[lPt[k] * 3 + 1] -= fy[r] / lCnt[r];
        }
      }
    }

    // 4k. Flat finished-edge rectangular blocking column X alignment (draw-in-invariant)
    if (problem.numEdgeColGroups > 0) {
      const nG = problem.numEdgeColGroups;
      const ax = ws.edgeColAX;
      const bx = ws.edgeColBX;
      const aPt = problem.edgeColAPt;
      const aGid = problem.edgeColAGid;
      const aCnt = problem.edgeColACounts;
      const bPt = problem.edgeColBPt;
      const bGid = problem.edgeColBGid;
      const bCnt = problem.edgeColBCounts;
      const wArr = problem.edgeColWeights;

      ax.fill(0);
      bx.fill(0);
      for (let k = 0; k < aPt.length; k++) ax[aGid[k]] += pos[aPt[k] * 3];
      for (let k = 0; k < bPt.length; k++) bx[bGid[k]] += pos[bPt[k] * 3];

      for (let g = 0; g < nG; g++) {
        const dx = ax[g] / aCnt[g] - bx[g] / bCnt[g];
        const wg = invR * wArr[g];
        eBound += 0.5 * wg * dx * dx;
        ax[g] = wg * dx; // reuse ax as per-group gradient
      }

      if (grad !== null) {
        for (let k = 0; k < aPt.length; k++) {
          const g = aGid[k];
          grad[aPt[k] * 3] += ax[g] / aCnt[g];
        }
        for (let k = 0; k < bPt.length; k++) {
          const g = bGid[k];
          grad[bPt[k] * 3] -= ax[g] / bCnt[g];
        }
      }
    }

    // 4j. Translation-invariant bind-off Y-leveling (flat & circular): net Y force === 0
    const boLvl = problem.bindOffLevelYIdx;
    if (boLvl.length > 0 && cfg.kBoLevelY > 0.0) {
      const posInit = problem.posInit;
      let sumDy = 0.0;
      for (let k = 0; k < boLvl.length; k++) {
        const yOff = boLvl[k] * 3 + 1;
        sumDy += pos[yOff] - posInit[yOff];
      }
      const meanDy = sumDy / boLvl.length;
      const wBo = invR * cfg.kBoLevelY;
      for (let k = 0; k < boLvl.length; k++) {
        const yOff = boLvl[k] * 3 + 1;
        const rDy = pos[yOff] - posInit[yOff] - meanDy;
        eBound += 0.5 * wBo * rDy * rDy;
        if (grad !== null) {
          grad[yOff] += wBo * rDy;
        }
      }
    }
  }

  outEnergy.stretch = eStretch;
  outEnergy.bend = eBend;
  outEnergy.contact = eContact;
  outEnergy.bound = eBound;
  outEnergy.total = eStretch + eBend + eContact + eBound;
}

/**
 * Exact minimum 3D Euclidean distance among all segment pairs separated by `>= exclusionArcLen`.
 * Mirrors Python `_min_dist_excluding_arc` for convergence & clearance diagnostics.
 */
export function computeMinNonAdjacentDistance(
  pos: FloatArray,
  segArcMid: FloatArray,
  exclusionArcLen: number,
): number {
  const m = Math.max(0, Math.floor(pos.length / 3) - 1);
  if (m < 2) return Infinity;
  const grid = new SpatialHashGrid(m);
  const pairs = grid.buildPairs(pos, segArcMid, exclusionArcLen * 2.0, exclusionArcLen);
  if (pairs.count === 0) return Infinity;
  let minDist = Infinity;
  const st = new Float64Array(2);
  for (let p = 0; p < pairs.count; p++) {
    const i3 = pairs.pairI[p] * 3;
    const j3 = pairs.pairJ[p] * 3;
    closestSegmentParamsOut(
      pos[i3],
      pos[i3 + 1],
      pos[i3 + 2],
      pos[i3 + 3],
      pos[i3 + 4],
      pos[i3 + 5],
      pos[j3],
      pos[j3 + 1],
      pos[j3 + 2],
      pos[j3 + 3],
      pos[j3 + 4],
      pos[j3 + 5],
      st,
    );
    const sc = st[0];
    const tc = st[1];
    const dx = pos[i3] + sc * (pos[i3 + 3] - pos[i3]) - (pos[j3] + tc * (pos[j3 + 3] - pos[j3]));
    const dy =
      pos[i3 + 1] + sc * (pos[i3 + 4] - pos[i3 + 1]) - (pos[j3 + 1] + tc * (pos[j3 + 4] - pos[j3 + 1]));
    const dz =
      pos[i3 + 2] + sc * (pos[i3 + 5] - pos[i3 + 2]) - (pos[j3 + 2] + tc * (pos[j3 + 5] - pos[j3 + 2]));
    const d = Math.hypot(dx, dy, dz);
    if (d < minDist) minDist = d;
  }
  return minDist;
}
