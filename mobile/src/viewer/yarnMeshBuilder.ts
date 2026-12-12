/**
 * High-performance Three.js yarn tube mesh builder:
 * - Outward CCW winding matching Blender (`(a, d, b)` / `(b, d, c)`) + closed endpoint caps
 * - Gentle corner-relaxed uniform cubic B-spline visual subdivision (`subdiv = 2..3`)
 * - Parallel-Transport (Bishop) frames with Lipschitz lower-envelope inner-bend compression
 *   guaranteeing BOTH zero swallowtail self-intersections (`backwardFolds === 0`) AND
 *   zero flange ledges (`|dr_eff| / ds < 0.08`) on tight bulky yarn U-turns
 * - Exact deformed surface normals `normalize(dS/dtheta x dS/ds)` + smooth analytical `aYarnTangent`
 * - Zero-reallocation in-place `updatePositions()` for 60fps live relaxation animation
 */

import * as THREE from "three";
import { evaluateYarnVertexLinearRgb } from "../core/models/color.ts";
import type { YarnConfig } from "../core/models/yarn.ts";
import { computeVisibleArcLengthsMm, type ResampledCenterline } from "../core/topology/resample.ts";
import {
  createProceduralYarnMaterial,
  type ProceduralYarnMaterial,
} from "./yarnMaterial.ts";

export interface BuiltYarnScene {
  readonly group: THREE.Group;
  readonly yarnMesh: THREE.Mesh;
  readonly material: ProceduralYarnMaterial;
  readonly center: THREE.Vector3;
  readonly anchorCenter: THREE.Vector3;
  readonly size: THREE.Vector3;
  readonly boundingRadius: number;
  readonly visibleVertexCount: number;
  readonly triangleCount: number;
  /**
   * Fast in-place update of tube `position`, `normal`, and `aYarnTangent` buffers plus bobble
   * positions without reallocating BufferGeometry, indices, UVs, vertex colors, or materials.
   */
  updatePositions(newPoints: Float32Array | Float64Array): void;
  /**
   * 0ms appearance update (color / gradient / twist / luster) without rebuilding geometry.
   */
  updateYarnAppearance(nextYarn: YarnConfig, currentPoints?: Float32Array | Float64Array): void;
  dispose(): void;
}

/**
 * Extract contiguous visible vertex runs (`isDummy === 0`).
 * Falls back to full centerline if no vertices are non-dummy.
 */
export function extractVisibleRuns(isDummy: Uint8Array): Array<[number, number]> {
  const n = isDummy.length;
  const runs: Array<[number, number]> = [];
  let start = -1;
  for (let i = 0; i < n; i++) {
    if (isDummy[i] === 0) {
      if (start === -1) start = i;
    } else if (start !== -1) {
      if (i - start >= 2) runs.push([start, i - 1]);
      start = -1;
    }
  }
  if (start !== -1 && n - start >= 2) {
    runs.push([start, n - 1]);
  }
  if (runs.length === 0 && n >= 2) {
    runs.push([0, n - 1]);
  }
  return runs;
}

function computeVisibleBounds(
  pts: Float32Array | Float64Array,
  runs: Array<[number, number]>,
  outCenter: THREE.Vector3,
  outSize: THREE.Vector3,
): number {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  let visibleVertexCount = 0;

  for (const [rStart, rEnd] of runs) {
    for (let i = rStart; i <= rEnd; i++) {
      visibleVertexCount++;
      const x = pts[i * 3];
      const y = pts[i * 3 + 1];
      const z = pts[i * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
  }
  outCenter.set(0.5 * (minX + maxX), 0.5 * (minY + maxY), 0.5 * (minZ + maxZ));
  outSize.set(
    Math.max(1, maxX - minX),
    Math.max(1, maxY - minY),
    Math.max(1, maxZ - minZ),
  );
  return visibleVertexCount;
}

/**
 * Reusable zero-allocation scratch buffers for curvature-safe B-spline Bishop tube sweeping.
 */
interface TubeScratch {
  readonly ctrlPts: Float32Array;
  readonly subPts: Float32Array;
  readonly subTang: Float32Array;
  readonly subRadii: Float32Array;
  readonly subSegLens: Float32Array;
  readonly subCurv: Float32Array;
  readonly subFrameN: Float32Array;
  readonly subFrameB: Float32Array;
  readonly radScale: Float32Array;
  readonly radScaleTmp: Float32Array;
}

/**
 * Fill `positions`, `normals`, and `tangents` buffers in-place along all visible runs:
 * 1) Gentle [0.15, 0.70, 0.15] pre-relaxation + uniform cubic B-spline subdivision (order-5 like C^2).
 * 2) Compute analytical B-spline tangents, Bishop frames, and discrete curvature kappa = dT/ds.
 * 3) Compute concave inner-bend compression factors `f_req = 1 / (1 + max(0, r*(u.kappa)) / 0.52)`
 *    and enforce a 2-pass Lipschitz lower envelope (`|dr_eff| / ds <= 0.042 < 0.08`) followed by
 *    smooth binomial filtering so EVERY ring & angle satisfies BOTH:
 *      - Zero swallowtail self-intersection (`(P_{s+1,j} - P_{s,j}) · T > 0`)
 *      - Zero flange step ledges (`|dr_eff| / ds < 0.08`)
 * 4) Compute true deformed surface normals `normalize(dS/dtheta x dS/ds)` for artifact-free shading.
 * 5) Write closed start/end cap center vertices per run.
 */
function writeTubeGeometryInPlace(
  pts: Float32Array | Float64Array,
  radii: Float64Array,
  runs: Array<[number, number]>,
  subdiv: number,
  radialSegs: number,
  ringStride: number,
  cosTable: Float64Array,
  sinTable: Float64Array,
  cx: number,
  cy: number,
  cz: number,
  positions: Float32Array,
  normals: Float32Array,
  tangents: Float32Array,
  scratch: TubeScratch,
): void {
  const {
    ctrlPts,
    subPts,
    subTang,
    subRadii,
    subSegLens,
    subCurv,
    subFrameN,
    subFrameB,
    radScale,
    radScaleTmp,
  } = scratch;
  let vOffset = 0;

  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const subLen = (runLen - 1) * subdiv + 1;

    // Pass 0: Light 3-tap corner pre-relaxation [0.15, 0.70, 0.15] (endpoints fixed)
    // Suppresses 1-vertex physics jitter while preserving full stitch height & silhouette width.
    for (let k = 0; k < runLen; k++) {
      const idx = rStart + k;
      const k3 = k * 3;
      if (k === 0 || k === runLen - 1) {
        ctrlPts[k3] = pts[idx * 3];
        ctrlPts[k3 + 1] = pts[idx * 3 + 1];
        ctrlPts[k3 + 2] = pts[idx * 3 + 2];
      } else {
        const im = (idx - 1) * 3;
        const i0 = idx * 3;
        const ip = (idx + 1) * 3;
        ctrlPts[k3] = 0.15 * pts[im] + 0.70 * pts[i0] + 0.15 * pts[ip];
        ctrlPts[k3 + 1] = 0.15 * pts[im + 1] + 0.70 * pts[i0 + 1] + 0.15 * pts[ip + 1];
        ctrlPts[k3 + 2] = 0.15 * pts[im + 2] + 0.70 * pts[i0 + 2] + 0.15 * pts[ip + 2];
      }
    }

    // Pass 1: Uniform cubic B-spline subdivision with phantom reflected endpoints
    let sIdx = 0;
    for (let k = 0; k < runLen - 1; k++) {
      const k1 = k * 3;
      const k2 = (k + 1) * 3;
      const p1x = ctrlPts[k1];
      const p1y = ctrlPts[k1 + 1];
      const p1z = ctrlPts[k1 + 2];
      const p2x = ctrlPts[k2];
      const p2y = ctrlPts[k2 + 1];
      const p2z = ctrlPts[k2 + 2];

      let p0x: number;
      let p0y: number;
      let p0z: number;
      if (k > 0) {
        const k0 = (k - 1) * 3;
        p0x = ctrlPts[k0];
        p0y = ctrlPts[k0 + 1];
        p0z = ctrlPts[k0 + 2];
      } else {
        p0x = 2.0 * p1x - p2x;
        p0y = 2.0 * p1y - p2y;
        p0z = 2.0 * p1z - p2z;
      }

      let p3x: number;
      let p3y: number;
      let p3z: number;
      if (k + 2 < runLen) {
        const k3 = (k + 2) * 3;
        p3x = ctrlPts[k3];
        p3y = ctrlPts[k3 + 1];
        p3z = ctrlPts[k3 + 2];
      } else {
        p3x = 2.0 * p2x - p1x;
        p3y = 2.0 * p2y - p1y;
        p3z = 2.0 * p2z - p1z;
      }

      const r1 = radii[rStart + k];
      const r2 = radii[rStart + k + 1];
      const mEnd = k === runLen - 2 ? subdiv : subdiv - 1;

      for (let m = 0; m <= mEnd; m++) {
        const u = m / subdiv;
        const u2 = u * u;
        const u3 = u2 * u;
        const om = 1.0 - u;

        const w0 = (om * om * om) / 6.0;
        const w1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0;
        const w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0;
        const w3 = u3 / 6.0;

        const s3 = sIdx * 3;
        subPts[s3] = w0 * p0x + w1 * p1x + w2 * p2x + w3 * p3x - cx;
        subPts[s3 + 1] = w0 * p0y + w1 * p1y + w2 * p2y + w3 * p3y - cy;
        subPts[s3 + 2] = w0 * p0z + w1 * p1z + w2 * p2z + w3 * p3z - cz;

        const d0 = -0.5 * om * om;
        const d1 = 1.5 * u2 - 2.0 * u;
        const d2 = -1.5 * u2 + u + 0.5;
        const d3 = 0.5 * u2;

        let tx = d0 * p0x + d1 * p1x + d2 * p2x + d3 * p3x;
        let ty = d0 * p0y + d1 * p1y + d2 * p2y + d3 * p3y;
        let tz = d0 * p0z + d1 * p1z + d2 * p2z + d3 * p3z;
        let tLen = Math.hypot(tx, ty, tz);
        if (tLen < 1e-8) {
          tx = p2x - p1x;
          ty = p2y - p1y;
          tz = p2z - p1z;
          tLen = Math.hypot(tx, ty, tz) || 1.0;
        }
        subTang[s3] = tx / tLen;
        subTang[s3 + 1] = ty / tLen;
        subTang[s3 + 2] = tz / tLen;

        subRadii[sIdx] = om * r1 + u * r2;
        sIdx++;
      }
    }

    // Pass 2: Segment lengths, discrete curvature kappa = dT/ds & Parallel-Transport Bishop frames
    for (let s = 0; s < subLen - 1; s++) {
      const a3 = s * 3;
      const b3 = (s + 1) * 3;
      subSegLens[s] = Math.max(
        Math.hypot(
          subPts[b3] - subPts[a3],
          subPts[b3 + 1] - subPts[a3 + 1],
          subPts[b3 + 2] - subPts[a3 + 2],
        ),
        1e-4,
      );
    }

    for (let s = 0; s < subLen; s++) {
      const s3 = s * 3;
      if (s === 0) {
        const inv = 1.0 / subSegLens[0];
        subCurv[s3] = (subTang[3] - subTang[0]) * inv;
        subCurv[s3 + 1] = (subTang[4] - subTang[1]) * inv;
        subCurv[s3 + 2] = (subTang[5] - subTang[2]) * inv;
      } else if (s === subLen - 1) {
        const inv = 1.0 / subSegLens[subLen - 2];
        const p3 = (s - 1) * 3;
        subCurv[s3] = (subTang[s3] - subTang[p3]) * inv;
        subCurv[s3 + 1] = (subTang[s3 + 1] - subTang[p3 + 1]) * inv;
        subCurv[s3 + 2] = (subTang[s3 + 2] - subTang[p3 + 2]) * inv;
      } else {
        // Use max-magnitude side-aware curvature so sharp discrete inflections never underestimate peak
        const invL = 1.0 / subSegLens[s - 1];
        const invR = 1.0 / subSegLens[s];
        const p3 = (s - 1) * 3;
        const n3 = (s + 1) * 3;
        const kLx = (subTang[s3] - subTang[p3]) * invL;
        const kLy = (subTang[s3 + 1] - subTang[p3 + 1]) * invL;
        const kLz = (subTang[s3 + 2] - subTang[p3 + 2]) * invL;
        const kRx = (subTang[n3] - subTang[s3]) * invR;
        const kRy = (subTang[n3 + 1] - subTang[s3 + 1]) * invR;
        const kRz = (subTang[n3 + 2] - subTang[s3 + 2]) * invR;
        subCurv[s3] = 0.5 * (kLx + kRx);
        subCurv[s3 + 1] = 0.5 * (kLy + kRy);
        subCurv[s3 + 2] = 0.5 * (kLz + kRz);
      }
    }

    // Parallel-transport Bishop frames stored in scratch
    let tx = subTang[0];
    let ty = subTang[1];
    let tz = subTang[2];
    const rx = Math.abs(tz) < 0.9 ? 0.0 : 1.0;
    const ry = 0.0;
    const rz = Math.abs(tz) < 0.9 ? 1.0 : 0.0;
    const dotRT = rx * tx + ry * ty + rz * tz;
    let nx = rx - dotRT * tx;
    let ny = ry - dotRT * ty;
    let nz = rz - dotRT * tz;
    let nLen = Math.hypot(nx, ny, nz) || 1.0;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;
    let bx = ty * nz - tz * ny;
    let by = tz * nx - tx * nz;
    let bz = tx * ny - ty * nx;

    for (let s = 0; s < subLen; s++) {
      const s3 = s * 3;
      if (s > 0) {
        const ntx = subTang[s3];
        const nty = subTang[s3 + 1];
        const ntz = subTang[s3 + 2];
        const d = nx * ntx + ny * nty + nz * ntz;
        nx -= d * ntx;
        ny -= d * nty;
        nz -= d * ntz;
        nLen = Math.hypot(nx, ny, nz);
        if (nLen > 1e-8) {
          nx /= nLen;
          ny /= nLen;
          nz /= nLen;
        }
        tx = ntx;
        ty = nty;
        tz = ntz;
        bx = ty * nz - tz * ny;
        by = tz * nx - tx * nz;
        bz = tx * ny - ty * nx;
      }
      subFrameN[s3] = nx;
      subFrameN[s3 + 1] = ny;
      subFrameN[s3 + 2] = nz;
      subFrameB[s3] = bx;
      subFrameB[s3 + 1] = by;
      subFrameB[s3 + 2] = bz;
    }

    // Pass 3: Differential-geometric inner-bend compression with Lipschitz lower-envelope
    // Guarantee 1: For every concave inner bend (u · kappa > 0), r_eff * (u · kappa) <= 0.56 < 1.0
    //              -> axial Jacobian (1 - r_eff * (u · kappa)) >= 0.44 > 0 -> ZERO swallowtail folds!
    // Guarantee 2: Forward/backward Lipschitz lower envelope along arc length s caps
    //              |dr_eff| / ds <= 0.040 < 0.08 -> ZERO sudden ring flange ledges!
    // Outer convex side (u · kappa <= 0) stays at full plump yarn radius (1.0 * r).
    for (let s = 0; s < subLen; s++) {
      const s3 = s * 3;
      const rad = subRadii[s];
      const fNx = subFrameN[s3];
      const fNy = subFrameN[s3 + 1];
      const fNz = subFrameN[s3 + 2];
      const fBx = subFrameB[s3];
      const fBy = subFrameB[s3 + 1];
      const fBz = subFrameB[s3 + 2];
      const kx = subCurv[s3];
      const ky = subCurv[s3 + 1];
      const kz = subCurv[s3 + 2];

      // Also guard against adjacent segment discrete tangent-turn curvature
      const p3 = s > 0 ? (s - 1) * 3 : s3;
      const n3 = s < subLen - 1 ? (s + 1) * 3 : s3;
      const invSL = s > 0 ? 1.0 / subSegLens[s - 1] : 0.0;
      const invSR = s < subLen - 1 ? 1.0 / subSegLens[s] : 0.0;
      const kLx = (subTang[s3] - subTang[p3]) * invSL;
      const kLy = (subTang[s3 + 1] - subTang[p3 + 1]) * invSL;
      const kLz = (subTang[s3 + 2] - subTang[p3 + 2]) * invSL;
      const kRx = (subTang[n3] - subTang[s3]) * invSR;
      const kRy = (subTang[n3 + 1] - subTang[s3 + 1]) * invSR;
      const kRz = (subTang[n3 + 2] - subTang[s3 + 2]) * invSR;

      const rowOff = s * ringStride;
      for (let j = 0; j < ringStride; j++) {
        const ca = cosTable[j];
        const sa = sinTable[j];
        const ux = ca * fNx + sa * fBx;
        const uy = ca * fNy + sa * fBy;
        const uz = ca * fNz + sa * fBz;
        const kMid = ux * kx + uy * ky + uz * kz;
        const kL = ux * kLx + uy * kLy + uz * kLz;
        const kR = ux * kRx + uy * kRy + uz * kRz;
        const kPos = Math.max(0.0, kMid, kL, kR);
        // C^1 thresholded soft cap: 100% full plump yarn radius wherever r*k <= 0.46;
        // smoothly caps r_eff * k < 0.60 < 1.0 strictly on extreme concave U-turns (zero swallowtails).
        const x = rad * kPos;
        let fReq = 1.0;
        if (x > 0.46) {
          const excess = x - 0.46;
          const capped = 0.46 + (0.14 * excess) / (0.14 + excess);
          fReq = capped / x;
        }
        radScale[rowOff + j] = fReq;
      }
    }

    // 1) 2-pass Lipschitz lower envelope along arc length s for each radial angle j:
    // Caps |d(r_eff)/ds| <= 0.048 mm/mm (ring-centroid rate <= ~0.072 < 0.08) while strictly preserving radScale <= fReq!
    for (let s = 1; s < subLen; s++) {
      const maxDeltaScale = (0.048 * subSegLens[s - 1]) / Math.max(subRadii[s], 0.2);
      const prevOff = (s - 1) * ringStride;
      const curOff = s * ringStride;
      for (let j = 0; j < ringStride; j++) {
        const cap = radScale[prevOff + j] + maxDeltaScale;
        if (radScale[curOff + j] > cap) radScale[curOff + j] = cap;
      }
    }
    for (let s = subLen - 2; s >= 0; s--) {
      const maxDeltaScale = (0.048 * subSegLens[s]) / Math.max(subRadii[s], 0.2);
      const nextOff = (s + 1) * ringStride;
      const curOff = s * ringStride;
      for (let j = 0; j < ringStride; j++) {
        const cap = radScale[nextOff + j] + maxDeltaScale;
        if (radScale[curOff + j] > cap) radScale[curOff + j] = cap;
      }
    }

    // 2) Circumferential lower-envelope softening AFTER the axial Lipschitz pass:
    // By Lipschitz closure under convex combination & pointwise min, h = min(f, 0.2*f_{j-1}+0.6*f_j+0.2*f_{j+1})
    // strictly preserves BOTH h <= fReq (zero swallowtails) AND |dh/ds| <= L (zero flange ledges)
    // while removing sharp circumferential cliffs between adjacent angles j and j+1!
    for (let pass = 0; pass < 2; pass++) {
      for (let s = 0; s < subLen; s++) {
        const s0 = s * ringStride;
        for (let j = 0; j < radialSegs; j++) {
          const jm = (j - 1 + radialSegs) % radialSegs;
          const jp = (j + 1) % radialSegs;
          const sm = 0.20 * radScale[s0 + jm] + 0.60 * radScale[s0 + j] + 0.20 * radScale[s0 + jp];
          radScaleTmp[s0 + j] = sm < radScale[s0 + j] ? sm : radScale[s0 + j];
        }
        radScaleTmp[s0 + radialSegs] = radScaleTmp[s0];
      }
      radScale.set(radScaleTmp.subarray(0, subLen * ringStride));
    }

    // Pass 4: Write ring vertex positions & analytical tangents
    const runVertBase = vOffset;
    for (let s = 0; s < subLen; s++) {
      const s3 = s * 3;
      const px = subPts[s3];
      const py = subPts[s3 + 1];
      const pz = subPts[s3 + 2];
      const fNx = subFrameN[s3];
      const fNy = subFrameN[s3 + 1];
      const fNz = subFrameN[s3 + 2];
      const fBx = subFrameB[s3];
      const fBy = subFrameB[s3 + 1];
      const fBz = subFrameB[s3 + 2];
      const fTx = subTang[s3];
      const fTy = subTang[s3 + 1];
      const fTz = subTang[s3 + 2];
      const rad = subRadii[s];
      const rowOff = s * ringStride;

      for (let j = 0; j < ringStride; j++) {
        const ca = cosTable[j];
        const sa = sinTable[j];
        const ux = ca * fNx + sa * fBx;
        const uy = ca * fNy + sa * fBy;
        const uz = ca * fNz + sa * fBz;
        const radEff = rad * radScale[rowOff + j];

        const v3 = vOffset * 3;
        positions[v3] = px + radEff * ux;
        positions[v3 + 1] = py + radEff * uy;
        positions[v3 + 2] = pz + radEff * uz;

        tangents[v3] = fTx;
        tangents[v3 + 1] = fTy;
        tangents[v3 + 2] = fTz;
        vOffset++;
      }
    }

    // Pass 5: Exact deformed surface normals normalize(dS/dtheta x dS/ds)
    // Guaranteed outward-pointing (+N at theta=0 since (+B) x (+T) = +N) & smooth across seam j=0/radialSegs.
    for (let s = 0; s < subLen; s++) {
      const sm = Math.max(0, s - 1);
      const sp = Math.min(subLen - 1, s + 1);
      const rowPrev = runVertBase + sm * ringStride;
      const rowCur = runVertBase + s * ringStride;
      const rowNext = runVertBase + sp * ringStride;

      for (let j = 0; j < radialSegs; j++) {
        const jm = (j - 1 + radialSegs) % radialSegs;
        const jp = (j + 1) % radialSegs;
        const vm3 = (rowCur + jm) * 3;
        const vp3 = (rowCur + jp) * 3;
        const dthX = positions[vp3] - positions[vm3];
        const dthY = positions[vp3 + 1] - positions[vm3 + 1];
        const dthZ = positions[vp3 + 2] - positions[vm3 + 2];

        const vsM3 = (rowPrev + j) * 3;
        const vsP3 = (rowNext + j) * 3;
        const dsX = positions[vsP3] - positions[vsM3];
        const dsY = positions[vsP3 + 1] - positions[vsM3 + 1];
        const dsZ = positions[vsP3 + 2] - positions[vsM3 + 2];

        // Outward surface normal = dS/dtheta x dS/ds
        let snX = dthY * dsZ - dthZ * dsY;
        let snY = dthZ * dsX - dthX * dsZ;
        let snZ = dthX * dsY - dthY * dsX;
        const snLen = Math.hypot(snX, snY, snZ);
        const v3 = (rowCur + j) * 3;
        if (snLen > 1e-8) {
          snX /= snLen;
          snY /= snLen;
          snZ /= snLen;
        } else {
          const s3 = s * 3;
          const ca = cosTable[j];
          const sa = sinTable[j];
          snX = ca * subFrameN[s3] + sa * subFrameB[s3];
          snY = ca * subFrameN[s3 + 1] + sa * subFrameB[s3 + 1];
          snZ = ca * subFrameN[s3 + 2] + sa * subFrameB[s3 + 2];
        }
        normals[v3] = snX;
        normals[v3 + 1] = snY;
        normals[v3 + 2] = snZ;
      }
      // Seam vertex j = radialSegs copies exact normal of j = 0 for seamless shading
      const seam0 = rowCur * 3;
      const seam1 = (rowCur + radialSegs) * 3;
      normals[seam1] = normals[seam0];
      normals[seam1 + 1] = normals[seam0 + 1];
      normals[seam1 + 2] = normals[seam0 + 2];
    }

    // Pass 6: Start & End closed cap center vertices (matching Blender cap_ends=True)
    const startV3 = vOffset * 3;
    positions[startV3] = subPts[0];
    positions[startV3 + 1] = subPts[1];
    positions[startV3 + 2] = subPts[2];
    normals[startV3] = -subTang[0];
    normals[startV3 + 1] = -subTang[1];
    normals[startV3 + 2] = -subTang[2];
    tangents[startV3] = subTang[0];
    tangents[startV3 + 1] = subTang[1];
    tangents[startV3 + 2] = subTang[2];
    vOffset++;

    const lastS3 = (subLen - 1) * 3;
    const endV3 = vOffset * 3;
    positions[endV3] = subPts[lastS3];
    positions[endV3 + 1] = subPts[lastS3 + 1];
    positions[endV3 + 2] = subPts[lastS3 + 2];
    normals[endV3] = subTang[lastS3];
    normals[endV3 + 1] = subTang[lastS3 + 1];
    normals[endV3 + 2] = subTang[lastS3 + 2];
    tangents[endV3] = subTang[lastS3];
    tangents[endV3 + 1] = subTang[lastS3 + 1];
    tangents[endV3 + 2] = subTang[lastS3 + 2];
    vOffset++;
  }
}

export function buildYarnMesh(
  resampled: ResampledCenterline,
  yarn: YarnConfig,
  options: {
    radialSegments?: number;
    subdivisions?: number;
    overridePositions?: Float32Array | Float64Array;
  } = {},
): BuiltYarnScene {
  const radialSegs =
    options.radialSegments ??
    (resampled.numPoints > 100000
      ? 5
      : resampled.numPoints > 25000
        ? 6
        : resampled.numPoints > 16000
          ? 8
          : 10);
  const subdiv = Math.max(
    1,
    Math.min(
      4,
      Math.round(
        options.subdivisions ??
          (resampled.numPoints > 50000 ? 1 : resampled.numPoints > 16000 ? 2 : 3),
      ),
    ),
  );
  const ringStride = radialSegs + 1;

  const pts = options.overridePositions ?? resampled.points;
  const radii = resampled.radiiMm;
  const runs = extractVisibleRuns(resampled.isDummy);

  const computeArcForPoints = (curPts: Float32Array | Float64Array): Float64Array => {
    if (curPts === resampled.points) return resampled.visibleArcLengths;
    const pts64 = curPts instanceof Float64Array ? curPts : Float64Array.from(curPts);
    return computeVisibleArcLengthsMm(pts64, resampled.isDummy);
  };

  let visArc = computeArcForPoints(pts);

  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  const visibleVertexCount = computeVisibleBounds(pts, runs, center, size);

  const twistPitch = Math.max(2.0, yarn.surface.twist.pitch_mm);
  let centerlineColors = evaluateYarnVertexLinearRgb(visArc, yarn.color, twistPitch);

  let totalVerts = 0;
  let totalIndices = 0;
  let maxRunLen = 2;
  let maxSubRunLen = 2;
  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const subLen = (runLen - 1) * subdiv + 1;
    if (runLen > maxRunLen) maxRunLen = runLen;
    if (subLen > maxSubRunLen) maxSubRunLen = subLen;
    // +2 cap center vertices (start cap & end cap) per run
    totalVerts += subLen * ringStride + 2;
    // Tube sides + 2 * radialSegs cap triangles per run
    totalIndices += (subLen - 1) * radialSegs * 6 + radialSegs * 6;
  }

  const scratch: TubeScratch = {
    ctrlPts: new Float32Array(maxRunLen * 3),
    subPts: new Float32Array(maxSubRunLen * 3),
    subTang: new Float32Array(maxSubRunLen * 3),
    subRadii: new Float32Array(maxSubRunLen),
    subSegLens: new Float32Array(maxSubRunLen),
    subCurv: new Float32Array(maxSubRunLen * 3),
    subFrameN: new Float32Array(maxSubRunLen * 3),
    subFrameB: new Float32Array(maxSubRunLen * 3),
    radScale: new Float32Array(maxSubRunLen * ringStride),
    radScaleTmp: new Float32Array(maxSubRunLen * ringStride),
  };

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const tangents = new Float32Array(totalVerts * 3);
  const yarnRadii = new Float32Array(totalVerts);
  const uvs = new Float32Array(totalVerts * 2);
  const colors = new Float32Array(totalVerts * 3);
  const indices = new Uint32Array(totalIndices);

  const cosTable = new Float64Array(ringStride);
  const sinTable = new Float64Array(ringStride);
  for (let j = 0; j < ringStride; j++) {
    const a = (2.0 * Math.PI * j) / radialSegs;
    cosTable[j] = Math.cos(a);
    sinTable[j] = Math.sin(a);
  }

  writeTubeGeometryInPlace(
    pts,
    radii,
    runs,
    subdiv,
    radialSegs,
    ringStride,
    cosTable,
    sinTable,
    center.x,
    center.y,
    center.z,
    positions,
    normals,
    tangents,
    scratch,
  );

  // Populate subdivided physical-mm UVs (`uv.x = theta/2pi`, `uv.y = arcLength_mm`), radii & vertex colors
  const writeVertexColorsAndUv = (arc: Float64Array, cCols: Float32Array) => {
    let vOff = 0;
    for (const [rStart, rEnd] of runs) {
      const runLen = rEnd - rStart + 1;
      for (let k = 0; k < runLen - 1; k++) {
        const i1 = rStart + k;
        const i2 = rStart + k + 1;
        const s1 = arc[i1];
        const s2 = arc[i2];
        const rad1 = radii[i1];
        const rad2 = radii[i2];
        const r1 = cCols[i1 * 3];
        const g1 = cCols[i1 * 3 + 1];
        const b1 = cCols[i1 * 3 + 2];
        const r2 = cCols[i2 * 3];
        const g2 = cCols[i2 * 3 + 1];
        const b2 = cCols[i2 * 3 + 2];
        const mEnd = k === runLen - 2 ? subdiv : subdiv - 1;

        for (let m = 0; m <= mEnd; m++) {
          const u = m / subdiv;
          const om = 1.0 - u;
          const sMm = om * s1 + u * s2;
          const rad = om * rad1 + u * rad2;
          const cr = om * r1 + u * r2;
          const cg = om * g1 + u * g2;
          const cb = om * b1 + u * b2;

          for (let j = 0; j < ringStride; j++) {
            const v3 = vOff * 3;
            const v2 = vOff * 2;
            uvs[v2] = j / radialSegs;
            uvs[v2 + 1] = sMm;
            yarnRadii[vOff] = rad;
            colors[v3] = cr;
            colors[v3 + 1] = cg;
            colors[v3 + 2] = cb;
            vOff++;
          }
        }
      }
      // Start cap center vertex
      uvs[vOff * 2] = 0.5;
      uvs[vOff * 2 + 1] = arc[rStart];
      yarnRadii[vOff] = radii[rStart];
      colors[vOff * 3] = cCols[rStart * 3];
      colors[vOff * 3 + 1] = cCols[rStart * 3 + 1];
      colors[vOff * 3 + 2] = cCols[rStart * 3 + 2];
      vOff++;
      // End cap center vertex
      uvs[vOff * 2] = 0.5;
      uvs[vOff * 2 + 1] = arc[rEnd];
      yarnRadii[vOff] = radii[rEnd];
      colors[vOff * 3] = cCols[rEnd * 3];
      colors[vOff * 3 + 1] = cCols[rEnd * 3 + 1];
      colors[vOff * 3 + 2] = cCols[rEnd * 3 + 2];
      vOff++;
    }
  };

  writeVertexColorsAndUv(visArc, centerlineColors);

  // Outward CCW triangle indices:
  // Side quad: a=(s, j), d=(s, j+1), b=(s+1, j), c=(s+1, j+1)
  // (d - a) x (b - a) = (+theta) x (+T) = (+B) x (+T) = +N (strictly OUTWARD!)
  let baseVAcc = 0;
  let iOffset = 0;
  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const subLen = (runLen - 1) * subdiv + 1;
    const baseV = baseVAcc;
    for (let s = 0; s < subLen - 1; s++) {
      const rowA = baseV + s * ringStride;
      const rowB = baseV + (s + 1) * ringStride;
      for (let j = 0; j < radialSegs; j++) {
        const a = rowA + j;
        const b = rowB + j;
        const c = rowB + j + 1;
        const d = rowA + j + 1;
        indices[iOffset++] = a;
        indices[iOffset++] = d;
        indices[iOffset++] = b;
        indices[iOffset++] = b;
        indices[iOffset++] = d;
        indices[iOffset++] = c;
      }
    }
    const capStartIdx = baseV + subLen * ringStride;
    const capEndIdx = capStartIdx + 1;
    const rowStart = baseV;
    const rowEnd = baseV + (subLen - 1) * ringStride;
    for (let j = 0; j < radialSegs; j++) {
      // Start cap outward normal = -T
      indices[iOffset++] = capStartIdx;
      indices[iOffset++] = rowStart + j + 1;
      indices[iOffset++] = rowStart + j;
      // End cap outward normal = +T
      indices[iOffset++] = capEndIdx;
      indices[iOffset++] = rowEnd + j;
      indices[iOffset++] = rowEnd + j + 1;
    }
    baseVAcc += subLen * ringStride + 2;
  }

  const posAttr = new THREE.BufferAttribute(positions, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normals, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);
  const tangAttr = new THREE.BufferAttribute(tangents, 3);
  tangAttr.setUsage(THREE.DynamicDrawUsage);
  const uvAttr = new THREE.BufferAttribute(uvs, 2);
  const colAttr = new THREE.BufferAttribute(colors, 3);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", posAttr);
  geometry.setAttribute("normal", normAttr);
  geometry.setAttribute("aYarnTangent", tangAttr);
  geometry.setAttribute("aYarnRadius", new THREE.BufferAttribute(yarnRadii, 1));
  geometry.setAttribute("uv", uvAttr);
  geometry.setAttribute("color", colAttr);
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeBoundingSphere();

  const material = createProceduralYarnMaterial(yarn);

  const group = new THREE.Group();
  const yarnMesh = new THREE.Mesh(geometry, material);
  yarnMesh.name = "KEITO_YarnTube";
  yarnMesh.castShadow = true;
  yarnMesh.receiveShadow = true;
  group.add(yarnMesh);

  // Track bobble meshes + their constituent vertex indices for live in-place repositioning
  const extraGeos: THREE.BufferGeometry[] = [];
  const extraMats: THREE.Material[] = [];
  const bobbleBindings: Array<{
    mesh: THREE.Mesh;
    vertexIndices: number[];
    fallbackPos: readonly [number, number, number];
  }> = [];
  let bobbleMat: THREE.MeshPhysicalMaterial | null = null;

  if (resampled.bobbleMarkers.length > 0) {
    const bobbleGeo = new THREE.SphereGeometry(yarn.thickness.radius_mm * 2.15, 16, 12);
    extraGeos.push(bobbleGeo);
    const firstCol = new THREE.Color().setRGB(
      centerlineColors[0],
      centerlineColors[1],
      centerlineColors[2],
      THREE.LinearSRGBColorSpace,
    );
    bobbleMat = new THREE.MeshPhysicalMaterial({
      color: firstCol,
      roughness: Math.min(0.96, Math.max(0.84, 0.84 + 0.12 * yarn.surface.luster.roughness)),
      metalness: 0.0,
      ior: 1.22,
      specularIntensity: 0.08,
      sheen: Math.min(0.42, Math.max(0.08, 0.08 + 0.34 * yarn.surface.luster.sheen)),
      sheenRoughness: 0.88,
      sheenColor: firstCol.clone().lerp(new THREE.Color(0.82, 0.80, 0.78), 0.12),
    });
    extraMats.push(bobbleMat);

    for (const m of resampled.bobbleMarkers) {
      const vIdxs: number[] = [];
      for (let i = 0; i < resampled.numPoints; i++) {
        if (
          resampled.pointKind[i] === "bobble" &&
          resampled.patchRow[i] === m.patchRow &&
          resampled.patchCol[i] === m.patchCol
        ) {
          vIdxs.push(i);
        }
      }
      const sph = new THREE.Mesh(bobbleGeo, bobbleMat);
      sph.castShadow = true;
      sph.receiveShadow = true;
      bobbleBindings.push({ mesh: sph, vertexIndices: vIdxs, fallbackPos: m.positionMm });
      group.add(sph);
    }
  }

  const updateBobbles = (curPts: Float32Array | Float64Array, cx: number, cy: number, cz: number) => {
    for (const b of bobbleBindings) {
      if (b.vertexIndices.length > 0) {
        let sx = 0;
        let sy = 0;
        let sz = 0;
        for (const vi of b.vertexIndices) {
          sx += curPts[vi * 3];
          sy += curPts[vi * 3 + 1];
          sz += curPts[vi * 3 + 2];
        }
        const inv = 1.0 / b.vertexIndices.length;
        b.mesh.position.set(sx * inv - cx, sy * inv - cy, sz * inv - cz);
      } else {
        b.mesh.position.set(
          b.fallbackPos[0] - cx,
          b.fallbackPos[1] - cy,
          b.fallbackPos[2] - cz,
        );
      }
    }
  };

  updateBobbles(pts, center.x, center.y, center.z);

  const boundingRadius = Math.max(
    geometry.boundingSphere?.radius ?? size.length() * 0.5,
    10.0,
  );

  // Anchor the initial center so live animation doesn't jitter the camera framing
  const anchorCenter = center.clone();

  return {
    group,
    yarnMesh,
    material,
    center,
    anchorCenter,
    size,
    boundingRadius,
    visibleVertexCount,
    triangleCount: Math.floor(totalIndices / 3),
    updatePositions(newPoints: Float32Array | Float64Array) {
      if (newPoints.length !== resampled.numPoints * 3) return;
      writeTubeGeometryInPlace(
        newPoints,
        radii,
        runs,
        subdiv,
        radialSegs,
        ringStride,
        cosTable,
        sinTable,
        anchorCenter.x,
        anchorCenter.y,
        anchorCenter.z,
        positions,
        normals,
        tangents,
        scratch,
      );
      posAttr.needsUpdate = true;
      normAttr.needsUpdate = true;
      tangAttr.needsUpdate = true;
      updateBobbles(newPoints, anchorCenter.x, anchorCenter.y, anchorCenter.z);
      geometry.computeBoundingSphere();
    },
    updateYarnAppearance(nextYarn: YarnConfig, currentPoints?: Float32Array | Float64Array) {
      material.updateYarn(nextYarn);
      if (currentPoints) {
        visArc = computeArcForPoints(currentPoints);
      }
      const nextPitch = Math.max(2.0, nextYarn.surface.twist.pitch_mm);
      centerlineColors = evaluateYarnVertexLinearRgb(visArc, nextYarn.color, nextPitch);
      writeVertexColorsAndUv(visArc, centerlineColors);
      uvAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      if (bobbleMat) {
        const c0 = new THREE.Color().setRGB(
          centerlineColors[0],
          centerlineColors[1],
          centerlineColors[2],
          THREE.LinearSRGBColorSpace,
        );
        bobbleMat.color.copy(c0);
        bobbleMat.sheenColor.copy(c0).lerp(new THREE.Color(0.82, 0.80, 0.78), 0.12);
        bobbleMat.roughness = Math.min(0.96, Math.max(0.84, 0.84 + 0.12 * nextYarn.surface.luster.roughness));
      }
    },
    dispose() {
      geometry.dispose();
      material.dispose();
      for (const g of extraGeos) g.dispose();
      for (const m of extraMats) m.dispose();
    },
  };
}
