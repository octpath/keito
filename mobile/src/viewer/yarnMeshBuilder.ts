/**
 * High-performance Three.js yarn tube mesh builder using Parallel-Transport (Bishop) frames,
 * physical-millimeter UVs (`uv.x = theta / 2pi`, `uv.y = visibleArcLength_mm`), per-vertex slub
 * radii (`aYarnRadius`), centerline tangents (`aYarnTangent`), procedural PBR yarn material,
 * and zero-reallocation in-place `updatePositions()` for 60fps live relaxation animation.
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
 * Reusable zero-allocation scratch buffers for curvature-adaptive Bishop tube sweeping.
 */
interface TubeScratch {
  readonly rawTang: Float32Array;
  readonly smoothTang: Float32Array;
  readonly segLens: Float32Array;
  readonly curv: Float32Array;
}

/**
 * Fill `positions`, `normals`, and `tangents` buffers in-place along all visible runs
 * using Parallel-Transport (Bishop) frames with smooth inner-bend curvature compression
 * so bulky yarn tubes never self-intersect or form spikes on tight curves.
 */
function writeTubeGeometryInPlace(
  pts: Float32Array | Float64Array,
  radii: Float64Array,
  runs: Array<[number, number]>,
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
  const { rawTang, smoothTang, segLens, curv } = scratch;
  let vOffset = 0;

  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;

    // Pass 1: Compute per-vertex raw tangents & segment lengths along this run
    for (let k = 0; k < runLen; k++) {
      const idx = rStart + k;
      let dx: number;
      let dy: number;
      let dz: number;
      if (k === 0) {
        dx = pts[(idx + 1) * 3] - pts[idx * 3];
        dy = pts[(idx + 1) * 3 + 1] - pts[idx * 3 + 1];
        dz = pts[(idx + 1) * 3 + 2] - pts[idx * 3 + 2];
      } else if (k === runLen - 1) {
        dx = pts[idx * 3] - pts[(idx - 1) * 3];
        dy = pts[idx * 3 + 1] - pts[(idx - 1) * 3 + 1];
        dz = pts[idx * 3 + 2] - pts[(idx - 1) * 3 + 2];
      } else {
        dx = pts[(idx + 1) * 3] - pts[(idx - 1) * 3];
        dy = pts[(idx + 1) * 3 + 1] - pts[(idx - 1) * 3 + 1];
        dz = pts[(idx + 1) * 3 + 2] - pts[(idx - 1) * 3 + 2];
      }
      const len = Math.hypot(dx, dy, dz) || 1.0;
      const k3 = k * 3;
      rawTang[k3] = dx / len;
      rawTang[k3 + 1] = dy / len;
      rawTang[k3 + 2] = dz / len;

      if (k < runLen - 1) {
        const sdx = pts[(idx + 1) * 3] - pts[idx * 3];
        const sdy = pts[(idx + 1) * 3 + 1] - pts[idx * 3 + 1];
        const sdz = pts[(idx + 1) * 3 + 2] - pts[idx * 3 + 2];
        segLens[k] = Math.max(Math.hypot(sdx, sdy, sdz), 1e-4);
      }
    }

    // Pass 2: Light [0.25, 0.50, 0.25] tangent smoothing to eliminate 1-vertex Bishop frame kinks
    for (let k = 0; k < runLen; k++) {
      const k3 = k * 3;
      let sx: number;
      let sy: number;
      let sz: number;
      if (k === 0 || k === runLen - 1) {
        sx = rawTang[k3];
        sy = rawTang[k3 + 1];
        sz = rawTang[k3 + 2];
      } else {
        const p3 = (k - 1) * 3;
        const n3 = (k + 1) * 3;
        sx = 0.25 * rawTang[p3] + 0.50 * rawTang[k3] + 0.25 * rawTang[n3];
        sy = 0.25 * rawTang[p3 + 1] + 0.50 * rawTang[k3 + 1] + 0.25 * rawTang[n3 + 1];
        sz = 0.25 * rawTang[p3 + 2] + 0.50 * rawTang[k3 + 2] + 0.25 * rawTang[n3 + 2];
      }
      const sLen = Math.hypot(sx, sy, sz) || 1.0;
      smoothTang[k3] = sx / sLen;
      smoothTang[k3 + 1] = sy / sLen;
      smoothTang[k3 + 2] = sz / sLen;
    }

    // Pass 3: Discrete curvature vector kappa_k = dT/ds pointing toward the concave inside of bends
    for (let k = 0; k < runLen; k++) {
      const k3 = k * 3;
      if (k === 0) {
        const inv = 1.0 / segLens[0];
        curv[k3] = (smoothTang[3] - smoothTang[0]) * inv;
        curv[k3 + 1] = (smoothTang[4] - smoothTang[1]) * inv;
        curv[k3 + 2] = (smoothTang[5] - smoothTang[2]) * inv;
      } else if (k === runLen - 1) {
        const inv = 1.0 / segLens[runLen - 2];
        const p3 = (k - 1) * 3;
        curv[k3] = (smoothTang[k3] - smoothTang[p3]) * inv;
        curv[k3 + 1] = (smoothTang[k3 + 1] - smoothTang[p3 + 1]) * inv;
        curv[k3 + 2] = (smoothTang[k3 + 2] - smoothTang[p3 + 2]) * inv;
      } else {
        const inv = 1.0 / (segLens[k - 1] + segLens[k]);
        const p3 = (k - 1) * 3;
        const n3 = (k + 1) * 3;
        curv[k3] = (smoothTang[n3] - smoothTang[p3]) * inv;
        curv[k3 + 1] = (smoothTang[n3 + 1] - smoothTang[p3 + 1]) * inv;
        curv[k3 + 2] = (smoothTang[n3 + 2] - smoothTang[p3 + 2]) * inv;
      }
    }

    // Initial Bishop frame at k = 0
    let tx = smoothTang[0];
    let ty = smoothTang[1];
    let tz = smoothTang[2];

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

    const runBaseVert = vOffset;

    for (let k = 0; k < runLen; k++) {
      const idx = rStart + k;
      const k3 = k * 3;
      const px = pts[idx * 3] - cx;
      const py = pts[idx * 3 + 1] - cy;
      const pz = pts[idx * 3 + 2] - cz;

      if (k > 0) {
        const ntx = smoothTang[k3];
        const nty = smoothTang[k3 + 1];
        const ntz = smoothTang[k3 + 2];
        // Parallel-transport N onto plane perpendicular to smoothed tangent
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

      const rad = radii[idx];
      const kx = curv[k3];
      const ky = curv[k3 + 1];
      const kz = curv[k3 + 2];

      for (let j = 0; j < ringStride; j++) {
        const ca = cosTable[j];
        const sa = sinTable[j];
        const rnx = ca * nx + sa * bx;
        const rny = ca * ny + sa * by;
        const rnz = ca * nz + sa * bz;

        // Smooth inner-bend soft compression: r_eff * kappa < 1/1.35 (~0.74) < 1.0 for ALL
        // curvatures, mathematically preventing concave ring crossover and sharp inward spikes
        // while keeping the convex outside of every loop at 100% full plump yarn radius.
        const kDotU = rnx * kx + rny * ky + rnz * kz;
        const radEff = kDotU > 0.0 ? rad / (1.0 + 1.35 * rad * kDotU) : rad;

        const v3 = vOffset * 3;
        positions[v3] = px + radEff * rnx;
        positions[v3 + 1] = py + radEff * rny;
        positions[v3 + 2] = pz + radEff * rnz;

        normals[v3] = rnx;
        normals[v3 + 1] = rny;
        normals[v3 + 2] = rnz;

        tangents[v3] = tx;
        tangents[v3 + 1] = ty;
        tangents[v3 + 2] = tz;

        vOffset++;
      }
    }

    // Pass 4: Safety monotonicity guard along each longitudinal fiber j to eliminate any residual
    // backward ring fold at extreme 1-vertex tight kinks without altering smooth outer surfaces.
    for (let k = 0; k < runLen - 1; k++) {
      const k3 = k * 3;
      const n3 = (k + 1) * 3;
      let stx = smoothTang[k3] + smoothTang[n3];
      let sty = smoothTang[k3 + 1] + smoothTang[n3 + 1];
      let stz = smoothTang[k3 + 2] + smoothTang[n3 + 2];
      const sLen = Math.hypot(stx, sty, stz);
      if (sLen < 1e-6) continue;
      stx /= sLen;
      sty /= sLen;
      stz /= sLen;
      const minStep = 0.04 * segLens[k];

      const rowA = runBaseVert + k * ringStride;
      const rowB = runBaseVert + (k + 1) * ringStride;
      for (let j = 0; j < ringStride; j++) {
        const a3 = (rowA + j) * 3;
        const b3 = (rowB + j) * 3;
        const dpx = positions[b3] - positions[a3];
        const dpy = positions[b3 + 1] - positions[a3 + 1];
        const dpz = positions[b3 + 2] - positions[a3 + 2];
        const proj = dpx * stx + dpy * sty + dpz * stz;
        if (proj < minStep) {
          const shift = 0.5 * (minStep - proj);
          positions[a3] -= shift * stx;
          positions[a3 + 1] -= shift * sty;
          positions[a3 + 2] -= shift * stz;
          positions[b3] += shift * stx;
          positions[b3 + 1] += shift * sty;
          positions[b3 + 2] += shift * stz;
        }
      }
    }
  }
}

export function buildYarnMesh(
  resampled: ResampledCenterline,
  yarn: YarnConfig,
  options: {
    radialSegments?: number;
    overridePositions?: Float32Array | Float64Array;
  } = {},
): BuiltYarnScene {
  const radialSegs = options.radialSegments ?? (resampled.numPoints > 25000 ? 6 : 8);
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
  for (const [rStart, rEnd] of runs) {
    const len = rEnd - rStart + 1;
    if (len > maxRunLen) maxRunLen = len;
    totalVerts += len * ringStride;
    totalIndices += (len - 1) * radialSegs * 6;
  }

  const scratch: TubeScratch = {
    rawTang: new Float32Array(maxRunLen * 3),
    smoothTang: new Float32Array(maxRunLen * 3),
    segLens: new Float32Array(maxRunLen),
    curv: new Float32Array(maxRunLen * 3),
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

  // Populate physical-mm UVs (`uv.x = theta/2pi`, `uv.y = arcLength_mm`), radii, vertex colors, indices
  const writeVertexColorsAndUv = (arc: Float64Array, cCols: Float32Array) => {
    let vOff = 0;
    for (const [rStart, rEnd] of runs) {
      const runLen = rEnd - rStart + 1;
      for (let k = 0; k < runLen; k++) {
        const idx = rStart + k;
        const sMm = arc[idx];
        const rad = radii[idx];
        const cr = cCols[idx * 3];
        const cg = cCols[idx * 3 + 1];
        const cb = cCols[idx * 3 + 2];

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
  };

  writeVertexColorsAndUv(visArc, centerlineColors);

  let baseVAcc = 0;
  let iOffset = 0;
  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const baseV = baseVAcc;
    for (let k = 0; k < runLen - 1; k++) {
      const rowA = baseV + k * ringStride;
      const rowB = baseV + (k + 1) * ringStride;
      for (let j = 0; j < radialSegs; j++) {
        const a = rowA + j;
        const b = rowB + j;
        const c = rowB + j + 1;
        const d = rowA + j + 1;
        indices[iOffset++] = a;
        indices[iOffset++] = b;
        indices[iOffset++] = d;
        indices[iOffset++] = b;
        indices[iOffset++] = c;
        indices[iOffset++] = d;
      }
    }
    baseVAcc += runLen * ringStride;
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
