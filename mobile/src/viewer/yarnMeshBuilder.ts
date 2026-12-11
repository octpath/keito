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
 * Reusable zero-allocation scratch buffers for cubic B-spline subdivided Bishop tube sweeping.
 */
interface TubeScratch {
  readonly subPts: Float32Array;
  readonly subTang: Float32Array;
  readonly subRadii: Float32Array;
}

/**
 * Fill `positions`, `normals`, and `tangents` buffers in-place along all visible runs:
 * 1) Subdivide each coarse physics polyline via clamped uniform cubic B-spline (`subdiv = 2..3`)
 *    with phantom endpoint reflection so tight knit bends round smoothly like Blender NURBS bevels.
 * 2) Compute exact analytical C^1 B-spline tangents directly from B'(u) (zero corner kinks).
 * 3) Sweep Parallel-Transport (Bishop) frames with pure circular cross-sections & continuous
 *    radial normals (matching Blender's tube sweep; zero cut-ring flange steps or dark creases).
 */
function writeTubeGeometryInPlace(
  pts: Float32Array | Float64Array,
  radii: Float64Array,
  runs: Array<[number, number]>,
  subdiv: number,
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
  const { subPts, subTang, subRadii } = scratch;
  let vOffset = 0;

  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const subLen = (runLen - 1) * subdiv + 1;

    // Pass 1: Evaluate uniform cubic B-spline positions, analytical tangents & interpolated radii
    // Using phantom reflected endpoints P_{-1} = 2*P_0 - P_1 and P_L = 2*P_{L-1} - P_{L-2}
    // guarantees exact endpoint interpolation + C^2 continuity across every interior bend.
    let sIdx = 0;
    for (let k = 0; k < runLen - 1; k++) {
      const i1 = rStart + k;
      const i2 = rStart + k + 1;

      const p1x = pts[i1 * 3];
      const p1y = pts[i1 * 3 + 1];
      const p1z = pts[i1 * 3 + 2];
      const p2x = pts[i2 * 3];
      const p2y = pts[i2 * 3 + 1];
      const p2z = pts[i2 * 3 + 2];

      let p0x: number;
      let p0y: number;
      let p0z: number;
      if (k > 0) {
        const i0 = rStart + k - 1;
        p0x = pts[i0 * 3];
        p0y = pts[i0 * 3 + 1];
        p0z = pts[i0 * 3 + 2];
      } else {
        p0x = 2.0 * p1x - p2x;
        p0y = 2.0 * p1y - p2y;
        p0z = 2.0 * p1z - p2z;
      }

      let p3x: number;
      let p3y: number;
      let p3z: number;
      if (k + 2 < runLen) {
        const i3 = rStart + k + 2;
        p3x = pts[i3 * 3];
        p3y = pts[i3 * 3 + 1];
        p3z = pts[i3 * 3 + 2];
      } else {
        p3x = 2.0 * p2x - p1x;
        p3y = 2.0 * p2y - p1y;
        p3z = 2.0 * p2z - p1z;
      }

      const r1 = radii[i1];
      const r2 = radii[i2];
      const mEnd = k === runLen - 2 ? subdiv : subdiv - 1;

      for (let m = 0; m <= mEnd; m++) {
        const u = m / subdiv;
        const u2 = u * u;
        const u3 = u2 * u;
        const om = 1.0 - u;

        // Uniform cubic B-spline position basis
        const w0 = (om * om * om) / 6.0;
        const w1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0;
        const w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0;
        const w3 = u3 / 6.0;

        const s3 = sIdx * 3;
        subPts[s3] = w0 * p0x + w1 * p1x + w2 * p2x + w3 * p3x - cx;
        subPts[s3 + 1] = w0 * p0y + w1 * p1y + w2 * p2y + w3 * p3y - cy;
        subPts[s3 + 2] = w0 * p0z + w1 * p1z + w2 * p2z + w3 * p3z - cz;

        // Exact analytical cubic B-spline tangent derivative B'(u)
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

    // Pass 2: Sweep smooth Parallel-Transport (Bishop) frames with pure radial normals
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
      const px = subPts[s3];
      const py = subPts[s3 + 1];
      const pz = subPts[s3 + 2];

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

      const rad = subRadii[s];

      for (let j = 0; j < ringStride; j++) {
        const ca = cosTable[j];
        const sa = sinTable[j];
        const rnx = ca * nx + sa * bx;
        const rny = ca * ny + sa * by;
        const rnz = ca * nz + sa * bz;

        const v3 = vOffset * 3;
        positions[v3] = px + rad * rnx;
        positions[v3 + 1] = py + rad * rny;
        positions[v3 + 2] = pz + rad * rnz;

        // Pure continuous radial Bishop normal (never face-averaged -> zero dark ring creases)
        normals[v3] = rnx;
        normals[v3 + 1] = rny;
        normals[v3 + 2] = rnz;

        tangents[v3] = tx;
        tangents[v3 + 1] = ty;
        tangents[v3 + 2] = tz;

        vOffset++;
      }
    }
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
    (resampled.numPoints > 25000 ? 6 : resampled.numPoints > 16000 ? 8 : 10);
  const subdiv = Math.max(
    1,
    Math.min(4, Math.round(options.subdivisions ?? (resampled.numPoints > 16000 ? 2 : 3))),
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
  let maxSubRunLen = 2;
  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const subLen = (runLen - 1) * subdiv + 1;
    if (subLen > maxSubRunLen) maxSubRunLen = subLen;
    totalVerts += subLen * ringStride;
    totalIndices += (subLen - 1) * radialSegs * 6;
  }

  const scratch: TubeScratch = {
    subPts: new Float32Array(maxSubRunLen * 3),
    subTang: new Float32Array(maxSubRunLen * 3),
    subRadii: new Float32Array(maxSubRunLen),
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
    }
  };

  writeVertexColorsAndUv(visArc, centerlineColors);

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
        indices[iOffset++] = b;
        indices[iOffset++] = d;
        indices[iOffset++] = b;
        indices[iOffset++] = c;
        indices[iOffset++] = d;
      }
    }
    baseVAcc += subLen * ringStride;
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
