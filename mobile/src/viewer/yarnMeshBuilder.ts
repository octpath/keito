/**
 * High-performance Three.js yarn tube mesh builder using Parallel-Transport (Bishop) frames,
 * per-vertex slub radii, Oklab/melange/tweed/solid vertex colors, procedural ply-twist bump,
 * and zero-reallocation in-place `updatePositions()` for 60fps live relaxation animation.
 */

import * as THREE from "three";
import { evaluateYarnVertexLinearRgb } from "../core/models/color.ts";
import type { YarnConfig } from "../core/models/yarn.ts";
import { computeVisibleArcLengthsMm, type ResampledCenterline } from "../core/topology/resample.ts";

export interface BuiltYarnScene {
  readonly group: THREE.Group;
  readonly center: THREE.Vector3;
  readonly size: THREE.Vector3;
  readonly boundingRadius: number;
  readonly visibleVertexCount: number;
  readonly triangleCount: number;
  /**
   * Fast in-place update of tube `position` & `normal` buffers and bobble positions
   * without reallocating BufferGeometry, indices, UVs, vertex colors, or materials.
   */
  updatePositions(newPoints: Float32Array | Float64Array): void;
  dispose(): void;
}

/**
 * Create a seamless procedural 2D helical ply-twist bump map for Three.js MeshStandardMaterial.
 * Uses DataTexture so geometry construction is DOM-free and directly unit-testable.
 */
function createPlyTwistBumpTexture(yarn: YarnConfig): THREE.DataTexture {
  const size = 256;
  const data = new Uint8Array(size * size * 4);
  const plies = Math.max(1, Math.min(12, yarn.surface.twist.plies));
  const dirSign = yarn.surface.twist.direction === "Z" ? -1.0 : 1.0;
  const twoPi = 2.0 * Math.PI;
  for (let y = 0; y < size; y++) {
    const v = y / size; // along yarn length (1 repeat = 1 twist pitch)
    for (let x = 0; x < size; x++) {
      const u = x / size; // around circumference
      const phase = twoPi * (plies * u + dirSign * plies * v);
      // Rounded ply ridge profile
      const plyH = Math.pow(0.5 + 0.5 * Math.cos(phase), 0.72);
      // Fine fibrous micro-striation along ply direction
      const fiberPhase = twoPi * (plies * 6 * u + dirSign * plies * 6 * v);
      const fiberH = 0.5 + 0.5 * Math.sin(fiberPhase);
      const h = Math.max(0, Math.min(1, 0.82 * plyH + 0.18 * fiberH));
      const val = Math.round(h * 255);
      const p = (y * size + x) * 4;
      data[p] = val;
      data[p + 1] = val;
      data[p + 2] = val;
      data[p + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Extract contiguous visible vertex runs (`isDummy === 0`).
 * Falls back to full centerline if no vertices are non-dummy.
 */
function extractVisibleRuns(isDummy: Uint8Array): Array<[number, number]> {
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
 * Fill `positions` and `normals` buffers in-place along all visible runs using Bishop frames.
 */
function writeTubePositionsAndNormals(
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
): void {
  let vOffset = 0;

  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;

    // Initial tangent
    let tx = pts[(rStart + 1) * 3] - pts[rStart * 3];
    let ty = pts[(rStart + 1) * 3 + 1] - pts[rStart * 3 + 1];
    let tz = pts[(rStart + 1) * 3 + 2] - pts[rStart * 3 + 2];
    let tLen = Math.hypot(tx, ty, tz) || 1.0;
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;

    // Initial reference vector perpendicular to initial tangent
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

    // B = T x N
    let bx = ty * nz - tz * ny;
    let by = tz * nx - tx * nz;
    let bz = tx * ny - ty * nx;

    for (let k = 0; k < runLen; k++) {
      const idx = rStart + k;
      const px = pts[idx * 3] - cx;
      const py = pts[idx * 3 + 1] - cy;
      const pz = pts[idx * 3 + 2] - cz;

      if (k > 0) {
        let ntx: number;
        let nty: number;
        let ntz: number;
        if (k < runLen - 1) {
          ntx = pts[(idx + 1) * 3] - pts[(idx - 1) * 3];
          nty = pts[(idx + 1) * 3 + 1] - pts[(idx - 1) * 3 + 1];
          ntz = pts[(idx + 1) * 3 + 2] - pts[(idx - 1) * 3 + 2];
        } else {
          ntx = pts[idx * 3] - pts[(idx - 1) * 3];
          nty = pts[idx * 3 + 1] - pts[(idx - 1) * 3 + 1];
          ntz = pts[idx * 3 + 2] - pts[(idx - 1) * 3 + 2];
        }
        tLen = Math.hypot(ntx, nty, ntz);
        if (tLen > 1e-8) {
          ntx /= tLen;
          nty /= tLen;
          ntz /= tLen;
          // Parallel-transport N onto plane perpendicular to new tangent (Bishop frame)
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
      }

      const rad = radii[idx];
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

        normals[v3] = rnx;
        normals[v3 + 1] = rny;
        normals[v3 + 2] = rnz;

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
    overridePositions?: Float32Array | Float64Array;
  } = {},
): BuiltYarnScene {
  const radialSegs = options.radialSegments ?? (resampled.numPoints > 25000 ? 6 : 8);
  const ringStride = radialSegs + 1;

  const pts = options.overridePositions ?? resampled.points;
  const radii = resampled.radiiMm;
  const runs = extractVisibleRuns(resampled.isDummy);

  // Recompute visible arc length if overridePositions provided so gradient colors match relaxed yarn length
  let visArc: Float64Array;
  if (options.overridePositions) {
    const pts64 =
      options.overridePositions instanceof Float64Array
        ? options.overridePositions
        : Float64Array.from(options.overridePositions);
    visArc = computeVisibleArcLengthsMm(pts64, resampled.isDummy);
  } else {
    visArc = resampled.visibleArcLengths;
  }

  const center = new THREE.Vector3();
  const size = new THREE.Vector3();
  const visibleVertexCount = computeVisibleBounds(pts, runs, center, size);

  const twistPitch = Math.max(2.0, yarn.surface.twist.pitch_mm);
  const centerlineColors = evaluateYarnVertexLinearRgb(visArc, yarn.color, twistPitch);

  let totalVerts = 0;
  let totalIndices = 0;
  for (const [rStart, rEnd] of runs) {
    const len = rEnd - rStart + 1;
    totalVerts += len * ringStride;
    totalIndices += (len - 1) * radialSegs * 6;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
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

  writeTubePositionsAndNormals(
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
  );

  // Populate static UVs, vertex colors, and triangle indices once
  let vOffset = 0;
  let iOffset = 0;
  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const baseV = vOffset;
    for (let k = 0; k < runLen; k++) {
      const idx = rStart + k;
      const vCoord = visArc[idx] / twistPitch;
      const cr = centerlineColors[idx * 3];
      const cg = centerlineColors[idx * 3 + 1];
      const cb = centerlineColors[idx * 3 + 2];

      for (let j = 0; j < ringStride; j++) {
        const v3 = vOffset * 3;
        const v2 = vOffset * 2;
        uvs[v2] = j / radialSegs;
        uvs[v2 + 1] = vCoord;
        colors[v3] = cr;
        colors[v3 + 1] = cg;
        colors[v3 + 2] = cb;
        vOffset++;
      }
    }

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
  }

  const posAttr = new THREE.BufferAttribute(positions, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  const normAttr = new THREE.BufferAttribute(normals, 3);
  normAttr.setUsage(THREE.DynamicDrawUsage);

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", posAttr);
  geometry.setAttribute("normal", normAttr);
  geometry.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.computeBoundingSphere();

  const bumpTex = createPlyTwistBumpTexture(yarn);
  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: Math.max(0.35, Math.min(0.96, yarn.surface.luster.roughness)),
    metalness: 0.0,
    bumpMap: bumpTex,
    bumpScale: 0.22 * yarn.surface.twist.definition * yarn.thickness.radius_mm,
  });

  const group = new THREE.Group();
  const yarnMesh = new THREE.Mesh(geometry, material);
  yarnMesh.name = "KEITO_YarnTube";
  group.add(yarnMesh);

  // Track bobble meshes + their constituent vertex indices for live in-place repositioning
  const extraGeos: THREE.BufferGeometry[] = [];
  const extraMats: THREE.Material[] = [];
  const bobbleBindings: Array<{ mesh: THREE.Mesh; vertexIndices: number[]; fallbackPos: readonly [number, number, number] }> = [];

  if (resampled.bobbleMarkers.length > 0) {
    const bobbleGeo = new THREE.SphereGeometry(yarn.thickness.radius_mm * 2.15, 16, 12);
    extraGeos.push(bobbleGeo);
    const firstCol = new THREE.Color().setRGB(
      centerlineColors[0],
      centerlineColors[1],
      centerlineColors[2],
      THREE.LinearSRGBColorSpace,
    );
    const bobbleMat = new THREE.MeshStandardMaterial({
      color: firstCol,
      roughness: Math.max(0.45, yarn.surface.luster.roughness),
      bumpMap: bumpTex,
      bumpScale: 0.16 * yarn.thickness.radius_mm,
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
  const anchorCenterX = center.x;
  const anchorCenterY = center.y;
  const anchorCenterZ = center.z;

  return {
    group,
    center,
    size,
    boundingRadius,
    visibleVertexCount,
    triangleCount: Math.floor(totalIndices / 3),
    updatePositions(newPoints: Float32Array | Float64Array) {
      if (newPoints.length !== resampled.numPoints * 3) return;
      writeTubePositionsAndNormals(
        newPoints,
        radii,
        runs,
        ringStride,
        cosTable,
        sinTable,
        anchorCenterX,
        anchorCenterY,
        anchorCenterZ,
        positions,
        normals,
      );
      posAttr.needsUpdate = true;
      normAttr.needsUpdate = true;
      updateBobbles(newPoints, anchorCenterX, anchorCenterY, anchorCenterZ);
      geometry.computeBoundingSphere();
    },
    dispose() {
      geometry.dispose();
      material.dispose();
      bumpTex.dispose();
      for (const g of extraGeos) g.dispose();
      for (const m of extraMats) m.dispose();
    },
  };
}
