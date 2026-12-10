/**
 * High-performance Three.js yarn tube mesh builder using Parallel-Transport (Bishop) frames,
 * per-vertex slub radii, Oklab/melange/tweed/solid vertex colors, and procedural ply-twist bump.
 */

import * as THREE from "three";
import { evaluateYarnVertexLinearRgb } from "../core/models/color.ts";
import type { YarnConfig } from "../core/models/yarn.ts";
import type { ResampledCenterline } from "../core/topology/resample.ts";

export interface BuiltYarnScene {
  readonly group: THREE.Group;
  readonly center: THREE.Vector3;
  readonly size: THREE.Vector3;
  readonly boundingRadius: number;
  readonly visibleVertexCount: number;
  readonly triangleCount: number;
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

export function buildYarnMesh(
  resampled: ResampledCenterline,
  yarn: YarnConfig,
  options: { radialSegments?: number } = {},
): BuiltYarnScene {
  const radialSegs = options.radialSegments ?? (resampled.numPoints > 25000 ? 6 : 8);
  const ringStride = radialSegs + 1;

  const pts = resampled.points;
  const radii = resampled.radiiMm;
  const visArc = resampled.visibleArcLengths;
  const runs = extractVisibleRuns(resampled.isDummy);

  // Compute bounding box over visible points to center the mesh at (0, 0, 0)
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
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const cz = 0.5 * (minZ + maxZ);
  const size = new THREE.Vector3(
    Math.max(1, maxX - minX),
    Math.max(1, maxY - minY),
    Math.max(1, maxZ - minZ),
  );
  const center = new THREE.Vector3(cx, cy, cz);

  // Pre-evaluate per-centerline linear RGB vertex colors along visible arc length
  const twistPitch = Math.max(2.0, yarn.surface.twist.pitch_mm);
  const centerlineColors = evaluateYarnVertexLinearRgb(visArc, yarn.color, twistPitch);

  // Pre-calculate exact vertex & index buffer sizes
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

  // Precompute unit circle cosines/sines
  const cosTable = new Float64Array(ringStride);
  const sinTable = new Float64Array(ringStride);
  for (let j = 0; j < ringStride; j++) {
    const a = (2.0 * Math.PI * j) / radialSegs;
    cosTable[j] = Math.cos(a);
    sinTable[j] = Math.sin(a);
  }

  let vOffset = 0;
  let iOffset = 0;

  for (const [rStart, rEnd] of runs) {
    const runLen = rEnd - rStart + 1;
    const baseV = vOffset;

    // Initial tangent
    let tx = pts[(rStart + 1) * 3] - pts[rStart * 3];
    let ty = pts[(rStart + 1) * 3 + 1] - pts[rStart * 3 + 1];
    let tz = pts[(rStart + 1) * 3 + 2] - pts[rStart * 3 + 2];
    let tLen = Math.hypot(tx, ty, tz) || 1.0;
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;

    // Initial reference vector perpendicular to initial tangent
    let rx = Math.abs(tz) < 0.9 ? 0.0 : 1.0;
    let ry = 0.0;
    let rz = Math.abs(tz) < 0.9 ? 1.0 : 0.0;
    // N = normalize(R - (R·T) T)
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
      const vCoord = visArc[idx] / twistPitch;
      const cr = centerlineColors[idx * 3];
      const cg = centerlineColors[idx * 3 + 1];
      const cb = centerlineColors[idx * 3 + 2];

      for (let j = 0; j < ringStride; j++) {
        const ca = cosTable[j];
        const sa = sinTable[j];
        const rnx = ca * nx + sa * bx;
        const rny = ca * ny + sa * by;
        const rnz = ca * nz + sa * bz;

        const v3 = vOffset * 3;
        const v2 = vOffset * 2;
        positions[v3] = px + rad * rnx;
        positions[v3 + 1] = py + rad * rny;
        positions[v3 + 2] = pz + rad * rnz;

        normals[v3] = rnx;
        normals[v3 + 1] = rny;
        normals[v3 + 2] = rnz;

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

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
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

  // Optional bobble (mb) plush spheres positioned at BobbleMarkers
  const extraGeos: THREE.BufferGeometry[] = [];
  const extraMats: THREE.Material[] = [];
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
      const sph = new THREE.Mesh(bobbleGeo, bobbleMat);
      sph.position.set(m.positionMm[0] - cx, m.positionMm[1] - cy, m.positionMm[2] - cz);
      group.add(sph);
    }
  }

  const boundingRadius = Math.max(
    geometry.boundingSphere?.radius ?? size.length() * 0.5,
    10.0,
  );

  return {
    group,
    center,
    size,
    boundingRadius,
    visibleVertexCount,
    triangleCount: Math.floor(totalIndices / 3),
    dispose() {
      geometry.dispose();
      material.dispose();
      bumpTex.dispose();
      for (const g of extraGeos) g.dispose();
      for (const m of extraMats) m.dispose();
    },
  };
}
