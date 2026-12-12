import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  compileRelaxationProblem,
  generateTopology,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  resampleTopology,
  runCpuRelaxationAsync,
} from "../src/core/index.ts";
import { buildYarnMesh, extractVisibleRuns } from "../src/viewer/yarnMeshBuilder.ts";

describe("Three.js Yarn Tube Mesh Builder", () => {
  const yarns = new Map(loadPresetYarns().map((y) => [y.id, y.config]));
  const patches = new Map(loadPresetPatches().map((p) => [p.id, p.patch]));

  it("builds valid finite BufferGeometry for flat aran swatch", () => {
    const yarn = yarns.get("wool_solid_aran")!;
    const patch = patches.get("aran_diamond_15x12")!;
    const res = resampleTopology(generateTopology(patch, yarn), yarn);
    const built = buildYarnMesh(res, yarn);

    expect(built.visibleVertexCount).toBeGreaterThan(1000);
    expect(built.triangleCount).toBeGreaterThan(10000);
    expect(built.boundingRadius).toBeGreaterThan(10);

    const mesh = built.group.getObjectByName("KEITO_YarnTube") as THREE.Mesh;
    expect(mesh).toBeDefined();
    const pos = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    const col = mesh.geometry.getAttribute("color") as THREE.BufferAttribute;
    let posOk = true;
    for (let i = 0; i < pos.array.length; i++) {
      if (!Number.isFinite(pos.array[i])) {
        posOk = false;
        break;
      }
    }
    expect(posOk).toBe(true);
    let colOk = true;
    for (let i = 0; i < col.array.length; i++) {
      const c = col.array[i];
      if (!Number.isFinite(c) || c < 0 || c > 1) {
        colOk = false;
        break;
      }
    }
    expect(colOk).toBe(true);

    // Verify zero-reallocation in-place updatePositions updates vertex buffer cleanly
    const origX0 = pos.array[0];
    const shifted = new Float32Array(res.numPoints * 3);
    for (let i = 0; i < shifted.length; i++) {
      shifted[i] = res.points[i] + (i % 3 === 2 ? 1.5 : 0.0);
    }
    built.updatePositions(shifted);
    expect(mesh.geometry.getAttribute("position")).toBe(pos); // exact same BufferAttribute instance!
    expect(Math.abs(pos.array[0] - origX0)).toBeLessThan(1e-3);
    built.dispose();
  });

  it("renders bobble markers and circular gradient hat cleanly", () => {
    const gradientYarn = yarns.get("variegated_autumn_dk")!;
    const beanie = patches.get("beanie_rib_crown_hat")!;
    const beanieBuilt = buildYarnMesh(
      resampleTopology(generateTopology(beanie, gradientYarn), gradientYarn),
      gradientYarn,
    );
    expect(beanieBuilt.triangleCount).toBeGreaterThan(50000);
    expect(beanieBuilt.size.x).toBeGreaterThan(50);
    expect(beanieBuilt.size.y).toBeGreaterThan(50);
    beanieBuilt.dispose();

    const slubYarn = yarns.get("handspun_slub_aran")!;
    const bobblePatch = parsePatchText("k,k,mb,k,k\nk,p,k,p,k\nk,k,k,k,k", { name: "bobble_test" });
    const bobbleBuilt = buildYarnMesh(
      resampleTopology(generateTopology(bobblePatch, slubYarn), slubYarn),
      slubYarn,
    );
    // 1 yarn tube + 1 bobble sphere
    expect(bobbleBuilt.group.children.length).toBe(2);
    bobbleBuilt.dispose();
  });

  it("guarantees zero swallowtail folds, outward CCW winding, and smooth radius transitions after relaxation", async () => {
    const bulky = yarns.get("undyed_heather_bulky")!;
    const radialSegs = 10;
    const ringStride = radialSegs + 1;
    const subdiv = 3;

    for (const patchId of ["aran_twin_cables_14x10", "seed_swatch_10x10"] as const) {
      const patch = patches.get(patchId)!;
      const res = resampleTopology(generateTopology(patch, bulky), bulky);
      const prob = compileRelaxationProblem(res, bulky, { quality: "fast" });
      const relaxed = await runCpuRelaxationAsync(prob, { snapshotInterval: 100, yieldInterval: 40 });

      const built = buildYarnMesh(res, bulky, { radialSegments: radialSegs, subdivisions: subdiv });
      built.updatePositions(relaxed.positions);

      const pos = built.yarnMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
      const norm = built.yarnMesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
      const tang = built.yarnMesh.geometry.getAttribute("aYarnTangent") as THREE.BufferAttribute;
      const idx = built.yarnMesh.geometry.getIndex()!;

      expect(built.yarnMesh.castShadow).toBe(true);
      expect(built.yarnMesh.receiveShadow).toBe(true);
      expect(built.material.side).toBe(THREE.FrontSide);

      // 1. Outward CCW winding check across 100% of triangles (prevents WebGL FrontSide culling!)
      let invertedFaces = 0;
      const triCount = Math.floor(idx.count / 3);
      for (let t = 0; t < triCount; t++) {
        const i0 = idx.getX(t * 3);
        const i1 = idx.getX(t * 3 + 1);
        const i2 = idx.getX(t * 3 + 2);
        const e1x = pos.getX(i1) - pos.getX(i0);
        const e1y = pos.getY(i1) - pos.getY(i0);
        const e1z = pos.getZ(i1) - pos.getZ(i0);
        const e2x = pos.getX(i2) - pos.getX(i0);
        const e2y = pos.getY(i2) - pos.getY(i0);
        const e2z = pos.getZ(i2) - pos.getZ(i0);
        const fnx = e1y * e2z - e1z * e2y;
        const fny = e1z * e2x - e1x * e2z;
        const fnz = e1x * e2y - e1y * e2x;
        const fLen = Math.hypot(fnx, fny, fnz);
        if (fLen < 1e-10) continue;
        const vnx = norm.getX(i0) + norm.getX(i1) + norm.getX(i2);
        const vny = norm.getY(i0) + norm.getY(i1) + norm.getY(i2);
        const vnz = norm.getZ(i0) + norm.getZ(i1) + norm.getZ(i2);
        if (fnx * vnx + fny * vny + fnz * vnz <= 0) {
          invertedFaces++;
        }
      }
      expect(invertedFaces).toBe(0);

      // 2. Zero swallowtail backward folds & bounded effective radius rate-of-change (< 0.08)
      const runs = extractVisibleRuns(res.isDummy);
      let backwardFolds = 0;
      let maxRadiusRate = 0;
      let maxNormErr = 0;
      let maxTangErr = 0;
      let baseV = 0;

      for (const [rStart, rEnd] of runs) {
        const subLen = (rEnd - rStart) * subdiv + 1;
        const prevRad = new Float64Array(ringStride);
        let prevCx = 0;
        let prevCy = 0;
        let prevCz = 0;

        for (let s = 0; s < subLen; s++) {
          const row = baseV + s * ringStride;
          // Compute exact centerline via opposing ring diameter pairs (invariant to one-sided inner compression?
          // Use the uncompressed outer arc midpoint or check per-angle radius rate directly!)
          // Actually compute ring center as mean of ring vertices for ds, and use max-pair center
          let cx = 0;
          let cy = 0;
          let cz = 0;
          for (let j = 0; j < radialSegs; j++) {
            cx += pos.getX(row + j);
            cy += pos.getY(row + j);
            cz += pos.getZ(row + j);
            const nErr = Math.abs(
              Math.hypot(norm.getX(row + j), norm.getY(row + j), norm.getZ(row + j)) - 1.0,
            );
            if (nErr > maxNormErr) maxNormErr = nErr;
            const tErr = Math.abs(
              Math.hypot(tang.getX(row + j), tang.getY(row + j), tang.getZ(row + j)) - 1.0,
            );
            if (tErr > maxTangErr) maxTangErr = tErr;
          }
          cx /= radialSegs;
          cy /= radialSegs;
          cz /= radialSegs;

          const ds = s > 0 ? Math.hypot(cx - prevCx, cy - prevCy, cz - prevCz) : 0;
          for (let j = 0; j < ringStride; j++) {
            const r = Math.hypot(pos.getX(row + j) - cx, pos.getY(row + j) - cy, pos.getZ(row + j) - cz);
            expect(Number.isFinite(r)).toBe(true);
            if (s > 0 && ds > 0.05) {
              const rate = Math.abs(r - prevRad[j]) / ds;
              if (rate > maxRadiusRate) maxRadiusRate = rate;
            }
            prevRad[j] = r;
          }

          if (s > 0) {
            const rowPrev = baseV + (s - 1) * ringStride;
            const tx = 0.5 * (tang.getX(rowPrev) + tang.getX(row));
            const ty = 0.5 * (tang.getY(rowPrev) + tang.getY(row));
            const tz = 0.5 * (tang.getZ(rowPrev) + tang.getZ(row));
            const tLen = Math.hypot(tx, ty, tz) || 1.0;
            for (let j = 0; j < ringStride; j++) {
              const dx = pos.getX(row + j) - pos.getX(rowPrev + j);
              const dy = pos.getY(row + j) - pos.getY(rowPrev + j);
              const dz = pos.getZ(row + j) - pos.getZ(rowPrev + j);
              if ((dx * tx + dy * ty + dz * tz) / tLen <= 0) {
                backwardFolds++;
              }
            }
          }
          prevCx = cx;
          prevCy = cy;
          prevCz = cz;
        }
        baseV += subLen * ringStride + 2;
      }

      expect(maxNormErr).toBeLessThan(1e-3);
      expect(maxTangErr).toBeLessThan(1e-3);
      expect(backwardFolds).toBe(0);
      expect(maxRadiusRate).toBeLessThan(0.08);
      built.dispose();
    }
  }, 30_000);

  it("handles full-size 96x56 cabled beanie (>100k verts) safely with Uint32 indices, auto-scaled mesh, and per-step progress", async () => {
    const cake = yarns.get("long_gradient_cake_dk")!;
    const fullBeanie = patches.get("cabled_beanie_96x56")!;
    const topo = generateTopology(fullBeanie, cake);
    const res = resampleTopology(topo, cake);
    expect(res.numPoints).toBeGreaterThan(100_000);

    const prob = compileRelaxationProblem(res, cake, { config: { iterations: 2 } });
    expect(prob.numPoints).toBe(res.numPoints);

    const built = buildYarnMesh(res, cake);
    const geom = built.yarnMesh.geometry;
    const pos = geom.getAttribute("position") as THREE.BufferAttribute;
    const idx = geom.getIndex()!;
    // Must use 32-bit indices (>65,535 verts) and auto-scale subdiv=1, radialSegs=5 to stay mobile-safe
    expect(idx.array).toBeInstanceOf(Uint32Array);
    expect(pos.count).toBeGreaterThan(65_535);
    expect(pos.count).toBeLessThan(1_500_000);
    expect(built.triangleCount).toBeLessThan(2_200_000);
    expect(Number.isFinite(built.boundingRadius)).toBe(true);
    expect(built.boundingRadius).toBeGreaterThan(40);

    // Verify zero index overflow and zero NaN on sampled & boundary vertices
    let maxIdx = 0;
    for (let i = 0; i < idx.count; i += 97) {
      const v = idx.getX(i);
      if (v > maxIdx) maxIdx = v;
    }
    expect(maxIdx).toBeLessThan(pos.count);
    for (let i = 0; i < pos.array.length; i += 101) {
      expect(Number.isFinite(pos.array[i])).toBe(true);
    }

    // Run 2 steps via CPU solver and verify per-step progress fires immediately (no frozen UI)
    const stepsSeen: number[] = [];
    const rel = await runCpuRelaxationAsync(prob, {
      snapshotInterval: 1,
      yieldInterval: 1,
      onProgress: (ev) => stepsSeen.push(ev.step),
    });
    expect(rel.iterations).toBe(2);
    expect(stepsSeen).toEqual([1, 2]);
    expect(Number.isFinite(rel.finalEnergy)).toBe(true);

    built.updatePositions(rel.positions);
    for (let i = 0; i < pos.array.length; i += 101) {
      expect(Number.isFinite(pos.array[i])).toBe(true);
    }
    built.dispose();
  }, 45_000);
});
