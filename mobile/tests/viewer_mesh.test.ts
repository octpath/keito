import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  generateTopology,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  resampleTopology,
} from "../src/core/index.ts";
import { buildYarnMesh } from "../src/viewer/yarnMeshBuilder.ts";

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

  it("produces smooth cubic B-spline tubes with bounded radius rate-of-change and unit normals", () => {
    const bulky = yarns.get("undyed_heather_bulky")!;
    const twinCables = patches.get("aran_twin_cables_14x10")!;
    const res = resampleTopology(generateTopology(twinCables, bulky), bulky);
    const built = buildYarnMesh(res, bulky, { radialSegments: 10, subdivisions: 3 });
    const pos = built.yarnMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    const norm = built.yarnMesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
    const tang = built.yarnMesh.geometry.getAttribute("aYarnTangent") as THREE.BufferAttribute;
    const ringStride = 11;
    const numRings = Math.floor(pos.count / ringStride);
    // 3x visual B-spline subdivision should yield ~3x ring count vs coarse physics points
    expect(numRings).toBeGreaterThan(built.visibleVertexCount * 2.5);
    expect(built.yarnMesh.castShadow).toBe(true);
    expect(built.yarnMesh.receiveShadow).toBe(true);

    let maxNormErr = 0;
    let maxTangErr = 0;
    let maxRadiusRate = 0;
    let prevCx = 0;
    let prevCy = 0;
    let prevCz = 0;
    const prevRad = new Float64Array(ringStride);

    for (let k = 0; k < numRings; k++) {
      const row = k * ringStride;
      let cx = 0;
      let cy = 0;
      let cz = 0;
      for (let j = 0; j < ringStride - 1; j++) {
        cx += pos.getX(row + j);
        cy += pos.getY(row + j);
        cz += pos.getZ(row + j);
        const nx = norm.getX(row + j);
        const ny = norm.getY(row + j);
        const nz = norm.getZ(row + j);
        const nErr = Math.abs(Math.hypot(nx, ny, nz) - 1.0);
        if (nErr > maxNormErr) maxNormErr = nErr;
        const tx = tang.getX(row + j);
        const ty = tang.getY(row + j);
        const tz = tang.getZ(row + j);
        const tErr = Math.abs(Math.hypot(tx, ty, tz) - 1.0);
        if (tErr > maxTangErr) maxTangErr = tErr;
      }
      cx /= ringStride - 1;
      cy /= ringStride - 1;
      cz /= ringStride - 1;

      const ds = k > 0 ? Math.hypot(cx - prevCx, cy - prevCy, cz - prevCz) : 0;
      for (let j = 0; j < ringStride; j++) {
        const r = Math.hypot(pos.getX(row + j) - cx, pos.getY(row + j) - cy, pos.getZ(row + j) - cz);
        expect(Number.isFinite(r)).toBe(true);
        if (k > 0 && ds > 0.05 && ds < 4.0) {
          const rate = Math.abs(r - prevRad[j]) / ds;
          if (rate > maxRadiusRate) maxRadiusRate = rate;
        }
        prevRad[j] = r;
      }
      prevCx = cx;
      prevCy = cy;
      prevCz = cz;
    }

    expect(maxNormErr).toBeLessThan(1e-3);
    expect(maxTangErr).toBeLessThan(1e-3);
    // Strict anti-ledge guarantee: |r_{i+1} - r_i| / ds < 0.08 across every bend
    expect(maxRadiusRate).toBeLessThan(0.08);
    built.dispose();
  });
});
