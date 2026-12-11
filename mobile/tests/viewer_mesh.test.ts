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

  it("prevents inner-bend ring crossover spikes on bulky yarn tight curves", () => {
    const bulky = yarns.get("undyed_heather_bulky")!;
    const twinCables = patches.get("aran_twin_cables_14x10")!;
    const res = resampleTopology(generateTopology(twinCables, bulky), bulky);
    const built = buildYarnMesh(res, bulky, { radialSegments: 8 });
    const pos = built.yarnMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    const tang = built.yarnMesh.geometry.getAttribute("aYarnTangent") as THREE.BufferAttribute;
    const ringStride = 9;
    const numRings = Math.floor(pos.count / ringStride);
    let backwardFolds = 0;
    for (let k = 0; k < numRings - 1; k++) {
      const rowA = k * ringStride;
      const rowB = (k + 1) * ringStride;
      const tx = 0.5 * (tang.getX(rowA) + tang.getX(rowB));
      const ty = 0.5 * (tang.getY(rowA) + tang.getY(rowB));
      const tz = 0.5 * (tang.getZ(rowA) + tang.getZ(rowB));
      const tLen = Math.hypot(tx, ty, tz);
      if (tLen < 0.5) continue;
      for (let j = 0; j < ringStride; j++) {
        const dx = pos.getX(rowB + j) - pos.getX(rowA + j);
        const dy = pos.getY(rowB + j) - pos.getY(rowA + j);
        const dz = pos.getZ(rowB + j) - pos.getZ(rowA + j);
        if ((dx * tx + dy * ty + dz * tz) / tLen < -1e-4) {
          backwardFolds++;
        }
      }
    }
    expect(backwardFolds).toBe(0);
    built.dispose();
  });
});
