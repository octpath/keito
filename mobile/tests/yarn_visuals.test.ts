import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  generateTopology,
  loadPresetPatches,
  loadPresetYarns,
  resampleTopology,
  type YarnConfig,
} from "../src/core/index.ts";
import {
  buildFuzzFibersMesh,
  FUZZ_MAX_INSTANCES,
  isFuzzFibersActive,
  sampleFuzzFiberInstances,
} from "../src/viewer/fuzzFibers.ts";
import { computeHaloParams, isHaloActive } from "../src/viewer/haloComposer.ts";
import { renderStrandPreviewRgba } from "../src/viewer/strandPreview.ts";
import {
  computeYarnShaderParams,
  createProceduralYarnMaterial,
} from "../src/viewer/yarnMaterial.ts";
import { buildYarnMesh } from "../src/viewer/yarnMeshBuilder.ts";

describe("Phase M3 Procedural Yarn Visuals, 2-Layer Halo, Tangent Fuzz & Strand Preview", () => {
  const presetYarns = loadPresetYarns();
  const yarnById = new Map(presetYarns.map((y) => [y.id, y.config]));
  const patches = new Map(loadPresetPatches().map((p) => [p.id, p.patch]));

  const wool = yarnById.get("wool_solid_aran")!;
  const melange = yarnById.get("undyed_heather_bulky")!;
  const tweed = yarnById.get("donegal_tweed_slub")!;
  const mohair = yarnById.get("brushed_alpaca_mohair_aran")!;
  const autumnGrad = yarnById.get("variegated_autumn_dk")!;
  const cakeGrad = yarnById.get("long_gradient_cake_dk")!;

  // Synthetic crisp cotton (low fuzz & low compressibility) to test zero-halo bypass & crisp twist
  const crispCotton: YarnConfig = {
    ...wool,
    id: "cotton_crisp_sport",
    name: "Crisp Mercerized Cotton",
    thickness: {
      ...wool.thickness,
      radius_mm: 1.0,
      plump: false,
      compressibility: 0.16,
      elasticity: 0.20,
    },
    surface: {
      twist: { plies: 4, direction: "Z", pitch_mm: 6.5, definition: 0.88 },
      fuzz: { density: 0.02, length_mm: 0.10 },
      luster: { roughness: 0.52, sheen: 0.35 },
    },
  };

  it("computes valid procedural shader uniforms for all presets & applies compressibility softening", () => {
    const allYarns = [...presetYarns.map((p) => p.config), crispCotton];
    const modeMap = new Map<string, number>([
      ["solid", 0],
      ["melange", 1],
      ["tweed", 2],
      ["gradient", 3],
    ]);

    for (const yarn of allYarns) {
      const p = computeYarnShaderParams(yarn);
      expect(p.colorMode).toBe(modeMap.get(yarn.color.pattern));
      expect(p.plies).toBeGreaterThanOrEqual(1);
      expect(p.pitchMm).toBeGreaterThanOrEqual(1);
      expect(Math.abs(p.twistSign)).toBe(1);
      expect(Number.isFinite(p.effDefinition)).toBe(true);
      expect(Number.isFinite(p.ridgeExp)).toBe(true);
      expect(p.roughness).toBeGreaterThanOrEqual(0.84);
      expect(p.roughness).toBeLessThanOrEqual(0.96);
      expect(p.specularIntensity).toBeLessThanOrEqual(0.12); // matte wool: no plastic glare
      expect(p.sheenTint).toBeLessThanOrEqual(0.20); // prevents dark-yarn chalky white-out
    }

    // Crisp cotton has sharper twist definition & steeper ridge profile than lofty mohair
    const pCotton = computeYarnShaderParams(crispCotton);
    const pMohair = computeYarnShaderParams(mohair);
    expect(pCotton.effDefinition).toBeGreaterThan(pMohair.effDefinition);
    expect(pCotton.ridgeExp).toBeGreaterThan(pMohair.ridgeExp);

    // Live uniform update mutates in-place without recreating material
    const mat = createProceduralYarnMaterial(wool);
    expect(mat.yarnUniforms.uColorMode.value).toBe(0);
    mat.updateYarn(tweed);
    expect(mat.yarnUniforms.uColorMode.value).toBe(2);
    expect(mat.yarnUniforms.uNepCount.value).toBeGreaterThan(0);
    mat.updateYarn(melange);
    expect(mat.yarnUniforms.uColorMode.value).toBe(1);
    expect(mat.yarnUniforms.uPaletteCount.value).toBeGreaterThanOrEqual(2);
    mat.updateYarn(autumnGrad);
    expect(mat.yarnUniforms.uColorMode.value).toBe(3);
    mat.dispose();
  });

  it("populates physical-mm UVs, unit tangents, slub radii, and supports 0ms in-place appearance updates", () => {
    const patch = patches.get("aran_diamond_15x12")!;
    const slubYarn = yarnById.get("handspun_slub_aran")!;
    const res = resampleTopology(generateTopology(patch, slubYarn), slubYarn);
    const built = buildYarnMesh(res, slubYarn);

    const geo = built.yarnMesh.geometry;
    const uvAttr = geo.getAttribute("uv") as THREE.BufferAttribute;
    const tangAttr = geo.getAttribute("aYarnTangent") as THREE.BufferAttribute;
    const radAttr = geo.getAttribute("aYarnRadius") as THREE.BufferAttribute;

    expect(uvAttr).toBeDefined();
    expect(tangAttr).toBeDefined();
    expect(radAttr).toBeDefined();

    // Check uv.x in [0, 1] and uv.y is real physical arc length in mm (> 100mm for 15x12 aran)
    let maxU = 0;
    let maxS = 0;
    for (let i = 0; i < uvAttr.count; i++) {
      const u = uvAttr.getX(i);
      const s = uvAttr.getY(i);
      if (u > maxU) maxU = u;
      if (s > maxS) maxS = s;
    }
    expect(maxU).toBeCloseTo(1.0, 4);
    expect(maxS).toBeGreaterThan(100.0);

    // Tangents are unit-length vectors
    let tangBad = 0;
    for (let i = 0; i < tangAttr.count; i += 17) {
      const len = Math.hypot(tangAttr.getX(i), tangAttr.getY(i), tangAttr.getZ(i));
      if (Math.abs(len - 1.0) > 1e-3) tangBad++;
    }
    expect(tangBad).toBe(0);

    // Slub radius attribute carries genuine thickness variation
    let minR = Infinity;
    let maxR = -Infinity;
    for (let i = 0; i < radAttr.count; i++) {
      const r = radAttr.getX(i);
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
    }
    expect(maxR - minR).toBeGreaterThan(0.15 * slubYarn.thickness.radius_mm);

    // 0ms appearance update updates uniforms & vertex color in-place without recreating geometry
    const prevColAttr = geo.getAttribute("color");
    built.updateYarnAppearance(autumnGrad);
    expect(geo.getAttribute("color")).toBe(prevColAttr);
    expect(built.material.yarnUniforms.uColorMode.value).toBe(3);

    built.dispose();
  });

  it("enables 2-layer mohair halo for brushed alpaca and bypasses it cleanly for crisp cotton", () => {
    expect(isHaloActive(crispCotton)).toBe(false);
    expect(isFuzzFibersActive(crispCotton)).toBe(false);
    const cottonHalo = computeHaloParams(crispCotton);
    expect(cottonHalo.active).toBe(false);
    expect(cottonHalo.opacity).toBe(0);

    expect(isHaloActive(mohair)).toBe(true);
    expect(isFuzzFibersActive(mohair)).toBe(true);
    const mohairHalo = computeHaloParams(mohair);
    const woolHalo = computeHaloParams(wool);
    expect(mohairHalo.active).toBe(true);
    expect(mohairHalo.inflateMm).toBeGreaterThan(woolHalo.inflateMm);
    expect(mohairHalo.opacity).toBeGreaterThan(woolHalo.opacity);
    expect(mohairHalo.blurRadiusPx).toBeGreaterThan(woolHalo.blurRadiusPx);
  });

  it("generates tangent-aligned instanced fuzz fibers with quality caps and Oklab gradient color inheritance", () => {
    const patch = patches.get("aran_diamond_15x12")!;
    const resCotton = resampleTopology(generateTopology(patch, crispCotton), crispCotton);
    const builtCotton = buildYarnMesh(resCotton, crispCotton);
    expect(
      buildFuzzFibersMesh(resCotton, resCotton.points, crispCotton, builtCotton.anchorCenter, "standard"),
    ).toBeNull();
    builtCotton.dispose();

    // High-fuzz mohair: respects quality instance caps & stays strictly tangent-aligned (never spiky)
    const resMohair = resampleTopology(generateTopology(patch, mohair), mohair);
    const anchor = new THREE.Vector3();
    const sFast = sampleFuzzFiberInstances(resMohair, resMohair.points, mohair, anchor, "fast");
    const sStd = sampleFuzzFiberInstances(resMohair, resMohair.points, mohair, anchor, "standard");
    const sHigh = sampleFuzzFiberInstances(resMohair, resMohair.points, mohair, anchor, "high");

    expect(sFast.count).toBeGreaterThan(0);
    expect(sFast.count).toBeLessThanOrEqual(FUZZ_MAX_INSTANCES.fast);
    expect(sStd.count).toBeLessThanOrEqual(FUZZ_MAX_INSTANCES.standard);
    expect(sHigh.count).toBeLessThanOrEqual(FUZZ_MAX_INSTANCES.high);

    // Shallow grazing launch angle along helical ply tangent -> mean |dot(launch, T)| > 0.78
    expect(sStd.meanTangentAlignment).toBeGreaterThan(0.78);

    // Deterministic across repeated calls
    const sStdRepeat = sampleFuzzFiberInstances(resMohair, resMohair.points, mohair, anchor, "standard");
    expect(sStdRepeat.count).toBe(sStd.count);
    expect(sStdRepeat.origins[0]).toBe(sStd.origins[0]);
    expect(sStdRepeat.tangents[0]).toBe(sStd.tangents[0]);

    // Oklab gradient yarn: fuzz fiber colors vary along arc length rather than flat constant
    const resGrad = resampleTopology(generateTopology(patch, autumnGrad), autumnGrad);
    const sGrad = sampleFuzzFiberInstances(resGrad, resGrad.points, autumnGrad, anchor, "standard");
    expect(sGrad.count).toBeGreaterThan(100);
    let minR = 1;
    let maxR = 0;
    let minB = 1;
    let maxB = 0;
    for (let k = 0; k < sGrad.count; k++) {
      const r = sGrad.colors[k * 3];
      const b = sGrad.colors[k * 3 + 2];
      if (r < minR) minR = r;
      if (r > maxR) maxR = r;
      if (b < minB) minB = b;
      if (b > maxB) maxB = b;
    }
    expect(maxR - minR + (maxB - minB)).toBeGreaterThan(0.05);

    const fuzzObj = buildFuzzFibersMesh(resGrad, resGrad.points, autumnGrad, anchor, "standard");
    expect(fuzzObj).not.toBeNull();
    fuzzObj!.updateYarnColor(mohair);
    fuzzObj!.dispose();
  });

  it("renders deterministic single-strand RGBA previews across all presets including condensed gradient cycles", () => {
    const allYarns = [...presetYarns.map((p) => p.config), crispCotton];
    const W = 240;
    const H = 64;

    for (const yarn of allYarns) {
      const rgba = renderStrandPreviewRgba(yarn, W, H, 54.0);
      expect(rgba.length).toBe(W * H * 4);

      // Center row (strand body) must clearly differ from top backdrop row
      let topSum = 0;
      let midSum = 0;
      const midY = Math.floor(H / 2);
      for (let x = 0; x < W; x++) {
        topSum += rgba[(2 * W + x) * 4] + rgba[(2 * W + x) * 4 + 1] + rgba[(2 * W + x) * 4 + 2];
        midSum +=
          rgba[(midY * W + x) * 4] + rgba[(midY * W + x) * 4 + 1] + rgba[(midY * W + x) * 4 + 2];
      }
      expect(Math.abs(midSum - topSum)).toBeGreaterThan(500);
    }

    // Determinism check
    const a = renderStrandPreviewRgba(tweed, 180, 56, 54.0);
    const b = renderStrandPreviewRgba(tweed, 180, 56, 54.0);
    let diff = 0;
    for (let i = 0; i < a.length; i++) {
      if (a[i] !== b[i]) diff++;
    }
    expect(diff).toBe(0);

    // Gradient 1-cycle condensation check: left vs right halves of cake gradient have distinct hues
    const cakeRgba = renderStrandPreviewRgba(cakeGrad, 240, 64, 54.0);
    const cy = 32;
    const sampleAvg = (x0: number, x1: number) => {
      let r = 0;
      let g = 0;
      let b = 0;
      const cnt = x1 - x0;
      for (let x = x0; x < x1; x++) {
        const o = (cy * 240 + x) * 4;
        r += cakeRgba[o];
        g += cakeRgba[o + 1];
        b += cakeRgba[o + 2];
      }
      return [r / cnt, g / cnt, b / cnt];
    };
    const leftRgb = sampleAvg(15, 45);
    const rightRgb = sampleAvg(195, 225);
    const colorDist = Math.hypot(
      leftRgb[0] - rightRgb[0],
      leftRgb[1] - rightRgb[1],
      leftRgb[2] - rightRgb[2],
    );
    expect(colorDist).toBeGreaterThan(25);
  });
});
