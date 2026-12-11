import { afterEach, describe, expect, it } from "vitest";
import {
  compileRelaxationProblem,
  EnergyWorkspace,
  evaluateEnergyAndGradient,
  generateTopology,
  loadPresetYarns,
  parsePatchText,
  resampleTopology,
  SpatialHashGrid,
  type CompiledRelaxationProblem,
  type EnergyBreakdown,
  type EnergyTermMask,
} from "../src/core/index.ts";

const yieldEventLoop = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/**
 * Deterministic pseudo-random asymmetric 3D perturbation so every gradient component is
 * exercised away from symmetric zero-gradient equilibria and ReLU kinks.
 */
function perturbPositions(init: Float32Array, scale: number, seed = 42): Float64Array {
  const out = new Float64Array(init.length);
  let state = seed >>> 0;
  const nextRand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296.0 - 0.5;
  };
  for (let i = 0; i < init.length; i++) {
    out[i] = init[i] + scale * nextRand();
  }
  return out;
}

/**
 * Picks up to `maxCount` vertices prioritizing those with the largest analytical gradient
 * magnitudes (so active contact & constraint vertices are always covered) plus an evenly spaced
 * sweep across the entire polyline.
 */
function selectVerticesToCheck(
  nVerts: number,
  gradAna64: Float64Array,
  maxCount: number,
): number[] {
  if (maxCount >= nVerts) {
    const all = new Array<number>(nVerts);
    for (let v = 0; v < nVerts; v++) all[v] = v;
    return all;
  }

  const chosen = new Set<number>();
  const halfUniform = Math.floor(maxCount / 2);
  const stride = Math.max(1, Math.floor(nVerts / Math.max(1, halfUniform)));
  for (let v = 0; v < nVerts && chosen.size < halfUniform; v += stride) {
    chosen.add(v);
  }

  // Fill remaining slots with highest-gradient-magnitude vertices (guarantees active contacts/constraints)
  const scored: Array<{ v: number; magSq: number }> = [];
  for (let v = 0; v < nVerts; v++) {
    if (chosen.has(v)) continue;
    const i3 = v * 3;
    const gx = gradAna64[i3];
    const gy = gradAna64[i3 + 1];
    const gz = gradAna64[i3 + 2];
    const magSq = gx * gx + gy * gy + gz * gz;
    if (magSq > 0) scored.push({ v, magSq });
  }
  scored.sort((a, b) => b.magSq - a.magSq);
  for (let k = 0; k < scored.length && chosen.size < maxCount; k++) {
    chosen.add(scored[k].v);
  }

  return Array.from(chosen).sort((a, b) => a - b);
}

async function checkGradientsAgainstCentralDiff(
  problem: CompiledRelaxationProblem,
  pos64: Float64Array,
  beta: number,
  termMask: EnergyTermMask,
  options: {
    maxVerticesToCheck?: number;
    tolF64?: number;
    tolF32?: number;
  } = {},
): Promise<{ relErrF64: number; relErrF32: number; energy: number }> {
  const tolF64 = options.tolF64 ?? 1e-5;
  const tolF32 = options.tolF32 ?? 1e-3;
  const h = 1e-6;

  const ws = new EnergyWorkspace(problem);
  const grid = new SpatialHashGrid(problem.numSegments);
  const pairs = grid.buildPairs(
    pos64,
    problem.segArcMid,
    problem.neighborMargin,
    problem.exclusionArcLen,
  );

  // Analytical gradient in Float64
  const gradAna64 = new Float64Array(pos64.length);
  const eBase: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };
  evaluateEnergyAndGradient(
    problem,
    pos64,
    gradAna64,
    pairs.pairI,
    pairs.pairJ,
    pairs.count,
    beta,
    ws,
    eBase,
    termMask,
  );

  // Analytical gradient in Float32 (production fast path)
  const pos32 = Float32Array.from(pos64);
  const gradAna32 = new Float32Array(pos64.length);
  const eBase32: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };
  evaluateEnergyAndGradient(
    problem,
    pos32,
    gradAna32,
    pairs.pairI,
    pairs.pairJ,
    pairs.count,
    beta,
    ws,
    eBase32,
    termMask,
  );

  // Check ALL vertices for fast O(N) terms; stratified active+uniform subset for O(pairCount) contact masks
  const nVerts = problem.numPoints;
  const defaultMax = termMask.contact ? Math.min(nVerts, 48) : nVerts;
  const maxCheck = options.maxVerticesToCheck ?? defaultMax;
  const vertices = selectVerticesToCheck(nVerts, gradAna64, maxCheck);

  const ePlus: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };
  const eMinus: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };
  const workPos = new Float64Array(pos64);

  let diffSq64 = 0;
  let diffSq32 = 0;
  let normSq = 0;
  const yieldStride = termMask.contact ? 12 : 80;

  for (let idxV = 0; idxV < vertices.length; idxV++) {
    const v = vertices[idxV];
    for (let axis = 0; axis < 3; axis++) {
      const idx = v * 3 + axis;
      const orig = workPos[idx];

      workPos[idx] = orig + h;
      evaluateEnergyAndGradient(
        problem,
        workPos,
        null,
        pairs.pairI,
        pairs.pairJ,
        pairs.count,
        beta,
        ws,
        ePlus,
        termMask,
      );

      workPos[idx] = orig - h;
      evaluateEnergyAndGradient(
        problem,
        workPos,
        null,
        pairs.pairI,
        pairs.pairJ,
        pairs.count,
        beta,
        ws,
        eMinus,
        termMask,
      );

      workPos[idx] = orig;

      const gNum = (ePlus.total - eMinus.total) / (2.0 * h);
      const d64 = gradAna64[idx] - gNum;
      const d32 = gradAna32[idx] - gNum;
      diffSq64 += d64 * d64;
      diffSq32 += d32 * d32;
      normSq += gNum * gNum;
    }

    if ((idxV + 1) % yieldStride === 0) {
      await yieldEventLoop();
    }
  }

  if (eBase.total > 0) {
    expect(normSq).toBeGreaterThan(1e-6);
  }
  const denom = Math.max(Math.sqrt(normSq), 1e-8);
  const relErrF64 = Math.sqrt(diffSq64) / denom;
  const relErrF32 = Math.sqrt(diffSq32) / denom;

  expect(relErrF64).toBeLessThan(tolF64);
  expect(relErrF32).toBeLessThan(tolF32);
  return { relErrF64, relErrF32, energy: eBase.total };
}

describe("Analytical Gradient Central-Difference Verification (Float64 & Float32)", () => {
  const yarns = new Map(loadPresetYarns().map((y) => [y.id, y.config]));
  const wool = yarns.get("wool_solid_aran")!;

  afterEach(async () => {
    await yieldEventLoop();
  });

  it("matches central differences (< 1e-5 F64, < 1e-3 F32) for flat cable + anti-roll + anisotropic contact", async () => {
    // 6 cols x 3 rows with plain stitches (triggers same-stitch & 4-quadrant anti-roll) + 2x2 cable
    const csv = [
      "k,k,k,k,k,k",
      "k,k,CL(k/k),_,k,k",
      "k,k,p,p,k,k",
    ].join("\n");
    const patch = parsePatchText(csv, { name: "grad_flat_cable" });
    const topo = generateTopology(patch, wool, {
      padLeft: 1,
      padRight: 1,
      padBottom: 1,
      padTop: 1,
    });
    const res = resampleTopology(topo, wool, { spacingRadiusScale: 1.55 });
    const problem = compileRelaxationProblem(res, wool);
    expect(problem.zContactScale).toBeLessThan(1.0);
    expect(problem.numPlainCells).toBeGreaterThan(0);
    expect(problem.numRollCells).toBeGreaterThan(0);
    expect(problem.samePairA.length).toBeGreaterThan(0);

    const pos64 = perturbPositions(problem.posInit, 0.35 * problem.r0, 101);

    const rStretch = await checkGradientsAgainstCentralDiff(problem, pos64, 0.9, {
      stretch: true,
      bend: false,
      contact: false,
      bound: false,
    });
    expect(rStretch.energy).toBeGreaterThan(0);

    const rBend = await checkGradientsAgainstCentralDiff(problem, pos64, 0.9, {
      stretch: false,
      bend: true,
      contact: false,
      bound: false,
    });
    expect(rBend.energy).toBeGreaterThan(0);

    const rContact = await checkGradientsAgainstCentralDiff(problem, pos64, 0.9, {
      stretch: false,
      bend: false,
      contact: true,
      bound: false,
    });
    expect(rContact.energy).toBeGreaterThan(0);

    const rBound = await checkGradientsAgainstCentralDiff(problem, pos64, 0.9, {
      stretch: false,
      bend: false,
      contact: false,
      bound: true,
    });
    expect(rBound.energy).toBeGreaterThan(0);

    const rTotal = await checkGradientsAgainstCentralDiff(problem, pos64, 0.9, {
      stretch: true,
      bend: true,
      contact: true,
      bound: true,
    });
    expect(rTotal.energy).toBeCloseTo(
      rStretch.energy + rBend.energy + rContact.energy + rBound.energy,
      8,
    );
  }, 30_000);

  it("matches central differences for flat finished cast_on + bind_off + free selvedge + edge interlocks", async () => {
    const csv = ["k,k,k,k,k", "k,p,k,p,k", "k,k,k,k,k"].join("\n");
    const patch = parsePatchText(csv, {
      name: "grad_flat_finished",
      knittingMode: "flat",
      bottomEdge: "cast_on",
      topEdge: "bind_off",
    });
    const topo = generateTopology(patch, wool);
    const res = resampleTopology(topo, wool, { spacingRadiusScale: 1.6 });
    const problem = compileRelaxationProblem(res, wool);
    expect(problem.tetherA.length).toBeGreaterThan(0);
    expect(problem.freeSelvedgeIdx.length).toBeGreaterThan(0);
    expect(problem.bindOffLevelYIdx.length).toBeGreaterThan(0);
    expect(problem.globalCenterWeightX).toBeGreaterThan(0);

    // Verify bind_off Y-leveling has zero net Y force (translation-invariant vertical shift)
    const boOnlyProb = compileRelaxationProblem(res, wool, {
      config: { kEdgeInterlock: 0, kEdgeY: 0, kEdgeZ: 0, kBlockMatZ: 0, kSameStitchZ: 0, kStitchRollZ: 0 },
    });
    const posBo = perturbPositions(boOnlyProb.posInit, 0.28 * boOnlyProb.r0, 202);
    const posBoShift = new Float64Array(posBo);
    for (let k = 0; k < boOnlyProb.bindOffLevelYIdx.length; k++) {
      posBoShift[boOnlyProb.bindOffLevelYIdx[k] * 3 + 1] += 4.5;
    }
    const wsBo = new EnergyWorkspace(boOnlyProb);
    const gradBo = new Float64Array(posBo.length);
    const e1: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };
    const e2: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };
    const emptyPairs = new Int32Array(0);
    evaluateEnergyAndGradient(boOnlyProb, posBo, gradBo, emptyPairs, emptyPairs, 0, 1.0, wsBo, e1, {
      stretch: false,
      bend: false,
      contact: false,
      bound: true,
    });
    evaluateEnergyAndGradient(boOnlyProb, posBoShift, null, emptyPairs, emptyPairs, 0, 1.0, wsBo, e2, {
      stretch: false,
      bend: false,
      contact: false,
      bound: true,
    });
    expect(Math.abs(e1.bound - e2.bound)).toBeLessThan(1e-9);
    let netBoGradY = 0;
    for (let k = 0; k < boOnlyProb.bindOffLevelYIdx.length; k++) {
      netBoGradY += gradBo[boOnlyProb.bindOffLevelYIdx[k] * 3 + 1];
    }
    expect(Math.abs(netBoGradY)).toBeLessThan(1e-10);

    const pos64 = perturbPositions(problem.posInit, 0.28 * problem.r0, 202);
    for (const mask of [
      { stretch: true, bend: false, contact: false, bound: false },
      { stretch: false, bend: true, contact: false, bound: false },
      { stretch: false, bend: false, contact: true, bound: false },
      { stretch: false, bend: false, contact: false, bound: true },
      { stretch: true, bend: true, contact: true, bound: true },
    ]) {
      const r = await checkGradientsAgainstCentralDiff(problem, pos64, 0.85, mask);
      expect(r.energy).toBeGreaterThan(0);
    }
  }, 30_000);

  it("matches central differences for circular beanie (cast_on + crown_gather + eyelets + BOR + ring closures)", async () => {
    const csv = [
      "k2tog,.,k2tog,.,k2tog,.,k2tog,.",
      "k,k,k,k,k,k,k,k",
      "k,p,k,p,k,p,k,p",
    ].join("\n");
    const patch = parsePatchText(csv, {
      name: "grad_circ_beanie",
      knittingMode: "circular",
      bottomEdge: "cast_on",
      topEdge: "crown_gather",
    });
    const topo = generateTopology(patch, wool);
    const res = resampleTopology(topo, wool, { spacingRadiusScale: 1.6 });
    const problem = compileRelaxationProblem(res, wool);

    expect(problem.isCircular).toBe(true);
    expect(problem.zContactScale).toBe(1.0);
    expect(problem.ringClosureA.length).toBeGreaterThanOrEqual(2);
    expect(problem.tetherA.length).toBeGreaterThan(0);
    expect(problem.circRingIdx.length).toBeGreaterThan(0);
    expect(problem.crownGatherIdx.length).toBeGreaterThan(0);
    expect(problem.numBorRows).toBeGreaterThan(0);
    expect(problem.globalCenterWeightX).toBeGreaterThan(0);
    expect(problem.globalCenterWeightZ).toBeGreaterThan(0);

    // Perturb outward enough that crownGather vertices sit strictly above crownCinchTargetR
    const pos64 = perturbPositions(problem.posInit, 0.30 * problem.r0, 303);
    for (let k = 0; k < problem.crownGatherIdx.length; k++) {
      const i3 = problem.crownGatherIdx[k] * 3;
      pos64[i3] *= 1.8;
      pos64[i3 + 2] *= 1.8;
    }

    for (const mask of [
      { stretch: true, bend: false, contact: false, bound: false },
      { stretch: false, bend: true, contact: false, bound: false },
      { stretch: false, bend: false, contact: true, bound: false },
      { stretch: false, bend: false, contact: false, bound: true },
      { stretch: true, bend: true, contact: true, bound: true },
    ]) {
      const r = await checkGradientsAgainstCentralDiff(problem, pos64, 0.95, mask);
      expect(r.energy).toBeGreaterThan(0);
    }
  }, 30_000);

  it("matches central differences for circular tube with open bottom pin ring and bind_off top", async () => {
    const csv = ["k,k,p,p,k,k,p,p", "k,k,p,p,k,k,p,p", "k,k,p,p,k,k,p,p"].join("\n");
    const patch = parsePatchText(csv, {
      name: "grad_circ_tube",
      knittingMode: "circular",
      bottomEdge: "open",
      topEdge: "bind_off",
    });
    const topo = generateTopology(patch, wool);
    const res = resampleTopology(topo, wool, { spacingRadiusScale: 1.6 });
    const problem = compileRelaxationProblem(res, wool);
    expect(problem.circRingIdx.length).toBeGreaterThan(0);
    expect(problem.ringClosureA.length).toBeGreaterThan(0);

    const pos64 = perturbPositions(problem.posInit, 0.30 * problem.r0, 404);
    const r = await checkGradientsAgainstCentralDiff(problem, pos64, 0.8, {
      stretch: true,
      bend: true,
      contact: true,
      bound: true,
    });
    expect(r.energy).toBeGreaterThan(0);
  }, 30_000);
});
