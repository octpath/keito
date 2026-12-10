import { afterEach, describe, expect, it } from "vitest";
import {
  buildNeighborPairsBruteForce,
  compileRelaxationProblem,
  generateTopology,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  resampleTopology,
  SpatialHashGrid,
} from "../src/core/index.ts";

const yieldEventLoop = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

function toCanonicalPairSet(pairI: Int32Array, pairJ: Int32Array, count: number): Set<number> {
  const set = new Set<number>();
  let badOrder = 0;
  let dupCount = 0;
  for (let k = 0; k < count; k++) {
    const i = pairI[k];
    const j = pairJ[k];
    if (!(i < j)) badOrder++;
    // Safe unique integer key up to 1,000,000 segments (< 2^53)
    const key = i * 1_000_000 + j;
    if (set.has(key)) dupCount++;
    set.add(key);
  }
  expect(badOrder).toBe(0);
  expect(dupCount).toBe(0);
  return set;
}

describe("O(M) 3D Spatial Hash Broadphase Completeness", () => {
  const yarns = new Map(loadPresetYarns().map((y) => [y.id, y.config]));
  const patches = new Map(loadPresetPatches().map((p) => [p.id, p.patch]));
  const wool = yarns.get("wool_solid_aran")!;

  afterEach(async () => {
    await yieldEventLoop();
  });

  it("matches brute-force AABB overlap 100% (0 missed, 0 duplicates) on flat aran_diamond_15x12 (>1000 segs)", () => {
    const patch = patches.get("aran_diamond_15x12")!;
    const topo = generateTopology(patch, wool);
    const res = resampleTopology(topo, wool);
    const problem = compileRelaxationProblem(res, wool);
    expect(problem.numSegments).toBeGreaterThan(1000);

    const grid = new SpatialHashGrid(problem.numSegments);
    const hashRes = grid.buildPairs(
      problem.posInit,
      problem.segArcMid,
      problem.neighborMargin,
      problem.exclusionArcLen,
    );
    const bruteRes = buildNeighborPairsBruteForce(
      problem.posInit,
      problem.segArcMid,
      problem.neighborMargin,
      problem.exclusionArcLen,
    );

    expect(hashRes.count).toBeGreaterThan(1000);
    expect(hashRes.count).toBe(bruteRes.count);

    const hashSet = toCanonicalPairSet(hashRes.pairI, hashRes.pairJ, hashRes.count);
    const bruteSet = toCanonicalPairSet(bruteRes.pairI, bruteRes.pairJ, bruteRes.count);
    expect(hashSet.size).toBe(bruteSet.size);
    let missing = 0;
    for (const k of bruteSet) {
      if (!hashSet.has(k)) missing++;
    }
    expect(missing).toBe(0);

    // Rebuilding in-place on the same SpatialHashGrid instance yields exact same pair set
    const hashRes2 = grid.buildPairs(
      problem.posInit,
      problem.segArcMid,
      problem.neighborMargin,
      problem.exclusionArcLen,
    );
    expect(hashRes2.count).toBe(bruteRes.count);
  }, 15_000);

  it("matches brute-force 100% on circular 3D hat topology (>1500 segs) and stretched outlier segments", () => {
    const rows = [
      "k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.",
      "k,k,k,k,k,k,k,k,k,k,k,k,k,k,k,k",
      "k,k,k,k,k,k,k,k,k,k,k,k,k,k,k,k",
      "k,k,p,p,k,k,p,p,k,k,p,p,k,k,p,p",
      "k,k,p,p,k,k,p,p,k,k,p,p,k,k,p,p",
    ].join("\n");
    const hat = parsePatchText(rows, {
      name: "mini_hat_hash",
      knittingMode: "circular",
      bottomEdge: "cast_on",
      topEdge: "crown_gather",
    });
    const res = resampleTopology(generateTopology(hat, wool), wool);
    const problem = compileRelaxationProblem(res, wool);
    expect(problem.numSegments).toBeGreaterThan(1500);

    // Deliberately stretch one vertex to test dynamic cellSize safety with outlier segment lengths
    const posMut = new Float32Array(problem.posInit);
    posMut[300 * 3] += 4.5;
    posMut[300 * 3 + 2] -= 3.2;

    const grid = new SpatialHashGrid(problem.numSegments);
    const hashRes = grid.buildPairs(
      posMut,
      problem.segArcMid,
      problem.neighborMargin,
      problem.exclusionArcLen,
    );
    const bruteRes = buildNeighborPairsBruteForce(
      posMut,
      problem.segArcMid,
      problem.neighborMargin,
      problem.exclusionArcLen,
    );

    expect(hashRes.count).toBe(bruteRes.count);
    const hashSet = toCanonicalPairSet(hashRes.pairI, hashRes.pairJ, hashRes.count);
    const bruteSet = toCanonicalPairSet(bruteRes.pairI, bruteRes.pairJ, bruteRes.count);
    expect(hashSet.size).toBe(bruteSet.size);
    let missing = 0;
    for (const k of bruteSet) {
      if (!hashSet.has(k)) missing++;
    }
    expect(missing).toBe(0);
  }, 15_000);

  it("scales cleanly to full-size beanie_rib_crown_hat (~41k segs) with O(M) build speed and invariants", () => {
    const fullBeanie = patches.get("beanie_rib_crown_hat")!;
    const res = resampleTopology(generateTopology(fullBeanie, wool), wool);
    const problem = compileRelaxationProblem(res, wool);
    const m = problem.numSegments;
    expect(m).toBeGreaterThan(25_000);

    const grid = new SpatialHashGrid(m);
    const t0 = performance.now();
    const hashRes = grid.buildPairs(
      problem.posInit,
      problem.segArcMid,
      problem.neighborMargin,
      problem.exclusionArcLen,
    );
    const buildMs = performance.now() - t0;

    // Fast O(M) broadphase even on large hats (no O(M^2) scan)
    expect(buildMs).toBeLessThan(3_000);
    expect(hashRes.count).toBeGreaterThan(10_000);

    // Check structural invariants across all emitted pairs: i < j, no self-pairs, arc-length exclusion, zero duplicates
    const margin = problem.neighborMargin;
    const excl = problem.exclusionArcLen;
    const pos = problem.posInit;
    const arc = problem.segArcMid;

    // 32 evenly spaced query segments for O(32 * M) spot-check recall (~1.3M checks, < 15ms)
    const numProbes = 32;
    const probeSet = new Set<number>();
    const probeFoundPairs = new Set<number>();
    for (let p = 0; p < numProbes; p++) {
      probeSet.add(Math.floor(((p + 0.5) * m) / numProbes));
    }

    const keys = new Float64Array(hashRes.count);
    let badOrder = 0;
    let badArc = 0;
    let badAabb = 0;

    for (let k = 0; k < hashRes.count; k++) {
      const i = hashRes.pairI[k];
      const j = hashRes.pairJ[k];
      if (!(i >= 0 && i < j && j < m)) badOrder++;
      if (Math.abs(arc[j] - arc[i]) < excl - 1e-5) badArc++;
      const key = i * 1_000_000 + j;
      keys[k] = key;
      if (probeSet.has(i) || probeSet.has(j)) {
        probeFoundPairs.add(key);
      }

      // Verify genuine AABB overlap for sampled pairs (every 16th pair keeps check < 5ms)
      if ((k & 15) === 0) {
        const i3 = i * 3;
        const j3 = j * 3;
        const minIx = Math.min(pos[i3], pos[i3 + 3]) - margin;
        const maxIx = Math.max(pos[i3], pos[i3 + 3]) + margin;
        const minIy = Math.min(pos[i3 + 1], pos[i3 + 4]) - margin;
        const maxIy = Math.max(pos[i3 + 1], pos[i3 + 4]) + margin;
        const minIz = Math.min(pos[i3 + 2], pos[i3 + 5]) - margin;
        const maxIz = Math.max(pos[i3 + 2], pos[i3 + 5]) + margin;

        const minJx = Math.min(pos[j3], pos[j3 + 3]);
        const maxJx = Math.max(pos[j3], pos[j3 + 3]);
        const minJy = Math.min(pos[j3 + 1], pos[j3 + 4]);
        const maxJy = Math.max(pos[j3 + 1], pos[j3 + 4]);
        const minJz = Math.min(pos[j3 + 2], pos[j3 + 5]);
        const maxJz = Math.max(pos[j3 + 2], pos[j3 + 5]);

        if (
          maxIx < minJx || maxJx < minIx ||
          maxIy < minJy || maxJy < minIy ||
          maxIz < minJz || maxJz < minIz
        ) {
          badAabb++;
        }
      }
    }

    // Fast duplicate check via typed-array sort (10x faster than giant JS Set)
    keys.sort();
    let dupCount = 0;
    for (let k = 1; k < keys.length; k++) {
      if (keys[k] === keys[k - 1]) dupCount++;
    }

    expect(badOrder).toBe(0);
    expect(badArc).toBe(0);
    expect(dupCount).toBe(0);
    expect(badAabb).toBe(0);

    let expectedSpotPairs = 0;
    let missedSpotPairs = 0;
    for (const i of probeSet) {
      const i3 = i * 3;
      const minIx = Math.min(pos[i3], pos[i3 + 3]) - margin;
      const maxIx = Math.max(pos[i3], pos[i3 + 3]) + margin;
      const minIy = Math.min(pos[i3 + 1], pos[i3 + 4]) - margin;
      const maxIy = Math.max(pos[i3 + 1], pos[i3 + 4]) + margin;
      const minIz = Math.min(pos[i3 + 2], pos[i3 + 5]) - margin;
      const maxIz = Math.max(pos[i3 + 2], pos[i3 + 5]) + margin;
      const arcI = arc[i];

      for (let j = 0; j < m; j++) {
        if (i === j || Math.abs(arc[j] - arcI) < excl) continue;
        const j3 = j * 3;
        const x0 = pos[j3];
        const x1 = pos[j3 + 3];
        if ((x0 < x1 ? x1 : x0) < minIx || (x0 < x1 ? x0 : x1) > maxIx) continue;
        const y0 = pos[j3 + 1];
        const y1 = pos[j3 + 4];
        if ((y0 < y1 ? y1 : y0) < minIy || (y0 < y1 ? y0 : y1) > maxIy) continue;
        const z0 = pos[j3 + 2];
        const z1 = pos[j3 + 5];
        if ((z0 < z1 ? z1 : z0) < minIz || (z0 < z1 ? z0 : z1) > maxIz) continue;

        expectedSpotPairs++;
        const a = i < j ? i : j;
        const b = i < j ? j : i;
        if (!probeFoundPairs.has(a * 1_000_000 + b)) missedSpotPairs++;
      }
    }

    expect(expectedSpotPairs).toBeGreaterThan(20);
    expect(missedSpotPairs).toBe(0);
  }, 15_000);
});
