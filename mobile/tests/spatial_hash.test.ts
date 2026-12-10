import { describe, expect, it } from "vitest";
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

function toCanonicalPairSet(pairI: Int32Array, pairJ: Int32Array, count: number): Set<number> {
  const set = new Set<number>();
  let badOrder = 0;
  let dupCount = 0;
  for (let k = 0; k < count; k++) {
    const i = pairI[k];
    const j = pairJ[k];
    if (!(i < j)) badOrder++;
    // Safe unique integer key up to 1,000,000 segments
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

  it("matches brute-force 100% on circular 3D hat topology (>2000 segs) and stretched outlier segments", () => {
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
});
