import { execFile } from "node:child_process";
import path from "node:path";
import { promisify } from "node:util";
import { afterEach, describe, expect, it } from "vitest";
import {
  compileRelaxationProblem,
  computeMinNonAdjacentDistance,
  computePhysicsCacheKey,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  preparePatchPhysics,
  runCpuRelaxationAsync,
  SolverManager,
  type ResampledCenterline,
  type YarnConfig,
} from "../src/core/index.ts";

const execFileAsync = promisify(execFile);
const yieldEventLoop = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

function coreWidthMm(res: ResampledCenterline, pos: Float32Array | Float64Array): number {
  let c1Sum = 0;
  let c1Cnt = 0;
  let cLastSum = 0;
  let cLastCnt = 0;
  for (let i = 0; i < res.numPoints; i++) {
    if (res.isDummy[i] !== 0) continue;
    if (res.patchCol[i] === 1) {
      c1Sum += pos[i * 3];
      c1Cnt++;
    } else if (res.patchCol[i] === res.origCols) {
      cLastSum += pos[i * 3];
      cLastCnt++;
    }
  }
  if (c1Cnt > 0 && cLastCnt > 0) {
    return Math.abs(cLastSum / cLastCnt - c1Sum / c1Cnt) + res.pitchX;
  }
  let minX = Infinity;
  let maxX = -Infinity;
  for (let i = 0; i < res.numPoints; i++) {
    if (res.isDummy[i] !== 0) continue;
    const x = pos[i * 3];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }
  return maxX - minX;
}

function coreZStats(res: ResampledCenterline, pos: Float32Array | Float64Array): { thickness: number; std: number } {
  let minZ = Infinity;
  let maxZ = -Infinity;
  let sumZ = 0;
  let cnt = 0;
  for (let i = 0; i < res.numPoints; i++) {
    if (res.isDummy[i] !== 0) continue;
    const z = pos[i * 3 + 2];
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
    sumZ += z;
    cnt++;
  }
  const mean = sumZ / Math.max(1, cnt);
  let varSum = 0;
  for (let i = 0; i < res.numPoints; i++) {
    if (res.isDummy[i] !== 0) continue;
    const dz = pos[i * 3 + 2] - mean;
    varSum += dz * dz;
  }
  return { thickness: maxZ - minZ, std: Math.sqrt(varSum / Math.max(1, cnt)) };
}

describe("Phase M2 Physics Relaxation Convergence & Cache Verification", () => {
  const yarns = new Map(loadPresetYarns().map((y) => [y.id, y.config]));
  const patches = new Map(loadPresetPatches().map((p) => [p.id, p.patch]));
  const wool = yarns.get("wool_solid_aran")!;
  const worstedSolid = yarns.get("worsted_wool_solid")!;
  const shortGrad = yarns.get("short_gradient_worsted")!;

  afterEach(async () => {
    await yieldEventLoop();
  });

  it("converges 2x2 rib with significant draw-in compared to stockinette", async () => {
    const ribPatch = parsePatchText(Array(6).fill("k,k,p,p,k,k,p,p").join("\n"), {
      name: "conv_rib_2x2_8x6",
    });
    const stockPatch = parsePatchText(Array(6).fill("k,k,k,k,k,k,k,k").join("\n"), {
      name: "conv_stockinette_8x6",
    });

    const prepRib = preparePatchPhysics(ribPatch, wool, "fast", { iterations: 160 });
    const probRib = compileRelaxationProblem(prepRib.resampled, wool, {
      config: prepRib.resolvedConfig,
      alreadyResolvedConfig: true,
    });
    const resRib = await runCpuRelaxationAsync(probRib, {
      snapshotInterval: 80,
      yieldInterval: 20,
    });

    await yieldEventLoop();

    const prepStock = preparePatchPhysics(stockPatch, wool, "fast", { iterations: 160 });
    const probStock = compileRelaxationProblem(prepStock.resampled, wool, {
      config: prepStock.resolvedConfig,
      alreadyResolvedConfig: true,
    });
    const resStock = await runCpuRelaxationAsync(probStock, {
      snapshotInterval: 80,
      yieldInterval: 20,
    });

    // Energy drops sharply & coordinates stay finite
    expect(Number.isFinite(resRib.finalEnergy)).toBe(true);
    expect(resRib.finalEnergy).toBeLessThan(resRib.initialEnergy * 0.5);
    expect(resStock.finalEnergy).toBeLessThan(resStock.initialEnergy * 0.5);

    // 2x2 rib draws in noticeably more than plain stockinette
    const ribW0 = coreWidthMm(prepRib.resampled, prepRib.resampled.points);
    const ribW1 = coreWidthMm(prepRib.resampled, resRib.positions);
    const ribDrawIn = (ribW0 - ribW1) / ribW0;

    const stockW0 = coreWidthMm(prepStock.resampled, prepStock.resampled.points);
    const stockW1 = coreWidthMm(prepStock.resampled, resStock.positions);
    const stockDrawIn = (stockW0 - stockW1) / stockW0;

    expect(ribDrawIn).toBeGreaterThan(0.0);
    expect(ribDrawIn).toBeGreaterThan(stockDrawIn + 0.02);

    // 2x2 rib develops deeper 3D Z-corrugation than flat stockinette
    const ribZ = coreZStats(prepRib.resampled, resRib.positions);
    const stockZ = coreZStats(prepStock.resampled, resStock.positions);
    expect(ribZ.std).toBeGreaterThan(stockZ.std * 1.15);
  }, 30_000);

  it("preserves 3D cable relief and non-penetration clearance on aran_cable_8x6", async () => {
    const aranPatch = patches.get("aran_cable_8x6")!;
    const prep = preparePatchPhysics(aranPatch, wool, "fast", { iterations: 180 });
    const prob = compileRelaxationProblem(prep.resampled, wool, {
      config: prep.resolvedConfig,
      alreadyResolvedConfig: true,
    });
    const res = await runCpuRelaxationAsync(prob, {
      snapshotInterval: 90,
      yieldInterval: 20,
    });

    expect(res.finalEnergy).toBeLessThan(res.initialEnergy * 0.45);

    const zStats = coreZStats(prep.resampled, res.positions);
    // Distinct 3D cable relief (> 2.2 * yarn radius)
    expect(zStats.thickness).toBeGreaterThan(2.2 * wool.thickness.radius_mm);

    const minDistMm = computeMinNonAdjacentDistance(
      res.positions,
      prob.segArcMid,
      prob.exclusionArcLen,
    );
    // Clean non-penetration clearance
    expect(minDistMm / wool.thickness.radius_mm).toBeGreaterThan(0.85);
  }, 30_000);

  it("closes circular beanie crown (< 25% of body radius) with level jogless cast-on rim", async () => {
    // 16-stitch x 7-round mini rib + decrease beanie with cast_on & crown_gather
    const rows = [
      // Row 7 (top): 8 -> 4 via k2tog
      "k2tog,.,.,.,k2tog,.,.,.,k2tog,.,.,.,k2tog,.,.,.",
      // Row 6: 8 live
      "k,.,k,.,k,.,k,.,k,.,k,.,k,.,k,.",
      // Row 5: 16 -> 8 via k2tog
      "k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.,k2tog,.",
      // Rows 4..3: stockinette body
      "k,k,k,k,k,k,k,k,k,k,k,k,k,k,k,k",
      "k,k,k,k,k,k,k,k,k,k,k,k,k,k,k,k",
      // Rows 2..1: 2x2 rib brim
      "k,k,p,p,k,k,p,p,k,k,p,p,k,k,p,p",
      "k,k,p,p,k,k,p,p,k,k,p,p,k,k,p,p",
    ].join("\n");

    const hatPatch = parsePatchText(rows, {
      name: "mini_beanie_16x7",
      knittingMode: "circular",
      bottomEdge: "cast_on",
      topEdge: "crown_gather",
    });

    const prep = preparePatchPhysics(hatPatch, wool, "fast", { iterations: 180 });
    const prob = compileRelaxationProblem(prep.resampled, wool, {
      config: prep.resolvedConfig,
      alreadyResolvedConfig: true,
    });
    const res = await runCpuRelaxationAsync(prob, {
      snapshotInterval: 90,
      yieldInterval: 20,
    });
    expect(Number.isFinite(res.finalEnergy)).toBe(true);

    // Measure body cylinder radius (row 3) vs crown gather apex radius
    let bodyRSum = 0;
    let bodyCnt = 0;
    let crownRSum = 0;
    let crownCnt = 0;
    let coMinY = Infinity;
    let coMaxY = -Infinity;
    const coColYSum = new Map<number, number>();
    const coColYCnt = new Map<number, number>();

    for (let i = 0; i < prep.resampled.numPoints; i++) {
      const pk = prep.resampled.pointKind[i];
      const pr = prep.resampled.patchRow[i];
      const pc = prep.resampled.patchCol[i];
      const r = Math.hypot(res.positions[i * 3], res.positions[i * 3 + 2]);
      const y = res.positions[i * 3 + 1];

      if (pr === 3 && pk !== "bor_step") {
        bodyRSum += r;
        bodyCnt++;
      }
      if (pk === "crown_gather") {
        crownRSum += r;
        crownCnt++;
      }
      if (pk === "cast_on") {
        if (y < coMinY) coMinY = y;
        if (y > coMaxY) coMaxY = y;
        if (pc > 0) {
          coColYSum.set(pc, (coColYSum.get(pc) ?? 0) + y);
          coColYCnt.set(pc, (coColYCnt.get(pc) ?? 0) + 1);
        }
      }
    }

    const bodyR = bodyRSum / Math.max(1, bodyCnt);
    const crownR = crownRSum / Math.max(1, crownCnt);
    // Crown closes tightly to < 25% of body radius!
    expect(crownR).toBeLessThan(0.25 * bodyR);
    // Bottom cast-on rim stays strictly horizontal around 360° (no 1-course helical BOR cliff!)
    const colMeanYs = Array.from(coColYSum.keys()).map(
      (c) => coColYSum.get(c)! / coColYCnt.get(c)!,
    );
    expect(Math.max(...colMeanYs) - Math.min(...colMeanYs)).toBeLessThan(0.25 * prep.resampled.pitchY);
    expect(coMaxY - coMinY).toBeLessThan(1.10 * prep.resampled.pitchY);
  }, 30_000);

  it("converges alternating k/p bulky PSSO bind_off cleanly without piercing or width distortion", async () => {
    const bulky = yarns.get("undyed_heather_bulky")!;
    const seedPatch = patches.get("seed_swatch_10x10")!;
    const prep = preparePatchPhysics(seedPatch, bulky, "fast", { iterations: 200 });
    const rs = prep.resampled;
    const r0 = bulky.thickness.radius_mm;

    const prob = compileRelaxationProblem(rs, bulky, {
      config: prep.resolvedConfig,
      alreadyResolvedConfig: true,
    });

    const boSegs: number[] = [];
    const rTopSegs: number[] = [];
    for (let i = 0; i < rs.numPoints - 1; i++) {
      if (rs.pointKind[i] === "bind_off" || rs.pointKind[i + 1] === "bind_off") {
        boSegs.push(i);
      }
      if (rs.patchRow[i] === seedPatch.numRows && rs.pointKind[i] === "stitch") {
        rTopSegs.push(i);
      }
    }
    const segSegDist = (
      pos: Float32Array | Float64Array,
      ia: number,
      ib: number,
    ): number => {
      const p0x = pos[ia * 3];
      const p0y = pos[ia * 3 + 1];
      const p0z = pos[ia * 3 + 2];
      const ux = pos[(ia + 1) * 3] - p0x;
      const uy = pos[(ia + 1) * 3 + 1] - p0y;
      const uz = pos[(ia + 1) * 3 + 2] - p0z;
      const q0x = pos[ib * 3];
      const q0y = pos[ib * 3 + 1];
      const q0z = pos[ib * 3 + 2];
      const vx = pos[(ib + 1) * 3] - q0x;
      const vy = pos[(ib + 1) * 3 + 1] - q0y;
      const vz = pos[(ib + 1) * 3 + 2] - q0z;
      const wx = p0x - q0x;
      const wy = p0y - q0y;
      const wz = p0z - q0z;
      const a = ux * ux + uy * uy + uz * uz + 1e-12;
      const b = ux * vx + uy * vy + uz * vz;
      const c = vx * vx + vy * vy + vz * vz + 1e-12;
      const d = ux * wx + uy * wy + uz * wz;
      const e = vx * wx + vy * wy + vz * wz;
      const den = a * c - b * b;
      let s = den > 1e-10 ? (b * e - c * d) / den : 0;
      s = Math.max(0, Math.min(1, s));
      const t = Math.max(0, Math.min(1, (b * s + e) / c));
      s = Math.max(0, Math.min(1, (b * t - d) / a));
      const dx = wx + s * ux - t * vx;
      const dy = wy + s * uy - t * vy;
      const dz = wz + s * uz - t * vz;
      return Math.sqrt(dx * dx + dy * dy + dz * dz);
    };

    const minPairDistR = (
      pos: Float32Array | Float64Array,
      segsA: number[],
      segsB: number[],
      same: boolean,
    ): number => {
      let minDist = Infinity;
      for (let idxA = 0; idxA < segsA.length; idxA++) {
        const a = segsA[idxA];
        const startB = same ? idxA + 1 : 0;
        for (let idxB = startB; idxB < segsB.length; idxB++) {
          const b = segsB[idxB];
          if (Math.abs(prob.segArcMid[a] - prob.segArcMid[b]) < prob.exclusionArcLen) continue;
          const d = segSegDist(pos, a, b);
          if (d < minDist) minDist = d;
        }
      }
      return minDist / r0;
    };

    // 1. Clean initial clearances against Row H and self-links (>= 0.50 r0)
    expect(minPairDistR(rs.points, boSegs, rTopSegs, false)).toBeGreaterThanOrEqual(0.5);
    expect(minPairDistR(rs.points, boSegs, boSegs, true)).toBeGreaterThanOrEqual(0.5);

    const res = await runCpuRelaxationAsync(prob, {
      snapshotInterval: 100,
      yieldInterval: 20,
    });
    expect(Number.isFinite(res.finalEnergy)).toBe(true);

    // 2. Relaxed non-penetration clearances (>= 1.05 r0)
    expect(minPairDistR(res.positions, boSegs, rTopSegs, false)).toBeGreaterThanOrEqual(1.05);
    expect(minPairDistR(res.positions, boSegs, boSegs, true)).toBeGreaterThanOrEqual(1.05);

    // 3. Balanced top braid Z across alternating k/p columns & accurate swatch width match
    const boYs: number[] = [];
    for (let i = 0; i < rs.numPoints; i++) {
      if (rs.pointKind[i] === "bind_off") boYs.push(res.positions[i * 3 + 1]);
    }
    boYs.sort((a, b) => a - b);
    const boYMed = boYs[Math.floor(boYs.length / 2)];
    const colMeanZ: number[] = [];
    let boMinX = Infinity;
    let boMaxX = -Infinity;
    let midMinX = Infinity;
    let midMaxX = -Infinity;
    for (let c = 1; c <= seedPatch.numCols; c++) {
      let zSum = 0;
      let zCnt = 0;
      for (let i = 0; i < rs.numPoints; i++) {
        if (rs.pointKind[i] === "bind_off" && rs.patchCol[i] === c && res.positions[i * 3 + 1] >= boYMed) {
          zSum += res.positions[i * 3 + 2];
          zCnt++;
        }
      }
      if (zCnt > 0) colMeanZ.push(zSum / zCnt);
    }
    for (let i = 0; i < rs.numPoints; i++) {
      const x = res.positions[i * 3];
      if (rs.pointKind[i] === "bind_off") {
        if (x < boMinX) boMinX = x;
        if (x > boMaxX) boMaxX = x;
      } else if (rs.pointKind[i] === "stitch" && rs.patchRow[i] >= 4 && rs.patchRow[i] <= 7) {
        if (x < midMinX) midMinX = x;
        if (x > midMaxX) midMaxX = x;
      }
    }
    const meanZ = colMeanZ.reduce((s, v) => s + v, 0) / colMeanZ.length;
    const zStd = Math.sqrt(
      colMeanZ.reduce((s, v) => s + (v - meanZ) * (v - meanZ), 0) / colMeanZ.length,
    );
    expect(zStd).toBeLessThan(0.30 * r0);
    const widthRatio = (boMaxX - boMinX) / (midMaxX - midMinX);
    expect(widthRatio).toBeGreaterThanOrEqual(0.95);
    expect(widthRatio).toBeLessThanOrEqual(1.05);
  }, 30_000);

  it("shares identical physicsCacheKey across color-only yarn changes for 0ms re-skinning", async () => {
    const patch = patches.get("basic_rib_2x2")!;
    const keySolid = computePhysicsCacheKey(patch, worstedSolid, "fast");
    const keyGrad = computePhysicsCacheKey(patch, shortGrad, "fast");
    expect(keySolid).toBe(keyGrad);

    // Changing only twist/fuzz/luster also preserves physicsCacheKey
    const fuzzyWorsted: YarnConfig = {
      ...worstedSolid,
      surface: {
        ...worstedSolid.surface,
        fuzz: { density: 0.9, length_mm: 3.5 },
        twist: { plies: 4, direction: "Z", pitch_mm: 9.0, definition: 0.9 },
      },
    };
    expect(computePhysicsCacheKey(patch, fuzzyWorsted, "fast")).toBe(keySolid);

    // Changing radius or compressibility invalidates physicsCacheKey
    const thickWorsted: YarnConfig = {
      ...worstedSolid,
      thickness: { ...worstedSolid.thickness, radius_mm: worstedSolid.thickness.radius_mm * 1.15 },
    };
    expect(computePhysicsCacheKey(patch, thickWorsted, "fast")).not.toBe(keySolid);

    // End-to-end SolverManager LRU cache hit verification
    const manager = new SolverManager(8);
    const prep1 = preparePatchPhysics(patch, worstedSolid, "fast", { iterations: 20 });
    const run1 = await manager.relaxPrepared(prep1, worstedSolid, {
      preference: "cpu-worker",
      quality: "fast",
    });
    expect(run1.cacheHit).toBe(false);

    const prep2 = preparePatchPhysics(patch, shortGrad, "fast", { iterations: 20 });
    const run2 = await manager.relaxPrepared(prep2, shortGrad, {
      preference: "cpu-worker",
      quality: "fast",
    });
    expect(run2.cacheHit).toBe(true);
    expect(run2.result.elapsedMs).toBe(0);
    expect(run2.result.positions).toBe(run1.result.positions);
    manager.dispose();
  });

  it("cross-checks convergence metrics against Python relax_patch on compact 2x2 rib", async () => {
    const repoRoot = path.resolve(process.cwd(), "..");
    let pyJson: string;
    try {
      const { stdout } = await execFileAsync(
        "uv",
        [
          "run",
          "python",
          "-c",
          `
import json
from keito.parsers import load_yarn_file, parse_patch_text
from keito.solver.relax import SolverConfig, relax_patch

yarn = load_yarn_file("examples/yarns/wool_solid_aran.yaml")
csv = "\\n".join(["k,k,p,p,k,k,p,p"] * 6)
patch = parse_patch_text(csv, name="parity_rib_8x6")
cfg = SolverConfig(device="cpu", iterations=100)
_, res = relax_patch(patch, yarn, solver_config=cfg)
print(json.dumps({
  "initial_energy": res.metrics.initial_energy,
  "final_energy": res.metrics.final_energy,
  "draw_in": res.metrics.core_draw_in_ratio,
  "final_min_dist_r": res.metrics.final_min_dist_r,
  "z_std": res.metrics.core_z_std_relaxed_mm,
}))
`,
        ],
        { cwd: repoRoot, encoding: "utf8", timeout: 60_000 },
      );
      pyJson = stdout;
    } catch {
      // Skip live Python subprocess parity if uv/Python is unavailable in pure-Node CI
      return;
    }

    const py = JSON.parse(pyJson.trim()) as {
      initial_energy: number;
      final_energy: number;
      draw_in: number;
      final_min_dist_r: number;
      z_std: number;
    };

    const csv = Array(6).fill("k,k,p,p,k,k,p,p").join("\n");
    const patch = parsePatchText(csv, { name: "parity_rib_8x6" });
    const prep = preparePatchPhysics(patch, wool, "fast", { iterations: 100 });
    const prob = compileRelaxationProblem(prep.resampled, wool, {
      config: prep.resolvedConfig,
      alreadyResolvedConfig: true,
    });
    const ts = await runCpuRelaxationAsync(prob, {
      snapshotInterval: 100,
      yieldInterval: 20,
    });

    const tsW0 = coreWidthMm(prep.resampled, prep.resampled.points);
    const tsW1 = coreWidthMm(prep.resampled, ts.positions);
    const tsDrawIn = (tsW0 - tsW1) / tsW0;
    const tsMinDistR =
      computeMinNonAdjacentDistance(ts.positions, prob.segArcMid, prob.exclusionArcLen) /
      wool.thickness.radius_mm;
    const tsZStd = coreZStats(prep.resampled, ts.positions).std;

    // Exact initial energy agreement (same topology + same formulas!)
    const initRelDiff = Math.abs(ts.initialEnergy - py.initial_energy) / Math.max(1, py.initial_energy);
    expect(initRelDiff).toBeLessThan(1e-3);

    // Final energy, draw-in, clearance, and Z-corrugation closely match PyTorch Adam!
    const finalRelDiff = Math.abs(ts.finalEnergy - py.final_energy) / Math.max(1, py.final_energy);
    expect(finalRelDiff).toBeLessThan(0.05);
    expect(Math.abs(tsDrawIn - py.draw_in)).toBeLessThan(0.02);
    expect(Math.abs(tsMinDistR - py.final_min_dist_r)).toBeLessThan(0.08);
    expect(Math.abs(tsZStd - py.z_std)).toBeLessThan(0.15);
  }, 30_000);
});
