import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  evaluateGradientLinearRgb,
  generateTopology,
  parsePatchText,
  parseYarnYaml,
  resampleTopology,
  type BottomEdgeMode,
  type TopEdgeMode,
} from "../src/core/index.ts";

const TESTS_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(TESTS_DIR, "..", "..");
const COMPACT_FIXTURE_PATH = path.join(TESTS_DIR, "fixtures", "golden_parity_compact.json");

interface CaseSpec {
  id: string;
  patch_file?: string;
  patch_text?: string;
  yarn_file: string;
  override_bottom_edge?: BottomEdgeMode;
  override_top_edge?: TopEdgeMode;
}

type CompactSampleTuple = [
  number, // idx
  number, // x
  number, // y
  number, // z
  number | null, // rest
  number, // r
  number | null, // cr
  0 | 1, // dummy
  0 | 1, // pinned
  number, // pr
  number, // pc
  number, // r1
  number, // c1
  string, // kind
  string | null, // layer
];

interface CompactCaseFixture {
  id: string;
  spec: CaseSpec;
  topoNumPoints: number;
  numPoints: number;
  dummyCount: number;
  pinnedCount: number;
  pointKindCounts: Record<string, number>;
  bboxMin: [number, number, number];
  bboxMax: [number, number, number];
  restLengthSum: number;
  estimatedYarnLengthM: number;
  bobbleMarkers: Array<[number, number, number, number, number]>;
  samples: CompactSampleTuple[];
  gradientSamples?: Array<[number, number, number, number]>;
}

const COMPACT_FIXTURE = JSON.parse(fs.readFileSync(COMPACT_FIXTURE_PATH, "utf-8")) as {
  cases: CompactCaseFixture[];
};

function runTsCase(spec: CaseSpec) {
  const yarnYaml = fs.readFileSync(path.join(REPO_ROOT, spec.yarn_file), "utf-8");
  const yarn = parseYarnYaml(yarnYaml);
  const patchText = spec.patch_file
    ? fs.readFileSync(path.join(REPO_ROOT, spec.patch_file), "utf-8")
    : spec.patch_text!;
  const patch = parsePatchText(patchText, {
    bottomEdge: spec.override_bottom_edge ?? null,
    topEdge: spec.override_top_edge ?? null,
  });
  const topo = generateTopology(patch, yarn);
  const res = resampleTopology(topo, yarn, {
    spacingRadiusScale: 0.8,
    restLengthScale: 0.9,
    cableExtraSlackPerCol: 0.11,
  });
  return { yarn, patch, topo, res };
}

function hasPythonKeitoEnv(): boolean {
  const probe = spawnSync("uv", ["run", "python", "-c", "import keito"], {
    cwd: REPO_ROOT,
    stdio: "ignore",
    timeout: 15_000,
  });
  return probe.status === 0;
}

describe("Python <-> TypeScript Golden Parity (Compact Fixture, Node-only CI safe)", () => {
  for (const fx of COMPACT_FIXTURE.cases) {
    it(`matches Python compact golden fixture (< 1e-5 mm) for '${fx.id}'`, () => {
      const { yarn, topo, res } = runTsCase(fx.spec);

      expect(topo.numPoints).toBe(fx.topoNumPoints);
      expect(res.numPoints).toBe(fx.numPoints);

      let dummyCount = 0;
      let pinnedCount = 0;
      const kindCounts: Record<string, number> = {};
      const bboxMin = [Infinity, Infinity, Infinity];
      const bboxMax = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < res.numPoints; i++) {
        if (res.isDummy[i]) dummyCount++;
        if (res.isPinned[i]) pinnedCount++;
        const k = res.pointKind[i];
        kindCounts[k] = (kindCounts[k] ?? 0) + 1;
        for (let a = 0; a < 3; a++) {
          const v = res.points[i * 3 + a];
          if (v < bboxMin[a]) bboxMin[a] = v;
          if (v > bboxMax[a]) bboxMax[a] = v;
        }
      }

      expect(dummyCount).toBe(fx.dummyCount);
      expect(pinnedCount).toBe(fx.pinnedCount);
      expect(kindCounts).toEqual(fx.pointKindCounts);

      for (let a = 0; a < 3; a++) {
        expect(Math.abs(bboxMin[a] - fx.bboxMin[a])).toBeLessThan(1e-5);
        expect(Math.abs(bboxMax[a] - fx.bboxMax[a])).toBeLessThan(1e-5);
      }

      let restSum = 0;
      for (let i = 0; i < res.restLengths.length; i++) restSum += res.restLengths[i];
      expect(Math.abs(restSum - fx.restLengthSum)).toBeLessThan(1e-3);
      expect(Math.abs(res.estimatedYarnLengthM - fx.estimatedYarnLengthM)).toBeLessThan(1e-5);

      expect(res.bobbleMarkers.length).toBe(fx.bobbleMarkers.length);
      for (let m = 0; m < fx.bobbleMarkers.length; m++) {
        const exp = fx.bobbleMarkers[m];
        const got = res.bobbleMarkers[m];
        expect(got.patchRow).toBe(exp[0]);
        expect(got.patchCol).toBe(exp[1]);
        expect(Math.abs(got.positionMm[0] - exp[2])).toBeLessThan(1e-5);
        expect(Math.abs(got.positionMm[1] - exp[3])).toBeLessThan(1e-5);
        expect(Math.abs(got.positionMm[2] - exp[4])).toBeLessThan(1e-5);
      }

      for (const s of fx.samples) {
        const [idx, ex, ey, ez, eRest, eR, eCr, eDummy, ePin, ePr, ePc, eR1, eC1, eKind, eLayer] = s;
        expect(Math.abs(res.points[idx * 3] - ex)).toBeLessThan(1e-5);
        expect(Math.abs(res.points[idx * 3 + 1] - ey)).toBeLessThan(1e-5);
        expect(Math.abs(res.points[idx * 3 + 2] - ez)).toBeLessThan(1e-5);
        if (eRest !== null) {
          expect(Math.abs(res.restLengths[idx] - eRest)).toBeLessThan(1e-5);
        }
        expect(Math.abs(res.radiiMm[idx] - eR)).toBeLessThan(1e-5);
        if (eCr !== null) {
          expect(Math.abs(res.collisionRadiiMm[idx] - eCr)).toBeLessThan(1e-5);
        }
        expect(res.isDummy[idx]).toBe(eDummy);
        expect(res.isPinned[idx]).toBe(ePin);
        expect(res.paddedRow[idx]).toBe(ePr);
        expect(res.paddedCol[idx]).toBe(ePc);
        expect(res.patchRow[idx]).toBe(eR1);
        expect(res.patchCol[idx]).toBe(eC1);
        expect(res.pointKind[idx]).toBe(eKind);
        expect(res.cableLayer[idx]).toBe(eLayer);
      }

      if (fx.gradientSamples && yarn.color.pattern === "gradient") {
        const sArr = fx.gradientSamples.map((g) => g[0]);
        const rgb = evaluateGradientLinearRgb(sArr, yarn.color);
        for (let k = 0; k < fx.gradientSamples.length; k++) {
          expect(Math.abs(rgb[k * 3] - fx.gradientSamples[k][1])).toBeLessThan(1e-5);
          expect(Math.abs(rgb[k * 3 + 1] - fx.gradientSamples[k][2])).toBeLessThan(1e-5);
          expect(Math.abs(rgb[k * 3 + 2] - fx.gradientSamples[k][3])).toBeLessThan(1e-5);
        }
      }
    });
  }
});

describe.skipIf(!hasPythonKeitoEnv())(
  "Live Full-Vertex Python <-> TypeScript Parity (100% of vertices & metadata)",
  () => {
    it("matches EVERY vertex, restLength, radius, and metadata (< 1e-5 mm) across all 7 cases", () => {
      const pyScript = `
import base64, json, sys
import numpy as np
from keito.parsers import load_yarn_file, parse_patch_file, parse_patch_text
from keito.solver.cache import compute_visible_arc_lengths_mm
from keito.solver.relax import SolverConfig
from keito.solver.resample import resample_topology
from keito.topology import TopologyConfig, generate_topology

specs = json.loads(sys.stdin.read())
sol = SolverConfig()
topo_cfg = TopologyConfig()
out = []
for sp in specs:
    yarn = load_yarn_file(sp["yarn_file"])
    if "patch_file" in sp:
        patch = parse_patch_file(
            sp["patch_file"],
            bottom_edge=sp.get("override_bottom_edge"),
            top_edge=sp.get("override_top_edge"),
        )
    else:
        patch = parse_patch_text(sp["patch_text"])
    topo = generate_topology(patch, yarn, topo_cfg)
    res = resample_topology(
        topo, yarn, patch=patch,
        spacing_radius_scale=sol.spacing_radius_scale,
        rest_length_scale=sol.rest_length_scale,
        cable_extra_slack_per_col=sol.cable_extra_slack_per_col,
    )
    vis_arc = compute_visible_arc_lengths_mm(res.points, res.is_dummy)
    out.append({
        "id": sp["id"],
        "n": res.num_points,
        "points_b64": base64.b64encode(np.ascontiguousarray(res.points, dtype="<f8").tobytes()).decode("ascii"),
        "rest_b64": base64.b64encode(np.ascontiguousarray(res.rest_lengths, dtype="<f8").tobytes()).decode("ascii"),
        "radii_b64": base64.b64encode(np.ascontiguousarray(res.radii_mm, dtype="<f8").tobytes()).decode("ascii"),
        "col_r_b64": base64.b64encode(np.ascontiguousarray(res.collision_radii_mm, dtype="<f8").tobytes()).decode("ascii"),
        "dummy_b64": base64.b64encode(np.ascontiguousarray(res.is_dummy, dtype=np.uint8).tobytes()).decode("ascii"),
        "pinned_b64": base64.b64encode(np.ascontiguousarray(res.is_pinned, dtype=np.uint8).tobytes()).decode("ascii"),
        "pad_r_b64": base64.b64encode(np.ascontiguousarray(res.padded_row, dtype="<i4").tobytes()).decode("ascii"),
        "pad_c_b64": base64.b64encode(np.ascontiguousarray(res.padded_col, dtype="<i4").tobytes()).decode("ascii"),
        "pat_r_b64": base64.b64encode(np.ascontiguousarray(res.patch_row, dtype="<i4").tobytes()).decode("ascii"),
        "pat_c_b64": base64.b64encode(np.ascontiguousarray(res.patch_col, dtype="<i4").tobytes()).decode("ascii"),
        "point_kind": list(res.point_kind),
        "cable_layer": list(res.cable_layer),
        "est_yarn_m": float(vis_arc[-1] / 1000.0),
    })
sys.stdout.write(json.dumps(out))
`;
      const specs = COMPACT_FIXTURE.cases.map((c) => c.spec);
      const proc = spawnSync("uv", ["run", "python", "-c", pyScript], {
        cwd: REPO_ROOT,
        input: JSON.stringify(specs),
        encoding: "utf-8",
        maxBuffer: 256 * 1024 * 1024,
        timeout: 60_000,
      });
      expect(proc.status, proc.stderr).toBe(0);

      const pyResults = JSON.parse(proc.stdout) as Array<{
        id: string;
        n: number;
        points_b64: string;
        rest_b64: string;
        radii_b64: string;
        col_r_b64: string;
        dummy_b64: string;
        pinned_b64: string;
        pad_r_b64: string;
        pad_c_b64: string;
        pat_r_b64: string;
        pat_c_b64: string;
        point_kind: string[];
        cable_layer: (string | null)[];
        est_yarn_m: number;
      }>;

      const decodeF64 = (b64: string): Float64Array => {
        const buf = Buffer.from(b64, "base64");
        return new Float64Array(buf.buffer, buf.byteOffset, buf.byteLength / 8);
      };
      const decodeI32 = (b64: string): Int32Array => {
        const buf = Buffer.from(b64, "base64");
        return new Int32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
      };
      const decodeU8 = (b64: string): Uint8Array => {
        const buf = Buffer.from(b64, "base64");
        return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      };

      for (let ci = 0; ci < specs.length; ci++) {
        const py = pyResults[ci];
        const { res } = runTsCase(specs[ci]);
        expect(res.numPoints, `${py.id}: numPoints`).toBe(py.n);

        const pyPts = decodeF64(py.points_b64);
        const pyRest = decodeF64(py.rest_b64);
        const pyRadii = decodeF64(py.radii_b64);
        const pyColR = decodeF64(py.col_r_b64);
        const pyDummy = decodeU8(py.dummy_b64);
        const pyPinned = decodeU8(py.pinned_b64);
        const pyPadR = decodeI32(py.pad_r_b64);
        const pyPadC = decodeI32(py.pad_c_b64);
        const pyPatR = decodeI32(py.pat_r_b64);
        const pyPatC = decodeI32(py.pat_c_b64);

        let maxPtErr = 0;
        for (let i = 0; i < pyPts.length; i++) {
          const err = Math.abs(res.points[i] - pyPts[i]);
          if (err > maxPtErr) maxPtErr = err;
        }
        expect(maxPtErr, `${py.id}: max xyz err`).toBeLessThan(1e-5);

        let maxRestErr = 0;
        for (let i = 0; i < pyRest.length; i++) {
          const err = Math.abs(res.restLengths[i] - pyRest[i]);
          if (err > maxRestErr) maxRestErr = err;
        }
        expect(maxRestErr, `${py.id}: max restLength err`).toBeLessThan(1e-5);

        let maxRadErr = 0;
        for (let i = 0; i < pyRadii.length; i++) {
          const err = Math.abs(res.radiiMm[i] - pyRadii[i]);
          if (err > maxRadErr) maxRadErr = err;
        }
        expect(maxRadErr, `${py.id}: max radiiMm err`).toBeLessThan(1e-5);

        let maxColRErr = 0;
        for (let i = 0; i < pyColR.length; i++) {
          const err = Math.abs(res.collisionRadiiMm[i] - pyColR[i]);
          if (err > maxColRErr) maxColRErr = err;
        }
        expect(maxColRErr, `${py.id}: max collisionRadiiMm err`).toBeLessThan(1e-5);

        for (let i = 0; i < py.n; i++) {
          expect(res.isDummy[i], `${py.id}: isDummy[${i}]`).toBe(pyDummy[i]);
          expect(res.isPinned[i], `${py.id}: isPinned[${i}]`).toBe(pyPinned[i]);
          expect(res.paddedRow[i], `${py.id}: paddedRow[${i}]`).toBe(pyPadR[i]);
          expect(res.paddedCol[i], `${py.id}: paddedCol[${i}]`).toBe(pyPadC[i]);
          expect(res.patchRow[i], `${py.id}: patchRow[${i}]`).toBe(pyPatR[i]);
          expect(res.patchCol[i], `${py.id}: patchCol[${i}]`).toBe(pyPatC[i]);
          expect(res.pointKind[i], `${py.id}: pointKind[${i}]`).toBe(py.point_kind[i]);
          expect(res.cableLayer[i], `${py.id}: cableLayer[${i}]`).toBe(py.cable_layer[i]);
        }

        expect(Math.abs(res.estimatedYarnLengthM - py.est_yarn_m)).toBeLessThan(1e-5);
      }
    });
  },
);
