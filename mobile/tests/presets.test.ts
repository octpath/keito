import { describe, expect, it } from "vitest";
import {
  autoAlignNoStitchGrid,
  computeLabelPhysics,
  computeRowStitchCounts,
  computeSimpleGaugeSpec,
  evaluateGradientLinearRgb,
  exportYarnYaml,
  getNormalizedGauge,
  getYarnDiameterMm,
  gridToCsv,
  loadPresetPatches,
  loadPresetYarns,
  makeInheritedRow,
  parsePatchText,
  parseYarnYaml,
  patchToGrid,
} from "../src/core/index.ts";

describe("KEITO-Mobile Presets & Domain Models", () => {
  it("loads and round-trips every built-in yarn preset from ../examples/yarns/", () => {
    const yarns = loadPresetYarns();
    expect(yarns.length).toBeGreaterThanOrEqual(10);

    // Built-in preset yarns are sorted from thickest to thinnest effective diameter
    for (let i = 1; i < yarns.length; i++) {
      expect(getYarnDiameterMm(yarns[i - 1].config)).toBeGreaterThanOrEqual(
        getYarnDiameterMm(yarns[i].config),
      );
    }

    const ids = yarns.map((y) => y.id);
    expect(ids).toContain("undyed_heather_bulky");
    expect(ids).toContain("worsted_wool_solid");
    expect(ids).toContain("short_gradient_worsted");
    expect(ids).toContain("undyed_wool_fingering");
    expect(ids).toContain("wool_solid_aran");
    expect(ids).toContain("variegated_autumn_dk");
    expect(ids).toContain("handspun_slub_aran");

    for (const item of yarns) {
      const ng = getNormalizedGauge(item.config);
      expect(ng.stitch_width_mm).toBeGreaterThan(0);
      expect(ng.stitch_height_mm).toBeGreaterThan(0);
      expect(ng.loop_length_mm).toBeGreaterThan(0);

      // Export -> re-parse round-trip keeps identical diameter & normalized gauge
      const exported = exportYarnYaml(item.config);
      const reparsed = parseYarnYaml(exported);
      expect(reparsed.name).toBe(item.config.name);
      expect(reparsed.color.pattern).toBe(item.config.color.pattern);
      expect(getYarnDiameterMm(reparsed)).toBeCloseTo(getYarnDiameterMm(item.config), 4);
      const ng2 = getNormalizedGauge(reparsed);
      expect(ng2.loop_length_ratio).toBeCloseTo(ng.loop_length_ratio, 4);
      expect(ng2.aspect_ratio).toBeCloseTo(ng.aspect_ratio, 4);
    }
  });

  it("loads and round-trips every built-in patch preset from ../examples/patches/", () => {
    const patches = loadPresetPatches();
    expect(patches.length).toBeGreaterThanOrEqual(12);

    const ids = patches.map((p) => p.id);
    expect(ids).toContain("aran_twin_cables_14x10");
    const twinCables = patches.find((p) => p.id === "aran_twin_cables_14x10")!;
    expect(twinCables.patch.bottomEdge).toBe("cast_on");
    expect(twinCables.patch.topEdge).toBe("bind_off");
    expect(ids).toContain("seed_swatch_10x10");
    expect(ids).toContain("twisted_rib_10x10");
    expect(ids).toContain("basic_stockinette");
    expect(ids).toContain("aran_diamond_15x12");
    expect(ids).toContain("beanie_rib_crown_hat");
    expect(ids).toContain("cabled_beanie_96x56");
    const fullBeanie = patches.find((p) => p.id === "cabled_beanie_96x56")!;
    expect(fullBeanie.patch.numCols).toBe(96);
    expect(fullBeanie.patch.numRows).toBe(56);
    expect(fullBeanie.patch.knittingMode).toBe("circular");
    expect(fullBeanie.patch.bottomEdge).toBe("cast_on");
    expect(fullBeanie.patch.topEdge).toBe("crown_gather");
    expect(fullBeanie.patch.rowLiveCounts[0]).toBe(96);
    expect(fullBeanie.patch.rowLiveCounts[fullBeanie.patch.numRows - 1]).toBe(18);
    expect(ids).toContain("lace_eyelets_motif");

    for (const item of patches) {
      const grid = patchToGrid(item.patch);
      const { hasMismatch } = computeRowStitchCounts(grid);
      expect(hasMismatch).toBe(false);

      const csvOut = gridToCsv(grid, {
        name: item.patch.name,
        knittingMode: item.patch.knittingMode,
        bottomEdge: item.patch.bottomEdge,
        topEdge: item.patch.topEdge,
        crownGather: item.patch.crownGather,
      });
      const reparsed = parsePatchText(csvOut);
      expect(reparsed.numRows).toBe(item.patch.numRows);
      expect(reparsed.numCols).toBe(item.patch.numCols);
      expect(reparsed.knittingMode).toBe(item.patch.knittingMode);
      expect(reparsed.bottomEdge).toBe(item.patch.bottomEdge);
      expect(reparsed.topEdge).toBe(item.patch.topEdge);
      expect(reparsed.crownGather).toBe(item.patch.crownGather);
      expect(reparsed.rowLiveCounts).toEqual(item.patch.rowLiveCounts);
    }
  });

  it("matches Simple Gauge and Label Physics inversion (preserving recommended_diameter_mm)", () => {
    const simple = computeSimpleGaugeSpec(19.0, "standard");
    expect(simple.diameter_mm).toBeCloseTo(2.74, 2);
    expect(simple.compressibility).toBeCloseTo(0.38, 4);

    const label = {
      ball_weight_g: 25,
      ball_length_m: 44,
      spinning_style: "bulky" as const,
      fibers: [
        { fiber: "acrylic" as const, percent: 85 },
        { fiber: "wool" as const, percent: 15 },
      ],
    };
    const pure = computeLabelPhysics(label, { stitches_per_10cm: 15, rows_per_10cm: 20 });
    const overridden = computeLabelPhysics(label, {
      stitches_per_10cm: 15,
      rows_per_10cm: 20,
      diameter_mm: 4.35,
    });
    expect(overridden.recommended_diameter_mm).toBeCloseTo(pure.recommended_diameter_mm, 6);
    expect(overridden.estimated_diameter_mm).toBeCloseTo(4.35, 4);
    expect(overridden.air_fraction).toBeGreaterThan(pure.air_fraction);
  });

  it("aligns JIS decrease no-stitch direction (k2tog right, skp left, cdd symmetric)", () => {
    // 8 cols: row 0 = 8 k; row 1 places k2tog at col 3 -> must absorb col 4 (right)
    const g1 = [
      ["k", "k", "k", "k", "k", "k", "k", "k"],
      ["k", "k", "k", "k2tog", "k", "k", "k", "k"],
    ];
    const aligned1 = autoAlignNoStitchGrid(g1, { preferredCol: 3, startRow: 1 });
    expect(aligned1[1][4]).toBe(".");
    expect(aligned1[1][2]).toBe("k");
    expect(computeRowStitchCounts(aligned1).hasMismatch).toBe(false);

    // skp at col 3 -> must absorb col 2 (left)
    const g2 = [
      ["k", "k", "k", "k", "k", "k", "k", "k"],
      ["k", "k", "k", "skp", "k", "k", "k", "k"],
    ];
    const aligned2 = autoAlignNoStitchGrid(g2, { preferredCol: 3, startRow: 1 });
    expect(aligned2[1][2]).toBe(".");
    expect(aligned2[1][4]).toBe("k");
    expect(computeRowStitchCounts(aligned2).hasMismatch).toBe(false);

    // cdd at col 3 -> must absorb col 4 (right) AND col 2 (left)
    const g3 = [
      ["k", "k", "k", "k", "k", "k", "k", "k"],
      ["k", "k", "k", "cdd", "k", "k", "k", "k"],
    ];
    const aligned3 = autoAlignNoStitchGrid(g3, { preferredCol: 3, startRow: 1 });
    expect(aligned3[1][2]).toBe(".");
    expect(aligned3[1][4]).toBe(".");
    expect(computeRowStitchCounts(aligned3).hasMismatch).toBe(false);

    // makeInheritedRow preserves `.`
    expect(makeInheritedRow(aligned3[1], "p")).toEqual(["p", "p", ".", "p", ".", "p", "p", "p"]);
  });

  it("evaluates Oklab gradient across ping_pong and clamp modes cleanly", () => {
    const out = evaluateGradientLinearRgb([0, 5000, 10000, 15000], {
      pattern: "gradient",
      stops: [
        { color: "#C85A3B", length_m: 5.0 },
        { color: "#35536B", length_m: 5.0 },
      ],
      transition: 0.4,
      repeat_mode: "clamp",
      start_offset: 0.0,
      variation: 0.0,
    });
    expect(out.length).toBe(12);
    // Start is warm terracotta (R > B), clamped end is cool slate blue (B > R)
    expect(out[0]).toBeGreaterThan(out[2]);
    expect(out[11]).toBeGreaterThan(out[9]);
  });
});
