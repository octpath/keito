import { describe, expect, it } from "vitest";
import {
  computeLabelPhysics,
  computePhysicsCacheKey,
  computeSimpleGaugeSpec,
  loadPresetYarns,
  type LabelSpecConfig,
  type YarnConfig,
} from "../src/core/index.ts";
import { detectYarnSpecMode, planGradientCycleSwatch } from "../src/ui/yarnLogic.ts";

describe("Phase M4 Yarn Editor 3-Mode Auto-Detection & 1-Cycle Gradient Planner", () => {
  const presetYarns = loadPresetYarns();
  const byId = new Map(presetYarns.map((y) => [y.id, y.config]));

  it("auto-detects zero-drift exclusive mode across all built-in presets, simple yarns, and overridden label yarns", () => {
    for (const entry of presetYarns) {
      const det = detectYarnSpecMode(entry.config);
      expect(["label", "simple", "manual"]).toContain(det.specMode);
      if (entry.config.label_spec) {
        expect(det.specMode).toBe("label");
        expect(det.labelPhysics).not.toBeNull();
      } else {
        expect(det.specMode).not.toBe("label");
      }
    }

    // Simple mode exact match
    const baseWool = byId.get("wool_solid_aran")!;
    const simpSpec = computeSimpleGaugeSpec(19.0, "bulky");
    const simpleYarn: YarnConfig = {
      ...baseWool,
      label_spec: null,
      gauge: { mode: "absolute", stitches_per_10cm: 19.0, rows_per_10cm: 26.0 },
      thickness: {
        ...baseWool.thickness,
        radius_mm: simpSpec.diameter_mm / 2.0,
        plump: simpSpec.plump,
        compressibility: simpSpec.compressibility,
        elasticity: simpSpec.elasticity,
      },
    };
    const detSimple = detectYarnSpecMode(simpleYarn);
    expect(detSimple.specMode).toBe("simple");
    expect(detSimple.simpleStyle).toBe("bulky");

    // Commercial label mode with manual diameter micro-adjustment preserves `recommended_diameter_mm`
    const lblSpec: LabelSpecConfig = {
      ball_weight_g: 25,
      ball_length_m: 44,
      fibers: [
        { fiber: "acrylic", percent: 85 },
        { fiber: "wool", percent: 15 },
      ],
      spinning_style: "bulky",
    };
    const estBase = computeLabelPhysics(lblSpec, { stitches_per_10cm: 15.0, rows_per_10cm: 20.0 });
    const customDia = estBase.recommended_diameter_mm + 0.35;
    const estOver = computeLabelPhysics(lblSpec, {
      stitches_per_10cm: 15.0,
      rows_per_10cm: 20.0,
      diameter_mm: customDia,
    });
    expect(estOver.recommended_diameter_mm).toBeCloseTo(estBase.recommended_diameter_mm, 3);
    expect(estOver.estimated_diameter_mm).toBeCloseTo(customDia, 2);

    const labelYarn: YarnConfig = {
      ...baseWool,
      label_spec: lblSpec,
      gauge: { mode: "absolute", stitches_per_10cm: 15.0, rows_per_10cm: 20.0 },
      thickness: {
        ...baseWool.thickness,
        radius_mm: customDia / 2.0,
        compressibility: estOver.compressibility,
        elasticity: estOver.elasticity,
        plump: estOver.compressibility >= 0.65,
      },
    };
    const detLabel = detectYarnSpecMode(labelYarn);
    expect(detLabel.specMode).toBe("label");
    expect(detLabel.labelOverrideDiameter).toBe(true);
    expect(detLabel.labelPhysics!.recommended_diameter_mm).toBeCloseTo(estBase.recommended_diameter_mm, 3);
  });

  it("plans 1-cycle gradient stockinette swatch at 1/1 for ~14m autumn yarn and auto-scales 375m cake yarn", () => {
    const autumn = byId.get("variegated_autumn_dk")!;
    const cake = byId.get("long_gradient_cake_dk")!;

    const planAutumn = planGradientCycleSwatch(autumn, "auto");
    expect(planAutumn.actualCycleLengthM).toBeGreaterThan(8);
    expect(planAutumn.actualCycleLengthM).toBeLessThan(25);
    expect(planAutumn.scaleDenominator).toBe(1);
    expect(planAutumn.cols * planAutumn.rows).toBeGreaterThanOrEqual(120);
    expect(planAutumn.previewPatch.numCols).toBe(planAutumn.cols);
    expect(planAutumn.previewPatch.numRows).toBe(planAutumn.rows);

    const planCake = planGradientCycleSwatch(cake, "auto");
    expect(planCake.actualCycleLengthM).toBeGreaterThan(200);
    expect(planCake.scaleDenominator).toBeGreaterThanOrEqual(10);
    expect(planCake.cols).toBeLessThanOrEqual(44);
    expect(planCake.rows).toBeLessThanOrEqual(32);

    // Must NEVER mutate original cake yarn stops, and physicsCacheKey stays 100% identical!
    expect(cake.color.pattern).toBe("gradient");
    if (cake.color.pattern === "gradient" && planCake.previewYarn.color.pattern === "gradient") {
      expect(cake.color.stops[0].length_m).toBeGreaterThan(planCake.previewYarn.color.stops[0].length_m);
    }
    const origKey = computePhysicsCacheKey(planCake.previewPatch, cake, "fast");
    const prevKey = computePhysicsCacheKey(planCake.previewPatch, planCake.previewYarn, "fast");
    expect(prevKey).toBe(origKey);
  });
});
