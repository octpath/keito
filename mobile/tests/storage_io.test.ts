import { describe, expect, it } from "vitest";
import { parsePatchText, parseYarnYaml } from "../src/core/index.ts";
import { MemoryDbAdapter } from "../src/storage/db.ts";
import {
  CURRENT_DEFAULTS_EPOCH,
  DEFAULT_PATCH_ID,
  DEFAULT_YARN_ID,
  KeitoLibraryService,
} from "../src/storage/library.ts";

describe("Phase M4 Offline IndexedDB/Memory Storage & YAML/CSV Compatibility", () => {
  it("protects built-in presets and supports full yarn save, duplicate, delete, and YAML round-trip", async () => {
    const lib = new KeitoLibraryService(new MemoryDbAdapter());
    const initialYarns = await lib.listYarns();
    expect(initialYarns.length).toBeGreaterThanOrEqual(8);
    expect(initialYarns.every((y) => y.source === "preset")).toBe(true);

    // Built-in preset cannot be deleted
    await expect(lib.deleteUserYarn("wool_solid_aran")).rejects.toThrow();

    // Saving a modified preset creates a new user yarn without touching the preset
    const wool = initialYarns.find((y) => y.id === "wool_solid_aran")!;
    const saved = await lib.saveUserYarn(
      { ...wool.config, name: "マイ並太ウール濃紺" },
      { overwriteId: "wool_solid_aran" },
    );
    expect(saved.source).toBe("user");
    expect(saved.id).not.toBe("wool_solid_aran");

    // Duplicate & delete
    const dup = await lib.duplicateYarn(saved.id);
    expect(dup.source).toBe("user");
    expect(dup.name).toContain("(コピー)");

    const exported = lib.exportYarnYamlFile(saved.config);
    expect(exported.filename.endsWith(".yaml")).toBe(true);
    const reParsed = parseYarnYaml(exported.content);
    expect(reParsed.name).toBe("マイ並太ウール濃紺");

    const imported = await lib.importYarnYaml(exported.content);
    expect(imported.source).toBe("user");
    expect(imported.name).toBe("マイ並太ウール濃紺");

    await lib.deleteUserYarn(dup.id);
    const afterDel = await lib.listYarns();
    expect(afterDel.find((y) => y.id === dup.id)).toBeUndefined();
    expect(afterDel.find((y) => y.id === "wool_solid_aran")).toBeDefined();
  });

  it("supports patch save, duplicate, delete, CSV round-trip, row tracker, and app state persistence", async () => {
    const lib = new KeitoLibraryService(new MemoryDbAdapter());
    const initialPatches = await lib.listPatches();
    expect(initialPatches.length).toBeGreaterThanOrEqual(10);

    await expect(lib.deleteUserPatch("aran_diamond_15x12")).rejects.toThrow();

    const csv = [
      "# name: テスト輪編みキャップ",
      "# knitting_mode: circular",
      "# bottom_edge: cast_on",
      "# top_edge: crown_gather",
      "k2tog,.,k2tog,.,k2tog,.,k2tog,.",
      "k,k,k,k,k,k,k,k",
      "k,p,k,p,k,p,k,p",
    ].join("\n");

    const imported = await lib.importPatchCsv(csv);
    expect(imported.source).toBe("user");
    expect(imported.patch.knittingMode).toBe("circular");
    expect(imported.patch.bottomEdge).toBe("cast_on");
    expect(imported.patch.topEdge).toBe("crown_gather");

    const exported = lib.exportPatchCsvFile(imported.patch, imported.id);
    expect(exported.filename.endsWith(".csv")).toBe(true);
    const reparsed = parsePatchText(exported.content);
    expect(reparsed.knittingMode).toBe("circular");
    expect(reparsed.topEdge).toBe("crown_gather");

    // Duplicate & delete
    const dup = await lib.duplicatePatch(imported.id);
    expect(dup.source).toBe("user");
    await lib.deleteUserPatch(dup.id);

    // Row tracker & app state persistence
    expect(await lib.getRowTracker(imported.id)).toBe(1);
    await lib.setRowTracker(imported.id, 3);
    expect(await lib.getRowTracker(imported.id)).toBe(3);

    await lib.updateAppState({ lastPatchId: imported.id, quality: "high", dimCompletedRows: false });
    const st = await lib.getAppState();
    expect(st.lastPatchId).toBe(imported.id);
    expect(st.quality).toBe("high");
    expect(st.dimCompletedRows).toBe(false);
  });

  it("migrates legacy saved app state once to the v2 default yarn/patch pair and preserves later user picks", async () => {
    const lib = new KeitoLibraryService(new MemoryDbAdapter());

    // Simulate an existing user who previously visited under older defaults (no defaultsEpoch)
    await lib.updateAppState({
      lastYarnId: "wool_solid_aran",
      lastPatchId: "seed_swatch_10x10",
      quality: "standard",
    });

    const firstBoot = await lib.resolveAndMigrateInitialSelection();
    expect(firstBoot.migrated).toBe(true);
    expect(firstBoot.yarnId).toBe(DEFAULT_YARN_ID);
    expect(firstBoot.patchId).toBe(DEFAULT_PATCH_ID);
    expect(firstBoot.state.defaultsEpoch).toBe(CURRENT_DEFAULTS_EPOCH);
    expect(firstBoot.state.quality).toBe("standard");

    // Once migrated, user changes are persisted and NOT overwritten on subsequent launches
    await lib.updateAppState({ lastYarnId: "donegal_tweed_slub", lastPatchId: "seed_swatch_10x10" });
    const secondBoot = await lib.resolveAndMigrateInitialSelection();
    expect(secondBoot.migrated).toBe(false);
    expect(secondBoot.yarnId).toBe("donegal_tweed_slub");
    expect(secondBoot.patchId).toBe("seed_swatch_10x10");
  });
});
