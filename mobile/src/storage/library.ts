/**
 * Unified offline library service combining read-only built-in presets (`examples/`)
 * with IndexedDB-persisted user yarns, user patches, row-tracker state, and desktop-compatible
 * `.yaml` / `.csv` import & export.
 */

import {
  exportYarnYaml,
  gridToCsv,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  parseYarnYaml,
  patchToGrid,
  type Patch,
  type YarnConfig,
} from "../core/index.ts";
import {
  createDefaultDbAdapter,
  type KeitoDbAdapter,
  type StoredKvRow,
  type StoredPatchRow,
  type StoredYarnRow,
} from "./db.ts";

export type RecordSource = "preset" | "user";

export interface LibraryYarnRecord {
  readonly id: string;
  readonly source: RecordSource;
  readonly name: string;
  readonly rawYaml: string;
  readonly config: YarnConfig;
  readonly updatedAt: number;
}

export interface LibraryPatchRecord {
  readonly id: string;
  readonly source: RecordSource;
  readonly name: string;
  readonly rawCsv: string;
  readonly patch: Patch;
  readonly updatedAt: number;
}

export const CURRENT_DEFAULTS_EPOCH = 2;
export const DEFAULT_YARN_ID = "undyed_heather_bulky";
export const DEFAULT_PATCH_ID = "aran_twin_cables_14x10";

export interface PersistedAppState {
  readonly lastYarnId?: string;
  readonly lastPatchId?: string;
  readonly defaultsEpoch?: number;
  readonly quality?: "fast" | "standard" | "high";
  readonly backendPref?: "auto" | "webgpu" | "cpu-worker";
  readonly dimCompletedRows?: boolean;
}

/**
 * Resolve initial yarn/patch selection, migrating stale pre-v2 saved defaults once
 * to the current hero pair (`undyed_heather_bulky` × `aran_twin_cables_14x10`).
 */
export function resolveInitialSelection(savedState: PersistedAppState): {
  yarnId: string;
  patchId: string;
  migrated: boolean;
} {
  const needsMigration =
    typeof savedState.defaultsEpoch !== "number" ||
    savedState.defaultsEpoch < CURRENT_DEFAULTS_EPOCH;
  if (needsMigration) {
    return {
      yarnId: DEFAULT_YARN_ID,
      patchId: DEFAULT_PATCH_ID,
      migrated: true,
    };
  }
  return {
    yarnId: savedState.lastYarnId || DEFAULT_YARN_ID,
    patchId: savedState.lastPatchId || DEFAULT_PATCH_ID,
    migrated: false,
  };
}

/**
 * Derive a filesystem- and ID-safe ASCII slug from Japanese or ASCII names,
 * ensuring uniqueness against existing IDs.
 */
export function makeSafeId(rawName: string, existingIds: Set<string>, prefix: string): string {
  const ascii = rawName
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 32);
  const base = ascii.length >= 2 ? ascii : `${prefix}_${Date.now().toString(36).slice(-5)}`;
  if (!existingIds.has(base)) return base;
  for (let i = 2; i < 1000; i++) {
    const cand = `${base}_${i}`;
    if (!existingIds.has(cand)) return cand;
  }
  return `${base}_${Date.now().toString(36)}`;
}

export class KeitoLibraryService {
  private readonly db: KeitoDbAdapter;
  private readonly presetYarns: readonly LibraryYarnRecord[];
  private readonly presetPatches: readonly LibraryPatchRecord[];
  private readonly presetYarnIds: Set<string>;
  private readonly presetPatchIds: Set<string>;

  constructor(db?: KeitoDbAdapter) {
    this.db = db ?? createDefaultDbAdapter();
    this.presetYarns = loadPresetYarns().map((y) => ({
      id: y.id,
      source: "preset" as const,
      name: y.config.name,
      rawYaml: y.rawYaml,
      config: y.config,
      updatedAt: 0,
    }));
    this.presetPatches = loadPresetPatches().map((p) => ({
      id: p.id,
      source: "preset" as const,
      name: p.patch.name || p.id,
      rawCsv: p.rawCsv,
      patch: p.patch,
      updatedAt: 0,
    }));
    this.presetYarnIds = new Set(this.presetYarns.map((y) => y.id));
    this.presetPatchIds = new Set(this.presetPatches.map((p) => p.id));
  }

  // -------------------------------------------------------------------------
  // Yarns (Presets + IndexedDB User Yarns + Desktop-Compatible YAML I/O)
  // -------------------------------------------------------------------------
  async listYarns(): Promise<LibraryYarnRecord[]> {
    const rows = await this.db.getAll<StoredYarnRow>("yarns");
    const userRecs: LibraryYarnRecord[] = [];
    for (const row of rows) {
      try {
        const config = parseYarnYaml(row.yaml);
        userRecs.push({
          id: row.id,
          source: "user",
          name: config.name || row.name,
          rawYaml: row.yaml,
          config: { ...config, id: row.id },
          updatedAt: row.updatedAt,
        });
      } catch {
        // Ignore corrupted user entry gracefully
      }
    }
    userRecs.sort((a, b) => b.updatedAt - a.updatedAt);
    return [...userRecs, ...this.presetYarns];
  }

  async saveUserYarn(
    config: YarnConfig,
    options: { overwriteId?: string | null } = {},
  ): Promise<LibraryYarnRecord> {
    const existing = await this.listYarns();
    const existingIds = new Set(existing.map((y) => y.id));

    // Built-in presets are strictly read-only; saving a modified preset creates a new user copy!
    let targetId: string;
    if (options.overwriteId && !this.presetYarnIds.has(options.overwriteId)) {
      targetId = options.overwriteId;
    } else {
      targetId = makeSafeId(config.name || config.id || "my_yarn", existingIds, "yarn");
    }

    const finalConfig: YarnConfig = { ...config, id: targetId };
    const yamlText = exportYarnYaml(finalConfig);
    // Validate round-trip before persisting
    const verified = parseYarnYaml(yamlText);
    const now = Date.now();
    await this.db.put<StoredYarnRow>("yarns", {
      id: targetId,
      name: verified.name,
      yaml: yamlText,
      updatedAt: now,
    });
    return {
      id: targetId,
      source: "user",
      name: verified.name,
      rawYaml: yamlText,
      config: { ...verified, id: targetId },
      updatedAt: now,
    };
  }

  async duplicateYarn(sourceId: string): Promise<LibraryYarnRecord> {
    const all = await this.listYarns();
    const src = all.find((y) => y.id === sourceId);
    if (!src) throw new Error(`糸 '${sourceId}' が見つかりません。`);
    const copyConfig: YarnConfig = {
      ...src.config,
      name: `${src.config.name} (コピー)`,
    };
    return this.saveUserYarn(copyConfig, { overwriteId: null });
  }

  async deleteUserYarn(id: string): Promise<void> {
    if (this.presetYarnIds.has(id)) {
      throw new Error("内蔵プリセット糸は削除できません。");
    }
    await this.db.delete("yarns", id);
  }

  async importYarnYaml(yamlText: string): Promise<LibraryYarnRecord> {
    const parsed = parseYarnYaml(yamlText);
    return this.saveUserYarn(parsed, { overwriteId: null });
  }

  exportYarnYamlFile(config: YarnConfig): { filename: string; content: string } {
    const safeStem = (config.id || "keito_yarn").replace(/[^a-zA-Z0-9_-]+/g, "_");
    return {
      filename: `${safeStem}.yaml`,
      content: exportYarnYaml(config),
    };
  }

  // -------------------------------------------------------------------------
  // Patches (Presets + IndexedDB User Patches + Desktop-Compatible CSV I/O)
  // -------------------------------------------------------------------------
  async listPatches(): Promise<LibraryPatchRecord[]> {
    const rows = await this.db.getAll<StoredPatchRow>("patches");
    const userRecs: LibraryPatchRecord[] = [];
    for (const row of rows) {
      try {
        const patch = parsePatchText(row.csv, { name: row.name });
        userRecs.push({
          id: row.id,
          source: "user",
          name: patch.name || row.name,
          rawCsv: row.csv,
          patch,
          updatedAt: row.updatedAt,
        });
      } catch {
        // Ignore corrupted entry gracefully
      }
    }
    userRecs.sort((a, b) => b.updatedAt - a.updatedAt);
    return [...userRecs, ...this.presetPatches];
  }

  async saveUserPatch(
    csvText: string,
    options: { name?: string; overwriteId?: string | null } = {},
  ): Promise<LibraryPatchRecord> {
    const parsed = parsePatchText(csvText, { name: options.name });
    const cleanName = (options.name ?? parsed.name ?? "マイ編み図").trim() || "マイ編み図";
    const normalizedCsv = gridToCsv(patchToGrid(parsed), {
      name: cleanName,
      knittingMode: parsed.knittingMode,
      bottomEdge: parsed.bottomEdge,
      topEdge: parsed.topEdge,
    });
    // Validate normalized round-trip
    const verified = parsePatchText(normalizedCsv);

    const existing = await this.listPatches();
    const existingIds = new Set(existing.map((p) => p.id));

    let targetId: string;
    if (options.overwriteId && !this.presetPatchIds.has(options.overwriteId)) {
      targetId = options.overwriteId;
    } else {
      targetId = makeSafeId(cleanName, existingIds, "patch");
    }

    const now = Date.now();
    await this.db.put<StoredPatchRow>("patches", {
      id: targetId,
      name: cleanName,
      csv: normalizedCsv,
      updatedAt: now,
    });
    return {
      id: targetId,
      source: "user",
      name: cleanName,
      rawCsv: normalizedCsv,
      patch: verified,
      updatedAt: now,
    };
  }

  async duplicatePatch(sourceId: string): Promise<LibraryPatchRecord> {
    const all = await this.listPatches();
    const src = all.find((p) => p.id === sourceId);
    if (!src) throw new Error(`編み図 '${sourceId}' が見つかりません。`);
    return this.saveUserPatch(src.rawCsv, {
      name: `${src.name} (コピー)`,
      overwriteId: null,
    });
  }

  async deleteUserPatch(id: string): Promise<void> {
    if (this.presetPatchIds.has(id)) {
      throw new Error("内蔵プリセット編み図は削除できません。");
    }
    await this.db.delete("patches", id);
  }

  async importPatchCsv(csvText: string, fallbackName = "インポート編み図"): Promise<LibraryPatchRecord> {
    const parsed = parsePatchText(csvText);
    return this.saveUserPatch(csvText, {
      name: parsed.name || fallbackName,
      overwriteId: null,
    });
  }

  exportPatchCsvFile(patch: Patch, fallbackId = "keito_patch"): { filename: string; content: string } {
    const safeStem = (patch.name || fallbackId)
      .toLowerCase()
      .normalize("NFKC")
      .replace(/[^a-z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "") || fallbackId;
    const content = gridToCsv(patchToGrid(patch), {
      name: patch.name ?? undefined,
      knittingMode: patch.knittingMode,
      bottomEdge: patch.bottomEdge,
      topEdge: patch.topEdge,
    });
    return {
      filename: `${safeStem}.csv`,
      content,
    };
  }

  // -------------------------------------------------------------------------
  // Row Tracker & App State Persistence
  // -------------------------------------------------------------------------
  async getRowTracker(patchId: string): Promise<number> {
    const row = await this.db.get<StoredKvRow>("kv", `rowTracker:${patchId}`);
    const val = typeof row?.value === "number" ? row.value : 1;
    return Math.max(1, Math.floor(val));
  }

  async setRowTracker(patchId: string, row1Based: number): Promise<void> {
    await this.db.put<StoredKvRow>("kv", {
      key: `rowTracker:${patchId}`,
      value: Math.max(1, Math.floor(row1Based)),
    });
  }

  async getAppState(): Promise<PersistedAppState> {
    const row = await this.db.get<StoredKvRow>("kv", "appState");
    return (row?.value as PersistedAppState | undefined) ?? {};
  }

  async updateAppState(patch: Partial<PersistedAppState>): Promise<PersistedAppState> {
    const cur = await this.getAppState();
    const next: PersistedAppState = { ...cur, ...patch };
    await this.db.put<StoredKvRow>("kv", { key: "appState", value: next });
    return next;
  }

  async resolveAndMigrateInitialSelection(): Promise<{
    yarnId: string;
    patchId: string;
    migrated: boolean;
    state: PersistedAppState;
  }> {
    const cur = await this.getAppState();
    const resolved = resolveInitialSelection(cur);
    if (resolved.migrated) {
      const next = await this.updateAppState({
        lastYarnId: resolved.yarnId,
        lastPatchId: resolved.patchId,
        defaultsEpoch: CURRENT_DEFAULTS_EPOCH,
      });
      return { ...resolved, state: next };
    }
    return { ...resolved, state: cur };
  }
}

/**
 * Trigger a clean browser file download for YAML / CSV / SVG / PNG.
 */
export function triggerTextDownload(filename: string, content: string, mime = "text/plain;charset=utf-8"): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
