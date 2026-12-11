/**
 * Single-source-of-truth preset loader backed by `virtual:keito-presets` (`../examples/`).
 */

import { PRESET_PATCHES_RAW, PRESET_YARNS_RAW } from "virtual:keito-presets";
import { parsePatchText, type Patch } from "./models/patch.ts";
import { getYarnDiameterMm, parseYarnYaml, type YarnConfig } from "./models/yarn.ts";

export interface PresetYarnEntry {
  readonly id: string;
  readonly filename: string;
  readonly rawYaml: string;
  readonly config: YarnConfig;
}

export interface PresetPatchEntry {
  readonly id: string;
  readonly filename: string;
  readonly rawCsv: string;
  readonly patch: Patch;
}

export function loadPresetYarns(): PresetYarnEntry[] {
  return PRESET_YARNS_RAW.map((item) => {
    const config = parseYarnYaml(item.content);
    return {
      id: config.id || item.id,
      filename: item.filename,
      rawYaml: item.content,
      config,
    };
  }).sort(
    (a, b) =>
      getYarnDiameterMm(b.config) - getYarnDiameterMm(a.config) || a.id.localeCompare(b.id),
  );
}

export function loadPresetPatches(): PresetPatchEntry[] {
  return PRESET_PATCHES_RAW.map((item) => {
    const patch = parsePatchText(item.content, { name: undefined });
    const resolved: Patch = patch.name ? patch : { ...patch, name: item.id };
    return {
      id: item.id,
      filename: item.filename,
      rawCsv: item.content,
      patch: resolved,
    };
  });
}
