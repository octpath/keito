/// <reference types="vite/client" />

declare module "virtual:keito-presets" {
  export interface RawPresetAsset {
    readonly id: string;
    readonly filename: string;
    readonly content: string;
  }
  export const PRESET_YARNS_RAW: readonly RawPresetAsset[];
  export const PRESET_PATCHES_RAW: readonly RawPresetAsset[];
}
