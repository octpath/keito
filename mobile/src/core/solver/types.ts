/**
 * Pluggable physics solver configuration, progress stream, and backend boundary types
 * for KEITO-Mobile Phase M2 (CPU Web Worker analytical-gradient Adam & WebGPU WGSL Compute).
 */

import type { YarnConfig } from "../models/yarn.ts";
import type { ResampledCenterline } from "../topology/resample.ts";

export type SolverBackendKind = "none" | "cpu-worker" | "webgpu";
export type SolverBackendPreference = "auto" | "webgpu" | "cpu-worker";
export type SolverQualityPreset = "fast" | "standard" | "high";

export const QUALITY_ITERATIONS: Record<SolverQualityPreset, number> = {
  fast: 220,
  standard: 350,
  high: 450,
};

/**
 * Exact TypeScript mirror of Python `SolverConfig` in `src/keito/solver/relax.py`.
 */
export interface SolverConfig {
  readonly iterations: number;
  readonly warmupFraction: number;
  readonly betaStart: number;
  readonly betaEnd: number;

  // Resampling & rest-length calibration
  readonly spacingRadiusScale: number;
  readonly restLengthScale: number;
  readonly cableExtraSlackPerCol: number;

  // Dimensionless energy weights
  readonly kStretch: number;
  readonly kBend: number;
  readonly kContact: number;
  readonly kContactCoreMultiplier: number;
  readonly contactCompression: number;
  readonly coreCompression: number;
  readonly exclusionArcScale: number;

  // Pitch-relative contact core caps
  readonly maxContactXyPitchXRatio: number;
  readonly maxContactXyPitchYRatio: number;
  readonly maxContactZPitchXRatio: number;

  // Soft blocking boundary & mat-support springs
  readonly kPinY: number;
  readonly kPinZ: number;
  readonly kPinXLr: number;
  readonly kInnerDummyZ: number;
  readonly kBlockMatZ: number;
  readonly kSameStitchZ: number;
  readonly kStitchRollZ: number;
  readonly kCrownGather: number;
  readonly kCrownEyelet: number;
  readonly kBorLevel: number;
  readonly kEdgeInterlock: number;
  readonly kEdgeY: number;
  readonly kEdgeZ: number;
  readonly kBoLevelY: number;

  // Optimizer & tunneling prevention
  readonly lrRadiusScale: number;
  readonly minLrFraction: number;
  readonly maxDispRadiusScale: number;
  readonly neighborUpdateInterval: number;
}

export const DEFAULT_SOLVER_CONFIG: SolverConfig = {
  iterations: 350,
  warmupFraction: 0.35,
  betaStart: 0.25,
  betaEnd: 1.0,

  spacingRadiusScale: 0.80,
  restLengthScale: 0.90,
  cableExtraSlackPerCol: 0.11,

  kStretch: 140.0,
  kBend: 0.22,
  kContact: 42.0,
  kContactCoreMultiplier: 16.0,
  contactCompression: 0.85,
  coreCompression: 0.77,
  exclusionArcScale: 2.8,

  maxContactXyPitchXRatio: 0.185,
  maxContactXyPitchYRatio: 0.245,
  maxContactZPitchXRatio: 0.255,

  kPinY: 14.0,
  kPinZ: 22.0,
  kPinXLr: 0.04,
  kInnerDummyZ: 3.5,
  kBlockMatZ: 1.0,
  kSameStitchZ: 6.5,
  kStitchRollZ: 48.0,
  kCrownGather: 2.2,
  kCrownEyelet: 95.0,
  kBorLevel: 10.0,
  kEdgeInterlock: 80.0,
  kEdgeY: 7.0,
  kEdgeZ: 2.2,
  kBoLevelY: 5.5,

  lrRadiusScale: 0.08,
  minLrFraction: 0.12,
  maxDispRadiusScale: 0.12,
  neighborUpdateInterval: 10,
};

export interface SolverRunOptions {
  readonly quality?: SolverQualityPreset;
  readonly config?: Partial<SolverConfig>;
  readonly alreadyResolvedConfig?: boolean;
  /** Emit coordinate snapshot every N steps for live 60fps animation (default 10). */
  readonly snapshotInterval?: number;
  readonly signal?: AbortSignal;
}

export interface SolverProgressEvent {
  readonly step: number;
  readonly totalSteps: number;
  readonly progress: number; // [0, 1]
  readonly beta: number;
  readonly pairCount: number;
  readonly totalEnergy: number;
  readonly stretchEnergy?: number;
  readonly bendEnergy?: number;
  readonly contactEnergy?: number;
  readonly boundEnergy?: number;
  readonly elapsedMs: number;
  readonly msPerStep: number;
  readonly estimatedYarnLengthM: number;
  readonly backend: SolverBackendKind;
  /** Optional intermediate coordinate snapshot (3 * N) for progressive live rendering. */
  readonly snapshotPositions?: Float32Array;
}

export interface SolverRunResult {
  readonly backend: SolverBackendKind;
  readonly positions: Float32Array; // flat [x0, y0, z0, ...], length 3 * N
  readonly iterations: number;
  readonly elapsedMs: number;
  readonly initialEnergy: number;
  readonly finalEnergy: number;
  readonly estimatedYarnLengthM: number;
  readonly cancelled: boolean;
}

export interface PhysicsSolverBackend {
  readonly kind: SolverBackendKind;
  isSupported(): Promise<boolean>;
  relax(
    resampled: ResampledCenterline,
    yarn: YarnConfig,
    options?: SolverRunOptions,
    onProgress?: (event: SolverProgressEvent) => void,
  ): Promise<SolverRunResult>;
  dispose?(): void;
}
