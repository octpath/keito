/**
 * Pluggable physics solver boundary interface for KEITO-Mobile Phase M2
 * (Web Worker CPU analytical-gradient Adam / WebGPU Compute WGSL backend).
 */

import type { YarnConfig } from "../models/yarn.ts";
import type { ResampledCenterline } from "../topology/resample.ts";

export type SolverBackendKind = "none" | "cpu-worker" | "webgpu";

export interface SolverRunOptions {
  readonly iterations?: number;
  readonly warmupFraction?: number;
  readonly betaStart?: number;
  readonly betaEnd?: number;
  readonly neighborUpdateInterval?: number;
  readonly signal?: AbortSignal;
}

export interface SolverProgressEvent {
  readonly step: number;
  readonly totalSteps: number;
  readonly progress: number; // [0, 1]
  readonly beta: number;
  readonly pairCount: number;
  readonly totalEnergy: number;
  readonly elapsedMs: number;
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
