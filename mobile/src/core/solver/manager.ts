/**
 * High-level solver orchestrator combining backend selection (`auto` / `webgpu` / `cpu-worker`),
 * automatic fallback on WebGPU unavailability/error, and in-memory LRU physics caching.
 */

import type { Patch } from "../models/patch.ts";
import type { YarnConfig } from "../models/yarn.ts";
import { generateTopology } from "../topology/builder.ts";
import { resampleTopology, type ResampledCenterline } from "../topology/resample.ts";
import {
  computePhysicsCacheKey,
  RelaxationLruCache,
  resolveSolverConfigForYarn,
  type CachedRelaxationEntry,
} from "./compiler.ts";
import { CpuWorkerSolver } from "./cpuSolver.ts";
import type {
  PhysicsSolverBackend,
  SolverBackendKind,
  SolverBackendPreference,
  SolverConfig,
  SolverProgressEvent,
  SolverQualityPreset,
  SolverRunOptions,
  SolverRunResult,
} from "./types.ts";
import { WebGpuSolver } from "./webgpuSolver.ts";

export interface PreparedPatchPhysics {
  readonly resampled: ResampledCenterline;
  readonly resolvedConfig: SolverConfig;
  readonly cacheKey: string;
}

/**
 * Generate topology + resample using fiber-adjusted `restLengthScale` so TS matches
 * Python `relax_patch()` 1:1.
 */
export function preparePatchPhysics(
  patch: Patch,
  yarn: YarnConfig,
  quality: SolverQualityPreset = "standard",
  configOverrides?: Partial<SolverConfig>,
): PreparedPatchPhysics {
  const resolvedConfig = resolveSolverConfigForYarn(yarn, configOverrides, quality);
  const topo = generateTopology(patch, yarn);
  const resampled = resampleTopology(topo, yarn, {
    spacingRadiusScale: resolvedConfig.spacingRadiusScale,
    restLengthScale: resolvedConfig.restLengthScale,
    cableExtraSlackPerCol: resolvedConfig.cableExtraSlackPerCol,
  });
  const cacheKey = computePhysicsCacheKey(patch, yarn, quality, configOverrides);
  return { resampled, resolvedConfig, cacheKey };
}

export class SolverManager {
  private readonly cpuBackend = new CpuWorkerSolver();
  private readonly gpuBackend = new WebGpuSolver();
  readonly cache: RelaxationLruCache;
  private webgpuAvailable: boolean | null = null;

  constructor(maxCacheEntries = 16) {
    this.cache = new RelaxationLruCache(maxCacheEntries);
  }

  async detectWebGpu(): Promise<boolean> {
    if (this.webgpuAvailable === null) {
      this.webgpuAvailable = await this.gpuBackend.isSupported();
    }
    return this.webgpuAvailable;
  }

  async resolveBackend(preference: SolverBackendPreference): Promise<PhysicsSolverBackend> {
    if (preference === "cpu-worker") {
      return this.cpuBackend;
    }
    const gpuOk = await this.detectWebGpu();
    if (gpuOk) {
      return this.gpuBackend;
    }
    return this.cpuBackend;
  }

  getCached(cacheKey: string): CachedRelaxationEntry | undefined {
    return this.cache.get(cacheKey);
  }

  async relaxPrepared(
    prepared: PreparedPatchPhysics,
    yarn: YarnConfig,
    options: {
      preference?: SolverBackendPreference;
      quality?: SolverQualityPreset;
      snapshotInterval?: number;
      signal?: AbortSignal;
      bypassCache?: boolean;
      onProgress?: (event: SolverProgressEvent) => void;
    } = {},
  ): Promise<{ result: SolverRunResult; cacheHit: boolean }> {
    const quality = options.quality ?? "standard";
    if (!options.bypassCache) {
      const hit = this.cache.get(prepared.cacheKey);
      if (hit && hit.positions.length === prepared.resampled.numPoints * 3) {
        return {
          cacheHit: true,
          result: {
            backend: hit.backend as SolverBackendKind,
            positions: hit.positions,
            iterations: hit.iterations,
            elapsedMs: 0,
            initialEnergy: hit.initialEnergy,
            finalEnergy: hit.finalEnergy,
            estimatedYarnLengthM: hit.estimatedYarnLengthM,
            cancelled: false,
          },
        };
      }
    }

    const backend = await this.resolveBackend(options.preference ?? "auto");
    const runOpts: SolverRunOptions = {
      quality,
      config: prepared.resolvedConfig,
      alreadyResolvedConfig: true,
      snapshotInterval: options.snapshotInterval ?? 10,
      signal: options.signal,
    };

    const result = await backend.relax(prepared.resampled, yarn, runOpts, options.onProgress);

    if (!result.cancelled && result.iterations > 0) {
      this.cache.set({
        key: prepared.cacheKey,
        positions: result.positions,
        backend: result.backend,
        iterations: result.iterations,
        elapsedMs: result.elapsedMs,
        initialEnergy: result.initialEnergy,
        finalEnergy: result.finalEnergy,
        estimatedYarnLengthM: result.estimatedYarnLengthM,
      });
    }

    return { result, cacheHit: false };
  }

  dispose(): void {
    this.cpuBackend.dispose();
    this.gpuBackend.dispose();
    this.cache.clear();
  }
}
