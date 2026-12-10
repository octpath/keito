/**
 * CPU analytical-gradient Adam physics relaxation solver + Web Worker backend wrapper.
 * 1:1 port of the Adam optimization schedule & displacement cap in `src/keito/solver/relax.py`.
 */

import type { YarnConfig } from "../models/yarn.ts";
import type { ResampledCenterline } from "../topology/resample.ts";
import {
  compileRelaxationProblem,
  computeVisibleYarnLengthM,
  type CompiledRelaxationProblem,
} from "./compiler.ts";
import { EnergyWorkspace, evaluateEnergyAndGradient, type EnergyBreakdown } from "./energy.ts";
import { SpatialHashGrid } from "./spatialHash.ts";
import type {
  PhysicsSolverBackend,
  SolverBackendKind,
  SolverProgressEvent,
  SolverRunOptions,
  SolverRunResult,
} from "./types.ts";

export interface CpuScheduleStep {
  readonly beta: number;
  readonly lr: number;
}

/**
 * Compute exact radius-annealing `beta` and cosine-decay `lr` for iteration `step` (0-indexed).
 */
export function computeStepSchedule(
  step: number,
  iterations: number,
  warmupFraction: number,
  betaStart: number,
  betaEnd: number,
  lrBase: number,
  minLrFraction: number,
): CpuScheduleStep {
  const warmupSteps = Math.max(1, Math.round(iterations * warmupFraction));
  if (step < warmupSteps) {
    const frac = step / Math.max(1, warmupSteps - 1);
    return {
      beta: betaStart + frac * (betaEnd - betaStart),
      lr: lrBase,
    };
  }
  const decayFrac = (step - warmupSteps) / Math.max(1, iterations - warmupSteps);
  const cosFactor = 0.5 * (1.0 + Math.cos(Math.PI * decayFrac));
  return {
    beta: betaEnd,
    lr: lrBase * (minLrFraction + (1.0 - minLrFraction) * cosFactor),
  };
}

/**
 * Pure synchronous zero-allocation CPU analytical-gradient Adam loop on `CompiledRelaxationProblem`.
 * Used both inside the dedicated Web Worker (`worker.ts`) and directly in Node/Vitest tests.
 */
export function runCpuRelaxationSync(
  problem: CompiledRelaxationProblem,
  options: {
    snapshotInterval?: number;
    shouldCancel?: () => boolean;
    onProgress?: (event: SolverProgressEvent) => void;
    backendLabel?: SolverBackendKind;
  } = {},
): SolverRunResult {
  const cfg = problem.config;
  const iterations = cfg.iterations;
  const n = problem.numPoints;
  const n3 = n * 3;
  const snapshotInterval = Math.max(1, options.snapshotInterval ?? 10);
  const backendLabel: SolverBackendKind = options.backendLabel ?? "cpu-worker";

  const pos = new Float32Array(problem.posInit);
  const grad = new Float32Array(n3);
  const adamM = new Float32Array(n3);
  const adamV = new Float32Array(n3);

  const beta1 = 0.8;
  const beta2 = 0.95;
  const adamEps = 1e-8;
  const maxDisp = problem.maxDisp;

  const ws = new EnergyWorkspace(problem);
  const grid = new SpatialHashGrid(problem.numSegments);
  const energy: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };

  let pairI: Int32Array = new Int32Array(0);
  let pairJ: Int32Array = new Int32Array(0);
  let pairCount = 0;

  let beta1Pow = 1.0;
  let beta2Pow = 1.0;

  let initialEnergy = 0.0;
  let finalEnergy = 0.0;
  let completedSteps = 0;
  let cancelled = false;

  const t0 = performance.now();

  for (let step = 0; step < iterations; step++) {
    if (options.shouldCancel && options.shouldCancel()) {
      cancelled = true;
      break;
    }

    const { beta, lr } = computeStepSchedule(
      step,
      iterations,
      cfg.warmupFraction,
      cfg.betaStart,
      cfg.betaEnd,
      problem.lrBase,
      cfg.minLrFraction,
    );

    if (step % cfg.neighborUpdateInterval === 0) {
      const pairs = grid.buildPairs(
        pos,
        problem.segArcMid,
        problem.neighborMargin,
        problem.exclusionArcLen,
      );
      pairI = pairs.pairI;
      pairJ = pairs.pairJ;
      pairCount = pairs.count;
    }

    evaluateEnergyAndGradient(problem, pos, grad, pairI, pairJ, pairCount, beta, ws, energy);

    if (step === 0) initialEnergy = energy.total;
    finalEnergy = energy.total;

    // Adam update with exact per-vertex displacement norm cap (relax.py L1365-1372)
    beta1Pow *= beta1;
    beta2Pow *= beta2;
    const invBias1 = 1.0 / (1.0 - beta1Pow);
    const invBias2 = 1.0 / (1.0 - beta2Pow);
    const oneMinusB1 = 1.0 - beta1;
    const oneMinusB2 = 1.0 - beta2;

    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const gx = grad[i3];
      const gy = grad[i3 + 1];
      const gz = grad[i3 + 2];

      const mx = beta1 * adamM[i3] + oneMinusB1 * gx;
      const my = beta1 * adamM[i3 + 1] + oneMinusB1 * gy;
      const mz = beta1 * adamM[i3 + 2] + oneMinusB1 * gz;
      adamM[i3] = mx;
      adamM[i3 + 1] = my;
      adamM[i3 + 2] = mz;

      const vx = beta2 * adamV[i3] + oneMinusB2 * gx * gx;
      const vy = beta2 * adamV[i3 + 1] + oneMinusB2 * gy * gy;
      const vz = beta2 * adamV[i3 + 2] + oneMinusB2 * gz * gz;
      adamV[i3] = vx;
      adamV[i3 + 1] = vy;
      adamV[i3 + 2] = vz;

      const dx = (-lr * (mx * invBias1)) / (Math.sqrt(vx * invBias2) + adamEps);
      const dy = (-lr * (my * invBias1)) / (Math.sqrt(vy * invBias2) + adamEps);
      const dz = (-lr * (mz * invBias1)) / (Math.sqrt(vz * invBias2) + adamEps);

      const norm = Math.hypot(dx, dy, dz);
      const scale = Math.min(1.0, maxDisp / (norm + 1e-8));
      pos[i3] += dx * scale;
      pos[i3 + 1] += dy * scale;
      pos[i3 + 2] += dz * scale;
    }

    completedSteps = step + 1;

    if (
      options.onProgress &&
      (completedSteps % snapshotInterval === 0 || completedSteps === iterations || step === 0)
    ) {
      const elapsedMs = performance.now() - t0;
      options.onProgress({
        step: completedSteps,
        totalSteps: iterations,
        progress: completedSteps / iterations,
        beta,
        pairCount,
        totalEnergy: energy.total,
        stretchEnergy: energy.stretch,
        bendEnergy: energy.bend,
        contactEnergy: energy.contact,
        boundEnergy: energy.bound,
        elapsedMs,
        msPerStep: elapsedMs / completedSteps,
        estimatedYarnLengthM: computeVisibleYarnLengthM(pos, problem.isDummy),
        backend: backendLabel,
        snapshotPositions: new Float32Array(pos),
      });
    }
  }

  const elapsedMs = performance.now() - t0;
  return {
    backend: backendLabel,
    positions: pos,
    iterations: completedSteps,
    elapsedMs,
    initialEnergy,
    finalEnergy,
    estimatedYarnLengthM: computeVisibleYarnLengthM(pos, problem.isDummy),
    cancelled,
  };
}

/**
 * Web Worker-backed CPU solver implementing `PhysicsSolverBackend`.
 * Automatically falls back to in-process async execution in non-browser runtimes (e.g., Vitest/Node).
 */
export class CpuWorkerSolver implements PhysicsSolverBackend {
  readonly kind: SolverBackendKind = "cpu-worker";
  private activeWorker: Worker | null = null;
  private jobCounter = 0;

  async isSupported(): Promise<boolean> {
    return true;
  }

  private terminateWorker(): void {
    if (this.activeWorker) {
      this.activeWorker.terminate();
      this.activeWorker = null;
    }
  }

  async relax(
    resampled: ResampledCenterline,
    yarn: YarnConfig,
    options: SolverRunOptions = {},
    onProgress?: (event: SolverProgressEvent) => void,
  ): Promise<SolverRunResult> {
    const problem = compileRelaxationProblem(resampled, yarn, {
      config: options.config,
      quality: options.quality,
      alreadyResolvedConfig: options.alreadyResolvedConfig,
    });
    const snapshotInterval = options.snapshotInterval ?? 12;

    // Browser path: run in dedicated module Web Worker so UI stays locked at 60fps
    if (typeof Worker !== "undefined") {
      return this.relaxInWorker(problem, snapshotInterval, options.signal, onProgress);
    }

    // Node/Vitest fallback path: run directly in-process
    return runCpuRelaxationSync(problem, {
      snapshotInterval,
      shouldCancel: () => Boolean(options.signal?.aborted),
      onProgress,
      backendLabel: "cpu-worker",
    });
  }

  private relaxInWorker(
    problem: CompiledRelaxationProblem,
    snapshotInterval: number,
    signal: AbortSignal | undefined,
    onProgress?: (event: SolverProgressEvent) => void,
  ): Promise<SolverRunResult> {
    // Cancel any previous in-flight worker immediately so switching yarn/patch feels instant
    this.terminateWorker();

    if (signal?.aborted) {
      return Promise.resolve({
        backend: "cpu-worker",
        positions: new Float32Array(problem.posInit),
        iterations: 0,
        elapsedMs: 0,
        initialEnergy: 0,
        finalEnergy: 0,
        estimatedYarnLengthM: computeVisibleYarnLengthM(problem.posInit, problem.isDummy),
        cancelled: true,
      });
    }

    const jobId = ++this.jobCounter;
    const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.activeWorker = worker;

    return new Promise<SolverRunResult>((resolve, reject) => {
      let settled = false;

      const cleanup = () => {
        if (signal) signal.removeEventListener("abort", onAbort);
        if (this.activeWorker === worker) {
          this.activeWorker = null;
        }
        worker.terminate();
      };

      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve({
          backend: "cpu-worker",
          positions: new Float32Array(problem.posInit),
          iterations: 0,
          elapsedMs: 0,
          initialEnergy: 0,
          finalEnergy: 0,
          estimatedYarnLengthM: computeVisibleYarnLengthM(problem.posInit, problem.isDummy),
          cancelled: true,
        });
      };

      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }

      worker.onmessage = (ev: MessageEvent) => {
        const msg = ev.data as
          | { type: "progress"; jobId: number; event: SolverProgressEvent }
          | { type: "done"; jobId: number; result: SolverRunResult }
          | { type: "error"; jobId: number; message: string };

        if (!msg || msg.jobId !== jobId) return;

        if (msg.type === "progress") {
          if (!settled && onProgress) {
            onProgress(msg.event);
          }
        } else if (msg.type === "done") {
          if (settled) return;
          settled = true;
          cleanup();
          resolve(msg.result);
        } else if (msg.type === "error") {
          if (settled) return;
          settled = true;
          cleanup();
          reject(new Error(msg.message));
        }
      };

      worker.onerror = (err) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(new Error(err.message || "CPU solver Web Worker error"));
      };

      worker.postMessage({
        type: "run",
        jobId,
        problem,
        snapshotInterval,
      });
    });
  }

  dispose(): void {
    this.terminateWorker();
  }
}
