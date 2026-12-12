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

export interface CpuRelaxationLoopOptions {
  snapshotInterval?: number;
  shouldCancel?: () => boolean;
  onProgress?: (event: SolverProgressEvent) => void;
  backendLabel?: SolverBackendKind;
}

class CpuRelaxationStepper {
  readonly iterations: number;
  private readonly problem: CompiledRelaxationProblem;
  private readonly snapshotInterval: number;
  private readonly backendLabel: SolverBackendKind;
  private readonly shouldCancel?: () => boolean;
  private readonly onProgress?: (event: SolverProgressEvent) => void;

  private readonly n: number;
  private readonly pos: Float32Array;
  private readonly grad: Float32Array;
  private readonly adamM: Float32Array;
  private readonly adamV: Float32Array;
  private readonly ws: EnergyWorkspace;
  private readonly grid: SpatialHashGrid;
  private readonly energy: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };

  private pairI: Int32Array = new Int32Array(0);
  private pairJ: Int32Array = new Int32Array(0);
  private pairCount = 0;

  private beta1Pow = 1.0;
  private beta2Pow = 1.0;
  private initialEnergy = 0.0;
  private finalEnergy = 0.0;
  private completedSteps = 0;
  private cancelled = false;
  private readonly t0: number;

  constructor(problem: CompiledRelaxationProblem, options: CpuRelaxationLoopOptions = {}) {
    this.problem = problem;
    this.iterations = problem.config.iterations;
    this.snapshotInterval = Math.max(1, options.snapshotInterval ?? 10);
    this.backendLabel = options.backendLabel ?? "cpu-worker";
    this.shouldCancel = options.shouldCancel;
    this.onProgress = options.onProgress;

    this.n = problem.numPoints;
    const n3 = this.n * 3;
    this.pos = new Float32Array(problem.posInit);
    this.grad = new Float32Array(n3);
    this.adamM = new Float32Array(n3);
    this.adamV = new Float32Array(n3);
    this.ws = new EnergyWorkspace(problem);
    this.grid = new SpatialHashGrid(problem.numSegments);
    this.t0 = performance.now();
  }

  /** Advance steps `[startStep, endStep)`. Returns `false` if cancelled early. */
  runRange(startStep: number, endStep: number): boolean {
    const problem = this.problem;
    const cfg = problem.config;
    const iterations = this.iterations;
    const n = this.n;
    const pos = this.pos;
    const grad = this.grad;
    const adamM = this.adamM;
    const adamV = this.adamV;
    const energy = this.energy;

    const beta1 = 0.8;
    const beta2 = 0.95;
    const adamEps = 1e-8;
    const oneMinusB1 = 1.0 - beta1;
    const oneMinusB2 = 1.0 - beta2;
    const maxDisp = problem.maxDisp;

    const limit = Math.min(endStep, iterations);
    for (let step = startStep; step < limit; step++) {
      if (this.shouldCancel && this.shouldCancel()) {
        this.cancelled = true;
        return false;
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
        const pairs = this.grid.buildPairs(
          pos,
          problem.segArcMid,
          problem.neighborMargin,
          problem.exclusionArcLen,
        );
        this.pairI = pairs.pairI;
        this.pairJ = pairs.pairJ;
        this.pairCount = pairs.count;
      }

      evaluateEnergyAndGradient(
        problem,
        pos,
        grad,
        this.pairI,
        this.pairJ,
        this.pairCount,
        beta,
        this.ws,
        energy,
      );

      if (step === 0) this.initialEnergy = energy.total;
      this.finalEnergy = energy.total;

      // Adam update with exact per-vertex displacement norm cap (relax.py L1365-1372)
      this.beta1Pow *= beta1;
      this.beta2Pow *= beta2;
      const invBias1 = 1.0 / (1.0 - this.beta1Pow);
      const invBias2 = 1.0 / (1.0 - this.beta2Pow);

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

      this.completedSteps = step + 1;

      if (
        this.onProgress &&
        (this.completedSteps % this.snapshotInterval === 0 ||
          this.completedSteps === iterations ||
          step === 0)
      ) {
        const elapsedMs = performance.now() - this.t0;
        this.onProgress({
          step: this.completedSteps,
          totalSteps: iterations,
          progress: this.completedSteps / iterations,
          beta,
          pairCount: this.pairCount,
          totalEnergy: energy.total,
          stretchEnergy: energy.stretch,
          bendEnergy: energy.bend,
          contactEnergy: energy.contact,
          boundEnergy: energy.bound,
          elapsedMs,
          msPerStep: elapsedMs / this.completedSteps,
          estimatedYarnLengthM: computeVisibleYarnLengthM(pos, problem.isDummy),
          backend: this.backendLabel,
          snapshotPositions: new Float32Array(pos),
        });
      }
    }
    return true;
  }

  finish(): SolverRunResult {
    const elapsedMs = performance.now() - this.t0;
    return {
      backend: this.backendLabel,
      positions: this.pos,
      iterations: this.completedSteps,
      elapsedMs,
      initialEnergy: this.initialEnergy,
      finalEnergy: this.finalEnergy,
      estimatedYarnLengthM: computeVisibleYarnLengthM(this.pos, this.problem.isDummy),
      cancelled: this.cancelled,
    };
  }
}

/**
 * Pure synchronous zero-allocation CPU analytical-gradient Adam loop on `CompiledRelaxationProblem`.
 * Used inside the dedicated Web Worker (`worker.ts`) and synchronous callers.
 */
export function runCpuRelaxationSync(
  problem: CompiledRelaxationProblem,
  options: CpuRelaxationLoopOptions = {},
): SolverRunResult {
  const stepper = new CpuRelaxationStepper(problem, options);
  stepper.runRange(0, stepper.iterations);
  return stepper.finish();
}

/**
 * Event-loop-friendly chunked CPU relaxation loop. Produces bit-for-bit identical results to
 * `runCpuRelaxationSync` while yielding to the macrotask queue every `yieldInterval` steps so
 * Node/Vitest worker IPC and single-threaded fallback environments never starve.
 */
export async function runCpuRelaxationAsync(
  problem: CompiledRelaxationProblem,
  options: CpuRelaxationLoopOptions & { yieldInterval?: number } = {},
): Promise<SolverRunResult> {
  const defaultYield = problem.numPoints > 80_000 ? 1 : problem.numPoints > 25_000 ? 3 : 20;
  const yieldInterval = Math.max(1, options.yieldInterval ?? defaultYield);
  const stepper = new CpuRelaxationStepper(problem, options);
  for (let start = 0; start < stepper.iterations; start += yieldInterval) {
    const cont = stepper.runRange(start, start + yieldInterval);
    if (!cont) break;
    await new Promise<void>((resolve) => setTimeout(resolve, 0));
  }
  return stepper.finish();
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
    const rawInterval = options.snapshotInterval ?? 12;
    // Keep progress bar & cancellation responsive on large meshes (>25k / >80k verts)
    // while leaving normal swatches (<=25k verts) 100% unchanged.
    const snapshotInterval =
      problem.numPoints > 80_000
        ? Math.min(rawInterval, 1)
        : problem.numPoints > 25_000
          ? Math.min(rawInterval, 2)
          : rawInterval;

    // Browser path: run in dedicated module Web Worker so UI stays locked at 60fps
    if (typeof Worker !== "undefined") {
      return this.relaxInWorker(problem, snapshotInterval, options.signal, onProgress);
    }

    // Node/Vitest fallback path: run chunked async so the event loop & IPC stay responsive
    return runCpuRelaxationAsync(problem, {
      snapshotInterval,
      shouldCancel: () => Boolean(options.signal?.aborted),
      onProgress,
      backendLabel: "cpu-worker",
      yieldInterval: 20,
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
