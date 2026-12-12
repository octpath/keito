/**
 * Dedicated Web Worker entrypoint running the zero-allocation CPU analytical-gradient
 * Adam physics solver off the main UI thread.
 */

import type { CompiledRelaxationProblem } from "./compiler.ts";
import { runCpuRelaxationAsync, runCpuRelaxationSync } from "./cpuSolver.ts";

interface WorkerRunMessage {
  readonly type: "run";
  readonly jobId: number;
  readonly problem: CompiledRelaxationProblem;
  readonly snapshotInterval: number;
}

const workerScope = self as unknown as {
  onmessage: ((ev: MessageEvent<WorkerRunMessage>) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

workerScope.onmessage = (ev: MessageEvent<WorkerRunMessage>) => {
  const msg = ev.data;
  if (!msg || msg.type !== "run") return;

  const onProgress = (event: import("./types.ts").SolverProgressEvent) => {
    const transfer: Transferable[] = [];
    if (event.snapshotPositions) {
      transfer.push(event.snapshotPositions.buffer);
    }
    workerScope.postMessage({ type: "progress", jobId: msg.jobId, event }, transfer);
  };

  // For large meshes (>25k verts), yield between chunks inside the Worker so progress
  // messages flush promptly to the UI thread and large-hat progress never looks stalled.
  if (msg.problem.numPoints > 25_000) {
    const yieldInterval = msg.problem.numPoints > 80_000 ? 1 : 2;
    void runCpuRelaxationAsync(msg.problem, {
      snapshotInterval: msg.snapshotInterval,
      yieldInterval,
      backendLabel: "cpu-worker",
      onProgress,
    })
      .then((result) => {
        workerScope.postMessage({ type: "done", jobId: msg.jobId, result }, [
          result.positions.buffer,
        ]);
      })
      .catch((err: unknown) => {
        workerScope.postMessage({
          type: "error",
          jobId: msg.jobId,
          message: err instanceof Error ? err.message : String(err),
        });
      });
    return;
  }

  try {
    const result = runCpuRelaxationSync(msg.problem, {
      snapshotInterval: msg.snapshotInterval,
      backendLabel: "cpu-worker",
      onProgress,
    });
    workerScope.postMessage({ type: "done", jobId: msg.jobId, result }, [result.positions.buffer]);
  } catch (err) {
    workerScope.postMessage({
      type: "error",
      jobId: msg.jobId,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
