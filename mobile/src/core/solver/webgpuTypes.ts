/**
 * Minimal strict TypeScript WebGPU interfaces so `webgpuSolver.ts` compiles cleanly
 * without requiring `@webgpu/types` as an external npm dependency.
 */

export interface GPUAdapterLike {
  readonly features?: ReadonlySet<string>;
  readonly limits?: Record<string, number>;
  requestDevice(descriptor?: Record<string, unknown>): Promise<GPUDeviceLike>;
}

export interface GPUDeviceLike {
  readonly limits?: Record<string, number>;
  readonly queue: GPUQueueLike;
  readonly lost: Promise<{ reason: string; message: string }>;
  createBuffer(descriptor: {
    size: number;
    usage: number;
    mappedAtCreation?: boolean;
  }): GPUBufferLike;
  createShaderModule(descriptor: { code: string }): GPUShaderModuleLike;
  createBindGroupLayout(descriptor: {
    entries: Array<{
      binding: number;
      visibility: number;
      buffer?: {
        type?: "uniform" | "storage" | "read-only-storage";
        hasDynamicOffset?: boolean;
      };
    }>;
  }): GPUBindGroupLayoutLike;
  createPipelineLayout(descriptor: {
    bindGroupLayouts: GPUBindGroupLayoutLike[];
  }): GPUPipelineLayoutLike;
  createComputePipeline(descriptor: {
    layout: GPUPipelineLayoutLike | "auto";
    compute: { module: GPUShaderModuleLike; entryPoint: string };
  }): GPUComputePipelineLike;
  createBindGroup(descriptor: {
    layout: GPUBindGroupLayoutLike;
    entries: Array<{
      binding: number;
      resource: { buffer: GPUBufferLike; offset?: number; size?: number };
    }>;
  }): GPUBindGroupLike;
  createCommandEncoder(): GPUCommandEncoderLike;
  destroy(): void;
}

export interface GPUQueueLike {
  writeBuffer(
    buffer: GPUBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  submit(commandBuffers: GPUCommandBufferLike[]): void;
  onSubmittedWorkDone(): Promise<void>;
}

export interface GPUBufferLike {
  readonly size: number;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface GPUShaderModuleLike {
  readonly label?: string;
}
export interface GPUBindGroupLayoutLike {
  readonly label?: string;
}
export interface GPUPipelineLayoutLike {
  readonly label?: string;
}
export interface GPUComputePipelineLike {
  getBindGroupLayout(index: number): GPUBindGroupLayoutLike;
}
export interface GPUBindGroupLike {
  readonly label?: string;
}
export interface GPUCommandBufferLike {
  readonly label?: string;
}

export interface GPUComputePassEncoderLike {
  setPipeline(pipeline: GPUComputePipelineLike): void;
  setBindGroup(index: number, bindGroup: GPUBindGroupLike, dynamicOffsets?: number[]): void;
  dispatchWorkgroups(workgroupCountX: number, workgroupCountY?: number, workgroupCountZ?: number): void;
  end(): void;
}

export interface GPUCommandEncoderLike {
  beginComputePass(): GPUComputePassEncoderLike;
  copyBufferToBuffer(
    source: GPUBufferLike,
    sourceOffset: number,
    destination: GPUBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  finish(): GPUCommandBufferLike;
}

export interface NavigatorGpuLike {
  requestAdapter(options?: { powerPreference?: "low-power" | "high-performance" }): Promise<GPUAdapterLike | null>;
}

// WebGPU standard flag constants (match W3C WebGPU spec)
export const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  MAP_WRITE: 0x0002,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

export const GPU_MAP_MODE = {
  READ: 0x0001,
} as const;

export const GPU_SHADER_STAGE = {
  COMPUTE: 0x0004,
} as const;

export function getNavigatorGpu(): NavigatorGpuLike | null {
  if (typeof navigator === "undefined") return null;
  const nav = navigator as Navigator & { gpu?: NavigatorGpuLike };
  return nav.gpu ?? null;
}
