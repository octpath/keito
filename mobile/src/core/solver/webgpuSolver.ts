/**
 * WebGPU Compute Shader (WGSL) physical relaxation backend implementing `PhysicsSolverBackend`.
 *
 * Key design choices:
 * - Every energy term (stretch, ring closures, discrete elastic rod bend, ellipsoidal two-stage
 *   contact repulsion, tethers, anchors, circular rings, crown gather, plain-cell mat/flatness,
 *   4-quadrant anti-roll, BOR leveling, global centering) + Adam step + displacement cap runs on GPU.
 * - Uses IEEE-754 CAS `atomicCompareExchangeWeak` (`atomic<u32>`) for race-free `f32` gradient
 *   accumulation across parallel segments and contact pairs.
 * - Every pipeline binds <= 7 storage buffers (strictly inside the universal WebGPU limit of 8)
 *   for compatibility with iPad Safari, Android Chrome, and Desktop WebGPU.
 * - Executes `neighborUpdateInterval` (10) steps per single `queue.submit()` via 256-byte aligned
 *   dynamic uniform offsets (zero per-step readback!), reading back `pos` only at neighbor rebuild /
 *   live animation snapshot boundaries.
 * - Automatically falls back to `CpuWorkerSolver` if WebGPU is unavailable, fails, or loses device.
 */

import type { YarnConfig } from "../models/yarn.ts";
import type { ResampledCenterline } from "../topology/resample.ts";
import {
  compileRelaxationProblem,
  computeVisibleYarnLengthM,
  type CompiledRelaxationProblem,
} from "./compiler.ts";
import { computeStepSchedule, CpuWorkerSolver } from "./cpuSolver.ts";
import { EnergyWorkspace, evaluateEnergyAndGradient, type EnergyBreakdown } from "./energy.ts";
import { SpatialHashGrid, type NeighborPairBuffer } from "./spatialHash.ts";
import type {
  PhysicsSolverBackend,
  SolverBackendKind,
  SolverProgressEvent,
  SolverRunOptions,
  SolverRunResult,
} from "./types.ts";
import {
  getNavigatorGpu,
  GPU_BUFFER_USAGE,
  GPU_MAP_MODE,
  GPU_SHADER_STAGE,
  type GPUBindGroupLayoutLike,
  type GPUBindGroupLike,
  type GPUBufferLike,
  type GPUComputePipelineLike,
  type GPUDeviceLike,
} from "./webgpuTypes.ts";

const UNIFORM_STRIDE_BYTES = 256; // Guaranteed WebGPU minUniformBufferOffsetAlignment
const WORKGROUP_SIZE = 64;

const STEP_UNIFORM_WGSL = /* wgsl */ `
struct StepUniform {
  numPoints: u32,
  numSegments: u32,
  numPairs: u32,
  numRingClosures: u32,

  numTethers: u32,
  numAnchors: u32,
  numFreeSelvedge: u32,
  numCircRing: u32,

  numCrownGather: u32,
  numPlainCells: u32,
  numPlainPts: u32,
  numSamePairs: u32,

  numRollCells: u32,
  numRollLeftPts: u32,
  numRollRightPts: u32,
  numBorRows: u32,

  numBorFirstPts: u32,
  numBorLastPts: u32,
  numBoLevelY: u32,
  groupAxis: u32,

  r0: f32,
  invR: f32,
  zContactScale: f32,
  beta: f32,

  kStretch: f32,
  kBendEff: f32,
  kContactOverR3: f32,
  coreMult: f32,

  outerScale: f32,
  coreScale: f32,
  kBlockMatZ: f32,
  kSameStitchZ: f32,

  kStitchRollZ: f32,
  kBorLevel: f32,
  kCrownGatherEff: f32,
  crownCinchTargetR: f32,

  globalCenterWeightX: f32,
  globalCenterWeightZ: f32,
  lr: f32,
  maxDisp: f32,

  invBias1: f32,
  invBias2: f32,
  kBoLevelY: f32,
  _pad3: f32,
};
`;

const WGSL_CLEAR = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read_write> gradAtomic: array<atomic<u32>>;
@group(1) @binding(1) var<storage, read_write> globalXZSum: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> plainZSum: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> plainZGrad: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> rollSums: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> borSums: array<atomic<u32>>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csClear(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < u.numPoints * 3u) {
    atomicStore(&gradAtomic[idx], 0u);
  }
  if (idx < 3u) {
    atomicStore(&globalXZSum[idx], 0u);
  }
  if (idx < u.numPlainCells) {
    atomicStore(&plainZSum[idx], 0u);
    atomicStore(&plainZGrad[idx], 0u);
  }
  if (idx < u.numRollCells * 4u) {
    atomicStore(&rollSums[idx], 0u);
  }
  if (idx < u.numBorRows * 2u) {
    atomicStore(&borSums[idx], 0u);
  }
}
`;

const WGSL_STRETCH_BEND = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> restLens: array<f32>;
@group(1) @binding(2) var<storage, read> dualLens: array<f32>;
@group(1) @binding(3) var<storage, read> ringA: array<u32>;
@group(1) @binding(4) var<storage, read> ringB: array<u32>;
@group(1) @binding(5) var<storage, read> ringLen: array<f32>;
@group(1) @binding(6) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csStretch(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.numSegments) { return; }
  let i3 = i * 3u;
  let dx = pos[i3 + 3u] - pos[i3];
  let dy = pos[i3 + 4u] - pos[i3 + 1u];
  let dz = pos[i3 + 5u] - pos[i3 + 2u];
  let len = sqrt(dx * dx + dy * dy + dz * dz + 1e-10);
  let l0 = restLens[i];
  let factor = (u.kStretch * ((len - l0) / l0)) / len;
  let gx = factor * dx;
  let gy = factor * dy;
  let gz = factor * dz;
  addGrad(i3, -gx);
  addGrad(i3 + 1u, -gy);
  addGrad(i3 + 2u, -gz);
  addGrad(i3 + 3u, gx);
  addGrad(i3 + 4u, gy);
  addGrad(i3 + 5u, gz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csRingClosure(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numRingClosures) { return; }
  let a3 = ringA[k] * 3u;
  let b3 = ringB[k] * 3u;
  let dx = pos[b3] - pos[a3];
  let dy = pos[b3 + 1u] - pos[a3 + 1u];
  let dz = pos[b3 + 2u] - pos[a3 + 2u];
  let len = sqrt(dx * dx + dy * dy + dz * dz + 1e-10);
  let l0 = ringLen[k];
  let factor = (u.kStretch * ((len - l0) / l0)) / len;
  let gx = factor * dx;
  let gy = factor * dy;
  let gz = factor * dz;
  addGrad(a3, -gx);
  addGrad(a3 + 1u, -gy);
  addGrad(a3 + 2u, -gz);
  addGrad(b3, gx);
  addGrad(b3 + 1u, gy);
  addGrad(b3 + 2u, gz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBend(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (u.numSegments < 2u || i >= u.numSegments - 1u || u.kBendEff <= 0.0) { return; }
  let i3 = i * 3u;
  let e0 = vec3<f32>(pos[i3 + 3u] - pos[i3], pos[i3 + 4u] - pos[i3 + 1u], pos[i3 + 5u] - pos[i3 + 2u]);
  let e1 = vec3<f32>(pos[i3 + 6u] - pos[i3 + 3u], pos[i3 + 7u] - pos[i3 + 4u], pos[i3 + 8u] - pos[i3 + 5u]);
  let l0 = sqrt(dot(e0, e0) + 1e-10);
  let l1 = sqrt(dot(e1, e1) + 1e-10);
  let t0 = e0 / l0;
  let t1 = e1 / l1;
  let w = u.kBendEff / dualLens[i];
  let dt = (t1 - t0) * w;

  // Backprop -dt into e0 via (I - t0 t0^T) / l0, and +dt into e1 via (I - t1 t1^T) / l1
  let gt0 = -dt;
  let ge0 = (gt0 - dot(gt0, t0) * t0) / l0;
  let gt1 = dt;
  let ge1 = (gt1 - dot(gt1, t1) * t1) / l1;

  // x_i gets -ge0; x_{i+1} gets ge0 - ge1; x_{i+2} gets +ge1
  let g0 = -ge0;
  let g1 = ge0 - ge1;
  let g2 = ge1;
  addGrad(i3, g0.x);
  addGrad(i3 + 1u, g0.y);
  addGrad(i3 + 2u, g0.z);
  addGrad(i3 + 3u, g1.x);
  addGrad(i3 + 4u, g1.y);
  addGrad(i3 + 5u, g1.z);
  addGrad(i3 + 6u, g2.x);
  addGrad(i3 + 7u, g2.y);
  addGrad(i3 + 8u, g2.z);
}
`;

const WGSL_CONTACT = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> restLens: array<f32>;
@group(1) @binding(2) var<storage, read> segRadii: array<f32>;
@group(1) @binding(3) var<storage, read> pairI: array<u32>;
@group(1) @binding(4) var<storage, read> pairJ: array<u32>;
@group(1) @binding(5) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csContact(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let p = gid.x + gid.y * (nwg.x * ${WORKGROUP_SIZE}u);
  let nPairs = min(u.numPairs, arrayLength(&pairI));
  if (p >= nPairs || u.kContactOverR3 <= 0.0) { return; }
  let i = pairI[p];
  let j = pairJ[p];
  if (i == j) { return; }
  let i3 = i * 3u;
  let j3 = j * 3u;
  let sz = u.zContactScale;

  let p0 = vec3<f32>(pos[i3], pos[i3 + 1u], pos[i3 + 2u] * sz);
  let p1 = vec3<f32>(pos[i3 + 3u], pos[i3 + 4u], pos[i3 + 5u] * sz);
  let q0 = vec3<f32>(pos[j3], pos[j3 + 1u], pos[j3 + 2u] * sz);
  let q1 = vec3<f32>(pos[j3 + 3u], pos[j3 + 4u], pos[j3 + 5u] * sz);

  let uVec = p1 - p0;
  let vVec = q1 - q0;
  let wVec = p0 - q0;

  let a = dot(uVec, uVec);
  let b = dot(uVec, vVec);
  let c = dot(vVec, vVec);
  let d = dot(uVec, wVec);
  let e = dot(vVec, wVec);

  let eps = 1e-10;
  let denom = a * c - b * b;

  var sN: f32;
  var sD: f32;
  var tN: f32;
  var tD: f32;

  if (denom < eps) {
    sN = 0.0;
    sD = 1.0;
    tN = e;
    tD = c;
  } else {
    sN = b * e - c * d;
    sD = denom;
    tN = a * e - b * d;
    tD = denom;
    if (sN < 0.0) {
      sN = 0.0;
      tN = e;
      tD = c;
    } else if (sN > sD) {
      sN = sD;
      tN = e + b;
      tD = c;
    }
  }

  if (tN < 0.0) {
    tN = 0.0;
    let negD = -d;
    if (negD < 0.0) {
      sN = 0.0;
    } else if (negD > a) {
      sN = sD;
    } else {
      sN = negD;
      sD = a;
    }
  } else if (tN > tD) {
    tN = tD;
    let bMinusD = b - d;
    if (bMinusD < 0.0) {
      sN = 0.0;
    } else if (bMinusD > a) {
      sN = sD;
    } else {
      sN = bMinusD;
      sD = a;
    }
  }

  let sc = select(0.0, clamp(sN / sD, 0.0, 1.0), sD > eps);
  let tc = select(0.0, clamp(tN / tD, 0.0, 1.0), tD > eps);

  let delta = (p0 + sc * uVec) - (q0 + tc * vVec);
  let dist = sqrt(dot(delta, delta) + 1e-10);
  let rSum = segRadii[i] + segRadii[j];
  let dOuter = u.outerScale * rSum;
  if (dist >= dOuter) { return; }

  let penOuter = dOuter - dist;
  let dCore = u.coreScale * rSum;
  let penCore = max(0.0, dCore - dist);
  let weight = u.kContactOverR3 * restLens[i] * restLens[j];
  let factor = (-weight * (penOuter + u.coreMult * penCore)) / dist;

  let gx = factor * delta.x;
  let gy = factor * delta.y;
  let gz = factor * delta.z * sz;

  let w0 = 1.0 - sc;
  let w1 = sc;
  let u0 = 1.0 - tc;
  let u1 = tc;

  addGrad(i3, w0 * gx);
  addGrad(i3 + 1u, w0 * gy);
  addGrad(i3 + 2u, w0 * gz);
  addGrad(i3 + 3u, w1 * gx);
  addGrad(i3 + 4u, w1 * gy);
  addGrad(i3 + 5u, w1 * gz);

  addGrad(j3, -u0 * gx);
  addGrad(j3 + 1u, -u0 * gy);
  addGrad(j3 + 2u, -u0 * gz);
  addGrad(j3 + 3u, -u1 * gx);
  addGrad(j3 + 4u, -u1 * gy);
  addGrad(j3 + 5u, -u1 * gz);
}
`;

const WGSL_BOUND_BASIC = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> posInit: array<f32>;
@group(1) @binding(2) var<storage, read> tetherAB: array<u32>;
@group(1) @binding(3) var<storage, read> tetherDK: array<f32>;
@group(1) @binding(4) var<storage, read> anchorIdx: array<u32>;
@group(1) @binding(5) var<storage, read> anchorWeights: array<f32>;
@group(1) @binding(6) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csTethers(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numTethers) { return; }
  let kk = tetherDK[k * 2u + 1u];
  if (kk <= 0.0) { return; }
  let a3 = tetherAB[k * 2u] * 3u;
  let b3 = tetherAB[k * 2u + 1u] * 3u;
  let d0 = tetherDK[k * 2u];
  let dx = pos[a3] - pos[b3];
  let dy = pos[a3 + 1u] - pos[b3 + 1u];
  let dz = pos[a3 + 2u] - pos[b3 + 2u];
  let dist = sqrt(dx * dx + dy * dy + dz * dz + 1e-10);
  let factor = (u.invR * kk * (dist - d0)) / dist;
  let gx = factor * dx;
  let gy = factor * dy;
  let gz = factor * dz;
  addGrad(a3, gx);
  addGrad(a3 + 1u, gy);
  addGrad(a3 + 2u, gz);
  addGrad(b3, -gx);
  addGrad(b3 + 1u, -gy);
  addGrad(b3 + 2u, -gz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csAnchors(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numAnchors) { return; }
  let i3 = anchorIdx[k] * 3u;
  let k3 = k * 3u;
  let wx = anchorWeights[k3] * u.invR;
  let wy = anchorWeights[k3 + 1u] * u.invR;
  let wz = anchorWeights[k3 + 2u] * u.invR;
  addGrad(i3, wx * (pos[i3] - posInit[i3]));
  addGrad(i3 + 1u, wy * (pos[i3 + 1u] - posInit[i3 + 1u]));
  addGrad(i3 + 2u, wz * (pos[i3 + 2u] - posInit[i3 + 2u]));
}
`;

const WGSL_BOUND_SPECIAL = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> posInit: array<f32>;
@group(1) @binding(2) var<storage, read> freeSelvedgeIdx: array<u32>;
@group(1) @binding(3) var<storage, read> circRingIdx: array<u32>;
@group(1) @binding(4) var<storage, read> circRingParams: array<f32>;
@group(1) @binding(5) var<storage, read> crownGatherIdx: array<u32>;
@group(1) @binding(6) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csFreeSelvedge(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numFreeSelvedge || u.kBlockMatZ <= 0.0) { return; }
  let zOff = freeSelvedgeIdx[k] * 3u + 2u;
  addGrad(zOff, u.invR * 0.65 * u.kBlockMatZ * pos[zOff]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csCircRing(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numCircRing) { return; }
  let i3 = circRingIdx[k] * 3u;
  let pOff = k * 5u;
  let tx = circRingParams[pOff];
  let tz = circRingParams[pOff + 1u];
  let rTarget = circRingParams[pOff + 2u];
  let wTang = circRingParams[pOff + 3u] * u.invR;
  let wRad = circRingParams[pOff + 4u] * u.invR;

  let px = pos[i3];
  let pz = pos[i3 + 2u];
  let dx = px - posInit[i3];
  let dz = pz - posInit[i3 + 2u];
  let tangErr = dx * tx + dz * tz;
  let rCur = sqrt(px * px + pz * pz + 1e-8);
  let rFactor = (wRad * (rCur - rTarget)) / rCur;

  addGrad(i3, wTang * tangErr * tx + rFactor * px);
  addGrad(i3 + 2u, wTang * tangErr * tz + rFactor * pz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csCrownGather(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numCrownGather || u.kCrownGatherEff <= 0.0) { return; }
  let i3 = crownGatherIdx[k] * 3u;
  let px = pos[i3];
  let pz = pos[i3 + 2u];
  let rCur = sqrt(px * px + pz * pz + 1e-8);
  if (rCur > u.crownCinchTargetR) {
    let f = (u.invR * u.kCrownGatherEff * (rCur - u.crownCinchTargetR)) / rCur;
    addGrad(i3, f * px);
    addGrad(i3 + 2u, f * pz);
  }
}
`;

const WGSL_PLAIN_GROUP = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> plainPtCell: array<u32>;
@group(1) @binding(2) var<storage, read> plainCounts: array<f32>;
@group(1) @binding(3) var<storage, read> samePairs: array<u32>;
@group(1) @binding(4) var<storage, read_write> plainZSum: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> plainZGrad: array<atomic<u32>>;
@group(1) @binding(6) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addPlainSum(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&plainZSum[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&plainZSum[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addPlainGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&plainZGrad[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&plainZGrad[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csPlainAccum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numPlainPts) { return; }
  let pt = plainPtCell[k * 2u];
  let cid = plainPtCell[k * 2u + 1u];
  addPlainSum(cid, pos[pt * 3u + 2u]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csPlainMatGrad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= u.numPlainCells || u.kBlockMatZ <= 0.0) { return; }
  let zSum = bitcast<f32>(atomicLoad(&plainZSum[c]));
  // cnt * (zSum / cnt) == zSum
  addPlainGrad(c, u.invR * u.kBlockMatZ * zSum);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csPlainSameGrad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numSamePairs || u.kSameStitchZ <= 0.0) { return; }
  let a = samePairs[k * 2u];
  let b = samePairs[k * 2u + 1u];
  let ca = plainCounts[a];
  let cb = plainCounts[b];
  let za = bitcast<f32>(atomicLoad(&plainZSum[a])) / ca;
  let zb = bitcast<f32>(atomicLoad(&plainZSum[b])) / cb;
  let g = u.invR * u.kSameStitchZ * 0.5 * (ca + cb) * (za - zb);
  addPlainGrad(a, g);
  addPlainGrad(b, -g);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csPlainScatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numPlainPts) { return; }
  let pt = plainPtCell[k * 2u];
  let cid = plainPtCell[k * 2u + 1u];
  let g = bitcast<f32>(atomicLoad(&plainZGrad[cid])) / plainCounts[cid];
  addGrad(pt * 3u + 2u, g);
}
`;

const WGSL_ROLL_GROUP = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> rollLeftPtCid: array<u32>;
@group(1) @binding(2) var<storage, read> rollRightPtCid: array<u32>;
@group(1) @binding(3) var<storage, read> rollCounts: array<f32>;
@group(1) @binding(4) var<storage, read_write> rollSums: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addRollSum(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&rollSums[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&rollSums[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csRollAccumLeft(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numRollLeftPts) { return; }
  let pt3 = rollLeftPtCid[k * 2u] * 3u;
  let c4 = rollLeftPtCid[k * 2u + 1u] * 4u;
  addRollSum(c4, pos[pt3 + 1u]);
  addRollSum(c4 + 1u, pos[pt3 + 2u]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csRollAccumRight(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numRollRightPts) { return; }
  let pt3 = rollRightPtCid[k * 2u] * 3u;
  let c4 = rollRightPtCid[k * 2u + 1u] * 4u;
  addRollSum(c4 + 2u, pos[pt3 + 1u]);
  addRollSum(c4 + 3u, pos[pt3 + 2u]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csRollScatterLeft(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numRollLeftPts || u.kStitchRollZ <= 0.0) { return; }
  let pt3 = rollLeftPtCid[k * 2u] * 3u;
  let c = rollLeftPtCid[k * 2u + 1u];
  let lCnt = rollCounts[c * 2u];
  let rCnt = rollCounts[c * 2u + 1u];
  let c4 = c * 4u;
  let dy = bitcast<f32>(atomicLoad(&rollSums[c4])) / lCnt - bitcast<f32>(atomicLoad(&rollSums[c4 + 2u])) / rCnt;
  let dz = bitcast<f32>(atomicLoad(&rollSums[c4 + 1u])) / lCnt - bitcast<f32>(atomicLoad(&rollSums[c4 + 3u])) / rCnt;
  let scale = (u.invR * u.kStitchRollZ * (lCnt + rCnt)) / lCnt;
  addGrad(pt3 + 1u, scale * dy);
  addGrad(pt3 + 2u, scale * dz);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csRollScatterRight(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numRollRightPts || u.kStitchRollZ <= 0.0) { return; }
  let pt3 = rollRightPtCid[k * 2u] * 3u;
  let c = rollRightPtCid[k * 2u + 1u];
  let lCnt = rollCounts[c * 2u];
  let rCnt = rollCounts[c * 2u + 1u];
  let c4 = c * 4u;
  let dy = bitcast<f32>(atomicLoad(&rollSums[c4])) / lCnt - bitcast<f32>(atomicLoad(&rollSums[c4 + 2u])) / rCnt;
  let dz = bitcast<f32>(atomicLoad(&rollSums[c4 + 1u])) / lCnt - bitcast<f32>(atomicLoad(&rollSums[c4 + 3u])) / rCnt;
  let scale = -(u.invR * u.kStitchRollZ * (lCnt + rCnt)) / rCnt;
  addGrad(pt3 + 1u, scale * dy);
  addGrad(pt3 + 2u, scale * dz);
}
`;

const WGSL_BOR_GLOBAL = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> borFirstPtRid: array<u32>;
@group(1) @binding(2) var<storage, read> borLastPtRid: array<u32>;
@group(1) @binding(3) var<storage, read> borCounts: array<f32>;
@group(1) @binding(4) var<storage, read_write> borSums: array<atomic<u32>>;
@group(1) @binding(5) var<storage, read_write> globalXZSum: array<atomic<u32>>;
@group(1) @binding(6) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addBorSum(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&borSums[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&borSums[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addGlobalSum(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&globalXZSum[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&globalXZSum[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csGlobalAccum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.numPoints) { return; }
  if (u.globalCenterWeightX > 0.0) {
    addGlobalSum(0u, pos[i * 3u]);
  }
  if (u.globalCenterWeightZ > 0.0) {
    addGlobalSum(1u, pos[i * 3u + 2u]);
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csGlobalScatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.numPoints) { return; }
  let invN = 1.0 / f32(u.numPoints);
  if (u.globalCenterWeightX > 0.0) {
    let meanX = bitcast<f32>(atomicLoad(&globalXZSum[0u])) * invN;
    addGrad(i * 3u, u.invR * u.globalCenterWeightX * meanX * invN);
  }
  if (u.globalCenterWeightZ > 0.0) {
    let meanZ = bitcast<f32>(atomicLoad(&globalXZSum[1u])) * invN;
    addGrad(i * 3u + 2u, u.invR * u.globalCenterWeightZ * meanZ * invN);
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBorAccumFirst(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numBorFirstPts) { return; }
  let pt = borFirstPtRid[k * 2u];
  let rid = borFirstPtRid[k * 2u + 1u];
  addBorSum(rid * 2u, pos[pt * 3u + u.groupAxis]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBorAccumLast(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numBorLastPts) { return; }
  let pt = borLastPtRid[k * 2u];
  let rid = borLastPtRid[k * 2u + 1u];
  addBorSum(rid * 2u + 1u, pos[pt * 3u + u.groupAxis]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBorScatterFirst(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numBorFirstPts) { return; }
  let pt = borFirstPtRid[k * 2u];
  let rid = borFirstPtRid[k * 2u + 1u];
  let fCnt = borCounts[rid * 3u];
  let lCnt = borCounts[rid * 3u + 1u];
  let wGrp = borCounts[rid * 3u + 2u];
  if (wGrp <= 0.0) { return; }
  let diff = bitcast<f32>(atomicLoad(&borSums[rid * 2u])) / fCnt
           - bitcast<f32>(atomicLoad(&borSums[rid * 2u + 1u])) / lCnt;
  let g = (u.invR * wGrp * diff) / fCnt;
  addGrad(pt * 3u + u.groupAxis, g);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBorScatterLast(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numBorLastPts) { return; }
  let pt = borLastPtRid[k * 2u];
  let rid = borLastPtRid[k * 2u + 1u];
  let fCnt = borCounts[rid * 3u];
  let lCnt = borCounts[rid * 3u + 1u];
  let wGrp = borCounts[rid * 3u + 2u];
  if (wGrp <= 0.0) { return; }
  let diff = bitcast<f32>(atomicLoad(&borSums[rid * 2u])) / fCnt
           - bitcast<f32>(atomicLoad(&borSums[rid * 2u + 1u])) / lCnt;
  let g = -(u.invR * wGrp * diff) / lCnt;
  addGrad(pt * 3u + u.groupAxis, g);
}
`;

const WGSL_BO_LEVEL = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read> pos: array<f32>;
@group(1) @binding(1) var<storage, read> posInit: array<f32>;
@group(1) @binding(2) var<storage, read> boLevelIdx: array<u32>;
@group(1) @binding(3) var<storage, read_write> globalXZSum: array<atomic<u32>>;
@group(1) @binding(4) var<storage, read_write> gradAtomic: array<atomic<u32>>;

fn addBoDySum(val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&globalXZSum[2u]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&globalXZSum[2u], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

fn addGrad(idx: u32, val: f32) {
  if (val == 0.0) { return; }
  var oldBits: u32 = atomicLoad(&gradAtomic[idx]);
  loop {
    let newBits: u32 = bitcast<u32>(bitcast<f32>(oldBits) + val);
    let res = atomicCompareExchangeWeak(&gradAtomic[idx], oldBits, newBits);
    if (res.exchanged) { break; }
    oldBits = res.old_value;
  }
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBoLevelAccum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numBoLevelY || u.kBoLevelY <= 0.0) { return; }
  let yOff = boLevelIdx[k] * 3u + 1u;
  addBoDySum(pos[yOff] - posInit[yOff]);
}

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csBoLevelScatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= u.numBoLevelY || u.kBoLevelY <= 0.0) { return; }
  let yOff = boLevelIdx[k] * 3u + 1u;
  let meanDy = bitcast<f32>(atomicLoad(&globalXZSum[2u])) / f32(u.numBoLevelY);
  let rDy = (pos[yOff] - posInit[yOff]) - meanDy;
  addGrad(yOff, u.invR * u.kBoLevelY * rDy);
}
`;

const WGSL_ADAM = /* wgsl */ `
${STEP_UNIFORM_WGSL}
@group(0) @binding(0) var<uniform> u: StepUniform;
@group(1) @binding(0) var<storage, read_write> pos: array<f32>;
@group(1) @binding(1) var<storage, read> gradAtomic: array<u32>;
@group(1) @binding(2) var<storage, read_write> adamM: array<f32>;
@group(1) @binding(3) var<storage, read_write> adamV: array<f32>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn csAdam(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.numPoints) { return; }
  let i3 = i * 3u;
  let beta1 = 0.8;
  let beta2 = 0.95;
  let oneMinusB1 = 0.2;
  let oneMinusB2 = 0.05;
  let eps = 1e-8;

  let gx = bitcast<f32>(gradAtomic[i3]);
  let gy = bitcast<f32>(gradAtomic[i3 + 1u]);
  let gz = bitcast<f32>(gradAtomic[i3 + 2u]);

  let mx = beta1 * adamM[i3] + oneMinusB1 * gx;
  let my = beta1 * adamM[i3 + 1u] + oneMinusB1 * gy;
  let mz = beta1 * adamM[i3 + 2u] + oneMinusB1 * gz;
  adamM[i3] = mx;
  adamM[i3 + 1u] = my;
  adamM[i3 + 2u] = mz;

  let vx = beta2 * adamV[i3] + oneMinusB2 * gx * gx;
  let vy = beta2 * adamV[i3 + 1u] + oneMinusB2 * gy * gy;
  let vz = beta2 * adamV[i3 + 2u] + oneMinusB2 * gz * gz;
  adamV[i3] = vx;
  adamV[i3 + 1u] = vy;
  adamV[i3 + 2u] = vz;

  let dx = (-u.lr * (mx * u.invBias1)) / (sqrt(vx * u.invBias2) + eps);
  let dy = (-u.lr * (my * u.invBias1)) / (sqrt(vy * u.invBias2) + eps);
  let dz = (-u.lr * (mz * u.invBias1)) / (sqrt(vz * u.invBias2) + eps);

  let norm = sqrt(dx * dx + dy * dy + dz * dz);
  let scale = min(1.0, u.maxDisp / (norm + 1e-8));
  pos[i3] += dx * scale;
  pos[i3 + 1u] += dy * scale;
  pos[i3 + 2u] += dz * scale;
}
`;

function dispatchCount(n: number): number {
  return Math.ceil(n / WORKGROUP_SIZE);
}

function dispatchCount2D(n: number, maxWorkgroupsPerDim = 65535): [number, number] {
  const totalWg = Math.ceil(n / WORKGROUP_SIZE);
  if (totalWg <= maxWorkgroupsPerDim) {
    return [Math.max(1, totalWg), 1];
  }
  const wgX = Math.max(1, maxWorkgroupsPerDim);
  const wgY = Math.ceil(totalWg / wgX);
  return [wgX, wgY];
}

function createStorageBuffer(
  device: GPUDeviceLike,
  data: ArrayBufferView | null,
  minBytes: number,
  extraUsage = 0,
): GPUBufferLike {
  const byteLen = Math.max(16, minBytes, data ? data.byteLength : 0);
  const aligned = Math.ceil(byteLen / 4) * 4;
  const buf = device.createBuffer({
    size: aligned,
    usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST | extraUsage,
  });
  if (data && data.byteLength > 0) {
    device.queue.writeBuffer(buf, 0, data);
  }
  return buf;
}

function packInterleavedU32(a: Int32Array, b: Int32Array): Uint32Array {
  const out = new Uint32Array(a.length * 2);
  for (let i = 0; i < a.length; i++) {
    out[i * 2] = a[i] >>> 0;
    out[i * 2 + 1] = b[i] >>> 0;
  }
  return out;
}

function packInterleavedF32(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length * 2);
  for (let i = 0; i < a.length; i++) {
    out[i * 2] = a[i];
    out[i * 2 + 1] = b[i];
  }
  return out;
}

interface CompiledGpuPipelines {
  uniformLayout: GPUBindGroupLayoutLike;
  clear: GPUComputePipelineLike;
  stretch: GPUComputePipelineLike;
  ringClosure: GPUComputePipelineLike;
  bend: GPUComputePipelineLike;
  contact: GPUComputePipelineLike;
  tethers: GPUComputePipelineLike;
  anchors: GPUComputePipelineLike;
  freeSelvedge: GPUComputePipelineLike;
  circRing: GPUComputePipelineLike;
  crownGather: GPUComputePipelineLike;
  plainAccum: GPUComputePipelineLike;
  plainMatGrad: GPUComputePipelineLike;
  plainSameGrad: GPUComputePipelineLike;
  plainScatter: GPUComputePipelineLike;
  rollAccumLeft: GPUComputePipelineLike;
  rollAccumRight: GPUComputePipelineLike;
  rollScatterLeft: GPUComputePipelineLike;
  rollScatterRight: GPUComputePipelineLike;
  globalAccum: GPUComputePipelineLike;
  globalScatter: GPUComputePipelineLike;
  borAccumFirst: GPUComputePipelineLike;
  borAccumLast: GPUComputePipelineLike;
  borScatterFirst: GPUComputePipelineLike;
  borScatterLast: GPUComputePipelineLike;
  boLevelAccum: GPUComputePipelineLike;
  boLevelScatter: GPUComputePipelineLike;
  adam: GPUComputePipelineLike;
}

function buildPipelines(device: GPUDeviceLike): CompiledGpuPipelines {
  const uniformLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPU_SHADER_STAGE.COMPUTE,
        buffer: { type: "uniform", hasDynamicOffset: true },
      },
    ],
  });

  const ro = (binding: number) => ({
    binding,
    visibility: GPU_SHADER_STAGE.COMPUTE,
    buffer: { type: "read-only-storage" as const },
  });
  const rw = (binding: number) => ({
    binding,
    visibility: GPU_SHADER_STAGE.COMPUTE,
    buffer: { type: "storage" as const },
  });

  const makeGroup = (
    code: string,
    entries: Array<{ binding: number; visibility: number; buffer: { type: "read-only-storage" | "storage" } }>,
    entryPoints: string[],
  ): GPUComputePipelineLike[] => {
    const mod = device.createShaderModule({ code });
    const g1Layout = device.createBindGroupLayout({ entries });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [uniformLayout, g1Layout] });
    return entryPoints.map((ep) =>
      device.createComputePipeline({ layout, compute: { module: mod, entryPoint: ep } }),
    );
  };

  const [clear] = makeGroup(WGSL_CLEAR, [rw(0), rw(1), rw(2), rw(3), rw(4), rw(5)], ["csClear"]);
  const [stretch, ringClosure, bend] = makeGroup(
    WGSL_STRETCH_BEND,
    [ro(0), ro(1), ro(2), ro(3), ro(4), ro(5), rw(6)],
    ["csStretch", "csRingClosure", "csBend"],
  );
  const [contact] = makeGroup(WGSL_CONTACT, [ro(0), ro(1), ro(2), ro(3), ro(4), rw(5)], ["csContact"]);
  const [tethers, anchors] = makeGroup(
    WGSL_BOUND_BASIC,
    [ro(0), ro(1), ro(2), ro(3), ro(4), ro(5), rw(6)],
    ["csTethers", "csAnchors"],
  );
  const [freeSelvedge, circRing, crownGather] = makeGroup(
    WGSL_BOUND_SPECIAL,
    [ro(0), ro(1), ro(2), ro(3), ro(4), ro(5), rw(6)],
    ["csFreeSelvedge", "csCircRing", "csCrownGather"],
  );
  const [plainAccum, plainMatGrad, plainSameGrad, plainScatter] = makeGroup(
    WGSL_PLAIN_GROUP,
    [ro(0), ro(1), ro(2), ro(3), rw(4), rw(5), rw(6)],
    ["csPlainAccum", "csPlainMatGrad", "csPlainSameGrad", "csPlainScatter"],
  );
  const [rollAccumLeft, rollAccumRight, rollScatterLeft, rollScatterRight] = makeGroup(
    WGSL_ROLL_GROUP,
    [ro(0), ro(1), ro(2), ro(3), rw(4), rw(5)],
    ["csRollAccumLeft", "csRollAccumRight", "csRollScatterLeft", "csRollScatterRight"],
  );
  const [globalAccum, globalScatter, borAccumFirst, borAccumLast, borScatterFirst, borScatterLast] = makeGroup(
    WGSL_BOR_GLOBAL,
    [ro(0), ro(1), ro(2), ro(3), rw(4), rw(5), rw(6)],
    [
      "csGlobalAccum",
      "csGlobalScatter",
      "csBorAccumFirst",
      "csBorAccumLast",
      "csBorScatterFirst",
      "csBorScatterLast",
    ],
  );
  const [boLevelAccum, boLevelScatter] = makeGroup(
    WGSL_BO_LEVEL,
    [ro(0), ro(1), ro(2), rw(3), rw(4)],
    ["csBoLevelAccum", "csBoLevelScatter"],
  );
  const [adam] = makeGroup(WGSL_ADAM, [rw(0), ro(1), rw(2), rw(3)], ["csAdam"]);

  return {
    uniformLayout,
    clear,
    stretch,
    ringClosure,
    bend,
    contact,
    tethers,
    anchors,
    freeSelvedge,
    circRing,
    crownGather,
    plainAccum,
    plainMatGrad,
    plainSameGrad,
    plainScatter,
    rollAccumLeft,
    rollAccumRight,
    rollScatterLeft,
    rollScatterRight,
    globalAccum,
    globalScatter,
    borAccumFirst,
    borAccumLast,
    borScatterFirst,
    borScatterLast,
    boLevelAccum,
    boLevelScatter,
    adam,
  };
}

function writeStepUniform(
  u32View: Uint32Array,
  f32View: Float32Array,
  slotOffsetFloats: number,
  problem: CompiledRelaxationProblem,
  pairCount: number,
  beta: number,
  lr: number,
  invBias1: number,
  invBias2: number,
): void {
  const cfg = problem.config;
  const o = slotOffsetFloats;
  u32View[o + 0] = problem.numPoints;
  u32View[o + 1] = problem.numSegments;
  u32View[o + 2] = pairCount;
  u32View[o + 3] = problem.ringClosureA.length;

  u32View[o + 4] = problem.tetherA.length;
  u32View[o + 5] = problem.anchorIdx.length;
  u32View[o + 6] = problem.freeSelvedgeIdx.length;
  u32View[o + 7] = problem.circRingIdx.length;

  u32View[o + 8] = problem.crownGatherIdx.length;
  u32View[o + 9] = problem.numPlainCells;
  u32View[o + 10] = problem.plainPtIdx.length;
  u32View[o + 11] = problem.samePairA.length;

  u32View[o + 12] = problem.numRollCells;
  u32View[o + 13] = problem.rollLeftPt.length;
  u32View[o + 14] = problem.rollRightPt.length;
  const useEdgeCol = !problem.isCircular && problem.numEdgeColGroups > 0;
  u32View[o + 15] = useEdgeCol ? problem.numEdgeColGroups : problem.numBorRows;

  u32View[o + 16] = useEdgeCol ? problem.edgeColAPt.length : problem.borFirstPt.length;
  u32View[o + 17] = useEdgeCol ? problem.edgeColBPt.length : problem.borLastPt.length;
  u32View[o + 18] = problem.bindOffLevelYIdx.length;
  u32View[o + 19] = useEdgeCol ? 0 : 1;

  f32View[o + 20] = problem.r0;
  f32View[o + 21] = problem.invR;
  f32View[o + 22] = problem.zContactScale;
  f32View[o + 23] = beta;

  f32View[o + 24] = cfg.kStretch;
  f32View[o + 25] = cfg.kBend * problem.r0 * problem.r0;
  f32View[o + 26] = cfg.kContact / (problem.r0 * problem.r0 * problem.r0);
  f32View[o + 27] = cfg.kContactCoreMultiplier;

  f32View[o + 28] = beta * cfg.contactCompression;
  f32View[o + 29] = beta * cfg.coreCompression;
  f32View[o + 30] = cfg.kBlockMatZ;
  f32View[o + 31] = cfg.kSameStitchZ;

  f32View[o + 32] = cfg.kStitchRollZ;
  f32View[o + 33] = cfg.kBorLevel;
  f32View[o + 34] = beta * cfg.kCrownGather;
  f32View[o + 35] = problem.crownCinchTargetR;

  f32View[o + 36] = problem.globalCenterWeightX;
  f32View[o + 37] = problem.globalCenterWeightZ;
  f32View[o + 38] = lr;
  f32View[o + 39] = problem.maxDisp;

  f32View[o + 40] = invBias1;
  f32View[o + 41] = invBias2;
  f32View[o + 42] = cfg.kBoLevelY;
  f32View[o + 43] = 0;
}

export class WebGpuSolver implements PhysicsSolverBackend {
  readonly kind: SolverBackendKind = "webgpu";
  private device: GPUDeviceLike | null = null;
  private pipelines: CompiledGpuPipelines | null = null;
  private deviceLost = false;
  private readonly fallback = new CpuWorkerSolver();

  async isSupported(): Promise<boolean> {
    const gpu = getNavigatorGpu();
    if (!gpu) return false;
    try {
      const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
      return adapter !== null;
    } catch {
      return false;
    }
  }

  private async ensureDevice(): Promise<{ device: GPUDeviceLike; pipelines: CompiledGpuPipelines } | null> {
    if (this.device && this.pipelines && !this.deviceLost) {
      return { device: this.device, pipelines: this.pipelines };
    }
    const gpu = getNavigatorGpu();
    if (!gpu) return null;
    try {
      const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) return null;
      const device = await adapter.requestDevice();
      this.deviceLost = false;
      void device.lost.then(() => {
        this.deviceLost = true;
        this.device = null;
        this.pipelines = null;
      });
      const pipelines = buildPipelines(device);
      this.device = device;
      this.pipelines = pipelines;
      return { device, pipelines };
    } catch {
      return null;
    }
  }

  async relax(
    resampled: ResampledCenterline,
    yarn: YarnConfig,
    options: SolverRunOptions = {},
    onProgress?: (event: SolverProgressEvent) => void,
  ): Promise<SolverRunResult> {
    const ctx = await this.ensureDevice();
    if (!ctx) {
      return this.fallback.relax(resampled, yarn, options, onProgress);
    }

    const problem = compileRelaxationProblem(resampled, yarn, {
      config: options.config,
      quality: options.quality,
      alreadyResolvedConfig: options.alreadyResolvedConfig,
    });

    try {
      return await this.runCompiledOnGpu(ctx.device, ctx.pipelines, problem, options, onProgress);
    } catch {
      // Seamless fallback on device loss or driver quirk
      this.deviceLost = true;
      this.device = null;
      this.pipelines = null;
      return this.fallback.relax(resampled, yarn, options, onProgress);
    }
  }

  private async runCompiledOnGpu(
    device: GPUDeviceLike,
    pipes: CompiledGpuPipelines,
    problem: CompiledRelaxationProblem,
    options: SolverRunOptions,
    onProgress?: (event: SolverProgressEvent) => void,
  ): Promise<SolverRunResult> {
    const cfg = problem.config;
    const iterations = cfg.iterations;
    const n = problem.numPoints;
    const m = problem.numSegments;
    const posBytes = n * 3 * 4;
    const batchMax = Math.max(1, cfg.neighborUpdateInterval);

    const createdBuffers: GPUBufferLike[] = [];
    const track = (b: GPUBufferLike): GPUBufferLike => {
      createdBuffers.push(b);
      return b;
    };

    try {
      // Dynamic uniform buffer holding up to `batchMax` 256-byte step slots
      const uniformData = new ArrayBuffer(batchMax * UNIFORM_STRIDE_BYTES);
      const uniformU32 = new Uint32Array(uniformData);
      const uniformF32 = new Float32Array(uniformData);
      const uniformBuf = track(
        device.createBuffer({
          size: uniformData.byteLength,
          usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
        }),
      );
      const uniformBG = device.createBindGroup({
        layout: pipes.uniformLayout,
        entries: [{ binding: 0, resource: { buffer: uniformBuf, offset: 0, size: UNIFORM_STRIDE_BYTES } }],
      });

      // Core state buffers
      const posBuf = track(
        createStorageBuffer(device, problem.posInit, posBytes, GPU_BUFFER_USAGE.COPY_SRC),
      );
      const readbackBuf = track(
        device.createBuffer({
          size: Math.max(16, posBytes),
          usage: GPU_BUFFER_USAGE.COPY_DST | GPU_BUFFER_USAGE.MAP_READ,
        }),
      );
      const posInitBuf = track(createStorageBuffer(device, problem.posInit, posBytes));
      const gradAtomicBuf = track(createStorageBuffer(device, null, posBytes));
      const adamMBuf = track(createStorageBuffer(device, null, posBytes));
      const adamVBuf = track(createStorageBuffer(device, null, posBytes));

      const restLensBuf = track(createStorageBuffer(device, problem.restLens, m * 4));
      const dualLensBuf = track(createStorageBuffer(device, problem.dualLens, Math.max(1, m - 1) * 4));
      const segRadiiBuf = track(createStorageBuffer(device, problem.segColRadiiXy, m * 4));

      const ringABuf = track(createStorageBuffer(device, new Uint32Array(problem.ringClosureA), 16));
      const ringBBuf = track(createStorageBuffer(device, new Uint32Array(problem.ringClosureB), 16));
      const ringLenBuf = track(createStorageBuffer(device, problem.ringClosureLen, 16));

      const tetherABBuf = track(
        createStorageBuffer(device, packInterleavedU32(problem.tetherA, problem.tetherB), 16),
      );
      const tetherDKBuf = track(
        createStorageBuffer(device, packInterleavedF32(problem.tetherDist, problem.tetherK), 16),
      );
      const anchorIdxBuf = track(createStorageBuffer(device, new Uint32Array(problem.anchorIdx), 16));
      const anchorWBuf = track(createStorageBuffer(device, problem.anchorWeights, 16));

      const freeSelvBuf = track(createStorageBuffer(device, new Uint32Array(problem.freeSelvedgeIdx), 16));
      const circRingIdxBuf = track(createStorageBuffer(device, new Uint32Array(problem.circRingIdx), 16));
      const circRingParamsData = new Float32Array(Math.max(1, problem.circRingIdx.length) * 5);
      for (let i = 0; i < problem.circRingIdx.length; i++) {
        circRingParamsData[i * 5 + 0] = problem.circRingTangent[i * 2];
        circRingParamsData[i * 5 + 1] = problem.circRingTangent[i * 2 + 1];
        circRingParamsData[i * 5 + 2] = problem.circRingR0[i];
        circRingParamsData[i * 5 + 3] = problem.circRingWTang[i];
        circRingParamsData[i * 5 + 4] = problem.circRingWRad[i];
      }
      const circRingParamsBuf = track(createStorageBuffer(device, circRingParamsData, 20));
      const crownGatherIdxBuf = track(createStorageBuffer(device, new Uint32Array(problem.crownGatherIdx), 16));

      // Group scratch buffers
      const globalXZBuf = track(createStorageBuffer(device, null, 16));
      const plainZSumBuf = track(createStorageBuffer(device, null, Math.max(1, problem.numPlainCells) * 4));
      const plainZGradBuf = track(createStorageBuffer(device, null, Math.max(1, problem.numPlainCells) * 4));
      const rollSumsBuf = track(createStorageBuffer(device, null, Math.max(1, problem.numRollCells * 4) * 4));
      const useEdgeCol = !problem.isCircular && problem.numEdgeColGroups > 0;
      const numGrp = useEdgeCol ? problem.numEdgeColGroups : problem.numBorRows;
      const grpFirstPt = useEdgeCol ? problem.edgeColAPt : problem.borFirstPt;
      const grpFirstRid = useEdgeCol ? problem.edgeColAGid : problem.borFirstRid;
      const grpLastPt = useEdgeCol ? problem.edgeColBPt : problem.borLastPt;
      const grpLastRid = useEdgeCol ? problem.edgeColBGid : problem.borLastRid;
      const grpMeta = new Float32Array(Math.max(1, numGrp) * 3);
      for (let g = 0; g < numGrp; g++) {
        const fc = useEdgeCol ? problem.edgeColACounts[g] : problem.borFirstCounts[g];
        const lc = useEdgeCol ? problem.edgeColBCounts[g] : problem.borLastCounts[g];
        const wg = useEdgeCol ? problem.edgeColWeights[g] : cfg.kBorLevel * 0.5 * (fc + lc);
        grpMeta[g * 3 + 0] = fc;
        grpMeta[g * 3 + 1] = lc;
        grpMeta[g * 3 + 2] = wg;
      }
      const borSumsBuf = track(createStorageBuffer(device, null, Math.max(1, numGrp * 2) * 4));

      // Group topology buffers
      const plainPtCellBuf = track(
        createStorageBuffer(device, packInterleavedU32(problem.plainPtIdx, problem.plainCellIdx), 16),
      );
      const plainCountsBuf = track(createStorageBuffer(device, problem.plainCellCounts, 16));
      const samePairsBuf = track(
        createStorageBuffer(device, packInterleavedU32(problem.samePairA, problem.samePairB), 16),
      );

      const rollLeftBuf = track(
        createStorageBuffer(device, packInterleavedU32(problem.rollLeftPt, problem.rollLeftCid), 16),
      );
      const rollRightBuf = track(
        createStorageBuffer(device, packInterleavedU32(problem.rollRightPt, problem.rollRightCid), 16),
      );
      const rollCountsBuf = track(
        createStorageBuffer(device, packInterleavedF32(problem.rollLeftCounts, problem.rollRightCounts), 16),
      );

      const borFirstBuf = track(
        createStorageBuffer(device, packInterleavedU32(grpFirstPt, grpFirstRid), 16),
      );
      const borLastBuf = track(
        createStorageBuffer(device, packInterleavedU32(grpLastPt, grpLastRid), 16),
      );
      const borCountsBuf = track(createStorageBuffer(device, grpMeta, 16));
      const boLevelIdxBuf = track(
        createStorageBuffer(device, new Uint32Array(problem.bindOffLevelYIdx), 16),
      );

      // Static bind groups
      const clearBG = device.createBindGroup({
        layout: pipes.clear.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: gradAtomicBuf } },
          { binding: 1, resource: { buffer: globalXZBuf } },
          { binding: 2, resource: { buffer: plainZSumBuf } },
          { binding: 3, resource: { buffer: plainZGradBuf } },
          { binding: 4, resource: { buffer: rollSumsBuf } },
          { binding: 5, resource: { buffer: borSumsBuf } },
        ],
      });
      const stretchBendBG = device.createBindGroup({
        layout: pipes.stretch.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: restLensBuf } },
          { binding: 2, resource: { buffer: dualLensBuf } },
          { binding: 3, resource: { buffer: ringABuf } },
          { binding: 4, resource: { buffer: ringBBuf } },
          { binding: 5, resource: { buffer: ringLenBuf } },
          { binding: 6, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const boundBasicBG = device.createBindGroup({
        layout: pipes.tethers.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: posInitBuf } },
          { binding: 2, resource: { buffer: tetherABBuf } },
          { binding: 3, resource: { buffer: tetherDKBuf } },
          { binding: 4, resource: { buffer: anchorIdxBuf } },
          { binding: 5, resource: { buffer: anchorWBuf } },
          { binding: 6, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const boundSpecialBG = device.createBindGroup({
        layout: pipes.freeSelvedge.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: posInitBuf } },
          { binding: 2, resource: { buffer: freeSelvBuf } },
          { binding: 3, resource: { buffer: circRingIdxBuf } },
          { binding: 4, resource: { buffer: circRingParamsBuf } },
          { binding: 5, resource: { buffer: crownGatherIdxBuf } },
          { binding: 6, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const plainBG = device.createBindGroup({
        layout: pipes.plainAccum.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: plainPtCellBuf } },
          { binding: 2, resource: { buffer: plainCountsBuf } },
          { binding: 3, resource: { buffer: samePairsBuf } },
          { binding: 4, resource: { buffer: plainZSumBuf } },
          { binding: 5, resource: { buffer: plainZGradBuf } },
          { binding: 6, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const rollBG = device.createBindGroup({
        layout: pipes.rollAccumLeft.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: rollLeftBuf } },
          { binding: 2, resource: { buffer: rollRightBuf } },
          { binding: 3, resource: { buffer: rollCountsBuf } },
          { binding: 4, resource: { buffer: rollSumsBuf } },
          { binding: 5, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const borGlobalBG = device.createBindGroup({
        layout: pipes.globalAccum.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: borFirstBuf } },
          { binding: 2, resource: { buffer: borLastBuf } },
          { binding: 3, resource: { buffer: borCountsBuf } },
          { binding: 4, resource: { buffer: borSumsBuf } },
          { binding: 5, resource: { buffer: globalXZBuf } },
          { binding: 6, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const boLevelBG = device.createBindGroup({
        layout: pipes.boLevelAccum.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: posInitBuf } },
          { binding: 2, resource: { buffer: boLevelIdxBuf } },
          { binding: 3, resource: { buffer: globalXZBuf } },
          { binding: 4, resource: { buffer: gradAtomicBuf } },
        ],
      });
      const adamBG = device.createBindGroup({
        layout: pipes.adam.getBindGroupLayout(1),
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: gradAtomicBuf } },
          { binding: 2, resource: { buffer: adamMBuf } },
          { binding: 3, resource: { buffer: adamVBuf } },
        ],
      });

      // Dynamic chunked contact pair buffers:
      // Keeps every storage binding strictly <= min(device maxStorageBufferBindingSize, 64 MB)
      // and uses 2D workgroup dispatch so even 30M+ pairs on 96x56 full-size hats never exceed
      // WebGPU limits (maxStorageBufferBindingSize = 128 MB, maxComputeWorkgroupsPerDimension = 65535).
      const maxBindingBytes = Math.min(
        device.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
        device.limits?.maxBufferSize ?? 256 * 1024 * 1024,
      );
      const maxWorkgroupsPerDim = Math.min(
        65535,
        Math.max(1024, device.limits?.maxComputeWorkgroupsPerDimension ?? 65535),
      );
      const maxPairsPerChunk = Math.max(
        65536,
        Math.floor(Math.min(maxBindingBytes, 64 * 1024 * 1024) / 4),
      );

      interface ContactChunk {
        pairI: GPUBufferLike;
        pairJ: GPUBufferLike;
        bg: GPUBindGroupLike;
        cap: number;
        len: number;
      }

      const makeContactChunk = (cap: number): ContactChunk => {
        const pairI = createStorageBuffer(device, null, Math.max(4, cap) * 4);
        const pairJ = createStorageBuffer(device, null, Math.max(4, cap) * 4);
        const bg = device.createBindGroup({
          layout: pipes.contact.getBindGroupLayout(1),
          entries: [
            { binding: 0, resource: { buffer: posBuf } },
            { binding: 1, resource: { buffer: restLensBuf } },
            { binding: 2, resource: { buffer: segRadiiBuf } },
            { binding: 3, resource: { buffer: pairI } },
            { binding: 4, resource: { buffer: pairJ } },
            { binding: 5, resource: { buffer: gradAtomicBuf } },
          ],
        });
        return { pairI, pairJ, bg, cap, len: 0 };
      };

      const destroyContactChunk = (chunk: ContactChunk): void => {
        try {
          chunk.pairI.destroy();
        } catch {
          // ignore
        }
        try {
          chunk.pairJ.destroy();
        } catch {
          // ignore
        }
      };

      const contactChunks: ContactChunk[] = [
        makeContactChunk(Math.min(maxPairsPerChunk, Math.max(1024, m * 24))),
      ];

      const hostPos = new Float32Array(problem.posInit);
      const grid = new SpatialHashGrid(m);
      const ws = new EnergyWorkspace(problem);
      const energy: EnergyBreakdown = { total: 0, stretch: 0, bend: 0, contact: 0, bound: 0 };

      const clearMaxCount = Math.max(
        n * 3,
        problem.numPlainCells,
        problem.numRollCells * 4,
        numGrp * 2,
        3,
      );

      const beta1 = 0.8;
      const beta2 = 0.95;
      let beta1Pow = 1.0;
      let beta2Pow = 1.0;

      let initialEnergy = 0.0;
      let finalEnergy = 0.0;
      let completedSteps = 0;
      let cancelled = false;
      const t0 = performance.now();

      // For ultra-large meshes (>80k verts), submit at most 2 steps per GPU queue.submit() to
      // prevent mobile GPU TDR watchdog timeouts and keep progress/cancellation responsive,
      // while still rebuilding the spatial hash strictly every `batchMax` steps.
      const submitMax = n > 80_000 ? Math.min(2, batchMax) : batchMax;
      let lastPairs: NeighborPairBuffer = { pairI: new Int32Array(0), pairJ: new Int32Array(0), count: 0 };
      let activeChunkCount = 0;

      try {
      for (let stepStart = 0; stepStart < iterations; stepStart += submitMax) {
        if (options.signal?.aborted) {
          cancelled = true;
          break;
        }

        const stepsToNextRebuild = batchMax - (stepStart % batchMax);
        const batchLen = Math.min(submitMax, stepsToNextRebuild, iterations - stepStart);

        // 1. Rebuild O(M) spatial hash on CPU at neighborUpdateInterval boundaries and upload pair chunks
        if (stepStart % batchMax === 0) {
          lastPairs = grid.buildPairs(
            hostPos,
            problem.segArcMid,
            problem.neighborMargin,
            problem.exclusionArcLen,
          );
          const pairCountCur = lastPairs.count;
          if (pairCountCur === 0) {
            activeChunkCount = 0;
          } else if (pairCountCur <= maxPairsPerChunk) {
            // Fast single-chunk path (all normal swatches & 48x30 beanie)
            activeChunkCount = 1;
            while (contactChunks.length > 1) {
              destroyContactChunk(contactChunks.pop()!);
            }
            if (pairCountCur > contactChunks[0].cap) {
              const nextCap = Math.min(maxPairsPerChunk, Math.max(pairCountCur, contactChunks[0].cap * 2));
              destroyContactChunk(contactChunks[0]);
              contactChunks[0] = makeContactChunk(nextCap);
            }
            contactChunks[0].len = pairCountCur;
            device.queue.writeBuffer(contactChunks[0].pairI, 0, lastPairs.pairI.subarray(0, pairCountCur));
            device.queue.writeBuffer(contactChunks[0].pairJ, 0, lastPairs.pairJ.subarray(0, pairCountCur));
          } else {
            // Multi-chunk path (e.g. 96x56 full-size hat with 23M-33M pairs):
            // Full chunks have exact cap === maxPairsPerChunk; final tail chunk has exact size === len
            // so WGSL `arrayLength(&pairI)` matches every chunk length with zero over-read.
            const numChunks = Math.ceil(pairCountCur / maxPairsPerChunk);
            activeChunkCount = numChunks;
            while (contactChunks.length > numChunks) {
              destroyContactChunk(contactChunks.pop()!);
            }
            for (let c = 0; c < numChunks; c++) {
              const off = c * maxPairsPerChunk;
              const len = Math.min(maxPairsPerChunk, pairCountCur - off);
              const isTail = c === numChunks - 1;
              const desiredCap = isTail ? len : maxPairsPerChunk;
              if (c >= contactChunks.length) {
                contactChunks.push(makeContactChunk(desiredCap));
              } else if (contactChunks[c].cap !== desiredCap) {
                destroyContactChunk(contactChunks[c]);
                contactChunks[c] = makeContactChunk(desiredCap);
              }
              contactChunks[c].len = len;
              device.queue.writeBuffer(contactChunks[c].pairI, 0, lastPairs.pairI.subarray(off, off + len));
              device.queue.writeBuffer(contactChunks[c].pairJ, 0, lastPairs.pairJ.subarray(off, off + len));
            }
          }
        }
        const pairs = lastPairs;
        const pairCount = pairs.count;

        // Compute initial energy on step 0 (energy-only, no grad)
        if (stepStart === 0) {
          const s0 = computeStepSchedule(
            0,
            iterations,
            cfg.warmupFraction,
            cfg.betaStart,
            cfg.betaEnd,
            problem.lrBase,
            cfg.minLrFraction,
          );
          evaluateEnergyAndGradient(problem, hostPos, null, pairs.pairI, pairs.pairJ, pairCount, s0.beta, ws, energy);
          initialEnergy = energy.total;
        }

        // 2. Pre-fill all `batchLen` uniform slots and upload in ONE writeBuffer
        let lastBeta = cfg.betaEnd;
        for (let b = 0; b < batchLen; b++) {
          const step = stepStart + b;
          const sched = computeStepSchedule(
            step,
            iterations,
            cfg.warmupFraction,
            cfg.betaStart,
            cfg.betaEnd,
            problem.lrBase,
            cfg.minLrFraction,
          );
          lastBeta = sched.beta;
          beta1Pow *= beta1;
          beta2Pow *= beta2;
          writeStepUniform(
            uniformU32,
            uniformF32,
            b * (UNIFORM_STRIDE_BYTES / 4),
            problem,
            pairCount,
            sched.beta,
            sched.lr,
            1.0 / (1.0 - beta1Pow),
            1.0 / (1.0 - beta2Pow),
          );
        }
        device.queue.writeBuffer(uniformBuf, 0, uniformData, 0, batchLen * UNIFORM_STRIDE_BYTES);

        // 3. Encode ALL `batchLen` full physics + Adam steps into a SINGLE command buffer
        const encoder = device.createCommandEncoder();
        for (let b = 0; b < batchLen; b++) {
          const dynOff = [b * UNIFORM_STRIDE_BYTES];
          const pass = encoder.beginComputePass();

          // Clear gradient & group accumulators
          pass.setPipeline(pipes.clear);
          pass.setBindGroup(0, uniformBG, dynOff);
          pass.setBindGroup(1, clearBG);
          pass.dispatchWorkgroups(dispatchCount(clearMaxCount));

          // Stretch + Ring closures + Bend
          pass.setPipeline(pipes.stretch);
          pass.setBindGroup(0, uniformBG, dynOff);
          pass.setBindGroup(1, stretchBendBG);
          if (m > 0) pass.dispatchWorkgroups(dispatchCount(m));

          if (problem.ringClosureA.length > 0) {
            pass.setPipeline(pipes.ringClosure);
            pass.dispatchWorkgroups(dispatchCount(problem.ringClosureA.length));
          }
          if (m >= 2 && cfg.kBend > 0) {
            pass.setPipeline(pipes.bend);
            pass.dispatchWorkgroups(dispatchCount(m - 1));
          }

          // Contact repulsion (2D dispatch + chunked storage bindings for 30M+ pairs safety)
          if (activeChunkCount > 0 && cfg.kContact > 0) {
            pass.setPipeline(pipes.contact);
            pass.setBindGroup(0, uniformBG, dynOff);
            for (let c = 0; c < activeChunkCount; c++) {
              const ch = contactChunks[c];
              if (ch.len <= 0) continue;
              pass.setBindGroup(1, ch.bg);
              const [wgX, wgY] = dispatchCount2D(ch.len, maxWorkgroupsPerDim);
              pass.dispatchWorkgroups(wgX, wgY, 1);
            }
          }

          // Basic boundaries (tethers + diagonal anchors)
          if (problem.tetherA.length > 0 || problem.anchorIdx.length > 0) {
            pass.setBindGroup(0, uniformBG, dynOff);
            pass.setBindGroup(1, boundBasicBG);
            if (problem.tetherA.length > 0) {
              pass.setPipeline(pipes.tethers);
              pass.dispatchWorkgroups(dispatchCount(problem.tetherA.length));
            }
            if (problem.anchorIdx.length > 0) {
              pass.setPipeline(pipes.anchors);
              pass.dispatchWorkgroups(dispatchCount(problem.anchorIdx.length));
            }
          }

          // Special boundaries (free selvedge + circular ring + crown gather)
          if (
            problem.freeSelvedgeIdx.length > 0 ||
            problem.circRingIdx.length > 0 ||
            problem.crownGatherIdx.length > 0
          ) {
            pass.setBindGroup(0, uniformBG, dynOff);
            pass.setBindGroup(1, boundSpecialBG);
            if (problem.freeSelvedgeIdx.length > 0) {
              pass.setPipeline(pipes.freeSelvedge);
              pass.dispatchWorkgroups(dispatchCount(problem.freeSelvedgeIdx.length));
            }
            if (problem.circRingIdx.length > 0) {
              pass.setPipeline(pipes.circRing);
              pass.dispatchWorkgroups(dispatchCount(problem.circRingIdx.length));
            }
            if (problem.crownGatherIdx.length > 0) {
              pass.setPipeline(pipes.crownGather);
              pass.dispatchWorkgroups(dispatchCount(problem.crownGatherIdx.length));
            }
          }

          // Flat plain-cell blocking mat & same-stitch flatness
          if (problem.numPlainCells > 0 && problem.plainPtIdx.length > 0) {
            pass.setBindGroup(0, uniformBG, dynOff);
            pass.setBindGroup(1, plainBG);
            pass.setPipeline(pipes.plainAccum);
            pass.dispatchWorkgroups(dispatchCount(problem.plainPtIdx.length));
            if (cfg.kBlockMatZ > 0) {
              pass.setPipeline(pipes.plainMatGrad);
              pass.dispatchWorkgroups(dispatchCount(problem.numPlainCells));
            }
            if (cfg.kSameStitchZ > 0 && problem.samePairA.length > 0) {
              pass.setPipeline(pipes.plainSameGrad);
              pass.dispatchWorkgroups(dispatchCount(problem.samePairA.length));
            }
            pass.setPipeline(pipes.plainScatter);
            pass.dispatchWorkgroups(dispatchCount(problem.plainPtIdx.length));
          }

          // Flat 4-quadrant anti-roll
          if (problem.numRollCells > 0 && cfg.kStitchRollZ > 0) {
            pass.setBindGroup(0, uniformBG, dynOff);
            pass.setBindGroup(1, rollBG);
            if (problem.rollLeftPt.length > 0) {
              pass.setPipeline(pipes.rollAccumLeft);
              pass.dispatchWorkgroups(dispatchCount(problem.rollLeftPt.length));
            }
            if (problem.rollRightPt.length > 0) {
              pass.setPipeline(pipes.rollAccumRight);
              pass.dispatchWorkgroups(dispatchCount(problem.rollRightPt.length));
            }
            if (problem.rollLeftPt.length > 0) {
              pass.setPipeline(pipes.rollScatterLeft);
              pass.dispatchWorkgroups(dispatchCount(problem.rollLeftPt.length));
            }
            if (problem.rollRightPt.length > 0) {
              pass.setPipeline(pipes.rollScatterRight);
              pass.dispatchWorkgroups(dispatchCount(problem.rollRightPt.length));
            }
          }

          // Global centering & circular BOR seam leveling / flat rectangular blocking column X alignment
          if (
            problem.globalCenterWeightX > 0 ||
            problem.globalCenterWeightZ > 0 ||
            numGrp > 0
          ) {
            pass.setBindGroup(0, uniformBG, dynOff);
            pass.setBindGroup(1, borGlobalBG);
            if (problem.globalCenterWeightX > 0 || problem.globalCenterWeightZ > 0) {
              pass.setPipeline(pipes.globalAccum);
              pass.dispatchWorkgroups(dispatchCount(n));
              pass.setPipeline(pipes.globalScatter);
              pass.dispatchWorkgroups(dispatchCount(n));
            }
            if (numGrp > 0 && (useEdgeCol || cfg.kBorLevel > 0)) {
              if (grpFirstPt.length > 0) {
                pass.setPipeline(pipes.borAccumFirst);
                pass.dispatchWorkgroups(dispatchCount(grpFirstPt.length));
              }
              if (grpLastPt.length > 0) {
                pass.setPipeline(pipes.borAccumLast);
                pass.dispatchWorkgroups(dispatchCount(grpLastPt.length));
              }
              if (grpFirstPt.length > 0) {
                pass.setPipeline(pipes.borScatterFirst);
                pass.dispatchWorkgroups(dispatchCount(grpFirstPt.length));
              }
              if (grpLastPt.length > 0) {
                pass.setPipeline(pipes.borScatterLast);
                pass.dispatchWorkgroups(dispatchCount(grpLastPt.length));
              }
            }
          }

          // Translation-invariant bind-off Y-leveling (flat & circular)
          if (problem.bindOffLevelYIdx.length > 0 && cfg.kBoLevelY > 0) {
            pass.setBindGroup(0, uniformBG, dynOff);
            pass.setBindGroup(1, boLevelBG);
            pass.setPipeline(pipes.boLevelAccum);
            pass.dispatchWorkgroups(dispatchCount(problem.bindOffLevelYIdx.length));
            pass.setPipeline(pipes.boLevelScatter);
            pass.dispatchWorkgroups(dispatchCount(problem.bindOffLevelYIdx.length));
          }

          // Adam step + displacement cap
          pass.setPipeline(pipes.adam);
          pass.setBindGroup(0, uniformBG, dynOff);
          pass.setBindGroup(1, adamBG);
          pass.dispatchWorkgroups(dispatchCount(n));

          pass.end();
        }

        // Single copy to readback at end of the 10-step batch
        encoder.copyBufferToBuffer(posBuf, 0, readbackBuf, 0, posBytes);
        device.queue.submit([encoder.finish()]);

        await readbackBuf.mapAsync(GPU_MAP_MODE.READ, 0, posBytes);
        hostPos.set(new Float32Array(readbackBuf.getMappedRange(0, posBytes)));
        readbackBuf.unmap();

        completedSteps = stepStart + batchLen;

        // Evaluate scalar energy for telemetry & emit live animation snapshot
        evaluateEnergyAndGradient(
          problem,
          hostPos,
          null,
          pairs.pairI,
          pairs.pairJ,
          pairCount,
          lastBeta,
          ws,
          energy,
        );
        finalEnergy = energy.total;

        if (onProgress) {
          const elapsedMs = performance.now() - t0;
          onProgress({
            step: completedSteps,
            totalSteps: iterations,
            progress: completedSteps / iterations,
            beta: lastBeta,
            pairCount,
            totalEnergy: energy.total,
            stretchEnergy: energy.stretch,
            bendEnergy: energy.bend,
            contactEnergy: energy.contact,
            boundEnergy: energy.bound,
            elapsedMs,
            msPerStep: elapsedMs / completedSteps,
            estimatedYarnLengthM: computeVisibleYarnLengthM(hostPos, problem.isDummy),
            backend: "webgpu",
            snapshotPositions: new Float32Array(hostPos),
          });
        }
      }

      return {
        backend: "webgpu",
        positions: hostPos,
        iterations: completedSteps,
        elapsedMs: performance.now() - t0,
        initialEnergy,
        finalEnergy,
        estimatedYarnLengthM: computeVisibleYarnLengthM(hostPos, problem.isDummy),
        cancelled,
      };
      } finally {
        for (const ch of contactChunks) {
          destroyContactChunk(ch);
        }
      }
    } finally {
      for (const b of createdBuffers) {
        try {
          b.destroy();
        } catch {
          // ignore cleanup errors after device loss
        }
      }
    }
  }

  dispose(): void {
    this.fallback.dispose();
    if (this.device) {
      try {
        this.device.destroy();
      } catch {
        // ignore
      }
      this.device = null;
      this.pipelines = null;
    }
  }
}
