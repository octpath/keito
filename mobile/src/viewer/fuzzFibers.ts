/**
 * Layer 2 of the 2-layer brushed mohair system:
 * Delicate instanced stray fibers aligned along the yarn's helical ply tangent direction
 * (gentle 6°-18° lift off the yarn surface — NEVER perpendicular spiky needles!),
 * tapering smoothly to zero width & alpha at the tip and inheriting exact local arc-length colors.
 */

import * as THREE from "three";
import { evaluateYarnVertexLinearRgb } from "../core/models/color.ts";
import type { SolverQualityPreset } from "../core/solver/types.ts";
import type { YarnConfig } from "../core/models/yarn.ts";
import { computeVisibleArcLengthsMm, type ResampledCenterline } from "../core/topology/resample.ts";
import { extractVisibleRuns } from "./yarnMeshBuilder.ts";

export const FUZZ_MAX_INSTANCES: Record<SolverQualityPreset, number> = {
  fast: 1200,
  standard: 2400,
  high: 4000,
};

export interface SampledFuzzInstances {
  readonly count: number;
  readonly sourceVertexIndices: Int32Array;
  readonly origins: Float32Array; // 3 * count (in centered scene coordinates)
  readonly tangents: Float32Array; // 3 * count (unit launch direction along yarn helix + shallow lift)
  readonly curls: Float32Array; // 3 * count (gentle quadratic arch displacement vector)
  readonly lengths: Float32Array; // count (mm)
  readonly widths: Float32Array; // count (mm, root fiber width)
  readonly colors: Float32Array; // 3 * count (linear RGB inherited from arc length)
  /** Average |dot(launchDir, centerlineTangent)| across all fibers (diagnostic for tangent alignment). */
  readonly meanTangentAlignment: number;
}

export interface BuiltFuzzFibers {
  readonly mesh: THREE.Mesh;
  readonly instanceCount: number;
  updateFromPositions(
    newPoints: Float32Array | Float64Array,
    anchorCenter: THREE.Vector3,
    yarn: YarnConfig,
  ): void;
  updateYarnColor(
    yarn: YarnConfig,
    currentPoints?: Float32Array | Float64Array,
  ): void;
  dispose(): void;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Check whether Layer 2 tangent stray fibers should be generated.
 */
export function isFuzzFibersActive(yarn: YarnConfig): boolean {
  const fuzz = yarn.surface.fuzz;
  return fuzz.density >= 0.04 && fuzz.length_mm >= 0.15;
}

/**
 * Deterministic LCG PRNG so fiber placement is 100% reproducible across runs & tests.
 */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296.0;
  };
}

/**
 * Compute desired fiber instance count capped by mobile GPU quality budget.
 */
export function computeFuzzInstanceBudget(
  visibleArcLengthMm: number,
  yarn: YarnConfig,
  quality: SolverQualityPreset = "standard",
): number {
  if (!isFuzzFibersActive(yarn)) return 0;
  const maxCap = FUZZ_MAX_INSTANCES[quality];
  const d = clamp(yarn.surface.fuzz.density, 0.0, 1.0);
  // Scale naturally with strand length & density, clamped cleanly to mobile budget
  const desired = Math.round((visibleArcLengthMm / 3.8) * (0.20 + 2.4 * d));
  return clamp(desired, 48, maxCap);
}

/**
 * Pure, DOM/WebGL-free deterministic tangent-aligned stray fiber sampler.
 * Directly unit-testable for instance caps, tangent alignment, and arc-length color inheritance.
 */
export function sampleFuzzFiberInstances(
  resampled: ResampledCenterline,
  positions: Float32Array | Float64Array,
  yarn: YarnConfig,
  anchorCenter: { x: number; y: number; z: number },
  quality: SolverQualityPreset = "standard",
): SampledFuzzInstances {
  if (!isFuzzFibersActive(yarn)) {
    return {
      count: 0,
      sourceVertexIndices: new Int32Array(0),
      origins: new Float32Array(0),
      tangents: new Float32Array(0),
      curls: new Float32Array(0),
      lengths: new Float32Array(0),
      widths: new Float32Array(0),
      colors: new Float32Array(0),
      meanTangentAlignment: 1.0,
    };
  }

  const runs = extractVisibleRuns(resampled.isDummy);
  const pts64 = positions instanceof Float64Array ? positions : Float64Array.from(positions);
  const visArc =
    positions === resampled.points
      ? resampled.visibleArcLengths
      : computeVisibleArcLengthsMm(pts64, resampled.isDummy);
  const totalVisMm = visArc.length > 0 ? visArc[visArc.length - 1] : 0;

  const budget = computeFuzzInstanceBudget(totalVisMm, yarn, quality);
  if (budget <= 0 || runs.length === 0) {
    return {
      count: 0,
      sourceVertexIndices: new Int32Array(0),
      origins: new Float32Array(0),
      tangents: new Float32Array(0),
      curls: new Float32Array(0),
      lengths: new Float32Array(0),
      widths: new Float32Array(0),
      colors: new Float32Array(0),
      meanTangentAlignment: 1.0,
    };
  }

  // Collect all interior visible centerline indices so tangent estimation is always valid
  const candidates: number[] = [];
  for (const [rStart, rEnd] of runs) {
    for (let i = rStart + 1; i < rEnd; i++) {
      candidates.push(i);
    }
  }
  if (candidates.length === 0) {
    return {
      count: 0,
      sourceVertexIndices: new Int32Array(0),
      origins: new Float32Array(0),
      tangents: new Float32Array(0),
      curls: new Float32Array(0),
      lengths: new Float32Array(0),
      widths: new Float32Array(0),
      colors: new Float32Array(0),
      meanTangentAlignment: 1.0,
    };
  }

  const twistPitch = Math.max(2.0, yarn.surface.twist.pitch_mm);
  const twistSign = yarn.surface.twist.direction === "Z" ? 1.0 : -1.0;
  const centerlineColors = evaluateYarnVertexLinearRgb(visArc, yarn.color, twistPitch);

  const count = Math.min(budget, candidates.length * 2);
  const sourceVertexIndices = new Int32Array(count);
  const origins = new Float32Array(count * 3);
  const tangents = new Float32Array(count * 3);
  const curls = new Float32Array(count * 3);
  const lengths = new Float32Array(count);
  const widths = new Float32Array(count);
  const colors = new Float32Array(count * 3);

  const rng = makeRng(0x517cc1b7 ^ count ^ Math.round(yarn.surface.fuzz.length_mm * 100));
  const fuzzLen = clamp(yarn.surface.fuzz.length_mm, 0.2, 5.5);
  const fuzzDens = clamp(yarn.surface.fuzz.density, 0.04, 1.0);
  const isCircular = resampled.knittingMode === "circular";

  let alignSum = 0;

  for (let k = 0; k < count; k++) {
    // Stratified uniform spread along the entire visible yarn + slight jitter
    const uStrat = (k + rng()) / count;
    const candIdx = Math.min(candidates.length - 1, Math.floor(uStrat * candidates.length));
    const vIdx = candidates[candIdx];
    sourceVertexIndices[k] = vIdx;

    const p3 = vIdx * 3;
    const px = positions[p3];
    const py = positions[p3 + 1];
    const pz = positions[p3 + 2];

    // Centerline tangent T
    let tx = positions[(vIdx + 1) * 3] - positions[(vIdx - 1) * 3];
    let ty = positions[(vIdx + 1) * 3 + 1] - positions[(vIdx - 1) * 3 + 1];
    let tz = positions[(vIdx + 1) * 3 + 2] - positions[(vIdx - 1) * 3 + 2];
    const tLen = Math.hypot(tx, ty, tz) || 1.0;
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;

    // Local orthonormal frame (N, B) perpendicular to T
    const rx = Math.abs(tz) < 0.9 ? 0.0 : 1.0;
    const ry = 0.0;
    const rz = Math.abs(tz) < 0.9 ? 1.0 : 0.0;
    const dRT = rx * tx + ry * ty + rz * tz;
    let nx = rx - dRT * tx;
    let ny = ry - dRT * ty;
    let nz = rz - dRT * tz;
    const nLen = Math.hypot(nx, ny, nz) || 1.0;
    nx /= nLen;
    ny /= nLen;
    nz /= nLen;
    const bx = ty * nz - tz * ny;
    const by = tz * nx - tx * nz;
    const bz = tx * ny - ty * nx;

    // Pick azimuthal spawn angle around yarn cross-section; bias softly toward outer exposed face
    let angle = rng() * 2.0 * Math.PI;
    let rnx = Math.cos(angle) * nx + Math.sin(angle) * bx;
    let rny = Math.cos(angle) * ny + Math.sin(angle) * by;
    let rnz = Math.cos(angle) * nz + Math.sin(angle) * bz;

    // Gently bias fibers outward on exposed surfaces (avoid clumping inside flat rib valleys)
    if (!isCircular && rnz < -0.35 && rng() < 0.65) {
      angle += Math.PI;
      rnx = -rnx;
      rny = -rny;
      rnz = -rnz;
    } else if (isCircular) {
      const outDot = rnx * px + rnz * pz;
      if (outDot < 0 && rng() < 0.70) {
        angle += Math.PI;
        rnx = -rnx;
        rny = -rny;
        rnz = -rnz;
      }
    }

    // Circumferential tangent around tube: C = T x R_n
    const cxDir = ty * rnz - tz * rny;
    const cyDir = tz * rnx - tx * rnz;
    const czDir = tx * rny - ty * rnx;

    const rad = resampled.radiiMm[vIdx];
    origins[k * 3] = px + 0.92 * rad * rnx - anchorCenter.x;
    origins[k * 3 + 1] = py + 0.92 * rad * rny - anchorCenter.y;
    origins[k * 3 + 2] = pz + 0.92 * rad * rnz - anchorCenter.z;

    // Helical ply tangent direction (either forward or backward along strand)
    const strandSign = rng() < 0.5 ? 1.0 : -1.0;
    const helixSlope = clamp((2.0 * Math.PI * rad) / twistPitch, 0.12, 0.55) * 0.45;
    // Shallow grazing lift angle: 6° to 18° (sin in [0.10, 0.31]) — laid along yarn, NEVER spiky!
    const liftSin = 0.11 + 0.19 * rng();

    let lx = strandSign * tx + twistSign * strandSign * helixSlope * cxDir + liftSin * rnx;
    let ly = strandSign * ty + twistSign * strandSign * helixSlope * cyDir + liftSin * rny;
    let lz = strandSign * tz + twistSign * strandSign * helixSlope * czDir + liftSin * rnz;
    const lLen = Math.hypot(lx, ly, lz) || 1.0;
    lx /= lLen;
    ly /= lLen;
    lz /= lLen;

    tangents[k * 3] = lx;
    tangents[k * 3 + 1] = ly;
    tangents[k * 3 + 2] = lz;

    alignSum += Math.abs(lx * tx + ly * ty + lz * tz);

    // Gentle wispy quadratic arch drifting softly outward and sideways along the fiber
    const archOut = (0.16 + 0.24 * rng()) * fuzzLen;
    const archSide = (rng() - 0.5) * 0.26 * fuzzLen;
    curls[k * 3] = archOut * rnx + archSide * cxDir;
    curls[k * 3 + 1] = archOut * rny + archSide * cyDir;
    curls[k * 3 + 2] = archOut * rnz + archSide * czDir;

    // Natural fiber length variation around fuzz.length_mm
    lengths[k] = fuzzLen * (0.58 + 0.72 * rng());
    // Ultra-fine gossamer fiber width (delicate wool hairs, never spiky ribbons)
    widths[k] = clamp(0.016 + 0.014 * fuzzDens + 0.008 * rng(), 0.014, 0.042);

    // Inherit exact arc-length linear RGB color with minimal neutral lift so fibers blend naturally
    const liftTone = 0.04 + 0.06 * fuzzDens;
    colors[k * 3] = centerlineColors[p3] * (1.0 - liftTone) + liftTone * 0.78;
    colors[k * 3 + 1] = centerlineColors[p3 + 1] * (1.0 - liftTone) + liftTone * 0.76;
    colors[k * 3 + 2] = centerlineColors[p3 + 2] * (1.0 - liftTone) + liftTone * 0.73;
  }

  return {
    count,
    sourceVertexIndices,
    origins,
    tangents,
    curls,
    lengths,
    widths,
    colors,
    meanTangentAlignment: alignSum / Math.max(1, count),
  };
}

const FUZZ_VERT = /* glsl */ `
attribute vec3 aOrigin;
attribute vec3 aTangent;
attribute vec3 aCurl;
attribute float aLength;
attribute float aWidth;
attribute vec3 aFiberColor;

varying float vT;
varying vec3 vColor;
varying vec3 vViewTangent;

void main() {
  // Template geometry: position.y in [0, 1] along fiber, position.x in [-0.5, +0.5] across ribbon width
  float t = position.y;
  float side = position.x;
  vT = t;
  vColor = aFiberColor;

  // Quadratic wispy curve: P(t) = origin + t * length * tangent + t^2 * curl
  vec3 centerObj = aOrigin + (t * aLength) * aTangent + (t * t) * aCurl;
  vec3 derivObj = aLength * aTangent + (2.0 * t) * aCurl;

  vec4 mvCenter = modelViewMatrix * vec4(centerObj, 1.0);
  vec3 mvTang = normalize((modelViewMatrix * vec4(derivObj, 0.0)).xyz + vec3(1e-5, 0.0, 0.0));
  vViewTangent = mvTang;

  // Billboard ribbon width perpendicular to both view ray and fiber tangent
  vec3 viewDir = normalize(-mvCenter.xyz);
  vec3 right = normalize(cross(viewDir, mvTang) + vec3(0.0, 1e-5, 0.0));

  // Taper smoothly from root width to ultra-fine tip (0.12x)
  float taper = mix(1.0, 0.12, pow(t, 0.8));
  mvCenter.xyz += right * (side * aWidth * taper);

  gl_Position = projectionMatrix * mvCenter;
}
`;

const FUZZ_FRAG = /* glsl */ `
uniform float uOpacity;
varying float vT;
varying vec3 vColor;
varying vec3 vViewTangent;

void main() {
  // Soft fade-in at root (avoid hard dot on yarn surface) and gossamer fade-out to tip
  float rootFade = smoothstep(0.0, 0.14, vT);
  float tipFade = pow(max(0.0, 1.0 - vT), 1.45);
  float alpha = uOpacity * rootFade * tipFade;
  if (alpha < 0.01) discard;

  // Soft matte cylindrical wool fiber shading (never white-hot spikes)
  vec3 lightDir = normalize(vec3(0.45, 0.55, 0.70));
  float tDotL = dot(normalize(vViewTangent), lightDir);
  float sinTL = sqrt(max(0.0, 1.0 - tDotL * tDotL));
  float lit = 0.64 + 0.28 * sinTL;
  vec3 mapped = (vColor * lit) / (1.0 + 0.14 * vColor * lit);

  vec3 col = pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / 2.2));
  gl_FragColor = vec4(col, alpha);
}
`;

function createRibbonTemplateGeometry(segments = 4): THREE.InstancedBufferGeometry {
  const geo = new THREE.InstancedBufferGeometry();
  const verts = new Float32Array((segments + 1) * 2 * 3);
  const indices: number[] = [];

  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const base = i * 2;
    verts[base * 3] = -0.5;
    verts[base * 3 + 1] = t;
    verts[base * 3 + 2] = 0;
    verts[(base + 1) * 3] = 0.5;
    verts[(base + 1) * 3 + 1] = t;
    verts[(base + 1) * 3 + 2] = 0;
    if (i < segments) {
      const a = base;
      const b = base + 1;
      const c = base + 2;
      const d = base + 3;
      indices.push(a, b, c, b, d, c);
    }
  }

  geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  geo.setIndex(indices);
  return geo;
}

/**
 * Build a single draw-call instanced tangent fuzz mesh.
 * Returns `null` when fuzz is disabled (zero draw calls, zero memory).
 */
export function buildFuzzFibersMesh(
  resampled: ResampledCenterline,
  positions: Float32Array | Float64Array,
  yarn: YarnConfig,
  anchorCenter: THREE.Vector3,
  quality: SolverQualityPreset = "standard",
): BuiltFuzzFibers | null {
  const sampled = sampleFuzzFiberInstances(resampled, positions, yarn, anchorCenter, quality);
  if (sampled.count === 0) return null;

  const geo = createRibbonTemplateGeometry(4);
  geo.instanceCount = sampled.count;

  const originAttr = new THREE.InstancedBufferAttribute(sampled.origins, 3);
  const tangAttr = new THREE.InstancedBufferAttribute(sampled.tangents, 3);
  const curlAttr = new THREE.InstancedBufferAttribute(sampled.curls, 3);
  const lenAttr = new THREE.InstancedBufferAttribute(sampled.lengths, 1);
  const widthAttr = new THREE.InstancedBufferAttribute(sampled.widths, 1);
  const colAttr = new THREE.InstancedBufferAttribute(sampled.colors, 3);

  geo.setAttribute("aOrigin", originAttr);
  geo.setAttribute("aTangent", tangAttr);
  geo.setAttribute("aCurl", curlAttr);
  geo.setAttribute("aLength", lenAttr);
  geo.setAttribute("aWidth", widthAttr);
  geo.setAttribute("aFiberColor", colAttr);

  const dNorm = clamp((yarn.surface.fuzz.density - 0.04) / 0.96, 0.0, 1.0);
  const mat = new THREE.ShaderMaterial({
    vertexShader: FUZZ_VERT,
    fragmentShader: FUZZ_FRAG,
    uniforms: {
      uOpacity: { value: clamp(0.07 + 0.15 * dNorm, 0.06, 0.24) },
    },
    side: THREE.DoubleSide,
    transparent: true,
    depthWrite: false,
    depthTest: true,
  });

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = "KEITO_FuzzFibers";
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;

  return {
    mesh,
    instanceCount: sampled.count,
    updateFromPositions(newPoints, nextAnchorCenter, curYarn) {
      const next = sampleFuzzFiberInstances(resampled, newPoints, curYarn, nextAnchorCenter, quality);
      if (next.count !== sampled.count) return;
      (originAttr.array as Float32Array).set(next.origins);
      (tangAttr.array as Float32Array).set(next.tangents);
      (curlAttr.array as Float32Array).set(next.curls);
      (lenAttr.array as Float32Array).set(next.lengths);
      (widthAttr.array as Float32Array).set(next.widths);
      (colAttr.array as Float32Array).set(next.colors);
      originAttr.needsUpdate = true;
      tangAttr.needsUpdate = true;
      curlAttr.needsUpdate = true;
      lenAttr.needsUpdate = true;
      widthAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
    },
    updateYarnColor(nextYarn, currentPoints) {
      const pts = currentPoints ?? positions;
      const pts64 = pts instanceof Float64Array ? pts : Float64Array.from(pts);
      const visArc =
        pts === resampled.points
          ? resampled.visibleArcLengths
          : computeVisibleArcLengthsMm(pts64, resampled.isDummy);
      const twistPitch = Math.max(2.0, nextYarn.surface.twist.pitch_mm);
      const cCols = evaluateYarnVertexLinearRgb(visArc, nextYarn.color, twistPitch);
      const nextD = clamp((nextYarn.surface.fuzz.density - 0.04) / 0.96, 0.0, 1.0);
      const liftTone = 0.04 + 0.06 * clamp(nextYarn.surface.fuzz.density, 0.04, 1.0);
      const dst = colAttr.array as Float32Array;
      for (let k = 0; k < sampled.count; k++) {
        const p3 = sampled.sourceVertexIndices[k] * 3;
        dst[k * 3] = cCols[p3] * (1.0 - liftTone) + liftTone * 0.78;
        dst[k * 3 + 1] = cCols[p3 + 1] * (1.0 - liftTone) + liftTone * 0.76;
        dst[k * 3 + 2] = cCols[p3 + 2] * (1.0 - liftTone) + liftTone * 0.73;
      }
      colAttr.needsUpdate = true;
      mat.uniforms.uOpacity.value = clamp(0.07 + 0.15 * nextD, 0.06, 0.24);
    },
    dispose() {
      geo.dispose();
      mat.dispose();
    },
  };
}
