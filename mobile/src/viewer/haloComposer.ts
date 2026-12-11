/**
 * Layer 1 of the 2-layer brushed mohair system:
 * Offscreen half-resolution inflated yarn silhouette + 2-pass separable Gaussian blur
 * composited BEHIND the crisp procedural-twist yarn body.
 *
 * - Automatically bypassed with zero GPU overhead when `fuzz.density < 0.04 || fuzz.length_mm < 0.15`.
 * - Uses premultiplied alpha throughout silhouette -> blur -> composite to prevent dark edge halos.
 * - Shares `yarnMesh.geometry` directly so 60fps in-place relaxation updates track automatically.
 */

import * as THREE from "three";
import type { YarnConfig } from "../core/models/yarn.ts";

export interface HaloParams {
  readonly active: boolean;
  readonly inflateMm: number;
  readonly opacity: number;
  readonly blurRadiusPx: number;
  readonly colorLift: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Pure, WebGL-free halo activation & parameter calculation from `YarnConfig`.
 */
export function isHaloActive(yarn: YarnConfig): boolean {
  const fuzz = yarn.surface.fuzz;
  return fuzz.density >= 0.04 && fuzz.length_mm >= 0.15;
}

export function computeHaloParams(yarn: YarnConfig): HaloParams {
  const fuzz = yarn.surface.fuzz;
  if (!isHaloActive(yarn)) {
    return {
      active: false,
      inflateMm: 0,
      opacity: 0,
      blurRadiusPx: 0,
      colorLift: 0,
    };
  }

  const dNorm = clamp((fuzz.density - 0.04) / 0.96, 0.0, 1.0);
  const lenFactor = clamp(fuzz.length_mm / 3.5, 0.12, 1.5);

  // Subtle wool air layer on standard wool; soft diffused mohair haze on brushed alpaca (zero neon white glow)
  const inflateMm = clamp(fuzz.length_mm * (0.20 + 0.24 * dNorm), 0.10, 1.55);
  const opacity = clamp(0.08 + 0.30 * Math.pow(dNorm, 0.85) * Math.min(1.10, 0.55 + 0.50 * lenFactor), 0.06, 0.40);
  const blurRadiusPx = clamp(2.2 + 5.0 * Math.pow(dNorm, 0.7) * Math.min(1.35, lenFactor), 2.0, 8.8);
  // Subtle lift toward neutral wool tone (keeps oatmeal/brown/navy halo faithful to yarn hue)
  const colorLift = 0.06 + 0.08 * dNorm;

  return {
    active: true,
    inflateMm,
    opacity,
    blurRadiusPx,
    colorLift,
  };
}

const HALO_SILHOUETTE_VERT = /* glsl */ `
attribute vec3 color;
uniform float uInflateMm;
varying vec3 vHaloColor;
varying vec3 vViewNormal;
varying vec3 vViewPos;

void main() {
  vHaloColor = color;
  vec3 inflated = position + normal * uInflateMm;
  vec4 mvPos = modelViewMatrix * vec4(inflated, 1.0);
  vViewPos = -mvPos.xyz;
  vViewNormal = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mvPos;
}
`;

const HALO_SILHOUETTE_FRAG = /* glsl */ `
uniform float uColorLift;
uniform float uBaseAlpha;
varying vec3 vHaloColor;
varying vec3 vViewNormal;
varying vec3 vViewPos;

void main() {
  vec3 n = normalize(vViewNormal);
  vec3 v = normalize(vViewPos);
  float ndotv = abs(dot(n, v));
  // Soft silhouette falloff: natural wool haze at outer perimeter & stitch gaps
  float softEdge = smoothstep(0.05, 0.72, ndotv);
  float alpha = clamp(uBaseAlpha * (0.35 + 0.65 * softEdge), 0.0, 1.0);
  // Keep linear RGB faithful to the yarn's true wool color with minimal neutral softening
  vec3 lifted = mix(vHaloColor, vec3(0.76, 0.74, 0.72), uColorLift);
  // Output premultiplied alpha so Gaussian blur never bleeds dark background edges
  gl_FragColor = vec4(lifted * alpha, alpha);
}
`;

const FULLSCREEN_QUAD_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const BLUR_FRAG = /* glsl */ `
uniform sampler2D tInput;
uniform vec2 uDirection; // (1/w, 0) or (0, 1/h) scaled by blur radius
varying vec2 vUv;

void main() {
  // 9-tap separable Gaussian kernel (sigma ~2.4)
  vec4 sum = texture2D(tInput, vUv) * 0.22702703;
  vec2 d1 = uDirection * 1.0;
  vec2 d2 = uDirection * 2.0;
  vec2 d3 = uDirection * 3.0;
  vec2 d4 = uDirection * 4.0;
  sum += (texture2D(tInput, vUv + d1) + texture2D(tInput, vUv - d1)) * 0.19459459;
  sum += (texture2D(tInput, vUv + d2) + texture2D(tInput, vUv - d2)) * 0.12162162;
  sum += (texture2D(tInput, vUv + d3) + texture2D(tInput, vUv - d3)) * 0.05405405;
  sum += (texture2D(tInput, vUv + d4) + texture2D(tInput, vUv - d4)) * 0.01621622;
  gl_FragColor = sum;
}
`;

const COMPOSITE_FRAG = /* glsl */ `
uniform sampler2D tHalo;
uniform float uOpacity;
uniform float uLinearOutput;
varying vec2 vUv;

void main() {
  vec4 raw = texture2D(tHalo, vUv);
  float a = clamp(raw.a * uOpacity, 0.0, 0.62);
  if (a < 0.002) discard;
  // Properly un-premultiply linear RGB BEFORE sRGB gamma encoding, then re-premultiply!
  // (Applying gamma directly to premultiplied RGB boosted low-alpha fringes into a white glow.)
  vec3 linRgb = clamp(raw.rgb / max(raw.a, 1e-4), 0.0, 1.0);
  if (uLinearOutput > 0.5) {
    gl_FragColor = vec4(linRgb * a, a);
  } else {
    // Match NeutralToneMapping response softly so halo blends seamlessly into studio grey
    vec3 mapped = linRgb / (1.0 + 0.14 * linRgb);
    vec3 srgb = pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / 2.2));
    gl_FragColor = vec4(srgb * a, a);
  }
}
`;

export class HaloRenderPipeline {
  private rtA: THREE.WebGLRenderTarget;
  private rtB: THREE.WebGLRenderTarget;
  private rtWidth = 256;
  private rtHeight = 256;

  private readonly haloScene = new THREE.Scene();
  private readonly silhouetteMat: THREE.ShaderMaterial;
  private haloMesh: THREE.Mesh | null = null;

  private readonly quadGeo: THREE.PlaneGeometry;
  private readonly quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  private readonly blurScene = new THREE.Scene();
  private readonly blurMat: THREE.ShaderMaterial;
  private readonly compositeScene = new THREE.Scene();
  private readonly compositeMat: THREE.ShaderMaterial;

  private params: HaloParams = {
    active: false,
    inflateMm: 0,
    opacity: 0,
    blurRadiusPx: 0,
    colorLift: 0,
  };

  private readonly prevClearColor = new THREE.Color();

  constructor() {
    const rtOpts: THREE.RenderTargetOptions = {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
      depthBuffer: true,
      stencilBuffer: false,
    };
    this.rtA = new THREE.WebGLRenderTarget(this.rtWidth, this.rtHeight, rtOpts);
    this.rtB = new THREE.WebGLRenderTarget(this.rtWidth, this.rtHeight, {
      ...rtOpts,
      depthBuffer: false,
    });

    this.silhouetteMat = new THREE.ShaderMaterial({
      vertexShader: HALO_SILHOUETTE_VERT,
      fragmentShader: HALO_SILHOUETTE_FRAG,
      uniforms: {
        uInflateMm: { value: 0.6 },
        uColorLift: { value: 0.28 },
        uBaseAlpha: { value: 0.65 },
      },
      side: THREE.FrontSide,
      depthTest: true,
      depthWrite: true,
      transparent: false,
    });

    this.quadGeo = new THREE.PlaneGeometry(2, 2);
    this.blurMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_QUAD_VERT,
      fragmentShader: BLUR_FRAG,
      uniforms: {
        tInput: { value: null },
        uDirection: { value: new THREE.Vector2(1 / 256, 0) },
      },
      depthTest: false,
      depthWrite: false,
    });
    this.blurScene.add(new THREE.Mesh(this.quadGeo, this.blurMat));

    this.compositeMat = new THREE.ShaderMaterial({
      vertexShader: FULLSCREEN_QUAD_VERT,
      fragmentShader: COMPOSITE_FRAG,
      uniforms: {
        tHalo: { value: null },
        uOpacity: { value: 0.5 },
        uLinearOutput: { value: 0.0 },
      },
      depthTest: false,
      depthWrite: false,
      transparent: true,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendEquation: THREE.AddEquation,
    });
    this.compositeScene.add(new THREE.Mesh(this.quadGeo, this.compositeMat));
  }

  get isActive(): boolean {
    return this.params.active && this.haloMesh !== null;
  }

  attachYarnMesh(yarnMesh: THREE.Mesh, yarn: YarnConfig): void {
    if (this.haloMesh) {
      this.haloScene.remove(this.haloMesh);
      this.haloMesh = null;
    }
    this.haloMesh = new THREE.Mesh(yarnMesh.geometry, this.silhouetteMat);
    this.haloMesh.frustumCulled = false;
    this.haloScene.add(this.haloMesh);
    this.updateYarn(yarn);
  }

  updateYarn(yarn: YarnConfig): void {
    this.params = computeHaloParams(yarn);
    this.silhouetteMat.uniforms.uInflateMm.value = this.params.inflateMm;
    this.silhouetteMat.uniforms.uColorLift.value = this.params.colorLift;
    this.silhouetteMat.uniforms.uBaseAlpha.value = Math.min(0.92, 0.48 + 0.52 * this.params.opacity);
    this.compositeMat.uniforms.uOpacity.value = this.params.opacity;
  }

  setSize(viewportWidth: number, viewportHeight: number): void {
    // Half-resolution render target (capped at 768px on long edge for smooth mobile 60fps)
    const scale = 0.5;
    let w = Math.max(64, Math.round(viewportWidth * scale));
    let h = Math.max(64, Math.round(viewportHeight * scale));
    const maxDim = 768;
    if (w > maxDim || h > maxDim) {
      const k = maxDim / Math.max(w, h);
      w = Math.max(64, Math.round(w * k));
      h = Math.max(64, Math.round(h * k));
    }
    if (w !== this.rtWidth || h !== this.rtHeight) {
      this.rtWidth = w;
      this.rtHeight = h;
      this.rtA.setSize(w, h);
      this.rtB.setSize(w, h);
    }
  }

  /**
   * Pre-render and blur the mohair halo into `this.rtA` once so multi-pass accumulators
   * can composite it cheaply in every pass without re-blurring.
   */
  prepareHalo(renderer: THREE.WebGLRenderer, camera: THREE.Camera): void {
    if (!this.isActive) return;

    const prevTarget = renderer.getRenderTarget();
    const prevAutoClear = renderer.autoClear;
    const prevClearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(this.prevClearColor);

    // 1. Render inflated yarn silhouette into half-res rtA with transparent black clear
    renderer.autoClear = true;
    renderer.setRenderTarget(this.rtA);
    renderer.setClearColor(0x000000, 0.0);
    renderer.clear(true, true, false);
    renderer.render(this.haloScene, camera);

    // 2. Separable 2-pass Gaussian blur (Horizontal rtA -> rtB, Vertical rtB -> rtA)
    const stepScale = this.params.blurRadiusPx * 0.42;
    this.blurMat.uniforms.tInput.value = this.rtA.texture;
    (this.blurMat.uniforms.uDirection.value as THREE.Vector2).set(stepScale / this.rtWidth, 0);
    renderer.setRenderTarget(this.rtB);
    renderer.clear(true, false, false);
    renderer.render(this.blurScene, this.quadCam);

    this.blurMat.uniforms.tInput.value = this.rtB.texture;
    (this.blurMat.uniforms.uDirection.value as THREE.Vector2).set(0, stepScale / this.rtHeight);
    renderer.setRenderTarget(this.rtA);
    renderer.clear(true, false, false);
    renderer.render(this.blurScene, this.quadCam);

    renderer.setRenderTarget(prevTarget);
    renderer.setClearColor(this.prevClearColor, prevClearAlpha);
    renderer.autoClear = prevAutoClear;
  }

  /**
   * Composite the already-blurred halo in `this.rtA` onto the currently bound render target.
   */
  compositePreparedHalo(renderer: THREE.WebGLRenderer, linearOutput = false): void {
    if (!this.isActive) return;
    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = false;
    this.compositeMat.uniforms.tHalo.value = this.rtA.texture;
    this.compositeMat.uniforms.uLinearOutput.value = linearOutput ? 1.0 : 0.0;
    renderer.render(this.compositeScene, this.quadCam);
    renderer.autoClear = prevAutoClear;
  }

  /**
   * Render blurred halo behind the main yarn scene.
   * Caller clears main framebuffer to background BEFORE calling, then clears depth & renders main scene AFTER.
   */
  renderHaloBehind(renderer: THREE.WebGLRenderer, camera: THREE.Camera): void {
    if (!this.isActive) return;
    this.prepareHalo(renderer, camera);
    this.compositePreparedHalo(renderer, false);
  }

  dispose(): void {
    this.rtA.dispose();
    this.rtB.dispose();
    this.silhouetteMat.dispose();
    this.blurMat.dispose();
    this.compositeMat.dispose();
    this.quadGeo.dispose();
    if (this.haloMesh) {
      this.haloScene.remove(this.haloMesh);
      this.haloMesh = null;
    }
  }
}
