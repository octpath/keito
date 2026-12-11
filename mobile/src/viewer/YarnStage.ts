/**
 * Touch-friendly Three.js 3D viewport with:
 * - Telephoto macro camera (23° FOV) starting cleanly at Front ("表") view
 * - Real-time yarn-on-yarn PCF soft self-shadows + camera-synced studio 3-point lighting
 * - 14-sample multi-light soft-shadow + Halton SSAA accumulator for Cycles-like still previews
 * - 2-layer mohair halo compositing (`HaloRenderPipeline`) behind crisp procedural yarn
 * - Layer-2 instanced tangent stray fibers (`BuiltFuzzFibers`)
 * - Idle GPU pause (`setLiveRendering(false)`) during static Still display mode
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { KnittingMode } from "../core/models/patch.ts";
import type { YarnConfig } from "../core/models/yarn.ts";
import type { BuiltFuzzFibers } from "./fuzzFibers.ts";
import { HaloRenderPipeline } from "./haloComposer.ts";
import type { BuiltYarnScene } from "./yarnMeshBuilder.ts";

export type CameraPresetView = "front" | "angled" | "back" | "top";

export interface SnapshotOptions {
  readonly format?: "image/png" | "image/webp";
  readonly quality?: number;
  readonly scale?: number;
  readonly samples?: number;
}

export interface StillRenderOptions {
  readonly width?: number;
  readonly height?: number;
  readonly samples?: number;
  readonly format?: "image/png" | "image/webp";
  readonly quality?: number;
}

export interface StillRenderResult {
  readonly blob: Blob;
  readonly dataUrl: string;
  readonly width: number;
  readonly height: number;
  readonly elapsedMs: number;
}

/** Medium neutral studio grey matching desktop Cycles backdrop (#62656A-#6E7176). */
export const STUDIO_BG_HEX = 0x686b70;

/** Telephoto macro FOV matching desktop Cycles 65-85mm studio framing (minimal edge distortion). */
export const STUDIO_MACRO_FOV = 23;

/**
 * 14 camera-front studio softbox directions in camera-aligned (right, up, forward) coordinates:
 * All samples stay cleanly in the front hemisphere (L · F_cam > 0.78) so front (+Z) knit faces
 * always receive bright, even studio illumination matching Cycles front.webp (zero +Y top bias).
 * 10 upper-left-front key softbox taps around (-0.38, +0.42, +1.00) + 4 right-front fill taps.
 */
const SOFTBOX_LIGHT_SAMPLES: readonly (readonly [number, number, number])[] = [
  [-0.38, 0.42, 1.00],
  [-0.54, 0.52, 0.96],
  [-0.22, 0.54, 0.98],
  [-0.56, 0.26, 0.98],
  [-0.20, 0.28, 1.00],
  [-0.44, 0.62, 0.94],
  [-0.64, 0.38, 0.94],
  [-0.10, 0.44, 1.00],
  [-0.34, 0.16, 1.00],
  [-0.48, 0.48, 0.96],
  [0.36, 0.18, 1.00],
  [0.50, 0.04, 0.96],
  [0.28, -0.14, 0.98],
  [0.44, 0.26, 0.96],
];

/**
 * Build a symmetric omnidirectional studio dome environment baked via PMREM.
 * Unlike `RoomEnvironment` (whose bright panels sit only on the +Y ceiling), this symmetric
 * 6-wall soft dome gives identical ambient irradiance to +Z front, -Z back, and +Y top normals.
 */
function createUniformStudioEnvironment(pmrem: THREE.PMREMGenerator): THREE.WebGLRenderTarget {
  const envScene = new THREE.Scene();
  const domeGeo = new THREE.SphereGeometry(20, 24, 16);
  const domeMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(0.74, 0.74, 0.75),
    side: THREE.BackSide,
  });
  envScene.add(new THREE.Mesh(domeGeo, domeMat));

  const panelGeo = new THREE.PlaneGeometry(10, 10);
  const panelMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(1.08, 1.06, 1.03),
    side: THREE.DoubleSide,
  });
  const dirs: readonly [number, number, number][] = [
    [0, 0, 14],
    [0, 0, -14],
    [14, 0, 0],
    [-14, 0, 0],
    [0, 14, 0],
    [0, -14, 0],
  ];
  for (const [px, py, pz] of dirs) {
    const panel = new THREE.Mesh(panelGeo, panelMat);
    panel.position.set(px, py, pz);
    panel.lookAt(0, 0, 0);
    envScene.add(panel);
  }

  const rt = pmrem.fromScene(envScene, 0.06);
  domeGeo.dispose();
  domeMat.dispose();
  panelGeo.dispose();
  panelMat.dispose();
  return rt;
}

function halton(index: number, base: number): number {
  let f = 1.0;
  let r = 0.0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

const ACCUM_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const ACCUM_FRAG = /* glsl */ `
uniform sampler2D tPrev;
uniform sampler2D tPass;
uniform float uWeight;
varying vec2 vUv;
void main() {
  vec4 cur = texture2D(tPass, vUv);
  if (uWeight >= 0.999) {
    gl_FragColor = cur;
  } else {
    vec4 prev = texture2D(tPrev, vUv);
    gl_FragColor = mix(prev, cur, uWeight);
  }
}
`;

const BLIT_TONEMAP_FRAG = /* glsl */ `
uniform sampler2D tAccum;
varying vec2 vUv;
void main() {
  gl_FragColor = texture2D(tAccum, vUv);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}
`;

function createSoftContactShadowTexture(size = 128): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ny = (y / (size - 1)) * 2.0 - 1.0;
    for (let x = 0; x < size; x++) {
      const nx = (x / (size - 1)) * 2.0 - 1.0;
      const dist = Math.sqrt(nx * nx + ny * ny);
      const t = Math.max(0.0, Math.min(1.0, 1.0 - dist));
      const falloff = t * t * (3.0 - 2.0 * t);
      const alpha = Math.round(falloff * falloff * 0.28 * 255);
      const idx = (y * size + x) * 4;
      data[idx] = 28;
      data[idx + 1] = 30;
      data[idx + 2] = 34;
      data[idx + 3] = alpha;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

export class YarnStage {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly fillLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly envRenderTarget: THREE.WebGLRenderTarget;
  private readonly shadowMesh: THREE.Mesh;
  private readonly shadowTex: THREE.DataTexture;
  private readonly shadowGeo: THREE.PlaneGeometry;
  private readonly shadowMat: THREE.MeshBasicMaterial;
  private readonly haloPipeline: HaloRenderPipeline;
  private readonly resizeObserver: ResizeObserver;

  // Multi-light soft-shadow accumulator resources (allocated lazily on first still render)
  private accumPassRT: THREE.WebGLRenderTarget | null = null;
  private accumPingRT: THREE.WebGLRenderTarget | null = null;
  private accumPongRT: THREE.WebGLRenderTarget | null = null;
  private accumW = 0;
  private accumH = 0;
  private readonly accumQuadGeo: THREE.PlaneGeometry;
  private readonly accumQuadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly accumScene = new THREE.Scene();
  private readonly accumMat: THREE.ShaderMaterial;
  private readonly blitScene = new THREE.Scene();
  private readonly blitMat: THREE.ShaderMaterial;

  private currentScene: BuiltYarnScene | null = null;
  private currentFuzz: BuiltFuzzFibers | null = null;
  private currentMode: KnittingMode = "flat";
  private rafId = 0;
  private liveRendering = true;

  // Smooth camera transition state
  private animStart = 0;
  private animDuration = 280;
  private animFromPos = new THREE.Vector3();
  private animToPos = new THREE.Vector3();
  private animFromUp = new THREE.Vector3(0, 1, 0);
  private animToUp = new THREE.Vector3(0, 1, 0);
  private animActive = false;

  constructor(container: HTMLElement) {
    this.container = container;
    this.scene = new THREE.Scene();
    // Keep scene.background = null and use renderer clearColor so 2-layer halo compositing
    // is never overwritten by WebGLBackground when rendering crisp yarn body on top!
    this.scene.background = null;

    const w = Math.max(container.clientWidth, 300);
    const h = Math.max(container.clientHeight, 300);

    this.camera = new THREE.PerspectiveCamera(STUDIO_MACRO_FOV, w / h, 0.5, 4000);
    this.camera.position.set(0, 0, 260);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    this.renderer.setClearColor(STUDIO_BG_HEX, 1.0);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    // Real-time PCF soft self-shadows so cables & stitches cast authentic depth shadows
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    // Khronos PBR Neutral preserves natural warm wool & oatmeal contrast without shadow crush
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.02;
    container.appendChild(this.renderer.domElement);

    // Symmetric omnidirectional studio dome IBL (zero +Y ceiling bias -> front & top match!)
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envRenderTarget = createUniformStudioEnvironment(pmrem);
    this.scene.environment = this.envRenderTarget.texture;
    this.scene.environmentIntensity = 0.34;
    pmrem.dispose();

    this.haloPipeline = new HaloRenderPipeline();
    this.haloPipeline.setSize(w, h);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.85;
    this.controls.zoomSpeed = 1.05;
    this.controls.panSpeed = 0.8;
    this.controls.addEventListener("start", () => {
      this.animActive = false;
    });

    // Camera-tracked front studio lighting rig (all lights follow observer's front hemisphere):
    // Key upper-left-front, Fill lower-right-front, Rim top-back, Hemi aligned toward camera front.
    this.hemiLight = new THREE.HemisphereLight(0xfefcf9, 0xd8dce4, 0.68);
    this.hemiLight.position.set(0, 0.32, 0.95).normalize();
    this.scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(0xfffaf4, 1.90);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.intensity = 0.16;
    this.keyLight.shadow.mapSize.set(1024, 1024);
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.55;
    this.keyLight.shadow.radius = 3.8;
    this.keyLight.target.position.set(0, 0, 0);
    this.scene.add(this.keyLight, this.keyLight.target);

    this.fillLight = new THREE.DirectionalLight(0xf0f4fc, 0.58);
    this.rimLight = new THREE.DirectionalLight(0xfff6ea, 1.05);
    this.scene.add(this.fillLight, this.rimLight);

    // Subtle soft contact drop-shadow plane grounding the knit piece against the studio backdrop
    this.shadowTex = createSoftContactShadowTexture(128);
    this.shadowGeo = new THREE.PlaneGeometry(1, 1);
    this.shadowMat = new THREE.MeshBasicMaterial({
      map: this.shadowTex,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.shadowMesh = new THREE.Mesh(this.shadowGeo, this.shadowMat);
    this.shadowMesh.name = "KEITO_ContactShadow";
    this.shadowMesh.renderOrder = -1;
    this.shadowMesh.visible = false;
    this.scene.add(this.shadowMesh);

    // Fullscreen quad shaders for multi-light soft-shadow linear accumulation + Neutral tone-map blit
    this.accumQuadGeo = new THREE.PlaneGeometry(2, 2);
    this.accumMat = new THREE.ShaderMaterial({
      vertexShader: ACCUM_VERT,
      fragmentShader: ACCUM_FRAG,
      uniforms: {
        tPrev: { value: null },
        tPass: { value: null },
        uWeight: { value: 1.0 },
      },
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
    });
    this.accumScene.add(new THREE.Mesh(this.accumQuadGeo, this.accumMat));

    this.blitMat = new THREE.ShaderMaterial({
      vertexShader: ACCUM_VERT,
      fragmentShader: BLIT_TONEMAP_FRAG,
      uniforms: {
        tAccum: { value: null },
      },
      depthTest: false,
      depthWrite: false,
      toneMapped: true,
    });
    this.blitScene.add(new THREE.Mesh(this.accumQuadGeo, this.blitMat));

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.startLoop();
  }

  /**
   * Toggle continuous 60fps interactive loop (paused during static Still view to save GPU/battery).
   */
  setLiveRendering(active: boolean): void {
    this.liveRendering = active;
    this.controls.enabled = active;
    if (active) {
      this.renderFrame();
    }
  }

  setYarnScene(
    built: BuiltYarnScene,
    yarn: YarnConfig,
    mode: KnittingMode,
    initialView: CameraPresetView = "front",
    options: { fuzz?: BuiltFuzzFibers | null; preserveCamera?: boolean } = {},
  ): void {
    this.clearFuzz();
    if (this.currentScene) {
      this.scene.remove(this.currentScene.group);
      this.currentScene.dispose();
    }
    this.currentScene = built;
    this.currentMode = mode;
    this.scene.add(built.group);

    this.haloPipeline.attachYarnMesh(built.yarnMesh, yarn);
    if (options.fuzz) {
      this.setFuzzFibers(options.fuzz);
    }
    this.updateContactShadowPlacement();

    this.controls.minDistance = Math.max(12, built.boundingRadius * 0.65);
    this.controls.maxDistance = Math.max(320, built.boundingRadius * 9.5);
    if (!options.preserveCamera) {
      this.controls.target.set(0, 0, 0);
      this.setCameraPreset(initialView, { animate: false });
    }
    this.renderFrame();
  }

  setFuzzFibers(fuzz: BuiltFuzzFibers | null): void {
    this.clearFuzz();
    if (fuzz && this.currentScene) {
      this.currentFuzz = fuzz;
      this.currentScene.group.add(fuzz.mesh);
    }
  }

  setFuzzVisible(visible: boolean): void {
    if (this.currentFuzz) {
      this.currentFuzz.mesh.visible = visible;
    }
  }

  updateHaloYarn(yarn: YarnConfig): void {
    this.haloPipeline.updateYarn(yarn);
  }

  get isHaloActive(): boolean {
    return this.haloPipeline.isActive;
  }

  private clearFuzz(): void {
    if (this.currentFuzz) {
      if (this.currentScene) {
        this.currentScene.group.remove(this.currentFuzz.mesh);
      }
      this.currentFuzz.dispose();
      this.currentFuzz = null;
    }
  }

  private computePresetPose(
    view: CameraPresetView,
    aspect: number,
  ): { pos: THREE.Vector3; up: THREE.Vector3 } {
    if (!this.currentScene) {
      return { pos: new THREE.Vector3(0, 0, 220), up: new THREE.Vector3(0, 1, 0) };
    }
    const { size, boundingRadius } = this.currentScene;
    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const fitHalfH = Math.tan(fovRad * 0.5);
    const fitHalfW = fitHalfH * Math.max(aspect, 0.25);

    const computeDist = (spanW: number, spanH: number, pad = 1.18): number => {
      const dH = (0.5 * spanH * pad) / Math.max(fitHalfH, 1e-4);
      const dW = (0.5 * spanW * pad) / Math.max(fitHalfW, 1e-4);
      return Math.max(dH, dW, boundingRadius * 1.45) + 0.5 * Math.max(size.z, 8);
    };

    const targetPos = new THREE.Vector3();
    const targetUp = new THREE.Vector3(0, 1, 0);

    if (view === "front") {
      const d = computeDist(size.x, size.y, this.currentMode === "circular" ? 1.28 : 1.15);
      targetPos.set(0, 0, d);
    } else if (view === "back") {
      const d = computeDist(size.x, size.y, this.currentMode === "circular" ? 1.28 : 1.15);
      targetPos.set(0, 0, -d);
    } else if (view === "top") {
      const d = computeDist(size.x, size.z, 1.32);
      targetPos.set(0, d, 0.001);
      targetUp.set(0, 0, -1);
    } else {
      // "angled" 3/4 relief view
      const d = computeDist(
        Math.max(size.x, size.z) * 1.05,
        Math.max(size.y, size.z) * 1.05,
        1.24,
      );
      if (this.currentMode === "circular") {
        targetPos.set(0.46 * d, 0.42 * d, 0.78 * d);
      } else {
        targetPos.set(0.28 * d, -0.44 * d, 0.85 * d);
      }
    }

    return { pos: targetPos, up: targetUp };
  }

  setCameraPreset(view: CameraPresetView, options: { animate?: boolean } = {}): void {
    if (!this.currentScene) return;
    const { pos: targetPos, up: targetUp } = this.computePresetPose(view, this.camera.aspect || 1);

    this.controls.target.set(0, 0, 0);
    if (options.animate === false) {
      this.animActive = false;
      this.camera.up.copy(targetUp);
      this.camera.position.copy(targetPos);
      this.camera.lookAt(0, 0, 0);
      this.controls.update();
      this.renderFrame();
    } else {
      this.animFromPos.copy(this.camera.position);
      this.animToPos.copy(targetPos);
      this.animFromUp.copy(this.camera.up);
      this.animToUp.copy(targetUp);
      this.animStart = performance.now();
      this.animActive = true;
    }
  }

  private ensureAccumTargets(w: number, h: number): void {
    if (this.accumPassRT && this.accumW === w && this.accumH === h) return;
    this.accumPassRT?.dispose();
    this.accumPingRT?.dispose();
    this.accumPongRT?.dispose();

    const supportsHalfFloat =
      this.renderer.capabilities.isWebGL2 &&
      (this.renderer.extensions.has("EXT_color_buffer_float") ||
        this.renderer.extensions.has("EXT_color_buffer_half_float"));
    const rtType = supportsHalfFloat ? THREE.HalfFloatType : THREE.UnsignedByteType;

    const baseOpts: THREE.RenderTargetOptions = {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: rtType,
      stencilBuffer: false,
    };
    this.accumPassRT = new THREE.WebGLRenderTarget(w, h, { ...baseOpts, depthBuffer: true });
    this.accumPingRT = new THREE.WebGLRenderTarget(w, h, { ...baseOpts, depthBuffer: false });
    this.accumPongRT = new THREE.WebGLRenderTarget(w, h, { ...baseOpts, depthBuffer: false });
    this.accumW = w;
    this.accumH = h;
  }

  /**
   * Render a Cycles-like high-definition still image using 14-sample multi-light softbox
   * shadow accumulation + Halton sub-pixel SSAA in linear space, then Neutral tone-map to PNG/WebP.
   */
  async renderSoftShadowStill(
    view: CameraPresetView | "current",
    options: StillRenderOptions = {},
  ): Promise<StillRenderResult> {
    const t0 = performance.now();
    const cssW = Math.max(this.container.clientWidth, 320);
    const cssH = Math.max(this.container.clientHeight, 320);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const maxEdge = 1120;

    let outW = options.width ?? Math.round(cssW * dpr);
    let outH = options.height ?? Math.round(cssH * dpr);
    if (Math.max(outW, outH) > maxEdge) {
      const k = maxEdge / Math.max(outW, outH);
      outW = Math.max(128, Math.round(outW * k));
      outH = Math.max(128, Math.round(outH * k));
    }

    const numSamples = Math.max(
      4,
      Math.min(SOFTBOX_LIGHT_SAMPLES.length, options.samples ?? SOFTBOX_LIGHT_SAMPLES.length),
    );
    const format = options.format ?? "image/png";
    const quality = options.quality ?? 0.92;

    // Save current interactive viewport & camera state
    const prevPos = this.camera.position.clone();
    const prevUp = this.camera.up.clone();
    const prevTarget = this.controls.target.clone();
    const prevAspect = this.camera.aspect;
    const prevPr = this.renderer.getPixelRatio();
    const prevKeyInt = this.keyLight.intensity;
    const prevFillInt = this.fillLight.intensity;

    // Set camera to requested preset view & output aspect
    this.camera.aspect = outW / outH;
    this.camera.updateProjectionMatrix();
    if (view !== "current") {
      const pose = this.computePresetPose(view, this.camera.aspect);
      this.camera.up.copy(pose.up);
      this.camera.position.copy(pose.pos);
      this.controls.target.set(0, 0, 0);
      this.camera.lookAt(0, 0, 0);
    }
    this.camera.updateMatrixWorld(true);
    if (this.currentScene && this.currentMode === "flat") {
      this.updateContactShadowPlacement();
    }

    // Build camera-aligned orthonormal basis for studio softbox sample placement
    const camDir = new THREE.Vector3().subVectors(this.camera.position, this.controls.target);
    const dist = Math.max(camDir.length(), 40);
    if (camDir.lengthSq() < 1e-6) camDir.set(0, 0, 1);
    camDir.normalize();
    const up = this.camera.up.clone().normalize();
    const right = new THREE.Vector3().crossVectors(up, camDir);
    if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
    right.normalize();
    const trueUp = new THREE.Vector3().crossVectors(camDir, right).normalize();

    this.ensureAccumTargets(outW, outH);
    const passRT = this.accumPassRT!;
    let accumRead = this.accumPingRT!;
    let accumWrite = this.accumPongRT!;

    this.haloPipeline.setSize(outW, outH);
    if (this.haloPipeline.isActive) {
      this.haloPipeline.prepareHalo(this.renderer, this.camera);
    }

    // Keep key, fill, rim & hemisphere aligned with the camera's front hemisphere (exact parity with 3D mode)
    this.hemiLight.position
      .copy(camDir)
      .multiplyScalar(0.95)
      .addScaledVector(trueUp, 0.32)
      .normalize();
    this.fillLight.position
      .copy(camDir)
      .multiplyScalar(0.95)
      .addScaledVector(right, 0.45)
      .addScaledVector(trueUp, -0.22)
      .normalize()
      .multiplyScalar(dist);
    this.rimLight.position
      .copy(camDir)
      .multiplyScalar(-0.51)
      .addScaledVector(right, 0.18)
      .addScaledVector(trueUp, 0.84)
      .normalize()
      .multiplyScalar(dist);

    const baseProj = this.camera.projectionMatrix.clone();
    const shadowHalf = this.currentScene
      ? Math.max(this.currentScene.boundingRadius * 1.18, 18)
      : 60;
    this.configureKeyShadowFrustum(dist, shadowHalf);

    for (let k = 0; k < numSamples; k++) {
      const [lr, lu, lf] = SOFTBOX_LIGHT_SAMPLES[k];
      this.keyLight.position
        .copy(camDir)
        .multiplyScalar(lf)
        .addScaledVector(right, lr)
        .addScaledVector(trueUp, lu)
        .normalize()
        .multiplyScalar(dist);
      this.keyLight.updateMatrixWorld(true);

      // Sub-pixel Halton(2,3) camera jitter for smooth SSAA
      const jx = (halton(k + 1, 2) - 0.5) * (1.8 / outW);
      const jy = (halton(k + 1, 3) - 0.5) * (1.8 / outH);
      this.camera.projectionMatrix.copy(baseProj);
      this.camera.projectionMatrix.elements[8] += jx;
      this.camera.projectionMatrix.elements[9] += jy;
      this.camera.projectionMatrixInverse.copy(this.camera.projectionMatrix).invert();

      // Render 1 linear HDR pass into passRT
      this.renderer.setRenderTarget(passRT);
      this.renderer.autoClear = true;
      this.renderer.setClearColor(STUDIO_BG_HEX, 1.0);
      this.renderer.clear(true, true, false);
      if (this.haloPipeline.isActive) {
        this.haloPipeline.compositePreparedHalo(this.renderer, true);
        this.renderer.autoClear = false;
        this.renderer.clearDepth();
      }
      this.renderer.render(this.scene, this.camera);
      this.renderer.autoClear = true;

      // Running linear average: accumWrite = mix(accumRead, passRT, 1 / (k + 1))
      this.accumMat.uniforms.tPrev.value = accumRead.texture;
      this.accumMat.uniforms.tPass.value = passRT.texture;
      this.accumMat.uniforms.uWeight.value = 1.0 / (k + 1);
      this.renderer.setRenderTarget(accumWrite);
      this.renderer.clear(true, false, false);
      this.renderer.render(this.accumScene, this.accumQuadCam);

      const tmp = accumRead;
      accumRead = accumWrite;
      accumWrite = tmp;
    }

    // Blit accumulated linear HDR buffer to main canvas with exact NeutralToneMapping + sRGB
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(outW, outH, false);
    this.renderer.setRenderTarget(null);
    this.renderer.autoClear = true;
    this.blitMat.uniforms.tAccum.value = accumRead.texture;
    this.renderer.render(this.blitScene, this.accumQuadCam);

    const canvas = this.renderer.domElement;
    const dataUrl = canvas.toDataURL(format, quality);
    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => {
          if (b) resolve(b);
          else reject(new Error("静止画スナップショットの生成に失敗しました。"));
        },
        format,
        quality,
      );
    });

    // Restore interactive viewport, camera & lights cleanly
    this.keyLight.intensity = prevKeyInt;
    this.fillLight.intensity = prevFillInt;
    this.camera.aspect = prevAspect;
    this.camera.up.copy(prevUp);
    this.camera.position.copy(prevPos);
    this.controls.target.copy(prevTarget);
    this.camera.lookAt(prevTarget);
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(prevPr);
    this.renderer.setSize(cssW, cssH, false);
    this.haloPipeline.setSize(cssW, cssH);
    if (this.liveRendering) {
      this.renderFrame();
    }

    return {
      blob,
      dataUrl,
      width: outW,
      height: outH,
      elapsedMs: performance.now() - t0,
    };
  }

  /**
   * Capture a crisp high-resolution soft-shadow snapshot Blob of the current view on demand.
   */
  async captureSnapshot(options: SnapshotOptions = {}): Promise<Blob> {
    const cssW = Math.max(this.container.clientWidth, 320);
    const cssH = Math.max(this.container.clientHeight, 320);
    const scale = options.scale ?? 1.5;
    const maxEdge = 1600;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    let w = Math.round(cssW * dpr * scale);
    let h = Math.round(cssH * dpr * scale);
    if (Math.max(w, h) > maxEdge) {
      const k = maxEdge / Math.max(w, h);
      w = Math.max(256, Math.round(w * k));
      h = Math.max(256, Math.round(h * k));
    }
    const still = await this.renderSoftShadowStill("current", {
      width: w,
      height: h,
      samples: options.samples ?? SOFTBOX_LIGHT_SAMPLES.length,
      format: options.format ?? "image/png",
      quality: options.quality ?? 0.94,
    });
    return still.blob;
  }

  private configureKeyShadowFrustum(dist: number, halfExtent: number): void {
    const sc = this.keyLight.shadow.camera;
    sc.left = -halfExtent;
    sc.right = halfExtent;
    sc.top = halfExtent;
    sc.bottom = -halfExtent;
    sc.near = Math.max(1.0, dist - halfExtent * 2.6);
    sc.far = dist + halfExtent * 2.6;
    sc.updateProjectionMatrix();
  }

  private syncLightsToCamera(): void {
    const camDir = new THREE.Vector3().subVectors(this.camera.position, this.controls.target);
    const dist = Math.max(camDir.length(), 40);
    if (camDir.lengthSq() < 1e-6) camDir.set(0, 0, 1);
    camDir.normalize();

    const up = this.camera.up.clone().normalize();
    const right = new THREE.Vector3().crossVectors(up, camDir);
    if (right.lengthSq() < 1e-6) right.set(1, 0, 0);
    right.normalize();
    const trueUp = new THREE.Vector3().crossVectors(camDir, right).normalize();

    // Camera-front studio lighting rig (all lights track observer's front hemisphere):
    // - Key: upper-left-front (-0.38 R + 0.42 U + 1.00 F) -> N_front · L ≈ 0.87
    // - Fill: lower-right-front (+0.45 R - 0.22 U + 0.95 F) -> N_front · L ≈ 0.88
    // - Rim: top-back (+0.18 R + 0.84 U - 0.51 F) -> keeps top-facing crests balanced with front
    // - Hemi: tilted toward camera front (+0.32 U + 0.95 F) -> zero dark ground cast on front/back
    this.hemiLight.position
      .copy(camDir)
      .multiplyScalar(0.95)
      .addScaledVector(trueUp, 0.32)
      .normalize();

    this.keyLight.position
      .copy(camDir)
      .multiplyScalar(1.0)
      .addScaledVector(right, -0.38)
      .addScaledVector(trueUp, 0.42)
      .normalize()
      .multiplyScalar(dist);
    this.keyLight.target.position.copy(this.controls.target);

    const shadowHalf = this.currentScene
      ? Math.max(this.currentScene.boundingRadius * 1.18, 18)
      : 60;
    this.configureKeyShadowFrustum(dist, shadowHalf);

    this.fillLight.position
      .copy(camDir)
      .multiplyScalar(0.95)
      .addScaledVector(right, 0.45)
      .addScaledVector(trueUp, -0.22)
      .normalize()
      .multiplyScalar(dist);
    this.rimLight.position
      .copy(camDir)
      .multiplyScalar(-0.51)
      .addScaledVector(right, 0.18)
      .addScaledVector(trueUp, 0.84)
      .normalize()
      .multiplyScalar(dist);
  }

  private updateContactShadowPlacement(): void {
    if (!this.currentScene) {
      this.shadowMesh.visible = false;
      return;
    }
    const { size } = this.currentScene;
    this.shadowMesh.visible = true;
    if (this.currentMode === "circular") {
      const span = Math.max(size.x, size.z, 20) * 1.42;
      this.shadowMesh.scale.set(span, span, 1);
      this.shadowMesh.rotation.set(-Math.PI * 0.5, 0, 0);
      this.shadowMesh.position.set(0, -0.5 * size.y - 2.2, 0);
    } else {
      const zSign = this.camera.position.z >= 0 ? -1 : 1;
      const offsetZ = zSign * (0.5 * size.z + 3.2);
      this.shadowMesh.scale.set(Math.max(size.x, 16) * 1.28, Math.max(size.y, 16) * 1.28, 1);
      this.shadowMesh.rotation.set(0, 0, 0);
      this.shadowMesh.position.set(0, -1.2, offsetZ);
    }
  }

  private renderFrame(): void {
    this.syncLightsToCamera();
    if (this.currentScene && this.currentMode === "flat") {
      this.updateContactShadowPlacement();
    }
    if (this.haloPipeline.isActive) {
      this.renderer.setRenderTarget(null);
      this.renderer.autoClear = true;
      this.renderer.setClearColor(STUDIO_BG_HEX, 1.0);
      this.renderer.clear(true, true, false);
      // Layer 1: Soft half-res blurred mohair halo BEHIND crisp knit body
      this.haloPipeline.renderHaloBehind(this.renderer, this.camera);
      // Main crisp procedural yarn + Layer 2 delicate tangent stray fibers ON TOP
      this.renderer.autoClear = false;
      this.renderer.clearDepth();
      this.renderer.render(this.scene, this.camera);
      this.renderer.autoClear = true;
    } else {
      this.renderer.setRenderTarget(null);
      this.renderer.autoClear = true;
      this.renderer.setClearColor(STUDIO_BG_HEX, 1.0);
      this.renderer.render(this.scene, this.camera);
    }
  }

  private handleResize(): void {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.haloPipeline.setSize(w, h);
    if (this.liveRendering) {
      this.renderFrame();
    }
  }

  private startLoop(): void {
    const tick = (now: number) => {
      this.rafId = requestAnimationFrame(tick);
      if (!this.liveRendering) return;
      if (this.animActive) {
        const rawT = Math.min(1, (now - this.animStart) / this.animDuration);
        const t = rawT * rawT * (3 - 2 * rawT);
        this.camera.position.lerpVectors(this.animFromPos, this.animToPos, t);
        this.camera.up.lerpVectors(this.animFromUp, this.animToUp, t).normalize();
        this.camera.lookAt(this.controls.target);
        if (rawT >= 1) this.animActive = false;
      }
      this.controls.update();
      this.renderFrame();
    };
    this.rafId = requestAnimationFrame(tick);
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.clearFuzz();
    this.haloPipeline.dispose();
    this.accumPassRT?.dispose();
    this.accumPingRT?.dispose();
    this.accumPongRT?.dispose();
    this.accumQuadGeo.dispose();
    this.accumMat.dispose();
    this.blitMat.dispose();
    this.envRenderTarget.dispose();
    this.shadowGeo.dispose();
    this.shadowMat.dispose();
    this.shadowTex.dispose();
    if (this.currentScene) {
      this.scene.remove(this.currentScene.group);
      this.currentScene.dispose();
    }
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
