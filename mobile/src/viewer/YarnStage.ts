/**
 * Touch-friendly Three.js 3D viewport with:
 * - Multi-view camera presets (Flat: 表/斜め/裏, Circular: 正面/斜め/背面/真上)
 * - Camera-synced studio 3-point lighting (zero backlit dark sides on Back/Top)
 * - 2-layer mohair halo compositing (`HaloRenderPipeline`) behind crisp procedural yarn
 * - Layer-2 instanced tangent stray fibers (`BuiltFuzzFibers`)
 * - On-demand high-resolution `captureSnapshot()` without `preserveDrawingBuffer` overhead
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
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
}

/** Medium neutral studio grey matching desktop Cycles backdrop (#62656A-#6E7176). */
export const STUDIO_BG_HEX = 0x686b70;

function createSoftContactShadowTexture(size = 128): THREE.DataTexture {
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    const ny = (y / (size - 1)) * 2.0 - 1.0;
    for (let x = 0; x < size; x++) {
      const nx = (x / (size - 1)) * 2.0 - 1.0;
      // Soft rounded-rectangle / oval shadow footprint matching swatch & tube silhouettes
      const rSq = nx * nx + ny * ny;
      const dist = Math.sqrt(rSq);
      const t = Math.max(0.0, Math.min(1.0, 1.0 - dist));
      const falloff = t * t * (3.0 - 2.0 * t);
      const alpha = Math.round(falloff * falloff * 0.36 * 255);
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
  private readonly envRenderTarget: THREE.WebGLRenderTarget;
  private readonly shadowMesh: THREE.Mesh;
  private readonly shadowTex: THREE.DataTexture;
  private readonly shadowGeo: THREE.PlaneGeometry;
  private readonly shadowMat: THREE.MeshBasicMaterial;
  private readonly haloPipeline: HaloRenderPipeline;
  private readonly resizeObserver: ResizeObserver;

  private currentScene: BuiltYarnScene | null = null;
  private currentFuzz: BuiltFuzzFibers | null = null;
  private currentMode: KnittingMode = "flat";
  private rafId = 0;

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

    this.camera = new THREE.PerspectiveCamera(34, w / h, 0.2, 4000);
    this.camera.position.set(0, 0, 160);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    this.renderer.setClearColor(STUDIO_BG_HEX, 1.0);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    // Khronos PBR Neutral preserves natural bright oatmeal & warm wool hues without ACES shadow crush
    this.renderer.toneMapping = THREE.NeutralToneMapping;
    this.renderer.toneMappingExposure = 1.04;
    container.appendChild(this.renderer.domElement);

    // Soft dome IBL simulates Cycles multi-bounce wool illumination inside stitch valleys
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRenderTarget = pmrem.fromScene(roomEnv, 0.04);
    this.scene.environment = this.envRenderTarget.texture;
    this.scene.environmentIntensity = 0.58;
    roomEnv.dispose();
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

    // Soft wrap studio dome + balanced camera-tracked 3-point lighting
    const hemi = new THREE.HemisphereLight(0xfefcf9, 0xc8ccd4, 1.08);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight(0xfffbf4, 1.24);
    this.fillLight = new THREE.DirectionalLight(0xeef3fb, 0.66);
    this.rimLight = new THREE.DirectionalLight(0xfff5e6, 0.32);
    this.scene.add(this.keyLight, this.fillLight, this.rimLight);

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

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.startLoop();
  }

  setYarnScene(
    built: BuiltYarnScene,
    yarn: YarnConfig,
    mode: KnittingMode,
    initialView: CameraPresetView = "angled",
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

    this.controls.minDistance = Math.max(8, built.boundingRadius * 0.42);
    this.controls.maxDistance = Math.max(220, built.boundingRadius * 7.0);
    if (!options.preserveCamera) {
      this.controls.target.set(0, 0, 0);
      this.setCameraPreset(initialView, { animate: false });
    }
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

  setCameraPreset(view: CameraPresetView, options: { animate?: boolean } = {}): void {
    if (!this.currentScene) return;
    const { size, boundingRadius } = this.currentScene;
    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const aspect = this.camera.aspect || 1;
    const fitHalfH = Math.tan(fovRad * 0.5);
    const fitHalfW = fitHalfH * aspect;

    const computeDist = (spanW: number, spanH: number, pad = 1.24): number => {
      const dH = (0.5 * spanH * pad) / Math.max(fitHalfH, 1e-4);
      const dW = (0.5 * spanW * pad) / Math.max(fitHalfW, 1e-4);
      return Math.max(dH, dW, boundingRadius * 1.35);
    };

    const targetPos = new THREE.Vector3();
    const targetUp = new THREE.Vector3(0, 1, 0);

    if (view === "front") {
      const d = computeDist(size.x, size.y, this.currentMode === "circular" ? 1.32 : 1.18);
      targetPos.set(0, 0, d);
    } else if (view === "back") {
      const d = computeDist(size.x, size.y, this.currentMode === "circular" ? 1.32 : 1.18);
      targetPos.set(0, 0, -d);
    } else if (view === "top") {
      const d = computeDist(size.x, size.z, 1.38);
      targetPos.set(0, d, 0.001);
      targetUp.set(0, 0, -1);
    } else {
      // "angled" 3/4 relief view
      const d = computeDist(
        Math.max(size.x, size.z) * 1.05,
        Math.max(size.y, size.z) * 1.05,
        1.28,
      );
      if (this.currentMode === "circular") {
        targetPos.set(0.46 * d, 0.42 * d, 0.78 * d);
      } else {
        targetPos.set(0.28 * d, -0.44 * d, 0.85 * d);
      }
    }

    this.controls.target.set(0, 0, 0);
    if (options.animate === false) {
      this.animActive = false;
      this.camera.up.copy(targetUp);
      this.camera.position.copy(targetPos);
      this.camera.lookAt(0, 0, 0);
      this.controls.update();
    } else {
      this.animFromPos.copy(this.camera.position);
      this.animToPos.copy(targetPos);
      this.animFromUp.copy(this.camera.up);
      this.animToUp.copy(targetUp);
      this.animStart = performance.now();
      this.animActive = true;
    }
  }

  /**
   * Capture a crisp high-resolution snapshot Blob of the current view on demand
   * (without enabling `preserveDrawingBuffer` during normal 60fps rendering).
   */
  async captureSnapshot(options: SnapshotOptions = {}): Promise<Blob> {
    const format = options.format ?? "image/png";
    const quality = options.quality ?? 0.92;
    const scale = options.scale ?? 1.5;

    const cssW = Math.max(this.container.clientWidth, 300);
    const cssH = Math.max(this.container.clientHeight, 300);
    const prevPr = this.renderer.getPixelRatio();

    // Clamp output resolution cleanly for iOS/Android GPU memory safety
    const maxEdge = 2160;
    const desiredPr = Math.min(3.0, Math.max(prevPr, 1.5) * scale);
    const capPr = Math.min(desiredPr, maxEdge / Math.max(cssW, cssH));
    const snapPr = Math.max(1.0, capPr);

    this.renderer.setPixelRatio(snapPr);
    this.renderer.setSize(cssW, cssH, false);
    this.haloPipeline.setSize(cssW * snapPr, cssH * snapPr);
    this.renderFrame();

    const canvas = this.renderer.domElement;
    const blob = await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (b) => {
          if (b) resolve(b);
          else reject(new Error("スナップショット画像の生成に失敗しました。"));
        },
        format,
        quality,
      );
    });

    // Restore interactive viewport pixel ratio immediately
    this.renderer.setPixelRatio(prevPr);
    this.renderer.setSize(cssW, cssH, false);
    this.haloPipeline.setSize(cssW, cssH);
    this.renderFrame();

    return blob;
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

    // 40° oblique key light for crisp ply grooves & stitch relief from every view angle
    this.keyLight.position
      .copy(camDir)
      .multiplyScalar(0.84 * dist)
      .addScaledVector(right, 0.64 * dist)
      .addScaledVector(trueUp, 0.56 * dist);
    this.fillLight.position
      .copy(camDir)
      .multiplyScalar(0.76 * dist)
      .addScaledVector(right, -0.82 * dist)
      .addScaledVector(trueUp, -0.14 * dist);
    this.rimLight.position
      .copy(camDir)
      .multiplyScalar(-0.72 * dist)
      .addScaledVector(right, -0.22 * dist)
      .addScaledVector(trueUp, 0.78 * dist);
  }

  private updateContactShadowPlacement(): void {
    if (!this.currentScene) {
      this.shadowMesh.visible = false;
      return;
    }
    const { size } = this.currentScene;
    this.shadowMesh.visible = true;
    if (this.currentMode === "circular") {
      // Soft floor shadow directly underneath circular tube / hat base
      const span = Math.max(size.x, size.z, 20) * 1.42;
      this.shadowMesh.scale.set(span, span, 1);
      this.shadowMesh.rotation.set(-Math.PI * 0.5, 0, 0);
      this.shadowMesh.position.set(0, -0.5 * size.y - 2.2, 0);
    } else {
      // Soft backing drop-shadow behind flat swatch relative to the camera side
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
  }

  private startLoop(): void {
    const tick = (now: number) => {
      this.rafId = requestAnimationFrame(tick);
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
