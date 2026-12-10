/**
 * Touch-friendly Three.js 3D viewport with multi-view camera presets and camera-synced lighting.
 */

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { KnittingMode } from "../core/models/patch.ts";
import type { BuiltYarnScene } from "./yarnMeshBuilder.ts";

export type CameraPresetView = "front" | "angled" | "back" | "top";

export class YarnStage {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly fillLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly resizeObserver: ResizeObserver;

  private currentScene: BuiltYarnScene | null = null;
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
    this.scene.background = new THREE.Color("#181c24");

    const w = Math.max(container.clientWidth, 300);
    const h = Math.max(container.clientHeight, 300);

    this.camera = new THREE.PerspectiveCamera(34, w / h, 0.2, 4000);
    this.camera.position.set(0, 0, 160);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.06;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.rotateSpeed = 0.85;
    this.controls.zoomSpeed = 1.05;
    this.controls.panSpeed = 0.8;
    this.controls.addEventListener("start", () => {
      this.animActive = false;
    });

    // Studio 3-point lighting that tracks camera orientation so Back & Top never go dark
    const hemi = new THREE.HemisphereLight(0xfaf6f0, 0x3b4252, 0.72);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight(0xfffaf2, 1.55);
    this.fillLight = new THREE.DirectionalLight(0xdbe8ff, 0.62);
    this.rimLight = new THREE.DirectionalLight(0xfff1dc, 0.58);
    this.scene.add(this.keyLight, this.fillLight, this.rimLight);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
    this.startLoop();
  }

  setYarnScene(built: BuiltYarnScene, mode: KnittingMode, initialView: CameraPresetView = "angled"): void {
    if (this.currentScene) {
      this.scene.remove(this.currentScene.group);
      this.currentScene.dispose();
    }
    this.currentScene = built;
    this.currentMode = mode;
    this.scene.add(built.group);
    this.controls.target.set(0, 0, 0);
    this.controls.minDistance = Math.max(8, built.boundingRadius * 0.45);
    this.controls.maxDistance = Math.max(220, built.boundingRadius * 7.0);
    this.setCameraPreset(initialView, { animate: false });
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

    // 42° oblique key light for crisp yarn ply & stitch shadow relief from any view angle
    this.keyLight.position
      .copy(camDir)
      .multiplyScalar(0.85 * dist)
      .addScaledVector(right, 0.65 * dist)
      .addScaledVector(trueUp, 0.55 * dist);
    this.fillLight.position
      .copy(camDir)
      .multiplyScalar(0.75 * dist)
      .addScaledVector(right, -0.8 * dist)
      .addScaledVector(trueUp, -0.15 * dist);
    this.rimLight.position
      .copy(camDir)
      .multiplyScalar(-0.75 * dist)
      .addScaledVector(trueUp, 0.75 * dist);
  }

  private handleResize(): void {
    const w = Math.max(this.container.clientWidth, 1);
    const h = Math.max(this.container.clientHeight, 1);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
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
      this.syncLightsToCamera();
      this.renderer.render(this.scene, this.camera);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  dispose(): void {
    cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    if (this.currentScene) {
      this.scene.remove(this.currentScene.group);
      this.currentScene.dispose();
    }
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
