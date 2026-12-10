/**
 * KEITO-Mobile Phase M1 Entrypoint:
 * - Loads single-source-of-truth presets from `../examples/` via `virtual:keito-presets`
 * - Runs pure-TypeScript 3D topology + arc-length resampling
 * - Renders interactive Three.js yarn tube mesh with multi-view camera switching & telemetry
 */

import "./styles.css";
import {
  generateTopology,
  getEffectiveCycleLengthM,
  getEffectiveGradientStops,
  getNormalizedGauge,
  getYarnDiameterMm,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  resampleTopology,
  type BottomEdgeMode,
  type KnittingMode,
  type PresetPatchEntry,
  type PresetYarnEntry,
  type TopEdgeMode,
  type YarnConfig,
} from "./core/index.ts";
import { YarnStage, type CameraPresetView } from "./viewer/YarnStage.ts";
import { buildYarnMesh } from "./viewer/yarnMeshBuilder.ts";

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing DOM element #${id}`);
  return node as T;
}

function buildSwatchCss(yarn: YarnConfig): string {
  const c = yarn.color;
  if (c.pattern === "solid") return c.base_color;
  if (c.pattern === "melange") {
    return `linear-gradient(90deg, ${c.colors.join(", ")})`;
  }
  if (c.pattern === "tweed") {
    return `linear-gradient(90deg, ${c.base_color} 60%, ${c.nep_colors.join(", ")})`;
  }
  const stops = getEffectiveGradientStops(c);
  const total = Math.max(getEffectiveCycleLengthM(c), 1e-6);
  let acc = 0;
  const parts = stops.map((s) => {
    const mid = ((acc + 0.5 * s.length_m) / total) * 100;
    acc += s.length_m;
    return `${s.color} ${mid.toFixed(1)}%`;
  });
  return `linear-gradient(90deg, ${parts.join(", ")})`;
}

async function detectWebGpuBadge(): Promise<void> {
  const badge = el<HTMLSpanElement>("webgpuBadge");
  const nav = navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown | null> } };
  if (!nav.gpu) {
    badge.textContent = "WebGPU: 非対応";
    badge.className = "pill pill-warn";
    return;
  }
  try {
    const adapter = await nav.gpu.requestAdapter();
    if (adapter) {
      badge.textContent = "WebGPU: 対応";
      badge.className = "pill pill-ok";
    } else {
      badge.textContent = "WebGPU: 非対応";
      badge.className = "pill pill-warn";
    }
  } catch {
    badge.textContent = "WebGPU: 非対応";
    badge.className = "pill pill-warn";
  }
}

function bootstrap(): void {
  const yarns: PresetYarnEntry[] = loadPresetYarns();
  const patches: PresetPatchEntry[] = loadPresetPatches();

  const yarnSelect = el<HTMLSelectElement>("yarnSelect");
  const patchSelect = el<HTMLSelectElement>("patchSelect");
  const errorBanner = el<HTMLDivElement>("errorBanner");

  for (const y of yarns) {
    const opt = document.createElement("option");
    opt.value = y.id;
    opt.textContent = y.config.name;
    yarnSelect.appendChild(opt);
  }
  const defaultYarn = yarns.find((y) => y.id === "wool_solid_aran") ?? yarns[0];
  if (defaultYarn) yarnSelect.value = defaultYarn.id;

  for (const p of patches) {
    const opt = document.createElement("option");
    opt.value = p.id;
    const modeTag = p.patch.knittingMode === "circular" ? "輪編み" : "平編み";
    opt.textContent = `${p.patch.name || p.id} (${p.patch.numCols}×${p.patch.numRows}・${modeTag})`;
    patchSelect.appendChild(opt);
  }
  const defaultPatch = patches.find((p) => p.id === "aran_diamond_15x12") ?? patches[0];
  if (defaultPatch) patchSelect.value = defaultPatch.id;

  const stage = new YarnStage(el<HTMLDivElement>("stageCanvasHost"));

  let activeMode: KnittingMode = defaultPatch?.patch.knittingMode ?? "flat";
  let activeBottom: BottomEdgeMode = defaultPatch?.patch.bottomEdge ?? "open";
  let activeTop: TopEdgeMode = defaultPatch?.patch.topEdge ?? "open";
  let activeView: CameraPresetView = "angled";

  const syncModeButtons = () => {
    el("btnModeFlat").classList.toggle("is-active", activeMode === "flat");
    el("btnModeCircular").classList.toggle("is-active", activeMode === "circular");
    el("btnBottomOpen").classList.toggle("is-active", activeBottom === "open");
    el("btnBottomCastOn").classList.toggle("is-active", activeBottom === "cast_on");
    el("btnTopOpen").classList.toggle("is-active", activeTop === "open");
    el("btnTopBindOff").classList.toggle("is-active", activeTop === "bind_off");
    el("btnTopCrown").classList.toggle("is-active", activeTop === "crown_gather");

    const isCirc = activeMode === "circular";
    el("camFront").textContent = isCirc ? "正面" : "表";
    el("camAngled").textContent = "斜め";
    el("camBack").textContent = isCirc ? "背面" : "裏";
    el("camTop").hidden = !isCirc;
    if (!isCirc && activeView === "top") {
      activeView = "angled";
    }
    syncCameraButtons();
  };

  const syncCameraButtons = () => {
    for (const btn of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn")) {
      btn.classList.toggle("is-active", btn.dataset.view === activeView);
    }
  };

  const rebuildScene = () => {
    const yarnRec = yarns.find((y) => y.id === yarnSelect.value) ?? yarns[0];
    const patchRec = patches.find((p) => p.id === patchSelect.value) ?? patches[0];
    if (!yarnRec || !patchRec) return;

    errorBanner.hidden = true;
    errorBanner.textContent = "";

    try {
      const t0 = performance.now();
      const effTop: TopEdgeMode =
        activeMode === "flat" && activeTop === "crown_gather" ? "open" : activeTop;
      const patch = parsePatchText(patchRec.rawCsv, {
        name: patchRec.patch.name,
        knittingMode: activeMode,
        bottomEdge: activeBottom,
        topEdge: effTop,
      });

      const topo = generateTopology(patch, yarnRec.config);
      const resampled = resampleTopology(topo, yarnRec.config, {
        spacingRadiusScale: 0.8,
        restLengthScale: 0.9,
        cableExtraSlackPerCol: 0.11,
      });
      const built = buildYarnMesh(resampled, yarnRec.config);
      const elapsedMs = performance.now() - t0;

      stage.setYarnScene(built, patch.knittingMode, activeView);

      // Update yarn & patch metadata cards
      const ng = getNormalizedGauge(yarnRec.config);
      el("yarnColorPreview").style.background = buildSwatchCss(yarnRec.config);
      el("yarnMeta").textContent =
        `Ø ${getYarnDiameterMm(yarnRec.config).toFixed(2)}mm · ` +
        `${ng.stitches_per_10cm.toFixed(1)}目×${ng.rows_per_10cm.toFixed(1)}段/10cm · ` +
        `${yarnRec.config.color.pattern}`;

      el("patchDimBadge").textContent = `${patch.numCols}目×${patch.numRows}段`;
      const liveFirst = patch.rowLiveCounts[0];
      const liveLast = patch.rowLiveCounts[patch.rowLiveCounts.length - 1];
      const liveDesc = liveFirst === liveLast ? `各段 ${liveFirst}目` : `${liveFirst}目 → ${liveLast}目`;
      el("patchMeta").textContent =
        `${patch.knittingMode === "circular" ? "輪編み" : "平編み"} · ${liveDesc}` +
        (patch.hasShaping ? " · 増減目あり" : "");

      // Update telemetry footer
      el("telVertices").textContent = `頂点数: ${resampled.numPoints.toLocaleString()} (表示 ${built.visibleVertexCount.toLocaleString()})`;
      el("telBuildMs").textContent = `生成時間: ${elapsedMs.toFixed(1)} ms`;
      el("telYarnLen").textContent = `初期糸長: ${resampled.estimatedYarnLengthM.toFixed(2)} m`;
      el("telTriangles").textContent = `ポリゴン: ${built.triangleCount.toLocaleString()}`;
    } catch (err) {
      errorBanner.hidden = false;
      errorBanner.textContent = err instanceof Error ? err.message : String(err);
    }
  };

  yarnSelect.addEventListener("change", rebuildScene);
  patchSelect.addEventListener("change", () => {
    const rec = patches.find((p) => p.id === patchSelect.value);
    if (rec) {
      activeMode = rec.patch.knittingMode;
      activeBottom = rec.patch.bottomEdge;
      activeTop = rec.patch.topEdge;
      syncModeButtons();
    }
    rebuildScene();
  });

  el("btnModeFlat").addEventListener("click", () => {
    activeMode = "flat";
    if (activeTop === "crown_gather") activeTop = "open";
    syncModeButtons();
    rebuildScene();
  });
  el("btnModeCircular").addEventListener("click", () => {
    activeMode = "circular";
    syncModeButtons();
    rebuildScene();
  });
  el("btnBottomOpen").addEventListener("click", () => {
    activeBottom = "open";
    syncModeButtons();
    rebuildScene();
  });
  el("btnBottomCastOn").addEventListener("click", () => {
    activeBottom = "cast_on";
    syncModeButtons();
    rebuildScene();
  });
  el("btnTopOpen").addEventListener("click", () => {
    activeTop = "open";
    syncModeButtons();
    rebuildScene();
  });
  el("btnTopBindOff").addEventListener("click", () => {
    activeTop = "bind_off";
    syncModeButtons();
    rebuildScene();
  });
  el("btnTopCrown").addEventListener("click", () => {
    activeMode = "circular";
    if (activeBottom === "open") activeBottom = "cast_on";
    activeTop = "crown_gather";
    syncModeButtons();
    rebuildScene();
  });

  for (const btn of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn")) {
    btn.addEventListener("click", () => {
      const v = btn.dataset.view as CameraPresetView;
      if (!v) return;
      activeView = v;
      syncCameraButtons();
      stage.setCameraPreset(v, { animate: true });
    });
  }

  // Mobile drawer toggle
  const drawer = el<HTMLElement>("controlDrawer");
  const toggleBtn = el<HTMLButtonElement>("btnToggleDrawer");
  if (window.innerWidth <= 820) {
    drawer.classList.add("is-collapsed");
    toggleBtn.setAttribute("aria-expanded", "false");
  }
  toggleBtn.addEventListener("click", () => {
    const collapsed = drawer.classList.toggle("is-collapsed");
    toggleBtn.setAttribute("aria-expanded", String(!collapsed));
  });

  syncModeButtons();
  rebuildScene();
  void detectWebGpuBadge();
}

bootstrap();
