/**
 * KEITO-Mobile Phase M4 Entrypoint:
 * - Responsive shell: Phone bottom-nav 3-tab (< 960px) <-> iPad Landscape / Desktop 2-pane split (>= 960px)
 * - Touch-native pure-vector JIS Chart Editor with Knit-Along row tracker & 3 mistake-proof modes
 * - 4-Card Exclusive 3-Mode Yarn Library Editor with real-time single-strand preview & 1-cycle gradient preview
 * - Offline IndexedDB persistence + desktop-compatible YAML / CSV / SVG Sheet / PNG Snapshot I/O
 * - Dual-backend physics solver (WebGPU WGSL Compute / CPU Worker) + 2-layer mohair halo + 0ms LRU cache
 * - Offline-first PWA Service Worker registration
 */

import "./styles.css";
import {
  computeVisibleYarnLengthM,
  preparePatchPhysics,
  QUALITY_ITERATIONS,
  SolverManager,
  type Patch,
  type PreparedPatchPhysics,
  type SolverBackendKind,
  type SolverBackendPreference,
  type SolverQualityPreset,
  type YarnConfig,
} from "./core/index.ts";
import { KeitoLibraryService } from "./storage/library.ts";
import { mountChartEditor } from "./ui/chartEditor.ts";
import { mountYarnEditor } from "./ui/yarnEditor.ts";
import { buildFuzzFibersMesh, type BuiltFuzzFibers } from "./viewer/fuzzFibers.ts";
import { YarnStage, type CameraPresetView } from "./viewer/YarnStage.ts";
import { buildYarnMesh, type BuiltYarnScene } from "./viewer/yarnMeshBuilder.ts";

function el<T extends HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing DOM element #${id}`);
  return node as T;
}

function formatBackendLabel(kind: SolverBackendKind): string {
  if (kind === "webgpu") return "WebGPU";
  if (kind === "cpu-worker") return "CPU Worker";
  return "初期形状";
}

function registerOfflineServiceWorker(): void {
  if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) return;
  if (import.meta.env.DEV) return;
  window.addEventListener("load", () => {
    navigator.serviceWorker
      .register("./sw.js", { scope: "./" })
      .then((reg) => {
        reg.addEventListener("updatefound", () => {
          const nw = reg.installing;
          if (!nw) return;
          nw.addEventListener("statechange", () => {
            if (nw.state === "installed" && navigator.serviceWorker.controller) {
              nw.postMessage({ type: "SKIP_WAITING" });
            }
          });
        });
      })
      .catch(() => {
        // Ignore SW errors in restricted environments
      });
  });
}

async function bootstrap(): Promise<void> {
  registerOfflineServiceWorker();

  const library = new KeitoLibraryService();
  const solverManager = new SolverManager(24);
  const savedState = await library.getAppState();

  const workspaceRoot = el<HTMLDivElement>("workspaceRoot");
  const btnHeaderSync3D = el<HTMLButtonElement>("btnHeaderSync3D");
  const bnavViewerDot = el<HTMLSpanElement>("bnavViewerDot");
  const backendSelect = el<HTMLSelectElement>("backendSelect");
  const btnRelaxToggle = el<HTMLButtonElement>("btnRelaxToggle");
  const btnCompareToggle = el<HTMLButtonElement>("btnCompareToggle");
  const btnSnapshot = el<HTMLButtonElement>("btnSnapshot");
  const progressFill = el<HTMLDivElement>("solverProgressFill");
  const progressText = el<HTMLDivElement>("solverProgressText");
  const cacheStatusBadge = el<HTMLSpanElement>("cacheStatusBadge");
  const phaseBadge = el<HTMLSpanElement>("phaseBadge");
  const errorBanner = el<HTMLDivElement>("errorBanner");
  const gradCycleBanner = el<HTMLDivElement>("gradCycleBanner");
  const gradCycleBannerText = el<HTMLSpanElement>("gradCycleBannerText");
  const btnExitGradCycle = el<HTMLButtonElement>("btnExitGradCycle");

  const stage = new YarnStage(el<HTMLDivElement>("stageCanvasHost"));

  let activeView: CameraPresetView = "angled";
  let activeQuality: SolverQualityPreset = savedState.quality ?? "standard";
  let activeBackendPref: SolverBackendPreference = savedState.backendPref ?? "auto";
  let activeMobileTab: "viewer" | "chart" | "yarn" = "viewer";

  // Live 3D simulation state
  let currentPrepared: PreparedPatchPhysics | null = null;
  let currentBuilt: BuiltYarnScene | null = null;
  let currentFuzz: BuiltFuzzFibers | null = null;
  let currentCacheKey: string | null = null;
  let currentInitialPositions: Float32Array | null = null;
  let currentRelaxedPositions: Float32Array | null = null;
  let currentEstimatedYarnLengthM = 0;
  let showingInitial = false;
  let isRelaxing = false;
  let pending3DUpdate = false;
  let activeAbortController: AbortController | null = null;
  let runSeq = 0;

  // Temporary 1-cycle gradient override (never mutates user's active chart or yarn!)
  let tempGradientPreview: { yarn: YarnConfig; patch: Patch; summaryLabel: string } | null = null;

  const isSplitDesktop = () => window.innerWidth >= 960;

  const mark3DPending = (pending: boolean) => {
    pending3DUpdate = pending;
    btnHeaderSync3D.hidden = !pending;
    bnavViewerDot.hidden = !pending;
  };

  const syncCameraBarForMode = (mode: "flat" | "circular") => {
    const isCirc = mode === "circular";
    el("camFront").textContent = isCirc ? "正面" : "表";
    el("camAngled").textContent = "斜め";
    el("camBack").textContent = isCirc ? "背面" : "裏";
    el("camTop").hidden = !isCirc;
    if (!isCirc && activeView === "top") activeView = "angled";
    for (const btn of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn[data-view]")) {
      btn.classList.toggle("is-active", btn.dataset.view === activeView);
    }
  };

  const updateCompareButton = () => {
    const hasRelaxed = currentRelaxedPositions !== null;
    btnCompareToggle.disabled = !hasRelaxed || isRelaxing;
    btnCompareToggle.classList.toggle("is-initial", showingInitial && hasRelaxed);
    btnCompareToggle.textContent = showingInitial ? "初期表示中" : "初期⇄緩和";
  };

  const updateRelaxButton = () => {
    btnRelaxToggle.classList.toggle("is-running", isRelaxing);
    btnRelaxToggle.textContent = isRelaxing ? "⏸ 停止" : "▶ 再緩和";
  };

  const syncQualityButtons = () => {
    el("btnQualFast").classList.toggle("is-active", activeQuality === "fast");
    el("btnQualStd").classList.toggle("is-active", activeQuality === "standard");
    el("btnQualHigh").classList.toggle("is-active", activeQuality === "high");
    backendSelect.value = activeBackendPref;
  };

  const cancelActiveRelaxation = () => {
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    isRelaxing = false;
    updateRelaxButton();
    updateCompareButton();
  };

  let activePatchRef: Patch | null = null;
  let activeYarnRef: YarnConfig | null = null;

  // Forward declarations filled once editors mount
  let run3DRelaxation = async (_opts?: { bypassCache?: boolean; preserveCamera?: boolean }) => {};

  const chartEditor = mountChartEditor(el("paneChart"), library, {
    getActiveYarn: () => yarnEditor.getCurrentYarn(),
    getEstimatedYarnLengthM: () => currentEstimatedYarnLengthM,
    onPatchChanged(patch, meta) {
      activePatchRef = patch;
      if (tempGradientPreview) {
        tempGradientPreview = null;
        gradCycleBanner.hidden = true;
      }
      if (meta.id) {
        void library.updateAppState({ lastPatchId: meta.id });
      }
      if (isSplitDesktop() || activeMobileTab === "viewer") {
        // On desktop split, debounce/trigger only on load or explicit preview; mark pending if dirty
        if (!meta.dirty) {
          void run3DRelaxation();
        } else {
          mark3DPending(true);
        }
      } else {
        mark3DPending(true);
      }
    },
    onRequest3DPreview() {
      tempGradientPreview = null;
      gradCycleBanner.hidden = true;
      if (!isSplitDesktop()) setMobileTab("viewer");
      void run3DRelaxation();
    },
  });

  const yarnEditor = mountYarnEditor(el("paneYarn"), library, {
    onYarnChanged(yarn, meta) {
      activeYarnRef = yarn;
      if (meta.id && !meta.dirty) {
        void library.updateAppState({ lastYarnId: meta.id });
      }
      if (!activePatchRef) return;

      // Instant 0ms live re-skinning when physicsCacheKey matches the live 3D mesh!
      const targetPatch = tempGradientPreview ? tempGradientPreview.patch : activePatchRef;
      const prepared = preparePatchPhysics(targetPatch, yarn, activeQuality);
      if (
        currentBuilt &&
        currentPrepared &&
        currentCacheKey === prepared.cacheKey &&
        currentRelaxedPositions &&
        !isRelaxing &&
        (isSplitDesktop() || activeMobileTab === "viewer")
      ) {
        const activePts = showingInitial && currentInitialPositions ? currentInitialPositions : currentRelaxedPositions;
        currentBuilt.updateYarnAppearance(yarn, activePts);
        stage.updateHaloYarn(yarn);
        const nextFuzz = buildFuzzFibersMesh(
          currentPrepared.resampled,
          activePts,
          yarn,
          currentBuilt.anchorCenter,
          activeQuality,
        );
        currentFuzz = nextFuzz;
        stage.setFuzzFibers(nextFuzz);
        cacheStatusBadge.textContent = "0ms着せ替え";
        cacheStatusBadge.className = "pill pill-ok";
        mark3DPending(false);
        return;
      }

      if (!meta.dirty && (isSplitDesktop() || activeMobileTab === "viewer")) {
        void run3DRelaxation();
      } else {
        mark3DPending(true);
      }
    },
    onRequest3DPreview() {
      tempGradientPreview = null;
      gradCycleBanner.hidden = true;
      if (!isSplitDesktop()) setMobileTab("viewer");
      void run3DRelaxation();
    },
    onRequestGradientCyclePreview(previewYarn, previewPatch, summaryLabel) {
      tempGradientPreview = { yarn: previewYarn, patch: previewPatch, summaryLabel };
      gradCycleBanner.hidden = false;
      gradCycleBannerText.textContent = `段染め1サイクル確認: ${summaryLabel}`;
      if (!isSplitDesktop()) setMobileTab("viewer");
      void run3DRelaxation();
    },
  });

  run3DRelaxation = async (options = {}) => {
    const yarn = tempGradientPreview ? tempGradientPreview.yarn : activeYarnRef ?? yarnEditor.getCurrentYarn();
    const patch = tempGradientPreview ? tempGradientPreview.patch : activePatchRef ?? chartEditor.getCurrentPatch();
    if (!yarn || !patch) return;

    mark3DPending(false);
    cancelActiveRelaxation();
    const mySeq = ++runSeq;
    errorBanner.hidden = true;
    errorBanner.textContent = "";

    try {
      const t0 = performance.now();
      const prepared = preparePatchPhysics(patch, yarn, activeQuality);
      syncCameraBarForMode(patch.knittingMode);

      // Check physics LRU cache FIRST for instant 0ms re-skinning
      const cached = !options.bypassCache ? solverManager.getCached(prepared.cacheKey) : undefined;
      if (
        cached &&
        currentBuilt &&
        currentPrepared &&
        currentCacheKey === prepared.cacheKey &&
        currentRelaxedPositions &&
        cached.positions.length === currentRelaxedPositions.length
      ) {
        const activePts = showingInitial && currentInitialPositions ? currentInitialPositions : cached.positions;
        currentBuilt.updateYarnAppearance(yarn, activePts);
        stage.updateHaloYarn(yarn);
        const fuzz = buildFuzzFibersMesh(
          currentPrepared.resampled,
          activePts,
          yarn,
          currentBuilt.anchorCenter,
          activeQuality,
        );
        currentFuzz = fuzz;
        stage.setFuzzFibers(fuzz);
        currentEstimatedYarnLengthM = cached.estimatedYarnLengthM;
        cacheStatusBadge.textContent = "0ms着せ替え";
        cacheStatusBadge.className = "pill pill-ok";
        phaseBadge.textContent = "0ms 着せ替え済み";
        el("telYarnLen").textContent = `実測糸長: ${cached.estimatedYarnLengthM.toFixed(2)}m`;
        el("telBuildMs").textContent = `時間: ${(performance.now() - t0).toFixed(1)}ms`;
        return;
      }

      currentPrepared = prepared;
      currentCacheKey = prepared.cacheKey;
      const resampled = prepared.resampled;
      const initPts = new Float32Array(resampled.numPoints * 3);
      for (let i = 0; i < initPts.length; i++) initPts[i] = resampled.points[i];
      currentInitialPositions = initPts;
      showingInitial = false;

      if (cached && cached.positions.length === initPts.length) {
        currentRelaxedPositions = cached.positions;
        currentEstimatedYarnLengthM = cached.estimatedYarnLengthM;
        const built = buildYarnMesh(resampled, yarn, { overridePositions: cached.positions });
        const fuzz = buildFuzzFibersMesh(resampled, cached.positions, yarn, built.anchorCenter, activeQuality);
        currentBuilt = built;
        currentFuzz = fuzz;
        stage.setYarnScene(built, yarn, patch.knittingMode, activeView, {
          fuzz,
          preserveCamera: options.preserveCamera,
        });

        const totalSteps = QUALITY_ITERATIONS[activeQuality];
        progressFill.style.width = "100%";
        progressText.textContent = `Step ${cached.iterations}/${totalSteps} · キャッシュ即適用 · ${cached.estimatedYarnLengthM.toFixed(2)}m`;
        cacheStatusBadge.textContent = "キャッシュHIT";
        cacheStatusBadge.className = "pill pill-ok";
        phaseBadge.textContent = `緩和済み (${formatBackendLabel(cached.backend as SolverBackendKind)})`;
        el("telVertices").textContent = `頂点: ${resampled.numPoints.toLocaleString()}`;
        el("telYarnLen").textContent = `実測糸長: ${cached.estimatedYarnLengthM.toFixed(2)}m`;
        el("telBuildMs").textContent = `時間: ${(performance.now() - t0).toFixed(1)}ms`;
        updateRelaxButton();
        updateCompareButton();
        return;
      }

      // Cache MISS: display initial geometry + live blurred halo, run solver & animate in-place
      currentRelaxedPositions = null;
      currentEstimatedYarnLengthM = resampled.estimatedYarnLengthM;
      const built = buildYarnMesh(resampled, yarn);
      currentBuilt = built;
      currentFuzz = null;
      stage.setYarnScene(built, yarn, patch.knittingMode, activeView, {
        fuzz: null,
        preserveCamera: options.preserveCamera,
      });

      el("telVertices").textContent = `頂点: ${resampled.numPoints.toLocaleString()}`;
      el("telYarnLen").textContent = `実測糸長: ${resampled.estimatedYarnLengthM.toFixed(2)}m`;
      el("telBuildMs").textContent = `生成: ${(performance.now() - t0).toFixed(0)}ms`;

      const totalSteps = prepared.resolvedConfig.iterations;
      progressFill.style.width = "0%";
      progressText.textContent = `Step 0/${totalSteps} · 計算開始...`;
      cacheStatusBadge.textContent = "計算中...";
      cacheStatusBadge.className = "pill pill-warn";
      phaseBadge.textContent = "物理緩和中...";

      const ac = new AbortController();
      activeAbortController = ac;
      isRelaxing = true;
      updateRelaxButton();
      updateCompareButton();

      const { result } = await solverManager.relaxPrepared(prepared, yarn, {
        preference: activeBackendPref,
        quality: activeQuality,
        snapshotInterval: 10,
        signal: ac.signal,
        bypassCache: options.bypassCache,
        onProgress: (ev) => {
          if (mySeq !== runSeq || !currentBuilt) return;
          if (ev.snapshotPositions) {
            currentBuilt.updatePositions(ev.snapshotPositions);
          }
          currentEstimatedYarnLengthM = ev.estimatedYarnLengthM;
          progressFill.style.width = `${(ev.progress * 100).toFixed(1)}%`;
          progressText.textContent =
            `Step ${ev.step}/${ev.totalSteps} · ${ev.msPerStep.toFixed(1)}ms/step · ${ev.estimatedYarnLengthM.toFixed(2)}m`;
          el("telYarnLen").textContent = `実測糸長: ${ev.estimatedYarnLengthM.toFixed(2)}m`;
        },
      });

      if (mySeq !== runSeq) return;
      isRelaxing = false;
      activeAbortController = null;

      if (result.cancelled) {
        cacheStatusBadge.textContent = "停止";
        cacheStatusBadge.className = "pill pill-muted";
        phaseBadge.textContent = "緩和停止";
        updateRelaxButton();
        updateCompareButton();
        return;
      }

      currentRelaxedPositions = result.positions;
      currentEstimatedYarnLengthM = result.estimatedYarnLengthM;
      if (currentBuilt) {
        currentBuilt.updatePositions(result.positions);
        currentBuilt.updateYarnAppearance(yarn, result.positions);
        const fuzz = buildFuzzFibersMesh(resampled, result.positions, yarn, currentBuilt.anchorCenter, activeQuality);
        currentFuzz = fuzz;
        stage.setFuzzFibers(fuzz);
      }

      const msPerStep = result.iterations > 0 ? result.elapsedMs / result.iterations : 0;
      progressFill.style.width = "100%";
      progressText.textContent =
        `Step ${result.iterations}/${totalSteps} · ${msPerStep.toFixed(1)}ms/step · ${result.estimatedYarnLengthM.toFixed(2)}m`;
      cacheStatusBadge.textContent = `${(result.elapsedMs / 1000).toFixed(2)}s`;
      cacheStatusBadge.className = "pill pill-ok";
      phaseBadge.textContent = `緩和済み (${formatBackendLabel(result.backend)})`;
      el("telBuildMs").textContent = `緩和: ${(result.elapsedMs / 1000).toFixed(2)}s`;
      el("telYarnLen").textContent = `実測糸長: ${result.estimatedYarnLengthM.toFixed(2)}m`;

      updateRelaxButton();
      updateCompareButton();
    } catch (err) {
      if (mySeq !== runSeq) return;
      isRelaxing = false;
      activeAbortController = null;
      updateRelaxButton();
      updateCompareButton();
      errorBanner.hidden = false;
      errorBanner.textContent = err instanceof Error ? err.message : String(err);
    }
  };

  // Tab navigation (Phone bottom nav + Desktop split editor tabs)
  const setMobileTab = (tab: "viewer" | "chart" | "yarn") => {
    activeMobileTab = tab;
    workspaceRoot.dataset.activeMobileTab = tab;
    for (const btn of document.querySelectorAll<HTMLButtonElement>(".bnav-btn")) {
      btn.classList.toggle("is-active", btn.dataset.mobileTab === tab);
    }
    if (tab === "viewer" && pending3DUpdate) {
      void run3DRelaxation();
    }
  };

  for (const btn of document.querySelectorAll<HTMLButtonElement>(".bnav-btn")) {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.mobileTab as "viewer" | "chart" | "yarn";
      if (tab) setMobileTab(tab);
    });
  }

  for (const btn of document.querySelectorAll<HTMLButtonElement>("[data-split-tab]")) {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.splitTab as "chart" | "yarn";
      workspaceRoot.dataset.activeSplitTab = tab;
      for (const b of document.querySelectorAll<HTMLButtonElement>("[data-split-tab]")) {
        b.classList.toggle("is-active", b.dataset.splitTab === tab);
      }
    });
  }

  btnHeaderSync3D.addEventListener("click", () => {
    if (!isSplitDesktop()) setMobileTab("viewer");
    void run3DRelaxation();
  });

  btnExitGradCycle.addEventListener("click", () => {
    tempGradientPreview = null;
    gradCycleBanner.hidden = true;
    void run3DRelaxation();
  });

  // Solver controls
  backendSelect.addEventListener("change", () => {
    activeBackendPref = backendSelect.value as SolverBackendPreference;
    void library.updateAppState({ backendPref: activeBackendPref });
    void run3DRelaxation({ bypassCache: true });
  });

  const setQuality = (q: SolverQualityPreset) => {
    activeQuality = q;
    syncQualityButtons();
    void library.updateAppState({ quality: q });
    void run3DRelaxation();
  };
  el("btnQualFast").addEventListener("click", () => setQuality("fast"));
  el("btnQualStd").addEventListener("click", () => setQuality("standard"));
  el("btnQualHigh").addEventListener("click", () => setQuality("high"));

  btnRelaxToggle.addEventListener("click", () => {
    if (isRelaxing) cancelActiveRelaxation();
    else void run3DRelaxation({ bypassCache: true });
  });

  btnCompareToggle.addEventListener("click", () => {
    if (!currentBuilt || !currentInitialPositions || !currentRelaxedPositions || !currentPrepared) return;
    showingInitial = !showingInitial;
    const pts = showingInitial ? currentInitialPositions : currentRelaxedPositions;
    currentBuilt.updatePositions(pts);
    const curY = tempGradientPreview ? tempGradientPreview.yarn : yarnEditor.getCurrentYarn();
    if (currentFuzz) {
      currentFuzz.updateFromPositions(pts, currentBuilt.anchorCenter, curY);
    }
    const lenM = computeVisibleYarnLengthM(pts, currentPrepared.resampled.isDummy);
    el("telYarnLen").textContent = `${showingInitial ? "初期糸長" : "実測糸長"}: ${lenM.toFixed(2)}m`;
    updateCompareButton();
  });

  // Camera presets & snapshot
  for (const btn of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn[data-view]")) {
    btn.addEventListener("click", () => {
      const v = btn.dataset.view as CameraPresetView;
      if (!v) return;
      activeView = v;
      for (const b of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn[data-view]")) {
        b.classList.toggle("is-active", b.dataset.view === activeView);
      }
      stage.setCameraPreset(v, { animate: true });
    });
  }

  btnSnapshot.addEventListener("click", async () => {
    const orig = btnSnapshot.textContent;
    btnSnapshot.disabled = true;
    btnSnapshot.textContent = "📷...";
    try {
      const blob = await stage.captureSnapshot({ format: "image/png", scale: 1.5 });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const pId = chartEditor.getCurrentRecordMeta().id || "chart";
      const yId = yarnEditor.getCurrentRecordId() || "yarn";
      a.download = `keito_${pId}_${yId}_${activeView}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
    } catch (err) {
      errorBanner.hidden = false;
      errorBanner.textContent = err instanceof Error ? err.message : String(err);
    } finally {
      btnSnapshot.disabled = false;
      btnSnapshot.textContent = orig;
    }
  });

  void solverManager.detectWebGpu().then((ok) => {
    const badge = el<HTMLSpanElement>("webgpuBadge");
    if (ok) {
      badge.textContent = "WebGPU: 対応";
      badge.className = "pill pill-ok";
    } else {
      badge.textContent = "WebGPU: 非対応";
      badge.className = "pill pill-warn";
    }
  });

  // Load initial libraries & restore last opened yarn/patch cleanly
  syncQualityButtons();
  updateRelaxButton();
  updateCompareButton();
  if (typeof savedState.dimCompletedRows === "boolean") {
    chartEditor.setDimCompletedRows(savedState.dimCompletedRows);
  }

  await yarnEditor.refreshLibraryList();
  await chartEditor.refreshLibraryList();

  const DEFAULT_YARN_ID = "undyed_heather_bulky";
  const DEFAULT_PATCH_ID = "aran_twin_cables_14x10";
  const initYarnId = savedState.lastYarnId ?? DEFAULT_YARN_ID;
  const initPatchId = savedState.lastPatchId ?? DEFAULT_PATCH_ID;
  await yarnEditor.loadRecordById(initYarnId);
  await chartEditor.loadRecordById(initPatchId);
}

void bootstrap();
