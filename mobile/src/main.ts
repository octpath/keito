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
  const stillViewerLayer = el<HTMLDivElement>("stillViewerLayer");
  const stillSingleWrap = el<HTMLDivElement>("stillSingleWrap");
  const stillSingleImg = el<HTMLImageElement>("stillSingleImg");
  const stillModeHint = el<HTMLDivElement>("stillModeHint");
  const stillGalleryGrid = el<HTMLDivElement>("stillGalleryGrid");
  const stillBusyBadge = el<HTMLDivElement>("stillBusyBadge");
  const modeStillBtn = el<HTMLButtonElement>("modeStillBtn");
  const mode3DBtn = el<HTMLButtonElement>("mode3DBtn");

  type StageDisplayMode = "still" | "3d";
  type StillSubView = CameraPresetView | "gallery";

  let stageMode: StageDisplayMode = "still";
  let activeView: CameraPresetView = "front";
  let stillSubView: StillSubView = "front";
  let currentKnittingMode: "flat" | "circular" = "flat";
  let activeQuality: SolverQualityPreset = savedState.quality ?? "standard";
  let activeBackendPref: SolverBackendPreference = savedState.backendPref ?? "auto";
  let activeMobileTab: "viewer" | "chart" | "yarn" = "viewer";

  // Cached soft-shadow still snapshots for the current (geometry + yarn + initial/relaxed) state
  const stillCache = new Map<
    CameraPresetView,
    { dataUrl: string; blob: Blob; width: number; height: number }
  >();
  let stillRenderSeq = 0;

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

  const viewLabelForMode = (v: CameraPresetView, mode: "flat" | "circular"): string => {
    const isCirc = mode === "circular";
    if (v === "front") return isCirc ? "正面" : "表";
    if (v === "angled") return "斜め";
    if (v === "back") return isCirc ? "背面" : "裏";
    return "真上";
  };

  const syncCameraBarForMode = (mode: "flat" | "circular") => {
    currentKnittingMode = mode;
    const isCirc = mode === "circular";
    el("camFront").textContent = isCirc ? "正面" : "表";
    el("camAngled").textContent = "斜め";
    el("camBack").textContent = isCirc ? "背面" : "裏";
    el("camTop").hidden = !isCirc;
    if (!isCirc && activeView === "top") activeView = "front";
    if (!isCirc && stillSubView === "top") stillSubView = "front";

    modeStillBtn.classList.toggle("is-active", stageMode === "still");
    mode3DBtn.classList.toggle("is-active", stageMode === "3d");
    const activePillKey = stageMode === "still" ? stillSubView : activeView;
    for (const btn of document.querySelectorAll<HTMLButtonElement>(
      "#cameraPresetBar .cam-btn[data-view]",
    )) {
      btn.classList.toggle("is-active", btn.dataset.view === activePillKey);
    }
  };

  const invalidateStillCache = () => {
    stillCache.clear();
  };

  const enterLive3DView = () => {
    stillViewerLayer.hidden = true;
    stillBusyBadge.hidden = true;
    stage.setLiveRendering(true);
  };

  const getOrRenderStill = async (
    v: CameraPresetView,
    galleryThumb = false,
  ): Promise<{ dataUrl: string; blob: Blob; width: number; height: number }> => {
    const existing = stillCache.get(v);
    if (existing) return existing;
    const res = await stage.renderSoftShadowStill(v, {
      width: galleryThumb ? 640 : undefined,
      height: galleryThumb ? 480 : undefined,
      samples: galleryThumb ? 12 : 14,
      format: "image/png",
    });
    const entry = { dataUrl: res.dataUrl, blob: res.blob, width: res.width, height: res.height };
    if (!galleryThumb) {
      stillCache.set(v, entry);
    }
    return entry;
  };

  const refreshStillOverlay = async () => {
    if (stageMode !== "still" || isRelaxing || !currentBuilt) {
      enterLive3DView();
      return;
    }
    const myStillSeq = ++stillRenderSeq;
    stillViewerLayer.hidden = false;
    stillBusyBadge.hidden = false;
    syncCameraBarForMode(currentKnittingMode);

    // Yield one frame so the busy badge paints cleanly before GPU accumulation
    await new Promise<void>((r) => requestAnimationFrame(() => r()));
    if (myStillSeq !== stillRenderSeq || stageMode !== "still" || isRelaxing) return;

    try {
      if (stillSubView === "gallery") {
        stillSingleWrap.hidden = true;
        stillGalleryGrid.hidden = false;
        const views: CameraPresetView[] =
          currentKnittingMode === "circular"
            ? ["front", "angled", "back", "top"]
            : ["front", "angled", "back"];

        stillGalleryGrid.innerHTML = "";
        for (const v of views) {
          if (myStillSeq !== stillRenderSeq || stageMode !== "still" || isRelaxing) return;
          const entry = stillCache.get(v) ?? (await getOrRenderStill(v, false));
          if (myStillSeq !== stillRenderSeq || stageMode !== "still" || isRelaxing) return;

          const fig = document.createElement("figure");
          fig.className = "still-card";
          fig.dataset.stillView = v;
          const cap = document.createElement("figcaption");
          cap.textContent = viewLabelForMode(v, currentKnittingMode);
          const hint = document.createElement("span");
          hint.className = "sub-label";
          hint.textContent = "タップで拡大";
          cap.appendChild(hint);
          const img = document.createElement("img");
          img.src = entry.dataUrl;
          img.alt = `${viewLabelForMode(v, currentKnittingMode)} 静止プレビュー`;
          fig.append(cap, img);
          fig.addEventListener("click", () => {
            activeView = v;
            stillSubView = v;
            void refreshStillOverlay();
          });
          stillGalleryGrid.appendChild(fig);
        }
      } else {
        stillGalleryGrid.hidden = true;
        stillSingleWrap.hidden = false;
        const v = stillSubView;
        const entry = await getOrRenderStill(v, false);
        if (myStillSeq !== stillRenderSeq || stageMode !== "still" || isRelaxing) return;
        stillSingleImg.src = entry.dataUrl;
        stillSingleImg.alt = `${viewLabelForMode(v, currentKnittingMode)} 静止プレビュー`;
        const initTag = showingInitial ? "（初期形状）" : "";
        stillModeHint.textContent = `${viewLabelForMode(v, currentKnittingMode)}${initTag} · 静止表示（誤回転なし）`;
      }
      stage.setLiveRendering(false);
    } finally {
      if (myStillSeq === stillRenderSeq) {
        stillBusyBadge.hidden = true;
      }
    }
  };

  const buildGalleryCompositeBlob = async (): Promise<Blob> => {
    const views: CameraPresetView[] =
      currentKnittingMode === "circular"
        ? ["front", "angled", "back", "top"]
        : ["front", "angled", "back"];
    const entries: Array<{ view: CameraPresetView; img: HTMLImageElement }> = [];
    for (const v of views) {
      const entry = stillCache.get(v) ?? (await getOrRenderStill(v, false));
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(new Error("一覧画像の合成に失敗しました。"));
        im.src = entry.dataUrl;
      });
      entries.push({ view: v, img });
    }
    const cols = views.length === 4 ? 2 : 3;
    const rows = Math.ceil(views.length / cols);
    const tileW = 640;
    const tileH = 520;
    const capH = 34;
    const pad = 16;
    const c = document.createElement("canvas");
    c.width = cols * tileW + (cols + 1) * pad;
    c.height = rows * (tileH + capH) + (rows + 1) * pad;
    const ctx = c.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D context unavailable");
    ctx.fillStyle = "#686b70";
    ctx.fillRect(0, 0, c.width, c.height);

    entries.forEach(({ view, img }, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const x = pad + col * (tileW + pad);
      const y = pad + row * (tileH + capH + pad);
      ctx.fillStyle = "rgba(20, 24, 32, 0.78)";
      ctx.fillRect(x, y, tileW, capH);
      ctx.fillStyle = "#eef2f9";
      ctx.font = "bold 16px sans-serif";
      ctx.fillText(viewLabelForMode(view, currentKnittingMode), x + 12, y + 22);
      const scale = Math.min(tileW / img.width, tileH / img.height);
      const dw = img.width * scale;
      const dh = img.height * scale;
      ctx.drawImage(img, x + (tileW - dw) * 0.5, y + capH + (tileH - dh) * 0.5, dw, dh);
    });

    return await new Promise<Blob>((resolve, reject) => {
      c.toBlob(
        (b) => (b ? resolve(b) : reject(new Error("一覧PNGの生成に失敗しました。"))),
        "image/png",
      );
    });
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
        invalidateStillCache();
        if (stageMode === "still") {
          void refreshStillOverlay();
        }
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
        invalidateStillCache();
        if (stageMode === "still") {
          void refreshStillOverlay();
        }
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
        invalidateStillCache();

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
        if (stageMode === "still") {
          void refreshStillOverlay();
        } else {
          enterLive3DView();
        }
        return;
      }

      // Cache MISS: display live 3D animation while solving, then switch back to Still if selected
      enterLive3DView();
      invalidateStillCache();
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
      invalidateStillCache();
      if (stageMode === "still") {
        void refreshStillOverlay();
      }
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
      if (!tab) return;
      workspaceRoot.dataset.activeSplitTab = tab;
      for (const b of document.querySelectorAll<HTMLButtonElement>("[data-split-tab]")) {
        b.classList.toggle("is-active", b.dataset.splitTab === tab);
      }
      if (!isSplitDesktop()) {
        setMobileTab(tab);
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
    invalidateStillCache();
    if (stageMode === "still") {
      void refreshStillOverlay();
    }
  });

  // Stage mode toggle (Still vs interactive 3D)
  modeStillBtn.addEventListener("click", () => {
    stageMode = "still";
    if (stillSubView === "top" && currentKnittingMode !== "circular") {
      stillSubView = "front";
    }
    syncCameraBarForMode(currentKnittingMode);
    if (!isRelaxing && currentBuilt) {
      void refreshStillOverlay();
    }
  });

  mode3DBtn.addEventListener("click", () => {
    stageMode = "3d";
    if (stillSubView !== "gallery") {
      activeView = stillSubView;
    }
    syncCameraBarForMode(currentKnittingMode);
    enterLive3DView();
    stage.setCameraPreset(activeView, { animate: false });
  });

  // Camera presets & Gallery & Snapshot
  for (const btn of document.querySelectorAll<HTMLButtonElement>(
    "#cameraPresetBar .cam-btn[data-view]",
  )) {
    btn.addEventListener("click", () => {
      const v = btn.dataset.view as StillSubView;
      if (!v) return;
      if (v === "gallery") {
        stageMode = "still";
        stillSubView = "gallery";
        syncCameraBarForMode(currentKnittingMode);
        if (!isRelaxing && currentBuilt) {
          void refreshStillOverlay();
        }
        return;
      }
      activeView = v;
      stillSubView = v;
      syncCameraBarForMode(currentKnittingMode);
      if (stageMode === "still" && !isRelaxing && currentBuilt) {
        void refreshStillOverlay();
      } else {
        stage.setCameraPreset(v, { animate: true });
      }
    });
  }

  btnSnapshot.addEventListener("click", async () => {
    const orig = btnSnapshot.textContent;
    btnSnapshot.disabled = true;
    btnSnapshot.textContent = "📷...";
    try {
      let blob: Blob;
      let suffix: string;
      if (stageMode === "still" && stillSubView === "gallery") {
        blob = await buildGalleryCompositeBlob();
        suffix = "gallery";
      } else if (stageMode === "still") {
        const res = await stage.renderSoftShadowStill(activeView, {
          width: 1440,
          height: 1080,
          samples: 14,
          format: "image/png",
        });
        blob = res.blob;
        suffix = activeView;
      } else {
        blob = await stage.captureSnapshot({ format: "image/png", scale: 1.5 });
        suffix = `3d_${activeView}`;
      }
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const pId = chartEditor.getCurrentRecordMeta().id || "chart";
      const yId = yarnEditor.getCurrentRecordId() || "yarn";
      a.download = `keito_${pId}_${yId}_${suffix}.png`;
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

  const { yarnId: initYarnId, patchId: initPatchId } =
    await library.resolveAndMigrateInitialSelection();
  await yarnEditor.loadRecordById(initYarnId);
  await chartEditor.loadRecordById(initPatchId);
}

void bootstrap();
