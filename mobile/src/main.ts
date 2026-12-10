/**
 * KEITO-Mobile Phase M3 Entrypoint:
 * - Single-source-of-truth presets from `../examples/` via `virtual:keito-presets`
 * - Pure-TypeScript 3D topology + resampling + PyTorch-free analytical-gradient physics solver
 * - Procedural real-scale (mm) PBR yarn shader (ply grooves, melange/tweed/Oklab gradient, dark-safe sheen)
 * - 2-layer brushed mohair halo (half-res Gaussian blur behind knit + instanced tangent stray fibers)
 * - Real-time Canvas 2D single-strand preview + on-demand high-res image snapshot capture
 */

import "./styles.css";
import {
  computeVisibleYarnLengthM,
  getEffectiveCycleLengthM,
  getEffectiveGradientStops,
  getNormalizedGauge,
  getYarnDiameterMm,
  loadPresetPatches,
  loadPresetYarns,
  parsePatchText,
  preparePatchPhysics,
  QUALITY_ITERATIONS,
  SolverManager,
  type BottomEdgeMode,
  type KnittingMode,
  type PreparedPatchPhysics,
  type PresetPatchEntry,
  type PresetYarnEntry,
  type SolverBackendKind,
  type SolverBackendPreference,
  type SolverQualityPreset,
  type TopEdgeMode,
  type YarnConfig,
} from "./core/index.ts";
import { buildFuzzFibersMesh, type BuiltFuzzFibers } from "./viewer/fuzzFibers.ts";
import { isHaloActive } from "./viewer/haloComposer.ts";
import { renderStrandPreview } from "./viewer/strandPreview.ts";
import { YarnStage, type CameraPresetView } from "./viewer/YarnStage.ts";
import { buildYarnMesh, type BuiltYarnScene } from "./viewer/yarnMeshBuilder.ts";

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

function formatBackendLabel(kind: SolverBackendKind): string {
  if (kind === "webgpu") return "WebGPU";
  if (kind === "cpu-worker") return "CPU Worker";
  return "初期形状";
}

function bootstrap(): void {
  const yarns: PresetYarnEntry[] = loadPresetYarns();
  const patches: PresetPatchEntry[] = loadPresetPatches();
  const solverManager = new SolverManager(24);

  const yarnSelect = el<HTMLSelectElement>("yarnSelect");
  const patchSelect = el<HTMLSelectElement>("patchSelect");
  const backendSelect = el<HTMLSelectElement>("backendSelect");
  const btnRelaxToggle = el<HTMLButtonElement>("btnRelaxToggle");
  const btnCompareToggle = el<HTMLButtonElement>("btnCompareToggle");
  const btnSnapshot = el<HTMLButtonElement>("btnSnapshot");
  const strandCanvas = el<HTMLCanvasElement>("strandPreviewCanvas");
  const strandMeta = el<HTMLSpanElement>("strandPreviewMeta");
  const progressFill = el<HTMLDivElement>("solverProgressFill");
  const progressText = el<HTMLDivElement>("solverProgressText");
  const cacheStatusBadge = el<HTMLSpanElement>("cacheStatusBadge");
  const activeBackendBadge = el<HTMLSpanElement>("activeBackendBadge");
  const phaseBadge = el<HTMLSpanElement>("phaseBadge");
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
  let activeQuality: SolverQualityPreset = "standard";
  let activeBackendPref: SolverBackendPreference = "auto";

  // Live scene & relaxation state
  let currentPrepared: PreparedPatchPhysics | null = null;
  let currentBuilt: BuiltYarnScene | null = null;
  let currentFuzz: BuiltFuzzFibers | null = null;
  let currentCacheKey: string | null = null;
  let currentYarnConfig: YarnConfig | null = null;
  let currentInitialPositions: Float32Array | null = null;
  let currentRelaxedPositions: Float32Array | null = null;
  let showingInitial = false;
  let isRelaxing = false;
  let activeAbortController: AbortController | null = null;
  let runSeq = 0;

  const updateCompareButton = () => {
    const hasRelaxed = currentRelaxedPositions !== null;
    btnCompareToggle.disabled = !hasRelaxed || isRelaxing;
    btnCompareToggle.classList.toggle("is-initial", showingInitial && hasRelaxed);
    btnCompareToggle.textContent = showingInitial ? "表示: 初期形状 → 緩和後へ" : "表示: 緩和後 → 初期へ";
  };

  const updateRelaxButton = () => {
    btnRelaxToggle.classList.toggle("is-running", isRelaxing);
    btnRelaxToggle.textContent = isRelaxing ? "⏸ 停止" : "▶ 再緩和";
  };

  const refreshStrandPreview = (yarn: YarnConfig) => {
    const metrics = renderStrandPreview(strandCanvas, yarn, { spanMm: 54.0 });
    const haloTag = isHaloActive(yarn) ? "2層起毛" : "クリア";
    strandMeta.textContent = `${haloTag} · ${metrics.elapsedMs.toFixed(0)}ms`;
  };

  const syncModeButtons = () => {
    el("btnModeFlat").classList.toggle("is-active", activeMode === "flat");
    el("btnModeCircular").classList.toggle("is-active", activeMode === "circular");
    el("btnBottomOpen").classList.toggle("is-active", activeBottom === "open");
    el("btnBottomCastOn").classList.toggle("is-active", activeBottom === "cast_on");
    el("btnTopOpen").classList.toggle("is-active", activeTop === "open");
    el("btnTopBindOff").classList.toggle("is-active", activeTop === "bind_off");
    el("btnTopCrown").classList.toggle("is-active", activeTop === "crown_gather");

    el("btnQualFast").classList.toggle("is-active", activeQuality === "fast");
    el("btnQualStd").classList.toggle("is-active", activeQuality === "standard");
    el("btnQualHigh").classList.toggle("is-active", activeQuality === "high");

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
    for (const btn of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn[data-view]")) {
      btn.classList.toggle("is-active", btn.dataset.view === activeView);
    }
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

  const updateYarnAndPatchCards = (yarn: YarnConfig, patch: ReturnType<typeof parsePatchText>) => {
    const ng = getNormalizedGauge(yarn);
    el("yarnColorPreview").style.background = buildSwatchCss(yarn);
    refreshStrandPreview(yarn);
    el("yarnMeta").textContent =
      `Ø ${getYarnDiameterMm(yarn).toFixed(2)}mm · ` +
      `${ng.stitches_per_10cm.toFixed(1)}目×${ng.rows_per_10cm.toFixed(1)}段/10cm · ` +
      `${yarn.color.pattern}`;

    el("patchDimBadge").textContent = `${patch.numCols}目×${patch.numRows}段`;
    const liveFirst = patch.rowLiveCounts[0];
    const liveLast = patch.rowLiveCounts[patch.rowLiveCounts.length - 1];
    const liveDesc = liveFirst === liveLast ? `各段 ${liveFirst}目` : `${liveFirst}目 → ${liveLast}目`;
    el("patchMeta").textContent =
      `${patch.knittingMode === "circular" ? "輪編み" : "平編み"} · ${liveDesc}` +
      (patch.hasShaping ? " · 増減目あり" : "");
  };

  const runRelaxation = async (options: { bypassCache?: boolean } = {}) => {
    const yarnRec = yarns.find((y) => y.id === yarnSelect.value) ?? yarns[0];
    const patchRec = patches.find((p) => p.id === patchSelect.value) ?? patches[0];
    if (!yarnRec || !patchRec) return;

    cancelActiveRelaxation();
    const mySeq = ++runSeq;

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

      const prepared = preparePatchPhysics(patch, yarnRec.config, activeQuality);
      updateYarnAndPatchCards(yarnRec.config, patch);

      // Fast 0ms in-place uniform/color/fuzz re-skin when physics cache key matches the live mesh!
      const cached = !options.bypassCache ? solverManager.getCached(prepared.cacheKey) : undefined;
      if (
        cached &&
        currentBuilt &&
        currentPrepared &&
        currentCacheKey === prepared.cacheKey &&
        currentRelaxedPositions &&
        cached.positions.length === currentRelaxedPositions.length
      ) {
        currentYarnConfig = yarnRec.config;
        const activePts = showingInitial && currentInitialPositions ? currentInitialPositions : cached.positions;
        currentBuilt.updateYarnAppearance(yarnRec.config, activePts);
        stage.updateHaloYarn(yarnRec.config);
        const nextFuzz = buildFuzzFibersMesh(
          currentPrepared.resampled,
          activePts,
          yarnRec.config,
          currentBuilt.anchorCenter,
          activeQuality,
        );
        currentFuzz = nextFuzz;
        stage.setFuzzFibers(nextFuzz);

        const reskinMs = performance.now() - t0;
        cacheStatusBadge.textContent = "即時着せ替え (0ms)";
        cacheStatusBadge.className = "pill pill-ok mono";
        phaseBadge.textContent = "Phase M3: 0ms 着せ替え適用";
        el("telBuildMs").textContent = `着せ替え: ${reskinMs.toFixed(1)} ms`;
        return;
      }

      currentPrepared = prepared;
      currentCacheKey = prepared.cacheKey;
      currentYarnConfig = yarnRec.config;

      const resampled = prepared.resampled;
      const initPts = new Float32Array(resampled.numPoints * 3);
      for (let i = 0; i < initPts.length; i++) initPts[i] = resampled.points[i];
      currentInitialPositions = initPts;
      showingInitial = false;

      // Physics LRU cache HIT (e.g., previously solved patch+gauge, switched back)
      if (cached && cached.positions.length === initPts.length) {
        currentRelaxedPositions = cached.positions;
        const built = buildYarnMesh(resampled, yarnRec.config, {
          overridePositions: cached.positions,
        });
        const fuzz = buildFuzzFibersMesh(
          resampled,
          cached.positions,
          yarnRec.config,
          built.anchorCenter,
          activeQuality,
        );
        const buildMs = performance.now() - t0;
        currentBuilt = built;
        currentFuzz = fuzz;
        stage.setYarnScene(built, yarnRec.config, patch.knittingMode, activeView, { fuzz });

        const totalSteps = QUALITY_ITERATIONS[activeQuality];
        progressFill.style.width = "100%";
        progressText.textContent =
          `Step ${cached.iterations} / ${totalSteps} · キャッシュ即適用 (0ms) · 実測糸長 ${cached.estimatedYarnLengthM.toFixed(2)} m`;
        cacheStatusBadge.textContent = "キャッシュ HIT (0ms)";
        cacheStatusBadge.className = "pill pill-ok mono";
        activeBackendBadge.textContent = `実行: ${formatBackendLabel(cached.backend as SolverBackendKind)} (cache)`;
        activeBackendBadge.className = "pill pill-ok";
        phaseBadge.textContent = "Phase M3: 物理緩和済み (0ms着せ替え)";

        el("telVertices").textContent =
          `頂点数: ${resampled.numPoints.toLocaleString()} (表示 ${built.visibleVertexCount.toLocaleString()})`;
        el("telBuildMs").textContent = `生成時間: ${buildMs.toFixed(1)} ms`;
        el("telYarnLen").textContent = `実測糸長: ${cached.estimatedYarnLengthM.toFixed(2)} m`;
        el("telTriangles").textContent = `ポリゴン: ${built.triangleCount.toLocaleString()}`;
        updateRelaxButton();
        updateCompareButton();
        return;
      }

      // Cache MISS: display initial geometry + live blurred halo, hide Layer-2 fibers during
      // rapid live animation, then snap-populate Layer-2 tangent fibers upon completion.
      currentRelaxedPositions = null;
      const built = buildYarnMesh(resampled, yarnRec.config);
      const buildMs = performance.now() - t0;
      currentBuilt = built;
      currentFuzz = null;
      stage.setYarnScene(built, yarnRec.config, patch.knittingMode, activeView, { fuzz: null });

      el("telVertices").textContent =
        `頂点数: ${resampled.numPoints.toLocaleString()} (表示 ${built.visibleVertexCount.toLocaleString()})`;
      el("telBuildMs").textContent = `初期生成: ${buildMs.toFixed(1)} ms`;
      el("telYarnLen").textContent = `実測糸長: ${resampled.estimatedYarnLengthM.toFixed(2)} m`;
      el("telTriangles").textContent = `ポリゴン: ${built.triangleCount.toLocaleString()}`;

      const totalSteps = prepared.resolvedConfig.iterations;
      progressFill.style.width = "0%";
      progressText.textContent = `Step 0 / ${totalSteps} · 計算開始... · 実測糸長 ${resampled.estimatedYarnLengthM.toFixed(2)} m`;
      cacheStatusBadge.textContent = "緩和計算中...";
      cacheStatusBadge.className = "pill pill-warn mono";
      phaseBadge.textContent = "Phase M3: ライブ物理緩和中...";

      const ac = new AbortController();
      activeAbortController = ac;
      isRelaxing = true;
      updateRelaxButton();
      updateCompareButton();

      const { result } = await solverManager.relaxPrepared(prepared, yarnRec.config, {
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
          progressFill.style.width = `${(ev.progress * 100).toFixed(1)}%`;
          progressText.textContent =
            `Step ${ev.step} / ${ev.totalSteps} · ${ev.msPerStep.toFixed(1)} ms/step · 実測糸長 ${ev.estimatedYarnLengthM.toFixed(2)} m`;
          el("telYarnLen").textContent = `実測糸長: ${ev.estimatedYarnLengthM.toFixed(2)} m`;
          activeBackendBadge.textContent = `実行: ${formatBackendLabel(ev.backend)}`;
          activeBackendBadge.className =
            ev.backend === "webgpu" ? "pill pill-ok" : "pill pill-phase";
        },
      });

      if (mySeq !== runSeq) return;

      isRelaxing = false;
      activeAbortController = null;

      if (result.cancelled) {
        cacheStatusBadge.textContent = "停止";
        cacheStatusBadge.className = "pill pill-muted mono";
        phaseBadge.textContent = "Phase M3: 緩和停止";
        updateRelaxButton();
        updateCompareButton();
        return;
      }

      currentRelaxedPositions = result.positions;
      if (currentBuilt) {
        currentBuilt.updatePositions(result.positions);
        // Update Oklab gradient arc lengths to final relaxed yarn length & attach Layer-2 fuzz
        currentBuilt.updateYarnAppearance(yarnRec.config, result.positions);
        const fuzz = buildFuzzFibersMesh(
          resampled,
          result.positions,
          yarnRec.config,
          currentBuilt.anchorCenter,
          activeQuality,
        );
        currentFuzz = fuzz;
        stage.setFuzzFibers(fuzz);
      }

      const msPerStep = result.iterations > 0 ? result.elapsedMs / result.iterations : 0;
      progressFill.style.width = "100%";
      progressText.textContent =
        `Step ${result.iterations} / ${totalSteps} · ${msPerStep.toFixed(1)} ms/step · 実測糸長 ${result.estimatedYarnLengthM.toFixed(2)} m`;
      cacheStatusBadge.textContent = `完了 (${(result.elapsedMs / 1000).toFixed(2)}s)`;
      cacheStatusBadge.className = "pill pill-ok mono";
      activeBackendBadge.textContent = `実行: ${formatBackendLabel(result.backend)}`;
      activeBackendBadge.className =
        result.backend === "webgpu" ? "pill pill-ok" : "pill pill-phase";
      phaseBadge.textContent = `Phase M3: 緩和済み (${formatBackendLabel(result.backend)})`;
      el("telBuildMs").textContent = `緩和時間: ${(result.elapsedMs / 1000).toFixed(2)} s`;
      el("telYarnLen").textContent = `実測糸長: ${result.estimatedYarnLengthM.toFixed(2)} m`;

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

  // Yarn & Patch selectors
  yarnSelect.addEventListener("change", () => void runRelaxation());
  patchSelect.addEventListener("change", () => {
    const rec = patches.find((p) => p.id === patchSelect.value);
    if (rec) {
      activeMode = rec.patch.knittingMode;
      activeBottom = rec.patch.bottomEdge;
      activeTop = rec.patch.topEdge;
      syncModeButtons();
    }
    void runRelaxation();
  });

  // Solver controls
  backendSelect.addEventListener("change", () => {
    activeBackendPref = backendSelect.value as SolverBackendPreference;
    void runRelaxation({ bypassCache: true });
  });

  const setQuality = (q: SolverQualityPreset) => {
    activeQuality = q;
    syncModeButtons();
    void runRelaxation();
  };
  el("btnQualFast").addEventListener("click", () => setQuality("fast"));
  el("btnQualStd").addEventListener("click", () => setQuality("standard"));
  el("btnQualHigh").addEventListener("click", () => setQuality("high"));

  btnRelaxToggle.addEventListener("click", () => {
    if (isRelaxing) {
      cancelActiveRelaxation();
    } else {
      void runRelaxation({ bypassCache: true });
    }
  });

  btnCompareToggle.addEventListener("click", () => {
    if (
      !currentBuilt ||
      !currentInitialPositions ||
      !currentRelaxedPositions ||
      !currentPrepared ||
      !currentYarnConfig
    ) {
      return;
    }
    showingInitial = !showingInitial;
    const pts = showingInitial ? currentInitialPositions : currentRelaxedPositions;
    currentBuilt.updatePositions(pts);
    if (currentFuzz) {
      currentFuzz.updateFromPositions(pts, currentBuilt.anchorCenter, currentYarnConfig);
    }
    const lenM = computeVisibleYarnLengthM(pts, currentPrepared.resampled.isDummy);
    el("telYarnLen").textContent = `${showingInitial ? "初期糸長" : "実測糸長"}: ${lenM.toFixed(2)} m`;
    phaseBadge.textContent = showingInitial
      ? "Phase M3: 初期トポロジー比較表示"
      : "Phase M3: 物理緩和済み表示";
    updateCompareButton();
  });

  // High-resolution snapshot export
  btnSnapshot.addEventListener("click", async () => {
    const origText = btnSnapshot.textContent;
    btnSnapshot.disabled = true;
    btnSnapshot.textContent = "📷 保存中...";
    try {
      const blob = await stage.captureSnapshot({ format: "image/png", scale: 1.5 });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `keito_${patchSelect.value}_${yarnSelect.value}_${activeView}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
    } catch (err) {
      errorBanner.hidden = false;
      errorBanner.textContent = err instanceof Error ? err.message : String(err);
    } finally {
      btnSnapshot.disabled = false;
      btnSnapshot.textContent = origText;
    }
  });

  // Knitting mode & edge overrides
  el("btnModeFlat").addEventListener("click", () => {
    activeMode = "flat";
    if (activeTop === "crown_gather") activeTop = "open";
    syncModeButtons();
    void runRelaxation();
  });
  el("btnModeCircular").addEventListener("click", () => {
    activeMode = "circular";
    syncModeButtons();
    void runRelaxation();
  });
  el("btnBottomOpen").addEventListener("click", () => {
    activeBottom = "open";
    syncModeButtons();
    void runRelaxation();
  });
  el("btnBottomCastOn").addEventListener("click", () => {
    activeBottom = "cast_on";
    syncModeButtons();
    void runRelaxation();
  });
  el("btnTopOpen").addEventListener("click", () => {
    activeTop = "open";
    syncModeButtons();
    void runRelaxation();
  });
  el("btnTopBindOff").addEventListener("click", () => {
    activeTop = "bind_off";
    syncModeButtons();
    void runRelaxation();
  });
  el("btnTopCrown").addEventListener("click", () => {
    activeMode = "circular";
    if (activeBottom === "open") activeBottom = "cast_on";
    activeTop = "crown_gather";
    syncModeButtons();
    void runRelaxation();
  });

  for (const btn of document.querySelectorAll<HTMLButtonElement>("#cameraPresetBar .cam-btn[data-view]")) {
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

  // Detect WebGPU support badge
  void solverManager.detectWebGpu().then((ok) => {
    const badge = el<HTMLSpanElement>("webgpuBadge");
    if (ok) {
      badge.textContent = "WebGPU: 対応";
      badge.className = "pill pill-ok";
    } else {
      badge.textContent = "WebGPU: 非対応 (CPU Worker)";
      badge.className = "pill pill-warn";
    }
  });

  syncModeButtons();
  updateRelaxButton();
  updateCompareButton();
  void runRelaxation();
}

bootstrap();
