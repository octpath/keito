/**
 * Touch-native JIS knitting chart editor controller (`mobile/src/ui/chartEditor.ts`).
 *
 * Implements 3 mistake-proof touch modes:
 *  1. `view`   (✋ 閲覧・編み進み): 1-finger pan, 2-finger pinch zoom, Knit-Along active row tracker,
 *              dim-completed toggle, live run-length row reading guide.
 *  2. `stamp`  (✏️ スタンプ入力): Category JIS palette + custom cable builder, 1-finger tap/drag paint
 *              that instantly cancels & switches to pinch/pan when a 2nd finger touches down,
 *              Undo/Redo (50 steps), auto-align `.`, row/col ops, mode/edge selectors.
 *  3. `select` (🔲 範囲コピー・リピート): Drag or tap-start->tap-end rectangle selection with floating
 *              1-tap `[⬅ 左へリピート複製]`, `[⬆ 上へ段複製]`, `[コピー]`, `[貼付]`, `[選択記号で塗る]`.
 */

import {
  computeRowStitchCounts,
  gridToCsv,
  parsePatchText,
  patchToGrid,
  SYMBOL_CATEGORIES,
  type BottomEdgeMode,
  type KnittingMode,
  type Patch,
  type TopEdgeMode,
  type YarnConfig,
} from "../core/index.ts";
import {
  triggerTextDownload,
  type KeitoLibraryService,
  type LibraryPatchRecord,
} from "../storage/library.ts";
import {
  addColLeft,
  addRowAbove,
  alignChartNoStitch,
  ChartHistoryStack,
  cloneGrid,
  copyRectFromGrid,
  createBlankGrid,
  deleteColAt,
  deleteRowAt,
  fillRectWithToken,
  MAX_CHART_COLS,
  MAX_CHART_ROWS,
  pasteRectIntoGrid,
  repeatColsLeft,
  repeatRowsUp,
  resizeGrid,
  stampCell,
} from "./chartOps.ts";
import {
  buildPrintableChartSheetSvg,
  formatRowKnittingGuide,
  renderChartMasterSvg,
  renderTokenIconSvg,
  RULER_H,
  RULER_W,
  UNIT_H,
  UNIT_W,
  type ChartRect,
} from "./chartSvg.ts";

export type ChartToolMode = "view" | "stamp" | "select";

export interface ChartEditorCallbacks {
  getActiveYarn(): YarnConfig;
  getEstimatedYarnLengthM(): number;
  onPatchChanged(patch: Patch, meta: { id: string | null; source: "preset" | "user" | "unsaved"; dirty: boolean }): void;
  onRequest3DPreview(): void;
}

export interface ChartEditorHandle {
  getCurrentPatch(): Patch;
  getCurrentRecordMeta(): { id: string | null; source: "preset" | "user" | "unsaved"; name: string };
  loadRecordById(id: string): Promise<void>;
  refreshLibraryList(): Promise<void>;
  setDimCompletedRows(dim: boolean): void;
}

export function mountChartEditor(
  root: HTMLElement,
  library: KeitoLibraryService,
  callbacks: ChartEditorCallbacks,
): ChartEditorHandle {
  let patches: LibraryPatchRecord[] = [];
  let activeRecordId: string | null = null;
  let activeSource: "preset" | "user" | "unsaved" = "preset";
  let patchName = "新規編み図";
  let grid: string[][] = createBlankGrid(10, 10, "k");
  let knittingMode: KnittingMode = "flat";
  let bottomEdge: BottomEdgeMode = "open";
  let topEdge: TopEdgeMode = "open";
  let blankK = false;
  let dirty = false;

  // Interaction mode & Knit-Along state
  let mode: ChartToolMode = "view";
  let activeRow0 = 0; // 0-indexed from bottom (Row 1 = 0)
  let dimCompletedRows = true;
  let selectedToolToken = "k";
  let activePaletteCategory = "basic";

  // Selection & clipboard state
  let selectionRect: ChartRect | null = null;
  let selectionAnchor: { r: number; c: number } | null = null;
  let clipboard: string[][] | null = null;
  const history = new ChartHistoryStack(50);

  // Viewport pan & zoom transform (CSS transform on inner SVG holder)
  let zoom = 1.0;
  let panX = 12;
  let panY = 12;
  let lastSvgDims = { width: 400, height: 340, gridLeft: RULER_W, gridTop: RULER_H, gridW: 360, gridH: 300 };

  // Multi-touch pointer tracking
  const activePointers = new Map<number, { x: number; y: number }>();
  let gestureKind: "none" | "pan" | "pinch" | "paint" | "select" = "none";
  let panStartX = 0;
  let panStartY = 0;
  let panStartClientX = 0;
  let panStartClientY = 0;
  let pinchStartDist = 1;
  let pinchStartZoom = 1;
  let pinchMidX = 0;
  let pinchMidY = 0;
  let paintBackupGrid: string[][] | null = null;
  let paintDirty = false;
  let lastPaintedCellKey = "";

  // Render shell DOM
  root.innerHTML = `
    <div class="chart-pane">
      <!-- Top File & Actions Toolbar -->
      <div class="chart-topbar">
        <div class="chart-file-row">
          <select id="cePatchSelect" class="select-input chart-select" aria-label="編み図選択"></select>
          <button type="button" id="ceBtnNew" class="btn btn-sm">＋新規</button>
          <button type="button" id="ceBtnSave" class="btn btn-primary btn-sm">保存</button>
          <button type="button" id="ceBtnDup" class="btn btn-sm">複製</button>
          <button type="button" id="ceBtnDel" class="btn btn-sm btn-danger-soft" hidden>削除</button>
        </div>
        <div class="chart-file-row chart-meta-row">
          <input type="text" id="cePatchName" class="text-input chart-name-input" placeholder="編み図の名前" />
          <label class="btn btn-sm file-btn">
            CSV読込<input type="file" id="ceImportCsv" accept=".csv,.tsv,.txt" hidden />
          </label>
          <button type="button" id="ceExportCsv" class="btn btn-sm">CSV保存</button>
          <button type="button" id="ceExportSvg" class="btn btn-sm">📄 SVG/印刷</button>
          <button type="button" id="ceBtnPreview3D" class="btn btn-accent btn-sm">▶ 3D更新</button>
        </div>
      </div>

      <!-- 3-Mode Touch Switcher + Quick Zoom & Undo -->
      <div class="chart-mode-bar">
        <div class="seg-row three-col chart-mode-seg" role="group" aria-label="操作モード">
          <button type="button" class="seg-btn is-active" data-ce-mode="view">✋ 閲覧・編み進み</button>
          <button type="button" class="seg-btn" data-ce-mode="stamp">✏️ スタンプ入力</button>
          <button type="button" class="seg-btn" data-ce-mode="select">🔲 範囲リピート</button>
        </div>
        <div class="chart-quick-btns">
          <button type="button" id="ceUndo" class="btn btn-sm" title="元に戻す" disabled>↶</button>
          <button type="button" id="ceRedo" class="btn btn-sm" title="やり直す" disabled>↷</button>
          <button type="button" id="ceZoomOut" class="btn btn-sm" title="縮小">−</button>
          <button type="button" id="ceZoomFit" class="btn btn-sm" title="全体フィット">全体</button>
          <button type="button" id="ceZoomIn" class="btn btn-sm" title="拡大">＋</button>
        </div>
      </div>

      <!-- Mode-specific collapsible tool panel -->
      <div id="ceStampPanel" class="chart-tool-panel" hidden>
        <div class="chart-size-strip">
          <label class="mini-field">目数 <input type="number" id="ceColsInput" min="2" max="${MAX_CHART_COLS}" value="10" class="num-mini" /></label>
          <label class="mini-field">段数 <input type="number" id="ceRowsInput" min="2" max="${MAX_CHART_ROWS}" value="10" class="num-mini" /></label>
          <button type="button" id="ceApplySize" class="btn btn-xs">サイズ適用</button>
          <button type="button" id="ceAddRow" class="btn btn-xs">＋段</button>
          <button type="button" id="ceDelRow" class="btn btn-xs">−段</button>
          <button type="button" id="ceAddCol" class="btn btn-xs">＋目</button>
          <button type="button" id="ceDelCol" class="btn btn-xs">−目</button>
          <button type="button" id="ceAutoAlign" class="btn btn-xs btn-accent-soft">✨ 目なし整列</button>
          <label class="mini-check"><input type="checkbox" id="ceBlankK" /> 表目空白</label>
        </div>

        <div class="chart-edge-strip">
          <select id="ceKnittingMode" class="select-mini" aria-label="編み方">
            <option value="flat">平編み</option>
            <option value="circular">輪編み</option>
          </select>
          <select id="ceBottomEdge" class="select-mini" aria-label="下端処理">
            <option value="open">下端: 切りっぱなし</option>
            <option value="cast_on">下端: 作り目</option>
          </select>
          <select id="ceTopEdge" class="select-mini" aria-label="上端処理">
            <option value="open">上端: 切りっぱなし</option>
            <option value="bind_off">上端: 伏せ目</option>
            <option value="crown_gather">上端: 帽子トップ絞り</option>
          </select>
        </div>

        <!-- Category tabs + touchable JIS symbol palette -->
        <div id="cePaletteTabs" class="palette-tabs"></div>
        <div id="cePaletteGrid" class="palette-grid"></div>
        <div id="ceCustomCableRow" class="custom-cable-row" hidden>
          <span class="sub-label">カスタム交差:</span>
          <select id="ceCableDir" class="select-mini">
            <option value="CL">左上 (CL)</option>
            <option value="CR">右上 (CR)</option>
          </select>
          <select id="ceCableLeft" class="select-mini">
            <option value="k">表1</option>
            <option value="kk" selected>表2</option>
            <option value="kkk">表3</option>
            <option value="p">裏1</option>
            <option value="pp">裏2</option>
          </select>
          <span>×</span>
          <select id="ceCableRight" class="select-mini">
            <option value="k">表1</option>
            <option value="kk" selected>表2</option>
            <option value="kkk">表3</option>
            <option value="p">裏1</option>
            <option value="pp">裏2</option>
          </select>
          <button type="button" id="ceUseCustomCable" class="btn btn-xs btn-accent-soft">選択</button>
        </div>
      </div>

      <!-- Range Copy / Repeat floating bar -->
      <div id="ceSelectBar" class="chart-select-bar" hidden>
        <span id="ceSelectStatus" class="meta-line mono">セルをドラッグまたは2点タップして範囲選択</span>
        <div class="chart-select-actions">
          <button type="button" id="ceRepeatLeft" class="btn btn-xs btn-accent-soft" disabled>⬅ 左へリピート複製</button>
          <button type="button" id="ceRepeatUp" class="btn btn-xs btn-accent-soft" disabled>⬆ 上へ段複製</button>
          <button type="button" id="ceCopyRect" class="btn btn-xs" disabled>コピー</button>
          <button type="button" id="cePasteRect" class="btn btn-xs" disabled>貼付</button>
          <button type="button" id="ceFillRect" class="btn btn-xs" disabled>選択記号で塗る</button>
          <button type="button" id="ceClearSel" class="btn btn-xs" disabled>解除</button>
        </div>
      </div>

      <!-- Validation / status alert -->
      <div id="ceValidationBanner" class="chart-alert" hidden></div>

      <!-- Interactive Vector SVG Viewport -->
      <div id="ceViewport" class="chart-viewport">
        <div id="ceSvgStage" class="chart-svg-stage"></div>
      </div>

      <!-- Knit-Along Row Tracker & Run-Length Reading Guide Bar -->
      <div class="row-tracker-bar">
        <div class="row-tracker-controls">
          <button type="button" id="ceRowPrev" class="btn btn-sm row-step-btn">▼ 前の段</button>
          <span id="ceRowBadge" class="pill pill-phase mono">1段目</span>
          <button type="button" id="ceRowNext" class="btn btn-sm row-step-btn">▲ 次の段</button>
          <label class="mini-check row-dim-check">
            <input type="checkbox" id="ceDimCompleted" checked /> 済を薄く
          </label>
        </div>
        <div id="ceRowGuideText" class="row-guide-text mono"></div>
      </div>
    </div>
  `;

  const q = <T extends HTMLElement>(sel: string): T => {
    const el = root.querySelector(sel);
    if (!el) throw new Error(`Missing chart editor element ${sel}`);
    return el as T;
  };

  const patchSelect = q<HTMLSelectElement>("#cePatchSelect");
  const patchNameInput = q<HTMLInputElement>("#cePatchName");
  const btnDel = q<HTMLButtonElement>("#ceBtnDel");
  const btnUndo = q<HTMLButtonElement>("#ceUndo");
  const btnRedo = q<HTMLButtonElement>("#ceRedo");
  const stampPanel = q<HTMLDivElement>("#ceStampPanel");
  const selectBar = q<HTMLDivElement>("#ceSelectBar");
  const selectStatus = q<HTMLSpanElement>("#ceSelectStatus");
  const validationBanner = q<HTMLDivElement>("#ceValidationBanner");
  const viewport = q<HTMLDivElement>("#ceViewport");
  const svgStage = q<HTMLDivElement>("#ceSvgStage");
  const colsInput = q<HTMLInputElement>("#ceColsInput");
  const rowsInput = q<HTMLInputElement>("#ceRowsInput");
  const blankKCheck = q<HTMLInputElement>("#ceBlankK");
  const modeSelect = q<HTMLSelectElement>("#ceKnittingMode");
  const bottomSelect = q<HTMLSelectElement>("#ceBottomEdge");
  const topSelect = q<HTMLSelectElement>("#ceTopEdge");
  const paletteTabs = q<HTMLDivElement>("#cePaletteTabs");
  const paletteGrid = q<HTMLDivElement>("#cePaletteGrid");
  const customCableRow = q<HTMLDivElement>("#ceCustomCableRow");
  const dimCompletedCheck = q<HTMLInputElement>("#ceDimCompleted");
  const rowBadge = q<HTMLSpanElement>("#ceRowBadge");
  const rowGuideText = q<HTMLDivElement>("#ceRowGuideText");

  const btnRepeatLeft = q<HTMLButtonElement>("#ceRepeatLeft");
  const btnRepeatUp = q<HTMLButtonElement>("#ceRepeatUp");
  const btnCopyRect = q<HTMLButtonElement>("#ceCopyRect");
  const btnPasteRect = q<HTMLButtonElement>("#cePasteRect");
  const btnFillRect = q<HTMLButtonElement>("#ceFillRect");
  const btnClearSel = q<HTMLButtonElement>("#ceClearSel");

  const showNotice = (msg: string, isError = false) => {
    if (!msg) {
      validationBanner.hidden = true;
      validationBanner.textContent = "";
      return;
    }
    validationBanner.hidden = false;
    validationBanner.className = isError ? "chart-alert is-error" : "chart-alert is-ok";
    validationBanner.textContent = msg;
  };

  const buildCurrentPatch = (): Patch => {
    const effTop: TopEdgeMode =
      knittingMode === "flat" && topEdge === "crown_gather" ? "open" : topEdge;
    const csv = gridToCsv(grid, {
      name: patchName || "マイ編み図",
      knittingMode,
      bottomEdge,
      topEdge: effTop,
    });
    return parsePatchText(csv);
  };

  const notifyParentIfValid = () => {
    try {
      const patch = buildCurrentPatch();
      callbacks.onPatchChanged(patch, { id: activeRecordId, source: activeSource, dirty });
    } catch {
      // Stitch count mismatch during intermediate edits — validation banner informs the user
    }
  };

  const applyStageTransform = () => {
    svgStage.style.transform = `translate3d(${panX.toFixed(1)}px, ${panY.toFixed(1)}px, 0) scale(${zoom.toFixed(4)})`;
  };

  const fitChartToViewport = () => {
    const vw = Math.max(viewport.clientWidth, 240);
    const vh = Math.max(viewport.clientHeight, 220);
    const pad = 16;
    const scaleX = (vw - pad * 2) / Math.max(lastSvgDims.width, 1);
    const scaleY = (vh - pad * 2) / Math.max(lastSvgDims.height, 1);
    zoom = Math.max(0.18, Math.min(1.6, Math.min(scaleX, scaleY)));
    panX = Math.max(8, (vw - lastSvgDims.width * zoom) * 0.5);
    panY = Math.max(8, (vh - lastSvgDims.height * zoom) * 0.5);
    applyStageTransform();
  };

  const updateHistoryButtons = () => {
    btnUndo.disabled = !history.canUndo;
    btnRedo.disabled = !history.canRedo;
  };

  const updateSelectionButtons = () => {
    const hasSel = selectionRect !== null;
    btnRepeatLeft.disabled = !hasSel;
    btnRepeatUp.disabled = !hasSel;
    btnCopyRect.disabled = !hasSel;
    btnFillRect.disabled = !hasSel;
    btnClearSel.disabled = !hasSel;
    btnPasteRect.disabled = !clipboard || (!hasSel && activeRow0 < 0);

    if (selectionRect) {
      const r0 = Math.min(selectionRect.r0, selectionRect.r1);
      const r1 = Math.max(selectionRect.r0, selectionRect.r1);
      const c0 = Math.min(selectionRect.c0, selectionRect.c1);
      const c1 = Math.max(selectionRect.c0, selectionRect.c1);
      const numCols = grid[0]?.length ?? 1;
      const jpRight = numCols - c1;
      const jpLeft = numCols - c0;
      selectStatus.textContent = `選択: ${r0 + 1}〜${r1 + 1}段 × 右から${jpRight}〜${jpLeft}目（${c1 - c0 + 1}目×${r1 - r0 + 1}段）`;
    } else {
      selectStatus.textContent = "セルをドラッグまたは2点タップして範囲選択";
    }
  };

  const renderChart = () => {
    const numRows = grid.length;
    const numCols = grid[0]?.length ?? 1;
    activeRow0 = Math.max(0, Math.min(numRows - 1, activeRow0));

    colsInput.value = String(numCols);
    rowsInput.value = String(numRows);
    modeSelect.value = knittingMode;
    bottomSelect.value = bottomEdge;
    topSelect.value = topEdge;
    btnDel.hidden = activeSource !== "user";

    // Validate row-to-row stitch counts
    const countInfo = computeRowStitchCounts(grid);
    const mismatchSet = new Set<number>();
    const mismatchMsgs: string[] = [];
    for (let r = 0; r < countInfo.counts.length; r++) {
      const info = countInfo.counts[r];
      if (info.mismatch) {
        mismatchSet.add(r);
        if (mismatchMsgs.length < 2) {
          mismatchMsgs.push(
            `${r + 1}段目: 消費${info.consume}目 ≠ 前段生成${info.prevProd ?? "-"}目`,
          );
        }
      }
    }
    if (mismatchMsgs.length > 0) {
      showNotice(`目数不一致: ${mismatchMsgs.join(" / ")}（「✨ 目なし整列」で自動調整可）`, true);
    } else if (validationBanner.classList.contains("is-error")) {
      showNotice("");
    }

    const rendered = renderChartMasterSvg(grid, {
      blankK,
      activeRow0,
      dimCompletedRows: mode === "view" && dimCompletedRows,
      selectionRect: mode === "select" ? selectionRect : null,
      mismatchRows: mismatchSet,
      rulerStep: numCols > 44 || numRows > 44 ? 5 : 1,
    });
    lastSvgDims = rendered;
    svgStage.innerHTML = rendered.svg;
    applyStageTransform();

    // Update Knit-Along Row Guide
    const guide = formatRowKnittingGuide(grid, activeRow0, knittingMode);
    rowBadge.textContent = `${guide.row1Based} / ${numRows}段`;
    rowGuideText.textContent = guide.fullLine;

    updateHistoryButtons();
    updateSelectionButtons();
  };

  const setActiveRow = (nextRow0: number) => {
    const clamped = Math.max(0, Math.min(grid.length - 1, nextRow0));
    activeRow0 = clamped;
    renderChart();
    if (activeRecordId) {
      void library.setRowTracker(activeRecordId, clamped + 1);
    }
  };

  const renderPalette = () => {
    paletteTabs.innerHTML = "";
    for (const cat of SYMBOL_CATEGORIES) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pal-tab ${cat.id === activePaletteCategory ? "is-active" : ""}`;
      btn.textContent = cat.title.replace(/（.*）/, "");
      btn.addEventListener("click", () => {
        activePaletteCategory = cat.id;
        renderPalette();
      });
      paletteTabs.appendChild(btn);
    }

    const activeCat = SYMBOL_CATEGORIES.find((c) => c.id === activePaletteCategory) ?? SYMBOL_CATEGORIES[0];
    customCableRow.hidden = activeCat.id !== "cables";
    paletteGrid.innerHTML = "";

    for (const item of activeCat.items) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `pal-btn ${selectedToolToken === item.token ? "is-active" : ""}`;
      btn.title = item.tooltip;
      btn.innerHTML = `${renderTokenIconSvg(item.token, true)}<span class="pal-lbl">${item.label}</span>`;
      btn.addEventListener("click", () => {
        selectedToolToken = item.token;
        renderPalette();
      });
      paletteGrid.appendChild(btn);
    }
  };

  const setMode = (nextMode: ChartToolMode) => {
    mode = nextMode;
    for (const btn of root.querySelectorAll<HTMLButtonElement>("[data-ce-mode]")) {
      btn.classList.toggle("is-active", btn.dataset.ceMode === nextMode);
    }
    stampPanel.hidden = nextMode !== "stamp";
    selectBar.hidden = nextMode !== "select";
    if (nextMode !== "select") {
      selectionAnchor = null;
    }
    renderChart();
  };

  const hitTestCell = (clientX: number, clientY: number): { r: number; c: number } | null => {
    const rect = viewport.getBoundingClientRect();
    const svgX = (clientX - rect.left - panX) / zoom;
    const svgY = (clientY - rect.top - panY) / zoom;
    const c = Math.floor((svgX - lastSvgDims.gridLeft) / UNIT_W);
    const rFromTop = Math.floor((svgY - lastSvgDims.gridTop) / UNIT_H);
    const r = grid.length - 1 - rFromTop;
    const numCols = grid[0]?.length ?? 0;
    if (r < 0 || r >= grid.length || c < 0 || c >= numCols) return null;
    return { r, c };
  };

  const commitGridMutation = (nextGrid: string[][], pushPrev = true) => {
    if (pushPrev) history.push(grid);
    grid = nextGrid;
    dirty = true;
    renderChart();
    notifyParentIfValid();
  };

  // Multi-touch pointer handling (pinch zoom + pan + stamp paint with 2-finger cancel + range select)
  viewport.addEventListener("pointerdown", (ev) => {
    viewport.setPointerCapture(ev.pointerId);
    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });

    if (activePointers.size === 2) {
      // Cancel any active 1-finger paint stroke immediately so 2-finger pinch never pollutes the chart!
      if (gestureKind === "paint" && paintBackupGrid) {
        grid = paintBackupGrid;
        paintBackupGrid = null;
        paintDirty = false;
        renderChart();
      }
      gestureKind = "pinch";
      const pts = Array.from(activePointers.values());
      pinchStartDist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
      pinchStartZoom = zoom;
      const rect = viewport.getBoundingClientRect();
      pinchMidX = 0.5 * (pts[0].x + pts[1].x) - rect.left;
      pinchMidY = 0.5 * (pts[0].y + pts[1].y) - rect.top;
      panStartX = panX;
      panStartY = panY;
      return;
    }

    if (activePointers.size > 2) return;

    if (mode === "view") {
      gestureKind = "pan";
      panStartX = panX;
      panStartY = panY;
      panStartClientX = ev.clientX;
      panStartClientY = ev.clientY;
    } else if (mode === "stamp") {
      const hit = hitTestCell(ev.clientX, ev.clientY);
      if (!hit) {
        gestureKind = "pan";
        panStartX = panX;
        panStartY = panY;
        panStartClientX = ev.clientX;
        panStartClientY = ev.clientY;
        return;
      }
      gestureKind = "paint";
      paintBackupGrid = cloneGrid(grid);
      paintDirty = false;
      lastPaintedCellKey = `${hit.r},${hit.c}`;
      const res = stampCell(grid, hit.r, hit.c, selectedToolToken);
      if (res.ok && res.changed) {
        grid = res.grid;
        paintDirty = true;
        renderChart();
      } else if (!res.ok && res.reason) {
        showNotice(res.reason, true);
      }
    } else if (mode === "select") {
      const hit = hitTestCell(ev.clientX, ev.clientY);
      if (!hit) {
        gestureKind = "pan";
        panStartX = panX;
        panStartY = panY;
        panStartClientX = ev.clientX;
        panStartClientY = ev.clientY;
        return;
      }
      gestureKind = "select";
      if (selectionAnchor && selectionRect && selectionRect.r0 === selectionRect.r1 && selectionRect.c0 === selectionRect.c1) {
        // 2-tap range selection convenience on phones
        selectionRect = { r0: selectionAnchor.r, c0: selectionAnchor.c, r1: hit.r, c1: hit.c };
        selectionAnchor = null;
      } else {
        selectionAnchor = hit;
        selectionRect = { r0: hit.r, c0: hit.c, r1: hit.r, c1: hit.c };
      }
      renderChart();
    }
  });

  viewport.addEventListener("pointermove", (ev) => {
    if (!activePointers.has(ev.pointerId)) return;
    activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });

    if (gestureKind === "pinch" && activePointers.size >= 2) {
      const pts = Array.from(activePointers.values());
      const curDist = Math.max(10, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
      const nextZoom = Math.max(0.18, Math.min(2.6, pinchStartZoom * (curDist / pinchStartDist)));
      const rect = viewport.getBoundingClientRect();
      const curMidX = 0.5 * (pts[0].x + pts[1].x) - rect.left;
      const curMidY = 0.5 * (pts[0].y + pts[1].y) - rect.top;
      const worldX = (pinchMidX - panStartX) / pinchStartZoom;
      const worldY = (pinchMidY - panStartY) / pinchStartZoom;
      zoom = nextZoom;
      panX = curMidX - worldX * zoom;
      panY = curMidY - worldY * zoom;
      applyStageTransform();
      return;
    }

    if (gestureKind === "pan" && activePointers.size === 1) {
      panX = panStartX + (ev.clientX - panStartClientX);
      panY = panStartY + (ev.clientY - panStartClientY);
      applyStageTransform();
      return;
    }

    if (gestureKind === "paint" && activePointers.size === 1) {
      const hit = hitTestCell(ev.clientX, ev.clientY);
      if (!hit) return;
      const key = `${hit.r},${hit.c}`;
      if (key === lastPaintedCellKey) return;
      lastPaintedCellKey = key;
      // Only allow drag-painting for 1-cell symbols (avoid accidental cable spam)
      const res = stampCell(grid, hit.r, hit.c, selectedToolToken);
      if (res.ok && res.changed) {
        grid = res.grid;
        paintDirty = true;
        renderChart();
      }
      return;
    }

    if (gestureKind === "select" && activePointers.size === 1 && selectionAnchor) {
      const hit = hitTestCell(ev.clientX, ev.clientY);
      if (hit) {
        selectionRect = { r0: selectionAnchor.r, c0: selectionAnchor.c, r1: hit.r, c1: hit.c };
        renderChart();
      }
    }
  });

  const endPointer = (ev: PointerEvent) => {
    if (!activePointers.has(ev.pointerId)) return;
    activePointers.delete(ev.pointerId);

    if (gestureKind === "pan" && mode === "view") {
      // Tap in view mode selects active Knit-Along row!
      const moved = Math.hypot(ev.clientX - panStartClientX, ev.clientY - panStartClientY);
      if (moved < 8) {
        const hit = hitTestCell(ev.clientX, ev.clientY);
        if (hit) setActiveRow(hit.r);
      }
    } else if (gestureKind === "paint" && paintBackupGrid) {
      if (paintDirty) {
        history.push(paintBackupGrid);
        dirty = true;
        updateHistoryButtons();
        notifyParentIfValid();
      }
      paintBackupGrid = null;
      paintDirty = false;
    }

    if (activePointers.size === 0) {
      gestureKind = "none";
    }
  };

  viewport.addEventListener("pointerup", endPointer);
  viewport.addEventListener("pointercancel", endPointer);

  // Mouse wheel / trackpad pinch zoom centered on pointer
  viewport.addEventListener(
    "wheel",
    (ev) => {
      ev.preventDefault();
      const rect = viewport.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      const factor = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
      const nextZoom = Math.max(0.18, Math.min(2.6, zoom * factor));
      const worldX = (mx - panX) / zoom;
      const worldY = (my - panY) / zoom;
      zoom = nextZoom;
      panX = mx - worldX * zoom;
      panY = my - worldY * zoom;
      applyStageTransform();
    },
    { passive: false },
  );

  // Wire buttons
  for (const btn of root.querySelectorAll<HTMLButtonElement>("[data-ce-mode]")) {
    btn.addEventListener("click", () => setMode(btn.dataset.ceMode as ChartToolMode));
  }

  q("#ceZoomIn").addEventListener("click", () => {
    zoom = Math.min(2.6, zoom * 1.22);
    applyStageTransform();
  });
  q("#ceZoomOut").addEventListener("click", () => {
    zoom = Math.max(0.18, zoom / 1.22);
    applyStageTransform();
  });
  q("#ceZoomFit").addEventListener("click", fitChartToViewport);

  btnUndo.addEventListener("click", () => {
    const prev = history.undo(grid);
    if (prev) {
      grid = prev;
      dirty = true;
      renderChart();
      notifyParentIfValid();
    }
  });
  btnRedo.addEventListener("click", () => {
    const next = history.redo(grid);
    if (next) {
      grid = next;
      dirty = true;
      renderChart();
      notifyParentIfValid();
    }
  });

  q("#ceRowPrev").addEventListener("click", () => setActiveRow(activeRow0 - 1));
  q("#ceRowNext").addEventListener("click", () => setActiveRow(activeRow0 + 1));
  dimCompletedCheck.addEventListener("change", () => {
    dimCompletedRows = dimCompletedCheck.checked;
    void library.updateAppState({ dimCompletedRows });
    renderChart();
  });

  q("#ceApplySize").addEventListener("click", () => {
    const c = Number(colsInput.value) || 10;
    const r = Number(rowsInput.value) || 10;
    commitGridMutation(resizeGrid(grid, r, c));
    fitChartToViewport();
  });
  q("#ceAddRow").addEventListener("click", () => commitGridMutation(addRowAbove(grid, activeRow0)));
  q("#ceDelRow").addEventListener("click", () => commitGridMutation(deleteRowAt(grid, activeRow0)));
  q("#ceAddCol").addEventListener("click", () => commitGridMutation(addColLeft(grid, 0)));
  q("#ceDelCol").addEventListener("click", () => commitGridMutation(deleteColAt(grid, 0)));
  q("#ceAutoAlign").addEventListener("click", () => {
    commitGridMutation(alignChartNoStitch(grid));
    showNotice("目なし（.）を段間整合に合わせて自動整列しました。");
  });
  blankKCheck.addEventListener("change", () => {
    blankK = blankKCheck.checked;
    renderChart();
  });

  modeSelect.addEventListener("change", () => {
    knittingMode = modeSelect.value as KnittingMode;
    if (knittingMode === "flat" && topEdge === "crown_gather") topEdge = "open";
    dirty = true;
    renderChart();
    notifyParentIfValid();
  });
  bottomSelect.addEventListener("change", () => {
    bottomEdge = bottomSelect.value as BottomEdgeMode;
    dirty = true;
    renderChart();
    notifyParentIfValid();
  });
  topSelect.addEventListener("change", () => {
    topEdge = topSelect.value as TopEdgeMode;
    if (topEdge === "crown_gather") {
      knittingMode = "circular";
      if (bottomEdge === "open") bottomEdge = "cast_on";
    }
    dirty = true;
    renderChart();
    notifyParentIfValid();
  });

  q("#ceUseCustomCable").addEventListener("click", () => {
    const dir = q<HTMLSelectElement>("#ceCableDir").value;
    const l = q<HTMLSelectElement>("#ceCableLeft").value;
    const r = q<HTMLSelectElement>("#ceCableRight").value;
    selectedToolToken = `${dir}(${l}/${r})`;
    renderPalette();
    showNotice(`カスタム交差 ${selectedToolToken} を選択しました`);
  });

  // Selection actions
  btnRepeatLeft.addEventListener("click", () => {
    if (!selectionRect) return;
    const res = repeatColsLeft(grid, selectionRect);
    if (!res.ok) {
      showNotice(res.reason ?? "複製できません", true);
      return;
    }
    selectionRect = res.nextRect;
    commitGridMutation(res.grid);
  });
  btnRepeatUp.addEventListener("click", () => {
    if (!selectionRect) return;
    const res = repeatRowsUp(grid, selectionRect);
    if (!res.ok) {
      showNotice(res.reason ?? "複製できません", true);
      return;
    }
    selectionRect = res.nextRect;
    commitGridMutation(res.grid);
  });
  btnCopyRect.addEventListener("click", () => {
    if (!selectionRect) return;
    clipboard = copyRectFromGrid(grid, selectionRect);
    updateSelectionButtons();
    showNotice(`${clipboard[0]?.length ?? 0}目×${clipboard.length}段をコピーしました`);
  });
  btnPasteRect.addEventListener("click", () => {
    if (!clipboard) return;
    const ar = selectionRect ? Math.min(selectionRect.r0, selectionRect.r1) : activeRow0;
    const ac = selectionRect ? Math.min(selectionRect.c0, selectionRect.c1) : 0;
    const res = pasteRectIntoGrid(grid, clipboard, ar, ac);
    if (res.ok) commitGridMutation(res.grid);
  });
  btnFillRect.addEventListener("click", () => {
    if (!selectionRect) return;
    const res = fillRectWithToken(grid, selectionRect, selectedToolToken);
    if (res.changed) commitGridMutation(res.grid);
  });
  btnClearSel.addEventListener("click", () => {
    selectionRect = null;
    selectionAnchor = null;
    renderChart();
  });

  patchNameInput.addEventListener("input", () => {
    patchName = patchNameInput.value;
    dirty = true;
  });

  // Library management
  const refreshLibraryList = async () => {
    patches = await library.listPatches();
    patchSelect.innerHTML = "";
    const optNew = document.createElement("option");
    optNew.value = "";
    optNew.textContent = "-- 新規編み図（未保存） --";
    patchSelect.appendChild(optNew);

    const userItems = patches.filter((p) => p.source === "user");
    const presetItems = patches.filter((p) => p.source === "preset");

    if (userItems.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "マイ編み図 (保存済み)";
      for (const p of userItems) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `★ ${p.name} (${p.patch.numCols}×${p.patch.numRows})`;
        grp.appendChild(opt);
      }
      patchSelect.appendChild(grp);
    }

    const pGrp = document.createElement("optgroup");
    pGrp.label = "内蔵プリセット（読取専用）";
    for (const p of presetItems) {
      const opt = document.createElement("option");
      opt.value = p.id;
      const mTag = p.patch.knittingMode === "circular" ? "輪" : "平";
      opt.textContent = `${p.name} (${p.patch.numCols}×${p.patch.numRows}・${mTag})`;
      pGrp.appendChild(opt);
    }
    patchSelect.appendChild(pGrp);

    patchSelect.value = activeRecordId ?? "";
  };

  const DEFAULT_PATCH_ID = "aran_twin_cables_14x10";

  const loadRecordById = async (id: string) => {
    if (patches.length === 0) await refreshLibraryList();
    const rec =
      patches.find((p) => p.id === id) ??
      patches.find((p) => p.id === DEFAULT_PATCH_ID) ??
      patches.find((p) => p.id === "aran_diamond_15x12") ??
      patches[0];
    if (!rec) return;
    activeRecordId = rec.id;
    activeSource = rec.source;
    patchName = rec.name;
    patchNameInput.value = rec.name;
    grid = patchToGrid(rec.patch);
    knittingMode = rec.patch.knittingMode;
    bottomEdge = rec.patch.bottomEdge;
    topEdge = rec.patch.topEdge;
    dirty = false;
    selectionRect = null;
    selectionAnchor = null;
    history.clear();
    patchSelect.value = rec.id;

    const savedRow1 = await library.getRowTracker(rec.id);
    activeRow0 = Math.max(0, Math.min(grid.length - 1, savedRow1 - 1));
    showNotice("");
    renderChart();
    requestAnimationFrame(fitChartToViewport);
    callbacks.onPatchChanged(rec.patch, { id: rec.id, source: rec.source, dirty: false });
  };

  patchSelect.addEventListener("change", () => {
    const val = patchSelect.value;
    if (!val) {
      activeRecordId = null;
      activeSource = "unsaved";
      patchName = "新規編み図 10×10";
      patchNameInput.value = patchName;
      grid = createBlankGrid(10, 10, "k");
      knittingMode = "flat";
      bottomEdge = "open";
      topEdge = "open";
      activeRow0 = 0;
      dirty = false;
      history.clear();
      renderChart();
      requestAnimationFrame(fitChartToViewport);
      notifyParentIfValid();
    } else {
      void loadRecordById(val);
    }
  });

  q("#ceBtnNew").addEventListener("click", () => {
    patchSelect.value = "";
    patchSelect.dispatchEvent(new Event("change"));
    setMode("stamp");
  });

  q("#ceBtnSave").addEventListener("click", async () => {
    try {
      const p = buildCurrentPatch();
      const csv = gridToCsv(patchToGrid(p), {
        name: patchName || "マイ編み図",
        knittingMode: p.knittingMode,
        bottomEdge: p.bottomEdge,
        topEdge: p.topEdge,
      });
      const saved = await library.saveUserPatch(csv, {
        name: patchName || "マイ編み図",
        overwriteId: activeSource === "user" ? activeRecordId : null,
      });
      activeRecordId = saved.id;
      activeSource = "user";
      dirty = false;
      await refreshLibraryList();
      showNotice(`「${saved.name}」を端末に保存しました`);
      callbacks.onPatchChanged(saved.patch, { id: saved.id, source: "user", dirty: false });
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err), true);
    }
  });

  q("#ceBtnDup").addEventListener("click", async () => {
    try {
      const p = buildCurrentPatch();
      const csv = gridToCsv(patchToGrid(p), {
        name: `${patchName || "編み図"} (コピー)`,
        knittingMode: p.knittingMode,
        bottomEdge: p.bottomEdge,
        topEdge: p.topEdge,
      });
      const saved = await library.saveUserPatch(csv, {
        name: `${patchName || "編み図"} (コピー)`,
        overwriteId: null,
      });
      await refreshLibraryList();
      await loadRecordById(saved.id);
      showNotice(`コピー「${saved.name}」を作成しました`);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err), true);
    }
  });

  btnDel.addEventListener("click", async () => {
    if (activeSource !== "user" || !activeRecordId) return;
    await library.deleteUserPatch(activeRecordId);
    activeRecordId = null;
    await refreshLibraryList();
    const fallback =
      patches.find((p) => p.id === DEFAULT_PATCH_ID) ??
      patches.find((p) => p.id === "aran_diamond_15x12") ??
      patches[0];
    if (fallback) await loadRecordById(fallback.id);
    showNotice("マイ編み図を削除しました");
  });

  q<HTMLInputElement>("#ceImportCsv").addEventListener("change", async (ev) => {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const stem = file.name.replace(/\.[^.]+$/, "");
      const saved = await library.importPatchCsv(text, stem);
      await refreshLibraryList();
      await loadRecordById(saved.id);
      showNotice(`CSV「${file.name}」を読み込みました`);
    } catch (err) {
      showNotice(`CSV 読込エラー: ${err instanceof Error ? err.message : String(err)}`, true);
    } finally {
      input.value = "";
    }
  });

  q("#ceExportCsv").addEventListener("click", () => {
    try {
      const p = buildCurrentPatch();
      const { filename, content } = library.exportPatchCsvFile(p, activeRecordId ?? "keito_patch");
      triggerTextDownload(filename, content, "text/csv;charset=utf-8");
      showNotice(`${filename} を書き出しました`);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err), true);
    }
  });

  q("#ceExportSvg").addEventListener("click", () => {
    try {
      const svgSheet = buildPrintableChartSheetSvg({
        title: patchName || "KEITO 編み図",
        grid,
        knittingMode,
        bottomEdge,
        topEdge,
        yarn: callbacks.getActiveYarn(),
        estimatedYarnLengthM: callbacks.getEstimatedYarnLengthM(),
        blankK,
      });
      const safeStem = (activeRecordId || "keito_chart").replace(/[^a-zA-Z0-9_-]+/g, "_");
      triggerTextDownload(`${safeStem}_chart.svg`, svgSheet, "image/svg+xml;charset=utf-8");
      showNotice(`ベクター編み図シート (${safeStem}_chart.svg) を出力しました`);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err), true);
    }
  });

  q("#ceBtnPreview3D").addEventListener("click", () => {
    try {
      const p = buildCurrentPatch();
      callbacks.onPatchChanged(p, { id: activeRecordId, source: activeSource, dirty });
      callbacks.onRequest3DPreview();
    } catch (err) {
      showNotice(`3D 更新エラー: ${err instanceof Error ? err.message : String(err)}`, true);
    }
  });

  renderPalette();
  renderChart();

  return {
    getCurrentPatch: buildCurrentPatch,
    getCurrentRecordMeta: () => ({ id: activeRecordId, source: activeSource, name: patchName }),
    loadRecordById,
    refreshLibraryList,
    setDimCompletedRows(dim: boolean) {
      dimCompletedRows = dim;
      dimCompletedCheck.checked = dim;
      renderChart();
    },
  };
}
