/**
 * 4-Card Exclusive 3-Mode Touch Yarn Editor (`mobile/src/ui/yarnEditor.ts`).
 * Mirrors desktop KEITO Studio's clean mental model:
 * - Sticky header with live single-strand preview (`strandPreview.ts`) + save/duplicate/delete/YAML I/O
 * - Card 1: Basic Info
 * - Card 2: Color (`solid` | `melange` | `tweed` | `gradient` + Oklab ribbon + 1-cycle 3D preview)
 * - Card 3: Exclusive 3-Mode Thickness/Gauge/Mechanics (`label` | `simple` | `manual`)
 * - Card 4: Surface (fuzz / luster / twist / slub with parent toggle)
 */

import {
  computeLabelPhysics,
  computeSimpleGaugeSpec,
  getEffectiveCompressibility,
  getEffectiveCycleLengthM,
  getEffectiveElasticity,
  getNormalizedGauge,
  getYarnDiameterMm,
  PLUMP_LOOP_LENGTH_RATIO,
  STANDARD_ASPECT_RATIO,
  STANDARD_LOOP_LENGTH_RATIO,
  type ColorConfig,
  type FiberBlendItem,
  type FiberType,
  type GaugeConfig,
  type GradientRepeatMode,
  type GradientStop,
  type LabelSpecConfig,
  type Patch,
  type SpinningStyle,
  type YarnConfig,
} from "../core/index.ts";
import {
  triggerTextDownload,
  type KeitoLibraryService,
  type LibraryYarnRecord,
} from "../storage/library.ts";
import { isHaloActive } from "../viewer/haloComposer.ts";
import { renderStrandPreview } from "../viewer/strandPreview.ts";
import {
  BLEND_PRESETS,
  detectYarnSpecMode,
  drawGradientRibbon,
  FIBER_OPTIONS,
  FUZZ_PRESETS,
  JAPANESE_WEIGHT_PRESETS,
  planGradientCycleSwatch,
  type ManualGaugeMode,
  type YarnSpecMode,
} from "./yarnLogic.ts";

export interface YarnEditorCallbacks {
  onYarnChanged(yarn: YarnConfig, meta: { id: string; source: "preset" | "user"; dirty: boolean }): void;
  onRequest3DPreview(): void;
  onRequestGradientCyclePreview(previewYarn: YarnConfig, previewPatch: Patch, summaryLabel: string): void;
}

export interface YarnEditorHandle {
  getCurrentYarn(): YarnConfig;
  getCurrentRecordId(): string;
  loadRecordById(id: string): Promise<void>;
  refreshLibraryList(): Promise<void>;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function round2(v: number): number {
  return Math.round(v * 100) / 100;
}

export function mountYarnEditor(
  root: HTMLElement,
  library: KeitoLibraryService,
  callbacks: YarnEditorCallbacks,
): YarnEditorHandle {
  let yarns: LibraryYarnRecord[] = [];
  const DEFAULT_YARN_ID = "undyed_heather_bulky";
  let activeRecordId = DEFAULT_YARN_ID;
  let activeSource: "preset" | "user" = "preset";
  let dirty = false;

  // Mutable editor state cleanly separated by exclusive mode
  let yarnName = "";
  let yarnDescription = "";

  // Card 2: Color state
  let colorPattern: ColorConfig["pattern"] = "solid";
  let solidColor = "#c9a87c";
  let solidVariation = 0.05;
  let melangeColors: string[] = ["#68788c", "#a3aebc"];
  let melangeWeights: number[] = [60, 40];
  let melangeGranularity = 0.35;
  let tweedBaseColor = "#5a534a";
  let tweedBaseVariation = 0.07;
  let tweedNepColors: string[] = ["#c45b3b", "#d9b44a", "#3d6a7a"];
  let tweedNepSizeMm = 1.6;
  let tweedNepFreq = 0.35;
  let gradStops: GradientStop[] = [
    { color: "#c95b42", length_m: 4.5 },
    { color: "#d8a448", length_m: 4.5 },
    { color: "#3d6b82", length_m: 4.5 },
  ];
  let gradTransition = 0.45;
  let gradRepeatMode: GradientRepeatMode = "cycle";
  let gradStartOffset = 0.0;
  let gradVariation = 0.04;
  let gradScaleMode: "auto" | number = "auto";

  // Card 3: Exclusive 3-Mode Thickness / Gauge / Mechanics state
  let specMode: YarnSpecMode = "simple";
  let labelGaugeStitches = 18.0;
  let labelGaugeRows = 24.0;
  let labelWeightG = 25.0;
  let labelLengthM = 44.0;
  let labelSpinningStyle: SpinningStyle = "standard";
  let labelFibers: FiberBlendItem[] = [{ fiber: "wool", percent: 100 }];
  let labelOverrideDiameter = false;
  let labelManualDiameterMm = 2.74;

  let simpleGaugeStitches = 18.0;
  let simpleGaugeRows = 24.0;
  let simpleStyle: SpinningStyle = "standard";

  let manualDiameterMm = 2.6;
  let manualGaugeMode: ManualGaugeMode = "absolute";
  let manualGaugeStitches = 18.0;
  let manualGaugeRows = 24.0;
  let manualLoopRatio = STANDARD_LOOP_LENGTH_RATIO;
  let manualAspectRatio = STANDARD_ASPECT_RATIO;
  let manualComp = 0.35;
  let manualElas = 0.72;

  // Card 4: Surface state
  let fuzzDensity = 0.12;
  let fuzzLengthMm = 0.9;
  let lusterRoughness = 0.78;
  let lusterSheen = 0.55;
  let twistPlies = 4;
  let twistDirection: "S" | "Z" = "S";
  let twistPitchMm = 7.5;
  let twistDefinition = 0.70;
  let slubEnabled = false;
  let slubAmplitude = 0.25;
  let slubPitchMm = 32.0;
  let slubIrregularity = 0.40;
  let slubAffectPhysics = false;

  root.innerHTML = `
    <div class="yarn-pane">
      <!-- Sticky Top Header with Real-Time Single-Strand Preview -->
      <div class="yarn-sticky-header">
        <div class="chart-file-row">
          <select id="yeYarnSelect" class="select-input chart-select" aria-label="毛糸選択"></select>
          <button type="button" id="yeBtnSave" class="btn btn-primary btn-sm">保存</button>
          <button type="button" id="yeBtnDup" class="btn btn-sm">複製</button>
          <button type="button" id="yeBtnDel" class="btn btn-sm btn-danger-soft" hidden>削除</button>
        </div>
        <div class="strand-preview-wrap">
          <canvas id="yeStrandCanvas" class="strand-preview-canvas" width="360" height="92" aria-label="1本糸リアルタイムプレビュー"></canvas>
          <span id="yeStrandTag" class="strand-preview-tag mono">—</span>
        </div>
        <div class="chart-file-row">
          <label class="btn btn-sm file-btn">
            YAML読込<input type="file" id="yeImportYaml" accept=".yaml,.yml" hidden />
          </label>
          <button type="button" id="yeExportYaml" class="btn btn-sm">YAML保存</button>
          <button type="button" id="yeBtnPreview3D" class="btn btn-accent btn-sm">▶ 3D更新</button>
        </div>
        <div id="yeNotice" class="chart-alert" hidden></div>
      </div>

      <div class="yarn-cards-scroll">
        <!-- Card 1: Basic Info -->
        <section class="control-card">
          <span class="field-label">1. 基本情報</span>
          <label class="form-row">
            <span class="sub-label">糸の名前</span>
            <input type="text" id="yeName" class="text-input" placeholder="例: 並太メリノウール" />
          </label>
          <label class="form-row">
            <span class="sub-label">メモ</span>
            <input type="text" id="yeDesc" class="text-input" placeholder="ロット・品番・使用感など" />
          </label>
        </section>

        <!-- Card 2: Color -->
        <section class="control-card">
          <span class="field-label">2. 🎨 カラー設定</span>
          <div class="seg-row four-col" id="yeColorSeg" role="group" aria-label="カラーパターン">
            <button type="button" class="seg-btn is-active" data-cpat="solid">単色</button>
            <button type="button" class="seg-btn" data-cpat="melange">杢</button>
            <button type="button" class="seg-btn" data-cpat="tweed">ツイード</button>
            <button type="button" class="seg-btn" data-cpat="gradient">段染め</button>
          </div>

          <!-- Solid -->
          <div id="yePanelSolid" class="sub-panel">
            <div class="inline-pair">
              <label class="sub-label">ベース色 <input type="color" id="yeSolidColor" class="color-input" /></label>
              <label class="range-field">明暗ムラ <span id="yeSolidVarVal" class="mono">0.05</span>
                <input type="range" id="yeSolidVar" min="0" max="0.35" step="0.01" />
              </label>
            </div>
          </div>

          <!-- Melange -->
          <div id="yePanelMelange" class="sub-panel" hidden>
            <div id="yeMelangeList" class="dynamic-list"></div>
            <button type="button" id="yeAddMelange" class="btn btn-xs">＋ 杢カラー追加</button>
            <label class="range-field">粒度（霜降り ⇄ 引き揃え） <span id="yeMelGranVal" class="mono">0.35</span>
              <input type="range" id="yeMelGran" min="0" max="1" step="0.02" />
            </label>
          </div>

          <!-- Tweed -->
          <div id="yePanelTweed" class="sub-panel" hidden>
            <div class="inline-pair">
              <label class="sub-label">地色 <input type="color" id="yeTweedBase" class="color-input" /></label>
              <label class="range-field">地色ムラ <span id="yeTweedVarVal" class="mono">0.07</span>
                <input type="range" id="yeTweedVar" min="0" max="0.35" step="0.01" />
              </label>
            </div>
            <div id="yeTweedNepList" class="dynamic-list"></div>
            <button type="button" id="yeAddNep" class="btn btn-xs">＋ ネップ色追加</button>
            <div class="inline-pair">
              <label class="range-field">ネップ径 <span id="yeNepSizeVal" class="mono">1.6mm</span>
                <input type="range" id="yeNepSize" min="0.5" max="4.0" step="0.1" />
              </label>
              <label class="range-field">頻度 <span id="yeNepFreqVal" class="mono">0.35</span>
                <input type="range" id="yeNepFreq" min="0.05" max="1.0" step="0.05" />
              </label>
            </div>
          </div>

          <!-- Gradient -->
          <div id="yePanelGradient" class="sub-panel" hidden>
            <canvas id="yeGradRibbon" class="grad-ribbon-canvas" width="320" height="22" aria-label="Oklab配色リボン"></canvas>
            <div id="yeGradSummary" class="meta-line mono"></div>
            <div id="yeGradList" class="dynamic-list"></div>
            <div class="chip-row">
              <button type="button" id="yeAddGradStop" class="btn btn-xs">＋ 色を追加</button>
              <button type="button" id="yeEvenGradStops" class="btn btn-xs">長さを均等揃え</button>
            </div>
            <div class="seg-row three-col" id="yeGradRepeatSeg">
              <button type="button" class="seg-btn is-active" data-rep="cycle">循環 A→B→A</button>
              <button type="button" class="seg-btn" data-rep="ping_pong">折返し</button>
              <button type="button" class="seg-btn" data-rep="clamp">片道1玉</button>
            </div>
            <div class="inline-pair">
              <label class="range-field">境界ぼかし <span id="yeGradTransVal" class="mono">0.45</span>
                <input type="range" id="yeGradTrans" min="0" max="1" step="0.02" />
              </label>
              <label class="range-field">開始位置 <span id="yeGradOffVal" class="mono">0%</span>
                <input type="range" id="yeGradOff" min="0" max="0.99" step="0.01" />
              </label>
            </div>
            <label class="range-field">単色区間ムラ <span id="yeGradVarVal" class="mono">0.04</span>
              <input type="range" id="yeGradVar" min="0" max="0.35" step="0.01" />
            </label>
            <div class="grad-preview-box">
              <select id="yeGradScale" class="select-mini" aria-label="1サイクル縮尺">
                <option value="auto" selected>縮尺: 自動</option>
                <option value="1">1/1 (実寸)</option>
                <option value="2">1/2</option>
                <option value="5">1/5</option>
                <option value="10">1/10</option>
                <option value="20">1/20</option>
                <option value="50">1/50</option>
              </select>
              <button type="button" id="yeBtnGradCycle3D" class="btn btn-xs btn-accent-soft">
                🧶 1サイクルをメリヤス3Dで確認
              </button>
            </div>
          </div>
        </section>

        <!-- Card 3: Exclusive 3-Mode Thickness, Gauge & Mechanics -->
        <section class="control-card">
          <div class="card-title-row">
            <span class="field-label">3. 📐 太さ・ゲージ・物性</span>
            <span id="yeEffectiveSummary" class="pill pill-muted mono">—</span>
          </div>
          <div class="seg-row three-col" id="yeSpecModeSeg" role="group" aria-label="太さ・物性モード">
            <button type="button" class="seg-btn" data-smode="label">🏷️ 市販ラベル</button>
            <button type="button" class="seg-btn is-active" data-smode="simple">📏 かんたん</button>
            <button type="button" class="seg-btn" data-smode="manual">🔧 手動</button>
          </div>

          <!-- Mode A: Commercial Label -->
          <div id="yeModeLabel" class="sub-panel" hidden>
            <div class="inline-pair">
              <label class="mini-field">10cm 目数 <input type="number" id="yeLblSts" step="0.5" min="4" max="60" class="num-sm" /></label>
              <label class="mini-field">10cm 段数 <input type="number" id="yeLblRows" step="0.5" min="4" max="80" class="num-sm" /></label>
            </div>
            <div class="inline-pair">
              <label class="mini-field">玉重さ (g) <input type="number" id="yeLblWeight" step="1" min="5" max="500" class="num-sm" /></label>
              <label class="mini-field">糸長 (m) <input type="number" id="yeLblLen" step="1" min="5" max="2000" class="num-sm" /></label>
            </div>
            <div class="seg-row three-col" id="yeLblStyleSeg">
              <button type="button" class="seg-btn" data-lstyle="crisp">強撚</button>
              <button type="button" class="seg-btn is-active" data-lstyle="standard">標準</button>
              <button type="button" class="seg-btn" data-lstyle="bulky">バルキー</button>
            </div>
            <div id="yeBlendChips" class="chip-row"></div>
            <div id="yeFiberList" class="dynamic-list"></div>
            <button type="button" id="yeAddFiber" class="btn btn-xs">＋ 素材を追加</button>
            <div id="yeLabelCalcBox" class="calc-readout mono"></div>

            <div class="label-override-box">
              <label class="mini-check">
                <input type="checkbox" id="yeLblOverrideCheck" /> 有効太さを微調整 (0.01mm)
              </label>
              <div id="yeLblOverrideControls" class="inline-pair" hidden>
                <input type="number" id="yeLblManualDia" step="0.01" min="0.5" max="12" class="num-sm" />
                <button type="button" id="yeLblResetDia" class="btn btn-xs">推奨値に戻す</button>
              </div>
            </div>
            <button type="button" id="yeLblApplySurface" class="btn btn-xs btn-accent-soft">
              ✨ 混率から毛羽・光沢・撚りをセット
            </button>
          </div>

          <!-- Mode B: Simple Gauge -->
          <div id="yeModeSimple" class="sub-panel">
            <div id="yeWeightChips" class="chip-row"></div>
            <div class="inline-pair">
              <label class="mini-field">10cm 目数 <input type="number" id="yeSimpSts" step="0.5" min="4" max="60" class="num-sm" /></label>
              <label class="mini-field">10cm 段数 <input type="number" id="yeSimpRows" step="0.5" min="4" max="80" class="num-sm" /></label>
            </div>
            <div class="seg-row three-col" id="yeSimpStyleSeg">
              <button type="button" class="seg-btn" data-sstyle="crisp">すっきり強撚</button>
              <button type="button" class="seg-btn is-active" data-sstyle="standard">標準</button>
              <button type="button" class="seg-btn" data-sstyle="bulky">ふっくら</button>
            </div>
          </div>

          <!-- Mode C: Custom Manual -->
          <div id="yeModeManual" class="sub-panel" hidden>
            <div class="inline-pair">
              <label class="mini-field">有効太さ (mm) <input type="number" id="yeManDiaNum" step="0.01" min="0.5" max="12" class="num-sm" /></label>
              <input type="range" id="yeManDiaRange" min="0.6" max="8.0" step="0.02" />
            </div>
            <div class="seg-row three-col" id="yeManGaugeSeg">
              <button type="button" class="seg-btn is-active" data-mgmode="absolute">10cm目×段</button>
              <button type="button" class="seg-btn" data-mgmode="auto">太さ比例</button>
              <button type="button" class="seg-btn" data-mgmode="relative">比率 λ・α</button>
            </div>
            <div id="yeManAbsRow" class="inline-pair">
              <label class="mini-field">10cm 目数 <input type="number" id="yeManSts" step="0.5" min="4" max="60" class="num-sm" /></label>
              <label class="mini-field">10cm 段数 <input type="number" id="yeManRows" step="0.5" min="4" max="80" class="num-sm" /></label>
            </div>
            <div id="yeManRelRow" class="inline-pair" hidden>
              <label class="mini-field">λ (ループ長比) <input type="number" id="yeManLam" step="0.05" min="4.5" max="14" class="num-sm" /></label>
              <label class="mini-field">α (縦横比) <input type="number" id="yeManAsp" step="0.02" min="0.4" max="1.2" class="num-sm" /></label>
            </div>
            <div class="inline-pair">
              <label class="range-field">柔らかさ(圧縮) <span id="yeManCompVal" class="mono">0.35</span>
                <input type="range" id="yeManComp" min="0.05" max="1.0" step="0.02" />
              </label>
              <label class="range-field">弾性(コシ) <span id="yeManElasVal" class="mono">0.72</span>
                <input type="range" id="yeManElas" min="0.05" max="1.0" step="0.02" />
              </label>
            </div>
          </div>
        </section>

        <!-- Card 4: Surface (Fuzz, Luster, Twist, Slub) -->
        <section class="control-card">
          <span class="field-label">4. ✨ 表面の質感・撚り・スラブ</span>
          <div class="chip-row" id="yeFuzzChips"></div>
          <div class="inline-pair">
            <label class="range-field">毛羽密度 <span id="yeFuzzDensVal" class="mono">0.12</span>
              <input type="range" id="yeFuzzDens" min="0" max="1" step="0.02" />
            </label>
            <label class="range-field">毛羽長さ <span id="yeFuzzLenVal" class="mono">0.9mm</span>
              <input type="range" id="yeFuzzLen" min="0" max="5.0" step="0.1" />
            </label>
          </div>
          <div class="inline-pair">
            <label class="range-field">粗さ(マット) <span id="yeRoughVal" class="mono">0.78</span>
              <input type="range" id="yeRough" min="0.30" max="0.96" step="0.02" />
            </label>
            <label class="range-field">光沢(Sheen) <span id="yeSheenVal" class="mono">0.55</span>
              <input type="range" id="yeSheen" min="0" max="1" step="0.02" />
            </label>
          </div>
          <div class="inline-pair">
            <label class="mini-field">プライ数 <input type="number" id="yeTwistPlies" min="1" max="8" step="1" class="num-mini" /></label>
            <label class="mini-field">撚り方向
              <select id="yeTwistDir" class="select-mini">
                <option value="S">S撚り</option>
                <option value="Z">Z撚り</option>
              </select>
            </label>
          </div>
          <div class="inline-pair">
            <label class="range-field">撚りピッチ <span id="yeTwistPitchVal" class="mono">7.5mm</span>
              <input type="range" id="yeTwistPitch" min="2.5" max="20" step="0.5" />
            </label>
            <label class="range-field">撚り凹凸 <span id="yeTwistDefVal" class="mono">0.70</span>
              <input type="range" id="yeTwistDef" min="0" max="1" step="0.02" />
            </label>
          </div>

          <div class="slub-box">
            <label class="mini-check">
              <input type="checkbox" id="yeSlubEnable" /> スラブ（太細ムラ）をつける
            </label>
            <div class="inline-pair">
              <label class="range-field">太細強さ <span id="yeSlubAmpVal" class="mono">0.25</span>
                <input type="range" id="yeSlubAmp" min="0.05" max="0.65" step="0.02" disabled />
              </label>
              <label class="range-field">周期 <span id="yeSlubPitchVal" class="mono">32mm</span>
                <input type="range" id="yeSlubPitch" min="10" max="120" step="2" disabled />
              </label>
            </div>
            <div class="inline-pair">
              <label class="range-field">不規則さ <span id="yeSlubIrrVal" class="mono">0.40</span>
                <input type="range" id="yeSlubIrr" min="0" max="1" step="0.05" disabled />
              </label>
              <label class="mini-check">
                <input type="checkbox" id="yeSlubPhys" disabled /> 物理衝突にも反映
              </label>
            </div>
          </div>
        </section>
      </div>
    </div>
  `;

  const q = <T extends HTMLElement>(sel: string): T => {
    const el = root.querySelector(sel);
    if (!el) throw new Error(`Missing yarn editor element ${sel}`);
    return el as T;
  };

  const yarnSelect = q<HTMLSelectElement>("#yeYarnSelect");
  const strandCanvas = q<HTMLCanvasElement>("#yeStrandCanvas");
  const strandTag = q<HTMLSpanElement>("#yeStrandTag");
  const btnDel = q<HTMLButtonElement>("#yeBtnDel");
  const notice = q<HTMLDivElement>("#yeNotice");
  const effSummary = q<HTMLSpanElement>("#yeEffectiveSummary");

  const showNotice = (msg: string, isError = false) => {
    if (!msg) {
      notice.hidden = true;
      notice.textContent = "";
      return;
    }
    notice.hidden = false;
    notice.className = isError ? "chart-alert is-error" : "chart-alert is-ok";
    notice.textContent = msg;
  };

  const buildCurrentColorConfig = (): ColorConfig => {
    if (colorPattern === "solid") {
      return { pattern: "solid", base_color: solidColor, variation: solidVariation };
    }
    if (colorPattern === "melange") {
      return {
        pattern: "melange",
        colors: melangeColors.slice(0, 4),
        weights: melangeWeights.slice(0, melangeColors.length),
        granularity: melangeGranularity,
      };
    }
    if (colorPattern === "tweed") {
      return {
        pattern: "tweed",
        base_color: tweedBaseColor,
        base_variation: tweedBaseVariation,
        nep_colors: tweedNepColors.slice(0, 4),
        nep_weights: null,
        nep_size_mm: tweedNepSizeMm,
        nep_frequency: tweedNepFreq,
      };
    }
    return {
      pattern: "gradient",
      stops: gradStops.map((s) => ({ color: s.color, length_m: Math.max(0.01, s.length_m) })),
      transition: gradTransition,
      repeat_mode: gradRepeatMode,
      start_offset: gradStartOffset,
      variation: gradVariation,
    };
  };

  const buildCurrentYarnConfig = (): YarnConfig => {
    let diameterMm: number;
    let comp: number;
    let elas: number;
    let gauge: GaugeConfig;
    let labelSpec: LabelSpecConfig | null = null;

    if (specMode === "label") {
      labelSpec = {
        ball_weight_g: clamp(labelWeightG, 5, 1000),
        ball_length_m: clamp(labelLengthM, 5, 5000),
        fibers: labelFibers.length > 0 ? labelFibers : [{ fiber: "wool", percent: 100 }],
        spinning_style: labelSpinningStyle,
      };
      const est = computeLabelPhysics(labelSpec, {
        stitches_per_10cm: labelGaugeStitches,
        rows_per_10cm: labelGaugeRows,
        diameter_mm: labelOverrideDiameter ? labelManualDiameterMm : null,
      });
      diameterMm = labelOverrideDiameter ? clamp(labelManualDiameterMm, 0.5, 12) : est.recommended_diameter_mm;
      comp = est.compressibility;
      elas = est.elasticity;
      gauge = {
        mode: "absolute",
        stitches_per_10cm: clamp(labelGaugeStitches, 4, 80),
        rows_per_10cm: clamp(labelGaugeRows, 4, 100),
      };
    } else if (specMode === "simple") {
      const spec = computeSimpleGaugeSpec(simpleGaugeStitches, simpleStyle);
      diameterMm = spec.diameter_mm;
      comp = spec.compressibility;
      elas = spec.elasticity;
      gauge = {
        mode: "absolute",
        stitches_per_10cm: clamp(simpleGaugeStitches, 4, 80),
        rows_per_10cm: clamp(simpleGaugeRows, 4, 100),
      };
    } else {
      diameterMm = clamp(manualDiameterMm, 0.5, 12);
      comp = clamp(manualComp, 0.05, 1.0);
      elas = clamp(manualElas, 0.05, 1.0);
      if (manualGaugeMode === "absolute") {
        gauge = {
          mode: "absolute",
          stitches_per_10cm: clamp(manualGaugeStitches, 4, 80),
          rows_per_10cm: clamp(manualGaugeRows, 4, 100),
        };
      } else if (manualGaugeMode === "auto") {
        gauge = {
          mode: "relative",
          loop_length_ratio: comp >= 0.65 ? PLUMP_LOOP_LENGTH_RATIO : STANDARD_LOOP_LENGTH_RATIO,
          aspect_ratio: STANDARD_ASPECT_RATIO,
        };
      } else {
        gauge = {
          mode: "relative",
          loop_length_ratio: clamp(manualLoopRatio, 4.5, 15.0),
          aspect_ratio: clamp(manualAspectRatio, 0.4, 1.25),
        };
      }
    }

    const plump = comp >= 0.65;
    return {
      schema_version: 1,
      id: activeRecordId,
      name: yarnName.trim() || "マイ毛糸",
      description: yarnDescription.trim(),
      color: buildCurrentColorConfig(),
      thickness: {
        radius_mm: round2(diameterMm) / 2.0,
        plump,
        compressibility: round2(comp),
        elasticity: round2(elas),
        slub: {
          amplitude: slubEnabled ? slubAmplitude : 0.0,
          pitch_mm: slubPitchMm,
          irregularity: slubIrregularity,
          affect_physics: slubEnabled ? slubAffectPhysics : false,
        },
      },
      gauge,
      surface: {
        twist: {
          plies: Math.max(1, Math.min(8, Math.round(twistPlies))),
          direction: twistDirection,
          pitch_mm: twistPitchMm,
          definition: twistDefinition,
        },
        fuzz: {
          density: fuzzDensity,
          length_mm: fuzzLengthMm,
        },
        luster: {
          roughness: lusterRoughness,
          sheen: lusterSheen,
        },
      },
      label_spec: labelSpec,
    };
  };

  let strandTimer: number | null = null;
  const scheduleLiveUpdate = (markDirty = true) => {
    if (markDirty) dirty = true;
    const cfg = buildCurrentYarnConfig();
    const ng = getNormalizedGauge(cfg);
    effSummary.textContent = `Ø${getYarnDiameterMm(cfg).toFixed(2)}mm · ${ng.stitches_per_10cm.toFixed(1)}×${ng.rows_per_10cm.toFixed(1)}`;

    // Update label readout if in label mode
    if (specMode === "label" && cfg.label_spec) {
      const est = computeLabelPhysics(cfg.label_spec, {
        stitches_per_10cm: labelGaugeStitches,
        rows_per_10cm: labelGaugeRows,
        diameter_mm: labelOverrideDiameter ? labelManualDiameterMm : null,
      });
      q("#yeLabelCalcBox").textContent =
        `${est.tex.toFixed(0)} tex (${est.meters_per_gram.toFixed(2)} m/g) · ` +
        `純繊維Ø ${est.core_diameter_mm.toFixed(2)}mm · 空隙率 ${(est.air_fraction * 100).toFixed(0)}% · ` +
        `推奨Ø ${est.recommended_diameter_mm.toFixed(2)}mm · 圧縮 ${est.compressibility.toFixed(2)} / 弾性 ${est.elasticity.toFixed(2)}`;
    }

    if (colorPattern === "gradient" && cfg.color.pattern === "gradient") {
      drawGradientRibbon(q<HTMLCanvasElement>("#yeGradRibbon"), cfg.color);
      const plan = planGradientCycleSwatch(cfg, gradScaleMode);
      q("#yeGradSummary").textContent = `1サイクル: ${getEffectiveCycleLengthM(cfg.color).toFixed(1)}m · ${plan.summaryLabel}`;
    }

    // Throttled live single-strand preview (~20ms)
    if (strandTimer !== null) window.clearTimeout(strandTimer);
    strandTimer = window.setTimeout(() => {
      strandTimer = null;
      const metrics = renderStrandPreview(strandCanvas, cfg, { spanMm: 54.0 });
      strandTag.textContent = `${isHaloActive(cfg) ? "2層起毛" : "クリア"} · ${metrics.elapsedMs.toFixed(0)}ms`;
    }, 30);

    callbacks.onYarnChanged(cfg, { id: activeRecordId, source: activeSource, dirty });
  };

  // Dynamic list renderers (Melange, Tweed Neps, Gradient Stops, Label Fibers)
  const renderMelangeList = () => {
    const host = q("#yeMelangeList");
    host.innerHTML = "";
    melangeColors.forEach((hex, idx) => {
      const row = document.createElement("div");
      row.className = "dyn-row";
      row.innerHTML = `
        <input type="color" value="${hex}" class="color-input" />
        <input type="number" value="${melangeWeights[idx] ?? 50}" min="1" max="100" class="num-mini" />
        <span class="sub-label">%</span>
        ${melangeColors.length > 2 ? `<button type="button" class="btn btn-xs">×</button>` : ""}
      `;
      row.querySelector<HTMLInputElement>('input[type="color"]')!.addEventListener("input", (e) => {
        melangeColors[idx] = (e.currentTarget as HTMLInputElement).value;
        scheduleLiveUpdate();
      });
      row.querySelector<HTMLInputElement>('input[type="number"]')!.addEventListener("input", (e) => {
        melangeWeights[idx] = Math.max(1, Number((e.currentTarget as HTMLInputElement).value) || 1);
        scheduleLiveUpdate();
      });
      row.querySelector("button")?.addEventListener("click", () => {
        melangeColors.splice(idx, 1);
        melangeWeights.splice(idx, 1);
        renderMelangeList();
        scheduleLiveUpdate();
      });
      host.appendChild(row);
    });
  };

  const renderTweedNepList = () => {
    const host = q("#yeTweedNepList");
    host.innerHTML = "";
    tweedNepColors.forEach((hex, idx) => {
      const row = document.createElement("div");
      row.className = "dyn-row";
      row.innerHTML = `
        <span class="sub-label">ネップ${idx + 1}</span>
        <input type="color" value="${hex}" class="color-input" />
        ${tweedNepColors.length > 1 ? `<button type="button" class="btn btn-xs">×</button>` : ""}
      `;
      row.querySelector<HTMLInputElement>('input[type="color"]')!.addEventListener("input", (e) => {
        tweedNepColors[idx] = (e.currentTarget as HTMLInputElement).value;
        scheduleLiveUpdate();
      });
      row.querySelector("button")?.addEventListener("click", () => {
        tweedNepColors.splice(idx, 1);
        renderTweedNepList();
        scheduleLiveUpdate();
      });
      host.appendChild(row);
    });
  };

  const renderGradientList = () => {
    const host = q("#yeGradList");
    host.innerHTML = "";
    gradStops.forEach((st, idx) => {
      const row = document.createElement("div");
      row.className = "dyn-row";
      row.innerHTML = `
        <input type="color" value="${st.color}" class="color-input" />
        <input type="number" value="${st.length_m}" min="0.1" max="2000" step="0.5" class="num-sm" />
        <span class="sub-label">m</span>
        <button type="button" class="btn btn-xs" data-act="up" ${idx === 0 ? "disabled" : ""}>↑</button>
        <button type="button" class="btn btn-xs" data-act="dn" ${idx === gradStops.length - 1 ? "disabled" : ""}>↓</button>
        ${gradStops.length > 2 ? `<button type="button" class="btn btn-xs" data-act="rm">×</button>` : ""}
      `;
      row.querySelector<HTMLInputElement>('input[type="color"]')!.addEventListener("input", (e) => {
        gradStops[idx] = { ...gradStops[idx], color: (e.currentTarget as HTMLInputElement).value };
        scheduleLiveUpdate();
      });
      row.querySelector<HTMLInputElement>('input[type="number"]')!.addEventListener("input", (e) => {
        gradStops[idx] = {
          ...gradStops[idx],
          length_m: Math.max(0.05, Number((e.currentTarget as HTMLInputElement).value) || 0.5),
        };
        scheduleLiveUpdate();
      });
      row.querySelector('[data-act="up"]')?.addEventListener("click", () => {
        if (idx <= 0) return;
        [gradStops[idx - 1], gradStops[idx]] = [gradStops[idx], gradStops[idx - 1]];
        renderGradientList();
        scheduleLiveUpdate();
      });
      row.querySelector('[data-act="dn"]')?.addEventListener("click", () => {
        if (idx >= gradStops.length - 1) return;
        [gradStops[idx + 1], gradStops[idx]] = [gradStops[idx], gradStops[idx + 1]];
        renderGradientList();
        scheduleLiveUpdate();
      });
      row.querySelector('[data-act="rm"]')?.addEventListener("click", () => {
        gradStops.splice(idx, 1);
        renderGradientList();
        scheduleLiveUpdate();
      });
      host.appendChild(row);
    });
  };

  const renderFiberList = () => {
    const host = q("#yeFiberList");
    host.innerHTML = "";
    labelFibers.forEach((item, idx) => {
      const row = document.createElement("div");
      row.className = "dyn-row";
      const opts = FIBER_OPTIONS.map(
        (f) => `<option value="${f.value}" ${f.value === item.fiber ? "selected" : ""}>${f.label}</option>`,
      ).join("");
      row.innerHTML = `
        <select class="select-mini">${opts}</select>
        <input type="number" value="${item.percent}" min="1" max="100" step="5" class="num-mini" />
        <span class="sub-label">%</span>
        ${labelFibers.length > 1 ? `<button type="button" class="btn btn-xs">×</button>` : ""}
      `;
      row.querySelector("select")!.addEventListener("change", (e) => {
        labelFibers[idx] = { ...labelFibers[idx], fiber: (e.currentTarget as HTMLSelectElement).value as FiberType };
        scheduleLiveUpdate();
      });
      row.querySelector<HTMLInputElement>("input")!.addEventListener("input", (e) => {
        labelFibers[idx] = { ...labelFibers[idx], percent: Math.max(1, Number((e.currentTarget as HTMLInputElement).value) || 1) };
        scheduleLiveUpdate();
      });
      row.querySelector("button")?.addEventListener("click", () => {
        labelFibers.splice(idx, 1);
        renderFiberList();
        scheduleLiveUpdate();
      });
      host.appendChild(row);
    });
  };

  const syncAllDomFromState = () => {
    btnDel.hidden = activeSource !== "user";
    q<HTMLInputElement>("#yeName").value = yarnName;
    q<HTMLInputElement>("#yeDesc").value = yarnDescription;

    // Color mode tabs
    for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeColorSeg .seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.cpat === colorPattern);
    }
    q("#yePanelSolid").hidden = colorPattern !== "solid";
    q("#yePanelMelange").hidden = colorPattern !== "melange";
    q("#yePanelTweed").hidden = colorPattern !== "tweed";
    q("#yePanelGradient").hidden = colorPattern !== "gradient";

    q<HTMLInputElement>("#yeSolidColor").value = solidColor;
    q<HTMLInputElement>("#yeSolidVar").value = String(solidVariation);
    q("#yeSolidVarVal").textContent = solidVariation.toFixed(2);
    q<HTMLInputElement>("#yeMelGran").value = String(melangeGranularity);
    q("#yeMelGranVal").textContent = melangeGranularity.toFixed(2);
    q<HTMLInputElement>("#yeTweedBase").value = tweedBaseColor;
    q<HTMLInputElement>("#yeTweedVar").value = String(tweedBaseVariation);
    q("#yeTweedVarVal").textContent = tweedBaseVariation.toFixed(2);
    q<HTMLInputElement>("#yeNepSize").value = String(tweedNepSizeMm);
    q("#yeNepSizeVal").textContent = `${tweedNepSizeMm.toFixed(1)}mm`;
    q<HTMLInputElement>("#yeNepFreq").value = String(tweedNepFreq);
    q("#yeNepFreqVal").textContent = tweedNepFreq.toFixed(2);

    for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeGradRepeatSeg .seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.rep === gradRepeatMode);
    }
    q<HTMLInputElement>("#yeGradTrans").value = String(gradTransition);
    q("#yeGradTransVal").textContent = gradTransition.toFixed(2);
    q<HTMLInputElement>("#yeGradOff").value = String(gradStartOffset);
    q("#yeGradOffVal").textContent = `${Math.round(gradStartOffset * 100)}%`;
    q<HTMLInputElement>("#yeGradVar").value = String(gradVariation);
    q("#yeGradVarVal").textContent = gradVariation.toFixed(2);

    renderMelangeList();
    renderTweedNepList();
    renderGradientList();

    // Card 3 exclusive 3-mode
    for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeSpecModeSeg .seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.smode === specMode);
    }
    q("#yeModeLabel").hidden = specMode !== "label";
    q("#yeModeSimple").hidden = specMode !== "simple";
    q("#yeModeManual").hidden = specMode !== "manual";

    q<HTMLInputElement>("#yeLblSts").value = String(labelGaugeStitches);
    q<HTMLInputElement>("#yeLblRows").value = String(labelGaugeRows);
    q<HTMLInputElement>("#yeLblWeight").value = String(labelWeightG);
    q<HTMLInputElement>("#yeLblLen").value = String(labelLengthM);
    for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeLblStyleSeg .seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.lstyle === labelSpinningStyle);
    }
    q<HTMLInputElement>("#yeLblOverrideCheck").checked = labelOverrideDiameter;
    q("#yeLblOverrideControls").hidden = !labelOverrideDiameter;
    q<HTMLInputElement>("#yeLblManualDia").value = labelManualDiameterMm.toFixed(2);
    renderFiberList();

    q<HTMLInputElement>("#yeSimpSts").value = String(simpleGaugeStitches);
    q<HTMLInputElement>("#yeSimpRows").value = String(simpleGaugeRows);
    for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeSimpStyleSeg .seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.sstyle === simpleStyle);
    }

    q<HTMLInputElement>("#yeManDiaNum").value = manualDiameterMm.toFixed(2);
    q<HTMLInputElement>("#yeManDiaRange").value = String(manualDiameterMm);
    for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeManGaugeSeg .seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.mgmode === manualGaugeMode);
    }
    q("#yeManAbsRow").hidden = manualGaugeMode !== "absolute";
    q("#yeManRelRow").hidden = manualGaugeMode !== "relative";
    q<HTMLInputElement>("#yeManSts").value = String(manualGaugeStitches);
    q<HTMLInputElement>("#yeManRows").value = String(manualGaugeRows);
    q<HTMLInputElement>("#yeManLam").value = manualLoopRatio.toFixed(2);
    q<HTMLInputElement>("#yeManAsp").value = manualAspectRatio.toFixed(2);
    q<HTMLInputElement>("#yeManComp").value = String(manualComp);
    q("#yeManCompVal").textContent = manualComp.toFixed(2);
    q<HTMLInputElement>("#yeManElas").value = String(manualElas);
    q("#yeManElasVal").textContent = manualElas.toFixed(2);

    // Card 4: Surface
    q<HTMLInputElement>("#yeFuzzDens").value = String(fuzzDensity);
    q("#yeFuzzDensVal").textContent = fuzzDensity.toFixed(2);
    q<HTMLInputElement>("#yeFuzzLen").value = String(fuzzLengthMm);
    q("#yeFuzzLenVal").textContent = `${fuzzLengthMm.toFixed(1)}mm`;
    q<HTMLInputElement>("#yeRough").value = String(lusterRoughness);
    q("#yeRoughVal").textContent = lusterRoughness.toFixed(2);
    q<HTMLInputElement>("#yeSheen").value = String(lusterSheen);
    q("#yeSheenVal").textContent = lusterSheen.toFixed(2);
    q<HTMLInputElement>("#yeTwistPlies").value = String(twistPlies);
    q<HTMLSelectElement>("#yeTwistDir").value = twistDirection;
    q<HTMLInputElement>("#yeTwistPitch").value = String(twistPitchMm);
    q("#yeTwistPitchVal").textContent = `${twistPitchMm.toFixed(1)}mm`;
    q<HTMLInputElement>("#yeTwistDef").value = String(twistDefinition);
    q("#yeTwistDefVal").textContent = twistDefinition.toFixed(2);

    q<HTMLInputElement>("#yeSlubEnable").checked = slubEnabled;
    q<HTMLInputElement>("#yeSlubAmp").value = String(slubAmplitude);
    q("#yeSlubAmpVal").textContent = slubAmplitude.toFixed(2);
    q<HTMLInputElement>("#yeSlubPitch").value = String(slubPitchMm);
    q("#yeSlubPitchVal").textContent = `${Math.round(slubPitchMm)}mm`;
    q<HTMLInputElement>("#yeSlubIrr").value = String(slubIrregularity);
    q("#yeSlubIrrVal").textContent = slubIrregularity.toFixed(2);
    q<HTMLInputElement>("#yeSlubPhys").checked = slubAffectPhysics;

    q<HTMLInputElement>("#yeSlubAmp").disabled = !slubEnabled;
    q<HTMLInputElement>("#yeSlubPitch").disabled = !slubEnabled;
    q<HTMLInputElement>("#yeSlubIrr").disabled = !slubEnabled;
    q<HTMLInputElement>("#yeSlubPhys").disabled = !slubEnabled;
  };

  const populateFromRecord = (rec: LibraryYarnRecord) => {
    activeRecordId = rec.id;
    activeSource = rec.source;
    dirty = false;
    const y = rec.config;

    yarnName = y.name;
    yarnDescription = y.description ?? "";

    // Reset color transient fields cleanly
    colorPattern = y.color.pattern;
    if (y.color.pattern === "solid") {
      solidColor = y.color.base_color.toLowerCase();
      solidVariation = y.color.variation;
    } else if (y.color.pattern === "melange") {
      melangeColors = y.color.colors.map((c) => c.toLowerCase());
      melangeWeights = y.color.weights
        ? [...y.color.weights]
        : melangeColors.map(() => Math.round(100 / melangeColors.length));
      melangeGranularity = y.color.granularity;
    } else if (y.color.pattern === "tweed") {
      tweedBaseColor = y.color.base_color.toLowerCase();
      tweedBaseVariation = y.color.base_variation;
      tweedNepColors = y.color.nep_colors.map((c) => c.toLowerCase());
      tweedNepSizeMm = y.color.nep_size_mm;
      tweedNepFreq = y.color.nep_frequency;
    } else {
      gradStops = y.color.stops.map((s) => ({ color: s.color.toLowerCase(), length_m: s.length_m }));
      gradTransition = y.color.transition;
      gradRepeatMode = y.color.repeat_mode;
      gradStartOffset = y.color.start_offset;
      gradVariation = y.color.variation;
    }

    // Zero-drift Card 3 mode auto-detection + full reset of transient fields
    const detected = detectYarnSpecMode(y);
    const ng = getNormalizedGauge(y);
    const dia = round2(getYarnDiameterMm(y));
    const sts = y.gauge.mode === "absolute" ? y.gauge.stitches_per_10cm : round2(ng.stitches_per_10cm);
    const rows = y.gauge.mode === "absolute" ? y.gauge.rows_per_10cm : round2(ng.rows_per_10cm);

    specMode = detected.specMode;
    simpleStyle = detected.simpleStyle;
    manualGaugeMode = detected.manualGaugeMode;
    labelOverrideDiameter = detected.labelOverrideDiameter;
    labelManualDiameterMm = dia;

    labelGaugeStitches = sts;
    labelGaugeRows = rows;
    simpleGaugeStitches = sts;
    simpleGaugeRows = rows;
    manualGaugeStitches = sts;
    manualGaugeRows = rows;
    manualDiameterMm = dia;
    manualLoopRatio = y.gauge.mode === "relative" ? y.gauge.loop_length_ratio : ng.loop_length_ratio;
    manualAspectRatio = y.gauge.mode === "relative" ? y.gauge.aspect_ratio : ng.aspect_ratio;
    manualComp = getEffectiveCompressibility(y.thickness);
    manualElas = getEffectiveElasticity(y.thickness);

    if (y.label_spec) {
      labelWeightG = y.label_spec.ball_weight_g;
      labelLengthM = y.label_spec.ball_length_m;
      labelSpinningStyle = y.label_spec.spinning_style;
      labelFibers = y.label_spec.fibers.map((f) => ({ ...f }));
    } else {
      labelWeightG = 25.0;
      labelLengthM = 44.0;
      labelSpinningStyle = detected.simpleStyle;
      labelFibers = [{ fiber: "wool", percent: 100 }];
    }

    // Card 4: Surface
    fuzzDensity = y.surface.fuzz.density;
    fuzzLengthMm = y.surface.fuzz.length_mm;
    lusterRoughness = y.surface.luster.roughness;
    lusterSheen = y.surface.luster.sheen;
    twistPlies = y.surface.twist.plies;
    twistDirection = y.surface.twist.direction;
    twistPitchMm = y.surface.twist.pitch_mm;
    twistDefinition = y.surface.twist.definition;
    slubEnabled = y.thickness.slub.amplitude > 0;
    slubAmplitude = slubEnabled ? y.thickness.slub.amplitude : 0.25;
    slubPitchMm = y.thickness.slub.pitch_mm;
    slubIrregularity = y.thickness.slub.irregularity;
    slubAffectPhysics = y.thickness.slub.affect_physics;

    yarnSelect.value = rec.id;
    showNotice("");
    syncAllDomFromState();
    scheduleLiveUpdate(false);
  };

  // Build preset chips
  const weightChips = q("#yeWeightChips");
  for (const w of JAPANESE_WEIGHT_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-xs";
    btn.textContent = w.label;
    btn.addEventListener("click", () => {
      simpleGaugeStitches = w.stitches;
      simpleGaugeRows = w.rows;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
    weightChips.appendChild(btn);
  }

  const blendChips = q("#yeBlendChips");
  for (const bp of BLEND_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-xs";
    btn.textContent = bp.label;
    btn.addEventListener("click", () => {
      labelSpinningStyle = bp.style;
      labelFibers = bp.fibers.map((f) => ({ ...f }));
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
    blendChips.appendChild(btn);
  }

  const fuzzChips = q("#yeFuzzChips");
  for (const fp of Object.values(FUZZ_PRESETS)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-xs";
    btn.textContent = fp.label;
    btn.addEventListener("click", () => {
      fuzzDensity = fp.density;
      fuzzLengthMm = fp.length_mm;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
    fuzzChips.appendChild(btn);
  }

  // Event bindings
  q<HTMLInputElement>("#yeName").addEventListener("input", (e) => {
    yarnName = (e.currentTarget as HTMLInputElement).value;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeDesc").addEventListener("input", (e) => {
    yarnDescription = (e.currentTarget as HTMLInputElement).value;
    scheduleLiveUpdate();
  });

  for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeColorSeg .seg-btn")) {
    btn.addEventListener("click", () => {
      colorPattern = btn.dataset.cpat as ColorConfig["pattern"];
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
  }
  q<HTMLInputElement>("#yeSolidColor").addEventListener("input", (e) => {
    solidColor = (e.currentTarget as HTMLInputElement).value;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSolidVar").addEventListener("input", (e) => {
    solidVariation = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeSolidVarVal").textContent = solidVariation.toFixed(2);
    scheduleLiveUpdate();
  });
  q("#yeAddMelange").addEventListener("click", () => {
    if (melangeColors.length >= 4) return;
    melangeColors.push("#b09b84");
    melangeWeights.push(30);
    renderMelangeList();
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeMelGran").addEventListener("input", (e) => {
    melangeGranularity = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeMelGranVal").textContent = melangeGranularity.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeTweedBase").addEventListener("input", (e) => {
    tweedBaseColor = (e.currentTarget as HTMLInputElement).value;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeTweedVar").addEventListener("input", (e) => {
    tweedBaseVariation = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeTweedVarVal").textContent = tweedBaseVariation.toFixed(2);
    scheduleLiveUpdate();
  });
  q("#yeAddNep").addEventListener("click", () => {
    if (tweedNepColors.length >= 4) return;
    tweedNepColors.push("#d9b44a");
    renderTweedNepList();
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeNepSize").addEventListener("input", (e) => {
    tweedNepSizeMm = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeNepSizeVal").textContent = `${tweedNepSizeMm.toFixed(1)}mm`;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeNepFreq").addEventListener("input", (e) => {
    tweedNepFreq = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeNepFreqVal").textContent = tweedNepFreq.toFixed(2);
    scheduleLiveUpdate();
  });

  q("#yeAddGradStop").addEventListener("click", () => {
    if (gradStops.length >= 10) return;
    gradStops.push({ color: "#7aa08a", length_m: 4.5 });
    renderGradientList();
    scheduleLiveUpdate();
  });
  q("#yeEvenGradStops").addEventListener("click", () => {
    const total = gradStops.reduce((a, b) => a + b.length_m, 0);
    const each = Math.max(0.1, round2(total / gradStops.length));
    gradStops = gradStops.map((s) => ({ ...s, length_m: each }));
    renderGradientList();
    scheduleLiveUpdate();
  });
  for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeGradRepeatSeg .seg-btn")) {
    btn.addEventListener("click", () => {
      gradRepeatMode = btn.dataset.rep as GradientRepeatMode;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
  }
  q<HTMLInputElement>("#yeGradTrans").addEventListener("input", (e) => {
    gradTransition = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeGradTransVal").textContent = gradTransition.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeGradOff").addEventListener("input", (e) => {
    gradStartOffset = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeGradOffVal").textContent = `${Math.round(gradStartOffset * 100)}%`;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeGradVar").addEventListener("input", (e) => {
    gradVariation = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeGradVarVal").textContent = gradVariation.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLSelectElement>("#yeGradScale").addEventListener("change", (e) => {
    const v = (e.currentTarget as HTMLSelectElement).value;
    gradScaleMode = v === "auto" ? "auto" : Number(v);
    scheduleLiveUpdate(false);
  });
  q("#yeBtnGradCycle3D").addEventListener("click", () => {
    const cur = buildCurrentYarnConfig();
    if (cur.color.pattern !== "gradient") return;
    const plan = planGradientCycleSwatch(cur, gradScaleMode);
    callbacks.onRequestGradientCyclePreview(plan.previewYarn, plan.previewPatch, plan.summaryLabel);
  });

  // Card 3 Exclusive mode switching (explicit one-way carry-over without cross-mode leaks)
  for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeSpecModeSeg .seg-btn")) {
    btn.addEventListener("click", () => {
      const next = btn.dataset.smode as YarnSpecMode;
      if (next === specMode) return;
      const curCfg = buildCurrentYarnConfig();
      const curDia = round2(getYarnDiameterMm(curCfg));
      const curNg = getNormalizedGauge(curCfg);
      if (next === "manual") {
        manualDiameterMm = curDia;
        manualGaugeStitches = round2(curNg.stitches_per_10cm);
        manualGaugeRows = round2(curNg.rows_per_10cm);
        manualComp = getEffectiveCompressibility(curCfg.thickness);
        manualElas = getEffectiveElasticity(curCfg.thickness);
      } else if (next === "simple") {
        simpleGaugeStitches = round2(curNg.stitches_per_10cm);
        simpleGaugeRows = round2(curNg.rows_per_10cm);
      } else {
        labelGaugeStitches = round2(curNg.stitches_per_10cm);
        labelGaugeRows = round2(curNg.rows_per_10cm);
      }
      specMode = next;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
  }

  q<HTMLInputElement>("#yeLblSts").addEventListener("input", (e) => {
    labelGaugeStitches = Number((e.currentTarget as HTMLInputElement).value) || 18;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeLblRows").addEventListener("input", (e) => {
    labelGaugeRows = Number((e.currentTarget as HTMLInputElement).value) || 24;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeLblWeight").addEventListener("input", (e) => {
    labelWeightG = Number((e.currentTarget as HTMLInputElement).value) || 25;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeLblLen").addEventListener("input", (e) => {
    labelLengthM = Number((e.currentTarget as HTMLInputElement).value) || 44;
    scheduleLiveUpdate();
  });
  for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeLblStyleSeg .seg-btn")) {
    btn.addEventListener("click", () => {
      labelSpinningStyle = btn.dataset.lstyle as SpinningStyle;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
  }
  q("#yeAddFiber").addEventListener("click", () => {
    if (labelFibers.length >= 5) return;
    labelFibers.push({ fiber: "nylon", percent: 20 });
    renderFiberList();
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeLblOverrideCheck").addEventListener("change", (e) => {
    labelOverrideDiameter = (e.currentTarget as HTMLInputElement).checked;
    if (labelOverrideDiameter) {
      const est = computeLabelPhysics(
        {
          ball_weight_g: labelWeightG,
          ball_length_m: labelLengthM,
          fibers: labelFibers,
          spinning_style: labelSpinningStyle,
        },
        {
          stitches_per_10cm: labelGaugeStitches,
          rows_per_10cm: labelGaugeRows,
        },
      );
      labelManualDiameterMm = est.recommended_diameter_mm;
    }
    syncAllDomFromState();
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeLblManualDia").addEventListener("input", (e) => {
    labelManualDiameterMm = Number((e.currentTarget as HTMLInputElement).value) || 2.5;
    scheduleLiveUpdate();
  });
  q("#yeLblResetDia").addEventListener("click", () => {
    labelOverrideDiameter = false;
    syncAllDomFromState();
    scheduleLiveUpdate();
  });
  q("#yeLblApplySurface").addEventListener("click", () => {
    const est = computeLabelPhysics(
      {
        ball_weight_g: labelWeightG,
        ball_length_m: labelLengthM,
        fibers: labelFibers,
        spinning_style: labelSpinningStyle,
      },
      {
        stitches_per_10cm: labelGaugeStitches,
        rows_per_10cm: labelGaugeRows,
      },
    );
    fuzzDensity = est.fuzz_density;
    fuzzLengthMm = est.fuzz_length_mm;
    lusterRoughness = est.roughness;
    lusterSheen = est.sheen;
    twistDefinition = est.twist_definition;
    syncAllDomFromState();
    scheduleLiveUpdate();
    showNotice("混率から毛羽・光沢・撚り凹凸をセットしました");
  });

  // Simple mode
  q<HTMLInputElement>("#yeSimpSts").addEventListener("input", (e) => {
    simpleGaugeStitches = Number((e.currentTarget as HTMLInputElement).value) || 18;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSimpRows").addEventListener("input", (e) => {
    simpleGaugeRows = Number((e.currentTarget as HTMLInputElement).value) || 24;
    scheduleLiveUpdate();
  });
  for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeSimpStyleSeg .seg-btn")) {
    btn.addEventListener("click", () => {
      simpleStyle = btn.dataset.sstyle as SpinningStyle;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
  }

  // Manual mode
  q<HTMLInputElement>("#yeManDiaNum").addEventListener("input", (e) => {
    manualDiameterMm = Number((e.currentTarget as HTMLInputElement).value) || 2.6;
    q<HTMLInputElement>("#yeManDiaRange").value = String(manualDiameterMm);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeManDiaRange").addEventListener("input", (e) => {
    manualDiameterMm = Number((e.currentTarget as HTMLInputElement).value);
    q<HTMLInputElement>("#yeManDiaNum").value = manualDiameterMm.toFixed(2);
    scheduleLiveUpdate();
  });
  for (const btn of root.querySelectorAll<HTMLButtonElement>("#yeManGaugeSeg .seg-btn")) {
    btn.addEventListener("click", () => {
      manualGaugeMode = btn.dataset.mgmode as ManualGaugeMode;
      syncAllDomFromState();
      scheduleLiveUpdate();
    });
  }
  q<HTMLInputElement>("#yeManSts").addEventListener("input", (e) => {
    manualGaugeStitches = Number((e.currentTarget as HTMLInputElement).value) || 18;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeManRows").addEventListener("input", (e) => {
    manualGaugeRows = Number((e.currentTarget as HTMLInputElement).value) || 24;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeManLam").addEventListener("input", (e) => {
    manualLoopRatio = Number((e.currentTarget as HTMLInputElement).value) || STANDARD_LOOP_LENGTH_RATIO;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeManAsp").addEventListener("input", (e) => {
    manualAspectRatio = Number((e.currentTarget as HTMLInputElement).value) || STANDARD_ASPECT_RATIO;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeManComp").addEventListener("input", (e) => {
    manualComp = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeManCompVal").textContent = manualComp.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeManElas").addEventListener("input", (e) => {
    manualElas = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeManElasVal").textContent = manualElas.toFixed(2);
    scheduleLiveUpdate();
  });

  // Card 4: Surface
  q<HTMLInputElement>("#yeFuzzDens").addEventListener("input", (e) => {
    fuzzDensity = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeFuzzDensVal").textContent = fuzzDensity.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeFuzzLen").addEventListener("input", (e) => {
    fuzzLengthMm = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeFuzzLenVal").textContent = `${fuzzLengthMm.toFixed(1)}mm`;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeRough").addEventListener("input", (e) => {
    lusterRoughness = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeRoughVal").textContent = lusterRoughness.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSheen").addEventListener("input", (e) => {
    lusterSheen = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeSheenVal").textContent = lusterSheen.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeTwistPlies").addEventListener("input", (e) => {
    twistPlies = Number((e.currentTarget as HTMLInputElement).value) || 4;
    scheduleLiveUpdate();
  });
  q<HTMLSelectElement>("#yeTwistDir").addEventListener("change", (e) => {
    twistDirection = (e.currentTarget as HTMLSelectElement).value as "S" | "Z";
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeTwistPitch").addEventListener("input", (e) => {
    twistPitchMm = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeTwistPitchVal").textContent = `${twistPitchMm.toFixed(1)}mm`;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeTwistDef").addEventListener("input", (e) => {
    twistDefinition = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeTwistDefVal").textContent = twistDefinition.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSlubEnable").addEventListener("change", (e) => {
    slubEnabled = (e.currentTarget as HTMLInputElement).checked;
    syncAllDomFromState();
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSlubAmp").addEventListener("input", (e) => {
    slubAmplitude = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeSlubAmpVal").textContent = slubAmplitude.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSlubPitch").addEventListener("input", (e) => {
    slubPitchMm = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeSlubPitchVal").textContent = `${Math.round(slubPitchMm)}mm`;
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSlubIrr").addEventListener("input", (e) => {
    slubIrregularity = Number((e.currentTarget as HTMLInputElement).value);
    q("#yeSlubIrrVal").textContent = slubIrregularity.toFixed(2);
    scheduleLiveUpdate();
  });
  q<HTMLInputElement>("#yeSlubPhys").addEventListener("change", (e) => {
    slubAffectPhysics = (e.currentTarget as HTMLInputElement).checked;
    scheduleLiveUpdate();
  });

  // Library actions
  const refreshLibraryList = async () => {
    yarns = await library.listYarns();
    yarnSelect.innerHTML = "";
    const userItems = yarns.filter((y) => y.source === "user");
    const presetItems = yarns
      .filter((y) => y.source === "preset")
      .sort(
        (a, b) =>
          getYarnDiameterMm(b.config) - getYarnDiameterMm(a.config) ||
          a.id.localeCompare(b.id),
      );

    if (userItems.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "マイ糸帳 (保存済み)";
      for (const y of userItems) {
        const opt = document.createElement("option");
        opt.value = y.id;
        opt.textContent = `★ ${y.name}`;
        grp.appendChild(opt);
      }
      yarnSelect.appendChild(grp);
    }

    const pGrp = document.createElement("optgroup");
    pGrp.label = "内蔵プリセット（読取専用）";
    for (const y of presetItems) {
      const opt = document.createElement("option");
      opt.value = y.id;
      opt.textContent = y.name;
      pGrp.appendChild(opt);
    }
    yarnSelect.appendChild(pGrp);
    yarnSelect.value = activeRecordId;
  };

  const loadRecordById = async (id: string) => {
    if (yarns.length === 0) await refreshLibraryList();
    const rec =
      yarns.find((y) => y.id === id) ??
      yarns.find((y) => y.id === DEFAULT_YARN_ID) ??
      yarns.find((y) => y.id === "wool_solid_aran") ??
      yarns[0];
    if (!rec) return;
    populateFromRecord(rec);
  };

  yarnSelect.addEventListener("change", () => {
    void loadRecordById(yarnSelect.value);
  });

  q("#yeBtnSave").addEventListener("click", async () => {
    try {
      const cfg = buildCurrentYarnConfig();
      const saved = await library.saveUserYarn(cfg, {
        overwriteId: activeSource === "user" ? activeRecordId : null,
      });
      activeRecordId = saved.id;
      activeSource = "user";
      dirty = false;
      await refreshLibraryList();
      btnDel.hidden = false;
      showNotice(`「${saved.name}」を端末に保存しました`);
      callbacks.onYarnChanged(saved.config, { id: saved.id, source: "user", dirty: false });
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err), true);
    }
  });

  q("#yeBtnDup").addEventListener("click", async () => {
    try {
      const cfg = buildCurrentYarnConfig();
      const saved = await library.saveUserYarn(
        { ...cfg, name: `${cfg.name} (コピー)` },
        { overwriteId: null },
      );
      await refreshLibraryList();
      await loadRecordById(saved.id);
      showNotice(`コピー「${saved.name}」を作成しました`);
    } catch (err) {
      showNotice(err instanceof Error ? err.message : String(err), true);
    }
  });

  btnDel.addEventListener("click", async () => {
    if (activeSource !== "user") return;
    await library.deleteUserYarn(activeRecordId);
    await refreshLibraryList();
    const fallback =
      yarns.find((y) => y.id === DEFAULT_YARN_ID) ??
      yarns.find((y) => y.id === "wool_solid_aran") ??
      yarns[0];
    if (fallback) await loadRecordById(fallback.id);
    showNotice("マイ糸を削除しました");
  });

  q<HTMLInputElement>("#yeImportYaml").addEventListener("change", async (ev) => {
    const input = ev.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const saved = await library.importYarnYaml(text);
      await refreshLibraryList();
      await loadRecordById(saved.id);
      showNotice(`YAML「${file.name}」を読み込みました`);
    } catch (err) {
      showNotice(`YAML 読込エラー: ${err instanceof Error ? err.message : String(err)}`, true);
    } finally {
      input.value = "";
    }
  });

  q("#yeExportYaml").addEventListener("click", () => {
    const cfg = buildCurrentYarnConfig();
    const { filename, content } = library.exportYarnYamlFile(cfg);
    triggerTextDownload(filename, content, "text/yaml;charset=utf-8");
    showNotice(`${filename} を書き出しました`);
  });

  q("#yeBtnPreview3D").addEventListener("click", () => {
    callbacks.onRequest3DPreview();
  });

  return {
    getCurrentYarn: buildCurrentYarnConfig,
    getCurrentRecordId: () => activeRecordId,
    loadRecordById,
    refreshLibraryList,
  };
}
