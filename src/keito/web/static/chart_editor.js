/**
 * KEITO Studio — Japanese JIS Knitting Chart SVG Editor Module (Phase 3-1)
 *
 * Grid coordinate convention (matches `PatchRecord` and SPEC.md Section 3):
 * - `grid[r][c]` is in bottom-to-top knitting order: `r = 0` is Row 1 (bottom), `r = H - 1` is Row H (top).
 * - Columns `c = 0 .. W - 1` run left-to-right (RS view).
 * - Japanese column rulers display right-to-left: rightmost col (`c = W - 1`) = `1`, leftmost (`c = 0`) = `W`.
 *
 * Performance architecture for large charts (64x64 up to 120x100 = 12,000 cells):
 * - Renders a single master `<svg>` with shared `<defs><symbol>` basic stitches instanced via `<use>`.
 * - O(1) pointer coordinate hit-testing (no per-cell DOM event listeners).
 * - Per-row incremental DOM patching batched via `requestAnimationFrame` during drag painting.
 * - Instant zoom (`8px..36px`) by scaling `<svg>` dimensions + adaptive ruler label thinning.
 */

const SVG_NS = "http://www.w3.org/2000/svg";
const UNIT_W = 36;
const UNIT_H = 30;
const RULER_W_PX = 34;
const RULER_H_PX = 22;

const MAX_COLS = 120;
const MAX_ROWS = 100;
const MIN_CELL_PX = 8;
const MAX_CELL_PX = 36;
const DEFAULT_CELL_PX = 30;

const MAX_HISTORY = 100;
const DEFAULT_NEW_ROWS = 10;
const DEFAULT_NEW_COLS = 10;

/**
 * Modular JIS L 0201 standard knitting symbol registry.
 * Structured by category so Phase 3-2 (`decreases`, `increases`, `no_stitch`) plugs in directly.
 */
export const SYMBOL_CATEGORIES = [
  {
    id: "basic",
    title: "基本目（ドラッグ塗り可）",
    kind: "basic",
    columns: 2,
    defaultOpen: true,
    items: [
      {
        token: "k",
        label: "表目",
        fullName: "表目",
        tooltip: "表目 — 表面から見て縦のV字になる基本の編み目 [k]",
      },
      {
        token: "p",
        label: "裏目",
        fullName: "裏目",
        tooltip: "裏目 — 表面から見て横の波目が出る基本の編み目 [p]",
      },
      {
        token: "kt",
        label: "ねじり目",
        fullName: "ねじり目",
        tooltip: "ねじり目（ねじり表目）— 目の根元が半回転ねじれた表目 [kt]",
      },
      {
        token: "pt",
        label: "裏ねじり目",
        fullName: "裏ねじり目",
        tooltip: "裏ねじり目 — 目の根元が半回転ねじれた裏目 [pt]",
      },
      {
        token: "sl",
        label: "すべり目",
        fullName: "すべり目",
        tooltip: "すべり目 — 編まずに右針へ移し、渡り糸を裏側へ渡します [sl]",
      },
      {
        token: "fl",
        label: "浮き目",
        fullName: "浮き目",
        tooltip: "浮き目 — 編まずに右針へ移し、渡り糸を表側へ渡します [fl]",
      },
      {
        token: "mb",
        label: "玉編み",
        fullName: "玉編み",
        tooltip: "玉編み（ボッブル）— 1目から編み出して立体的な玉を作ります [mb]",
      },
    ],
  },
  {
    id: "cables",
    title: "交差編み（クリック配置）",
    kind: "cable",
    columns: 1,
    defaultOpen: true,
    items: [
      {
        token: "CL(k/k)",
        label: "左上1目交差",
        fullName: "左上1目交差",
        tooltip: "左上1目交差 — 右の表1目が手前を通り左へ交差します [CL(k/k)]",
      },
      {
        token: "CR(k/k)",
        label: "右上1目交差",
        fullName: "右上1目交差",
        tooltip: "右上1目交差 — 左の表1目が手前を通り右へ交差します [CR(k/k)]",
      },
      {
        token: "CL(kk/kk)",
        label: "左上2目交差",
        fullName: "左上2目交差",
        tooltip: "左上2目交差 — 右の表2目が手前を通り左へ交差します [CL(kk/kk)]",
      },
      {
        token: "CR(kk/kk)",
        label: "右上2目交差",
        fullName: "右上2目交差",
        tooltip: "右上2目交差 — 左の表2目が手前を通り右へ交差します [CR(kk/kk)]",
      },
      {
        token: "CL(kkk/kkk)",
        label: "左上3目交差",
        fullName: "左上3目交差",
        tooltip: "左上3目交差 — 右の表3目が手前を通り左へ交差します [CL(kkk/kkk)]",
      },
      {
        token: "CR(kkk/kkk)",
        label: "右上3目交差",
        fullName: "右上3目交差",
        tooltip: "右上3目交差 — 左の表3目が手前を通り右へ交差します [CR(kkk/kkk)]",
      },
      {
        token: "CL(kk/p)",
        label: "左上2目×裏1目",
        fullName: "左上2目×裏1目交差（左へ移動）",
        tooltip:
          "左上2目×裏1目交差（左へ移動）— 表2目が手前を通り左へ1目移動し、裏1目が奥を通ります [CL(kk/p)]",
      },
      {
        token: "CR(p/kk)",
        label: "右上裏1目×2目",
        fullName: "右上裏1目×2目交差（右へ移動）",
        tooltip:
          "右上裏1目×2目交差（右へ移動）— 表2目が手前を通り右へ1目移動し、裏1目が奥を通ります [CR(p/kk)]",
      },
      {
        token: "CR(kk/p)",
        label: "右上2目×裏1目",
        fullName: "右上2目×裏1目交差",
        tooltip:
          "右上2目×裏1目交差 — 裏1目が手前を通り右へ、表2目が奥を通り左へ移動します [CR(kk/p)]",
      },
      {
        token: "CL(p/kk)",
        label: "左上裏1目×2目",
        fullName: "左上裏1目×2目交差",
        tooltip:
          "左上裏1目×2目交差 — 裏1目が手前を通り左へ、表2目が奥を通り右へ移動します [CL(p/kk)]",
      },
    ],
  },
  {
    id: "decreases",
    title: "減らし目（表・裏）",
    kind: "basic",
    columns: 2,
    defaultOpen: false,
    items: [
      {
        token: "k2tog",
        label: "左上2目一度",
        fullName: "左上2目一度",
        tooltip: "左上2目一度 (2→1) — 左の目が手前に重なり右上(/)へ傾きます [k2tog]",
      },
      {
        token: "skp",
        label: "右上2目一度",
        fullName: "右上2目一度",
        tooltip: "右上2目一度 (2→1) — 右の目が手前に重なり左上(\\)へ傾きます [skp / ssk]",
      },
      {
        token: "cdd",
        label: "中上3目一度",
        fullName: "中上3目一度",
        tooltip: "中上3目一度 (3→1) — 中央の目が手前で直立し左右が背後へ収束します [cdd]",
      },
      {
        token: "k3tog",
        label: "左上3目一度",
        fullName: "左上3目一度",
        tooltip: "左上3目一度 (3→1) — 一番左の目が手前に重なり右上(/)へ傾きます [k3tog]",
      },
      {
        token: "sk2p",
        label: "右上3目一度",
        fullName: "右上3目一度",
        tooltip: "右上3目一度 (3→1) — 一番右の目が手前に重なり左上(\\)へ傾きます [sk2p]",
      },
      {
        token: "p2tog",
        label: "裏左上2目一度",
        fullName: "裏目の左上2目一度",
        tooltip: "裏目の左上2目一度 (2→1) — 表面に裏目の横山が出る左上2目一度 [p2tog]",
      },
      {
        token: "ssp",
        label: "裏右上2目一度",
        fullName: "裏目の右上2目一度",
        tooltip: "裏目の右上2目一度 (2→1) — 表面に裏目の横山が出る右上2目一度 [ssp]",
      },
      {
        token: "p3tog_c",
        label: "裏中上3目一度",
        fullName: "裏目の中上3目一度",
        tooltip: "裏目の中上3目一度 (3→1) — 表面に裏目の横山が出る中上3目一度 [p3tog_c]",
      },
      {
        token: "p3tog",
        label: "裏左上3目一度",
        fullName: "裏目の左上3目一度",
        tooltip: "裏目の左上3目一度 (3→1) — 表面に裏目の横山が出る左上3目一度 [p3tog]",
      },
      {
        token: "sssp",
        label: "裏右上3目一度",
        fullName: "裏目の右上3目一度",
        tooltip: "裏目の右上3目一度 (3→1) — 表面に裏目の横山が出る右上3目一度 [sssp]",
      },
    ],
  },
  {
    id: "increases",
    title: "増し目・かけ目",
    kind: "mixed",
    columns: 2,
    defaultOpen: false,
    items: [
      {
        token: "yo",
        label: "かけ目",
        fullName: "かけ目",
        tooltip: "かけ目 (0→1) — 針に糸を掛けて自然な透かし穴（アイレット）を作ります [yo]",
      },
      {
        token: "m1r",
        label: "右ねじり増し目",
        fullName: "右ねじり増し目",
        tooltip: "右ねじり増し目 (0→1) — 渡り糸を引き上げてねじり、穴を開けず1目増やします [m1r]",
      },
      {
        token: "m1l",
        label: "左ねじり増し目",
        fullName: "左ねじり増し目",
        tooltip: "左ねじり増し目 (0→1) — 渡り糸を引き上げて左向きにねじり1目増やします [m1l]",
      },
      {
        token: "m1rp",
        label: "裏右ねじり増",
        fullName: "裏目の右ねじり増し目",
        tooltip: "裏目の右ねじり増し目 (0→1) — 裏目仕様の右ねじり増し目 [m1rp]",
      },
      {
        token: "m1lp",
        label: "裏左ねじり増",
        fullName: "裏目の左ねじり増し目",
        tooltip: "裏目の左ねじり増し目 (0→1) — 裏目仕様の左ねじり増し目 [m1lp]",
      },
      {
        token: "m1_loop",
        label: "巻き増し目",
        fullName: "巻き増し目",
        tooltip: "巻き増し目 (0→1) — 糸をe字にひねって1目増やします [m1_loop]",
      },
      {
        token: "inc_r",
        label: "右増し目 (2幅)",
        fullName: "右増し目",
        tooltip: "右増し目 (1→2・幅2目) — 1目から表2目を右へ編み出します [inc_r, _]",
      },
      {
        token: "inc_l",
        label: "左増し目 (2幅)",
        fullName: "左増し目",
        tooltip: "左増し目 (1→2・幅2目) — 1目から表2目を左へ編み出します [inc_l, _]",
      },
      {
        token: "pinc_r",
        label: "裏右増し目(2幅)",
        fullName: "裏目の右増し目",
        tooltip: "裏目の右増し目 (1→2・幅2目) — 1目から裏2目を右へ編み出します [pinc_r, _]",
      },
      {
        token: "pinc_l",
        label: "裏左増し目(2幅)",
        fullName: "裏目の左増し目",
        tooltip: "裏目の左増し目 (1→2・幅2目) — 1目から裏2目を左へ編み出します [pinc_l, _]",
      },
      {
        token: "inc3",
        label: "1目→3目編出",
        fullName: "1目から3目編み出し",
        tooltip: "1目から3目編み出し (1→3・幅3目) — 1目から3目を扇状に編み出します [inc3, _, _]",
      },
    ],
  },
  {
    id: "helper",
    title: "補助（目なし）",
    kind: "basic",
    columns: 2,
    defaultOpen: true,
    items: [
      {
        token: ".",
        label: "目なし",
        fullName: "目なし（領域マスク）",
        tooltip: "目なし (0→0) — 目が存在しないグレーアウト領域。3D生成時はスキップされます [.]",
      },
    ],
  },
];

export const STITCH_SPECS = {
  k: { consume: 1, produce: 1, span: 1 },
  p: { consume: 1, produce: 1, span: 1 },
  kt: { consume: 1, produce: 1, span: 1 },
  pt: { consume: 1, produce: 1, span: 1 },
  sl: { consume: 1, produce: 1, span: 1 },
  fl: { consume: 1, produce: 1, span: 1 },
  mb: { consume: 1, produce: 1, span: 1 },
  ".": { consume: 0, produce: 0, span: 1 },
  k2tog: { consume: 2, produce: 1, span: 1 },
  skp: { consume: 2, produce: 1, span: 1 },
  ssk: { consume: 2, produce: 1, span: 1 },
  cdd: { consume: 3, produce: 1, span: 1 },
  k3tog: { consume: 3, produce: 1, span: 1 },
  sk2p: { consume: 3, produce: 1, span: 1 },
  p2tog: { consume: 2, produce: 1, span: 1 },
  ssp: { consume: 2, produce: 1, span: 1 },
  p3tog_c: { consume: 3, produce: 1, span: 1 },
  p3tog: { consume: 3, produce: 1, span: 1 },
  sssp: { consume: 3, produce: 1, span: 1 },
  yo: { consume: 0, produce: 1, span: 1 },
  m1r: { consume: 0, produce: 1, span: 1 },
  m1l: { consume: 0, produce: 1, span: 1 },
  m1rp: { consume: 0, produce: 1, span: 1 },
  m1lp: { consume: 0, produce: 1, span: 1 },
  m1_loop: { consume: 0, produce: 1, span: 1 },
  inc_r: { consume: 1, produce: 2, span: 2 },
  inc_l: { consume: 1, produce: 2, span: 2 },
  pinc_r: { consume: 1, produce: 2, span: 2 },
  pinc_l: { consume: 1, produce: 2, span: 2 },
  inc3: { consume: 1, produce: 3, span: 3 },
};

const MULTI_INC_WIDTHS = {
  inc_r: 2,
  inc_l: 2,
  pinc_r: 2,
  pinc_l: 2,
  inc3: 3,
};

function getMultiSpanWidth(token) {
  const cab = parseCableToken(token);
  if (cab) return cab.width;
  return MULTI_INC_WIDTHS[token] || 1;
}

const SYMBOL_LOOKUP = new Map();
for (const cat of SYMBOL_CATEGORIES) {
  for (const item of cat.items) {
    SYMBOL_LOOKUP.set(item.token, item);
  }
}

const QUALITY_PRESETS = {
  fast: { samples: 32, width: 640, iterations: 350 },
  standard: { samples: 48, width: 768, iterations: 450 },
  high: { samples: 64, width: 1024, iterations: 500 },
};

const CABLE_TOKENS_ORDER = ["kt", "pt", "sl", "fl", "k", "p"];

// ---------------------------------------------------------------------------
// Cable Parsing, Standard Naming & Pure Grid Helpers
// ---------------------------------------------------------------------------
export function parseCableToken(token) {
  const m = /^(CL|CR)\((.+)\)$/.exec(String(token || "").trim());
  if (!m) return null;
  const dir = m[1];
  const rawBundles = m[2].split("/");
  if (rawBundles.length !== 2 && rawBundles.length !== 3) return null;

  const bundles = [];
  for (const rb of rawBundles) {
    const cleaned = rb.trim();
    if (!cleaned) return null;
    const stitches = [];
    let pos = 0;
    while (pos < cleaned.length) {
      let matched = false;
      for (const sym of CABLE_TOKENS_ORDER) {
        if (cleaned.startsWith(sym, pos)) {
          stitches.push(sym);
          pos += sym.length;
          matched = true;
          break;
        }
      }
      if (!matched) return null;
    }
    bundles.push(stitches);
  }
  const width = bundles.reduce((acc, b) => acc + b.length, 0);
  return { dir, bundles, width, raw: `${dir}(${rawBundles.map((s) => s.trim()).join("/")})` };
}

function describeBundleJp(stitches) {
  const allK = stitches.every((s) => s === "k");
  const allP = stitches.every((s) => s === "p");
  if (allK) return `表${stitches.length}目`;
  if (allP) return `裏${stitches.length}目`;
  return `${stitches.length}目`;
}

export function getStandardSymbolName(token) {
  const found = SYMBOL_LOOKUP.get(token);
  if (found) return found.fullName;
  const cable = parseCableToken(token);
  if (cable) {
    const dirName = cable.dir === "CL" ? "左上" : "右上";
    const parts = cable.bundles.map(describeBundleJp).join("×");
    return `${dirName}交差（${parts}）`;
  }
  return token;
}

function cloneGrid(grid) {
  return grid.map((row) => [...row]);
}

function getRowSpans(row) {
  const spans = [];
  let c = 0;
  while (c < row.length) {
    const tok = row[c];
    const cable = parseCableToken(tok);
    if (cable && c + cable.width <= row.length) {
      spans.push({
        start: c,
        end: c + cable.width - 1,
        width: cable.width,
        token: tok,
        cable,
        multiInc: null,
        isMultiSpan: true,
      });
      c += cable.width;
    } else if (MULTI_INC_WIDTHS[tok] && c + MULTI_INC_WIDTHS[tok] <= row.length) {
      const w = MULTI_INC_WIDTHS[tok];
      spans.push({
        start: c,
        end: c + w - 1,
        width: w,
        token: tok,
        cable: null,
        multiInc: tok,
        isMultiSpan: true,
      });
      c += w;
    } else {
      spans.push({
        start: c,
        end: c,
        width: 1,
        token: tok === "_" ? "k" : tok,
        cable: null,
        multiInc: null,
        isMultiSpan: false,
      });
      c += 1;
    }
  }
  return spans;
}

function clearIntersectingCables(row, startCol, endCol) {
  const spans = getRowSpans(row);
  for (const sp of spans) {
    if (sp.isMultiSpan && sp.start <= endCol && sp.end >= startCol) {
      for (let i = sp.start; i <= sp.end; i += 1) {
        row[i] = "k";
      }
    }
  }
}

function applyToolToRowInPlace(row, colIdx, toolToken) {
  const numCols = row.length;
  if (colIdx < 0 || colIdx >= numCols) {
    return { ok: false, changed: false, reason: "範囲外です" };
  }

  const cable = parseCableToken(toolToken);
  const spanW = cable ? cable.width : MULTI_INC_WIDTHS[toolToken] || 1;
  if (spanW > 1) {
    const raw = cable ? cable.raw : toolToken;
    if (colIdx + spanW > numCols) {
      return {
        ok: false,
        changed: false,
        reason: `${getStandardSymbolName(raw)}（幅${spanW}目）は右端からはみ出すため配置できません`,
      };
    }
    clearIntersectingCables(row, colIdx, colIdx + spanW - 1);
    row[colIdx] = raw;
    for (let k = 1; k < spanW; k += 1) {
      row[colIdx + k] = "_";
    }
    return { ok: true, changed: true };
  }

  const prev = row[colIdx];
  const wasMulti = prev === "_" || getMultiSpanWidth(prev) > 1;
  if (!wasMulti && prev === toolToken) {
    return { ok: true, changed: false };
  }
  clearIntersectingCables(row, colIdx, colIdx);
  row[colIdx] = toolToken;
  return { ok: true, changed: true };
}

export function computeRowStitchCounts(grid) {
  const counts = [];
  let hasMismatch = false;
  for (let r = 0; r < grid.length; r += 1) {
    const spans = getRowSpans(grid[r]);
    let consume = 0;
    let produce = 0;
    for (const sp of spans) {
      if (sp.cable) {
        consume += sp.width;
        produce += sp.width;
      } else {
        const spec = STITCH_SPECS[sp.token] || { consume: 1, produce: 1 };
        consume += spec.consume;
        produce += spec.produce;
      }
    }
    const prevProd = r > 0 ? counts[r - 1].produce : null;
    const mismatch = produce < 1 || (prevProd !== null && consume !== prevProd);
    if (mismatch) hasMismatch = true;
    counts.push({ consume, produce, prevProd, mismatch });
  }
  return { counts, hasMismatch };
}

const DECREASE_ABSORB_SPECS = {
  // [rightCount (+1 col index, smaller JP stitch num), leftCount (-1 col index, larger JP num)]
  k2tog: [1, 0],
  p2tog: [1, 0],
  skp: [0, 1],
  ssk: [0, 1],
  ssp: [0, 1],
  cdd: [1, 1],
  p3tog_c: [1, 1],
  k3tog: [2, 0],
  p3tog: [2, 0],
  sk2p: [0, 2],
  sssp: [0, 2],
};

export function makeInheritedRow(refRow, fillSym = "k") {
  if (!refRow || refRow.length === 0) return [];
  return refRow.map((tok) => (String(tok).trim() === "." ? "." : fillSym));
}

function segmentBounds(col, numCols, wallCols) {
  let lo = col;
  while (lo > 0 && !wallCols.has(lo - 1)) lo -= 1;
  let hi = col;
  while (hi + 1 < numCols && !wallCols.has(hi + 1)) hi += 1;
  return [lo, hi];
}

function isConvertibleCell(row, col, spanCells, { protectedCol = null, allowAnyPlain = false } = {}) {
  if (col === protectedCol || spanCells.has(col)) return false;
  const tok = row[col];
  if (allowAnyPlain) {
    if (tok === "." || tok === "_" || DECREASE_ABSORB_SPECS[tok]) return false;
    const spec = STITCH_SPECS[tok];
    return Boolean(spec && spec.consume === 1 && spec.produce === 1 && (spec.span || 1) === 1);
  }
  return tok === "k" || tok === "p";
}

export function autoAlignNoStitchGrid(
  grid,
  {
    preferredCol = null,
    startRow = 1,
    maxCols = MAX_COLS,
    realignExisting = false,
    protectedCol = null,
  } = {}
) {
  if (!grid || grid.length === 0 || !grid[0]?.length) return [];
  const out = cloneGrid(grid);
  const numRows = out.length;
  const anchorCols = preferredCol != null ? [preferredCol] : [];
  let restoredFromPrev = new Set();
  if (protectedCol != null) restoredFromPrev.add(protectedCol);
  let activeProtectedCol = protectedCol;

  const rowCP = (row) => {
    let cons = 0;
    let prod = 0;
    for (const sp of getRowSpans(row)) {
      if (sp.cable) {
        cons += sp.width;
        prod += sp.width;
      } else {
        const spec = STITCH_SPECS[sp.token] || { consume: 1, produce: 1 };
        cons += spec.consume;
        prod += spec.produce;
      }
    }
    return { cons, prod };
  };

  const firstR = Math.max(1, startRow);
  for (let r = firstR; r < numRows; r += 1) {
    const row = out[r];
    const prevRow = out[r - 1];
    const numCols = row.length;
    const prevDots = new Set();
    for (let c = 0; c < numCols; c += 1) {
      if (prevRow[c] === ".") prevDots.add(c);
    }

    const spanCells = new Set();
    for (const sp of getRowSpans(row)) {
      if (sp.isMultiSpan) {
        for (let i = sp.start; i <= sp.end; i += 1) spanCells.add(i);
      }
    }

    const rowDecreases = [];
    for (let c = 0; c < numCols; c += 1) {
      if (DECREASE_ABSORB_SPECS[row[c]]) rowDecreases.push(c);
    }
    const prot = r === firstR ? activeProtectedCol : null;

    if (realignExisting) {
      for (let c = 0; c < numCols; c += 1) {
        if (row[c] === "." && !prevDots.has(c)) {
          row[c] = "k";
          restoredFromPrev.add(c);
        }
      }
    }

    // Sync shifted `.` columns from row r-1 (e.g. when a misplaced `.` was fixed on r-1).
    const missingInherited = [];
    for (let c = 0; c < numCols; c += 1) {
      if (prevDots.has(c) && isConvertibleCell(row, c, spanCells, { protectedCol: prot })) {
        missingInherited.push(c);
      }
    }
    if (missingInherited.length > 0) {
      const ownedCurDots = new Set();
      for (const cDec of rowDecreases) {
        const [rCnt, lCnt] = DECREASE_ABSORB_SPECS[row[cDec]];
        const [segLo, segHi] = segmentBounds(cDec, numCols, prevDots);
        let remR = rCnt;
        for (let cc = cDec + 1; cc <= segHi && remR > 0; cc += 1) {
          if (row[cc] === "." && !prevDots.has(cc) && !ownedCurDots.has(cc)) {
            ownedCurDots.add(cc);
            remR -= 1;
          }
        }
        let remL = lCnt;
        for (let cc = cDec - 1; cc >= segLo && remL > 0; cc -= 1) {
          if (row[cc] === "." && !prevDots.has(cc) && !ownedCurDots.has(cc)) {
            ownedCurDots.add(cc);
            remL -= 1;
          }
        }
      }
      const staleDots = [];
      for (let c = 0; c < numCols; c += 1) {
        if (row[c] === "." && !prevDots.has(c) && !ownedCurDots.has(c)) {
          staleDots.push(c);
        }
      }
      if (staleDots.length > 0) {
        staleDots.sort((a, b) => {
          const ra = restoredFromPrev.has(a) ? 0 : 1;
          const rb = restoredFromPrev.has(b) ? 0 : 1;
          return ra - rb || a - b;
        });
        const swapCnt = Math.min(missingInherited.length, staleDots.length);
        for (let i = 0; i < swapCnt; i += 1) {
          const cStale = staleDots[i];
          const cInh = missingInherited[i];
          row[cStale] = "k";
          row[cInh] = ".";
          restoredFromPrev.add(cStale);
        }
      }
    }

    const prev = rowCP(prevRow);
    const cur = rowCP(row);
    let diff = cur.cons - prev.prod;
    let nextRestored = new Set();

    if (diff > 0) {
      // 1. First inherit any `prevDots` columns that are currently live on row r.
      for (let c = 0; c < numCols && diff > 0; c += 1) {
        if (prevDots.has(c) && isConvertibleCell(row, c, spanCells, { protectedCol: prot })) {
          row[c] = ".";
          anchorCols.push(c);
          diff -= 1;
        }
      }

      // 2. Match remaining `diff > 0` to row r's decreases in exact JIS direction(s),
      //    strictly inside each decrease's live panel bounded by `prevDots`.
      if (diff > 0 && rowDecreases.length > 0) {
        const orderedDecs = [...rowDecreases].sort((a, b) => {
          const pa = r === firstR && preferredCol != null && a === preferredCol ? 0 : 1;
          const pb = r === firstR && preferredCol != null && b === preferredCol ? 0 : 1;
          return pa - pb || a - b;
        });
        const claimedExisting = new Set();
        const satisfiedR = new Map();
        const satisfiedL = new Map();
        for (const cDec of orderedDecs) {
          const [rCnt, lCnt] = DECREASE_ABSORB_SPECS[row[cDec]];
          const [segLo, segHi] = segmentBounds(cDec, numCols, prevDots);
          let gotR = 0;
          for (let cc = cDec + 1; cc <= segHi && gotR < rCnt; cc += 1) {
            if (row[cc] === "." && !prevDots.has(cc) && !claimedExisting.has(cc)) {
              claimedExisting.add(cc);
              gotR += 1;
            } else if (DECREASE_ABSORB_SPECS[row[cc]]) {
              continue;
            } else {
              break;
            }
          }
          let gotL = 0;
          for (let cc = cDec - 1; cc >= segLo && gotL < lCnt; cc -= 1) {
            if (row[cc] === "." && !prevDots.has(cc) && !claimedExisting.has(cc)) {
              claimedExisting.add(cc);
              gotL += 1;
            } else if (DECREASE_ABSORB_SPECS[row[cc]]) {
              continue;
            } else {
              break;
            }
          }
          satisfiedR.set(cDec, gotR);
          satisfiedL.set(cDec, gotL);
        }

        const convertScan = (colsArr, limit, allowAnyPlain = false) => {
          let taken = 0;
          for (const cc of colsArr) {
            if (taken >= limit || diff <= 0) break;
            if (isConvertibleCell(row, cc, spanCells, { protectedCol: prot, allowAnyPlain })) {
              row[cc] = ".";
              anchorCols.push(cc);
              diff -= 1;
              taken += 1;
            }
          }
          return taken;
        };

        for (const cDec of orderedDecs) {
          if (diff <= 0) break;
          const [rCnt, lCnt] = DECREASE_ABSORB_SPECS[row[cDec]];
          let needR = Math.max(0, rCnt - (satisfiedR.get(cDec) || 0));
          let needL = Math.max(0, lCnt - (satisfiedL.get(cDec) || 0));
          if (needR === 0 && needL === 0) continue;
          const [segLo, segHi] = segmentBounds(cDec, numCols, prevDots);
          const rightCols = [];
          for (let cc = cDec + 1; cc <= segHi; cc += 1) rightCols.push(cc);
          const leftCols = [];
          for (let cc = cDec - 1; cc >= segLo; cc -= 1) leftCols.push(cc);

          if (needR > 0 && diff > 0) {
            needR -= convertScan(rightCols, needR, false);
            if (needR > 0 && diff > 0) needR -= convertScan(rightCols, needR, true);
          }
          if (needL > 0 && diff > 0) {
            needL -= convertScan(leftCols, needL, false);
            if (needL > 0 && diff > 0) needL -= convertScan(leftCols, needL, true);
          }
          let remSame = needR + needL;
          if (remSame > 0 && diff > 0) {
            const fbCols = needR > 0 ? leftCols : rightCols;
            remSame -= convertScan(fbCols, remSame, false);
            if (remSame > 0 && diff > 0) convertScan(fbCols, remSame, true);
          }
        }
      }

      // 3. Final fallback if excess `diff > 0` still remains.
      if (diff > 0) {
        const pref = anchorCols.length > 0 ? anchorCols[anchorCols.length - 1] : numCols - 1;
        for (const allowAnyPlain of [false, true]) {
          if (diff <= 0) break;
          const cands = [];
          for (let c = 0; c < numCols; c += 1) {
            if (isConvertibleCell(row, c, spanCells, { protectedCol: prot, allowAnyPlain })) {
              cands.push(c);
            }
          }
          cands.sort((a, b) => {
            const pa = prevDots.has(a) ? 0 : 1;
            const pb = prevDots.has(b) ? 0 : 1;
            if (pa !== pb) return pa - pb;
            const da = Math.abs(a - pref);
            const db = Math.abs(b - pref);
            if (da !== db) return da - db;
            const ea = a === 0 || a === numCols - 1 ? 0 : 1;
            const eb = b === 0 || b === numCols - 1 ? 0 : 1;
            if (ea !== eb) return ea - eb;
            return b - a;
          });
          for (const c of cands) {
            if (diff <= 0) break;
            row[c] = ".";
            anchorCols.push(c);
            diff -= 1;
          }
        }
      }
    } else if (diff < 0) {
      const need = -diff;
      const pref = anchorCols.length > 0 ? anchorCols[anchorCols.length - 1] : 0;
      const dotCols = [];
      for (let c = 0; c < numCols; c += 1) {
        if (row[c] === ".") dotCols.push(c);
      }
      dotCols.sort((a, b) => {
        const oa = prevDots.has(a) ? 1 : 0;
        const ob = prevDots.has(b) ? 1 : 0;
        if (oa !== ob) return oa - ob;
        const ra = restoredFromPrev.has(a) ? 0 : 1;
        const rb = restoredFromPrev.has(b) ? 0 : 1;
        if (ra !== rb) return ra - rb;
        return Math.abs(a - pref) - Math.abs(b - pref) || a - b;
      });
      let restored = 0;
      for (const c of dotCols) {
        if (restored >= need) break;
        row[c] = "k";
        anchorCols.push(c);
        nextRestored.add(c);
        restored += 1;
      }
      let remaining = need - restored;
      while (remaining > 0 && out[0].length < maxCols) {
        for (let rr = 0; rr < numRows; rr += 1) {
          out[rr].unshift(rr < r ? "." : "k");
        }
        for (let k = 0; k < anchorCols.length; k += 1) anchorCols[k] += 1;
        nextRestored = new Set([...nextRestored].map((c) => c + 1));
        restoredFromPrev = new Set([...restoredFromPrev].map((c) => c + 1));
        if (activeProtectedCol != null) activeProtectedCol += 1;
        remaining -= 1;
      }
    }
    for (const c of nextRestored) restoredFromPrev.add(c);
  }
  return out;
}

export function insertColumnInGrid(grid, insertIdx, fillSym = "k") {
  const next = cloneGrid(grid);
  let brokenCount = 0;
  for (const row of next) {
    const spans = getRowSpans(row);
    for (const sp of spans) {
      if (sp.isMultiSpan && sp.start < insertIdx && insertIdx <= sp.end) {
        for (let i = sp.start; i <= sp.end; i += 1) {
          row[i] = "k";
        }
        brokenCount += 1;
      }
    }
    row.splice(insertIdx, 0, fillSym);
  }
  return { grid: next, brokenCount };
}

export function deleteColumnInGrid(grid, colIdx) {
  return deleteColumnsInGrid(grid, colIdx, colIdx);
}

export function extractColumnsFromGrid(grid, startCol, endCol) {
  if (!grid || grid.length === 0) return { block: [], brokenCount: 0 };
  const lo = Math.min(startCol, endCol);
  const hi = Math.max(startCol, endCol);
  const block = [];
  let brokenCount = 0;
  for (const row of grid) {
    const sliced = row.slice(lo, hi + 1);
    const spans = getRowSpans(row);
    for (const sp of spans) {
      if (sp.isMultiSpan && sp.start <= hi && sp.end >= lo && (sp.start < lo || sp.end > hi)) {
        const s0 = Math.max(sp.start, lo);
        const s1 = Math.min(sp.end, hi);
        for (let i = s0; i <= s1; i += 1) {
          sliced[i - lo] = "k";
        }
        brokenCount += 1;
      }
    }
    block.push(sliced);
  }
  return { block, brokenCount };
}

export function duplicateColumnsLeftInGrid(grid, startCol, endCol, maxCols = MAX_COLS) {
  if (!grid || grid.length === 0) return { ok: false, grid, brokenCount: 0, reason: "空のグリッドです" };
  const numCols = grid[0].length;
  const lo = Math.min(startCol, endCol);
  const hi = Math.max(startCol, endCol);
  const width = hi - lo + 1;
  if (numCols + width > maxCols) {
    return {
      ok: false,
      grid,
      brokenCount: 0,
      reason: `目数は最大${maxCols}目までです（現在${numCols}目＋複製${width}目＝${numCols + width}目）`,
    };
  }

  const next = cloneGrid(grid);
  let brokenCount = 0;
  for (const row of next) {
    const spans = getRowSpans(row);
    const sliced = row.slice(lo, hi + 1);
    for (const sp of spans) {
      if (!sp.isMultiSpan) continue;
      if (sp.start < lo && lo <= sp.end) {
        // Cable split by left insertion boundary: decompose in both copy and original
        const s0 = Math.max(sp.start, lo);
        const s1 = Math.min(sp.end, hi);
        for (let i = s0; i <= s1; i += 1) sliced[i - lo] = "k";
        for (let i = sp.start; i <= sp.end; i += 1) row[i] = "k";
        brokenCount += 1;
      } else if (lo <= sp.start && sp.start <= hi && sp.end > hi) {
        // Cable split only at right boundary: original stays intact, copy gets "k"
        for (let i = sp.start; i <= hi; i += 1) sliced[i - lo] = "k";
        brokenCount += 1;
      }
    }
    row.splice(lo, 0, ...sliced);
  }
  return { ok: true, grid: next, brokenCount, startCol: lo, endCol: lo + width - 1 };
}

export function pasteColumnsLeftInGrid(grid, copiedCols, targetRightCol, maxCols = MAX_COLS) {
  if (!grid || grid.length === 0 || !copiedCols || copiedCols.length === 0 || !copiedCols[0]?.length) {
    return { ok: false, grid, pasteStart: 0, pasteEnd: 0, expanded: false, truncated: false, brokenCount: 0 };
  }
  const numCols = grid[0].length;
  const copyWidth = copiedCols[0].length;
  const overflow = copyWidth - (targetRightCol + 1);
  const addLeft = Math.min(Math.max(0, overflow), Math.max(0, maxCols - numCols));
  const adjRight = targetRightCol + addLeft;
  const availWidth = Math.min(copyWidth, adjRight + 1);
  const pasteStart = adjRight - availWidth + 1;
  const srcOffset = copyWidth - availWidth;

  const next = [];
  let brokenCount = 0;
  for (let r = 0; r < grid.length; r += 1) {
    const row = [...Array(addLeft).fill("k"), ...grid[r]];
    if (r < copiedCols.length) {
      const srcRow = copiedCols[r];
      const srcSlice = srcRow.slice(srcOffset, srcOffset + availWidth);
      const srcSpans = getRowSpans(srcRow);
      for (const sp of srcSpans) {
        if (
          sp.isMultiSpan &&
          sp.start <= srcOffset + availWidth - 1 &&
          sp.end >= srcOffset &&
          (sp.start < srcOffset || sp.end > srcOffset + availWidth - 1)
        ) {
          const s0 = Math.max(sp.start, srcOffset);
          const s1 = Math.min(sp.end, srcOffset + availWidth - 1);
          for (let i = s0; i <= s1; i += 1) srcSlice[i - srcOffset] = "k";
          brokenCount += 1;
        }
      }

      const destSpans = getRowSpans(row);
      for (const sp of destSpans) {
        if (sp.isMultiSpan && sp.start <= adjRight && sp.end >= pasteStart) {
          for (let i = sp.start; i <= sp.end; i += 1) row[i] = "k";
          if (sp.start < pasteStart || sp.end > adjRight) {
            brokenCount += 1;
          }
        }
      }

      for (let i = 0; i < availWidth; i += 1) {
        row[pasteStart + i] = srcSlice[i];
      }
    }
    next.push(row);
  }
  return {
    ok: true,
    grid: next,
    pasteStart,
    pasteEnd: adjRight,
    expanded: addLeft > 0,
    truncated: availWidth < copyWidth,
    brokenCount,
  };
}

export function deleteColumnsInGrid(grid, startCol, endCol) {
  const next = cloneGrid(grid);
  const lo = Math.min(startCol, endCol);
  const hi = Math.max(startCol, endCol);
  const delCount = hi - lo + 1;
  let brokenCount = 0;
  for (const row of next) {
    const spans = getRowSpans(row);
    for (const sp of spans) {
      if (sp.isMultiSpan && sp.start <= hi && sp.end >= lo && (sp.start < lo || sp.end > hi)) {
        for (let i = sp.start; i <= sp.end; i += 1) {
          row[i] = "k";
        }
        brokenCount += 1;
      }
    }
    row.splice(lo, delCount);
  }
  return { grid: next, brokenCount };
}

function gridToCsvLocal(
  grid,
  name = "",
  { knittingMode = "flat", bottomEdge = "open", topEdge = "open", crownGather = false } = {}
) {
  const lines = [];
  if (name && name.trim()) {
    lines.push(`# name: ${name.trim().replace(/[\r\n]+/g, " ")}`);
  }
  if (knittingMode && knittingMode !== "flat") {
    lines.push(`# knitting_mode: ${knittingMode}`);
  }
  if (bottomEdge && bottomEdge !== "open") {
    lines.push(`# bottom_edge: ${bottomEdge}`);
  }
  const effTop = topEdge && topEdge !== "open" ? topEdge : crownGather ? "crown_gather" : "open";
  if (effTop !== "open") {
    lines.push(`# top_edge: ${effTop}`);
  }
  for (let r = grid.length - 1; r >= 0; r -= 1) {
    lines.push(grid[r].join(", "));
  }
  return `${lines.join("\n")}\n`;
}

// ---------------------------------------------------------------------------
// Japanese JIS Knitting Symbol SVG Primitives (shared by Palette & Master SVG)
// ---------------------------------------------------------------------------
function basicSymbolInnerSvg(token, sw = 2.2) {
  if (token === "k") {
    return `<line x1="18" y1="5" x2="18" y2="25" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
  }
  if (token === "p") {
    return `<line x1="7" y1="15" x2="29" y2="15" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
  }
  if (token === "kt") {
    return (
      `<path d="M 18 4 C 18 11, 24 14, 24 19 C 24 23.5, 19 25.5, 14 23 C 11 21.5, 12 16.5, 16 14 L 22 25" ` +
      `fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>` +
      `<path d="M 18 4 L 18 12" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`
    );
  }
  if (token === "pt") {
    return (
      `<line x1="6" y1="15" x2="30" y2="15" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<path d="M 18 6 C 23 10, 23 19, 18 22 C 13 24, 12 19, 16 16 L 23 25" ` +
      `fill="none" stroke="currentColor" stroke-width="${(sw - 0.3).toFixed(2)}" stroke-linecap="round" stroke-linejoin="round"/>`
    );
  }
  if (token === "sl") {
    return `<polyline points="9,7 18,23 27,7" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>`;
  }
  if (token === "fl") {
    return (
      `<polyline points="9,8 18,24 27,8" fill="none" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round" stroke-linejoin="round"/>` +
      `<line x1="6" y1="13" x2="30" y2="13" stroke="currentColor" stroke-width="${(sw + 0.3).toFixed(2)}" stroke-linecap="round"/>`
    );
  }
  if (token === "mb") {
    return (
      `<path d="M 18 5 C 10 9, 10 21, 18 25 C 26 21, 26 9, 18 5 Z" ` +
      `fill="rgba(224,132,86,0.22)" stroke="currentColor" stroke-width="${(sw - 0.2).toFixed(2)}" stroke-linejoin="round"/>` +
      `<line x1="18" y1="5.5" x2="18" y2="24.5" stroke="currentColor" stroke-width="${(sw - 0.4).toFixed(2)}"/>` +
      `<circle cx="18" cy="15" r="2.2" fill="currentColor"/>`
    );
  }
  // No-stitch masked cell (`.`) — slate hatched gray-out matching Japanese charts
  if (token === ".") {
    return (
      `<rect x="0.8" y="0.8" width="${UNIT_W - 1.6}" height="${UNIT_H - 1.6}" fill="#cdd3de"/>` +
      `<line x1="4" y1="26" x2="16" y2="4" stroke="#9aa4b5" stroke-width="1.2"/>` +
      `<line x1="14" y1="26" x2="26" y2="4" stroke="#9aa4b5" stroke-width="1.2"/>` +
      `<line x1="24" y1="26" x2="34" y2="8" stroke="#9aa4b5" stroke-width="1.2"/>`
    );
  }
  // --- JIS Decreases (Knit & Purl) ---
  // k2tog / p2tog (左上2目一度): 人 shape, main diagonal / (bottom-left -> top-right)
  if (token === "k2tog" || token === "p2tog") {
    const purl =
      token === "p2tog"
        ? `<line x1="9" y1="15" x2="27" y2="15" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<line x1="8" y1="25" x2="27" y2="5" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<line x1="28" y1="25" x2="18" y2="15" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      purl
    );
  }
  // skp / ssk / ssp (右上2目一度): 入 shape, main diagonal \ (bottom-right -> top-left)
  if (token === "skp" || token === "ssk" || token === "ssp") {
    const purl =
      token === "ssp"
        ? `<line x1="9" y1="15" x2="27" y2="15" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<line x1="28" y1="25" x2="9" y2="5" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<line x1="8" y1="25" x2="18" y2="15" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      purl
    );
  }
  // cdd / p3tog_c (中上3目一度): center vertical + symmetric left & right legs
  if (token === "cdd" || token === "p3tog_c") {
    const purl =
      token === "p3tog_c"
        ? `<line x1="8" y1="12" x2="28" y2="12" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<line x1="18" y1="5" x2="18" y2="25" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<line x1="7" y1="25" x2="18" y2="13" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<line x1="29" y1="25" x2="18" y2="13" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      purl
    );
  }
  // k3tog / p3tog (左上3目一度): main / diagonal + 2 right-joining legs
  if (token === "k3tog" || token === "p3tog") {
    const purl =
      token === "p3tog"
        ? `<line x1="8" y1="14" x2="28" y2="14" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<line x1="7" y1="25" x2="28" y2="5" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<line x1="18" y1="25" x2="18" y2="15" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>` +
      `<line x1="29" y1="25" x2="22" y2="11" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>` +
      purl
    );
  }
  // sk2p / sssp (右上3目一度): main \ diagonal + 2 left-joining legs
  if (token === "sk2p" || token === "sssp") {
    const purl =
      token === "sssp"
        ? `<line x1="8" y1="14" x2="28" y2="14" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<line x1="29" y1="25" x2="8" y2="5" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>` +
      `<line x1="18" y1="25" x2="18" y2="15" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>` +
      `<line x1="7" y1="25" x2="14" y2="11" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>` +
      purl
    );
  }
  // --- JIS 0 -> 1 Increases & Yarn-Over ---
  if (token === "yo") {
    return `<circle cx="18" cy="15" r="7.5" fill="none" stroke="currentColor" stroke-width="${sw}"/>`;
  }
  if (token === "m1r" || token === "m1rp") {
    const purl =
      token === "m1rp"
        ? `<line x1="7" y1="11" x2="29" y2="11" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<path d="M 11 24 C 11 16, 25 16, 25 8 C 25 5, 19 5, 17 10 C 15 15, 22 20, 26 24" ` +
      `fill="none" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>` +
      purl
    );
  }
  if (token === "m1l" || token === "m1lp") {
    const purl =
      token === "m1lp"
        ? `<line x1="7" y1="11" x2="29" y2="11" stroke="#b84a27" stroke-width="${(sw + 0.1).toFixed(2)}" stroke-linecap="round"/>`
        : "";
    return (
      `<path d="M 25 24 C 25 16, 11 16, 11 8 C 11 5, 17 5, 19 10 C 21 15, 14 20, 10 24" ` +
      `fill="none" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>` +
      purl
    );
  }
  if (token === "m1_loop") {
    return (
      `<path d="M 9 23 C 15 23, 25 18, 25 11 C 25 6, 15 6, 15 12 C 15 18, 22 23, 28 23" ` +
      `fill="none" stroke="currentColor" stroke-width="${(sw - 0.1).toFixed(2)}" stroke-linecap="round"/>`
    );
  }
  return `<text x="18" y="19" text-anchor="middle" font-size="11" fill="currentColor">${token}</text>`;
}

const SINGLE_SYMBOL_DEF_TOKENS = [
  "k",
  "p",
  "kt",
  "pt",
  "sl",
  "fl",
  "mb",
  ".",
  "k2tog",
  "skp",
  "cdd",
  "k3tog",
  "sk2p",
  "p2tog",
  "ssp",
  "p3tog_c",
  "p3tog",
  "sssp",
  "yo",
  "m1r",
  "m1l",
  "m1rp",
  "m1lp",
  "m1_loop",
];

function symDomId(token) {
  return token === "." ? "jis-sym-nostitch" : `jis-sym-${token}`;
}

function buildMasterSymbolDefsSvg() {
  const syms = SINGLE_SYMBOL_DEF_TOKENS.map(
    (tok) =>
      `<symbol id="${symDomId(tok)}" viewBox="0 0 ${UNIT_W} ${UNIT_H}">${basicSymbolInnerSvg(tok, 2.3)}</symbol>`
  ).join("");
  return `<defs>${syms}</defs>`;
}

function renderMultiIncreaseInnerSvg(token, cw, ch) {
  const w = MULTI_INC_WIDTHS[token] || 2;
  const totalW = w * cw;
  const sw = 2.2;
  const yB = ch - 4.5;
  const yT = 4.5;
  const isPurl = token === "pinc_r" || token === "pinc_l";
  let body = "";

  if (token === "inc_r" || token === "pinc_r") {
    const xL = cw * 0.5;
    const xR = cw * 1.5;
    body += `<line x1="${xL}" y1="${yB}" x2="${xL}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    body += `<line x1="${xL}" y1="${yB}" x2="${xR}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    if (isPurl) {
      body += `<line x1="${xL - 7}" y1="${ch * 0.5}" x2="${xL + 7}" y2="${ch * 0.5}" stroke="#b84a27" stroke-width="${sw}" stroke-linecap="round"/>`;
      body += `<line x1="${xR - 7}" y1="${ch * 0.5}" x2="${xR + 7}" y2="${ch * 0.5}" stroke="#b84a27" stroke-width="${sw}" stroke-linecap="round"/>`;
    }
  } else if (token === "inc_l" || token === "pinc_l") {
    const xL = cw * 0.5;
    const xR = cw * 1.5;
    body += `<line x1="${xR}" y1="${yB}" x2="${xR}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    body += `<line x1="${xR}" y1="${yB}" x2="${xL}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    if (isPurl) {
      body += `<line x1="${xL - 7}" y1="${ch * 0.5}" x2="${xL + 7}" y2="${ch * 0.5}" stroke="#b84a27" stroke-width="${sw}" stroke-linecap="round"/>`;
      body += `<line x1="${xR - 7}" y1="${ch * 0.5}" x2="${xR + 7}" y2="${ch * 0.5}" stroke="#b84a27" stroke-width="${sw}" stroke-linecap="round"/>`;
    }
  } else {
    // inc3: 1 -> 3 fan (\ | /)
    const xC = totalW * 0.5;
    body += `<line x1="${xC}" y1="${yB}" x2="${cw * 0.5}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    body += `<line x1="${xC}" y1="${yB}" x2="${xC}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    body += `<line x1="${xC}" y1="${yB}" x2="${totalW - cw * 0.5}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
  }
  return body;
}

export function renderMultiIncreaseSvg(token, { mini = false } = {}) {
  const w = MULTI_INC_WIDTHS[token] || 2;
  const cw = mini ? Math.max(16, Math.floor(54 / w)) : UNIT_W;
  const ch = mini ? 24 : UNIT_H;
  const body = renderMultiIncreaseInnerSvg(token, cw, ch);
  return `<svg class="jis-svg jis-cable-svg" viewBox="0 0 ${w * cw} ${ch}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${body}</svg>`;
}

function renderBasicSymbolSvg(token, { blankK = false, mini = false } = {}) {
  const sw = mini ? 2.5 : 2.2;
  const body = token === "k" && blankK && !mini ? "" : basicSymbolInnerSvg(token, sw);
  return `<svg class="jis-svg" viewBox="0 0 ${UNIT_W} ${UNIT_H}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${body}</svg>`;
}

function renderCableBandInnerSvg(bundle, srcStart, tgtStart, cw, ch, isFront) {
  const n = bundle.length;
  const pad = Math.min(4.5, cw * 0.14);
  const yB = ch - 2.2;
  const yT = 2.2;
  const xB0 = srcStart * cw + pad;
  const xB1 = (srcStart + n) * cw - pad;
  const xT0 = tgtStart * cw + pad;
  const xT1 = (tgtStart + n) * cw - pad;

  const hasPurl = bundle.some((s) => s === "p" || s === "pt");
  const fillCol = hasPurl ? "#f0ece4" : "#faf8f4";
  const points = `${xB0.toFixed(1)},${yB.toFixed(1)} ${xT0.toFixed(1)},${yT.toFixed(1)} ${xT1.toFixed(1)},${yT.toFixed(1)} ${xB1.toFixed(1)},${yB.toFixed(1)}`;

  let svg = "";
  if (isFront) {
    svg += `<polygon points="${points}" fill="${fillCol}" stroke="#faf8f4" stroke-width="4.2" stroke-linejoin="round"/>`;
  } else {
    svg += `<polygon points="${points}" fill="${fillCol}" stroke="none"/>`;
  }

  svg += `<line x1="${xB0.toFixed(1)}" y1="${yB.toFixed(1)}" x2="${xT0.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"/>`;
  svg += `<line x1="${xB1.toFixed(1)}" y1="${yB.toFixed(1)}" x2="${xT1.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"/>`;

  for (let i = 1; i < n; i += 1) {
    const frac = i / n;
    const ixB = xB0 + (xB1 - xB0) * frac;
    const ixT = xT0 + (xT1 - xT0) * frac;
    svg += `<line x1="${ixB.toFixed(1)}" y1="${yB.toFixed(1)}" x2="${ixT.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="currentColor" stroke-width="1.05" stroke-opacity="0.58"/>`;
  }

  for (let i = 0; i < n; i += 1) {
    const st = bundle[i];
    const fMid = (i + 0.5) / n;
    const mxB = xB0 + (xB1 - xB0) * fMid;
    const mxT = xT0 + (xT1 - xT0) * fMid;
    const tPos = isFront ? 0.5 : 0.22;
    const px = mxT + (mxB - mxT) * tPos;
    const py = yT + (yB - yT) * tPos;
    const slotW = (xT1 - xT0) / n;
    const halfBar = Math.min(7.5, Math.max(4.0, slotW * 0.34));

    if (st === "p" || st === "pt") {
      svg += `<line x1="${(px - halfBar).toFixed(1)}" y1="${py.toFixed(1)}" x2="${(px + halfBar).toFixed(1)}" y2="${py.toFixed(1)}" stroke="#b84a27" stroke-width="2.3" stroke-linecap="round"/>`;
    }
    if (st === "kt" || st === "pt") {
      svg += `<circle cx="${px.toFixed(1)}" cy="${(py + 3.2).toFixed(1)}" r="2.2" fill="none" stroke="currentColor" stroke-width="1.3"/>`;
    }
    if (st === "sl" || st === "fl") {
      svg += `<polyline points="${(px - 3.5).toFixed(1)},${(py - 2.5).toFixed(1)} ${px.toFixed(1)},${(py + 2.5).toFixed(1)} ${(px + 3.5).toFixed(1)},${(py - 2.5).toFixed(1)}" fill="none" stroke="currentColor" stroke-width="1.5"/>`;
    }
  }
  return svg;
}

function buildCableGroupInnerSvg(cable, cw, ch) {
  const left = cable.bundles[0];
  const center = cable.bundles.length === 3 ? cable.bundles[1] : [];
  const right = cable.bundles[cable.bundles.length - 1];

  const leftSrc = right.length + center.length;
  const leftTgt = 0;
  const centerSrc = right.length;
  const centerTgt = left.length;
  const rightSrc = 0;
  const rightTgt = left.length + center.length;

  let body = "";
  if (cable.dir === "CL") {
    body += renderCableBandInnerSvg(right, rightSrc, rightTgt, cw, ch, false);
    if (center.length > 0) body += renderCableBandInnerSvg(center, centerSrc, centerTgt, cw, ch, true);
    body += renderCableBandInnerSvg(left, leftSrc, leftTgt, cw, ch, true);
  } else {
    body += renderCableBandInnerSvg(left, leftSrc, leftTgt, cw, ch, false);
    if (center.length > 0) body += renderCableBandInnerSvg(center, centerSrc, centerTgt, cw, ch, true);
    body += renderCableBandInnerSvg(right, rightSrc, rightTgt, cw, ch, true);
  }
  return body;
}

export function renderCableSvg(rawToken, { mini = false } = {}) {
  const cable = parseCableToken(rawToken);
  if (!cable) return renderBasicSymbolSvg(rawToken, { mini });

  const cw = mini ? Math.max(16, Math.min(24, Math.floor(72 / cable.width))) : UNIT_W;
  const ch = mini ? 24 : UNIT_H;
  const totalW = cable.width * cw;
  const body = buildCableGroupInnerSvg(cable, cw, ch);
  return `<svg class="jis-svg jis-cable-svg" viewBox="0 0 ${totalW} ${ch}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${body}</svg>`;
}

// ---------------------------------------------------------------------------
// Chart Editor Controller
// ---------------------------------------------------------------------------
export function createChartEditor({ apiJson, escapeHtml, getYarns, onPatchesMutated, openLightbox }) {
  const $ = (id) => document.getElementById(id);

  const st = {
    patches: [],
    selectedRecord: null,
    grid: [], // bottom-to-top: grid[0] = Row 1
    activeTool: "k",
    blankK: false,
    knittingMode: "flat", // "flat" | "circular"
    bottomEdge: "open", // "open" | "cast_on"
    topEdge: "open", // "open" | "bind_off" | "crown_gather"
    lastFlatTopEdge: "open", // remembers last non-crown top edge when leaving circular hat mode
    autoNoStitch: true,
    cellPx: DEFAULT_CELL_PX, // 8..36px
    layoutMode: "stacked", // "stacked" (default full-width 2-tier) | "split"
    paletteCollapsed: false,
    selAnchorRow: 0,
    selStartRow: 0,
    selEndRow: 0,
    selAnchorCol: 0,
    selStartCol: 0,
    selEndCol: 0,
    lastSelectionKind: "row", // "row" | "col" (drives Ctrl+C / Ctrl+V)
    copiedRows: [],
    copiedLabel: "",
    copiedCols: [],
    copiedColsLabel: "",
    undoStack: [],
    redoStack: [],
    isPainting: false,
    isSelectingRows: false,
    isSelectingCols: false,
    dirtyRows: new Set(),
    paintRafId: null,
    lastSwatchResult: null,
    lastRenderedSig: null,
    pendingPdfExport: false,
    activeView: "split",
    activeEventSource: null,
    // Cached SVG geometry for O(1) hit-testing & fast zoom
    svgMeta: null,
  };

  function showToast(msg, isError = false) {
    const el = $("chartToast");
    el.textContent = msg;
    el.style.color = isError ? "var(--danger)" : "var(--success)";
    clearTimeout(el._timer);
    el._timer = setTimeout(() => {
      el.textContent = "";
    }, 3800);
  }

  function showAlert(msg) {
    const el = $("chartValidationAlert");
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
    } else {
      el.hidden = false;
      el.textContent = msg;
    }
  }

  function pushHistorySnapshot() {
    st.undoStack.push(cloneGrid(st.grid));
    if (st.undoStack.length > MAX_HISTORY) st.undoStack.shift();
    st.redoStack = [];
    updateHistoryButtons();
  }

  function updateHistoryButtons() {
    $("btnChartUndo").disabled = st.undoStack.length === 0;
    $("btnChartRedo").disabled = st.redoStack.length === 0;
  }

  function clampSelection() {
    const maxR = Math.max(0, st.grid.length - 1);
    const maxC = Math.max(0, (st.grid[0]?.length || 1) - 1);
    st.selAnchorRow = Math.min(Math.max(0, st.selAnchorRow), maxR);
    st.selStartRow = Math.min(Math.max(0, st.selStartRow), maxR);
    st.selEndRow = Math.min(Math.max(0, st.selEndRow), maxR);
    if (st.selStartRow > st.selEndRow) {
      [st.selStartRow, st.selEndRow] = [st.selEndRow, st.selStartRow];
    }
    st.selAnchorCol = Math.min(Math.max(0, st.selAnchorCol), maxC);
    st.selStartCol = Math.min(Math.max(0, st.selStartCol), maxC);
    st.selEndCol = Math.min(Math.max(0, st.selEndCol), maxC);
    if (st.selStartCol > st.selEndCol) {
      [st.selStartCol, st.selEndCol] = [st.selEndCol, st.selStartCol];
    }
  }

  function updateLargeSizeHint() {
    const numRows = st.grid.length;
    const numCols = st.grid[0]?.length || 0;
    const total = numRows * numCols;
    const hint = $("chartLargeSizeHint");
    if (total >= 2500) {
      hint.hidden = false;
      hint.textContent =
        `⏱ 大判サイズ（${numCols}目 × ${numRows}段 ＝ ${total.toLocaleString()}目）のため、` +
        "3Dプレビューの物理緩和に数十秒〜1分程度かかる場合があります（「高速プレビュー」推奨）。";
    } else if (total >= 600) {
      hint.hidden = false;
      hint.textContent =
        `ℹ️ 大きめの編み図（${numCols}目 × ${numRows}段 ＝ ${total.toLocaleString()}目）のため、` +
        "初回3Dプレビューの物理緩和に十数秒かかる場合があります。";
    } else {
      hint.hidden = true;
      hint.textContent = "";
    }
  }

  function updateRowActionStatus() {
    clampSelection();
    const count = st.selEndRow - st.selStartRow + 1;
    const rangeLabel =
      count === 1
        ? `${st.selStartRow + 1}段目`
        : `${st.selStartRow + 1}〜${st.selEndRow + 1}段目 (${count}段)`;
    $("chartRowSelBadge").textContent = `選択段: ${rangeLabel}`;

    const clipBadge = $("chartClipBadge");
    if (st.copiedRows.length > 0) {
      clipBadge.textContent = `コピー済: ${st.copiedLabel}`;
      clipBadge.className = "pill pill-hit";
      $("btnRowPaste").disabled = false;
    } else {
      clipBadge.textContent = "コピー未設定";
      clipBadge.className = "pill pill-muted";
      $("btnRowPaste").disabled = true;
    }
    const delRowBtn = $("btnRowDelete");
    delRowBtn.textContent = count === 1 ? "🗑 1段削除" : `🗑 選択${count}段を削除`;
    delRowBtn.disabled = st.grid.length - count < 1;

    const numCols = st.grid[0]?.length || 1;
    const colCount = st.selEndCol - st.selStartCol + 1;
    const jpRight = numCols - st.selEndCol;
    const jpLeft = numCols - st.selStartCol;
    const colRangeLabel =
      colCount === 1
        ? `右から${jpRight}目目`
        : `右から${jpRight}〜${jpLeft}目目（${colCount}目）`;
    $("chartColSelBadge").textContent = `選択列: ${colRangeLabel}`;

    const colClipBadge = $("chartColClipBadge");
    if (st.copiedCols.length > 0 && st.copiedCols[0]?.length > 0) {
      colClipBadge.textContent = `列コピー済: ${st.copiedColsLabel}`;
      colClipBadge.className = "pill pill-hit";
      $("btnColPasteLeft").disabled = false;
    } else {
      colClipBadge.textContent = "列コピー未設定";
      colClipBadge.className = "pill pill-muted";
      $("btnColPasteLeft").disabled = true;
    }

    const delColBtn = $("btnColDelete");
    delColBtn.textContent = colCount === 1 ? "🗑 1目削除" : `🗑 選択${colCount}目を削除`;
    delColBtn.disabled = numCols - colCount < 1;
    $("btnColInsertLeft").disabled = numCols >= MAX_COLS;
    $("btnColInsertRight").disabled = numCols >= MAX_COLS;
    $("btnColsDec").disabled = numCols <= 1;
    $("btnColsInc").disabled = numCols >= MAX_COLS;
    $("btnRowsDec").disabled = st.grid.length <= 1;
    $("btnRowsInc").disabled = st.grid.length >= MAX_ROWS;

    $("chartHoverStatus").textContent = `${numCols}目 × ${st.grid.length}段`;
    updateLiveStitchCountsUI();
    updateLargeSizeHint();
  }

  function updateShapingModeUI() {
    const isCirc = st.knittingMode === "circular";
    const isCrown = st.topEdge === "crown_gather";
    $("btnModeFlat").classList.toggle("is-active", !isCirc);
    $("btnModeCircular").classList.toggle("is-active", isCirc);
    $("btnBottomOpen").classList.toggle("is-active", st.bottomEdge === "open");
    $("btnBottomCastOn").classList.toggle("is-active", st.bottomEdge === "cast_on");
    $("btnTopOpen").classList.toggle("is-active", st.topEdge === "open");
    $("btnTopBindOff").classList.toggle("is-active", st.topEdge === "bind_off");
    $("btnTopCrownGather").classList.toggle("is-active", isCrown);
    $("chartAutoNoStitch").checked = Boolean(st.autoNoStitch);

    const modeBadge = $("chartModeBadge");
    const parts = [];
    if (isCirc) {
      parts.push(isCrown ? "🧢 輪編み＋帽子絞り" : "🔄 輪編み");
    }
    if (st.bottomEdge === "cast_on") {
      parts.push("下端: 作り目");
    }
    if (st.topEdge === "bind_off") {
      parts.push("上端: 伏せ目");
    }
    if (parts.length > 0) {
      modeBadge.hidden = false;
      modeBadge.textContent = parts.join(" ｜ ");
    } else {
      modeBadge.hidden = true;
    }
  }

  function updateLiveStitchCountsUI() {
    const { counts, hasMismatch } = computeRowStitchCounts(st.grid);
    const badge = $("chartLiveCountBadge");
    if (counts.length === 0) {
      badge.textContent = "生きた目数: —";
      badge.className = "pill pill-muted";
      return;
    }
    const first = counts[0].produce;
    const last = counts[counts.length - 1].produce;
    const allEqual = counts.every((c) => c.produce === first);
    if (hasMismatch) {
      const badRows = counts
        .map((c, i) => (c.mismatch ? `${i + 1}段` : null))
        .filter(Boolean)
        .slice(0, 4)
        .join("・");
      badge.textContent = `⚠ 目数不整合 (${badRows})`;
      badge.className = "pill pill-miss";
    } else if (allEqual) {
      badge.textContent = `生きた目数: 各段 ${first}目`;
      badge.className = "pill pill-hit";
    } else {
      badge.textContent = `生きた目数: 1段目 ${first}目 → 最上段 ${last}目`;
      badge.className = "pill pill-accent";
    }

    // Highlight mismatched row ruler ticks on SVG canvas
    const svg = document.getElementById("chartMasterSvg");
    if (svg) {
      svg.querySelectorAll(".svg-row-tick").forEach((el) => {
        const r = Number(el.dataset.row);
        const cInfo = counts[r];
        el.classList.toggle("is-mismatch", Boolean(cInfo && cInfo.mismatch));
      });
    }
  }

  function updateSaveHeaderUI() {
    const rec = st.selectedRecord;
    const isUser = Boolean(rec && rec.source === "user");
    const saveBtn = $("btnChartSave");
    const delBtn = $("btnChartDelete");
    const badge = $("chartSourceBadge");

    if (isUser) {
      saveBtn.textContent = "上書き保存";
      badge.textContent = "★ マイ編み図（保存済み）";
      badge.className = "pill pill-user";
      delBtn.disabled = false;
    } else if (rec && rec.source === "preset") {
      saveBtn.textContent = "別名でマイ編み図に保存";
      badge.textContent = "📦 サンプル編み図（編集すると別名保存）";
      badge.className = "pill pill-muted";
      delBtn.disabled = true;
    } else {
      saveBtn.textContent = "マイ編み図として保存";
      badge.textContent = "✦ 未保存の新規編み図";
      badge.className = "pill pill-accent";
      delBtn.disabled = true;
    }
  }

  function syncDimensionInputs() {
    $("chartRowsInput").value = String(st.grid.length);
    $("chartColsInput").value = String(st.grid[0]?.length || 0);
  }

  // -------------------------------------------------------------------------
  // Side Palette Rendering (Driven by Modular SYMBOL_CATEGORIES Registry)
  // -------------------------------------------------------------------------
  function setActiveTool(token) {
    st.activeTool = token;
    document.querySelectorAll("#chartPaletteCategories .palette-btn").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.token === token);
    });
    const cable = parseCableToken(token);
    const spanW = cable ? cable.width : MULTI_INC_WIDTHS[token] || 1;
    const stdName = getStandardSymbolName(token);
    const info = spanW > 1 ? `選択中: ${stdName}（幅${spanW}目）` : `選択中: ${stdName}`;
    $("chartActiveToolInfo").textContent = info;
    $("chartActiveToolInfo").title = SYMBOL_LOOKUP.get(token)?.tooltip || `${stdName} [${token}]`;
  }

  function renderPalettes() {
    const container = $("chartPaletteCategories");
    container.innerHTML = "";

    for (const cat of SYMBOL_CATEGORIES) {
      const details = document.createElement("details");
      details.className = "palette-category";
      details.dataset.category = cat.id;
      if (cat.defaultOpen) details.open = true;

      const summary = document.createElement("summary");
      summary.className = "palette-category-summary";
      summary.textContent = cat.title;
      details.appendChild(summary);

      const gridEl = document.createElement("div");
      gridEl.className = `palette-category-grid ${cat.columns === 1 ? "cols-1" : ""}`;
      if (cat.id === "basic") gridEl.id = "chartBasicPalette";
      if (cat.id === "cables") gridEl.id = "chartCablePalette";

      for (const item of cat.items) {
        const btn = document.createElement("button");
        btn.type = "button";
        const isMultiInc = Boolean(MULTI_INC_WIDTHS[item.token]);
        btn.className = `palette-btn ${cat.kind === "cable" ? "palette-cable-btn" : ""}`;
        btn.dataset.token = item.token;
        btn.title = item.tooltip;
        let iconHtml;
        if (cat.kind === "cable") {
          iconHtml = `<span class="pal-icon pal-cable-icon">${renderCableSvg(item.token, { mini: true })}</span>`;
        } else if (isMultiInc) {
          iconHtml = `<span class="pal-icon">${renderMultiIncreaseSvg(item.token, { mini: true })}</span>`;
        } else {
          iconHtml = `<span class="pal-icon">${renderBasicSymbolSvg(item.token, { mini: true })}</span>`;
        }
        btn.innerHTML = `${iconHtml}<span class="pal-label">${escapeHtml(item.label)}</span>`;
        btn.addEventListener("click", () => setActiveTool(item.token));
        gridEl.appendChild(btn);
      }

      details.appendChild(gridEl);
      container.appendChild(details);
    }

    setActiveTool(st.activeTool);
  }

  // -------------------------------------------------------------------------
  // High-Performance Single-SVG Chart Canvas (64x64 ~ 120x100 @ 60fps)
  // -------------------------------------------------------------------------
  function buildRowContentMarkup(r) {
    const numRows = st.grid.length;
    const row = st.grid[r];
    const spans = getRowSpans(row);
    const y = (numRows - 1 - r) * UNIT_H;
    const parts = [];

    for (const sp of spans) {
      const x = sp.start * UNIT_W;
      if (sp.cable) {
        // Cover underlying vertical grid lines cleanly with paper background
        parts.push(
          `<g transform="translate(${x},${y})">` +
            `<rect x="0.8" y="0.8" width="${sp.width * UNIT_W - 1.6}" height="${UNIT_H - 1.6}" fill="#faf8f4"/>` +
            `${buildCableGroupInnerSvg(sp.cable, UNIT_W, UNIT_H)}` +
            `</g>`
        );
      } else if (sp.multiInc) {
        parts.push(
          `<g transform="translate(${x},${y})">` +
            `<rect x="0.8" y="0.8" width="${sp.width * UNIT_W - 1.6}" height="${UNIT_H - 1.6}" fill="#faf8f4"/>` +
            `${renderMultiIncreaseInnerSvg(sp.multiInc, UNIT_W, UNIT_H)}` +
            `</g>`
        );
      } else if (!(sp.token === "k" && st.blankK)) {
        const normTok = sp.token === "ssk" ? "skp" : sp.token;
        const known = SINGLE_SYMBOL_DEF_TOKENS.includes(normTok);
        if (known) {
          parts.push(
            `<use href="#${symDomId(normTok)}" x="${x}" y="${y}" width="${UNIT_W}" height="${UNIT_H}"/>`
          );
        } else {
          parts.push(
            `<text x="${x + UNIT_W / 2}" y="${y + UNIT_H / 2}" text-anchor="middle" dominant-baseline="central" font-size="11" fill="currentColor">${escapeHtml(sp.token)}</text>`
          );
        }
      }
    }
    return parts.join("");
  }

  function updateRowDomIncremental(r) {
    const svg = document.getElementById("chartMasterSvg");
    if (!svg) return;
    const rowG = svg.querySelector(`g[data-row="${r}"]`);
    if (!rowG) return;
    rowG.innerHTML = buildRowContentMarkup(r);
  }

  function scheduleDirtyRowsFlush() {
    if (st.paintRafId != null) return;
    st.paintRafId = requestAnimationFrame(() => {
      st.paintRafId = null;
      for (const r of st.dirtyRows) {
        updateRowDomIncremental(r);
      }
      st.dirtyRows.clear();
    });
  }

  function applyZoomToMasterSvg() {
    const svg = document.getElementById("chartMasterSvg");
    const meta = st.svgMeta;
    $("chartZoomSlider").value = String(st.cellPx);
    $("chartZoomVal").textContent = `${st.cellPx}px`;
    if (!svg || !meta) return;

    const { numCols, numRows } = meta;
    const cellW = st.cellPx;
    const cellH = Math.max(7, Math.round(cellW * (UNIT_H / UNIT_W) * 10) / 10);
    const totalW = Math.round(RULER_W_PX * 2 + numCols * cellW);
    const totalH = Math.round(RULER_H_PX * 2 + numRows * cellH);

    svg.setAttribute("width", String(totalW));
    svg.setAttribute("height", String(totalH));
    svg.setAttribute("viewBox", `0 0 ${totalW} ${totalH}`);

    // Scale inner logical grid group cleanly to current cellPx
    const scaleX = cellW / UNIT_W;
    const scaleY = cellH / UNIT_H;
    const gridTransform = `translate(${RULER_W_PX}, ${RULER_H_PX}) scale(${scaleX.toFixed(5)}, ${scaleY.toFixed(5)})`;
    const gridRoot = svg.querySelector("#svgGridRoot");
    if (gridRoot) gridRoot.setAttribute("transform", gridTransform);

    // Update ruler band rects & positioned crisp labels (only <= 440 elements -> < 1ms)
    const rulerFontPx = Math.max(9, Math.min(11.5, cellW * 0.42 + 4.5));
    svg.classList.toggle("zoom-thin-5", cellW <= 18 && cellW > 11);
    svg.classList.toggle("zoom-thin-10", cellW <= 11);

    const gridW = numCols * cellW;
    const gridH = numRows * cellH;

    const topBg = svg.querySelector("#svgRulerTopBg");
    const botBg = svg.querySelector("#svgRulerBotBg");
    const leftBg = svg.querySelector("#svgRulerLeftBg");
    const rightBg = svg.querySelector("#svgRulerRightBg");
    if (topBg) {
      topBg.setAttribute("x", String(RULER_W_PX));
      topBg.setAttribute("y", "0");
      topBg.setAttribute("width", String(gridW));
      topBg.setAttribute("height", String(RULER_H_PX));
    }
    if (botBg) {
      botBg.setAttribute("x", String(RULER_W_PX));
      botBg.setAttribute("y", String(RULER_H_PX + gridH));
      botBg.setAttribute("width", String(gridW));
      botBg.setAttribute("height", String(RULER_H_PX));
    }
    if (leftBg) {
      leftBg.setAttribute("x", "0");
      leftBg.setAttribute("y", String(RULER_H_PX));
      leftBg.setAttribute("width", String(RULER_W_PX));
      leftBg.setAttribute("height", String(gridH));
    }
    if (rightBg) {
      rightBg.setAttribute("x", String(RULER_W_PX + gridW));
      rightBg.setAttribute("y", String(RULER_H_PX));
      rightBg.setAttribute("width", String(RULER_W_PX));
      rightBg.setAttribute("height", String(gridH));
    }

    // Reposition corner rects
    const cornerTR = svg.querySelector("#svgCornerTR");
    const cornerBL = svg.querySelector("#svgCornerBL");
    const cornerBR = svg.querySelector("#svgCornerBR");
    if (cornerTR) cornerTR.setAttribute("x", String(RULER_W_PX + gridW));
    if (cornerBL) cornerBL.setAttribute("y", String(RULER_H_PX + gridH));
    if (cornerBR) {
      cornerBR.setAttribute("x", String(RULER_W_PX + gridW));
      cornerBR.setAttribute("y", String(RULER_H_PX + gridH));
    }

    // Reposition top & bottom column ruler ticks
    svg.querySelectorAll(".svg-col-tick").forEach((el) => {
      const c = Number(el.dataset.col);
      const isBottom = el.dataset.side === "bottom";
      const cx = RULER_W_PX + (c + 0.5) * cellW;
      const cy = isBottom ? RULER_H_PX + gridH + RULER_H_PX / 2 : RULER_H_PX / 2;
      el.setAttribute("x", cx.toFixed(1));
      el.setAttribute("y", cy.toFixed(1));
      el.setAttribute("font-size", rulerFontPx.toFixed(1));
    });

    // Reposition left & right row ruler ticks
    svg.querySelectorAll(".svg-row-tick").forEach((el) => {
      const r = Number(el.dataset.row);
      const isRight = el.dataset.side === "right";
      const cx = isRight ? RULER_W_PX + gridW + RULER_W_PX / 2 : RULER_W_PX / 2;
      const cy = RULER_H_PX + (numRows - 1 - r + 0.5) * cellH;
      el.setAttribute("x", cx.toFixed(1));
      el.setAttribute("y", cy.toFixed(1));
      el.setAttribute("font-size", rulerFontPx.toFixed(1));
    });

    // Reposition ruler selection highlight rects
    meta.cellW = cellW;
    meta.cellH = cellH;
    meta.gridW = gridW;
    meta.gridH = gridH;
    updateSelectionOverlays();
  }

  function updateSelectionOverlays() {
    const svg = document.getElementById("chartMasterSvg");
    const meta = st.svgMeta;
    if (!svg || !meta) return;
    clampSelection();

    const { numCols, numRows, cellW, cellH, gridW, gridH } = meta;

    // Logical-space row & col highlights inside #svgGridRoot
    const rowSel = svg.querySelector("#svgRowSelRect");
    if (rowSel) {
      const yTop = (numRows - 1 - st.selEndRow) * UNIT_H;
      const h = (st.selEndRow - st.selStartRow + 1) * UNIT_H;
      rowSel.setAttribute("x", "0");
      rowSel.setAttribute("y", String(yTop));
      rowSel.setAttribute("width", String(numCols * UNIT_W));
      rowSel.setAttribute("height", String(h));
    }

    const colSel = svg.querySelector("#svgColSelRect");
    if (colSel) {
      const colSpanW = (st.selEndCol - st.selStartCol + 1) * UNIT_W;
      colSel.setAttribute("x", String(st.selStartCol * UNIT_W));
      colSel.setAttribute("y", "0");
      colSel.setAttribute("width", String(colSpanW));
      colSel.setAttribute("height", String(numRows * UNIT_H));
    }

    // Pixel-space ruler highlight bars
    const rLeftSel = svg.querySelector("#svgRulerRowSelL");
    const rRightSel = svg.querySelector("#svgRulerRowSelR");
    const ry = RULER_H_PX + (numRows - 1 - st.selEndRow) * cellH;
    const rh = (st.selEndRow - st.selStartRow + 1) * cellH;
    if (rLeftSel) {
      rLeftSel.setAttribute("y", ry.toFixed(1));
      rLeftSel.setAttribute("height", rh.toFixed(1));
    }
    if (rRightSel) {
      rRightSel.setAttribute("x", String(RULER_W_PX + gridW));
      rRightSel.setAttribute("y", ry.toFixed(1));
      rRightSel.setAttribute("height", rh.toFixed(1));
    }

    const cTopSel = svg.querySelector("#svgRulerColSelT");
    const cBotSel = svg.querySelector("#svgRulerColSelB");
    const cx = RULER_W_PX + st.selStartCol * cellW;
    const cw = (st.selEndCol - st.selStartCol + 1) * cellW;
    if (cTopSel) {
      cTopSel.setAttribute("x", cx.toFixed(1));
      cTopSel.setAttribute("width", cw.toFixed(1));
    }
    if (cBotSel) {
      cBotSel.setAttribute("x", cx.toFixed(1));
      cBotSel.setAttribute("y", String(RULER_H_PX + gridH));
      cBotSel.setAttribute("width", cw.toFixed(1));
    }

    // Highlight selected ruler tick text white
    svg.querySelectorAll(".svg-row-tick").forEach((el) => {
      const r = Number(el.dataset.row);
      el.classList.toggle("is-selected", r >= st.selStartRow && r <= st.selEndRow);
    });
    svg.querySelectorAll(".svg-col-tick").forEach((el) => {
      const c = Number(el.dataset.col);
      el.classList.toggle("is-selected", c >= st.selStartCol && c <= st.selEndCol);
    });
  }

  function clearHoverOverlay() {
    const hr = document.getElementById("svgHoverRect");
    if (hr) hr.setAttribute("visibility", "hidden");
    const numCols = st.grid[0]?.length || 0;
    $("chartHoverStatus").textContent = `${numCols}目 × ${st.grid.length}段`;
  }

  function updateHoverOverlay(rowIdx, colIdx) {
    const hr = document.getElementById("svgHoverRect");
    const numRows = st.grid.length;
    const numCols = st.grid[0]?.length || 0;
    if (!hr || rowIdx < 0 || rowIdx >= numRows || colIdx < 0 || colIdx >= numCols) {
      clearHoverOverlay();
      return;
    }

    const spanW = getMultiSpanWidth(st.activeTool);
    const width = spanW;
    const valid = colIdx + width <= numCols;
    const drawW = Math.min(width, numCols - colIdx);
    const x = colIdx * UNIT_W;
    const y = (numRows - 1 - rowIdx) * UNIT_H;

    hr.setAttribute("x", String(x + 1));
    hr.setAttribute("y", String(y + 1));
    hr.setAttribute("width", String(drawW * UNIT_W - 2));
    hr.setAttribute("height", String(UNIT_H - 2));
    hr.setAttribute("fill", valid ? "rgba(37, 99, 235, 0.22)" : "rgba(220, 38, 38, 0.25)");
    hr.setAttribute("stroke", valid ? "#2563eb" : "#dc2626");
    hr.setAttribute("visibility", "visible");

    // Live Japanese coordinate & symbol readout
    const rowNum = rowIdx + 1;
    const jpCol = numCols - colIdx;
    const spans = getRowSpans(st.grid[rowIdx]);
    const hitSpan = spans.find((sp) => colIdx >= sp.start && colIdx <= sp.end);
    const symName = hitSpan ? getStandardSymbolName(hitSpan.token) : "";
    $("chartHoverStatus").textContent = `${rowNum}段目・右から${jpCol}目目：${symName}`;
  }

  function hitTestSvgPointer(ev) {
    const svg = document.getElementById("chartMasterSvg");
    const meta = st.svgMeta;
    if (!svg || !meta) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;

    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const { numCols, numRows, cellW, cellH, gridW, gridH } = meta;

    const inX = px >= RULER_W_PX && px < RULER_W_PX + gridW;
    const inY = py >= RULER_H_PX && py < RULER_H_PX + gridH;
    const colIdx = Math.max(0, Math.min(numCols - 1, Math.floor((px - RULER_W_PX) / cellW)));
    const visRow = Math.max(0, Math.min(numRows - 1, Math.floor((py - RULER_H_PX) / cellH)));
    const rowIdx = numRows - 1 - visRow;

    if (inX && inY) return { zone: "cell", rowIdx, colIdx };
    if (inY && (px < RULER_W_PX || px >= RULER_W_PX + gridW)) {
      return { zone: "row-ruler", rowIdx, colIdx };
    }
    if (inX && (py < RULER_H_PX || py >= RULER_H_PX + gridH)) {
      return { zone: "col-ruler", rowIdx, colIdx };
    }
    return { zone: "corner", rowIdx, colIdx };
  }

  function renderGrid() {
    const container = $("chartGridContainer");
    const numRows = st.grid.length;
    const numCols = st.grid[0]?.length || 0;
    if (numRows === 0 || numCols === 0) {
      container.innerHTML = "";
      st.svgMeta = null;
      return;
    }

    clampSelection();
    syncDimensionInputs();

    const logicalW = numCols * UNIT_W;
    const logicalH = numRows * UNIT_H;

    // Build crisp grid lines as TWO compact SVG <path> elements (minor lines + 5-stitch/5-row bold guides)
    const minorPaths = [];
    const majorPaths = [];

    for (let c = 0; c <= numCols; c += 1) {
      const x = c * UNIT_W;
      const jpColFromRight = numCols - c;
      if (c > 0 && c < numCols && jpColFromRight % 5 === 0) {
        majorPaths.push(`M ${x} 0 V ${logicalH}`);
      } else {
        minorPaths.push(`M ${x} 0 V ${logicalH}`);
      }
    }
    for (let visR = 0; visR <= numRows; visR += 1) {
      const y = visR * UNIT_H;
      const rowBelow = numRows - visR; // Row number immediately below this horizontal edge
      if (visR > 0 && visR < numRows && rowBelow % 5 === 0) {
        majorPaths.push(`M 0 ${y} H ${logicalW}`);
      } else {
        minorPaths.push(`M 0 ${y} H ${logicalW}`);
      }
    }

    // Build per-row stitch groups (Row H at top down to Row 1 at bottom)
    const rowGroups = [];
    for (let r = numRows - 1; r >= 0; r -= 1) {
      rowGroups.push(`<g data-row="${r}">${buildRowContentMarkup(r)}</g>`);
    }

    // Build ruler ticks (top/bottom columns, left/right rows)
    const colTicks = [];
    for (let c = 0; c < numCols; c += 1) {
      const jpCol = numCols - c;
      const cls = [
        "svg-ruler-text svg-col-tick",
        jpCol % 5 === 0 ? "is-major is-div-5" : "",
        jpCol % 10 === 0 ? "is-div-10" : "",
        jpCol === 1 || jpCol === numCols ? "is-edge" : "",
      ]
        .filter(Boolean)
        .join(" ");
      colTicks.push(`<text class="${cls}" data-col="${c}" data-side="top">${jpCol}</text>`);
      colTicks.push(`<text class="${cls}" data-col="${c}" data-side="bottom">${jpCol}</text>`);
    }

    const rowTicks = [];
    for (let r = 0; r < numRows; r += 1) {
      const rowNum = r + 1;
      const cls = [
        "svg-ruler-text svg-row-tick",
        rowNum % 5 === 0 ? "is-major is-div-5" : "",
        rowNum % 10 === 0 ? "is-div-10" : "",
        rowNum === 1 || rowNum === numRows ? "is-edge" : "",
      ]
        .filter(Boolean)
        .join(" ");
      rowTicks.push(`<text class="${cls}" data-row="${r}" data-side="left">${rowNum}</text>`);
      rowTicks.push(`<text class="${cls}" data-row="${r}" data-side="right">${rowNum}</text>`);
    }

    container.innerHTML = `
      <svg id="chartMasterSvg" class="chart-master-svg" xmlns="${SVG_NS}" role="img" aria-label="日本式編み図グリッド ${numCols}目×${numRows}段">
        ${buildMasterSymbolDefsSvg()}

        <!-- Ruler Backgrounds -->
        <rect id="svgRulerTopBg" class="svg-ruler-bg" x="0" y="0" width="0" height="${RULER_H_PX}"/>
        <rect id="svgRulerBotBg" class="svg-ruler-bg" x="0" y="0" width="0" height="${RULER_H_PX}"/>
        <rect id="svgRulerLeftBg" class="svg-ruler-bg" x="0" y="0" width="${RULER_W_PX}" height="0"/>
        <rect id="svgRulerRightBg" class="svg-ruler-bg" x="0" y="0" width="${RULER_W_PX}" height="0"/>

        <!-- Ruler Corners -->
        <rect class="svg-ruler-corner" x="0" y="0" width="${RULER_W_PX}" height="${RULER_H_PX}"/>
        <rect id="svgCornerTR" class="svg-ruler-corner" x="0" y="0" width="${RULER_W_PX}" height="${RULER_H_PX}"/>
        <rect id="svgCornerBL" class="svg-ruler-corner" x="0" y="0" width="${RULER_W_PX}" height="${RULER_H_PX}"/>
        <rect id="svgCornerBR" class="svg-ruler-corner" x="0" y="0" width="${RULER_W_PX}" height="${RULER_H_PX}"/>
        <text x="${RULER_W_PX / 2}" y="${RULER_H_PX / 2}" class="svg-ruler-text" font-size="9">段＼目</text>

        <!-- Active Ruler Selection Bars -->
        <rect id="svgRulerRowSelL" x="0" y="0" width="${RULER_W_PX}" height="0" fill="#2563eb"/>
        <rect id="svgRulerRowSelR" x="0" y="0" width="${RULER_W_PX}" height="0" fill="#2563eb"/>
        <rect id="svgRulerColSelT" x="0" y="0" width="0" height="${RULER_H_PX}" fill="#059669"/>
        <rect id="svgRulerColSelB" x="0" y="0" width="0" height="${RULER_H_PX}" fill="#059669"/>

        <!-- Scaled Logical Chart Grid -->
        <g id="svgGridRoot">
          <rect x="0" y="0" width="${logicalW}" height="${logicalH}" fill="#faf8f4"/>
          <rect id="svgRowSelRect" x="0" y="0" width="${logicalW}" height="${UNIT_H}" fill="rgba(37, 99, 235, 0.11)"/>
          <rect id="svgColSelRect" x="0" y="0" width="${UNIT_W}" height="${logicalH}" fill="rgba(5, 150, 105, 0.11)"/>
          <path d="${minorPaths.join(" ")}" fill="none" stroke="#cbc5b9" stroke-width="1" vector-effect="non-scaling-stroke"/>
          <path d="${majorPaths.join(" ")}" fill="none" stroke="#596579" stroke-width="2" vector-effect="non-scaling-stroke"/>
          <g id="svgRowsLayer">${rowGroups.join("")}</g>
          <rect id="svgHoverRect" x="0" y="0" width="${UNIT_W}" height="${UNIT_H}" fill="none" stroke="#2563eb" stroke-width="2.2" vector-effect="non-scaling-stroke" visibility="hidden" pointer-events="none"/>
        </g>

        <!-- Crisp Ruler Numbers -->
        <g id="svgRulerTicksLayer">
          ${colTicks.join("")}
          ${rowTicks.join("")}
        </g>
      </svg>
    `;

    st.svgMeta = { numCols, numRows, cellW: st.cellPx, cellH: st.cellPx, gridW: 0, gridH: 0 };
    applyZoomToMasterSvg();

    const svg = document.getElementById("chartMasterSvg");
    svg.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const hit = hitTestSvgPointer(ev);
      if (!hit) return;
      ev.preventDefault();

      if (hit.zone === "row-ruler") {
        st.isSelectingRows = true;
        st.lastSelectionKind = "row";
        selectRowRuler(hit.rowIdx, ev.shiftKey);
        return;
      }
      if (hit.zone === "col-ruler") {
        st.isSelectingCols = true;
        st.lastSelectionKind = "col";
        selectColRuler(hit.colIdx, ev.shiftKey);
        return;
      }
      if (hit.zone === "cell") {
        const isMultiTool = getMultiSpanWidth(st.activeTool) > 1;
        const spec = STITCH_SPECS[st.activeTool];
        const isShapingTool =
          isMultiTool || (spec && (spec.consume !== 1 || spec.produce !== 1));
        if (isMultiTool || (isShapingTool && st.activeTool !== ".")) {
          pushHistorySnapshot();
          const res = applyToolToRowInPlace(st.grid[hit.rowIdx], hit.colIdx, st.activeTool);
          if (!res.ok) {
            st.undoStack.pop();
            updateHistoryButtons();
            showToast(res.reason, true);
            return;
          }
          if (res.changed && st.autoNoStitch) {
            const prevCols = st.grid[0].length;
            st.grid = autoAlignNoStitchGrid(st.grid, {
              preferredCol: hit.colIdx,
              startRow: Math.max(1, hit.rowIdx),
              maxCols: MAX_COLS,
            });
            if (st.grid[0].length !== prevCols) {
              renderGrid();
            } else {
              for (let r = Math.max(0, hit.rowIdx); r < st.grid.length; r += 1) {
                updateRowDomIncremental(r);
              }
              updateLiveStitchCountsUI();
            }
          } else {
            updateRowDomIncremental(hit.rowIdx);
            updateLiveStitchCountsUI();
          }
          updateHoverOverlay(hit.rowIdx, hit.colIdx);
        } else {
          pushHistorySnapshot();
          st.isPainting = true;
          const prevTok = st.grid[hit.rowIdx][hit.colIdx];
          const prevSpec = STITCH_SPECS[prevTok];
          const wasShaping = prevSpec && (prevSpec.consume !== 1 || prevSpec.produce !== 1);
          const res = applyToolToRowInPlace(st.grid[hit.rowIdx], hit.colIdx, st.activeTool);
          if (res.ok && res.changed) {
            if (st.autoNoStitch && wasShaping && st.activeTool !== ".") {
              const prevCols = st.grid[0].length;
              st.grid = autoAlignNoStitchGrid(st.grid, {
                preferredCol: hit.colIdx,
                startRow: Math.max(1, hit.rowIdx),
                maxCols: MAX_COLS,
                protectedCol: prevTok === "." ? hit.colIdx : null,
              });
              if (st.grid[0].length !== prevCols) {
                renderGrid();
              } else {
                for (let r = Math.max(0, hit.rowIdx); r < st.grid.length; r += 1) {
                  st.dirtyRows.add(r);
                }
                scheduleDirtyRowsFlush();
              }
            } else {
              st.dirtyRows.add(hit.rowIdx);
              scheduleDirtyRowsFlush();
            }
            updateLiveStitchCountsUI();
          }
          updateHoverOverlay(hit.rowIdx, hit.colIdx);
        }
      }
    });

    svg.addEventListener("pointermove", (ev) => {
      const hit = hitTestSvgPointer(ev);
      if (!hit) {
        clearHoverOverlay();
        return;
      }
      if (st.isSelectingRows && (hit.zone === "row-ruler" || hit.zone === "cell")) {
        selectRowRuler(hit.rowIdx, true);
        return;
      }
      if (st.isSelectingCols && (hit.zone === "col-ruler" || hit.zone === "cell")) {
        selectColRuler(hit.colIdx, true);
        return;
      }
      if (hit.zone === "cell") {
        updateHoverOverlay(hit.rowIdx, hit.colIdx);
        if (st.isPainting && getMultiSpanWidth(st.activeTool) === 1) {
          const prevTok = st.grid[hit.rowIdx][hit.colIdx];
          const prevSpec = STITCH_SPECS[prevTok];
          const wasShaping = prevSpec && (prevSpec.consume !== 1 || prevSpec.produce !== 1);
          const res = applyToolToRowInPlace(st.grid[hit.rowIdx], hit.colIdx, st.activeTool);
          if (res.ok && res.changed) {
            if (st.autoNoStitch && wasShaping && st.activeTool !== ".") {
              const prevCols = st.grid[0].length;
              st.grid = autoAlignNoStitchGrid(st.grid, {
                preferredCol: hit.colIdx,
                startRow: Math.max(1, hit.rowIdx),
                maxCols: MAX_COLS,
                protectedCol: prevTok === "." ? hit.colIdx : null,
              });
              if (st.grid[0].length !== prevCols) {
                renderGrid();
              } else {
                for (let r = Math.max(0, hit.rowIdx); r < st.grid.length; r += 1) {
                  st.dirtyRows.add(r);
                }
                scheduleDirtyRowsFlush();
              }
            } else {
              st.dirtyRows.add(hit.rowIdx);
              scheduleDirtyRowsFlush();
            }
            updateLiveStitchCountsUI();
          }
        }
      } else {
        clearHoverOverlay();
      }
    });

    svg.addEventListener("pointerleave", () => {
      clearHoverOverlay();
    });

    updateRowActionStatus();
    updateHistoryButtons();
  }

  function setZoomPx(px) {
    const clamped = Math.max(MIN_CELL_PX, Math.min(MAX_CELL_PX, Math.round(px)));
    st.cellPx = clamped;
    applyZoomToMasterSvg();
  }

  function fitGridToViewport() {
    const numRows = st.grid.length || 1;
    const numCols = st.grid[0]?.length || 1;
    const wrap = $("chartCanvasWrap");
    const availW = Math.max(240, (wrap?.clientWidth || 960) - RULER_W_PX * 2 - 32);
    const availH = Math.max(240, (wrap?.clientHeight || 560) - RULER_H_PX * 2 - 32);

    const maxWByCols = availW / numCols;
    const maxWByRows = (availH / numRows) * (UNIT_W / UNIT_H);
    const fitPx = Math.floor(Math.min(maxWByCols, maxWByRows));
    setZoomPx(Math.max(MIN_CELL_PX, Math.min(MAX_CELL_PX, fitPx)));
    showToast(`全体フィット（セル幅 ${st.cellPx}px）に調整しました`);
  }

  function selectRowRuler(rowIdx, shiftKey) {
    if (shiftKey) {
      st.selStartRow = Math.min(st.selAnchorRow, rowIdx);
      st.selEndRow = Math.max(st.selAnchorRow, rowIdx);
    } else {
      st.selAnchorRow = rowIdx;
      st.selStartRow = rowIdx;
      st.selEndRow = rowIdx;
    }
    updateRowActionStatus();
    updateSelectionOverlays();
  }

  function selectColRuler(colIdx, shiftKey = false) {
    if (shiftKey) {
      st.selStartCol = Math.min(st.selAnchorCol, colIdx);
      st.selEndCol = Math.max(st.selAnchorCol, colIdx);
    } else {
      st.selAnchorCol = colIdx;
      st.selStartCol = colIdx;
      st.selEndCol = colIdx;
    }
    updateRowActionStatus();
    updateSelectionOverlays();
  }

  // -------------------------------------------------------------------------
  // Row Copy / Paste / Repeat / Insert / Delete & Column & Resize Operations
  // -------------------------------------------------------------------------
  function handleRowCopy() {
    clampSelection();
    st.copiedRows = st.grid.slice(st.selStartRow, st.selEndRow + 1).map((r) => [...r]);
    const count = st.copiedRows.length;
    st.copiedLabel =
      count === 1
        ? `${st.selStartRow + 1}段目 (1段)`
        : `${st.selStartRow + 1}〜${st.selEndRow + 1}段目 (${count}段)`;
    updateRowActionStatus();
    showToast(`${st.copiedLabel}をコピーしました`);
  }

  function handleRowPaste() {
    if (st.copiedRows.length === 0) return;
    clampSelection();
    const numCols = st.grid[0]?.length || 1;
    const startR = st.selStartRow;
    const neededRows = Math.min(MAX_ROWS, startR + st.copiedRows.length);
    const pasteCount = neededRows - startR;
    if (pasteCount <= 0) return;

    pushHistorySnapshot();
    const expanded = neededRows > st.grid.length;
    let next = cloneGrid(st.grid);
    while (next.length < neededRows) {
      const refRow = next[next.length - 1];
      next.push(refRow ? makeInheritedRow(refRow, "k") : Array(numCols).fill("k"));
    }

    for (let i = 0; i < pasteCount; i += 1) {
      const src = st.copiedRows[i];
      let rowCopy;
      if (src.length === numCols) {
        rowCopy = [...src];
      } else if (src.length < numCols) {
        rowCopy = [...src, ...Array(numCols - src.length).fill("k")];
      } else {
        rowCopy = src.slice(0, numCols);
        for (let c = 0; c < numCols; c += 1) {
          const cab = parseCableToken(rowCopy[c]);
          if (cab && c + cab.width > numCols) {
            for (let k = c; k < numCols; k += 1) rowCopy[k] = "k";
          }
        }
      }
      next[startR + i] = rowCopy;
    }

    if (st.autoNoStitch) {
      next = autoAlignNoStitchGrid(next, {
        startRow: Math.max(1, startR),
        maxCols: MAX_COLS,
      });
    }
    st.grid = next;
    st.selStartRow = startR;
    st.selEndRow = startR + pasteCount - 1;
    st.selAnchorRow = startR;
    renderGrid();
    showToast(
      expanded
        ? `${startR + 1}〜${st.selEndRow + 1}段目へ貼り付けました（段数を自動拡張）`
        : `${startR + 1}〜${st.selEndRow + 1}段目へ上書き貼り付けしました`
    );
  }

  function handleRowRepeatAbove() {
    clampSelection();
    const block = st.grid.slice(st.selStartRow, st.selEndRow + 1).map((r) => [...r]);
    if (st.grid.length + block.length > MAX_ROWS) {
      showToast(`段数は最大${MAX_ROWS}段までです`, true);
      return;
    }
    pushHistorySnapshot();
    const insertAt = st.selEndRow + 1;
    let next = cloneGrid(st.grid);
    next.splice(insertAt, 0, ...block);
    if (st.autoNoStitch) {
      next = autoAlignNoStitchGrid(next, {
        startRow: Math.max(1, insertAt),
        maxCols: MAX_COLS,
      });
    }
    st.grid = next;
    st.selAnchorRow = insertAt;
    st.selStartRow = insertAt;
    st.selEndRow = insertAt + block.length - 1;
    renderGrid();
    showToast(`選択した${block.length}段を${insertAt + 1}段目〜に複製しました`);
  }

  function handleRowInsert(position) {
    clampSelection();
    if (st.grid.length >= MAX_ROWS) {
      showToast(`段数は最大${MAX_ROWS}段までです`, true);
      return;
    }
    pushHistorySnapshot();
    const fillSym = st.activeTool === "p" ? "p" : "k";
    const fillName = fillSym === "p" ? "裏目" : "表目";
    const insertAt = position === "above" ? st.selEndRow + 1 : st.selStartRow;
    let next = cloneGrid(st.grid);
    const refRow = insertAt > 0 ? next[insertAt - 1] : next[0];
    const newRow = refRow
      ? makeInheritedRow(refRow, fillSym)
      : Array(st.grid[0]?.length || 10).fill(fillSym);
    next.splice(insertAt, 0, newRow);
    if (st.autoNoStitch) {
      next = autoAlignNoStitchGrid(next, {
        startRow: Math.max(1, insertAt),
        maxCols: MAX_COLS,
      });
    }
    st.grid = next;
    st.selAnchorRow = insertAt;
    st.selStartRow = insertAt;
    st.selEndRow = insertAt;
    renderGrid();
    showToast(`${insertAt + 1}段目に空段（${fillName}）を挿入しました`);
  }

  function handleRowDelete() {
    clampSelection();
    const delCount = st.selEndRow - st.selStartRow + 1;
    if (st.grid.length - delCount < 1) {
      showToast("最低1段は残す必要があります", true);
      return;
    }
    pushHistorySnapshot();
    let next = cloneGrid(st.grid);
    next.splice(st.selStartRow, delCount);
    if (st.autoNoStitch) {
      next = autoAlignNoStitchGrid(next, {
        startRow: Math.max(1, st.selStartRow),
        maxCols: MAX_COLS,
      });
    }
    st.grid = next;
    st.selAnchorRow = Math.min(st.selStartRow, next.length - 1);
    st.selStartRow = st.selAnchorRow;
    st.selEndRow = st.selAnchorRow;
    renderGrid();
    showToast(`${delCount}段を削除しました`);
  }

  function applyResizeDimensions(newColsRaw, newRowsRaw) {
    const newCols = Math.max(1, Math.min(MAX_COLS, newColsRaw));
    const newRows = Math.max(1, Math.min(MAX_ROWS, newRowsRaw));
    const curRows = st.grid.length;
    const curCols = st.grid[0]?.length || 0;
    if (newRows === curRows && newCols === curCols) return;

    pushHistorySnapshot();
    let next = [];
    for (let r = 0; r < newRows; r += 1) {
      if (r < curRows) {
        const oldRow = st.grid[r];
        if (newCols >= curCols) {
          next.push([...oldRow, ...Array(newCols - curCols).fill("k")]);
        } else {
          const sliced = oldRow.slice(0, newCols);
          for (let c = 0; c < newCols; c += 1) {
            const cab = parseCableToken(sliced[c]);
            if (cab && c + cab.width > newCols) {
              for (let k = c; k < newCols; k += 1) sliced[k] = "k";
            }
          }
          next.push(sliced);
        }
      } else {
        const refRow = next[r - 1];
        next.push(refRow ? makeInheritedRow(refRow, "k") : Array(newCols).fill("k"));
      }
    }
    if (st.autoNoStitch) {
      next = autoAlignNoStitchGrid(next, { startRow: 1, maxCols: MAX_COLS });
    }
    st.grid = next;
    renderGrid();
    // Auto-fit when jumping to large charts (e.g., 64x64) so the user immediately sees the whole grid
    if (newCols >= 40 || newRows >= 40) {
      fitGridToViewport();
    }
    showToast(`グリッドサイズを ${newCols}目 × ${newRows}段 に変更しました`);
  }

  function handleResizeGrid() {
    const newCols = parseInt($("chartColsInput").value, 10) || 10;
    const newRows = parseInt($("chartRowsInput").value, 10) || 10;
    applyResizeDimensions(newCols, newRows);
  }

  function handleStepSize(deltaCols, deltaRows) {
    const curCols = st.grid[0]?.length || 1;
    const curRows = st.grid.length || 1;
    applyResizeDimensions(curCols + deltaCols, curRows + deltaRows);
  }

  function handleColCopy() {
    clampSelection();
    const numCols = st.grid[0]?.length || 1;
    const { block, brokenCount } = extractColumnsFromGrid(st.grid, st.selStartCol, st.selEndCol);
    st.copiedCols = block;
    const colCount = st.selEndCol - st.selStartCol + 1;
    const jpRight = numCols - st.selEndCol;
    const jpLeft = numCols - st.selStartCol;
    st.copiedColsLabel =
      colCount === 1
        ? `右から${jpRight}目目 (1目)`
        : `右から${jpRight}〜${jpLeft}目目 (${colCount}目)`;
    updateRowActionStatus();
    const note =
      brokenCount > 0 ? `（端で途切れた交差${brokenCount}箇所を表目へ安全変換）` : "";
    showToast(`${st.copiedColsLabel}をコピーしました${note}`);
  }

  function handleColPasteLeft() {
    if (!st.copiedCols || st.copiedCols.length === 0 || !st.copiedCols[0]?.length) return;
    clampSelection();
    pushHistorySnapshot();
    const res = pasteColumnsLeftInGrid(st.grid, st.copiedCols, st.selEndCol, MAX_COLS);
    if (!res.ok) {
      st.undoStack.pop();
      updateHistoryButtons();
      return;
    }
    st.grid = st.autoNoStitch
      ? autoAlignNoStitchGrid(res.grid, { startRow: 1, maxCols: MAX_COLS })
      : res.grid;
    st.selStartCol = res.pasteStart;
    st.selEndCol = res.pasteEnd;
    st.selAnchorCol = res.pasteEnd;
    renderGrid();

    const newNumCols = st.grid[0]?.length || 1;
    const jpRight = newNumCols - res.pasteEnd;
    const jpLeft = newNumCols - res.pasteStart;
    const rangeStr = jpRight === jpLeft ? `右から${jpRight}目目` : `右から${jpRight}〜${jpLeft}目目`;
    const notes = [];
    if (res.expanded) notes.push("左端を自動拡張");
    if (res.truncated) notes.push(`上限${MAX_COLS}目のため一部省略`);
    if (res.brokenCount > 0) notes.push(`境界の交差${res.brokenCount}箇所を表目へ安全分解`);
    const suffix = notes.length > 0 ? `（${notes.join("・")}）` : "";
    showToast(`${rangeStr}へ左方向に貼り付けました${suffix}`);
  }

  function handleColRepeatLeft() {
    clampSelection();
    const res = duplicateColumnsLeftInGrid(st.grid, st.selStartCol, st.selEndCol, MAX_COLS);
    if (!res.ok) {
      showToast(res.reason || `目数は最大${MAX_COLS}目までです`, true);
      return;
    }
    pushHistorySnapshot();
    st.grid = st.autoNoStitch
      ? autoAlignNoStitchGrid(res.grid, { startRow: 1, maxCols: MAX_COLS })
      : res.grid;
    st.selStartCol = res.startCol;
    st.selEndCol = res.endCol;
    st.selAnchorCol = res.endCol;
    renderGrid();
    const colCount = res.endCol - res.startCol + 1;
    const newNumCols = st.grid[0]?.length || 1;
    const jpRight = newNumCols - res.endCol;
    const jpLeft = newNumCols - res.startCol;
    const rangeStr = jpRight === jpLeft ? `右から${jpRight}目目` : `右から${jpRight}〜${jpLeft}目目`;
    const note =
      res.brokenCount > 0 ? `（端で途切れた交差${res.brokenCount}箇所を表目へ安全分解）` : "";
    showToast(`選択した${colCount}目を左隣（${rangeStr}）へ複製しました${note}`);
  }

  function handleColInsert(side) {
    clampSelection();
    const numCols = st.grid[0]?.length || 1;
    if (numCols >= MAX_COLS) {
      showToast(`目数は最大${MAX_COLS}目までです`, true);
      return;
    }
    const insertIdx = side === "left" ? st.selStartCol : st.selEndCol + 1;
    const fillSym = st.activeTool === "p" ? "p" : "k";
    const fillName = fillSym === "p" ? "裏目" : "表目";
    pushHistorySnapshot();
    const { grid: nextGrid, brokenCount } = insertColumnInGrid(st.grid, insertIdx, fillSym);
    st.grid = st.autoNoStitch
      ? autoAlignNoStitchGrid(nextGrid, { startRow: 1, maxCols: MAX_COLS })
      : nextGrid;
    st.selAnchorCol = insertIdx;
    st.selStartCol = insertIdx;
    st.selEndCol = insertIdx;
    renderGrid();
    const note =
      brokenCount > 0 ? `（途中にあった交差${brokenCount}箇所を表目へ安全分解）` : "";
    showToast(`${side === "left" ? "左" : "右"}に1目（${fillName}）を挿入しました${note}`);
  }

  function handleColDelete() {
    clampSelection();
    const numCols = st.grid[0]?.length || 1;
    const delCount = st.selEndCol - st.selStartCol + 1;
    if (numCols - delCount < 1) {
      showToast("最低1目は残す必要があります", true);
      return;
    }
    pushHistorySnapshot();
    const { grid: nextGrid, brokenCount } = deleteColumnsInGrid(
      st.grid,
      st.selStartCol,
      st.selEndCol
    );
    st.grid = st.autoNoStitch
      ? autoAlignNoStitchGrid(nextGrid, { startRow: 1, maxCols: MAX_COLS })
      : nextGrid;
    const nextCol = Math.min(st.selStartCol, st.grid[0].length - 1);
    st.selAnchorCol = nextCol;
    st.selStartCol = nextCol;
    st.selEndCol = nextCol;
    renderGrid();
    const note =
      brokenCount > 0 ? `（境界に重なっていた交差${brokenCount}箇所を表目へ安全分解）` : "";
    showToast(`選択した${delCount}目を削除しました${note}`);
  }

  function handleFillAll(symbol) {
    pushHistorySnapshot();
    const numRows = st.grid.length;
    const numCols = st.grid[0]?.length || 10;
    st.grid = Array.from({ length: numRows }, () => Array(numCols).fill(symbol));
    renderGrid();
    showToast(`全面を「${symbol === "k" ? "すべて表目" : "すべて裏目"}」で初期化しました`);
  }

  function handleUndo() {
    if (st.undoStack.length === 0) return;
    st.redoStack.push(cloneGrid(st.grid));
    st.grid = st.undoStack.pop();
    renderGrid();
  }

  function handleRedo() {
    if (st.redoStack.length === 0) return;
    st.undoStack.push(cloneGrid(st.grid));
    st.grid = st.redoStack.pop();
    renderGrid();
  }

  // -------------------------------------------------------------------------
  // Patch Library CRUD & CSV Modal
  // -------------------------------------------------------------------------
  function createDefaultBlankGrid(rows = DEFAULT_NEW_ROWS, cols = DEFAULT_NEW_COLS) {
    return Array.from({ length: rows }, () => Array(cols).fill("k"));
  }

  function resetToNewChart({ silent = false } = {}) {
    st.selectedRecord = null;
    st.grid = createDefaultBlankGrid(DEFAULT_NEW_ROWS, DEFAULT_NEW_COLS);
    st.undoStack = [];
    st.redoStack = [];
    st.selAnchorRow = 0;
    st.selStartRow = 0;
    st.selEndRow = 0;
    st.selAnchorCol = DEFAULT_NEW_COLS - 1;
    st.selStartCol = DEFAULT_NEW_COLS - 1;
    st.selEndCol = DEFAULT_NEW_COLS - 1;
    st.knittingMode = "flat";
    st.bottomEdge = "open";
    st.topEdge = "open";
    st.lastFlatTopEdge = "open";
    st.cellPx = DEFAULT_CELL_PX;
    $("chartPatchSelect").value = "";
    $("chartPatchName").value = "";
    updateSaveHeaderUI();
    updateShapingModeUI();
    showAlert(null);
    renderGrid();
    if (!silent) {
      showToast(`${DEFAULT_NEW_COLS}目×${DEFAULT_NEW_ROWS}段（すべて表目）の新規編み図を作成しました`);
    }
  }

  async function loadPatchById(patchId, source = null) {
    const qs = source ? `?source=${encodeURIComponent(source)}` : "";
    const rec = await apiJson(`/api/patches/${encodeURIComponent(patchId)}${qs}`);
    st.selectedRecord = rec;
    st.grid = cloneGrid(rec.grid);
    st.undoStack = [];
    st.redoStack = [];
    st.selAnchorRow = 0;
    st.selStartRow = 0;
    st.selEndRow = 0;
    const rightCol = Math.max(0, (st.grid[0]?.length || 1) - 1);
    st.selAnchorCol = rightCol;
    st.selStartCol = rightCol;
    st.selEndCol = rightCol;
    st.knittingMode = rec.knitting_mode || "flat";
    st.bottomEdge = rec.bottom_edge || "open";
    st.topEdge = rec.top_edge || (rec.crown_gather ? "crown_gather" : "open");
    if (st.topEdge !== "crown_gather") {
      st.lastFlatTopEdge = st.topEdge;
    }
    $("chartPatchName").value = rec.name || rec.id;
    updateSaveHeaderUI();
    updateShapingModeUI();
    showAlert(null);
    renderGrid();
    if (rec.num_cols >= 40 || rec.num_rows >= 40) {
      fitGridToViewport();
    } else {
      setZoomPx(DEFAULT_CELL_PX);
    }
  }

  async function refreshPatchLibrary(selectKey = null) {
    const data = await apiJson("/api/patches");
    st.patches = data.patches || [];
    const select = $("chartPatchSelect");
    select.innerHTML = "";

    const blankOpt = document.createElement("option");
    blankOpt.value = "";
    blankOpt.textContent = "-- 新規編み図（既存パターンを選択して読込） --";
    select.appendChild(blankOpt);

    const userPatches = st.patches.filter((p) => p.source === "user");
    const presetPatches = st.patches.filter((p) => p.source !== "user");

    if (userPatches.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "★ マイ編み図（保存済み）";
      for (const p of userPatches) {
        const opt = document.createElement("option");
        opt.value = `user:${p.id}`;
        opt.textContent = `${p.name} (${p.num_cols}目×${p.num_rows}段)`;
        grp.appendChild(opt);
      }
      select.appendChild(grp);
    }

    const pGrp = document.createElement("optgroup");
    pGrp.label = "📦 サンプル編み図";
    for (const p of presetPatches) {
      const opt = document.createElement("option");
      opt.value = `preset:${p.id}`;
      const label = p.name || p.id;
      const hasDims = label.includes("目") && label.includes("段");
      opt.textContent = hasDims ? label : `${label} (${p.num_cols}目×${p.num_rows}段)`;
      pGrp.appendChild(opt);
    }
    select.appendChild(pGrp);

    if (selectKey) {
      const target = st.patches.find(
        (p) => `${p.source}:${p.id}` === selectKey || p.id === selectKey
      );
      if (target) {
        select.value = `${target.source}:${target.id}`;
        await loadPatchById(target.id, target.source);
        return;
      }
    }
    resetToNewChart({ silent: true });
  }

  async function handleSavePatch() {
    const isPreset = st.selectedRecord?.source === "preset";
    const isUser = st.selectedRecord?.source === "user";
    let nameVal = $("chartPatchName").value.trim() || "マイ編み図";
    const saveId = isUser ? st.selectedRecord.id : null;

    if (isPreset && nameVal === (st.selectedRecord.name || st.selectedRecord.id)) {
      nameVal = `${nameVal}（カスタム）`;
      $("chartPatchName").value = nameVal;
    }

    try {
      const saved = await apiJson("/api/patches", {
        method: "POST",
        body: JSON.stringify({
          grid: st.grid,
          name: nameVal,
          patch_id: saveId,
          overwrite: true,
          knitting_mode: st.knittingMode,
          bottom_edge: st.bottomEdge,
          top_edge: st.topEdge,
          crown_gather: st.topEdge === "crown_gather",
        }),
      });
      showAlert(null);
      showToast(`マイ編み図「${saved.name}」(${saved.id}.csv) を保存しました`);
      await refreshPatchLibrary(`user:${saved.id}`);
      if (onPatchesMutated) await onPatchesMutated();
    } catch (err) {
      showAlert(`保存エラー: ${err.message}`);
      showToast("保存に失敗しました", true);
    }
  }

  function handleDuplicatePatch() {
    const baseName = $("chartPatchName").value.trim() || "マイ編み図";
    $("chartPatchName").value = baseName.endsWith("（コピー）") ? baseName : `${baseName}（コピー）`;
    st.selectedRecord = null;
    $("chartPatchSelect").value = "";
    updateSaveHeaderUI();
    showToast("コピー状態にしました。「マイ編み図として保存」で新規保存できます。");
  }

  async function handleDeletePatch() {
    if (!st.selectedRecord || st.selectedRecord.source !== "user") return;
    const id = st.selectedRecord.id;
    const name = st.selectedRecord.name || id;
    if (!window.confirm(`マイ編み図「${name}」を削除してもよろしいですか？`)) return;
    try {
      await apiJson(`/api/patches/${encodeURIComponent(id)}`, { method: "DELETE" });
      showToast(`マイ編み図「${name}」を削除しました`);
      await refreshPatchLibrary();
      if (onPatchesMutated) await onPatchesMutated();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function openCsvModal() {
    $("csvModalError").hidden = true;
    $("csvModalError").textContent = "";
    $("csvTextarea").value = gridToCsvLocal(st.grid, $("chartPatchName").value.trim(), {
      knittingMode: st.knittingMode,
      bottomEdge: st.bottomEdge,
      topEdge: st.topEdge,
      crownGather: st.topEdge === "crown_gather",
    });
    $("csvModal").showModal();
  }

  async function handleApplyCsvModal() {
    const text = $("csvTextarea").value;
    try {
      const res = await apiJson("/api/patches/validate", {
        method: "POST",
        body: JSON.stringify({ csv_text: text, name: $("chartPatchName").value.trim() || null }),
      });
      pushHistorySnapshot();
      st.grid = cloneGrid(res.grid);
      st.knittingMode = res.knitting_mode || "flat";
      st.bottomEdge = res.bottom_edge || "open";
      st.topEdge = res.top_edge || (res.crown_gather ? "crown_gather" : "open");
      if (st.topEdge !== "crown_gather") {
        st.lastFlatTopEdge = st.topEdge;
      }
      updateShapingModeUI();
      renderGrid();
      if (res.num_cols >= 40 || res.num_rows >= 40) fitGridToViewport();
      $("csvModal").close();
      showToast(`CSV をグリッド（${res.num_cols}目×${res.num_rows}段）へ反映しました`);
    } catch (err) {
      $("csvModalError").hidden = false;
      $("csvModalError").textContent = err.message;
    }
  }

  // -------------------------------------------------------------------------
  // Synced Yarn Selector & Large 3D Swatch Viewer (Split / Front / Angled / GLB)
  // -------------------------------------------------------------------------
  function refreshYarnDropdown() {
    const yarns = getYarns() || [];
    const select = $("chartYarnSelect");
    const prev = select.value;
    select.innerHTML = "";

    const userYarns = yarns.filter((y) => y.source === "user");
    const presetYarns = yarns
      .filter((y) => y.source !== "user")
      .sort((a, b) => {
        const ra = Number(
          a.config?.thickness?.radius_mm ?? (a.config?.thickness?.diameter_mm ?? 0) * 0.5,
        );
        const rb = Number(
          b.config?.thickness?.radius_mm ?? (b.config?.thickness?.diameter_mm ?? 0) * 0.5,
        );
        return rb - ra || String(a.id).localeCompare(String(b.id));
      });

    if (userYarns.length > 0) {
      const grp = document.createElement("optgroup");
      grp.label = "★ マイ糸（保存済み）";
      for (const y of userYarns) {
        const opt = document.createElement("option");
        opt.value = `user:${y.id}`;
        opt.textContent = y.config.name;
        grp.appendChild(opt);
      }
      select.appendChild(grp);
    }
    const pGrp = document.createElement("optgroup");
    pGrp.label = "📦 プリセット糸";
    for (const y of presetYarns) {
      const opt = document.createElement("option");
      opt.value = `preset:${y.id}`;
      opt.textContent = y.config.name;
      pGrp.appendChild(opt);
    }
    select.appendChild(pGrp);

    if (prev && Array.from(select.options).some((o) => o.value === prev)) {
      select.value = prev;
    } else {
      const def =
        yarns.find((y) => y.id === "undyed_heather_bulky") ||
        yarns.find((y) => y.id === "wool_solid_aran") ||
        yarns[0];
      if (def) select.value = `${def.source}:${def.id}`;
    }
  }

  function appendChartLog(event) {
    const box = $("chartLogConsole");
    const line = document.createElement("div");
    const stageClass = `stage-${String(event?.stage || "job").toLowerCase()}`;
    const isErr = event?.level === "ERROR";
    line.className = `log-line ${isErr ? "log-error" : ""}`;
    const pct = typeof event?.progress === "number" ? ` (${Math.round(event.progress * 100)}%)` : "";
    line.innerHTML =
      `<span class="log-ts">[${event?.timestamp || "--:--:--"}]</span>` +
      `<span class="log-stage ${stageClass}">[${String(event?.stage || "INFO").toUpperCase()}]</span>` +
      `<span class="log-msg">${escapeHtml(event?.message || "")}${pct}</span>`;
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
  }

  function updateChartViewerLabels(result) {
    const isCirc = Boolean(
      (result && result.knitting_mode === "circular") || (!result && st.knittingMode === "circular")
    );
    const hasTop = Boolean(result && result.top_url);
    $("chartTabFront").textContent = isCirc ? "正面" : "表";
    $("chartTabAngled").textContent = "斜め";
    $("chartTabBack").textContent = isCirc ? "背面" : "裏";
    $("chartTabTop").hidden = !(isCirc || hasTop);
    $("chartFrontCap").textContent = isCirc ? "正面（手前側）" : "表（編み図1対1比較）";
    $("chartAngledCap").textContent = isCirc ? "斜め俯瞰（立体形状）" : "斜め見下ろし（立体凹凸）";
    $("chartBackCap").textContent = isCirc ? "背面（180°反対側・段切替）" : "裏（裏面）";
    $("chartTopCap").textContent = "真上（頭頂・上口）";
  }

  function setChartPreviewView(view) {
    const res = st.lastSwatchResult;
    const hasFront = Boolean(res && res.front_url);
    const hasAngled = Boolean(res && res.angled_url);
    const hasBack = Boolean(res && res.back_url);
    const hasTop = Boolean(res && res.top_url);
    const hasGlb = Boolean(res && res.glb_url);

    let effView = view;
    if (effView === "top" && !hasTop && res) {
      effView = "split";
    }
    st.activeView = effView;
    document.querySelectorAll("#chartViewerTabs .vtab").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.view === effView);
    });

    const isSplit = effView === "split";
    const showFront = hasFront && (isSplit || effView === "front");
    const showAngled = hasAngled && (isSplit || effView === "angled");
    const showBack = hasBack && (isSplit || effView === "back");
    const showTop = hasTop && (isSplit || effView === "top");
    const showGlb = hasGlb && effView === "glb";
    const visibleCount = [showFront, showAngled, showBack, showTop].filter(Boolean).length;
    const showMedia = visibleCount > 0;

    const mediaGrid = $("chartMediaGrid");
    mediaGrid.hidden = !showMedia;
    mediaGrid.classList.toggle("is-split", isSplit && visibleCount === 2);
    mediaGrid.classList.toggle("is-split-3", isSplit && visibleCount === 3);
    mediaGrid.classList.toggle("is-split-4", isSplit && visibleCount >= 4);

    $("chartFrontFigure").hidden = !showFront;
    $("chartFrontImg").hidden = !showFront;
    $("chartAngledFigure").hidden = !showAngled;
    $("chartAngledImg").hidden = !showAngled;
    $("chartBackFigure").hidden = !showBack;
    $("chartBackImg").hidden = !showBack;
    $("chartTopFigure").hidden = !showTop;
    $("chartTopImg").hidden = !showTop;
    const mv = $("chartModelViewer");
    const isCircGlb = Boolean(res && res.knitting_mode === "circular");
    mv.setAttribute("shadow-intensity", isCircGlb ? "0.75" : "0");
    mv.hidden = !showGlb;
    if (showGlb) {
      mv.cameraOrbit = "0deg 90deg auto";
      mv.fieldOfView = "22deg";
      if (typeof mv.jumpCameraToGoal === "function") mv.jumpCameraToGoal();
    }
    $("chartSwatchPlaceholder").hidden = showMedia || showGlb;
  }

  function withCacheBuster(url, token) {
    if (!url) return "";
    const sep = url.includes("?") ? "&" : "?";
    return `${url}${sep}t=${encodeURIComponent(String(token))}`;
  }

  function displayChartSwatchResult(result) {
    st.lastSwatchResult = result;
    const ts = Date.now();
    if (result.front_url) $("chartFrontImg").src = withCacheBuster(result.front_url, ts);
    else $("chartFrontImg").removeAttribute("src");
    if (result.angled_url) $("chartAngledImg").src = withCacheBuster(result.angled_url, ts);
    else $("chartAngledImg").removeAttribute("src");
    if (result.back_url) $("chartBackImg").src = withCacheBuster(result.back_url, ts);
    else $("chartBackImg").removeAttribute("src");
    if (result.top_url) $("chartTopImg").src = withCacheBuster(result.top_url, ts);
    else $("chartTopImg").removeAttribute("src");
    const mv = $("chartModelViewer");
    const isCirc = Boolean(result && result.knitting_mode === "circular");
    mv.setAttribute("shadow-intensity", isCirc ? "0.75" : "0");
    if (result.glb_url) {
      mv.cameraOrbit = "0deg 90deg auto";
      mv.fieldOfView = "22deg";
      mv.setAttribute("src", withCacheBuster(result.glb_url, ts));
      if (typeof mv.jumpCameraToGoal === "function") mv.jumpCameraToGoal();
    } else {
      mv.removeAttribute("src");
    }
    updateChartViewerLabels(result);
    setChartPreviewView(st.activeView);

    const m = result.metrics || {};
    const cacheTag = result.reused_physics_cache ? "⚡ CACHE HIT" : "🧮 NEW RELAX";
    const drawIn =
      typeof m.core_draw_in_ratio === "number" ? `${(m.core_draw_in_ratio * 100).toFixed(1)}%` : "—";
    const minDist =
      typeof m.final_min_dist_r === "number" ? `${m.final_min_dist_r.toFixed(2)}r` : "—";
    const yarnLenTag =
      typeof result.estimated_yarn_length_m === "number" && result.estimated_yarn_length_m > 0
        ? `<span>消費糸長: 約 ${result.estimated_yarn_length_m.toFixed(2)}m</span>`
        : "";

    const tel = $("chartTelemetry");
    tel.hidden = false;
    tel.innerHTML = `
      <span>${cacheTag}</span>
      ${yarnLenTag}
      <span>合計: ${result.total_seconds.toFixed(2)}s</span>
      <span>物理緩和: ${result.relax_seconds.toFixed(2)}s</span>
      <span>Blender (${result.cycles_backend || "CYCLES"}): ${result.render_seconds.toFixed(2)}s</span>
      <span>横縮み: ${drawIn}</span>
      <span>最小クリアランス: ${minDist}</span>
    `;
  }

  function getSelectedChartYarnRecord() {
    const yarns = getYarns() || [];
    const selectedVal = $("chartYarnSelect").value;
    return yarns.find((y) => `${y.source}:${y.id}` === selectedVal) || yarns[0] || null;
  }

  function computeCurrentChartRenderSig() {
    const yarnRec = getSelectedChartYarnRecord();
    return JSON.stringify({
      grid: st.grid,
      knittingMode: st.knittingMode,
      bottomEdge: st.bottomEdge,
      topEdge: st.topEdge,
      yarnId: yarnRec ? `${yarnRec.source}:${yarnRec.id}` : "",
      yarnCfg: yarnRec ? yarnRec.config : null,
      quality: $("chartQualitySelect").value,
    });
  }

  function setChartActionButtonsDisabled(disabled) {
    $("btnChartRenderSwatch").disabled = disabled;
    $("btnChartExportPdf").disabled = disabled;
    $("btnChartViewerExportPdf").disabled = disabled;
  }

  async function downloadRecipePdfNow() {
    const yarnRec = getSelectedChartYarnRecord();
    if (!yarnRec) {
      showAlert("PDF出力に使用する毛糸が見つかりません。");
      return;
    }
    const q = QUALITY_PRESETS[$("chartQualitySelect").value] || QUALITY_PRESETS.standard;
    const patchName = $("chartPatchName").value.trim() || st.selectedRecord?.name || st.selectedRecord?.id || "keito_recipe";

    setChartActionButtonsDisabled(true);
    $("chartProgressLabel").textContent = "レシピPDF（多視点3D画像＋ベクターJIS編み図）を生成中...";
    showAlert(null);

    try {
      const resp = await fetch("/api/export/recipe-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          patch_grid: st.grid,
          patch_name: patchName,
          knitting_mode: st.knittingMode,
          bottom_edge: st.bottomEdge,
          top_edge: st.topEdge,
          crown_gather: st.topEdge === "crown_gather",
          yarn: yarnRec.config,
          samples: q.samples,
          width: q.width,
          iterations: q.iterations,
          blank_k: Boolean(st.blankK),
        }),
      });
      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
          const body = await resp.json();
          if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        } catch {
          // ignore
        }
        throw new Error(detail);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const safeStem = patchName.replace(/[\\/:*?"<>|]/g, "_").trim() || "keito_recipe";
      a.download = `${safeStem}_recipe.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      $("chartProgressLabel").textContent = `レシピPDF（${safeStem}_recipe.pdf）をダウンロードしました`;
      showToast(`レシピPDF「${safeStem}_recipe.pdf」を出力しました`);
    } catch (err) {
      showAlert(`PDF出力エラー: ${err.message}`);
      showToast("レシピPDFの出力に失敗しました", true);
      $("chartProgressLabel").textContent = `PDF出力エラー: ${err.message}`;
    } finally {
      setChartActionButtonsDisabled(false);
    }
  }

  async function handleExportRecipePdf() {
    const yarnRec = getSelectedChartYarnRecord();
    if (!yarnRec) {
      showAlert("PDF出力に使用する毛糸が見つかりません。");
      return;
    }
    const currentSig = computeCurrentChartRenderSig();
    if (st.lastSwatchResult && st.lastRenderedSig === currentSig) {
      await downloadRecipePdfNow();
      return;
    }
    // Auto-run multi-view 3D preview first with live SSE progress, then auto-download PDF!
    st.pendingPdfExport = true;
    showToast("最新の多視点3D画像を生成してからレシピPDFを出力します...");
    await handleRenderChartSwatch();
  }

  async function handleRenderChartSwatch() {
    const yarnRec = getSelectedChartYarnRecord();
    if (!yarnRec) {
      st.pendingPdfExport = false;
      showAlert("プレビューに使用する毛糸が見つかりません。");
      return;
    }

    const q = QUALITY_PRESETS[$("chartQualitySelect").value] || QUALITY_PRESETS.standard;
    const renderSig = computeCurrentChartRenderSig();
    if (st.activeEventSource) {
      st.activeEventSource.close();
      st.activeEventSource = null;
    }

    setChartActionButtonsDisabled(true);
    $("chartProgressWrap").hidden = false;
    $("chartProgressBar").style.width = "2%";
    $("chartProgressPct").textContent = "2%";
    $("chartProgressLabel").textContent = st.pendingPdfExport
      ? "PDF用の多視点3D画像を生成中..."
      : "編集中の編み図を検証・送信中...";
    $("chartLogStatusPill").textContent = "実行中";
    $("chartLogStatusPill").className = "pill pill-accent";
    showAlert(null);

    try {
      const started = await apiJson("/api/preview/swatch", {
        method: "POST",
        body: JSON.stringify({
          patch_grid: st.grid,
          patch_name: $("chartPatchName").value.trim() || st.selectedRecord?.id || "draft",
          knitting_mode: st.knittingMode,
          bottom_edge: st.bottomEdge,
          top_edge: st.topEdge,
          crown_gather: st.topEdge === "crown_gather",
          yarn: yarnRec.config,
          samples: q.samples,
          width: q.width,
          iterations: q.iterations,
          render_angled: true,
          render_back: true,
          render_top: true,
          export_glb: true,
        }),
      });

      const es = new EventSource(`/api/jobs/${encodeURIComponent(started.job_id)}/events`);
      st.activeEventSource = es;

      es.addEventListener("log", (ev) => {
        const logEv = JSON.parse(ev.data);
        appendChartLog(logEv);
        if (typeof logEv.progress === "number") {
          const pct = Math.max(2, Math.min(100, Math.round(logEv.progress * 100)));
          $("chartProgressBar").style.width = `${pct}%`;
          $("chartProgressPct").textContent = `${pct}%`;
        }
        $("chartProgressLabel").textContent = `[${String(logEv.stage).toUpperCase()}] ${logEv.message}`;
      });

      es.addEventListener("done", (ev) => {
        const snap = JSON.parse(ev.data);
        es.close();
        st.activeEventSource = null;
        $("chartProgressBar").style.width = "100%";
        $("chartProgressPct").textContent = "100%";
        $("chartProgressLabel").textContent = "3Dプレビュー生成完了";
        $("chartLogStatusPill").textContent = "完了";
        $("chartLogStatusPill").className = "pill pill-hit";
        if (snap.result) {
          st.lastRenderedSig = renderSig;
          displayChartSwatchResult(snap.result);
        }
        const shouldExportPdf = st.pendingPdfExport;
        st.pendingPdfExport = false;
        if (shouldExportPdf) {
          downloadRecipePdfNow();
        } else {
          setChartActionButtonsDisabled(false);
        }
      });

      es.addEventListener("error", (ev) => {
        let msg = "3Dプレビュー生成中にエラーが発生しました";
        if (ev.data) {
          try {
            const snap = JSON.parse(ev.data);
            msg = snap.error || msg;
          } catch {
            // ignore
          }
        }
        es.close();
        st.activeEventSource = null;
        st.pendingPdfExport = false;
        setChartActionButtonsDisabled(false);
        $("chartProgressLabel").textContent = `エラー: ${msg}`;
        $("chartLogStatusPill").textContent = "エラー";
        $("chartLogStatusPill").className = "pill pill-miss";
        $("chartLogDetails").open = true;
        appendChartLog({ stage: "job", level: "ERROR", message: msg });
      });
    } catch (err) {
      st.pendingPdfExport = false;
      setChartActionButtonsDisabled(false);
      $("chartProgressWrap").hidden = true;
      $("chartLogStatusPill").textContent = "エラー";
      $("chartLogDetails").open = true;
      showAlert(err.message);
      appendChartLog({ stage: "job", level: "ERROR", message: err.message });
    }
  }

  // -------------------------------------------------------------------------
  // Event Wiring
  // -------------------------------------------------------------------------
  function buildCustomCableRaw() {
    const dir = $("customCableDir").value;
    const left = $("customCableLeft").value.trim();
    const center = $("customCableCenter").value.trim();
    const right = $("customCableRight").value.trim();
    if (!left || !right) return "";
    return center ? `${dir}(${left}/${center}/${right})` : `${dir}(${left}/${right})`;
  }

  function bindEvents() {
    window.addEventListener("pointerup", () => {
      st.isPainting = false;
      st.isSelectingRows = false;
      st.isSelectingCols = false;
    });

    // Layout mode toggle (Full-width 2-tier <-> Split view)
    $("btnChartLayoutToggle").addEventListener("click", () => {
      st.layoutMode = st.layoutMode === "stacked" ? "split" : "stacked";
      const isSplit = st.layoutMode === "split";
      $("chartStudioGrid").classList.toggle("is-split", isSplit);
      $("btnChartLayoutToggle").textContent = isSplit ? "⇅ 上下フル幅" : "⇄ 左右分割";
    });

    // Side palette collapse/expand toggle
    $("btnToggleSidePalette").addEventListener("click", () => {
      st.paletteCollapsed = !st.paletteCollapsed;
      $("chartWorkspaceBody").classList.toggle("is-palette-collapsed", st.paletteCollapsed);
      $("btnToggleSidePalette").textContent = st.paletteCollapsed ? "▶" : "◀ 隠す";
    });

    $("chartPatchSelect").addEventListener("change", () => {
      const val = $("chartPatchSelect").value;
      if (!val) {
        resetToNewChart();
        return;
      }
      const [source, id] = val.split(":");
      if (id) loadPatchById(id, source).catch((e) => showAlert(e.message));
    });

    $("btnChartNew").addEventListener("click", () => resetToNewChart());
    $("btnChartSave").addEventListener("click", handleSavePatch);
    $("btnChartDuplicate").addEventListener("click", handleDuplicatePatch);
    $("btnChartDelete").addEventListener("click", handleDeletePatch);
    $("btnChartCsvModal").addEventListener("click", openCsvModal);
    $("btnChartExportPdf").addEventListener("click", handleExportRecipePdf);

    // Custom cable builder (Japanese-first fields + live SVG icon preview)
    const updateCustomCablePreview = () => {
      const raw = buildCustomCableRaw();
      const parsed = raw ? parseCableToken(raw) : null;
      const hint = $("customCableWidthHint");
      const btn = $("btnSelectCustomCable");
      const iconEl = $("customCablePreviewIcon");
      if (parsed) {
        hint.textContent = `幅 ${parsed.width}目`;
        hint.style.color = "var(--success)";
        iconEl.innerHTML = renderCableSvg(parsed.raw, { mini: true });
        btn.disabled = false;
      } else {
        hint.textContent = "記号: k / p";
        hint.style.color = "var(--text-muted)";
        iconEl.innerHTML = "";
        btn.disabled = true;
      }
    };
    ["customCableDir", "customCableLeft", "customCableCenter", "customCableRight"].forEach((id) => {
      $(id).addEventListener("change", updateCustomCablePreview);
      $(id).addEventListener("input", updateCustomCablePreview);
    });
    $("btnSelectCustomCable").addEventListener("click", () => {
      const parsed = parseCableToken(buildCustomCableRaw());
      if (parsed) {
        setActiveTool(parsed.raw);
        showToast(`${getStandardSymbolName(parsed.raw)}（幅${parsed.width}目）を選択しました`);
      }
    });
    updateCustomCablePreview();

    // Grid sizing, steppers, fill, blank-k toggle & zoom controls
    $("btnColsDec").addEventListener("click", () => handleStepSize(-1, 0));
    $("btnColsInc").addEventListener("click", () => handleStepSize(1, 0));
    $("btnRowsDec").addEventListener("click", () => handleStepSize(0, -1));
    $("btnRowsInc").addEventListener("click", () => handleStepSize(0, 1));
    $("btnChartResize").addEventListener("click", handleResizeGrid);
    $("btnChartFillK").addEventListener("click", () => handleFillAll("k"));
    $("btnChartFillP").addEventListener("click", () => handleFillAll("p"));
    $("chartBlankK").addEventListener("change", () => {
      st.blankK = Boolean($("chartBlankK").checked);
      renderGrid();
    });

    $("chartZoomSlider").addEventListener("input", () => {
      setZoomPx(parseInt($("chartZoomSlider").value, 10) || DEFAULT_CELL_PX);
    });
    $("btnZoomOut").addEventListener("click", () => setZoomPx(st.cellPx - 3));
    $("btnZoomIn").addEventListener("click", () => setZoomPx(st.cellPx + 3));
    $("btnZoomFit").addEventListener("click", fitGridToViewport);
    $("btnZoomReset").addEventListener("click", () => {
      setZoomPx(DEFAULT_CELL_PX);
      showToast("標準表示サイズ（30px）に戻しました");
    });

    // Shaping mode, cast-on/bind-off/crown-gather edge finishing, and auto no-stitch controls
    $("btnModeFlat").addEventListener("click", () => {
      st.knittingMode = "flat";
      if (st.topEdge === "crown_gather") {
        st.topEdge = st.lastFlatTopEdge || "open";
      }
      updateShapingModeUI();
      showToast("平編み（往復）モードに切り替えました");
    });
    $("btnModeCircular").addEventListener("click", () => {
      st.knittingMode = "circular";
      updateShapingModeUI();
      showToast("輪編み（円筒・筒状）モードに切り替えました");
    });
    $("btnBottomOpen").addEventListener("click", () => {
      st.bottomEdge = "open";
      updateShapingModeUI();
      showToast("下端（編み始め）を「切りっぱなし」にしました");
    });
    $("btnBottomCastOn").addEventListener("click", () => {
      st.bottomEdge = "cast_on";
      updateShapingModeUI();
      showToast("下端（編み始め）を「作り目」にしました");
    });
    $("btnTopOpen").addEventListener("click", () => {
      st.topEdge = "open";
      st.lastFlatTopEdge = "open";
      updateShapingModeUI();
      showToast("上端（編み終わり）を「切りっぱなし」にしました");
    });
    $("btnTopBindOff").addEventListener("click", () => {
      st.topEdge = "bind_off";
      st.lastFlatTopEdge = "bind_off";
      updateShapingModeUI();
      showToast("上端（編み終わり）を「伏せ目」にしました");
    });
    $("btnTopCrownGather").addEventListener("click", () => {
      const autoCastOn = st.bottomEdge === "open";
      st.knittingMode = "circular";
      st.topEdge = "crown_gather";
      if (autoCastOn) {
        st.bottomEdge = "cast_on";
      }
      updateShapingModeUI();
      showToast(
        autoCastOn
          ? "上端を「🧢 帽子絞り」に設定しました（輪編み＋下端「作り目」へ自動連動）"
          : "上端を「🧢 帽子絞り」に設定しました（輪編みモード）"
      );
    });
    $("chartAutoNoStitch").addEventListener("change", () => {
      st.autoNoStitch = Boolean($("chartAutoNoStitch").checked);
    });
    $("btnAutoAlignNoStitch").addEventListener("click", () => {
      pushHistorySnapshot();
      st.grid = autoAlignNoStitchGrid(st.grid, {
        startRow: 1,
        maxCols: MAX_COLS,
        realignExisting: true,
      });
      renderGrid();
      showToast("段間の生きた目数に合わせて「目なし (.)」を自動整列しました");
    });

    // Undo / Redo
    $("btnChartUndo").addEventListener("click", handleUndo);
    $("btnChartRedo").addEventListener("click", handleRedo);

    // Row operations
    $("btnRowCopy").addEventListener("click", handleRowCopy);
    $("btnRowPaste").addEventListener("click", handleRowPaste);
    $("btnRowRepeat").addEventListener("click", handleRowRepeatAbove);
    $("btnRowInsertAbove").addEventListener("click", () => handleRowInsert("above"));
    $("btnRowInsertBelow").addEventListener("click", () => handleRowInsert("below"));
    $("btnRowDelete").addEventListener("click", handleRowDelete);

    // Column operations
    $("btnColCopy").addEventListener("click", handleColCopy);
    $("btnColPasteLeft").addEventListener("click", handleColPasteLeft);
    $("btnColRepeatLeft").addEventListener("click", handleColRepeatLeft);
    $("btnColInsertLeft").addEventListener("click", () => handleColInsert("left"));
    $("btnColInsertRight").addEventListener("click", () => handleColInsert("right"));
    $("btnColDelete").addEventListener("click", handleColDelete);

    // CSV modal
    $("btnCloseCsv").addEventListener("click", () => $("csvModal").close());
    $("btnApplyCsv").addEventListener("click", handleApplyCsvModal);
    $("btnCopyCsv").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText($("csvTextarea").value);
        showToast("CSVをクリップボードにコピーしました");
      } catch {
        showToast("コピーに失敗しました", true);
      }
    });
    $("btnDownloadCsv").addEventListener("click", () => {
      const blob = new Blob([$("csvTextarea").value], { type: "text/csv;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${st.selectedRecord?.id || "keito_patch"}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });

    // 3D Swatch preview controls, PDF export & lightbox zoom inside Chart tab
    $("btnChartRenderSwatch").addEventListener("click", () => {
      st.pendingPdfExport = false;
      handleRenderChartSwatch();
    });
    $("btnChartViewerExportPdf").addEventListener("click", handleExportRecipePdf);
    document.querySelectorAll("#chartViewerTabs .vtab").forEach((btn) => {
      btn.addEventListener("click", () => setChartPreviewView(btn.dataset.view));
    });
    $("chartFrontImg").addEventListener("click", () => {
      if (openLightbox && $("chartFrontImg").src) {
        openLightbox($("chartFrontImg").src, `編み図 3Dプレビュー — ${$("chartFrontCap").textContent}`);
      }
    });
    $("chartAngledImg").addEventListener("click", () => {
      if (openLightbox && $("chartAngledImg").src) {
        openLightbox($("chartAngledImg").src, `編み図 3Dプレビュー — ${$("chartAngledCap").textContent}`);
      }
    });
    $("chartBackImg").addEventListener("click", () => {
      if (openLightbox && $("chartBackImg").src) {
        openLightbox($("chartBackImg").src, `編み図 3Dプレビュー — ${$("chartBackCap").textContent}`);
      }
    });
    $("chartTopImg").addEventListener("click", () => {
      if (openLightbox && $("chartTopImg").src) {
        openLightbox($("chartTopImg").src, `編み図 3Dプレビュー — ${$("chartTopCap").textContent}`);
      }
    });
    $("btnChartClearLogs").addEventListener("click", () => {
      $("chartLogConsole").innerHTML = "";
    });

    // Keyboard shortcuts (active only when Chart tab is visible & not typing in an input)
    document.addEventListener("keydown", (ev) => {
      if (!$("panelChart").classList.contains("is-active")) return;
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (!(ev.ctrlKey || ev.metaKey)) return;

      const key = ev.key.toLowerCase();
      if (key === "z" && !ev.shiftKey) {
        ev.preventDefault();
        handleUndo();
      } else if (key === "y" || (key === "z" && ev.shiftKey)) {
        ev.preventDefault();
        handleRedo();
      } else if (key === "c") {
        ev.preventDefault();
        if (st.lastSelectionKind === "col") {
          handleColCopy();
        } else {
          handleRowCopy();
        }
      } else if (key === "v") {
        ev.preventDefault();
        if (st.lastSelectionKind === "col" && st.copiedCols.length > 0) {
          handleColPasteLeft();
        } else {
          handleRowPaste();
        }
      }
    });
  }

  return {
    async init() {
      renderPalettes();
      bindEvents();
      refreshYarnDropdown();
      await refreshPatchLibrary();
    },
    refreshYarns: refreshYarnDropdown,
    refreshPatches: refreshPatchLibrary,
  };
}
