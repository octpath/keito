/**
 * Japanese JIS L 0201 knitting symbol registry, specifications, cable parser, and
 * no-stitch (`.`) auto-alignment engine.
 * 1:1 TypeScript port of `src/keito/models/patch.py` & `src/keito/web/static/chart_editor.js`.
 */

export type BasicStitch =
  | "k"
  | "p"
  | "kt"
  | "pt"
  | "sl"
  | "fl"
  | "mb"
  | "."
  | "k2tog"
  | "skp"
  | "cdd"
  | "k3tog"
  | "sk2p"
  | "p2tog"
  | "ssp"
  | "p3tog_c"
  | "p3tog"
  | "sssp"
  | "yo"
  | "m1r"
  | "m1l"
  | "m1rp"
  | "m1lp"
  | "m1_loop"
  | "inc_r"
  | "inc_l"
  | "pinc_r"
  | "pinc_l"
  | "inc3";

export type CableDirection = "CL" | "CR";
export type CableLayer = "front" | "middle" | "back";

export interface StitchSpec {
  readonly consume: number;
  readonly produce: number;
  readonly span: number;
  readonly rsSign: -1 | 0 | 1;
}

export const STITCH_SPECS: Record<BasicStitch, StitchSpec> = {
  k: { consume: 1, produce: 1, span: 1, rsSign: 1 },
  p: { consume: 1, produce: 1, span: 1, rsSign: -1 },
  kt: { consume: 1, produce: 1, span: 1, rsSign: 1 },
  pt: { consume: 1, produce: 1, span: 1, rsSign: -1 },
  sl: { consume: 1, produce: 1, span: 1, rsSign: 0 },
  fl: { consume: 1, produce: 1, span: 1, rsSign: 0 },
  mb: { consume: 1, produce: 1, span: 1, rsSign: 1 },
  ".": { consume: 0, produce: 0, span: 1, rsSign: 0 },
  // Knit decreases
  k2tog: { consume: 2, produce: 1, span: 1, rsSign: 1 },
  skp: { consume: 2, produce: 1, span: 1, rsSign: 1 },
  cdd: { consume: 3, produce: 1, span: 1, rsSign: 1 },
  k3tog: { consume: 3, produce: 1, span: 1, rsSign: 1 },
  sk2p: { consume: 3, produce: 1, span: 1, rsSign: 1 },
  // Purl decreases
  p2tog: { consume: 2, produce: 1, span: 1, rsSign: -1 },
  ssp: { consume: 2, produce: 1, span: 1, rsSign: -1 },
  p3tog_c: { consume: 3, produce: 1, span: 1, rsSign: -1 },
  p3tog: { consume: 3, produce: 1, span: 1, rsSign: -1 },
  sssp: { consume: 3, produce: 1, span: 1, rsSign: -1 },
  // 0 -> 1 increases & yarn-over
  yo: { consume: 0, produce: 1, span: 1, rsSign: 1 },
  m1r: { consume: 0, produce: 1, span: 1, rsSign: 1 },
  m1l: { consume: 0, produce: 1, span: 1, rsSign: 1 },
  m1rp: { consume: 0, produce: 1, span: 1, rsSign: -1 },
  m1lp: { consume: 0, produce: 1, span: 1, rsSign: -1 },
  m1_loop: { consume: 0, produce: 1, span: 1, rsSign: 1 },
  // 1 -> 2 / 1 -> 3 multi-column increases
  inc_r: { consume: 1, produce: 2, span: 2, rsSign: 1 },
  inc_l: { consume: 1, produce: 2, span: 2, rsSign: 1 },
  pinc_r: { consume: 1, produce: 2, span: 2, rsSign: -1 },
  pinc_l: { consume: 1, produce: 2, span: 2, rsSign: -1 },
  inc3: { consume: 1, produce: 3, span: 3, rsSign: 1 },
};

export const STITCH_ALIASES: Record<string, BasicStitch> = {
  ssk: "skp",
};

export const DECREASE_STITCHES = new Set<BasicStitch>([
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
]);

export const ZERO_TO_ONE_INCREASES = new Set<BasicStitch>([
  "yo",
  "m1r",
  "m1l",
  "m1rp",
  "m1lp",
  "m1_loop",
]);

export const MULTI_SPAN_INCREASES = new Set<BasicStitch>([
  "inc_r",
  "inc_l",
  "pinc_r",
  "pinc_l",
  "inc3",
]);

export const MULTI_INC_WIDTHS: Record<string, number> = {
  inc_r: 2,
  inc_l: 2,
  pinc_r: 2,
  pinc_l: 2,
  inc3: 3,
};

export const CABLE_ALLOWED_STITCHES = new Set<BasicStitch>(["k", "p", "kt", "pt", "sl", "fl"]);

// [rightCount (+1 col index, smaller JP stitch num), leftCount (-1 col index, larger JP num)]
export const DECREASE_ABSORB_SPECS: Record<string, readonly [number, number]> = {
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

export interface SymbolPaletteItem {
  readonly token: string;
  readonly label: string;
  readonly fullName: string;
  readonly tooltip: string;
}

export interface SymbolCategory {
  readonly id: string;
  readonly title: string;
  readonly kind: "basic" | "cable" | "mixed";
  readonly columns: number;
  readonly defaultOpen: boolean;
  readonly items: readonly SymbolPaletteItem[];
}

export const SYMBOL_CATEGORIES: readonly SymbolCategory[] = [
  {
    id: "basic",
    title: "基本目",
    kind: "basic",
    columns: 2,
    defaultOpen: true,
    items: [
      { token: "k", label: "表目", fullName: "表目", tooltip: "表目 [k]" },
      { token: "p", label: "裏目", fullName: "裏目", tooltip: "裏目 [p]" },
      { token: "kt", label: "ねじり目", fullName: "ねじり目", tooltip: "ねじり目 [kt]" },
      { token: "pt", label: "裏ねじり目", fullName: "裏ねじり目", tooltip: "裏ねじり目 [pt]" },
      { token: "sl", label: "すべり目", fullName: "すべり目", tooltip: "すべり目（裏渡り）[sl]" },
      { token: "fl", label: "浮き目", fullName: "浮き目", tooltip: "浮き目（表渡り）[fl]" },
      { token: "mb", label: "玉編み", fullName: "玉編み", tooltip: "玉編み（ボッブル）[mb]" },
    ],
  },
  {
    id: "cables",
    title: "交差編み",
    kind: "cable",
    columns: 1,
    defaultOpen: true,
    items: [
      { token: "CL(k/k)", label: "左上1目交差", fullName: "左上1目交差", tooltip: "左上1目交差 [CL(k/k)]" },
      { token: "CR(k/k)", label: "右上1目交差", fullName: "右上1目交差", tooltip: "右上1目交差 [CR(k/k)]" },
      { token: "CL(kk/kk)", label: "左上2目交差", fullName: "左上2目交差", tooltip: "左上2目交差 [CL(kk/kk)]" },
      { token: "CR(kk/kk)", label: "右上2目交差", fullName: "右上2目交差", tooltip: "右上2目交差 [CR(kk/kk)]" },
      { token: "CL(kkk/kkk)", label: "左上3目交差", fullName: "左上3目交差", tooltip: "左上3目交差 [CL(kkk/kkk)]" },
      { token: "CR(kkk/kkk)", label: "右上3目交差", fullName: "右上3目交差", tooltip: "右上3目交差 [CR(kkk/kkk)]" },
      { token: "CL(kk/p)", label: "左上2目×裏1目", fullName: "左上2目×裏1目交差", tooltip: "左上2目×裏1目交差 [CL(kk/p)]" },
      { token: "CR(p/kk)", label: "右上裏1目×2目", fullName: "右上裏1目×2目交差", tooltip: "右上裏1目×2目交差 [CR(p/kk)]" },
      { token: "CR(kk/p)", label: "右上2目×裏1目", fullName: "右上2目×裏1目交差", tooltip: "右上2目×裏1目交差 [CR(kk/p)]" },
      { token: "CL(p/kk)", label: "左上裏1目×2目", fullName: "左上裏1目×2目交差", tooltip: "左上裏1目×2目交差 [CL(p/kk)]" },
    ],
  },
  {
    id: "decreases",
    title: "減らし目（表・裏）",
    kind: "basic",
    columns: 2,
    defaultOpen: false,
    items: [
      { token: "k2tog", label: "左上2目一度", fullName: "左上2目一度", tooltip: "左上2目一度 [k2tog]" },
      { token: "skp", label: "右上2目一度", fullName: "右上2目一度", tooltip: "右上2目一度 [skp]" },
      { token: "cdd", label: "中上3目一度", fullName: "中上3目一度", tooltip: "中上3目一度 [cdd]" },
      { token: "k3tog", label: "左上3目一度", fullName: "左上3目一度", tooltip: "左上3目一度 [k3tog]" },
      { token: "sk2p", label: "右上3目一度", fullName: "右上3目一度", tooltip: "右上3目一度 [sk2p]" },
      { token: "p2tog", label: "裏左上2目一度", fullName: "裏目の左上2目一度", tooltip: "裏目の左上2目一度 [p2tog]" },
      { token: "ssp", label: "裏右上2目一度", fullName: "裏目の右上2目一度", tooltip: "裏目の右上2目一度 [ssp]" },
      { token: "p3tog_c", label: "裏中上3目一度", fullName: "裏目の中上3目一度", tooltip: "裏目の中上3目一度 [p3tog_c]" },
      { token: "p3tog", label: "裏左上3目一度", fullName: "裏目の左上3目一度", tooltip: "裏目の左上3目一度 [p3tog]" },
      { token: "sssp", label: "裏右上3目一度", fullName: "裏目の右上3目一度", tooltip: "裏目の右上3目一度 [sssp]" },
    ],
  },
  {
    id: "increases",
    title: "増し目・かけ目",
    kind: "mixed",
    columns: 2,
    defaultOpen: false,
    items: [
      { token: "yo", label: "かけ目", fullName: "かけ目", tooltip: "かけ目 [yo]" },
      { token: "m1r", label: "右ねじり増し目", fullName: "右ねじり増し目", tooltip: "右ねじり増し目 [m1r]" },
      { token: "m1l", label: "左ねじり増し目", fullName: "左ねじり増し目", tooltip: "左ねじり増し目 [m1l]" },
      { token: "m1rp", label: "裏右ねじり増", fullName: "裏目の右ねじり増し目", tooltip: "裏目の右ねじり増し目 [m1rp]" },
      { token: "m1lp", label: "裏左ねじり増", fullName: "裏目の左ねじり増し目", tooltip: "裏目の左ねじり増し目 [m1lp]" },
      { token: "m1_loop", label: "巻き増し目", fullName: "巻き増し目", tooltip: "巻き増し目 [m1_loop]" },
      { token: "inc_r", label: "右増し目 (2幅)", fullName: "右増し目", tooltip: "右増し目 [inc_r, _]" },
      { token: "inc_l", label: "左増し目 (2幅)", fullName: "左増し目", tooltip: "左増し目 [inc_l, _]" },
      { token: "pinc_r", label: "裏右増し目(2幅)", fullName: "裏目の右増し目", tooltip: "裏目の右増し目 [pinc_r, _]" },
      { token: "pinc_l", label: "裏左増し目(2幅)", fullName: "裏目の左増し目", tooltip: "裏目の左増し目 [pinc_l, _]" },
      { token: "inc3", label: "1目→3目編出", fullName: "1目から3目編み出し", tooltip: "1目から3目編み出し [inc3, _, _]" },
    ],
  },
  {
    id: "helper",
    title: "補助（目なし）",
    kind: "basic",
    columns: 2,
    defaultOpen: true,
    items: [{ token: ".", label: "目なし", fullName: "目なし（領域マスク）", tooltip: "目なし [.]" }],
  },
];

const SYMBOL_LOOKUP = new Map<string, SymbolPaletteItem>();
for (const cat of SYMBOL_CATEGORIES) {
  for (const item of cat.items) {
    SYMBOL_LOOKUP.set(item.token, item);
  }
}

const CABLE_TOKENS_ORDER: readonly BasicStitch[] = ["kt", "pt", "sl", "fl", "k", "p"];

export interface ParsedCableToken {
  readonly dir: CableDirection;
  readonly bundles: readonly (readonly BasicStitch[])[];
  readonly width: number;
  readonly raw: string;
}

export function parseCableToken(token: string): ParsedCableToken | null {
  const m = /^(CL|CR)\((.+)\)$/.exec(String(token || "").trim());
  if (!m) return null;
  const dir = m[1] as CableDirection;
  const rawBundles = m[2].split("/");
  if (rawBundles.length !== 2 && rawBundles.length !== 3) return null;

  const bundles: BasicStitch[][] = [];
  for (const rb of rawBundles) {
    const cleaned = rb.trim();
    if (!cleaned) return null;
    const stitches: BasicStitch[] = [];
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

export function getStitchSpec(stitch: BasicStitch): StitchSpec {
  return STITCH_SPECS[stitch];
}

export function getStandardSymbolName(token: string): string {
  const found = SYMBOL_LOOKUP.get(token);
  if (found) return found.fullName;
  const cable = parseCableToken(token);
  if (cable) {
    const dirName = cable.dir === "CL" ? "左上" : "右上";
    const parts = cable.bundles
      .map((b) => {
        if (b.every((s) => s === "k")) return `表${b.length}目`;
        if (b.every((s) => s === "p")) return `裏${b.length}目`;
        return `${b.length}目`;
      })
      .join("×");
    return `${dirName}交差（${parts}）`;
  }
  return token;
}

export interface RowSpan {
  readonly start: number;
  readonly end: number;
  readonly width: number;
  readonly token: string;
  readonly cable: ParsedCableToken | null;
  readonly multiInc: string | null;
  readonly isMultiSpan: boolean;
}

export function getRowSpans(row: readonly string[]): RowSpan[] {
  const spans: RowSpan[] = [];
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

export interface RowStitchCount {
  readonly consume: number;
  readonly produce: number;
  readonly prevProd: number | null;
  readonly mismatch: boolean;
}

export function computeRowStitchCounts(
  grid: readonly (readonly string[])[],
): { counts: RowStitchCount[]; hasMismatch: boolean } {
  const counts: RowStitchCount[] = [];
  let hasMismatch = false;
  for (let r = 0; r < grid.length; r++) {
    const spans = getRowSpans(grid[r]);
    let consume = 0;
    let produce = 0;
    for (const sp of spans) {
      if (sp.cable) {
        consume += sp.width;
        produce += sp.width;
      } else {
        const key = (STITCH_ALIASES[sp.token] ?? sp.token) as BasicStitch;
        const spec = STITCH_SPECS[key] ?? { consume: 1, produce: 1 };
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

export function makeInheritedRow(refRow: readonly string[], fillSym = "k"): string[] {
  if (!refRow || refRow.length === 0) return [];
  return refRow.map((tok) => (String(tok).trim() === "." ? "." : fillSym));
}

function segmentBounds(col: number, numCols: number, wallCols: Set<number>): [number, number] {
  let lo = col;
  while (lo > 0 && !wallCols.has(lo - 1)) lo -= 1;
  let hi = col;
  while (hi + 1 < numCols && !wallCols.has(hi + 1)) hi += 1;
  return [lo, hi];
}

function isConvertibleCell(
  row: readonly string[],
  col: number,
  spanCells: Set<number>,
  options: { protectedCol?: number | null; allowAnyPlain?: boolean } = {},
): boolean {
  if (col === options.protectedCol || spanCells.has(col)) return false;
  const tok = row[col];
  if (options.allowAnyPlain) {
    if (tok === "." || tok === "_" || DECREASE_ABSORB_SPECS[tok]) return false;
    const key = (STITCH_ALIASES[tok] ?? tok) as BasicStitch;
    const spec = STITCH_SPECS[key];
    return Boolean(spec && spec.consume === 1 && spec.produce === 1 && spec.span === 1);
  }
  return tok === "k" || tok === "p";
}

export const MAX_CHART_COLS = 120;

export function autoAlignNoStitchGrid(
  grid: readonly (readonly string[])[],
  options: {
    preferredCol?: number | null;
    startRow?: number;
    maxCols?: number;
    realignExisting?: boolean;
    protectedCol?: number | null;
  } = {},
): string[][] {
  if (!grid || grid.length === 0 || !grid[0]?.length) return [];
  const preferredCol = options.preferredCol ?? null;
  const startRow = options.startRow ?? 1;
  const maxCols = options.maxCols ?? MAX_CHART_COLS;
  const realignExisting = options.realignExisting ?? false;
  let activeProtectedCol = options.protectedCol ?? null;

  const out = grid.map((r) => [...r]);
  const numRows = out.length;
  const anchorCols: number[] = preferredCol !== null ? [preferredCol] : [];
  let restoredFromPrev = new Set<number>();
  if (activeProtectedCol !== null) restoredFromPrev.add(activeProtectedCol);

  const rowCP = (row: readonly string[]) => {
    let cons = 0;
    let prod = 0;
    for (const sp of getRowSpans(row)) {
      if (sp.cable) {
        cons += sp.width;
        prod += sp.width;
      } else {
        const key = (STITCH_ALIASES[sp.token] ?? sp.token) as BasicStitch;
        const spec = STITCH_SPECS[key] ?? { consume: 1, produce: 1 };
        cons += spec.consume;
        prod += spec.produce;
      }
    }
    return { cons, prod };
  };

  const firstR = Math.max(1, startRow);
  for (let r = firstR; r < numRows; r++) {
    const row = out[r];
    const prevRow = out[r - 1];
    const numCols = row.length;
    const prevDots = new Set<number>();
    for (let c = 0; c < numCols; c++) {
      if (prevRow[c] === ".") prevDots.add(c);
    }

    const spanCells = new Set<number>();
    for (const sp of getRowSpans(row)) {
      if (sp.isMultiSpan) {
        for (let i = sp.start; i <= sp.end; i++) spanCells.add(i);
      }
    }

    const rowDecreases: number[] = [];
    for (let c = 0; c < numCols; c++) {
      if (DECREASE_ABSORB_SPECS[row[c]]) rowDecreases.push(c);
    }
    const prot = r === firstR ? activeProtectedCol : null;

    if (realignExisting) {
      for (let c = 0; c < numCols; c++) {
        if (row[c] === "." && !prevDots.has(c)) {
          row[c] = "k";
          restoredFromPrev.add(c);
        }
      }
    }

    const missingInherited: number[] = [];
    for (let c = 0; c < numCols; c++) {
      if (prevDots.has(c) && isConvertibleCell(row, c, spanCells, { protectedCol: prot })) {
        missingInherited.push(c);
      }
    }
    if (missingInherited.length > 0) {
      const ownedCurDots = new Set<number>();
      for (const cDec of rowDecreases) {
        const [rCnt, lCnt] = DECREASE_ABSORB_SPECS[row[cDec]];
        const [segLo, segHi] = segmentBounds(cDec, numCols, prevDots);
        let remR = rCnt;
        for (let cc = cDec + 1; cc <= segHi && remR > 0; cc++) {
          if (row[cc] === "." && !prevDots.has(cc) && !ownedCurDots.has(cc)) {
            ownedCurDots.add(cc);
            remR -= 1;
          }
        }
        let remL = lCnt;
        for (let cc = cDec - 1; cc >= segLo && remL > 0; cc--) {
          if (row[cc] === "." && !prevDots.has(cc) && !ownedCurDots.has(cc)) {
            ownedCurDots.add(cc);
            remL -= 1;
          }
        }
      }
      const staleDots: number[] = [];
      for (let c = 0; c < numCols; c++) {
        if (row[c] === "." && !prevDots.has(c) && !ownedCurDots.has(c)) staleDots.push(c);
      }
      if (staleDots.length > 0) {
        staleDots.sort((a, b) => {
          const ra = restoredFromPrev.has(a) ? 0 : 1;
          const rb = restoredFromPrev.has(b) ? 0 : 1;
          return ra - rb || a - b;
        });
        const swapCnt = Math.min(missingInherited.length, staleDots.length);
        for (let i = 0; i < swapCnt; i++) {
          row[staleDots[i]] = "k";
          row[missingInherited[i]] = ".";
          restoredFromPrev.add(staleDots[i]);
        }
      }
    }

    const prev = rowCP(prevRow);
    const cur = rowCP(row);
    let diff = cur.cons - prev.prod;
    let nextRestored = new Set<number>();

    if (diff > 0) {
      for (let c = 0; c < numCols && diff > 0; c++) {
        if (prevDots.has(c) && isConvertibleCell(row, c, spanCells, { protectedCol: prot })) {
          row[c] = ".";
          anchorCols.push(c);
          diff -= 1;
        }
      }

      if (diff > 0 && rowDecreases.length > 0) {
        const orderedDecs = [...rowDecreases].sort((a, b) => {
          const pa = r === firstR && preferredCol !== null && a === preferredCol ? 0 : 1;
          const pb = r === firstR && preferredCol !== null && b === preferredCol ? 0 : 1;
          return pa - pb || a - b;
        });
        const claimedExisting = new Set<number>();
        const satisfiedR = new Map<number, number>();
        const satisfiedL = new Map<number, number>();
        for (const cDec of orderedDecs) {
          const [rCnt, lCnt] = DECREASE_ABSORB_SPECS[row[cDec]];
          const [segLo, segHi] = segmentBounds(cDec, numCols, prevDots);
          let gotR = 0;
          for (let cc = cDec + 1; cc <= segHi && gotR < rCnt; cc++) {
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
          for (let cc = cDec - 1; cc >= segLo && gotL < lCnt; cc--) {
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

        const convertScan = (colsArr: number[], limit: number, allowAnyPlain = false) => {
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
          let needR = Math.max(0, rCnt - (satisfiedR.get(cDec) ?? 0));
          let needL = Math.max(0, lCnt - (satisfiedL.get(cDec) ?? 0));
          if (needR === 0 && needL === 0) continue;
          const [segLo, segHi] = segmentBounds(cDec, numCols, prevDots);
          const rightCols: number[] = [];
          for (let cc = cDec + 1; cc <= segHi; cc++) rightCols.push(cc);
          const leftCols: number[] = [];
          for (let cc = cDec - 1; cc >= segLo; cc--) leftCols.push(cc);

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

      if (diff > 0) {
        const pref = anchorCols.length > 0 ? anchorCols[anchorCols.length - 1] : numCols - 1;
        for (const allowAnyPlain of [false, true]) {
          if (diff <= 0) break;
          const cands: number[] = [];
          for (let c = 0; c < numCols; c++) {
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
      const dotCols: number[] = [];
      for (let c = 0; c < numCols; c++) {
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
        for (let rr = 0; rr < numRows; rr++) {
          out[rr].unshift(rr < r ? "." : "k");
        }
        for (let k = 0; k < anchorCols.length; k++) anchorCols[k] += 1;
        nextRestored = new Set([...nextRestored].map((c) => c + 1));
        restoredFromPrev = new Set([...restoredFromPrev].map((c) => c + 1));
        if (activeProtectedCol !== null) activeProtectedCol += 1;
        remaining -= 1;
      }
    }
    for (const c of nextRestored) restoredFromPrev.add(c);
  }
  return out;
}
