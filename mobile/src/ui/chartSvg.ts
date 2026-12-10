/**
 * Pure-vector Japanese JIS L 0201 knitting chart SVG engine (DOM-free string generator).
 * Ports `src/keito/web/static/chart_editor.js` SVG primitives (`<defs><symbol>` + `<use>`,
 * 2-way/3-way cable ribbons, multi-column increases, no-stitch hatch, 5-stitch/5-row guides,
 * right-to-left & bottom-to-top rulers), plus Knit-Along row highlight ruler, run-length row
 * reading guide, and offline-printable vector SVG recipe sheet.
 */

import {
  getStandardSymbolName,
  MULTI_INC_WIDTHS,
  parseCableToken,
  STITCH_SPECS,
  type KnittingMode,
  type ParsedCableToken,
  type YarnConfig,
  getNormalizedGauge,
  getYarnDiameterMm,
} from "../core/index.ts";

export const UNIT_W = 36;
export const UNIT_H = 30;
export const RULER_W = 34;
export const RULER_H = 24;

export interface ChartRect {
  readonly r0: number;
  readonly r1: number;
  readonly c0: number;
  readonly c1: number;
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

export interface ChartSvgRenderOptions {
  readonly blankK?: boolean;
  readonly activeRow0?: number | null; // 0-indexed from bottom (Row 1 = 0)
  readonly dimCompletedRows?: boolean;
  readonly selectionRect?: ChartRect | null;
  readonly mismatchRows?: ReadonlySet<number>;
  readonly rulerStep?: number;
}

export const SINGLE_SYMBOL_DEF_TOKENS: readonly string[] = [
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

const KNOWN_SINGLE_SET = new Set<string>(SINGLE_SYMBOL_DEF_TOKENS);

export function escapeXml(str: string): string {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function normalizeSingleTokenForSymbol(token: string): string {
  const t = token.trim();
  if (t === "ssk") return "skp";
  return t;
}

export function symDomId(token: string): string {
  const norm = normalizeSingleTokenForSymbol(token);
  return norm === "." ? "jis-sym-nostitch" : `jis-sym-${norm}`;
}

export function getRowSpans(row: readonly string[]): RowSpan[] {
  const spans: RowSpan[] = [];
  let c = 0;
  while (c < row.length) {
    const tok = row[c] ?? "k";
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

export function basicSymbolInnerSvg(rawToken: string, sw = 2.2): string {
  const token = normalizeSingleTokenForSymbol(rawToken);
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
      `fill="rgba(224,132,86,0.24)" stroke="currentColor" stroke-width="${(sw - 0.2).toFixed(2)}" stroke-linejoin="round"/>` +
      `<line x1="18" y1="5.5" x2="18" y2="24.5" stroke="currentColor" stroke-width="${(sw - 0.4).toFixed(2)}"/>` +
      `<circle cx="18" cy="15" r="2.2" fill="currentColor"/>`
    );
  }
  if (token === ".") {
    return (
      `<rect x="0.8" y="0.8" width="${UNIT_W - 1.6}" height="${UNIT_H - 1.6}" fill="#cdd3de"/>` +
      `<line x1="4" y1="26" x2="16" y2="4" stroke="#9aa4b5" stroke-width="1.2"/>` +
      `<line x1="14" y1="26" x2="26" y2="4" stroke="#9aa4b5" stroke-width="1.2"/>` +
      `<line x1="24" y1="26" x2="34" y2="8" stroke="#9aa4b5" stroke-width="1.2"/>`
    );
  }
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
  if (token === "skp" || token === "ssp") {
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
  return `<text x="18" y="19" text-anchor="middle" font-size="11" fill="currentColor">${escapeXml(token)}</text>`;
}

export function buildMasterSymbolDefsSvg(): string {
  const syms = SINGLE_SYMBOL_DEF_TOKENS.map(
    (tok) =>
      `<symbol id="${symDomId(tok)}" viewBox="0 0 ${UNIT_W} ${UNIT_H}">${basicSymbolInnerSvg(tok, 2.3)}</symbol>`,
  ).join("");
  return `<defs>${syms}</defs>`;
}

function renderMultiIncreaseInnerSvg(token: string, cw: number, ch: number): string {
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
    // inc3 / inc4 / inc5 fan
    const xC = totalW * 0.5;
    for (let i = 0; i < w; i++) {
      const xTop = (i + 0.5) * cw;
      body += `<line x1="${xC}" y1="${yB}" x2="${xTop}" y2="${yT}" stroke="currentColor" stroke-width="${sw}" stroke-linecap="round"/>`;
    }
  }
  return body;
}

function renderCableBandInnerSvg(
  bundle: readonly string[],
  srcStart: number,
  tgtStart: number,
  cw: number,
  ch: number,
  isFront: boolean,
): string {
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

  let svg = isFront
    ? `<polygon points="${points}" fill="${fillCol}" stroke="#faf8f4" stroke-width="4.2" stroke-linejoin="round"/>`
    : `<polygon points="${points}" fill="${fillCol}" stroke="none"/>`;

  svg += `<line x1="${xB0.toFixed(1)}" y1="${yB.toFixed(1)}" x2="${xT0.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"/>`;
  svg += `<line x1="${xB1.toFixed(1)}" y1="${yB.toFixed(1)}" x2="${xT1.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"/>`;

  for (let i = 1; i < n; i++) {
    const frac = i / n;
    const ixB = xB0 + (xB1 - xB0) * frac;
    const ixT = xT0 + (xT1 - xT0) * frac;
    svg += `<line x1="${ixB.toFixed(1)}" y1="${yB.toFixed(1)}" x2="${ixT.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="currentColor" stroke-width="1.05" stroke-opacity="0.58"/>`;
  }

  for (let i = 0; i < n; i++) {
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

function buildCableGroupInnerSvg(cable: ParsedCableToken, cw: number, ch: number): string {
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

/**
 * Render an inline miniature SVG icon for any JIS token (basic, decrease, increase, cable, or no-stitch).
 */
export function renderTokenIconSvg(token: string, mini = true): string {
  const cable = parseCableToken(token);
  if (cable) {
    const cw = mini ? Math.max(16, Math.min(24, Math.floor(72 / cable.width))) : UNIT_W;
    const ch = mini ? 24 : UNIT_H;
    return `<svg class="jis-svg jis-cable-svg" viewBox="0 0 ${cable.width * cw} ${ch}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${buildCableGroupInnerSvg(cable, cw, ch)}</svg>`;
  }
  if (MULTI_INC_WIDTHS[token]) {
    const w = MULTI_INC_WIDTHS[token];
    const cw = mini ? Math.max(16, Math.floor(54 / w)) : UNIT_W;
    const ch = mini ? 24 : UNIT_H;
    return `<svg class="jis-svg jis-cable-svg" viewBox="0 0 ${w * cw} ${ch}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${renderMultiIncreaseInnerSvg(token, cw, ch)}</svg>`;
  }
  return `<svg class="jis-svg" viewBox="0 0 ${UNIT_W} ${UNIT_H}" preserveAspectRatio="xMidYMid meet" aria-hidden="true">${basicSymbolInnerSvg(token, mini ? 2.4 : 2.2)}</svg>`;
}

/**
 * Render the complete master pure-vector SVG for a 2D JIS knitting chart grid
 * (`grid[0]` = Row 1 at bottom, `grid[H-1]` = Row H at top).
 */
export function renderChartMasterSvg(
  grid: readonly (readonly string[])[],
  options: ChartSvgRenderOptions = {},
): { svg: string; width: number; height: number; gridLeft: number; gridTop: number; gridW: number; gridH: number } {
  const numRows = grid.length;
  const numCols = numRows > 0 ? grid[0].length : 0;
  const gridW = numCols * UNIT_W;
  const gridH = numRows * UNIT_H;
  const totalW = RULER_W * 2 + gridW;
  const totalH = RULER_H * 2 + gridH;
  const gridLeft = RULER_W;
  const gridTop = RULER_H;

  const blankK = Boolean(options.blankK);
  const activeRow0 = options.activeRow0 ?? null;
  const dimCompleted = Boolean(options.dimCompletedRows);
  const sel = options.selectionRect ?? null;
  const mismatchRows = options.mismatchRows ?? new Set<number>();
  const rulerStep = options.rulerStep ?? (numCols > 50 || numRows > 50 ? 5 : 1);

  const parts: string[] = [];
  parts.push(
    `<svg class="chart-master-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${totalW} ${totalH}" width="${totalW}" height="${totalH}" style="color:#1e2430">`,
  );
  parts.push(buildMasterSymbolDefsSvg());

  // Paper background
  parts.push(`<rect x="0" y="0" width="${totalW}" height="${totalH}" fill="#f6f3ec"/>`);
  parts.push(`<rect x="${gridLeft}" y="${gridTop}" width="${gridW}" height="${gridH}" fill="#faf8f4"/>`);

  // Knit-along active row highlight & completed rows dimming
  if (activeRow0 !== null && activeRow0 >= 0 && activeRow0 < numRows) {
    const activeY = gridTop + (numRows - 1 - activeRow0) * UNIT_H;
    parts.push(
      `<rect class="chart-active-row-band" x="${gridLeft}" y="${activeY}" width="${gridW}" height="${UNIT_H}" fill="rgba(224,132,86,0.22)"/>`,
    );
    parts.push(
      `<rect x="${gridLeft}" y="${activeY}" width="${gridW}" height="${UNIT_H}" fill="none" stroke="#d96b38" stroke-width="2.2"/>`,
    );
  }

  // Row mismatch subtle red wash
  for (const mr of mismatchRows) {
    if (mr >= 0 && mr < numRows) {
      const my = gridTop + (numRows - 1 - mr) * UNIT_H;
      parts.push(`<rect x="${gridLeft}" y="${my}" width="${gridW}" height="${UNIT_H}" fill="rgba(235,87,87,0.16)"/>`);
    }
  }

  // Grid lines (1-unit light + 5-unit bold guides counted from right & bottom!)
  const thinLines: string[] = [];
  const boldLines: string[] = [];
  for (let c = 0; c <= numCols; c++) {
    const x = gridLeft + c * UNIT_W;
    const jpCountFromRight = numCols - c;
    const target = c === 0 || c === numCols || jpCountFromRight % 5 === 0 ? boldLines : thinLines;
    target.push(`M${x},${gridTop}V${gridTop + gridH}`);
  }
  for (let r = 0; r <= numRows; r++) {
    const y = gridTop + (numRows - r) * UNIT_H;
    const target = r === 0 || r === numRows || r % 5 === 0 ? boldLines : thinLines;
    target.push(`M${gridLeft},${y}H${gridLeft + gridW}`);
  }
  if (thinLines.length > 0) {
    parts.push(`<path d="${thinLines.join("")}" stroke="#d5cfc3" stroke-width="0.9" fill="none"/>`);
  }
  if (boldLines.length > 0) {
    parts.push(`<path d="${boldLines.join("")}" stroke="#8d877c" stroke-width="1.7" fill="none"/>`);
  }

  // Stitch symbols layer (bottom-to-top rows -> mapped to SVG top-down Y)
  for (let r = 0; r < numRows; r++) {
    const y = gridTop + (numRows - 1 - r) * UNIT_H;
    const spans = getRowSpans(grid[r]);
    parts.push(`<g data-row="${r}">`);
    for (const sp of spans) {
      const x = gridLeft + sp.start * UNIT_W;
      if (sp.cable) {
        parts.push(`<g transform="translate(${x},${y})">${buildCableGroupInnerSvg(sp.cable, UNIT_W, UNIT_H)}</g>`);
      } else if (sp.multiInc) {
        parts.push(`<g transform="translate(${x},${y})">${renderMultiIncreaseInnerSvg(sp.multiInc, UNIT_W, UNIT_H)}</g>`);
      } else {
        const norm = normalizeSingleTokenForSymbol(sp.token);
        if (norm === "k" && blankK) continue;
        if (KNOWN_SINGLE_SET.has(norm)) {
          parts.push(`<use href="#${symDomId(norm)}" x="${x}" y="${y}" width="${UNIT_W}" height="${UNIT_H}"/>`);
        } else {
          parts.push(`<g transform="translate(${x},${y})">${basicSymbolInnerSvg(norm, 2.2)}</g>`);
        }
      }
    }
    parts.push(`</g>`);
  }

  // Completed lower rows dimming overlay (drawn gently above completed stitches)
  if (dimCompleted && activeRow0 !== null && activeRow0 > 0 && activeRow0 < numRows) {
    const dimTopY = gridTop + (numRows - activeRow0) * UNIT_H;
    const dimH = activeRow0 * UNIT_H;
    parts.push(
      `<rect class="chart-dim-overlay" x="${gridLeft}" y="${dimTopY}" width="${gridW}" height="${dimH}" fill="rgba(246,243,236,0.56)" pointer-events="none"/>`,
    );
  }

  // Selection rectangle overlay (for Range Copy / Repeat mode)
  if (sel) {
    const rMin = Math.max(0, Math.min(sel.r0, sel.r1));
    const rMax = Math.min(numRows - 1, Math.max(sel.r0, sel.r1));
    const cMin = Math.max(0, Math.min(sel.c0, sel.c1));
    const cMax = Math.min(numCols - 1, Math.max(sel.c0, sel.c1));
    const sx = gridLeft + cMin * UNIT_W;
    const sy = gridTop + (numRows - 1 - rMax) * UNIT_H;
    const sw = (cMax - cMin + 1) * UNIT_W;
    const sh = (rMax - rMin + 1) * UNIT_H;
    parts.push(
      `<rect class="chart-sel-rect" x="${sx}" y="${sy}" width="${sw}" height="${sh}" fill="rgba(64,142,247,0.18)" stroke="#2563eb" stroke-width="2.4" stroke-dasharray="6,3" pointer-events="none"/>`,
    );
  }

  // Column rulers (Japanese right-to-left: rightmost col = 1, leftmost col = W)
  const showColLabel = (jpNum: number): boolean =>
    jpNum === 1 || jpNum === numCols || jpNum % rulerStep === 0 || (rulerStep > 1 && jpNum % 5 === 0);

  for (let c = 0; c < numCols; c++) {
    const jpNum = numCols - c;
    if (!showColLabel(jpNum)) continue;
    const cx = gridLeft + (c + 0.5) * UNIT_W;
    const isMajor = jpNum % 5 === 0 || jpNum === 1;
    const fill = isMajor ? "#333a47" : "#6c7483";
    const fw = isMajor ? "700" : "500";
    parts.push(`<text x="${cx}" y="${gridTop - 7}" text-anchor="middle" font-size="11" font-weight="${fw}" fill="${fill}">${jpNum}</text>`);
    parts.push(`<text x="${cx}" y="${gridTop + gridH + 16}" text-anchor="middle" font-size="11" font-weight="${fw}" fill="${fill}">${jpNum}</text>`);
  }

  // Row rulers (bottom-to-top: bottom = 1, top = H) on both left & right edges
  for (let r = 0; r < numRows; r++) {
    const row1 = r + 1;
    const isActive = activeRow0 === r;
    if (!isActive && row1 !== 1 && row1 !== numRows && row1 % rulerStep !== 0 && row1 % 5 !== 0) {
      continue;
    }
    const cy = gridTop + (numRows - 1 - r + 0.5) * UNIT_H + 4;
    const isMajor = isActive || row1 % 5 === 0 || row1 === 1;
    const fill = isActive ? "#c44d1f" : mismatchRows.has(r) ? "#c82d2d" : isMajor ? "#333a47" : "#6c7483";
    const fw = isActive ? "800" : isMajor ? "700" : "500";
    parts.push(`<text x="${gridLeft - 8}" y="${cy}" text-anchor="end" font-size="11" font-weight="${fw}" fill="${fill}">${row1}</text>`);
    parts.push(`<text x="${gridLeft + gridW + 8}" y="${cy}" text-anchor="start" font-size="11" font-weight="${fw}" fill="${fill}">${row1}</text>`);
  }

  parts.push("</svg>");
  return { svg: parts.join(""), width: totalW, height: totalH, gridLeft, gridTop, gridW, gridH };
}

export interface RowKnittingGuide {
  readonly row1Based: number;
  readonly directionLabel: string;
  readonly liveStitchCount: number;
  readonly summaryText: string;
  readonly fullLine: string;
}

/**
 * Generate a Japanese knit-along run-length reading guide for the active row (`row0` = 0-indexed bottom).
 * - Circular: every round is knitted RS right-to-left (`c = W-1 .. 0`).
 * - Flat: odd rows RS right-to-left, even rows WS left-to-right.
 */
export function formatRowKnittingGuide(
  grid: readonly (readonly string[])[],
  row0: number,
  knittingMode: KnittingMode,
): RowKnittingGuide {
  const numRows = grid.length;
  const clampedR = Math.max(0, Math.min(numRows - 1, row0));
  const row1 = clampedR + 1;
  const row = grid[clampedR] ?? [];
  const spans = getRowSpans(row);

  const isRs = knittingMode === "circular" || row1 % 2 === 1;
  const dirLabel =
    knittingMode === "circular"
      ? "輪編み・表 右→左"
      : isRs
        ? "平編み・表 右→左"
        : "平編み・裏 左→右";

  const ordered = isRs ? [...spans].reverse() : spans;
  let liveCount = 0;
  const runs: Array<{ tok: string; count: number }> = [];

  for (const sp of ordered) {
    if (sp.cable) {
      liveCount += sp.width;
      const last = runs[runs.length - 1];
      if (last && last.tok === sp.token) last.count++;
      else runs.push({ tok: sp.token, count: 1 });
    } else {
      const spec = (STITCH_SPECS as Record<string, { consume: number; produce: number }>)[sp.token];
      liveCount += spec ? spec.produce : 1;
      if (sp.token === ".") continue;
      const last = runs[runs.length - 1];
      if (last && last.tok === sp.token) last.count++;
      else runs.push({ tok: sp.token, count: 1 });
    }
  }

  const summaryText =
    runs.length === 0
      ? "（目なし）"
      : runs
          .map((item) => {
            const label =
              item.tok === "k" || item.tok === "p"
                ? item.tok
                : getStandardSymbolName(item.tok);
            return item.count > 1 ? `${label}×${item.count}` : label;
          })
          .join(", ");

  const fullLine = `${row1}段目（${dirLabel} / 生きた目 ${liveCount}目）: ${summaryText}`;
  return {
    row1Based: row1,
    directionLabel: dirLabel,
    liveStitchCount: liveCount,
    summaryText,
    fullLine,
  };
}

/**
 * Build a standalone offline-printable vector SVG sheet containing:
 * - Header metadata (patch name, knitting mode, edge finishing, yarn specs, estimated yarn length)
 * - Full pure-vector JIS knitting chart
 * - Auto-generated JIS symbol legend for every token used in the chart
 */
export function buildPrintableChartSheetSvg(params: {
  title: string;
  grid: readonly (readonly string[])[];
  knittingMode: KnittingMode;
  bottomEdge: string;
  topEdge: string;
  yarn: YarnConfig;
  estimatedYarnLengthM: number;
  blankK?: boolean;
}): string {
  const { title, grid, knittingMode, bottomEdge, topEdge, yarn, estimatedYarnLengthM, blankK } = params;
  const chart = renderChartMasterSvg(grid, { blankK, rulerStep: grid[0]?.length > 48 ? 5 : 1 });

  // Collect unique used tokens for the symbol legend
  const usedTokens = new Set<string>();
  for (const row of grid) {
    for (const sp of getRowSpans(row)) {
      usedTokens.add(sp.token);
    }
  }
  const legendTokens = Array.from(usedTokens);

  const pad = 28;
  const headerH = 82;
  const legendCols = Math.max(2, Math.min(4, Math.floor(Math.max(chart.width, 620) / 185)));
  const legendRows = Math.ceil(legendTokens.length / legendCols);
  const legendH = 38 + legendRows * 34;

  const sheetW = Math.max(chart.width + pad * 2, 660);
  const sheetH = pad + headerH + chart.height + 24 + legendH + pad;
  const chartX = Math.round((sheetW - chart.width) * 0.5);
  const chartY = pad + headerH;
  const legendY = chartY + chart.height + 22;

  const ng = getNormalizedGauge(yarn);
  const modeLabel = knittingMode === "circular" ? "輪編み" : "平編み";
  const edgeLabel = `下端: ${bottomEdge === "cast_on" ? "作り目" : "切りっぱなし"} / 上端: ${
    topEdge === "crown_gather" ? "帽子絞り" : topEdge === "bind_off" ? "伏せ目" : "切りっぱなし"
  }`;

  const out: string[] = [];
  out.push(
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${sheetW} ${sheetH}" width="${sheetW}" height="${sheetH}" style="font-family:-apple-system,'Hiragino Sans','Noto Sans JP',sans-serif;color:#1e2430">`,
  );
  out.push(`<rect x="0" y="0" width="${sheetW}" height="${sheetH}" fill="#ffffff"/>`);

  // Header
  out.push(`<text x="${pad}" y="${pad + 22}" font-size="20" font-weight="700" fill="#1e2430">${escapeXml(title)}</text>`);
  out.push(
    `<text x="${pad}" y="${pad + 44}" font-size="12" fill="#4b5563">${grid[0]?.length ?? 0}目 × ${grid.length}段 · ${modeLabel} · ${edgeLabel}</text>`,
  );
  out.push(
    `<text x="${pad}" y="${pad + 64}" font-size="12" fill="#4b5563">毛糸: ${escapeXml(yarn.name)} (Ø${getYarnDiameterMm(yarn).toFixed(2)}mm · ${ng.stitches_per_10cm.toFixed(1)}目×${ng.rows_per_10cm.toFixed(1)}段/10cm) · 推定消費糸長: 約 ${estimatedYarnLengthM.toFixed(2)}m</text>`,
  );
  out.push(`<line x1="${pad}" y1="${pad + 74}" x2="${sheetW - pad}" y2="${pad + 74}" stroke="#d5cfc3" stroke-width="1.2"/>`);

  // Embedded full vector chart (strip outer <svg> wrapper via nested <svg x=... y=...>)
  out.push(`<g transform="translate(${chartX},${chartY})">${chart.svg}</g>`);

  // Symbol Legend
  out.push(`<line x1="${pad}" y1="${legendY}" x2="${sheetW - pad}" y2="${legendY}" stroke="#d5cfc3" stroke-width="1.2"/>`);
  out.push(`<text x="${pad}" y="${legendY + 22}" font-size="13" font-weight="700" fill="#1e2430">記号凡例（JIS L 0201 準拠）</text>`);

  const colW = (sheetW - pad * 2) / legendCols;
  for (let i = 0; i < legendTokens.length; i++) {
    const tok = legendTokens[i];
    const col = i % legendCols;
    const row = Math.floor(i / legendCols);
    const lx = pad + col * colW;
    const ly = legendY + 34 + row * 34;

    const cable = parseCableToken(tok);
    out.push(`<rect x="${lx}" y="${ly}" width="42" height="26" rx="4" fill="#faf8f4" stroke="#cfc8bb"/>`);
    if (cable) {
      const cw = Math.max(8, Math.min(13, 38 / cable.width));
      const ch = 22;
      const ox = lx + (42 - cable.width * cw) * 0.5;
      out.push(`<g transform="translate(${ox.toFixed(1)},${ly + 2})">${buildCableGroupInnerSvg(cable, cw, ch)}</g>`);
    } else if (MULTI_INC_WIDTHS[tok]) {
      const w = MULTI_INC_WIDTHS[tok];
      const cw = 36 / w;
      out.push(`<g transform="translate(${lx + 3},${ly + 2})">${renderMultiIncreaseInnerSvg(tok, cw, 22)}</g>`);
    } else {
      out.push(`<g transform="translate(${lx + 6},${ly + 1}) scale(0.8)">${basicSymbolInnerSvg(tok, 2.4)}</g>`);
    }
    const name = getStandardSymbolName(tok);
    out.push(`<text x="${lx + 50}" y="${ly + 17}" font-size="11.5" fill="#1e2430">${escapeXml(name)} [${escapeXml(tok)}]</text>`);
  }

  out.push("</svg>");
  return out.join("");
}
