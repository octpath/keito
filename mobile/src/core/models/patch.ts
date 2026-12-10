/**
 * Knitting patch domain model, CSV/TSV/whitespace parser, validator, and serializer.
 * 1:1 TypeScript port of `src/keito/models/patch.py` & `src/keito/parsers/patch_parser.py`.
 */

import {
  CABLE_ALLOWED_STITCHES,
  DECREASE_STITCHES,
  MULTI_SPAN_INCREASES,
  STITCH_ALIASES,
  STITCH_SPECS,
  ZERO_TO_ONE_INCREASES,
  type BasicStitch,
  type CableDirection,
  type CableLayer,
  getStitchSpec,
} from "./jisSymbols.ts";

export type KnittingMode = "flat" | "circular";
export type BottomEdgeMode = "open" | "cast_on";
export type TopEdgeMode = "open" | "bind_off" | "crown_gather";
export type DelimiterKind = "," | "\t" | "whitespace";

export interface CableStitchMapping {
  readonly source_offset: number;
  readonly target_offset: number;
  readonly stitch: BasicStitch;
  readonly layer: CableLayer;
}

export interface CableOperation {
  readonly direction: CableDirection;
  readonly bundles: readonly (readonly BasicStitch[])[];
  readonly raw: string;
  readonly width: number;
  readonly isThreeWay: boolean;
  readonly leftBundle: readonly BasicStitch[];
  readonly centerBundle: readonly BasicStitch[] | null;
  readonly rightBundle: readonly BasicStitch[];
}

export function createCableOperation(
  direction: CableDirection,
  bundles: readonly (readonly BasicStitch[])[],
  raw: string,
): CableOperation {
  if (bundles.length !== 2 && bundles.length !== 3) {
    throw new Error(`Cable must have 2 or 3 bundles, got ${bundles.length}.`);
  }
  const width = bundles.reduce((acc, b) => acc + b.length, 0);
  return {
    direction,
    bundles,
    raw,
    width,
    isThreeWay: bundles.length === 3,
    leftBundle: bundles[0],
    centerBundle: bundles.length === 3 ? bundles[1] : null,
    rightBundle: bundles[bundles.length - 1],
  };
}

export function computeCableMappings(cable: CableOperation): CableStitchMapping[] {
  const left = cable.leftBundle;
  const center = cable.centerBundle ?? [];
  const right = cable.rightBundle;

  const leftLayer: CableLayer = cable.direction === "CL" ? "front" : "back";
  const rightLayer: CableLayer = cable.direction === "CL" ? "back" : "front";

  const mappings: CableStitchMapping[] = [];

  const leftSrcStart = right.length + center.length;
  for (let i = 0; i < left.length; i++) {
    mappings.push({
      source_offset: leftSrcStart + i,
      target_offset: i,
      stitch: left[i],
      layer: leftLayer,
    });
  }

  const centerSrcStart = right.length;
  const centerTgtStart = left.length;
  for (let i = 0; i < center.length; i++) {
    mappings.push({
      source_offset: centerSrcStart + i,
      target_offset: centerTgtStart + i,
      stitch: center[i],
      layer: "middle",
    });
  }

  const rightTgtStart = left.length + center.length;
  for (let i = 0; i < right.length; i++) {
    mappings.push({
      source_offset: i,
      target_offset: rightTgtStart + i,
      stitch: right[i],
      layer: rightLayer,
    });
  }

  return mappings;
}

export interface BasicStitchCell {
  readonly kind: "stitch";
  readonly stitch: BasicStitch;
  readonly row: number;
  readonly col: number;
  readonly sourceLine: number;
  readonly consume: number;
  readonly produce: number;
  readonly spanWidth: 1;
}

export interface CableStartCell {
  readonly kind: "cable_start";
  readonly cable: CableOperation;
  readonly row: number;
  readonly col: number;
  readonly sourceLine: number;
  readonly consume: number;
  readonly produce: number;
  readonly spanWidth: number;
}

export interface CableContinuationCell {
  readonly kind: "cable_continuation";
  readonly cableStartCol: number;
  readonly offset: number;
  readonly placeholder: "_" | ".";
  readonly row: number;
  readonly col: number;
  readonly sourceLine: number;
  readonly consume: 0;
  readonly produce: 0;
  readonly spanWidth: 0;
}

export interface IncreaseStartCell {
  readonly kind: "increase_start";
  readonly stitch: BasicStitch;
  readonly row: number;
  readonly col: number;
  readonly sourceLine: number;
  readonly consume: number;
  readonly produce: number;
  readonly spanWidth: number;
}

export interface IncreaseContinuationCell {
  readonly kind: "increase_continuation";
  readonly increaseStartCol: number;
  readonly offset: number;
  readonly placeholder: "_";
  readonly row: number;
  readonly col: number;
  readonly sourceLine: number;
  readonly consume: 0;
  readonly produce: 0;
  readonly spanWidth: 0;
}

export type PatchCell =
  | BasicStitchCell
  | CableStartCell
  | CableContinuationCell
  | IncreaseStartCell
  | IncreaseContinuationCell;

export interface PatchRow {
  readonly rowNumber: number; // 1-based from bottom to top
  readonly sourceLine: number;
  readonly cells: readonly PatchCell[];
  readonly width: number;
  readonly consumedCount: number;
  readonly producedCount: number;
  readonly isRsWorkingRow: boolean;
}

export interface Patch {
  readonly rows: readonly PatchRow[]; // rows[0] = Row 1 (bottom)
  readonly name: string | null;
  readonly delimiter: DelimiterKind | null;
  readonly knittingMode: KnittingMode;
  readonly bottomEdge: BottomEdgeMode;
  readonly topEdge: TopEdgeMode;
  readonly crownGather: boolean;
  readonly numRows: number;
  readonly numCols: number;
  readonly rowLiveCounts: readonly number[];
  readonly hasShaping: boolean;
}

export function getPatchRow(patch: Patch, rowNumber1Based: number): PatchRow {
  if (rowNumber1Based < 1 || rowNumber1Based > patch.numRows) {
    throw new RangeError(`Row ${rowNumber1Based} out of range 1..${patch.numRows}.`);
  }
  return patch.rows[rowNumber1Based - 1];
}

export function getPatchCell(patch: Patch, rowNumber1Based: number, colNumber1Based: number): PatchCell {
  const row = getPatchRow(patch, rowNumber1Based);
  if (colNumber1Based < 1 || colNumber1Based > patch.numCols) {
    throw new RangeError(`Column ${colNumber1Based} out of range 1..${patch.numCols}.`);
  }
  return row.cells[colNumber1Based - 1];
}

export interface PatchValidationIssue {
  readonly code: string;
  readonly message: string;
  readonly line: number;
  readonly row?: number | null;
  readonly col?: number | null;
  readonly token?: string | null;
}

export class PatchParseError extends Error {
  readonly issues: readonly PatchValidationIssue[];
  constructor(issues: readonly PatchValidationIssue[]) {
    const summary = issues
      .map((i) => `Line ${i.line}${i.row ? ` (Row ${i.row}${i.col ? `, Col ${i.col}` : ""})` : ""}: [${i.code}] ${i.message}`)
      .join("\n");
    super(summary);
    this.name = "PatchParseError";
    this.issues = issues;
  }
}

// ---------------------------------------------------------------------------
// Parser Implementation
// ---------------------------------------------------------------------------

const SINGLE_STITCH_MAP = new Map<string, BasicStitch>();
for (const key of Object.keys(STITCH_SPECS) as BasicStitch[]) {
  if (!MULTI_SPAN_INCREASES.has(key)) {
    SINGLE_STITCH_MAP.set(key, key);
  }
}
for (const [alias, target] of Object.entries(STITCH_ALIASES)) {
  SINGLE_STITCH_MAP.set(alias, target);
}

const MULTI_INC_MAP = new Map<string, BasicStitch>();
for (const st of MULTI_SPAN_INCREASES) {
  MULTI_INC_MAP.set(st, st);
}

const CABLE_STITCH_TOKENS: readonly (readonly [string, BasicStitch])[] = [
  ["kt", "kt"],
  ["pt", "pt"],
  ["sl", "sl"],
  ["fl", "fl"],
  ["k", "k"],
  ["p", "p"],
];

const HEADER_NAME_RE = /^#\s*name\s*:\s*(.+)$/i;
const HEADER_MODE_RE = /^#\s*knitting_mode\s*:\s*(.+)$/i;
const HEADER_CROWN_RE = /^#\s*crown_gather\s*:\s*(.+)$/i;
const HEADER_BOTTOM_EDGE_RE = /^#\s*bottom_edge\s*:\s*(.+)$/i;
const HEADER_TOP_EDGE_RE = /^#\s*top_edge\s*:\s*(.+)$/i;
const CABLE_PATTERN = /^(CL|CR)\((.*)\)$/;

interface RawLine {
  sourceLine: number;
  text: string;
}

function detectDelimiter(lines: readonly RawLine[]): DelimiterKind {
  if (lines.some((r) => r.text.includes(","))) return ",";
  if (lines.some((r) => r.text.includes("\t"))) return "\t";
  return "whitespace";
}

function splitLine(text: string, delimiter: DelimiterKind): string[] {
  if (delimiter === "whitespace") {
    return text.trim().split(/\s+/).filter(Boolean);
  }
  // Simple RFC-4180 aware split for comma/tab
  const cells: string[] = [];
  let cur = "";
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '"') {
      if (inQuotes && text[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (!inQuotes && ch === delimiter) {
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  cells.push(cur.trim());
  return cells;
}

function parseCableTokenStrict(
  token: string,
  line: number,
  row: number,
  col: number,
): CableOperation | PatchValidationIssue {
  const m = CABLE_PATTERN.exec(token);
  if (!m) {
    return {
      code: "MALFORMED_CABLE",
      message: `Malformed cable notation '${token}'.`,
      line,
      row,
      col,
      token,
    };
  }
  const direction = m[1] as CableDirection;
  const inner = m[2].trim();
  if (!inner) {
    return {
      code: "MALFORMED_CABLE",
      message: `Cable '${token}' has empty bundle specification.`,
      line,
      row,
      col,
      token,
    };
  }
  const rawBundles = inner.split("/");
  if (rawBundles.length !== 2 && rawBundles.length !== 3) {
    return {
      code: "MALFORMED_CABLE",
      message: `Cable '${token}' must specify 2 or 3 bundles separated by '/'.`,
      line,
      row,
      col,
      token,
    };
  }
  const parsedBundles: BasicStitch[][] = [];
  for (const rb of rawBundles) {
    const cleaned = rb.trim();
    if (!cleaned) {
      return {
        code: "MALFORMED_CABLE",
        message: `Cable '${token}' contains an empty stitch bundle.`,
        line,
        row,
        col,
        token,
      };
    }
    const stitches: BasicStitch[] = [];
    let pos = 0;
    while (pos < cleaned.length) {
      let matched = false;
      for (const [sym, st] of CABLE_STITCH_TOKENS) {
        if (cleaned.startsWith(sym, pos)) {
          if (!CABLE_ALLOWED_STITCHES.has(st)) {
            return {
              code: "MALFORMED_CABLE",
              message: `Stitch '${sym}' is not allowed inside cable bundle.`,
              line,
              row,
              col,
              token,
            };
          }
          stitches.push(st);
          pos += sym.length;
          matched = true;
          break;
        }
      }
      if (!matched) {
        return {
          code: "MALFORMED_CABLE",
          message: `Invalid stitch sequence '${cleaned.slice(pos)}' in cable '${token}'.`,
          line,
          row,
          col,
          token,
        };
      }
    }
    parsedBundles.push(stitches);
  }
  return createCableOperation(direction, parsedBundles, token);
}

function looksLikeCable(token: string): boolean {
  const upper = token.toUpperCase();
  return (
    upper.startsWith("CL") ||
    upper.startsWith("CR") ||
    token.includes("(") ||
    token.includes(")") ||
    token.includes("/")
  );
}

function parseRow(
  tokens: readonly string[],
  rowNumber: number,
  sourceLine: number,
  issues: PatchValidationIssue[],
): PatchRow | null {
  const numTokens = tokens.length;
  const cells: PatchCell[] = [];
  let idx = 0;
  let rowHasErrors = false;

  while (idx < numTokens) {
    const token = tokens[idx];
    const col1 = idx + 1;

    if (token === "") {
      issues.push({
        code: "EMPTY_CELL",
        message: "Empty stitch cell is not allowed.",
        line: sourceLine,
        row: rowNumber,
        col: col1,
        token,
      });
      rowHasErrors = true;
      idx += 1;
      continue;
    }

    if (token === "_") {
      issues.push({
        code: "ORPHAN_PLACEHOLDER",
        message: `Unexpected continuation placeholder '_' without a preceding cable or multi-column increase.`,
        line: sourceLine,
        row: rowNumber,
        col: col1,
        token,
      });
      rowHasErrors = true;
      idx += 1;
      continue;
    }

    const single = SINGLE_STITCH_MAP.get(token);
    if (single !== undefined) {
      const spec = getStitchSpec(single);
      cells.push({
        kind: "stitch",
        stitch: single,
        row: rowNumber,
        col: col1,
        sourceLine,
        consume: spec.consume,
        produce: spec.produce,
        spanWidth: 1,
      });
      idx += 1;
      continue;
    }

    const multiInc = MULTI_INC_MAP.get(token);
    if (multiInc !== undefined) {
      const spec = getStitchSpec(multiInc);
      const needed = spec.span - 1;
      let found = 0;
      while (idx + 1 + found < numTokens && tokens[idx + 1 + found] === "_") {
        found += 1;
      }
      const remaining = numTokens - (idx + 1);
      if (needed > remaining || found !== needed) {
        issues.push({
          code:
            needed > remaining
              ? "INCREASE_OVERFLOW"
              : found < needed
                ? "INCREASE_TOO_FEW_PLACEHOLDERS"
                : "INCREASE_TOO_MANY_PLACEHOLDERS",
          message: `Increase '${token}' requires ${needed} '_' placeholder(s), found ${found}.`,
          line: sourceLine,
          row: rowNumber,
          col: col1,
          token,
        });
        rowHasErrors = true;
        idx += 1 + found;
        continue;
      }
      cells.push({
        kind: "increase_start",
        stitch: multiInc,
        row: rowNumber,
        col: col1,
        sourceLine,
        consume: spec.consume,
        produce: spec.produce,
        spanWidth: spec.span,
      });
      for (let off = 1; off <= needed; off++) {
        cells.push({
          kind: "increase_continuation",
          increaseStartCol: col1,
          offset: off,
          placeholder: "_",
          row: rowNumber,
          col: col1 + off,
          sourceLine,
          consume: 0,
          produce: 0,
          spanWidth: 0,
        });
      }
      idx += 1 + needed;
      continue;
    }

    if (looksLikeCable(token)) {
      const cabRes = parseCableTokenStrict(token, sourceLine, rowNumber, col1);
      if ("code" in cabRes) {
        issues.push(cabRes);
        rowHasErrors = true;
        idx += 1;
        while (idx < numTokens && tokens[idx] === "_") idx += 1;
        continue;
      }
      const cable = cabRes;
      const needed = cable.width - 1;
      let found = 0;
      while (idx + 1 + found < numTokens && tokens[idx + 1 + found] === "_") {
        found += 1;
      }
      let useLegacyDot = false;
      if (found === 0 && idx + 1 < numTokens && tokens[idx + 1] === ".") {
        let dotRun = 0;
        while (dotRun < needed && idx + 1 + dotRun < numTokens && tokens[idx + 1 + dotRun] === ".") {
          dotRun += 1;
        }
        if (dotRun > 0) {
          found = dotRun;
          useLegacyDot = true;
        }
      }
      const remaining = numTokens - (idx + 1);
      if (needed > remaining || found !== needed) {
        issues.push({
          code:
            needed > remaining
              ? "CABLE_OVERFLOW"
              : found < needed
                ? "CABLE_TOO_FEW_PLACEHOLDERS"
                : "CABLE_TOO_MANY_PLACEHOLDERS",
          message: `Cable '${cable.raw}' spans ${cable.width} stitches (requires ${needed} '_'), found ${found}.`,
          line: sourceLine,
          row: rowNumber,
          col: col1,
          token,
        });
        rowHasErrors = true;
        idx += 1 + found;
        continue;
      }
      cells.push({
        kind: "cable_start",
        cable,
        row: rowNumber,
        col: col1,
        sourceLine,
        consume: cable.width,
        produce: cable.width,
        spanWidth: cable.width,
      });
      for (let off = 1; off <= needed; off++) {
        cells.push({
          kind: "cable_continuation",
          cableStartCol: col1,
          offset: off,
          placeholder: useLegacyDot ? "." : "_",
          row: rowNumber,
          col: col1 + off,
          sourceLine,
          consume: 0,
          produce: 0,
          spanWidth: 0,
        });
      }
      idx += 1 + needed;
      continue;
    }

    issues.push({
      code: "UNKNOWN_SYMBOL",
      message: `Unknown stitch symbol '${token}'.`,
      line: sourceLine,
      row: rowNumber,
      col: col1,
      token,
    });
    rowHasErrors = true;
    idx += 1;
  }

  if (rowHasErrors) return null;
  let consumed = 0;
  let produced = 0;
  for (const c of cells) {
    consumed += c.consume;
    produced += c.produce;
  }
  return {
    rowNumber,
    sourceLine,
    cells,
    width: cells.length,
    consumedCount: consumed,
    producedCount: produced,
    isRsWorkingRow: rowNumber % 2 === 1,
  };
}

export interface ParsePatchOptions {
  delimiter?: DelimiterKind | null;
  name?: string | null;
  knittingMode?: KnittingMode | null;
  crownGather?: boolean | null;
  bottomEdge?: BottomEdgeMode | null;
  topEdge?: TopEdgeMode | null;
}

export function parsePatchText(text: string, options: ParsePatchOptions = {}): Patch {
  const cleaned = text.replace(/^\ufeff/, "");
  const rawLines: RawLine[] = [];
  const issues: PatchValidationIssue[] = [];

  let headerName: string | null = null;
  let headerMode: KnittingMode | null = null;
  let headerCrown: boolean | null = null;
  let headerBottom: BottomEdgeMode | null = null;
  let headerTop: TopEdgeMode | null = null;

  const lines = cleaned.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const lineNo = i + 1;
    const raw = lines[i];
    const stripped = raw.trim();
    if (!stripped) continue;
    if (stripped.startsWith("#")) {
      const mName = HEADER_NAME_RE.exec(stripped);
      if (mName && headerName === null) {
        const v = mName[1].trim();
        if (v) headerName = v;
        continue;
      }
      const mMode = HEADER_MODE_RE.exec(stripped);
      if (mMode && headerMode === null) {
        const v = mMode[1].trim().toLowerCase();
        if (v === "flat" || v === "circular") headerMode = v;
        else issues.push({ code: "INVALID_HEADER", message: `Invalid knitting_mode '${v}'.`, line: lineNo });
        continue;
      }
      const mBot = HEADER_BOTTOM_EDGE_RE.exec(stripped);
      if (mBot && headerBottom === null) {
        const v = mBot[1].trim().toLowerCase();
        if (v === "open" || v === "cast_on") headerBottom = v;
        else issues.push({ code: "INVALID_HEADER", message: `Invalid bottom_edge '${v}'.`, line: lineNo });
        continue;
      }
      const mTop = HEADER_TOP_EDGE_RE.exec(stripped);
      if (mTop && headerTop === null) {
        const v = mTop[1].trim().toLowerCase();
        if (v === "open" || v === "bind_off" || v === "crown_gather") headerTop = v;
        else issues.push({ code: "INVALID_HEADER", message: `Invalid top_edge '${v}'.`, line: lineNo });
        continue;
      }
      const mCrown = HEADER_CROWN_RE.exec(stripped);
      if (mCrown && headerCrown === null) {
        const v = mCrown[1].trim().toLowerCase();
        if (["true", "1", "yes", "on"].includes(v)) headerCrown = true;
        else if (["false", "0", "no", "off"].includes(v)) headerCrown = false;
        else issues.push({ code: "INVALID_HEADER", message: `Invalid crown_gather '${v}'.`, line: lineNo });
        continue;
      }
      continue;
    }
    rawLines.push({ sourceLine: lineNo, text: raw });
  }

  if (rawLines.length === 0) {
    throw new PatchParseError([{ code: "EMPTY_PATCH", message: "Patch contains no stitch rows.", line: 1 }]);
  }

  const resolvedMode: KnittingMode = options.knittingMode ?? headerMode ?? "flat";
  const resolvedBottom: BottomEdgeMode = options.bottomEdge ?? headerBottom ?? "open";

  let resolvedTop: TopEdgeMode;
  if (options.topEdge !== undefined && options.topEdge !== null) {
    if (
      options.crownGather !== undefined &&
      options.crownGather !== null &&
      options.crownGather !== (options.topEdge === "crown_gather")
    ) {
      issues.push({
        code: "INVALID_MODE_COMBINATION",
        message: `Conflicting top_edge='${options.topEdge}' and crown_gather=${options.crownGather}.`,
        line: 1,
      });
    }
    resolvedTop = options.topEdge;
  } else if (options.crownGather !== undefined && options.crownGather !== null) {
    if (options.crownGather) resolvedTop = "crown_gather";
    else if (headerTop !== null && headerTop !== "crown_gather") resolvedTop = headerTop;
    else resolvedTop = "open";
  } else if (headerTop !== null) {
    if (headerCrown !== null && headerCrown !== (headerTop === "crown_gather")) {
      issues.push({
        code: "INVALID_MODE_COMBINATION",
        message: `Conflicting header top_edge='${headerTop}' and crown_gather=${headerCrown}.`,
        line: 1,
      });
    }
    resolvedTop = headerTop;
  } else if (headerCrown === true) {
    resolvedTop = "crown_gather";
  } else {
    resolvedTop = "open";
  }

  const resolvedCrown = resolvedTop === "crown_gather";
  if (resolvedCrown && resolvedMode !== "circular") {
    issues.push({
      code: "INVALID_MODE_COMBINATION",
      message: "top_edge='crown_gather' requires knitting_mode='circular'.",
      line: 1,
    });
  }

  const detectedDelim = options.delimiter ?? detectDelimiter(rawLines);
  const totalRows = rawLines.length;
  const tokenized = rawLines.map((rl, idx) => ({
    sourceLine: rl.sourceLine,
    rowNumber: totalRows - idx,
    tokens: splitLine(rl.text, detectedDelim),
  }));

  const expectedCols = tokenized[0].tokens.length;
  for (let i = 1; i < tokenized.length; i++) {
    if (tokenized[i].tokens.length !== expectedCols) {
      issues.push({
        code: "COLUMN_COUNT_MISMATCH",
        message: `Row has ${tokenized[i].tokens.length} col(s), expected ${expectedCols}.`,
        line: tokenized[i].sourceLine,
        row: tokenized[i].rowNumber,
      });
    }
  }

  const parsedTopToBottom: PatchRow[] = [];
  for (const tl of tokenized) {
    const r = parseRow(tl.tokens, tl.rowNumber, tl.sourceLine, issues);
    if (r) parsedTopToBottom.push(r);
  }
  if (issues.length > 0) throw new PatchParseError(issues);

  const rowsBottomToTop = [...parsedTopToBottom].reverse();
  for (let i = 0; i < rowsBottomToTop.length; i++) {
    const row = rowsBottomToTop[i];
    if (row.producedCount < 1) {
      issues.push({
        code: "ZERO_LIVE_STITCHES",
        message: `Row ${row.rowNumber} must produce at least 1 live stitch.`,
        line: row.sourceLine,
        row: row.rowNumber,
      });
    }
    if (i > 0) {
      const prev = rowsBottomToTop[i - 1];
      if (row.consumedCount !== prev.producedCount) {
        issues.push({
          code: "STITCH_COUNT_MISMATCH",
          message: `Row ${row.rowNumber} consumes ${row.consumedCount}, but Row ${prev.rowNumber} produced ${prev.producedCount}.`,
          line: row.sourceLine,
          row: row.rowNumber,
        });
      }
    }
  }
  if (issues.length > 0) throw new PatchParseError(issues);

  let hasShaping = false;
  for (const row of rowsBottomToTop) {
    for (const cell of row.cells) {
      if (cell.kind === "increase_start") {
        hasShaping = true;
        break;
      }
      if (
        cell.kind === "stitch" &&
        (cell.stitch === "." ||
          DECREASE_STITCHES.has(cell.stitch) ||
          ZERO_TO_ONE_INCREASES.has(cell.stitch))
      ) {
        hasShaping = true;
        break;
      }
    }
    if (hasShaping) break;
  }

  return {
    rows: rowsBottomToTop,
    name: options.name ?? headerName ?? null,
    delimiter: detectedDelim,
    knittingMode: resolvedMode,
    bottomEdge: resolvedBottom,
    topEdge: resolvedTop,
    crownGather: resolvedCrown,
    numRows: rowsBottomToTop.length,
    numCols: rowsBottomToTop[0].width,
    rowLiveCounts: rowsBottomToTop.map((r) => r.producedCount),
    hasShaping,
  };
}

export function validatePatchText(text: string, options: ParsePatchOptions = {}): PatchValidationIssue[] {
  try {
    parsePatchText(text, options);
    return [];
  } catch (err) {
    if (err instanceof PatchParseError) return [...err.issues];
    throw err;
  }
}

export function patchToGrid(patch: Patch): string[][] {
  return patch.rows.map((row) =>
    row.cells.map((cell) => {
      if (cell.kind === "stitch") return cell.stitch;
      if (cell.kind === "cable_start") return cell.cable.raw;
      if (cell.kind === "increase_start") return cell.stitch;
      return "_";
    }),
  );
}

export function gridToCsv(
  grid: readonly (readonly string[])[],
  options: {
    name?: string | null;
    knittingMode?: KnittingMode;
    bottomEdge?: BottomEdgeMode;
    topEdge?: TopEdgeMode;
    crownGather?: boolean;
  } = {},
): string {
  const lines: string[] = [];
  if (options.name && options.name.trim()) {
    lines.push(`# name: ${options.name.trim().replace(/[\r\n]+/g, " ")}`);
  }
  if (options.knittingMode && options.knittingMode !== "flat") {
    lines.push(`# knitting_mode: ${options.knittingMode}`);
  }
  if (options.bottomEdge && options.bottomEdge !== "open") {
    lines.push(`# bottom_edge: ${options.bottomEdge}`);
  }
  const effTop: TopEdgeMode =
    options.topEdge && options.topEdge !== "open"
      ? options.topEdge
      : options.crownGather
        ? "crown_gather"
        : "open";
  if (effTop !== "open") {
    lines.push(`# top_edge: ${effTop}`);
  }
  for (let r = grid.length - 1; r >= 0; r--) {
    lines.push(grid[r].join(", "));
  }
  return `${lines.join("\n")}\n`;
}
