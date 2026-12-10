/**
 * Pure immutable 2D JIS knitting chart operations + Undo/Redo history stack (max 50 steps).
 * Covers cell stamping, cable span protection, rectangle selection repeat-left / repeat-up /
 * copy-paste / fill, row/column insertion & deletion, resizing, and autoAlignNoStitchGrid.
 */

import {
  autoAlignNoStitchGrid,
  makeInheritedRow,
  MULTI_INC_WIDTHS,
  parseCableToken,
} from "../core/index.ts";
import { getRowSpans, type ChartRect } from "./chartSvg.ts";

export const MAX_CHART_COLS = 120;
export const MAX_CHART_ROWS = 100;
export const MAX_HISTORY_STEPS = 50;

export function cloneGrid(grid: readonly (readonly string[])[]): string[][] {
  return grid.map((row) => [...row]);
}

export function createBlankGrid(rows = 10, cols = 10, fill = "k"): string[][] {
  const r = Math.max(1, Math.min(MAX_CHART_ROWS, rows));
  const c = Math.max(1, Math.min(MAX_CHART_COLS, cols));
  return Array.from({ length: r }, () => Array.from({ length: c }, () => fill));
}

export function normalizeRect(rect: ChartRect): ChartRect {
  return {
    r0: Math.min(rect.r0, rect.r1),
    r1: Math.max(rect.r0, rect.r1),
    c0: Math.min(rect.c0, rect.c1),
    c1: Math.max(rect.c0, rect.c1),
  };
}

function getMultiSpanWidth(tok: string): number {
  const cable = parseCableToken(tok);
  if (cable) return cable.width;
  return MULTI_INC_WIDTHS[tok] ?? 1;
}

function clearIntersectingSpans(row: string[], startCol: number, endCol: number): void {
  for (const sp of getRowSpans(row)) {
    if (sp.isMultiSpan && sp.start <= endCol && sp.end >= startCol) {
      for (let i = sp.start; i <= sp.end; i++) {
        row[i] = "k";
      }
    }
  }
}

function sanitizeRowSpans(row: string[]): void {
  const w = row.length;
  let c = 0;
  while (c < w) {
    const tok = row[c];
    if (tok === "_") {
      row[c] = "k";
      c++;
      continue;
    }
    const spanW = getMultiSpanWidth(tok);
    if (spanW > 1) {
      if (c + spanW > w) {
        for (let k = c; k < w; k++) row[k] = "k";
        break;
      }
      for (let k = 1; k < spanW; k++) row[c + k] = "_";
      c += spanW;
    } else {
      c++;
    }
  }
}

export function stampCell(
  grid: readonly (readonly string[])[],
  rowIdx: number,
  colIdx: number,
  token: string,
): { ok: boolean; changed: boolean; grid: string[][]; reason?: string } {
  if (rowIdx < 0 || rowIdx >= grid.length) {
    return { ok: false, changed: false, grid: cloneGrid(grid), reason: "段インデックスが範囲外です" };
  }
  const numCols = grid[rowIdx].length;
  if (colIdx < 0 || colIdx >= numCols) {
    return { ok: false, changed: false, grid: cloneGrid(grid), reason: "列インデックスが範囲外です" };
  }

  const out = cloneGrid(grid);
  const row = out[rowIdx];
  const cable = parseCableToken(token);
  const spanW = cable ? cable.width : MULTI_INC_WIDTHS[token] ?? 1;

  if (spanW > 1) {
    const raw = cable ? cable.raw : token;
    if (colIdx + spanW > numCols) {
      return {
        ok: false,
        changed: false,
        grid: out,
        reason: `幅 ${spanW} 目の記号は右端からはみ出すため配置できません`,
      };
    }
    clearIntersectingSpans(row, colIdx, colIdx + spanW - 1);
    row[colIdx] = raw;
    for (let k = 1; k < spanW; k++) row[colIdx + k] = "_";
    return { ok: true, changed: true, grid: out };
  }

  const prev = row[colIdx];
  const wasMulti = prev === "_" || getMultiSpanWidth(prev) > 1;
  if (!wasMulti && prev === token) {
    return { ok: true, changed: false, grid: out };
  }
  clearIntersectingSpans(row, colIdx, colIdx);
  row[colIdx] = token;
  return { ok: true, changed: true, grid: out };
}

export function fillRectWithToken(
  grid: readonly (readonly string[])[],
  rect: ChartRect,
  token: string,
): { grid: string[][]; changed: boolean } {
  const nRect = normalizeRect(rect);
  let cur = cloneGrid(grid);
  let anyChanged = false;
  const spanW = getMultiSpanWidth(token);

  for (let r = nRect.r0; r <= nRect.r1 && r < cur.length; r++) {
    for (let c = nRect.c0; c <= nRect.c1 && c < cur[r].length; c += spanW) {
      if (spanW > 1 && c + spanW - 1 > nRect.c1) break;
      const res = stampCell(cur, r, c, token);
      if (res.changed) {
        cur = res.grid;
        anyChanged = true;
      }
    }
  }
  return { grid: cur, changed: anyChanged };
}

export function copyRectFromGrid(grid: readonly (readonly string[])[], rect: ChartRect): string[][] {
  const { r0, r1, c0, c1 } = normalizeRect(rect);
  const block: string[][] = [];
  for (let r = r0; r <= r1 && r < grid.length; r++) {
    const slice = grid[r].slice(c0, c1 + 1);
    sanitizeRowSpans(slice);
    block.push(slice);
  }
  return block;
}

export function pasteRectIntoGrid(
  grid: readonly (readonly string[])[],
  clipboard: readonly (readonly string[])[],
  anchorRow: number,
  anchorCol: number,
): { grid: string[][]; ok: boolean; reason?: string } {
  if (clipboard.length === 0 || clipboard[0].length === 0) {
    return { grid: cloneGrid(grid), ok: false, reason: "クリップボードが空です" };
  }
  const clipH = clipboard.length;
  const clipW = clipboard[0].length;
  const targetRows = Math.min(MAX_CHART_ROWS, Math.max(grid.length, anchorRow + clipH));
  const targetCols = Math.min(MAX_CHART_COLS, Math.max(grid[0]?.length ?? 1, anchorCol + clipW));

  let out = resizeGrid(grid, targetRows, targetCols);
  for (let dr = 0; dr < clipH && anchorRow + dr < out.length; dr++) {
    const r = anchorRow + dr;
    const endC = Math.min(out[r].length - 1, anchorCol + clipW - 1);
    clearIntersectingSpans(out[r], anchorCol, endC);
    for (let dc = 0; dc < clipW && anchorCol + dc < out[r].length; dc++) {
      out[r][anchorCol + dc] = clipboard[dr][dc];
    }
    sanitizeRowSpans(out[r]);
  }
  return { grid: out, ok: true };
}

/**
 * Duplicate the selected columns immediately to the LEFT (Japanese knitting direction!)
 * of the selection, increasing grid width up to `MAX_CHART_COLS`.
 */
export function repeatColsLeft(
  grid: readonly (readonly string[])[],
  rect: ChartRect,
): { ok: boolean; grid: string[][]; nextRect: ChartRect; reason?: string } {
  const { r0, r1, c0, c1 } = normalizeRect(rect);
  const numCols = grid[0]?.length ?? 0;
  const spanW = c1 - c0 + 1;
  if (numCols + spanW > MAX_CHART_COLS) {
    return {
      ok: false,
      grid: cloneGrid(grid),
      nextRect: { r0, r1, c0, c1 },
      reason: `最大目数（${MAX_CHART_COLS}目）を超えるため複製できません`,
    };
  }
  const out = grid.map((row) => {
    const leftPart = row.slice(0, c0);
    const copied = row.slice(c0, c1 + 1);
    sanitizeRowSpans(copied);
    const rightPart = row.slice(c0);
    const merged = [...leftPart, ...copied, ...rightPart];
    sanitizeRowSpans(merged);
    return merged;
  });
  // Keep selection anchored on the newly inserted left block for effortless repeated tapping
  return {
    ok: true,
    grid: out,
    nextRect: { r0, r1, c0, c1: c0 + spanW - 1 },
  };
}

/**
 * Duplicate the selected rows immediately ABOVE the selection, increasing grid height up to `MAX_CHART_ROWS`.
 */
export function repeatRowsUp(
  grid: readonly (readonly string[])[],
  rect: ChartRect,
): { ok: boolean; grid: string[][]; nextRect: ChartRect; reason?: string } {
  const { r0, r1, c0, c1 } = normalizeRect(rect);
  const spanH = r1 - r0 + 1;
  if (grid.length + spanH > MAX_CHART_ROWS) {
    return {
      ok: false,
      grid: cloneGrid(grid),
      nextRect: { r0, r1, c0, c1 },
      reason: `最大段数（${MAX_CHART_ROWS}段）を超えるため複製できません`,
    };
  }
  const copiedRows = grid.slice(r0, r1 + 1).map((r) => [...r]);
  const out = [...grid.slice(0, r1 + 1).map((r) => [...r]), ...copiedRows, ...grid.slice(r1 + 1).map((r) => [...r])];
  return {
    ok: true,
    grid: out,
    nextRect: { r0: r1 + 1, r1: r1 + spanH, c0, c1 },
  };
}

export function addRowAbove(grid: readonly (readonly string[])[], afterRow?: number, fill = "k"): string[][] {
  if (grid.length >= MAX_CHART_ROWS) return cloneGrid(grid);
  const idx = afterRow !== undefined ? Math.max(0, Math.min(grid.length - 1, afterRow)) : grid.length - 1;
  const newRow = makeInheritedRow(grid[idx], fill);
  const out = cloneGrid(grid);
  out.splice(idx + 1, 0, newRow);
  return out;
}

export function deleteRowAt(grid: readonly (readonly string[])[], rowIdx: number): string[][] {
  if (grid.length <= 1) return cloneGrid(grid);
  const out = cloneGrid(grid);
  out.splice(Math.max(0, Math.min(out.length - 1, rowIdx)), 1);
  return out;
}

export function addColLeft(grid: readonly (readonly string[])[], beforeCol = 0, fill = "k"): string[][] {
  const curCols = grid[0]?.length ?? 0;
  if (curCols >= MAX_CHART_COLS) return cloneGrid(grid);
  const idx = Math.max(0, Math.min(curCols, beforeCol));
  return grid.map((row) => {
    const next = [...row];
    next.splice(idx, 0, fill);
    sanitizeRowSpans(next);
    return next;
  });
}

export function deleteColAt(grid: readonly (readonly string[])[], colIdx: number): string[][] {
  const curCols = grid[0]?.length ?? 0;
  if (curCols <= 1) return cloneGrid(grid);
  const idx = Math.max(0, Math.min(curCols - 1, colIdx));
  return grid.map((row) => {
    const next = [...row];
    clearIntersectingSpans(next, idx, idx);
    next.splice(idx, 1);
    sanitizeRowSpans(next);
    return next;
  });
}

export function resizeGrid(grid: readonly (readonly string[])[], newRows: number, newCols: number): string[][] {
  const targetR = Math.max(1, Math.min(MAX_CHART_ROWS, Math.round(newRows)));
  const targetC = Math.max(1, Math.min(MAX_CHART_COLS, Math.round(newCols)));
  const out: string[][] = [];

  for (let r = 0; r < targetR; r++) {
    let row: string[];
    if (r < grid.length) {
      row = [...grid[r]];
    } else {
      row = grid.length > 0 ? makeInheritedRow(grid[grid.length - 1], "k") : Array(targetC).fill("k");
    }
    if (row.length > targetC) {
      row = row.slice(row.length - targetC); // keep right edge (stitch 1) anchored
      sanitizeRowSpans(row);
    } else if (row.length < targetC) {
      const pad = Array.from({ length: targetC - row.length }, () => "k");
      row = [...pad, ...row]; // expand to the left (Japanese knitting chart convention)
    }
    out.push(row);
  }
  return out;
}

export function alignChartNoStitch(grid: readonly (readonly string[])[]): string[][] {
  return autoAlignNoStitchGrid(cloneGrid(grid), { startRow: 1, realignExisting: true });
}

export class ChartHistoryStack {
  private undoStack: string[][][] = [];
  private redoStack: string[][][] = [];
  private readonly maxSteps: number;

  constructor(maxSteps = MAX_HISTORY_STEPS) {
    this.maxSteps = maxSteps;
  }

  push(snapshot: readonly (readonly string[])[]): void {
    this.undoStack.push(cloneGrid(snapshot));
    if (this.undoStack.length > this.maxSteps) {
      this.undoStack.shift();
    }
    this.redoStack = [];
  }

  undo(current: readonly (readonly string[])[]): string[][] | null {
    const prev = this.undoStack.pop();
    if (!prev) return null;
    this.redoStack.push(cloneGrid(current));
    return prev;
  }

  redo(current: readonly (readonly string[])[]): string[][] | null {
    const next = this.redoStack.pop();
    if (!next) return null;
    this.undoStack.push(cloneGrid(current));
    return next;
  }

  clear(): void {
    this.undoStack = [];
    this.redoStack = [];
  }

  get canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  get canRedo(): boolean {
    return this.redoStack.length > 0;
  }
}
