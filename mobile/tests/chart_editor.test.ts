import { describe, expect, it } from "vitest";
import {
  computeRowStitchCounts,
  loadPresetYarns,
  SYMBOL_CATEGORIES,
} from "../src/core/index.ts";
import {
  alignChartNoStitch,
  ChartHistoryStack,
  copyRectFromGrid,
  createBlankGrid,
  fillRectWithToken,
  pasteRectIntoGrid,
  repeatColsLeft,
  repeatRowsUp,
  stampCell,
} from "../src/ui/chartOps.ts";
import {
  basicSymbolInnerSvg,
  buildPrintableChartSheetSvg,
  formatRowKnittingGuide,
  renderChartMasterSvg,
  renderTokenIconSvg,
} from "../src/ui/chartSvg.ts";

describe("Phase M4 JIS Vector Chart SVG & Touch Grid Operations", () => {
  const yarns = new Map(loadPresetYarns().map((y) => [y.id, y.config]));
  const wool = yarns.get("wool_solid_aran")!;

  it("renders pure-vector SVG for EVERY JIS symbol token without undefined text fallbacks", () => {
    const allTokens: string[] = [];
    for (const cat of SYMBOL_CATEGORIES) {
      for (const item of cat.items) {
        allTokens.push(item.token);
      }
    }
    // Include alias ssk and 3-way cable explicitly
    allTokens.push("ssk", "CL(kk/p/kk)", "CR(kk/p/kk)");

    for (const tok of allTokens) {
      const iconSvg = renderTokenIconSvg(tok, true);
      expect(iconSvg).toContain("<svg");
      expect(iconSvg).not.toContain("<text");
    }

    // Single-cell inner primitives never fall back to <text> for known tokens
    for (const tok of [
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
      "ssk",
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
    ]) {
      expect(basicSymbolInnerSvg(tok)).not.toContain("<text");
    }
  });

  it("renders master SVG with <defs><symbol>/<use>, row highlight, dimming, selection, and printable sheet", () => {
    const grid = [
      ["k", "k", "p", "p", "k", "k"],
      ["CL(kk/kk)", "_", "_", "_", "p", "p"],
      ["k2tog", ".", "yo", "k", "inc_r", "_"],
    ];
    const res = renderChartMasterSvg(grid, {
      activeRow0: 1,
      dimCompletedRows: true,
      selectionRect: { r0: 0, r1: 1, c0: 2, c1: 4 },
    });
    expect(res.svg).toContain("<defs>");
    expect(res.svg).toContain('<symbol id="jis-sym-k"');
    expect(res.svg).toContain('<use href="#jis-sym-p"');
    expect(res.svg).toContain('class="chart-active-row-band"');
    expect(res.svg).toContain('class="chart-dim-overlay"');
    expect(res.svg).toContain('class="chart-sel-rect"');

    const sheet = buildPrintableChartSheetSvg({
      title: "テスト模様",
      grid,
      knittingMode: "flat",
      bottomEdge: "cast_on",
      topEdge: "bind_off",
      yarn: wool,
      estimatedYarnLengthM: 12.34,
    });
    expect(sheet).toContain("テスト模様");
    expect(sheet).toContain("記号凡例（JIS L 0201 準拠）");
    expect(sheet).toContain("12.34m");
    expect(sheet).toContain("左上2目交差");
  });

  it("supports range repeat-left, repeat-up, copy/paste, fill, Undo/Redo, and autoAlignNoStitchGrid", () => {
    let g = createBlankGrid(4, 4, "k");
    const history = new ChartHistoryStack(50);

    history.push(g);
    const stamped = stampCell(g, 1, 0, "CL(k/k)");
    expect(stamped.ok).toBe(true);
    expect(stamped.grid[1][0]).toBe("CL(k/k)");
    expect(stamped.grid[1][1]).toBe("_");
    g = stamped.grid;

    // Repeat columns 0..1 to the left -> width 4 -> 6
    history.push(g);
    const repL = repeatColsLeft(g, { r0: 0, r1: 3, c0: 0, c1: 1 });
    expect(repL.ok).toBe(true);
    expect(repL.grid[0].length).toBe(6);
    expect(repL.grid[1][0]).toBe("CL(k/k)");
    expect(repL.grid[1][2]).toBe("CL(k/k)");
    g = repL.grid;

    // Repeat rows 0..1 upward -> height 4 -> 6
    history.push(g);
    const repU = repeatRowsUp(g, { r0: 0, r1: 1, c0: 0, c1: 5 });
    expect(repU.ok).toBe(true);
    expect(repU.grid.length).toBe(6);
    expect(repU.grid[3][0]).toBe("CL(k/k)");
    g = repU.grid;

    // Copy & Paste block
    const clip = copyRectFromGrid(g, { r0: 1, r1: 1, c0: 0, c1: 1 });
    const pasted = pasteRectIntoGrid(g, clip, 0, 4);
    expect(pasted.ok).toBe(true);
    expect(pasted.grid[0][4]).toBe("CL(k/k)");
    expect(pasted.grid[0][5]).toBe("_");

    // Fill rectangle with purl
    const filled = fillRectWithToken(pasted.grid, { r0: 0, r1: 0, c0: 0, c1: 1 }, "p");
    expect(filled.changed).toBe(true);
    expect(filled.grid[0][0]).toBe("p");
    expect(filled.grid[0][1]).toBe("p");

    // Undo / Redo round-trip
    expect(history.canUndo).toBe(true);
    const prev = history.undo(g)!;
    expect(prev.length).toBe(4);
    expect(history.canRedo).toBe(true);
    const redone = history.redo(prev)!;
    expect(redone.length).toBe(6);

    // Auto-align no-stitch `.` after placing a decrease k2tog on row 2
    const decGrid = [
      ["k", "k", "k", "k", "k", "k"],
      ["k", "k", "k2tog", "k", "k", "k"],
      ["k", "k", "k", "k", "k", "k"],
    ];
    expect(computeRowStitchCounts(decGrid).hasMismatch).toBe(true);
    const aligned = alignChartNoStitch(decGrid);
    expect(computeRowStitchCounts(aligned).hasMismatch).toBe(false);
    // k2tog at col 2 absorbs right neighbor col 3 -> `.` and row 3 inherits `.`
    expect(aligned[1][3]).toBe(".");
    expect(aligned[2][3]).toBe(".");
  });

  it("summarizes row reading direction and run-length knitting guide for flat RS/WS and circular", () => {
    const grid = [
      ["p", "p", "k", "k", "k", "k"], // Row 1 (odd): RS right->left => k×4, p×2
      ["p", "p", "k", "k", "k", "k"], // Row 2 (even): Flat WS left->right => p×2, k×4; Circular RS right->left => k×4, p×2
    ];
    const flatR1 = formatRowKnittingGuide(grid, 0, "flat");
    expect(flatR1.directionLabel).toContain("右→左");
    expect(flatR1.liveStitchCount).toBe(6);
    expect(flatR1.summaryText).toBe("k×4, p×2");

    const flatR2 = formatRowKnittingGuide(grid, 1, "flat");
    expect(flatR2.directionLabel).toContain("左→右");
    expect(flatR2.summaryText).toBe("p×2, k×4");

    const circR2 = formatRowKnittingGuide(grid, 1, "circular");
    expect(circR2.directionLabel).toContain("輪編み・表 右→左");
    expect(circR2.summaryText).toBe("k×4, p×2");
  });
});
