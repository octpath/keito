/**
 * Initial 3D yarn centerline topology generator for flat-knitted patches (and dispatcher
 * to `shaped.ts` for circular, shaped, cast-on, or bind-off patches).
 * 1:1 TypeScript port of `src/keito/topology/builder.py`.
 */

import { posMod } from "../models/color.ts";
import type { BasicStitch, CableDirection, CableLayer } from "../models/jisSymbols.ts";
import {
  computeCableMappings,
  getPatchCell,
  getPatchRow,
  type Patch,
} from "../models/patch.ts";
import { getNormalizedGauge, type YarnConfig } from "../models/yarn.ts";
import { generateShapedOrCircularTopology } from "./shaped.ts";
import {
  type BobbleMarker,
  type BorderStyle,
  type PointRecord,
  type TopologyConfig,
  type YarnTopology,
  buildSelvedgeTurn,
  cablePlaneZ,
  isSlipOrFloat,
  layerBias,
  packPointRecords,
  resolveTopologyConfig,
} from "./types.ts";

interface GridCell {
  readonly paddedRow: number;
  readonly paddedCol: number;
  readonly patchRow: number;
  readonly patchCol: number;
  readonly isDummy: boolean;
  readonly isPinned: boolean;
  readonly stitch: BasicStitch;
  readonly displaySymbol: string;
  readonly incomingFromCol: number;
  readonly cableLayer: CableLayer | null;
  readonly cableDirection: CableDirection | null;
  readonly cableRaw: string | null;
  readonly cableIsThreeWay: boolean;
}

interface ForwardLink {
  readonly targetRow: number;
  readonly targetCol: number;
  readonly aboveSign: number;
  readonly crossingLayer: CableLayer | null;
  readonly crossingDirection: CableDirection | null;
  readonly crossingRaw: string | null;
  readonly crossingIsThreeWay: boolean;
}

function stitchSign(stitch: BasicStitch): number {
  return stitch === "p" || stitch === "pt" ? -1 : 1;
}

function plainKpSign(patch: Patch, origRow: number, origCol: number): number | null {
  const cell = getPatchCell(patch, origRow, origCol);
  if (cell.kind === "stitch") {
    if (cell.stitch === "k") return 1;
    if (cell.stitch === "p") return -1;
  }
  return null;
}

function isAlternatingAxis(signs: readonly (number | null)[]): boolean {
  if (signs.length < 2 || signs.some((s) => s === null)) return false;
  for (let i = 0; i < signs.length - 1; i++) {
    if (signs[i] !== -(signs[i + 1] as number)) return false;
  }
  return true;
}

function dummyStitch(
  paddedRow: number,
  paddedCol: number,
  style: BorderStyle,
  patch: Patch,
  config: TopologyConfig,
): BasicStitch {
  if (style === "edge") {
    const origR = paddedRow - config.padBottom + 1;
    const origC = paddedCol - config.padLeft + 1;
    const clampedR = Math.min(Math.max(origR, 1), patch.numRows);
    const clampedC = Math.min(Math.max(origC, 1), patch.numCols);

    const edgeSign = plainKpSign(patch, clampedR, clampedC);
    if (edgeSign !== null) {
      const dr = Math.abs(origR - clampedR);
      const dc = Math.abs(origC - clampedC);
      let flipR = false;
      let flipC = false;

      if (dr > 0 && patch.numRows >= 2) {
        const stepR = origR > patch.numRows ? -1 : 1;
        const sampleLenR = Math.min(3, patch.numRows);
        const rSigns = Array.from({ length: sampleLenR }, (_, k) =>
          plainKpSign(patch, clampedR + k * stepR, clampedC),
        );
        if (isAlternatingAxis(rSigns) && dr % 2 === 1) flipR = true;
      }

      if (dc > 0 && patch.numCols >= 2) {
        const stepC = origC > patch.numCols ? -1 : 1;
        const sampleLenC = Math.min(3, patch.numCols);
        const cSigns = Array.from({ length: sampleLenC }, (_, k) =>
          plainKpSign(patch, clampedR, clampedC + k * stepC),
        );
        if (isAlternatingAxis(cSigns) && dc % 2 === 1) flipC = true;
      }

      const finalSign = flipR !== flipC ? -edgeSign : edgeSign;
      return finalSign < 0 ? "p" : "k";
    }

    const edgeCell = getPatchCell(patch, clampedR, clampedC);
    if (edgeCell.kind === "stitch") {
      return stitchSign(edgeCell.stitch) < 0 ? "p" : "k";
    }
    if (edgeCell.kind === "cable_start") {
      return stitchSign(edgeCell.cable.leftBundle[0]) < 0 ? "p" : "k";
    }
    return "k";
  }
  if (style === "stockinette") return "k";
  if (style === "seed") return (paddedRow + paddedCol) % 2 === 0 ? "k" : "p";
  return paddedRow % 2 === 0 ? "k" : "p";
}

function buildPaddedGrid(patch: Patch, config: TopologyConfig): GridCell[][] {
  const paddedRows = patch.numRows + config.padBottom + config.padTop;
  const paddedCols = patch.numCols + config.padLeft + config.padRight;
  const grid: GridCell[][] = [];

  for (let r = 0; r < paddedRows; r++) {
    const rowCells: GridCell[] = [];
    const inCoreR = r >= config.padBottom && r < config.padBottom + patch.numRows;
    const origRowNum = inCoreR ? r - config.padBottom + 1 : 0;
    const origRow = inCoreR ? getPatchRow(patch, origRowNum) : null;

    const cableLookup = new Map<
      number,
      {
        srcOrigCol: number;
        stitch: BasicStitch;
        layer: CableLayer;
        direction: CableDirection;
        raw: string;
        isThreeWay: boolean;
      }
    >();
    if (origRow !== null) {
      for (const cell of origRow.cells) {
        if (cell.kind === "cable_start") {
          for (const mapping of computeCableMappings(cell.cable)) {
            cableLookup.set(cell.col + mapping.target_offset, {
              srcOrigCol: cell.col + mapping.source_offset,
              stitch: mapping.stitch,
              layer: mapping.layer,
              direction: cell.cable.direction,
              raw: cell.cable.raw,
              isThreeWay: cell.cable.isThreeWay,
            });
          }
        }
      }
    }

    for (let c = 0; c < paddedCols; c++) {
      const inCoreC = c >= config.padLeft && c < config.padLeft + patch.numCols;
      const isDummy = !(inCoreR && inCoreC);
      const isOuterRing = r === 0 || r === paddedRows - 1 || c === 0 || c === paddedCols - 1;

      if (isDummy) {
        const st = dummyStitch(r, c, config.borderStyle, patch, config);
        rowCells.push({
          paddedRow: r,
          paddedCol: c,
          patchRow: 0,
          patchCol: 0,
          isDummy: true,
          isPinned: isOuterRing,
          stitch: st,
          displaySymbol: `dummy:${st}`,
          incomingFromCol: c,
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
        });
        continue;
      }

      const origColNum = c - config.padLeft + 1;
      const origCell = origRow!.cells[origColNum - 1];
      if (origCell.kind === "stitch") {
        rowCells.push({
          paddedRow: r,
          paddedCol: c,
          patchRow: origRowNum,
          patchCol: origColNum,
          isDummy: false,
          isPinned: false,
          stitch: origCell.stitch,
          displaySymbol: origCell.stitch,
          incomingFromCol: c,
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
        });
      } else {
        const info = cableLookup.get(origColNum)!;
        rowCells.push({
          paddedRow: r,
          paddedCol: c,
          patchRow: origRowNum,
          patchCol: origColNum,
          isDummy: false,
          isPinned: false,
          stitch: info.stitch,
          displaySymbol: `${info.raw} [${info.layer}:${info.stitch}]`,
          incomingFromCol: config.padLeft + info.srcOrigCol - 1,
          cableLayer: info.layer,
          cableDirection: info.direction,
          cableRaw: info.raw,
          cableIsThreeWay: info.isThreeWay,
        });
      }
    }
    grid.push(rowCells);
  }
  return grid;
}

function cellKey(r: number, c: number): string {
  return `${r}:${c}`;
}

function computeForwardLinks(grid: readonly GridCell[][]): Map<string, ForwardLink> {
  const numRows = grid.length;
  const numCols = grid[0].length;
  const nextColMap: Array<Map<number, number>> = [];
  for (let r = 0; r < numRows; r++) {
    const m = new Map<number, number>();
    for (let c = 0; c < numCols; c++) {
      m.set(grid[r][c].incomingFromCol, c);
    }
    nextColMap.push(m);
  }

  const links = new Map<string, ForwardLink>();
  for (let r = 0; r < numRows; r++) {
    for (let c = 0; c < numCols; c++) {
      const cell = grid[r][c];
      if (isSlipOrFloat(cell.stitch)) continue;

      let curR = r;
      let curC = c;
      let crossingLayer: CableLayer | null = null;
      let crossingDirection: CableDirection | null = null;
      let crossingRaw: string | null = null;
      let crossingIsThreeWay = false;
      let found = false;

      while (curR + 1 < numRows) {
        const nxtR = curR + 1;
        const nxtC = nextColMap[nxtR].get(curC)!;
        const nxtCell = grid[nxtR][nxtC];
        if (nxtCell.cableLayer !== null && crossingLayer === null) {
          crossingLayer = nxtCell.cableLayer;
          crossingDirection = nxtCell.cableDirection;
          crossingRaw = nxtCell.cableRaw;
          crossingIsThreeWay = nxtCell.cableIsThreeWay;
        }
        curR = nxtR;
        curC = nxtC;
        if (!isSlipOrFloat(nxtCell.stitch)) {
          links.set(cellKey(r, c), {
            targetRow: curR,
            targetCol: curC,
            aboveSign: stitchSign(nxtCell.stitch),
            crossingLayer,
            crossingDirection,
            crossingRaw,
            crossingIsThreeWay,
          });
          found = true;
          break;
        }
      }
      if (!found) {
        links.set(cellKey(r, c), {
          targetRow: curR + 1,
          targetCol: curC,
          aboveSign: stitchSign(cell.stitch),
          crossingLayer,
          crossingDirection,
          crossingRaw,
          crossingIsThreeWay,
        });
      }
    }
  }
  return links;
}

function buildLoopPoints(
  cell: GridCell,
  link: ForwardLink,
  pitchX: number,
  pitchY: number,
  depthZ: number,
  config: TopologyConfig,
): { pts: PointRecord[]; marker: BobbleMarker | null } {
  const xBase = cell.paddedCol * pitchX;
  const yBase = cell.paddedRow * pitchY;
  const xTop = link.targetCol * pitchX;
  const yTop = link.targetRow * pitchY;

  const s = stitchSign(cell.stitch);
  const sTop = link.aboveSign;
  const baseBias = layerBias(cell.cableLayer, depthZ, config);
  const topBias = layerBias(link.crossingLayer, depthZ, config);

  const zFoot = -s * depthZ + baseBias;
  const zLeg = s * depthZ + baseBias;
  const zShoulder = sTop * depthZ + topBias;
  const zCrown = -sTop * depthZ + topBias;

  const wSinker = 0.44 * pitchX;
  const wNeck = 0.155 * pitchX;
  const wMid = 0.235 * pitchX;
  const wHead = 0.32 * pitchX;
  const wCrown = 0.29 * pitchX;

  const mk = (
    x: number,
    y: number,
    z: number,
    opts: {
      kind?: string;
      symbol?: string;
      layer?: CableLayer | null;
      direction?: CableDirection | null;
    } = {},
  ): PointRecord => ({
    x,
    y,
    z,
    isDummy: cell.isDummy,
    isPinned: cell.isPinned,
    paddedRow: cell.paddedRow,
    paddedCol: cell.paddedCol,
    patchRow: cell.patchRow,
    patchCol: cell.patchCol,
    symbol: opts.symbol ?? cell.displaySymbol,
    pointKind: opts.kind ?? "stitch",
    cableLayer: opts.layer !== undefined ? opts.layer : cell.cableLayer,
    cableDirection: opts.direction !== undefined ? opts.direction : cell.cableDirection,
  });

  const isTwisted = cell.stitch === "kt" || cell.stitch === "pt";
  const isCable = link.crossingLayer !== null;
  const isBobble = cell.stitch === "mb";

  const pts: PointRecord[] = [
    mk(xBase - wSinker, yBase - 0.16 * pitchY, zFoot),
    mk(xBase - wNeck, yBase - 0.12 * pitchY, zFoot),
    mk(xBase - wNeck, yBase + 0.14 * pitchY, zLeg),
  ];

  let marker: BobbleMarker | null = null;

  if (isTwisted && !isCable) {
    const yTwist = yBase + 0.36 * pitchY;
    const zTwistBase = 0.65 * zLeg + 0.35 * zShoulder;
    const dzTwist = config.twistZScale * depthZ;
    pts.push(
      mk(xBase, yTwist, zTwistBase + dzTwist),
      mk(xTop + wHead, yTop - 0.14 * pitchY, zShoulder),
      mk(xTop + wCrown, yTop + 0.18 * pitchY, zCrown),
      mk(xTop, yTop + 0.28 * pitchY, zCrown),
      mk(xTop - wCrown, yTop + 0.18 * pitchY, zCrown),
      mk(xTop - wHead, yTop - 0.14 * pitchY, zShoulder),
      mk(xBase, yTwist, zTwistBase - dzTwist),
    );
  } else if (isCable && link.crossingLayer !== null) {
    const zPlane = cablePlaneZ(link.crossingLayer, depthZ, config, link.crossingIsThreeWay);
    const colDelta = link.targetCol - cell.paddedCol;
    const crossSym = `${link.crossingRaw} [${link.crossingLayer}:cross]`;
    const yEnter = yBase + 0.36 * pitchY;
    const yExit = yTop - 0.25 * pitchY;
    const yShoulderLead = yTop - 0.19 * pitchY;
    const subSteps = Math.max(1, Math.abs(colDelta));

    const cableSpan = (x0: number, y0: number, x1: number, y1: number): PointRecord[] => {
      const res: PointRecord[] = [];
      for (let t = 0; t <= subSteps; t++) {
        res.push(
          mk(x0 + (t / subSteps) * (x1 - x0), y0 + (t / subSteps) * (y1 - y0), zPlane, {
            kind: "cable_cross",
            symbol: crossSym,
            layer: link.crossingLayer,
            direction: link.crossingDirection,
          }),
        );
      }
      return res;
    };

    if (isTwisted) {
      const yTwist = yBase + 0.34 * pitchY;
      const yEnterTwist = yBase + 0.46 * pitchY;
      const dzTwist = config.twistZScale * depthZ;
      pts.push(mk(xBase, yTwist, zLeg + dzTwist));
      pts.push(...cableSpan(xBase + wNeck, yEnterTwist, xTop + 0.31 * pitchX, yExit));
      pts.push(
        mk(xTop + wHead, yShoulderLead, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop + wHead, yTop - 0.14 * pitchY, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop + wCrown, yTop + 0.18 * pitchY, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop, yTop + 0.28 * pitchY, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop - wCrown, yTop + 0.18 * pitchY, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop - wHead, yTop - 0.14 * pitchY, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop - wHead, yShoulderLead, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
      );
      pts.push(...cableSpan(xTop - 0.31 * pitchX, yExit, xBase - wNeck, yEnterTwist));
      pts.push(mk(xBase, yTwist, zLeg - dzTwist));
    } else {
      pts.push(mk(xBase - 0.17 * pitchX, yBase + 0.28 * pitchY, zLeg));
      pts.push(...cableSpan(xBase - 0.18 * pitchX, yEnter, xTop - 0.31 * pitchX, yExit));
      pts.push(
        mk(xTop - wHead, yShoulderLead, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop - wHead, yTop - 0.14 * pitchY, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop - wCrown, yTop + 0.18 * pitchY, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop, yTop + 0.28 * pitchY, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop + wCrown, yTop + 0.18 * pitchY, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop + wHead, yTop - 0.14 * pitchY, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(xTop + wHead, yShoulderLead, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
      );
      pts.push(...cableSpan(xTop + 0.31 * pitchX, yExit, xBase + 0.18 * pitchX, yEnter));
      pts.push(mk(xBase + 0.17 * pitchX, yBase + 0.28 * pitchY, zLeg));
    }
  } else {
    const yMid = 0.5 * (yBase + 0.14 * pitchY + yTop - 0.14 * pitchY);
    const xMidCenter = 0.5 * (xBase + xTop);
    if (isBobble) {
      const zBobble = config.bobbleZScale * depthZ;
      marker = {
        patchRow: cell.patchRow,
        patchCol: cell.patchCol,
        paddedRow: cell.paddedRow,
        paddedCol: cell.paddedCol,
        positionMm: [xMidCenter, yMid, zBobble],
      };
      pts.push(
        mk(xMidCenter - 0.22 * pitchX, yMid, zBobble, { kind: "bobble" }),
        mk(xTop - wHead, yTop - 0.14 * pitchY, zShoulder),
        mk(xTop - wCrown, yTop + 0.18 * pitchY, zCrown),
        mk(xTop, yTop + 0.28 * pitchY, zCrown),
        mk(xTop + wCrown, yTop + 0.18 * pitchY, zCrown),
        mk(xTop + wHead, yTop - 0.14 * pitchY, zShoulder),
        mk(xMidCenter + 0.22 * pitchX, yMid, zBobble, { kind: "bobble" }),
      );
    } else {
      const zMid = s === sTop ? 1.08 * zLeg : zLeg;
      pts.push(
        mk(xMidCenter - wMid, yMid, zMid),
        mk(xTop - wHead, yTop - 0.14 * pitchY, zShoulder),
        mk(xTop - wCrown, yTop + 0.18 * pitchY, zCrown),
        mk(xTop, yTop + 0.28 * pitchY, zCrown),
        mk(xTop + wCrown, yTop + 0.18 * pitchY, zCrown),
        mk(xTop + wHead, yTop - 0.14 * pitchY, zShoulder),
        mk(xMidCenter + wMid, yMid, zMid),
      );
    }
  }

  pts.push(
    mk(xBase + wNeck, yBase + 0.14 * pitchY, zLeg),
    mk(xBase + wNeck, yBase - 0.12 * pitchY, zFoot),
    mk(xBase + wSinker, yBase - 0.16 * pitchY, zFoot),
  );
  return { pts, marker };
}

function buildSlipFloatPoints(
  cell: GridCell,
  pitchX: number,
  pitchY: number,
  depthZ: number,
  config: TopologyConfig,
): PointRecord[] {
  const xBase = cell.paddedCol * pitchX;
  const yBase = cell.paddedRow * pitchY;
  const isFront = cell.stitch === "fl";
  const zFloat = (isFront ? 1.0 : -1.0) * config.slipFloatZScale * depthZ;
  const sideTag = isFront ? "front-float" : "float";

  const mk = (x: number, y: number, z: number): PointRecord => ({
    x,
    y,
    z,
    isDummy: cell.isDummy,
    isPinned: cell.isPinned,
    paddedRow: cell.paddedRow,
    paddedCol: cell.paddedCol,
    patchRow: cell.patchRow,
    patchCol: cell.patchCol,
    symbol: `${cell.displaySymbol} (${sideTag})`,
    pointKind: "float",
    cableLayer: cell.cableLayer,
    cableDirection: cell.cableDirection,
  });

  return [
    mk(xBase - 0.42 * pitchX, yBase - 0.15 * pitchY, zFloat),
    mk(xBase, yBase - 0.15 * pitchY, zFloat),
    mk(xBase + 0.42 * pitchX, yBase - 0.15 * pitchY, zFloat),
  ];
}

export function generateTopology(
  patch: Patch,
  yarn: YarnConfig,
  configPartial?: Partial<TopologyConfig>,
): YarnTopology {
  const cfg = resolveTopologyConfig(configPartial);
  if (
    patch.knittingMode === "circular" ||
    patch.hasShaping ||
    patch.bottomEdge !== "open" ||
    patch.topEdge !== "open"
  ) {
    return generateShapedOrCircularTopology(patch, yarn, cfg);
  }

  const ng = getNormalizedGauge(yarn);
  const pitchX = ng.stitch_width_mm;
  const pitchY = ng.stitch_height_mm;
  const yarnRadiusMm = yarn.thickness.radius_mm;
  const depthZ = cfg.depthZRadiusScale * yarnRadiusMm;

  const grid = buildPaddedGrid(patch, cfg);
  const paddedRows = grid.length;
  const paddedCols = grid[0].length;
  const links = computeForwardLinks(grid);

  const allPoints: PointRecord[] = [];
  const bobbleMarkers: BobbleMarker[] = [];

  for (let r = 0; r < paddedRows; r++) {
    const isLtr = posMod(r - cfg.padBottom, 2) === 0;
    const rowPoints: PointRecord[] = [];

    for (let step = 0; step < paddedCols; step++) {
      const c = isLtr ? step : paddedCols - 1 - step;
      const cell = grid[r][c];
      let cellPts: PointRecord[];
      if (isSlipOrFloat(cell.stitch)) {
        cellPts = buildSlipFloatPoints(cell, pitchX, pitchY, depthZ, cfg);
      } else {
        const res = buildLoopPoints(cell, links.get(cellKey(r, c))!, pitchX, pitchY, depthZ, cfg);
        cellPts = res.pts;
        if (res.marker !== null) bobbleMarkers.push(res.marker);
      }
      if (!isLtr) cellPts = [...cellPts].reverse();
      rowPoints.push(...cellPts);
    }

    if (r > 0 && allPoints.length > 0 && rowPoints.length > 0) {
      const prevWasLtr = posMod(r - 1 - cfg.padBottom, 2) === 0;
      const side: "left" | "right" = prevWasLtr ? "right" : "left";
      allPoints.push(
        ...buildSelvedgeTurn(allPoints[allPoints.length - 1], rowPoints[0], {
          side,
          paddedRow: r,
          pitchX,
        }),
      );
    }
    allPoints.push(...rowPoints);
  }

  return packPointRecords(allPoints, {
    origRows: patch.numRows,
    origCols: patch.numCols,
    paddedRows,
    paddedCols,
    padLeft: cfg.padLeft,
    padRight: cfg.padRight,
    padBottom: cfg.padBottom,
    padTop: cfg.padTop,
    pitchX,
    pitchY,
    depthZ,
    yarnRadiusMm,
    bobbleMarkers,
    patchName: patch.name,
    yarnName: yarn.name,
    knittingMode: "flat",
    bottomEdge: "open",
    topEdge: "open",
    crownGather: false,
  });
}
