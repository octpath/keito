/**
 * Variable-count shaping (decreases/increases/eyelets/no-stitch), circular 3D topology,
 * and finished edges (cast-on, bind-off, crown-gather).
 * 1:1 TypeScript port of `src/keito/topology/shaped.py`.
 */

import { posMod } from "../models/color.ts";
import {
  DECREASE_STITCHES,
  ZERO_TO_ONE_INCREASES,
  type BasicStitch,
  type CableDirection,
  type CableLayer,
  getStitchSpec,
} from "../models/jisSymbols.ts";
import {
  computeCableMappings,
  getPatchRow,
  type Patch,
} from "../models/patch.ts";
import { getNormalizedGauge, type YarnConfig } from "../models/yarn.ts";
import {
  type BobbleMarker,
  type PointRecord,
  type TopologyConfig,
  type YarnTopology,
  buildSelvedgeTurn,
  cablePlaneZ,
  isSlipOrFloat,
  layerBias,
  packPointRecords,
} from "./types.ts";

interface LiveNode {
  course: number;
  idx: number;
  patchRow: number;
  patchCol: number;
  isDummy: boolean;
  isPinned: boolean;
  stitch: BasicStitch;
  displaySymbol: string;
  parentIndices: number[];
  parentLayers: (CableLayer | null)[];
  parentSubZ: number[];
  cableLayer: CableLayer | null;
  cableDirection: CableDirection | null;
  cableRaw: string | null;
  cableIsThreeWay: boolean;
  u: number;
  duUnit: number;
  v: number;
}

interface ShapedForwardLink {
  readonly targetCourse: number;
  readonly targetIndices: readonly number[];
  readonly aboveSign: number;
  readonly crossingLayer: CableLayer | null;
  readonly crossingDirection: CableDirection | null;
  readonly crossingRaw: string | null;
  readonly crossingIsThreeWay: boolean;
  readonly isDecreaseParent: boolean;
  readonly decreaseLayer: CableLayer | null;
  readonly decreaseSubZ: number;
}

function stitchSign(stitch: BasicStitch): number {
  return getStitchSpec(stitch).rsSign < 0 ? -1 : 1;
}

function decreaseParentLayers(
  stitch: BasicStitch,
): [readonly CableLayer[], readonly number[]] {
  if (stitch === "k2tog" || stitch === "p2tog") {
    return [["front", "back"], [0.0, 0.0]];
  }
  if (stitch === "skp" || stitch === "ssp") {
    return [["back", "front"], [0.0, 0.0]];
  }
  if (stitch === "cdd" || stitch === "p3tog_c") {
    return [["back", "front", "back"], [-0.05, 0.0, -0.60]];
  }
  if (stitch === "k3tog" || stitch === "p3tog") {
    return [["front", "middle", "back"], [0.0, 0.0, 0.0]];
  }
  if (stitch === "sk2p" || stitch === "sssp") {
    return [["back", "middle", "front"], [0.0, 0.0, 0.0]];
  }
  return [[], []];
}

function firstLiveStitchOfRow(patch: Patch, rowNum: number, fromRight = false): BasicStitch {
  const row = getPatchRow(patch, rowNum);
  const cells = fromRight ? [...row.cells].reverse() : row.cells;
  for (const cell of cells) {
    if (cell.kind === "stitch" && cell.stitch !== ".") {
      return stitchSign(cell.stitch) < 0 ? "p" : "k";
    }
    if (cell.kind === "cable_start") {
      const st = fromRight
        ? cell.cable.rightBundle[cell.cable.rightBundle.length - 1]
        : cell.cable.leftBundle[0];
      return stitchSign(st) < 0 ? "p" : "k";
    }
    if (cell.kind === "increase_start") {
      return stitchSign(cell.stitch) < 0 ? "p" : "k";
    }
  }
  return "k";
}

function dummyBoundaryPattern(patch: Patch, rowNum: number, count: number): BasicStitch[] {
  const row = getPatchRow(patch, rowNum);
  const out: BasicStitch[] = [];
  for (const cell of row.cells) {
    if (cell.kind === "stitch") {
      if (cell.stitch === ".") continue;
      out.push(stitchSign(cell.stitch) < 0 ? "p" : "k");
    } else if (cell.kind === "cable_start") {
      for (const m of computeCableMappings(cell.cable)) {
        out.push(stitchSign(m.stitch) < 0 ? "p" : "k");
      }
    } else if (cell.kind === "increase_start") {
      const st: BasicStitch = stitchSign(cell.stitch) < 0 ? "p" : "k";
      for (let i = 0; i < cell.produce; i++) out.push(st);
    }
  }
  if (out.length === 0) return Array.from({ length: count }, () => "k");
  if (out.length === count) return out;
  if (out.length < count) {
    const tail = out[out.length - 1];
    while (out.length < count) out.push(tail);
    return out;
  }
  return out.slice(0, count);
}

function buildLiveCourses(
  patch: Patch,
  config: TopologyConfig,
): { courses: LiveNode[][]; padL: number; padR: number; padB: number; padT: number } {
  const isCircular = patch.knittingMode === "circular";
  const hasCastOn = patch.bottomEdge === "cast_on";
  const hasBindOff = patch.topEdge === "bind_off";
  const hasCrownGather = isCircular && patch.topEdge === "crown_gather";
  const hasFinishedEdge = hasCastOn || hasBindOff;

  const padL = isCircular || hasFinishedEdge ? 0 : config.padLeft;
  const padR = isCircular || hasFinishedEdge ? 0 : config.padRight;
  const padB = hasCastOn ? 0 : isCircular ? Math.max(1, config.padBottom) : config.padBottom;
  const padT = hasBindOff || hasCrownGather ? 0 : config.padTop;

  const totalRows = patch.numRows + padB + padT;
  const courses: LiveNode[][] = [];

  const row1Consume = Math.max(1, patch.rows[0].consumedCount);
  const topProduce = Math.max(1, patch.rows[patch.rows.length - 1].producedCount);
  const bottomTemplate = dummyBoundaryPattern(patch, 1, row1Consume);
  const topTemplate = dummyBoundaryPattern(patch, patch.numRows, topProduce);

  const rowIsVerticallyAlternating = (rEdge: number, rIn: number): boolean => {
    if (patch.numRows < 2) return false;
    const a = dummyBoundaryPattern(patch, rEdge, 1)[0];
    const b = dummyBoundaryPattern(patch, rIn, 1)[0];
    if (a === b) return false;
    if (patch.numRows >= 3) {
      const rIn2 = rIn + (rIn > rEdge ? 1 : -1);
      const c = dummyBoundaryPattern(patch, rIn2, 1)[0];
      return b !== c;
    }
    return true;
  };

  const flipBottom = rowIsVerticallyAlternating(1, Math.min(2, patch.numRows));
  const flipTop = rowIsVerticallyAlternating(patch.numRows, Math.max(1, patch.numRows - 1));

  const maybeFlip = (st: BasicStitch, doFlip: boolean): BasicStitch => {
    if (!doFlip) return st;
    return st === "k" ? "p" : "k";
  };

  for (let r = 0; r < totalRows; r++) {
    const nodes: LiveNode[] = [];
    const isBottomRing = r === 0;
    const isTopRing = r === totalRows - 1 && padT > 0;

    if (r < padB) {
      const dr = padB - r;
      const doFlip = flipBottom && dr % 2 === 1;
      const leftSt = maybeFlip(bottomTemplate[0], doFlip);
      const rightSt = maybeFlip(bottomTemplate[bottomTemplate.length - 1], doFlip);
      const fullSt: BasicStitch[] = [
        ...Array.from({ length: padL }, () => leftSt),
        ...bottomTemplate.map((s) => maybeFlip(s, doFlip)),
        ...Array.from({ length: padR }, () => rightSt),
      ];
      for (let j = 0; j < fullSt.length; j++) {
        const st = fullSt[j];
        const pinned = isBottomRing || (!isCircular && (j === 0 || j === fullSt.length - 1));
        const parents = r > 0 ? [j] : [];
        nodes.push({
          course: r,
          idx: j,
          patchRow: 0,
          patchCol: 0,
          isDummy: true,
          isPinned: pinned,
          stitch: st,
          displaySymbol: `dummy:${st}`,
          parentIndices: parents,
          parentLayers: parents.length ? [null] : [],
          parentSubZ: parents.length ? [0.0] : [],
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
          u: 0,
          duUnit: 1,
          v: 0,
        });
      }
      courses.push(nodes);
      continue;
    }

    if (r >= padB + patch.numRows) {
      const dr = r - (padB + patch.numRows - 1);
      const doFlip = flipTop && dr % 2 === 1;
      const leftSt = maybeFlip(topTemplate[0], doFlip);
      const rightSt = maybeFlip(topTemplate[topTemplate.length - 1], doFlip);
      const fullSt: BasicStitch[] = [
        ...Array.from({ length: padL }, () => leftSt),
        ...topTemplate.map((s) => maybeFlip(s, doFlip)),
        ...Array.from({ length: padR }, () => rightSt),
      ];
      for (let j = 0; j < fullSt.length; j++) {
        const st = fullSt[j];
        const pinned = isTopRing || (!isCircular && (j === 0 || j === fullSt.length - 1));
        const parents = r > 0 ? [j] : [];
        nodes.push({
          course: r,
          idx: j,
          patchRow: 0,
          patchCol: 0,
          isDummy: true,
          isPinned: pinned,
          stitch: st,
          displaySymbol: `dummy:${st}`,
          parentIndices: parents,
          parentLayers: parents.length ? [null] : [],
          parentSubZ: parents.length ? [0.0] : [],
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
          u: 0,
          duUnit: 1,
          v: 0,
        });
      }
      courses.push(nodes);
      continue;
    }

    const origRowNum = r - padB + 1;
    const origRow = getPatchRow(patch, origRowNum);
    const hasPrev = r > 0;
    let src = 0;

    if (padL > 0) {
      const leftSt = firstLiveStitchOfRow(patch, origRowNum, false);
      for (let kPad = 0; kPad < padL; kPad++) {
        const pinned = kPad === 0;
        const parents = hasPrev ? [src] : [];
        nodes.push({
          course: r,
          idx: nodes.length,
          patchRow: 0,
          patchCol: 0,
          isDummy: true,
          isPinned: pinned,
          stitch: leftSt,
          displaySymbol: `dummy:${leftSt}`,
          parentIndices: parents,
          parentLayers: parents.length ? [null] : [],
          parentSubZ: parents.length ? [0.0] : [],
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
          u: 0,
          duUnit: 1,
          v: 0,
        });
        if (hasPrev) src += 1;
      }
    }

    for (const cell of origRow.cells) {
      if (cell.kind === "cable_continuation" || cell.kind === "increase_continuation") {
        continue;
      }
      if (cell.kind === "cable_start") {
        const w = cell.cable.width;
        const mappings = computeCableMappings(cell.cable);
        const byTgt = new Map(mappings.map((m) => [m.target_offset, m]));
        for (let off = 0; off < w; off++) {
          const m = byTgt.get(off)!;
          const parents = hasPrev ? [src + m.source_offset] : [];
          nodes.push({
            course: r,
            idx: nodes.length,
            patchRow: origRowNum,
            patchCol: cell.col + off,
            isDummy: false,
            isPinned: false,
            stitch: m.stitch,
            displaySymbol: `${cell.cable.raw} [${m.layer}:${m.stitch}]`,
            parentIndices: parents,
            parentLayers: parents.length ? [m.layer] : [],
            parentSubZ: parents.length ? [0.0] : [],
            cableLayer: m.layer,
            cableDirection: cell.cable.direction,
            cableRaw: cell.cable.raw,
            cableIsThreeWay: cell.cable.isThreeWay,
            u: 0,
            duUnit: 1,
            v: 0,
          });
        }
        if (hasPrev) src += w;
        continue;
      }
      if (cell.kind === "increase_start") {
        const nProd = cell.produce;
        const parents = hasPrev ? [src] : [];
        for (let off = 0; off < nProd; off++) {
          nodes.push({
            course: r,
            idx: nodes.length,
            patchRow: origRowNum,
            patchCol: cell.col + off,
            isDummy: false,
            isPinned: false,
            stitch: cell.stitch,
            displaySymbol: `${cell.stitch}[${off + 1}/${nProd}]`,
            parentIndices: [...parents],
            parentLayers: parents.length ? [null] : [],
            parentSubZ: parents.length ? [0.0] : [],
            cableLayer: null,
            cableDirection: null,
            cableRaw: null,
            cableIsThreeWay: false,
            u: 0,
            duUnit: 1,
            v: 0,
          });
        }
        if (hasPrev) src += 1;
        continue;
      }

      // BasicStitchCell
      const st = cell.stitch;
      if (st === ".") continue;

      if (DECREASE_STITCHES.has(st)) {
        const nCons = cell.consume;
        const [layers, subZs] = decreaseParentLayers(st);
        const parents = hasPrev ? Array.from({ length: nCons }, (_, k) => src + k) : [];
        nodes.push({
          course: r,
          idx: nodes.length,
          patchRow: origRowNum,
          patchCol: cell.col,
          isDummy: false,
          isPinned: false,
          stitch: st,
          displaySymbol: st,
          parentIndices: parents,
          parentLayers: parents.length ? [...layers] : [],
          parentSubZ: parents.length ? [...subZs] : [],
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
          u: 0,
          duUnit: 1,
          v: 0,
        });
        if (hasPrev) src += nCons;
        continue;
      }

      if (ZERO_TO_ONE_INCREASES.has(st)) {
        nodes.push({
          course: r,
          idx: nodes.length,
          patchRow: origRowNum,
          patchCol: cell.col,
          isDummy: false,
          isPinned: false,
          stitch: st,
          displaySymbol: st,
          parentIndices: [],
          parentLayers: [],
          parentSubZ: [],
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
          u: 0,
          duUnit: 1,
          v: 0,
        });
        continue;
      }

      const parents = hasPrev ? [src] : [];
      nodes.push({
        course: r,
        idx: nodes.length,
        patchRow: origRowNum,
        patchCol: cell.col,
        isDummy: false,
        isPinned: false,
        stitch: st,
        displaySymbol: st,
        parentIndices: parents,
        parentLayers: parents.length ? [null] : [],
        parentSubZ: parents.length ? [0.0] : [],
        cableLayer: null,
        cableDirection: null,
        cableRaw: null,
        cableIsThreeWay: false,
        u: 0,
        duUnit: 1,
        v: 0,
      });
      if (hasPrev) src += 1;
    }

    if (padR > 0) {
      const rightSt = firstLiveStitchOfRow(patch, origRowNum, true);
      for (let kPad = 0; kPad < padR; kPad++) {
        const pinned = kPad === padR - 1;
        const parents = hasPrev ? [src] : [];
        nodes.push({
          course: r,
          idx: nodes.length,
          patchRow: 0,
          patchCol: 0,
          isDummy: true,
          isPinned: pinned,
          stitch: rightSt,
          displaySymbol: `dummy:${rightSt}`,
          parentIndices: parents,
          parentLayers: parents.length ? [null] : [],
          parentSubZ: parents.length ? [0.0] : [],
          cableLayer: null,
          cableDirection: null,
          cableRaw: null,
          cableIsThreeWay: false,
          u: 0,
          duUnit: 1,
          v: 0,
        });
        if (hasPrev) src += 1;
      }
    }

    if (hasPrev && src !== courses[r - 1].length) {
      throw new Error(
        `Internal stitch graph mismatch on padded row ${r}: consumed ${src} vs prev ${courses[r - 1].length}.`,
      );
    }
    courses.push(nodes);
  }

  return { courses, padL, padR, padB, padT };
}

function linkKey(r: number, idx: number): string {
  return `${r}:${idx}`;
}

function computeShapedForwardLinks(
  courses: readonly LiveNode[][],
): Map<string, ShapedForwardLink> {
  const numRows = courses.length;
  const childrenMap: Array<Map<number, Array<[number, CableLayer | null, number]>>> = Array.from(
    { length: numRows },
    () => new Map(),
  );
  for (let r = 1; r < numRows; r++) {
    for (const child of courses[r]) {
      for (let pPos = 0; pPos < child.parentIndices.length; pPos++) {
        const pIdx = child.parentIndices[pPos];
        const pLayer = pPos < child.parentLayers.length ? child.parentLayers[pPos] : null;
        const pSubZ = pPos < child.parentSubZ.length ? child.parentSubZ[pPos] : 0.0;
        let list = childrenMap[r - 1].get(pIdx);
        if (!list) {
          list = [];
          childrenMap[r - 1].set(pIdx, list);
        }
        list.push([child.idx, pLayer, pSubZ]);
      }
    }
  }

  const links = new Map<string, ShapedForwardLink>();
  for (let r = 0; r < numRows; r++) {
    for (const node of courses[r]) {
      if (isSlipOrFloat(node.stitch)) continue;
      let curR = r;
      let curIdx = node.idx;
      let crossingLayer: CableLayer | null = null;
      let crossingDir: CableDirection | null = null;
      let crossingRaw: string | null = null;
      let crossing3Way = false;
      let broke = false;

      while (curR + 1 < numRows) {
        const outs = childrenMap[curR].get(curIdx);
        if (!outs || outs.length === 0) {
          broke = true;
          break;
        }
        if (outs.length > 1) {
          const tgtIndices = outs.map((o) => o[0]);
          const firstChild = courses[curR + 1][tgtIndices[0]];
          links.set(linkKey(r, node.idx), {
            targetCourse: curR + 1,
            targetIndices: tgtIndices,
            aboveSign: stitchSign(firstChild.stitch),
            crossingLayer,
            crossingDirection: crossingDir,
            crossingRaw,
            crossingIsThreeWay: crossing3Way,
            isDecreaseParent: false,
            decreaseLayer: null,
            decreaseSubZ: 0.0,
          });
          broke = true;
          break;
        }
        const [nxtIdx, pLayer, pSubZ] = outs[0];
        const nxtNode = courses[curR + 1][nxtIdx];
        if (nxtNode.cableLayer !== null && crossingLayer === null) {
          crossingLayer = nxtNode.cableLayer;
          crossingDir = nxtNode.cableDirection;
          crossingRaw = nxtNode.cableRaw;
          crossing3Way = nxtNode.cableIsThreeWay;
        }
        curR = curR + 1;
        curIdx = nxtIdx;
        if (!isSlipOrFloat(nxtNode.stitch)) {
          const isDec = DECREASE_STITCHES.has(nxtNode.stitch);
          links.set(linkKey(r, node.idx), {
            targetCourse: curR,
            targetIndices: [curIdx],
            aboveSign: stitchSign(nxtNode.stitch),
            crossingLayer: isDec ? null : crossingLayer,
            crossingDirection: isDec ? null : crossingDir,
            crossingRaw: isDec ? null : crossingRaw,
            crossingIsThreeWay: isDec ? false : crossing3Way,
            isDecreaseParent: isDec,
            decreaseLayer: isDec ? pLayer : null,
            decreaseSubZ: isDec ? pSubZ : 0.0,
          });
          broke = true;
          break;
        }
      }

      if (!broke) {
        const topSign = stitchSign(node.stitch);
        links.set(linkKey(r, node.idx), {
          targetCourse: curR + 1,
          targetIndices: [],
          aboveSign: topSign,
          crossingLayer,
          crossingDirection: crossingDir,
          crossingRaw,
          crossingIsThreeWay: crossing3Way,
          isDecreaseParent: false,
          decreaseLayer: null,
          decreaseSubZ: 0.0,
        });
      }

      if (!links.has(linkKey(r, node.idx))) {
        const topSign = stitchSign(node.stitch);
        links.set(linkKey(r, node.idx), {
          targetCourse: curR + 1,
          targetIndices: [],
          aboveSign: topSign,
          crossingLayer: null,
          crossingDirection: null,
          crossingRaw: null,
          crossingIsThreeWay: false,
          isDecreaseParent: false,
          decreaseLayer: null,
          decreaseSubZ: 0.0,
        });
      }
    }
  }
  return links;
}

class SurfaceMapper {
  readonly isCircular: boolean;
  readonly crownGather: boolean;
  readonly pitchX: number;
  readonly pitchY: number;
  readonly yarnRadiusMm: number;
  readonly numRows: number;
  readonly radii: Float64Array;
  readonly heights: Float64Array;
  readonly packRatios: Float64Array;

  constructor(options: {
    isCircular: boolean;
    crownGather: boolean;
    courses: readonly LiveNode[][];
    padBottom: number;
    pitchX: number;
    pitchY: number;
    yarnRadiusMm: number;
  }) {
    this.isCircular = options.isCircular;
    this.crownGather = options.crownGather;
    this.pitchX = options.pitchX;
    this.pitchY = options.pitchY;
    this.yarnRadiusMm = options.yarnRadiusMm;
    this.numRows = options.courses.length;

    if (!this.isCircular) {
      this.radii = new Float64Array(this.numRows + 1);
      this.heights = new Float64Array(this.numRows + 1);
      this.packRatios = new Float64Array(this.numRows + 1);
      for (let i = 0; i <= this.numRows; i++) {
        this.heights[i] = i * this.pitchY;
        this.packRatios[i] = 1.0;
      }
      return;
    }

    const courses = options.courses;
    const nTop = Math.max(1, courses[this.numRows - 1].length);
    const rApex = Math.max(2.15 * this.yarnRadiusMm, 0.075 * nTop * this.yarnRadiusMm);
    const rawR = new Float64Array(this.numRows);
    for (let r = 0; r < this.numRows; r++) {
      rawR[r] = Math.max((courses[r].length * this.pitchX) / (2.0 * Math.PI), rApex);
    }

    const smoothR = new Float64Array(rawR);
    for (let r = 1; r < this.numRows - 1; r++) {
      smoothR[r] = 0.20 * rawR[r - 1] + 0.60 * rawR[r] + 0.20 * rawR[r + 1];
    }

    let topExtR: number;
    if (this.crownGather && this.numRows >= 2) {
      const rTopRow = this.numRows - 1;
      const rCoreStart = Math.min(options.padBottom, rTopRow);
      let rBody = smoothR[rCoreStart];
      for (let r = rCoreStart + 1; r < this.numRows; r++) {
        if (smoothR[r] > rBody) rBody = smoothR[r];
      }
      const drNeeded = Math.max(0.0, smoothR[rTopRow] - rApex);
      if (drNeeded > 0.35 * this.pitchY) {
        const kDome = Math.max(4, Math.ceil((1.35 * (rBody - rApex)) / Math.max(this.pitchY, 1e-6)));
        let domeStart = Math.max(rCoreStart + 1, rTopRow - kDome);
        if (domeStart >= rTopRow) domeStart = Math.max(0, rTopRow - 1);
        const rStart = smoothR[domeStart];
        const denom = Math.max(1, rTopRow + 1 - domeStart);
        for (let r = domeStart; r < this.numRows; r++) {
          const t = (r - domeStart) / denom;
          const rEnv = rApex + (rStart - rApex) * Math.cos(0.5 * Math.PI * Math.pow(t, 1.12));
          smoothR[r] = Math.min(smoothR[r], Math.max(rApex, rEnv));
        }
      }
      topExtR = Math.min(smoothR[this.numRows - 1], rApex);
    } else {
      topExtR = smoothR[this.numRows - 1];
    }

    this.radii = new Float64Array(this.numRows + 1);
    this.radii.set(smoothR);
    this.radii[this.numRows] = topExtR;

    this.packRatios = new Float64Array(this.numRows + 1);
    for (let r = 0; r < this.numRows; r++) {
      const natC = Math.max(courses[r].length * this.pitchX, 1e-6);
      this.packRatios[r] = Math.min(1.0, (2.0 * Math.PI * this.radii[r]) / natC);
    }
    this.packRatios[this.numRows] = Math.min(
      1.0,
      (2.0 * Math.PI * this.radii[this.numRows]) / Math.max(nTop * this.pitchX, 1e-6),
    );

    this.heights = new Float64Array(this.numRows + 1);
    for (let r = 1; r <= this.numRows; r++) {
      const dr = this.radii[r] - this.radii[r - 1];
      const dy = Math.sqrt(
        Math.max(this.pitchY * this.pitchY - 0.88 * dr * dr, Math.pow(0.32 * this.pitchY, 2)),
      );
      this.heights[r] = this.heights[r - 1] + dy;
    }
  }

  assignNodeCoords(courses: LiveNode[][]): void {
    if (!this.isCircular) {
      for (let r = 0; r < courses.length; r++) {
        const row = courses[r];
        const nR = row.length;
        for (let j = 0; j < nR; j++) {
          row[j].u = (j - 0.5 * (nR - 1)) * this.pitchX;
          row[j].duUnit = this.pitchX;
          row[j].v = r;
        }
      }
      return;
    }
    for (let r = 0; r < courses.length; r++) {
      const row = courses[r];
      const nR = row.length;
      const dtheta = (2.0 * Math.PI) / Math.max(1, nR);
      for (let j = 0; j < nR; j++) {
        row[j].u = 2.0 * Math.PI * ((j + 0.5) / Math.max(1, nR) - 0.5);
        row[j].duUnit = dtheta;
        row[j].v = r;
      }
    }
  }

  packRatioAtV(v: number): number {
    if (!this.isCircular) return 1.0;
    const clamped = Math.min(Math.max(v, 0.0), this.numRows);
    const i0 = Math.floor(clamped);
    const i1 = Math.min(this.numRows, i0 + 1);
    const t = clamped - i0;
    return (1.0 - t) * this.packRatios[i0] + t * this.packRatios[i1];
  }

  deltaU(uFrom: number, uTo: number): number {
    const diff = uTo - uFrom;
    if (this.isCircular) {
      return posMod(diff + Math.PI, 2.0 * Math.PI) - Math.PI;
    }
    return diff;
  }

  private evalRYSlope(v: number): [number, number, number, number] {
    const n = this.numRows;
    if (v <= 0.0) {
      const r0 = this.radii[0];
      const r1 = this.radii[Math.min(1, n)];
      const y0 = this.heights[0];
      const y1 = this.heights[Math.min(1, n)];
      const dr = r1 - r0;
      const dy = Math.max(y1 - y0, 1e-6);
      return [Math.max(0.6 * this.yarnRadiusMm, r0 + v * dr), y0 + v * dy, dr, dy];
    }
    if (v >= n) {
      const r0 = this.radii[Math.max(0, n - 1)];
      const r1 = this.radii[n];
      const y0 = this.heights[Math.max(0, n - 1)];
      const y1 = this.heights[n];
      const dr = r1 - r0;
      const dy = Math.max(y1 - y0, 1e-6);
      const dv = v - n;
      return [Math.max(0.6 * this.yarnRadiusMm, r1 + dv * dr), y1 + dv * dy, dr, dy];
    }
    const i0 = Math.floor(v);
    const i1 = Math.min(n, i0 + 1);
    const t = v - i0;
    const rad = (1.0 - t) * this.radii[i0] + t * this.radii[i1];
    const yVal = (1.0 - t) * this.heights[i0] + t * this.heights[i1];

    const lo = Math.max(0, i0 - 1);
    const hi = Math.min(n, i1 + 1);
    const span = Math.max(1, hi - lo);
    const dr = (this.radii[hi] - this.radii[lo]) / span;
    const dy = Math.max((this.heights[hi] - this.heights[lo]) / span, 1e-6);
    return [rad, yVal, dr, dy];
  }

  toXyz(u: number, v: number, n: number): [number, number, number] {
    if (!this.isCircular) {
      return [u, v * this.pitchY, n];
    }
    const [rad, yVal, dr, dy] = this.evalRYSlope(v);
    const ds = Math.hypot(dr, dy);
    const tR = dr / ds;
    const tY = dy / ds;
    const nR = tY;
    const nY = -tR;

    let pleat = 0.0;
    if (this.crownGather) {
      const pack = this.packRatioAtV(v);
      if (pack < 0.78) {
        const taper =
          Math.min(1.0, (0.78 - pack) / 0.45) *
          Math.min(1.0, rad / (3.0 * this.yarnRadiusMm));
        pleat = 0.55 * this.yarnRadiusMm * taper * Math.sin(6.0 * u);
      }
    }

    const rTotal = Math.max(0.45 * this.yarnRadiusMm, rad + (n + pleat) * nR);
    return [
      rTotal * Math.sin(u),
      yVal + (n + pleat) * nY,
      rTotal * Math.cos(u),
    ];
  }
}

export function generateShapedOrCircularTopology(
  patch: Patch,
  yarn: YarnConfig,
  config: TopologyConfig,
): YarnTopology {
  const ng = getNormalizedGauge(yarn);
  const pitchX = ng.stitch_width_mm;
  const pitchY = ng.stitch_height_mm;
  const yarnRadiusMm = yarn.thickness.radius_mm;
  const depthZ = config.depthZRadiusScale * yarnRadiusMm;
  const isCircular = patch.knittingMode === "circular";
  const hasCastOn = patch.bottomEdge === "cast_on";
  const hasBindOff = patch.topEdge === "bind_off";
  const crownGather = patch.topEdge === "crown_gather" && isCircular;

  const { courses, padL, padR, padB, padT } = buildLiveCourses(patch, config);
  const paddedRows = courses.length;
  let paddedCols = 0;
  for (const row of courses) {
    if (row.length > paddedCols) paddedCols = row.length;
  }
  const links = computeShapedForwardLinks(courses);

  const mapper = new SurfaceMapper({
    isCircular,
    crownGather,
    courses,
    padBottom: padB,
    pitchX,
    pitchY,
    yarnRadiusMm,
  });
  mapper.assignNodeCoords(courses);

  const allPoints: PointRecord[] = [];
  const bobbleMarkers: BobbleMarker[] = [];

  const emitLoopForNode = (node: LiveNode, link: ShapedForwardLink): PointRecord[] => {
    const uBase = node.u;
    const vBase = node.v;
    const duB = node.duUnit;

    let uTop: number;
    let vTop: number;
    let duT: number;
    let uTopLeft: number;
    let uTopRight: number;

    if (link.targetIndices.length === 1) {
      const tgt = courses[link.targetCourse][link.targetIndices[0]];
      uTop = uBase + mapper.deltaU(uBase, tgt.u);
      vTop = tgt.v;
      duT = tgt.duUnit;
      uTopLeft = uTop;
      uTopRight = uTop;
    } else if (link.targetIndices.length > 1) {
      const tFirst = courses[link.targetCourse][link.targetIndices[0]];
      const tLast = courses[link.targetCourse][link.targetIndices[link.targetIndices.length - 1]];
      uTopLeft = uBase + mapper.deltaU(uBase, tFirst.u);
      uTopRight = uBase + mapper.deltaU(uBase, tLast.u);
      uTop = 0.5 * (uTopLeft + uTopRight);
      vTop = 0.5 * (tFirst.v + tLast.v);
      duT = 0.5 * (tFirst.duUnit + tLast.duUnit);
    } else {
      uTop = uBase;
      uTopLeft = uBase;
      uTopRight = uBase;
      vTop = vBase + 1.0;
      duT = duB;
    }

    const s = stitchSign(node.stitch);
    const sTop = link.aboveSign;
    const baseBias = layerBias(node.cableLayer, depthZ, config);
    const topBias = layerBias(link.crossingLayer, depthZ, config);

    const zFoot = -s * depthZ + baseBias;
    const zLeg = s * depthZ + baseBias;
    const zShoulder = sTop * depthZ + topBias;
    const zCrown = -sTop * depthZ + topBias;

    const wSinkerB = 0.44 * duB;
    const wNeckB = 0.155 * duB;
    const wMidB = 0.235 * duB;
    const wHeadT = 0.32 * duT;
    const wCrownT = 0.29 * duT;

    const mk = (
      uVal: number,
      vVal: number,
      nVal: number,
      opts: {
        kind?: string;
        symbol?: string;
        layer?: CableLayer | null;
        direction?: CableDirection | null;
      } = {},
    ): PointRecord => {
      const [x, y, z] = mapper.toXyz(uVal, vVal, nVal);
      return {
        x,
        y,
        z,
        isDummy: node.isDummy,
        isPinned: node.isPinned,
        paddedRow: node.course,
        paddedCol: node.idx,
        patchRow: node.patchRow,
        patchCol: node.patchCol,
        symbol: opts.symbol ?? node.displaySymbol,
        pointKind: opts.kind ?? "stitch",
        cableLayer: opts.layer !== undefined ? opts.layer : node.cableLayer,
        cableDirection: opts.direction !== undefined ? opts.direction : node.cableDirection,
      };
    };

    const isYo = node.stitch === "yo";
    const isBarInc =
      node.stitch === "m1r" ||
      node.stitch === "m1l" ||
      node.stitch === "m1rp" ||
      node.stitch === "m1lp" ||
      node.stitch === "m1_loop";
    const isTwisted = node.stitch === "kt" || node.stitch === "pt" || isBarInc;
    const isCable = link.crossingLayer !== null;
    const isDecParent = link.isDecreaseParent && link.decreaseLayer !== null;
    const isBobble = node.stitch === "mb";

    if (isYo && !isCable && !isDecParent) {
      const vMid = 0.5 * (vBase + 0.14 + vTop - 0.14);
      const uMid = 0.5 * (uBase + uTop);
      return [
        mk(uBase - wSinkerB, vBase - 0.06, 0.25 * zLeg, { kind: "eyelet" }),
        mk(uBase - 0.34 * duB, vBase + 0.14, 0.75 * zLeg, { kind: "eyelet" }),
        mk(uMid - 0.36 * duB, vMid, zLeg, { kind: "eyelet" }),
        mk(uTopLeft - wHeadT, vTop - 0.14, zShoulder, { kind: "eyelet" }),
        mk(uTopLeft - wCrownT, vTop + 0.18, zCrown, { kind: "eyelet" }),
        mk(uTop, vTop + 0.28, zCrown, { kind: "eyelet" }),
        mk(uTopRight + wCrownT, vTop + 0.18, zCrown, { kind: "eyelet" }),
        mk(uTopRight + wHeadT, vTop - 0.14, zShoulder, { kind: "eyelet" }),
        mk(uMid + 0.36 * duB, vMid, zLeg, { kind: "eyelet" }),
        mk(uBase + 0.34 * duB, vBase + 0.14, 0.75 * zLeg, { kind: "eyelet" }),
        mk(uBase + wSinkerB, vBase - 0.06, 0.25 * zLeg, { kind: "eyelet" }),
      ];
    }

    const vFootDip = isBarInc ? -0.26 : -0.16;
    const pts: PointRecord[] = [
      mk(uBase - wSinkerB, vBase + vFootDip, zFoot),
      mk(uBase - wNeckB, vBase - 0.12, zFoot),
      mk(uBase - wNeckB, vBase + 0.14, zLeg),
    ];

    if (isDecParent && link.decreaseLayer !== null) {
      let decLegShift: number;
      let decCrownShift: number;
      let decKind: string;
      if (link.decreaseLayer === "front") {
        decLegShift = 0.85 * depthZ;
        decCrownShift = 0.28 * depthZ;
        decKind = "decrease_front";
      } else if (link.decreaseLayer === "middle") {
        decLegShift = 0.0;
        decCrownShift = -0.08 * depthZ;
        decKind = "decrease_mid";
      } else {
        decLegShift = -0.85 * depthZ + link.decreaseSubZ * depthZ;
        decCrownShift = -0.30 * depthZ + 0.85 * link.decreaseSubZ * depthZ;
        decKind = "decrease_back";
      }
      const decLayer = link.decreaseLayer;
      const vMid = 0.5 * (vBase + 0.14 + vTop - 0.14);
      const uMid = 0.5 * (uBase + uTop);
      const zDecMid = zLeg + decLegShift;
      const zDecSh = zShoulder + 0.55 * decLegShift;
      const zDecCr = zCrown + decCrownShift;

      pts.push(
        mk(uMid - wMidB, vMid, zDecMid, { kind: decKind, layer: decLayer }),
        mk(uTop - wHeadT, vTop - 0.14, zDecSh, { kind: decKind, layer: decLayer }),
        mk(uTop - wCrownT, vTop + 0.18, zDecCr, { kind: decKind, layer: decLayer }),
        mk(uTop, vTop + 0.28, zDecCr, { kind: decKind, layer: decLayer }),
        mk(uTop + wCrownT, vTop + 0.18, zDecCr, { kind: decKind, layer: decLayer }),
        mk(uTop + wHeadT, vTop - 0.14, zDecSh, { kind: decKind, layer: decLayer }),
        mk(uMid + wMidB, vMid, zDecMid, { kind: decKind, layer: decLayer }),
      );
    } else if (isTwisted && !isCable) {
      const vTwist = vBase + 0.36;
      const zTwistBase = 0.65 * zLeg + 0.35 * zShoulder;
      const twistDir = node.stitch === "m1l" || node.stitch === "m1lp" ? -1.0 : 1.0;
      const dzTwist = twistDir * config.twistZScale * depthZ;
      pts.push(
        mk(uBase, vTwist, zTwistBase + dzTwist),
        mk(uTopRight + wHeadT, vTop - 0.14, zShoulder),
        mk(uTopRight + wCrownT, vTop + 0.18, zCrown),
        mk(uTop, vTop + 0.28, zCrown),
        mk(uTopLeft - wCrownT, vTop + 0.18, zCrown),
        mk(uTopLeft - wHeadT, vTop - 0.14, zShoulder),
        mk(uBase, vTwist, zTwistBase - dzTwist),
      );
    } else if (isCable && link.crossingLayer !== null) {
      const zPlane = cablePlaneZ(link.crossingLayer, depthZ, config, link.crossingIsThreeWay);
      const crossSym = `${link.crossingRaw} [${link.crossingLayer}:cross]`;
      const uSpan = Math.abs(uTop - uBase) / Math.max(duB, 1e-6);
      const subSteps = Math.max(1, Math.round(uSpan));
      const vEnter = vBase + 0.36;
      const vExit = vTop - 0.25;
      const vShLead = vTop - 0.19;

      const cspan = (u0: number, v0: number, u1: number, v1: number): PointRecord[] => {
        const res: PointRecord[] = [];
        for (let t = 0; t <= subSteps; t++) {
          res.push(
            mk(u0 + (t / subSteps) * (u1 - u0), v0 + (t / subSteps) * (v1 - v0), zPlane, {
              kind: "cable_cross",
              symbol: crossSym,
              layer: link.crossingLayer,
              direction: link.crossingDirection,
            }),
          );
        }
        return res;
      };

      pts.push(mk(uBase - 0.17 * duB, vBase + 0.28, zLeg));
      pts.push(...cspan(uBase - 0.18 * duB, vEnter, uTopLeft - 0.31 * duT, vExit));
      pts.push(
        mk(uTopLeft - wHeadT, vShLead, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(uTopLeft - wHeadT, vTop - 0.14, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(uTopLeft - wCrownT, vTop + 0.18, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(uTop, vTop + 0.28, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(uTopRight + wCrownT, vTop + 0.18, zCrown, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(uTopRight + wHeadT, vTop - 0.14, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
        mk(uTopRight + wHeadT, vShLead, zShoulder, {
          layer: link.crossingLayer,
          direction: link.crossingDirection,
        }),
      );
      pts.push(...cspan(uTopRight + 0.31 * duT, vExit, uBase + 0.18 * duB, vEnter));
      pts.push(mk(uBase + 0.17 * duB, vBase + 0.28, zLeg));
    } else {
      const vMid = 0.5 * (vBase + 0.14 + vTop - 0.14);
      const uMid = 0.5 * (uBase + uTop);
      if (isBobble) {
        const zBobble = config.bobbleZScale * depthZ;
        const [bx, by, bz] = mapper.toXyz(uMid, vMid, zBobble);
        bobbleMarkers.push({
          patchRow: node.patchRow,
          patchCol: node.patchCol,
          paddedRow: node.course,
          paddedCol: node.idx,
          positionMm: [bx, by, bz],
        });
        pts.push(
          mk(uMid - 0.22 * duB, vMid, zBobble, { kind: "bobble" }),
          mk(uTopLeft - wHeadT, vTop - 0.14, zShoulder),
          mk(uTopLeft - wCrownT, vTop + 0.18, zCrown),
          mk(uTop, vTop + 0.28, zCrown),
          mk(uTopRight + wCrownT, vTop + 0.18, zCrown),
          mk(uTopRight + wHeadT, vTop - 0.14, zShoulder),
          mk(uMid + 0.22 * duB, vMid, zBobble, { kind: "bobble" }),
        );
      } else {
        const zMid = s === sTop ? 1.08 * zLeg : zLeg;
        pts.push(
          mk(uMid - wMidB, vMid, zMid),
          mk(uTopLeft - wHeadT, vTop - 0.14, zShoulder),
          mk(uTopLeft - wCrownT, vTop + 0.18, zCrown),
          mk(uTop, vTop + 0.28, zCrown),
          mk(uTopRight + wCrownT, vTop + 0.18, zCrown),
          mk(uTopRight + wHeadT, vTop - 0.14, zShoulder),
          mk(uMid + wMidB, vMid, zMid),
        );
      }
    }

    pts.push(
      mk(uBase + wNeckB, vBase + 0.14, zLeg),
      mk(uBase + wNeckB, vBase - 0.12, zFoot),
      mk(uBase + wSinkerB, vBase + vFootDip, zFoot),
    );
    return pts;
  };

  const emitFloatForNode = (node: LiveNode): PointRecord[] => {
    const isFront = node.stitch === "fl";
    const zFloat = (isFront ? 1.0 : -1.0) * config.slipFloatZScale * depthZ;
    const sideTag = isFront ? "front-float" : "float";
    const outF: PointRecord[] = [];
    for (const duFac of [-0.42, 0.0, 0.42]) {
      const [x, y, z] = mapper.toXyz(node.u + duFac * node.duUnit, node.v - 0.15, zFloat);
      outF.push({
        x,
        y,
        z,
        isDummy: node.isDummy,
        isPinned: node.isPinned,
        paddedRow: node.course,
        paddedCol: node.idx,
        patchRow: node.patchRow,
        patchCol: node.patchCol,
        symbol: `${node.displaySymbol} (${sideTag})`,
        pointKind: "float",
        cableLayer: node.cableLayer,
        cableDirection: node.cableDirection,
      });
    }
    return outF;
  };

  const emitCastOnEdge = (row0Nodes: readonly LiveNode[]): PointRecord[] => {
    if (row0Nodes.length === 0) return [];
    const coPts: PointRecord[] = [];
    const coLtr = isCircular;
    const d = coLtr ? 1.0 : -1.0;
    const orderedCo = coLtr ? row0Nodes : [...row0Nodes].reverse();
    const nCoStitches = orderedCo.length;
    const vCo = -0.40;
    const nCo = 0.88 * depthZ;

    for (let stepCo = 0; stepCo < nCoStitches; stepCo++) {
      const node = orderedCo[stepCo];
      const u = node.u;
      const du = node.duUnit;
      const s = stitchSign(node.stitch);
      const isFirstFlat = !coLtr && stepCo === 0;
      const isLastFlat = !coLtr && stepCo === nCoStitches - 1;

      const entryU = u - (isFirstFlat ? 0.30 : 0.44) * d * du;
      const entryV = isFirstFlat ? -0.38 : vCo;
      const entryN = isFirstFlat ? 0.62 * depthZ : nCo;
      const shOut = isLastFlat ? 0.29 : 0.31;

      const unitSpecs: Array<[number, number, number]> = [
        [entryU, entryV, entryN],
        [u + 0.18 * d * du, vCo, nCo],
        [u + shOut * d * du, -0.14, +0.85 * s * depthZ],
        [u + 0.28 * d * du, +0.10, -0.85 * s * depthZ],
        [u, +0.18, -0.95 * s * depthZ],
        [u - 0.28 * d * du, +0.10, -0.85 * s * depthZ],
        [u - 0.31 * d * du, -0.14, +0.85 * s * depthZ],
        [u - 0.18 * d * du, vCo, -nCo],
      ];
      if (isLastFlat) {
        unitSpecs.push([u + 0.26 * d * du, vCo, -0.85 * depthZ]);
      } else {
        unitSpecs.push([u + 0.26 * d * du, vCo, -nCo]);
        unitSpecs.push([u + 0.42 * d * du, vCo - 0.05, 0.0]);
      }

      for (const [uV, vV, nV] of unitSpecs) {
        const [cx, cy, cz] = mapper.toXyz(uV, vV, nV);
        coPts.push({
          x: cx,
          y: cy,
          z: cz,
          isDummy: false,
          isPinned: false,
          paddedRow: -1,
          paddedCol: node.idx,
          patchRow: 1,
          patchCol: node.patchCol,
          symbol: `cast_on:${node.stitch}`,
          pointKind: "cast_on",
          cableLayer: null,
          cableDirection: null,
        });
      }
    }

    const firstNode = row0Nodes[0];
    const s0 = stitchSign(firstNode.stitch);
    if (isCircular) {
      const [jx, jy, jz] = mapper.toXyz(Math.PI, -0.26, -1.25 * depthZ);
      coPts.push({
        x: jx,
        y: jy,
        z: jz,
        isDummy: false,
        isPinned: false,
        paddedRow: -1,
        paddedCol: -1,
        patchRow: 1,
        patchCol: 0,
        symbol: "cast_on_join",
        pointKind: "cast_on_join",
        cableLayer: null,
        cableDirection: null,
      });
    } else {
      const joinN = s0 > 0.0 ? -0.90 * depthZ : -0.35 * depthZ;
      const [tx, ty, tz] = mapper.toXyz(
        firstNode.u - 0.41 * firstNode.duUnit,
        -0.33,
        joinN,
      );
      coPts.push({
        x: tx,
        y: ty,
        z: tz,
        isDummy: false,
        isPinned: false,
        paddedRow: -1,
        paddedCol: -1,
        patchRow: 1,
        patchCol: firstNode.patchCol,
        symbol: "cast_on_join",
        pointKind: "cast_on_join",
        cableLayer: null,
        cableDirection: null,
      });
    }
    return coPts;
  };

  const emitBindOffEdge = (
    topNodes: readonly LiveNode[],
    lastRowWasLtr: boolean,
  ): PointRecord[] => {
    if (topNodes.length === 0) return [];
    const boPts: PointRecord[] = [];
    const vBase = topNodes[0].v;
    const vTop = vBase + 1.0;
    const vBo = vTop + 0.46;
    const nBo = 0.96 * depthZ;

    const boLtr = isCircular ? true : !lastRowWasLtr;
    const d = boLtr ? 1.0 : -1.0;
    const orderedBo = boLtr ? topNodes : [...topNodes].reverse();
    const startNode = orderedBo[0];

    if (isCircular) {
      for (const [vStep, nStep] of [
        [vBase + 0.32, -1.25 * depthZ],
        [vTop - 0.18, -1.15 * depthZ],
      ] as const) {
        const [bx, by, bz] = mapper.toXyz(Math.PI, vStep, nStep);
        boPts.push({
          x: bx,
          y: by,
          z: bz,
          isDummy: false,
          isPinned: false,
          paddedRow: paddedRows,
          paddedCol: -1,
          patchRow: patch.numRows,
          patchCol: 0,
          symbol: "bor_step",
          pointKind: "bor_step",
          cableLayer: null,
          cableDirection: null,
        });
      }
    } else {
      const sideTag = boLtr ? "left" : "right";
      const sStart = stitchSign(startNode.stitch);
      const edgeU = startNode.u - 0.36 * d * startNode.duUnit;
      for (const [vTurn, nTurn] of [
        [vBase + 0.38, -sStart * depthZ],
        [vTop - 0.08, -sStart * depthZ],
      ] as const) {
        const [tx, ty, tz] = mapper.toXyz(edgeU, vTurn, nTurn);
        boPts.push({
          x: tx,
          y: ty,
          z: tz,
          isDummy: false,
          isPinned: false,
          paddedRow: paddedRows,
          paddedCol: -1,
          patchRow: patch.numRows,
          patchCol: startNode.patchCol,
          symbol: `selvedge (${sideTag})`,
          pointKind: "selvedge",
          cableLayer: null,
          cableDirection: null,
        });
      }
    }

    const nStitches = orderedBo.length;
    for (let stepIdx = 0; stepIdx < nStitches; stepIdx++) {
      const node = orderedBo[stepIdx];
      const u = node.u;
      const du = node.duUnit;
      const uNext = u + d * du;
      const s = stitchSign(node.stitch);
      const sNext =
        isCircular || stepIdx + 1 < nStitches
          ? stitchSign(orderedBo[(stepIdx + 1) % nStitches].stitch)
          : s;
      const zK = 0.42 * s * depthZ;
      const zN = 0.42 * sNext * depthZ;
      const zMid = 0.5 * (zK + zN);
      const isLastFlat = !isCircular && stepIdx === nStitches - 1;
      const isFirstFlat = !isCircular && stepIdx === 0;
      const entryU = u - (isFirstFlat ? 0.46 : 0.30) * d * du;
      const crestU0 = isFirstFlat ? u - 0.44 * d * du : u + 0.04 * d * du;
      const linkSpecs: Array<[number, number, number]> = isLastFlat
        ? [
            [entryU, vTop - 0.04, -s * depthZ],
            [u - 0.145 * d * du, vTop - 0.04, -s * depthZ],
            [u - 0.145 * d * du, vTop + 0.16, +s * depthZ],
            [u - 0.11 * d * du, vBo - 0.02, zK],
            [u + 0.06 * d * du, vBo + 0.22, zK + 0.58 * depthZ],
            [u + 0.44 * d * du, vBo + 0.22, zK + 0.72 * depthZ],
            [u + 0.54 * d * du, vBo + 0.20, zK],
            [u + 0.44 * d * du, vBo + 0.22, zK - 0.72 * depthZ],
            [u + 0.08 * d * du, vBo + 0.20, zK - 0.56 * depthZ],
            [u + 0.11 * d * du, vBo - 0.02, zK],
            [u + 0.145 * d * du, vTop + 0.16, +s * depthZ],
            [u + 0.145 * d * du, vTop - 0.04, -s * depthZ],
            [u - 0.16 * d * du, vTop - 0.22, -1.50 * depthZ],
          ]
        : [
            [entryU, vTop - 0.04, -s * depthZ],
            [u - 0.145 * d * du, vTop - 0.04, -s * depthZ],
            [u - 0.145 * d * du, vTop + 0.16, +s * depthZ],
            [u - (isFirstFlat ? 0.24 : 0.11) * d * du, vBo - 0.02, zK],
            [crestU0, vBo + 0.20, zK + 0.58 * depthZ],
            [u + 0.30 * d * du, vBo + 0.16, zMid + nBo],
            [uNext - 0.10 * d * du, vBo + 0.00, zN + nBo],
            [uNext + 0.20 * d * du, vBo - 0.02, zN + 0.80 * depthZ],
            [uNext + 0.27 * d * du, vBo - 0.02, zN],
            [uNext + 0.20 * d * du, vBo - 0.02, zN - 0.80 * depthZ],
            [uNext - 0.10 * d * du, vBo + 0.00, zN - nBo],
            [u + 0.30 * d * du, vBo + 0.16, zMid - nBo],
            [u + 0.12 * d * du, vBo + 0.18, zK - 0.56 * depthZ],
            [u + 0.12 * d * du, vBo - 0.02, zK],
            [u + 0.145 * d * du, vTop + 0.16, +s * depthZ],
            [u + 0.145 * d * du, vTop - 0.04, -s * depthZ],
            [u + 0.30 * d * du, vTop - 0.04, -s * depthZ],
          ];
      for (const [uV, vV, nV] of linkSpecs) {
        const [bx, by, bz] = mapper.toXyz(uV, vV, nV);
        boPts.push({
          x: bx,
          y: by,
          z: bz,
          isDummy: false,
          isPinned: false,
          paddedRow: paddedRows,
          paddedCol: node.idx,
          patchRow: patch.numRows,
          patchCol: node.patchCol,
          symbol: `bind_off:${node.stitch}`,
          pointKind: "bind_off",
          cableLayer: null,
          cableDirection: null,
        });
      }
    }
    return boPts;
  };

  if (hasCastOn && paddedRows > 0) {
    allPoints.push(...emitCastOnEdge(courses[0]));
  }

  let lastRowLtr = true;
  for (let r = 0; r < paddedRows; r++) {
    const rowNodes = courses[r];
    const isLtr = isCircular ? true : posMod(r - padB, 2) === 0;
    lastRowLtr = isLtr;
    const ordered = isLtr ? rowNodes : [...rowNodes].reverse();

    const rowPoints: PointRecord[] = [];
    for (const node of ordered) {
      let cPts = isSlipOrFloat(node.stitch)
        ? emitFloatForNode(node)
        : emitLoopForNode(node, links.get(linkKey(r, node.idx))!);
      if (!isLtr) cPts = [...cPts].reverse();
      rowPoints.push(...cPts);
    }

    if (r > 0 && allPoints.length > 0 && rowPoints.length > 0) {
      if (!isCircular) {
        const prevWasLtr = posMod(r - 1 - padB, 2) === 0;
        const side: "left" | "right" = prevWasLtr ? "right" : "left";
        const selvDummy =
          padL > 0 ||
          padR > 0 ||
          (padB > 0 && r <= padB) ||
          (padT > 0 && r >= padB + patch.numRows);
        const selvPinned =
          padL > 0 ||
          padR > 0 ||
          (padB > 0 && r === 1) ||
          (padT > 0 && r === paddedRows - 1);
        const selvPatchRow = !selvDummy ? r - padB + 1 : 0;
        const selvPatchCol = !selvDummy ? (side === "right" ? patch.numCols : 1) : 0;
        allPoints.push(
          ...buildSelvedgeTurn(allPoints[allPoints.length - 1], rowPoints[0], {
            side,
            paddedRow: r,
            pitchX,
            isDummy: selvDummy,
            isPinned: selvPinned,
            patchRow: selvPatchRow,
            patchCol: selvPatchCol,
          }),
        );
      } else {
        const isBorDummy =
          (padB > 0 && r <= padB) || (padT > 0 && r >= padB + patch.numRows);
        const isBorPinned =
          (padB > 0 && r === 1) || (padT > 0 && r === paddedRows - 1);
        const borPatchRow = !isBorDummy ? r - padB + 1 : 0;
        for (const vStep of [r - 1 + 0.12, r - 1 + 0.56]) {
          const [bx, by, bz] = mapper.toXyz(Math.PI, vStep, -1.55 * depthZ);
          allPoints.push({
            x: bx,
            y: by,
            z: bz,
            isDummy: isBorDummy,
            isPinned: isBorPinned,
            paddedRow: r,
            paddedCol: -1,
            patchRow: borPatchRow,
            patchCol: 0,
            symbol: "bor_step",
            pointKind: "bor_step",
            cableLayer: null,
            cableDirection: null,
          });
        }
      }
    }
    allPoints.push(...rowPoints);
  }

  if (hasBindOff && paddedRows > 0) {
    allPoints.push(...emitBindOffEdge(courses[paddedRows - 1], lastRowLtr));
  }

  if (crownGather && paddedRows > 0) {
    const topNodes = courses[paddedRows - 1];
    if (topNodes.length > 0) {
      const firstNode = topNodes[0];
      for (const [vLead, nLead] of [
        [firstNode.v + 0.25, -1.20 * depthZ],
        [firstNode.v + 0.62, -0.80 * depthZ],
      ] as const) {
        const [lx, ly, lz] = mapper.toXyz(Math.PI, vLead, nLead);
        allPoints.push({
          x: lx,
          y: ly,
          z: lz,
          isDummy: false,
          isPinned: false,
          paddedRow: paddedRows - 1,
          paddedCol: -2,
          patchRow: patch.numRows,
          patchCol: firstNode.patchCol,
          symbol: "crown_gather_lead",
          pointKind: "crown_gather_lead",
          cableLayer: null,
          cableDirection: null,
        });
      }
      for (const node of topNodes) {
        const [rx, ry, rz] = mapper.toXyz(node.u, node.v + 0.92, -0.15 * depthZ);
        allPoints.push({
          x: rx,
          y: ry,
          z: rz,
          isDummy: false,
          isPinned: false,
          paddedRow: paddedRows - 1,
          paddedCol: node.idx,
          patchRow: patch.numRows,
          patchCol: node.patchCol,
          symbol: "crown_gather",
          pointKind: "crown_gather",
          cableLayer: null,
          cableDirection: null,
        });
      }
    }
  }

  return packPointRecords(allPoints, {
    origRows: patch.numRows,
    origCols: patch.numCols,
    paddedRows,
    paddedCols,
    padLeft: padL,
    padRight: padR,
    padBottom: padB,
    padTop: padT,
    pitchX,
    pitchY,
    depthZ,
    yarnRadiusMm,
    bobbleMarkers,
    patchName: patch.name,
    yarnName: yarn.name,
    knittingMode: patch.knittingMode,
    bottomEdge: patch.bottomEdge,
    topEdge: patch.topEdge,
    crownGather,
  });
}
