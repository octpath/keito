/**
 * Shared types and geometric helpers for 3D yarn centerline topology generation.
 * Uses Structure-of-Arrays (SoA) TypedArrays ready for Phase M2 Web Worker / WebGPU solvers.
 */

import type { BasicStitch, CableDirection, CableLayer } from "../models/jisSymbols.ts";
import type { BottomEdgeMode, KnittingMode, TopEdgeMode } from "../models/patch.ts";

export type BorderStyle = "edge" | "garter" | "stockinette" | "seed";

export interface TopologyConfig {
  readonly padLeft: number;
  readonly padRight: number;
  readonly padBottom: number;
  readonly padTop: number;
  readonly borderStyle: BorderStyle;
  readonly depthZRadiusScale: number;
  readonly cableZScale: number;
  readonly cableThreeWayZScale: number;
  readonly cableTargetBiasScale: number;
  readonly twistZScale: number;
  readonly slipFloatZScale: number;
  readonly bobbleZScale: number;
}

export const DEFAULT_TOPOLOGY_CONFIG: TopologyConfig = {
  padLeft: 2,
  padRight: 2,
  padBottom: 2,
  padTop: 2,
  borderStyle: "edge",
  depthZRadiusScale: 1.25,
  cableZScale: 1.75,
  cableThreeWayZScale: 2.30,
  cableTargetBiasScale: 0.35,
  twistZScale: 0.65,
  slipFloatZScale: 2.55,
  bobbleZScale: 2.6,
};

export function resolveTopologyConfig(partial?: Partial<TopologyConfig>): TopologyConfig {
  return partial ? { ...DEFAULT_TOPOLOGY_CONFIG, ...partial } : DEFAULT_TOPOLOGY_CONFIG;
}

export interface BobbleMarker {
  readonly patchRow: number;
  readonly patchCol: number;
  readonly paddedRow: number;
  readonly paddedCol: number;
  readonly positionMm: readonly [number, number, number];
}

export interface PointRecord {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly isDummy: boolean;
  readonly isPinned: boolean;
  readonly paddedRow: number;
  readonly paddedCol: number;
  readonly patchRow: number;
  readonly patchCol: number;
  readonly symbol: string;
  readonly pointKind: string;
  readonly cableLayer: CableLayer | null;
  readonly cableDirection: CableDirection | null;
}

export interface YarnTopology {
  readonly numPoints: number;
  readonly points: Float64Array; // flat [x0, y0, z0, x1, y1, z1, ...], length 3 * N
  readonly isDummy: Uint8Array; // 0 | 1, length N
  readonly isPinned: Uint8Array; // 0 | 1, length N
  readonly paddedRow: Int32Array; // length N
  readonly paddedCol: Int32Array; // length N
  readonly patchRow: Int32Array; // length N
  readonly patchCol: Int32Array; // length N
  readonly symbol: readonly string[];
  readonly pointKind: readonly string[];
  readonly cableLayer: readonly (CableLayer | null)[];
  readonly cableDirection: readonly (CableDirection | null)[];

  readonly origRows: number;
  readonly origCols: number;
  readonly paddedRows: number;
  readonly paddedCols: number;
  readonly padLeft: number;
  readonly padRight: number;
  readonly padBottom: number;
  readonly padTop: number;
  readonly pitchX: number;
  readonly pitchY: number;
  readonly depthZ: number;
  readonly yarnRadiusMm: number;
  readonly bobbleMarkers: readonly BobbleMarker[];
  readonly patchName: string | null;
  readonly yarnName: string | null;
  readonly knittingMode: KnittingMode;
  readonly bottomEdge: BottomEdgeMode;
  readonly topEdge: TopEdgeMode;
  readonly crownGather: boolean;
}

export function isSlipOrFloat(stitch: BasicStitch): boolean {
  return stitch === "sl" || stitch === "fl";
}

export function layerBias(
  layer: CableLayer | null,
  depthZ: number,
  config: TopologyConfig,
): number {
  if (layer === "front") return config.cableTargetBiasScale * depthZ;
  if (layer === "back") return -config.cableTargetBiasScale * depthZ;
  return 0.0;
}

export function cablePlaneZ(
  layer: CableLayer,
  depthZ: number,
  config: TopologyConfig,
  isThreeWay = false,
): number {
  const scale = isThreeWay ? config.cableThreeWayZScale : config.cableZScale;
  if (layer === "front") return scale * depthZ;
  if (layer === "back") return -scale * depthZ;
  return 0.0;
}

export function buildSelvedgeTurn(
  prevPt: PointRecord,
  nextPt: PointRecord,
  options: {
    side: "left" | "right";
    paddedRow: number;
    pitchX: number;
    isDummy?: boolean;
    isPinned?: boolean;
    patchRow?: number;
    patchCol?: number;
  },
): PointRecord[] {
  const isDummy = options.isDummy ?? true;
  const isPinned = options.isPinned ?? true;
  const patchRow = options.patchRow ?? 0;
  const patchCol = options.patchCol ?? 0;
  let edgeX: number;
  if (isDummy) {
    edgeX = prevPt.x + (options.side === "right" ? 0.20 * options.pitchX : -0.20 * options.pitchX);
  } else {
    const inward = options.side === "right" ? -0.08 * options.pitchX : 0.08 * options.pitchX;
    edgeX = 0.5 * (prevPt.x + nextPt.x) + inward;
  }
  const y0 = prevPt.y;
  const y1 = nextPt.y;
  const z0 = prevPt.z;
  const z1 = nextPt.z;

  return [
    {
      x: edgeX,
      y: y0 + 0.25 * (y1 - y0),
      z: z0 + 0.25 * (z1 - z0),
      isDummy,
      isPinned,
      paddedRow: options.paddedRow,
      paddedCol: -1,
      patchRow,
      patchCol,
      symbol: `selvedge (${options.side})`,
      pointKind: "selvedge",
      cableLayer: null,
      cableDirection: null,
    },
    {
      x: edgeX,
      y: y0 + 0.75 * (y1 - y0),
      z: z0 + 0.75 * (z1 - z0),
      isDummy,
      isPinned,
      paddedRow: options.paddedRow,
      paddedCol: -1,
      patchRow,
      patchCol,
      symbol: `selvedge (${options.side})`,
      pointKind: "selvedge",
      cableLayer: null,
      cableDirection: null,
    },
  ];
}

export function packPointRecords(
  records: readonly PointRecord[],
  meta: Omit<
    YarnTopology,
    | "numPoints"
    | "points"
    | "isDummy"
    | "isPinned"
    | "paddedRow"
    | "paddedCol"
    | "patchRow"
    | "patchCol"
    | "symbol"
    | "pointKind"
    | "cableLayer"
    | "cableDirection"
  >,
): YarnTopology {
  const n = records.length;
  const points = new Float64Array(n * 3);
  const isDummy = new Uint8Array(n);
  const isPinned = new Uint8Array(n);
  const paddedRow = new Int32Array(n);
  const paddedCol = new Int32Array(n);
  const patchRow = new Int32Array(n);
  const patchCol = new Int32Array(n);
  const symbol: string[] = new Array(n);
  const pointKind: string[] = new Array(n);
  const cableLayer: (CableLayer | null)[] = new Array(n);
  const cableDirection: (CableDirection | null)[] = new Array(n);

  for (let i = 0; i < n; i++) {
    const p = records[i];
    points[i * 3] = p.x;
    points[i * 3 + 1] = p.y;
    points[i * 3 + 2] = p.z;
    isDummy[i] = p.isDummy ? 1 : 0;
    isPinned[i] = p.isPinned ? 1 : 0;
    paddedRow[i] = p.paddedRow;
    paddedCol[i] = p.paddedCol;
    patchRow[i] = p.patchRow;
    patchCol[i] = p.patchCol;
    symbol[i] = p.symbol;
    pointKind[i] = p.pointKind;
    cableLayer[i] = p.cableLayer;
    cableDirection[i] = p.cableDirection;
  }

  return {
    numPoints: n,
    points,
    isDummy,
    isPinned,
    paddedRow,
    paddedCol,
    patchRow,
    patchCol,
    symbol,
    pointKind,
    cableLayer,
    cableDirection,
    ...meta,
  };
}
