/**
 * Zero-allocation O(M) 3D spatial hash broadphase for segment-to-segment collision pairs.
 * 100% equivalent to Python `_build_neighbor_pairs` (`src/keito/solver/relax.py` L138-181):
 * zero missed pairs, zero duplicate pairs, zero per-rebuild heap allocations after warmup.
 */

export interface NeighborPairBuffer {
  readonly pairI: Int32Array;
  readonly pairJ: Int32Array;
  readonly count: number;
}

function nextPowerOfTwo(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

export class SpatialHashGrid {
  private numSegs: number;
  private tableSize: number;
  private tableMask: number;

  private cellHead: Int32Array;
  private nextSeg: Int32Array;
  private segCellX: Int32Array;
  private segCellY: Int32Array;
  private segCellZ: Int32Array;

  private segMinX: Float64Array;
  private segMinY: Float64Array;
  private segMinZ: Float64Array;
  private segMaxX: Float64Array;
  private segMaxY: Float64Array;
  private segMaxZ: Float64Array;

  private pairI: Int32Array;
  private pairJ: Int32Array;
  private pairCapacity: number;

  // Scratch list to deduplicate colliding hash buckets across the 27 neighbor cells
  private readonly seenBuckets = new Int32Array(27);

  constructor(numSegments: number, initialPairCapacity?: number) {
    this.numSegs = Math.max(0, numSegments);
    // Load factor ~0.25 minimizes hash collisions while staying L2/L3 cache friendly
    this.tableSize = Math.min(1 << 20, Math.max(256, nextPowerOfTwo(Math.max(1, this.numSegs) * 4)));
    this.tableMask = this.tableSize - 1;

    this.cellHead = new Int32Array(this.tableSize);
    this.nextSeg = new Int32Array(this.numSegs);
    this.segCellX = new Int32Array(this.numSegs);
    this.segCellY = new Int32Array(this.numSegs);
    this.segCellZ = new Int32Array(this.numSegs);

    this.segMinX = new Float64Array(this.numSegs);
    this.segMinY = new Float64Array(this.numSegs);
    this.segMinZ = new Float64Array(this.numSegs);
    this.segMaxX = new Float64Array(this.numSegs);
    this.segMaxY = new Float64Array(this.numSegs);
    this.segMaxZ = new Float64Array(this.numSegs);

    this.pairCapacity = Math.max(1024, initialPairCapacity ?? Math.max(1, this.numSegs) * 20);
    this.pairI = new Int32Array(this.pairCapacity);
    this.pairJ = new Int32Array(this.pairCapacity);
  }

  private ensureSegmentCapacity(m: number): void {
    if (m <= this.numSegs) return;
    this.numSegs = m;
    const neededTable = Math.min(1 << 20, Math.max(256, nextPowerOfTwo(m * 4)));
    if (neededTable > this.tableSize) {
      this.tableSize = neededTable;
      this.tableMask = neededTable - 1;
      this.cellHead = new Int32Array(this.tableSize);
    }
    this.nextSeg = new Int32Array(m);
    this.segCellX = new Int32Array(m);
    this.segCellY = new Int32Array(m);
    this.segCellZ = new Int32Array(m);
    this.segMinX = new Float64Array(m);
    this.segMinY = new Float64Array(m);
    this.segMinZ = new Float64Array(m);
    this.segMaxX = new Float64Array(m);
    this.segMaxY = new Float64Array(m);
    this.segMaxZ = new Float64Array(m);
  }

  private growPairs(): void {
    const nextCap = Math.max(1024, this.pairCapacity * 2);
    const nextI = new Int32Array(nextCap);
    const nextJ = new Int32Array(nextCap);
    nextI.set(this.pairI);
    nextJ.set(this.pairJ);
    this.pairI = nextI;
    this.pairJ = nextJ;
    this.pairCapacity = nextCap;
  }

  /**
   * Build all candidate non-adjacent segment pairs `(i, j)` with `i < j`,
   * `segArcMid[j] - segArcMid[i] >= exclusionArcLen`, and inflated 3D AABB overlap.
   */
  buildPairs(
    pos: Float32Array | Float64Array,
    segArcMid: Float32Array | Float64Array,
    margin: number,
    exclusionArcLen: number,
  ): NeighborPairBuffer {
    const m = Math.max(0, Math.floor(pos.length / 3) - 1);
    if (m < 2) {
      return { pairI: this.pairI, pairJ: this.pairJ, count: 0 };
    }
    this.ensureSegmentCapacity(m);

    const halfMargin = 0.5 * margin;
    const minX = this.segMinX;
    const minY = this.segMinY;
    const minZ = this.segMinZ;
    const maxX = this.segMaxX;
    const maxY = this.segMaxY;
    const maxZ = this.segMaxZ;

    // Pass 1: compute inflated AABBs and exact max half-extent across all segments
    let maxHalfExtent = halfMargin;
    for (let i = 0; i < m; i++) {
      const i3 = i * 3;
      const x0 = pos[i3];
      const y0 = pos[i3 + 1];
      const z0 = pos[i3 + 2];
      const x1 = pos[i3 + 3];
      const y1 = pos[i3 + 4];
      const z1 = pos[i3 + 5];

      const loX = x0 < x1 ? x0 : x1;
      const hiX = x0 < x1 ? x1 : x0;
      const loY = y0 < y1 ? y0 : y1;
      const hiY = y0 < y1 ? y1 : y0;
      const loZ = z0 < z1 ? z0 : z1;
      const hiZ = z0 < z1 ? z1 : z0;

      minX[i] = loX - halfMargin;
      maxX[i] = hiX + halfMargin;
      minY[i] = loY - halfMargin;
      maxY[i] = hiY + halfMargin;
      minZ[i] = loZ - halfMargin;
      maxZ[i] = hiZ + halfMargin;

      const hx = 0.5 * (hiX - loX) + halfMargin;
      const hy = 0.5 * (hiY - loY) + halfMargin;
      const hz = 0.5 * (hiZ - loZ) + halfMargin;
      if (hx > maxHalfExtent) maxHalfExtent = hx;
      if (hy > maxHalfExtent) maxHalfExtent = hy;
      if (hz > maxHalfExtent) maxHalfExtent = hz;
    }

    // Cell width strictly > 2 * maxHalfExtent guarantees EVERY overlapping AABB pair
    // has midpoint cell coordinates differing by at most 1 on every axis.
    const cellSize = Math.max(2.0001 * maxHalfExtent, 1e-4);
    const invCell = 1.0 / cellSize;

    // Pass 2: insert every segment midpoint into flat linked-list spatial hash
    const head = this.cellHead;
    const nextSeg = this.nextSeg;
    const cellX = this.segCellX;
    const cellY = this.segCellY;
    const cellZ = this.segCellZ;
    const mask = this.tableMask;

    head.fill(-1);

    for (let i = 0; i < m; i++) {
      const i3 = i * 3;
      const cx = Math.floor(0.5 * (pos[i3] + pos[i3 + 3]) * invCell) | 0;
      const cy = Math.floor(0.5 * (pos[i3 + 1] + pos[i3 + 4]) * invCell) | 0;
      const cz = Math.floor(0.5 * (pos[i3 + 2] + pos[i3 + 5]) * invCell) | 0;
      cellX[i] = cx;
      cellY[i] = cy;
      cellZ[i] = cz;
      const h = (Math.imul(cx, 73856093) ^ Math.imul(cy, 19349663) ^ Math.imul(cz, 83492791)) & mask;
      nextSeg[i] = head[h];
      head[h] = i;
    }

    // Pass 3: query 27 neighbor cells for each segment i, emitting unique (i, j) with j > i
    const seen = this.seenBuckets;
    let count = 0;

    for (let i = 0; i < m; i++) {
      const cx0 = cellX[i];
      const cy0 = cellY[i];
      const cz0 = cellZ[i];
      const arcI = segArcMid[i];
      const iMinX = minX[i];
      const iMaxX = maxX[i];
      const iMinY = minY[i];
      const iMaxY = maxY[i];
      const iMinZ = minZ[i];
      const iMaxZ = maxZ[i];

      let seenCount = 0;

      for (let dz = -1; dz <= 1; dz++) {
        const hz = Math.imul(cz0 + dz, 83492791);
        for (let dy = -1; dy <= 1; dy++) {
          const hyz = Math.imul(cy0 + dy, 19349663) ^ hz;
          for (let dx = -1; dx <= 1; dx++) {
            const h = (Math.imul(cx0 + dx, 73856093) ^ hyz) & mask;
            const first = head[h];
            if (first === -1) continue;

            // Deduplicate hash bucket collisions across the 27 offsets
            let dup = false;
            for (let k = 0; k < seenCount; k++) {
              if (seen[k] === h) {
                dup = true;
                break;
              }
            }
            if (dup) continue;
            seen[seenCount++] = h;

            for (let j = first; j !== -1; j = nextSeg[j]) {
              if (j <= i) continue;
              if (segArcMid[j] - arcI < exclusionArcLen) continue;
              if (
                iMinX <= maxX[j] &&
                iMaxX >= minX[j] &&
                iMinY <= maxY[j] &&
                iMaxY >= minY[j] &&
                iMinZ <= maxZ[j] &&
                iMaxZ >= minZ[j]
              ) {
                if (count >= this.pairCapacity) {
                  this.growPairs();
                }
                this.pairI[count] = i;
                this.pairJ[count] = j;
                count++;
              }
            }
          }
        }
      }
    }

    return { pairI: this.pairI, pairJ: this.pairJ, count };
  }
}

/**
 * Reference O(M^2) brute-force broadphase for unit testing spatial hash 100% completeness.
 */
export function buildNeighborPairsBruteForce(
  pos: Float32Array | Float64Array,
  segArcMid: Float32Array | Float64Array,
  margin: number,
  exclusionArcLen: number,
): NeighborPairBuffer {
  const m = Math.max(0, Math.floor(pos.length / 3) - 1);
  const halfMargin = 0.5 * margin;
  const minX = new Float64Array(m);
  const minY = new Float64Array(m);
  const minZ = new Float64Array(m);
  const maxX = new Float64Array(m);
  const maxY = new Float64Array(m);
  const maxZ = new Float64Array(m);

  for (let i = 0; i < m; i++) {
    const i3 = i * 3;
    minX[i] = Math.min(pos[i3], pos[i3 + 3]) - halfMargin;
    maxX[i] = Math.max(pos[i3], pos[i3 + 3]) + halfMargin;
    minY[i] = Math.min(pos[i3 + 1], pos[i3 + 4]) - halfMargin;
    maxY[i] = Math.max(pos[i3 + 1], pos[i3 + 4]) + halfMargin;
    minZ[i] = Math.min(pos[i3 + 2], pos[i3 + 5]) - halfMargin;
    maxZ[i] = Math.max(pos[i3 + 2], pos[i3 + 5]) + halfMargin;
  }

  const outI: number[] = [];
  const outJ: number[] = [];
  for (let i = 0; i < m; i++) {
    const arcI = segArcMid[i];
    for (let j = i + 1; j < m; j++) {
      if (segArcMid[j] - arcI < exclusionArcLen) continue;
      if (
        minX[i] <= maxX[j] &&
        maxX[i] >= minX[j] &&
        minY[i] <= maxY[j] &&
        maxY[i] >= minY[j] &&
        minZ[i] <= maxZ[j] &&
        maxZ[i] >= minZ[j]
      ) {
        outI.push(i);
        outJ.push(j);
      }
    }
  }
  return {
    pairI: Int32Array.from(outI),
    pairJ: Int32Array.from(outJ),
    count: outI.length,
  };
}
