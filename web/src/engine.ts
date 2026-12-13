import type { SearchRecord } from './data';

export type Vector = Float32Array;
export type SearchHit = { record: SearchRecord; score: number; row: number };
export type SearchEngine = {
  vectors: Vector[]; tables: Map<number, number[]>[]; planes: Vector[]; bits: number; tableCount: number;
  quantized: Int8Array; scales: Float32Array;
};

// Keep the row-count rule used by the Python implementation.
export function defaultBits(rows: number): number {
  return Math.min(20, Math.max(4, Math.round(Math.log2(Math.max(rows, 1))) - 6));
}

function randomNormal(seed: number): () => number {
  let state = seed >>> 0;
  const uniform = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 4294967296; };
  return () => { const u = Math.max(uniform(), 1e-12); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uniform()); };
}

function dot(a: Vector, b: Vector): number { let sum = 0; for (let i = 0; i < a.length; i++) sum += a[i] * b[i]; return sum; }

export function buildIndex(vectors: Vector[], onProgress: (done: number, total: number) => void): SearchEngine {
  if (!vectors.length || !vectors[0]?.length) throw new Error('No embeddings were created.');
  const tablesN = 16;
  const bits = defaultBits(vectors.length);
  const dimensions = vectors[0].length;
  const normal = randomNormal(1729);
  const planes = Array.from({ length: tablesN * bits }, () => {
    const plane = Float32Array.from({ length: dimensions }, normal);
    let norm = Math.sqrt(dot(plane, plane));
    if (!norm) norm = 1;
    for (let d = 0; d < dimensions; d++) plane[d] /= norm;
    return plane;
  });
  const tables = Array.from({ length: tablesN }, () => new Map<number, number[]>());
  const quantized = new Int8Array(vectors.length * dimensions);
  const scales = new Float32Array(vectors.length);
  for (let row = 0; row < vectors.length; row++) {
    const vector = vectors[row];
    let maxAbs = 0;
    for (let d = 0; d < dimensions; d++) maxAbs = Math.max(maxAbs, Math.abs(vector[d]));
    const scale = maxAbs > 0 ? maxAbs / 127 : 1;
    scales[row] = scale;
    for (let d = 0; d < dimensions; d++) quantized[row * dimensions + d] = Math.round(vector[d] / scale);
    for (let table = 0; table < tablesN; table++) {
      let code = 0;
      for (let bit = 0; bit < bits; bit++) if (dot(vector, planes[table * bits + bit]) >= 0) code |= (1 << bit);
      const bucket = tables[table].get(code);
      if (bucket) bucket.push(row); else tables[table].set(code, [row]);
    }
    if (row % 128 === 0 || row + 1 === vectors.length) onProgress(row + 1, vectors.length);
  }
  return { vectors, tables, planes, bits, tableCount: tablesN, quantized, scales };
}

type Probe = { cost: number; table: number; positions: number; last: number };
function pop(heap: Probe[]): Probe | undefined {
  if (!heap.length) return;
  const first = heap[0], tail = heap.pop()!;
  if (heap.length) {
    let parent = 0;
    while (true) {
      let child = parent * 2 + 1;
      if (child >= heap.length) break;
      if (child + 1 < heap.length && heap[child + 1].cost < heap[child].cost) child++;
      if (heap[child].cost >= tail.cost) break;
      heap[parent] = heap[child]; parent = child;
    }
    heap[parent] = tail;
  }
  return first;
}
function push(heap: Probe[], value: Probe): void {
  let i = heap.length; heap.push(value);
  while (i) { const p = (i - 1) >> 1; if (heap[p].cost <= value.cost) break; heap[i] = heap[p]; i = p; }
  heap[i] = value;
}

export function searchIndex(index: SearchEngine, query: Vector, records: SearchRecord[], topK: number, extraProbes: number): { hits: SearchHit[]; candidates: number; fallback: boolean } {
  const { bits, tableCount, tables, planes, vectors } = index;
  const rows = new Set<number>();
  const codes = new Uint32Array(tableCount);
  const orders: number[][] = [];
  const costs: number[][] = [];
  for (let table = 0; table < tableCount; table++) {
    const order = Array.from({ length: bits }, (_, i) => i);
    const localCosts = order.map((bit) => Math.abs(dot(query, planes[table * bits + bit])));
    order.sort((a, b) => localCosts[a] - localCosts[b]);
    orders.push(order); costs.push(order.map((bit) => localCosts[bit]));
    let code = 0;
    for (let bit = 0; bit < bits; bit++) if (dot(query, planes[table * bits + bit]) >= 0) code |= (1 << bit);
    codes[table] = code;
    for (const row of tables[table].get(code) ?? []) rows.add(row);
  }
  const heap: Probe[] = [];
  for (let table = 0; table < tableCount; table++) push(heap, { cost: costs[table][0], table, positions: 1, last: 0 });
  for (let probe = 0; probe < extraProbes && heap.length; probe++) {
    const nextProbe = pop(heap)!;
    const table = nextProbe.table, next = nextProbe.last + 1;
    if (next < bits) {
      const sortedCosts = costs[table];
      push(heap, { cost: nextProbe.cost + sortedCosts[next], table, positions: nextProbe.positions | (1 << next), last: next });
      push(heap, { cost: nextProbe.cost - sortedCosts[nextProbe.last] + sortedCosts[next], table, positions: (nextProbe.positions & ~(1 << nextProbe.last)) | (1 << next), last: next });
    }
    let flip = 0;
    for (let p = nextProbe.positions; p; p &= p - 1) { const bitInOrder = 31 - Math.clz32(p & -p); flip |= 1 << orders[table][bitInOrder]; }
    for (const row of tables[table].get(codes[table] ^ flip) ?? []) rows.add(row);
  }
  const fallback = rows.size < topK;
  const candidates = fallback ? vectors.map((_, row) => row) : [...rows];
  let shortlist: number[];
  if (fallback) {
    shortlist = candidates;
  } else {
    const dim = query.length;
    let qmax = 0;
    for (const value of query) qmax = Math.max(qmax, Math.abs(value));
    const qscale = qmax > 0 ? qmax / 127 : 1;
    const query8 = Int8Array.from(query, (value) => Math.round(value / qscale));
    type Approx = { row: number; score: number };
    const heap: Approx[] = [];
    const limit = Math.max(topK, 64);
    const worse = (a: Approx, b: Approx) => a.score < b.score || (a.score === b.score && a.row > b.row);
    const better = (a: Approx, b: Approx) => a.score > b.score || (a.score === b.score && a.row < b.row);
    const offer = (entry: Approx) => {
      if (heap.length < limit) {
        let i = heap.length; heap.push(entry);
        while (i) { const parent = (i - 1) >> 1; if (!worse(heap[i], heap[parent])) break; [heap[i], heap[parent]] = [heap[parent], heap[i]]; i = parent; }
      } else if (better(entry, heap[0])) {
        heap[0] = entry;
        let parent = 0;
        while (true) { let child = parent * 2 + 1; if (child >= heap.length) break; if (child + 1 < heap.length && worse(heap[child + 1], heap[child])) child++; if (!worse(heap[child], heap[parent])) break; [heap[child], heap[parent]] = [heap[parent], heap[child]]; parent = child; }
      }
    };
    for (const row of candidates) {
      let score = 0; const offset = row * dim;
      for (let d = 0; d < dim; d++) score += query8[d] * index.quantized[offset + d];
      offer({ row, score: score * index.scales[row] });
    }
    shortlist = heap.map((entry) => entry.row);
  }
  const hits = shortlist.map((row) => ({ row, score: dot(vectors[row], query), record: records[row] }));
  hits.sort((a, b) => b.score - a.score || a.row - b.row);
  return { hits: hits.slice(0, topK), candidates: candidates.length, fallback };
}

export function exactSearch(vectors: Vector[], query: Vector, records: SearchRecord[], topK: number): SearchHit[] {
  return vectors.map((vector, row) => ({ row, score: dot(vector, query), record: records[row] }))
    .sort((a, b) => b.score - a.score || a.row - b.row).slice(0, topK);
}
