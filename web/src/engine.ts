import type { SearchRecord } from './data';

export type Vector = Float32Array;
export type SearchHit = { record: SearchRecord; score: number; row: number };

type WasmModule = {
  HEAPU8: Uint8Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  _malloc(bytes: number): number;
  _free(pointer: number): void;
  _bucket_create(vectors: number, count: number, dimensions: number, planes: number, tables: number, bits: number): number;
  _bucket_destroy(handle: number): void;
  _bucket_search(handle: number, query: number, k: number, probes: number, maxCandidates: number, rows: number, scores: number, candidates: number, fallback: number): number;
  _bucket_exact_search(handle: number, query: number, k: number, rows: number, scores: number): number;
  _bucket_vector_bytes(handle: number): number;
  _bucket_hyperplane_bytes(handle: number): number;
  _bucket_table_bytes(handle: number): number;
  _bucket_quantized_bytes(handle: number): number;
};

export type SearchEngine = {
  wasm: WasmModule;
  handle: number;
  rows: number;
  dimensions: number;
  tables: number;
  bits: number;
  memoryBytes: number;
};

export function defaultBits(rows: number): number {
  return Math.min(20, Math.max(4, Math.round(Math.log2(Math.max(rows, 1))) - 6));
}

function randomNormal(seed: number): () => number {
  let state = seed >>> 0;
  const uniform = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 4294967296; };
  return () => { const u = Math.max(uniform(), 1e-12); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uniform()); };
}

let wasmPromise: Promise<WasmModule> | undefined;

async function loadWasm(): Promise<WasmModule> {
  if (!wasmPromise) {
    const base = new URL(import.meta.env.BASE_URL, document.baseURI);
    const scriptUrl = new URL('wasm/cpp_bucket.js', base).href;
    const wasmUrl = new URL('wasm/', base).href;
    wasmPromise = (async () => {
      const imported = await import(/* @vite-ignore */ scriptUrl) as { default: (options: { locateFile: (file: string) => string }) => Promise<WasmModule> };
      return imported.default({ locateFile: (file) => new URL(file, wasmUrl).href });
    })();
  }
  return wasmPromise;
}

function allocate(wasm: WasmModule, bytes: number): number {
  const pointer = wasm._malloc(Math.max(bytes, 1));
  if (!pointer) throw new Error(`Could not allocate ${bytes.toLocaleString()} bytes for the C++ search index.`);
  return pointer;
}

export async function buildIndex(
  vectors: Float32Array,
  rowCount: number,
  dimensions: number,
  onProgress: (done: number, total: number) => void,
): Promise<SearchEngine> {
  if (!rowCount || !dimensions || vectors.length !== rowCount * dimensions) {
    throw new Error('The embedding matrix has an invalid shape.');
  }
  const tableCount = 16;
  const bits = defaultBits(rowCount);
  const planes = new Float32Array(tableCount * bits * dimensions);
  const normal = randomNormal(1729);
  for (let planeIndex = 0; planeIndex < tableCount * bits; planeIndex++) {
    const offset = planeIndex * dimensions;
    let normSquared = 0;
    for (let d = 0; d < dimensions; d++) {
      const value = normal();
      planes[offset + d] = value;
      normSquared += value * value;
    }
    const norm = Math.sqrt(normSquared) || 1;
    for (let d = 0; d < dimensions; d++) planes[offset + d] /= norm;
  }

  onProgress(0, rowCount);
  const wasm = await loadWasm();
  const vectorPointer = allocate(wasm, vectors.byteLength);
  const planePointer = allocate(wasm, planes.byteLength);
  let handle = 0;
  try {
    wasm.HEAPF32.set(vectors, vectorPointer / Float32Array.BYTES_PER_ELEMENT);
    wasm.HEAPF32.set(planes, planePointer / Float32Array.BYTES_PER_ELEMENT);
    handle = wasm._bucket_create(vectorPointer, rowCount, dimensions, planePointer, tableCount, bits);
    if (!handle) throw new Error('The C++ WebAssembly bucket index could not be constructed.');
  } finally {
    wasm._free(vectorPointer);
    wasm._free(planePointer);
  }
  onProgress(rowCount, rowCount);
  const memoryBytes = wasm._bucket_vector_bytes(handle) + wasm._bucket_hyperplane_bytes(handle) +
    wasm._bucket_table_bytes(handle) + wasm._bucket_quantized_bytes(handle);
  return { wasm, handle, rows: rowCount, dimensions, tables: tableCount, bits, memoryBytes };
}

function withSearchBuffers<T>(
  index: SearchEngine,
  query: Vector,
  k: number,
  search: (queryPointer: number, rowPointer: number, scorePointer: number) => T,
): { value: T; rows: Uint32Array; scores: Float32Array } {
  if (query.length !== index.dimensions) throw new Error(`Query must have ${index.dimensions} dimensions.`);
  const { wasm } = index;
  const resultCount = Math.min(k, index.rows);
  let queryPointer = 0, rowPointer = 0, scorePointer = 0;
  try {
    queryPointer = allocate(wasm, query.byteLength);
    rowPointer = allocate(wasm, resultCount * Uint32Array.BYTES_PER_ELEMENT);
    scorePointer = allocate(wasm, resultCount * Float32Array.BYTES_PER_ELEMENT);
    wasm.HEAPF32.set(query, queryPointer / Float32Array.BYTES_PER_ELEMENT);
    const value = search(queryPointer, rowPointer, scorePointer);
    const count = Number(value);
    if (count < 0) throw new Error('The C++ WebAssembly search failed.');
    return {
      value,
      rows: wasm.HEAPU32.slice(rowPointer / Uint32Array.BYTES_PER_ELEMENT, rowPointer / Uint32Array.BYTES_PER_ELEMENT + count),
      scores: wasm.HEAPF32.slice(scorePointer / Float32Array.BYTES_PER_ELEMENT, scorePointer / Float32Array.BYTES_PER_ELEMENT + count),
    };
  } finally {
    if (queryPointer) wasm._free(queryPointer);
    if (rowPointer) wasm._free(rowPointer);
    if (scorePointer) wasm._free(scorePointer);
  }
}

export function searchIndex(
  index: SearchEngine,
  query: Vector,
  records: SearchRecord[],
  topK: number,
  extraProbes: number,
): { hits: SearchHit[]; candidates: number; fallback: boolean } {
  if (topK < 1 || extraProbes < 0) throw new Error('top-k must be positive and probes cannot be negative.');
  const wasm = index.wasm;
  let candidatePointer = 0, fallbackPointer = 0;
  try {
    candidatePointer = allocate(wasm, Uint32Array.BYTES_PER_ELEMENT);
    fallbackPointer = allocate(wasm, Uint32Array.BYTES_PER_ELEMENT);
    const result = withSearchBuffers(index, query, topK, (queryPointer, rowPointer, scorePointer) =>
      wasm._bucket_search(index.handle, queryPointer, topK, extraProbes, 0, rowPointer, scorePointer, candidatePointer, fallbackPointer));
    const candidateIndex = candidatePointer / Uint32Array.BYTES_PER_ELEMENT;
    const fallbackIndex = fallbackPointer / Uint32Array.BYTES_PER_ELEMENT;
    const candidates = wasm.HEAPU32[candidateIndex];
    const fallback = wasm.HEAPU32[fallbackIndex] !== 0;
    const hits = Array.from(result.rows, (row, i) => ({ row, score: result.scores[i], record: records[row] }));
    return { hits, candidates, fallback };
  } finally {
    if (candidatePointer) wasm._free(candidatePointer);
    if (fallbackPointer) wasm._free(fallbackPointer);
  }
}

export function exactSearch(index: SearchEngine, query: Vector, records: SearchRecord[], topK: number): SearchHit[] {
  if (topK < 1) throw new Error('top-k must be positive.');
  const result = withSearchBuffers(index, query, topK, (queryPointer, rowPointer, scorePointer) =>
    index.wasm._bucket_exact_search(index.handle, queryPointer, topK, rowPointer, scorePointer));
  return Array.from(result.rows, (row, i) => ({ row, score: result.scores[i], record: records[row] }));
}

export function destroyIndex(index: SearchEngine | undefined): void {
  if (index) index.wasm._bucket_destroy(index.handle);
}
