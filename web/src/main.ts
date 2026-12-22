import { makeRecords, readDataset, suggestColumns, type Row, type SearchRecord } from './data';
import { buildIndex, destroyIndex, exactSearch, searchIndex, type SearchEngine } from './engine';
import './style.css';

type EmbedResponse = { id: number; type: 'status'; message: string } |
  { id: number; type: 'progress'; done: number; total: number } |
  { id: number; type: 'done'; buffer: ArrayBuffer; count: number; dimensions: number } |
  { id: number; type: 'error'; message: string };
type PendingEmbed = { resolve: (vectors: Float32Array) => void; reject: (error: Error) => void; progress?: (done: number, total: number, status?: string) => void };
let embedWorker: Worker | undefined;
let embedRequestId = 0;
const pendingEmbeddings = new Map<number, PendingEmbed>();
let rows: Row[] = [];
let records: SearchRecord[] = [];
let vectors: Float32Array | undefined;
let index: SearchEngine | undefined;
let columns: string[] = [];
let selectedText: string[] = [];
let idColumn = '';
let activeFile: File | undefined;
let bundledAmazonVectors: Float32Array | undefined;
let bundledAmazonTextColumns: string[] = [];

const $ = <T extends HTMLElement>(selector: string) => document.querySelector<T>(selector)!;
const root = $('#root');
const escape = (value: unknown) => String(value ?? '').replace(/[&<>"']/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]!);
const bytes = (value: number) => value < 1024 ? `${value} B` : value < 1024 ** 2 ? `${(value / 1024).toFixed(1)} KB` : `${(value / 1024 ** 2).toFixed(1)} MB`;

function darkMode(on: boolean) {
  document.documentElement.classList.toggle('dark', on);
  localStorage.setItem('semantic-search-theme', on ? 'dark' : 'light');
  document.querySelector<HTMLIFrameElement>('#flow-frame')?.contentWindow?.postMessage({ type: 'theme', dark: on }, '*');
  $('#theme-toggle').innerHTML = on ? '☀ <span>Light</span>' : '◐ <span>Dark</span>';
}

function shell(): void {
  root.innerHTML = `
    <header class="topbar"><a class="brand" href="#home" aria-label="Semantic Search home"><span class="brand-mark">S</span><span>semantic<span class="brand-light">search</span></span></a><nav><a href="#home" data-nav="home">Inside the engine</a><a href="#search" data-nav="search">Try your data</a></nav><button id="theme-toggle" class="theme-toggle">◐ <span>Dark</span></button></header>
    <main id="page"></main>
    <footer><span>Semantic Search Engine</span><span>Local data processing · Browser embeddings · C++ WebAssembly search</span></footer>`;
  darkMode(localStorage.getItem('semantic-search-theme') === 'dark');
  $('#theme-toggle').addEventListener('click', () => darkMode(!document.documentElement.classList.contains('dark')));
  window.addEventListener('hashchange', navigate);
  navigate();
}

function navigate(): void {
  const page = location.hash === '#search' ? 'search' : 'home';
  document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('active', a.getAttribute('data-nav') === page));
  if (page === 'home') renderHome(); else renderSearch();
}

function renderHome(): void {
  $('#page').innerHTML = `<section class="hero"><div class="hero-copy"><div class="eyebrow"><span class="live-dot"></span> AN INTERACTIVE VECTOR SEARCH ENGINE</div><h1>Search your data<br><em>by meaning.</em></h1><p class="hero-text">Turn a dataset into a searchable vector space. Choose the fields, create embeddings, and watch the C++ multi-probe bucket engine find nearby results in WebAssembly.</p><div class="hero-actions"><a class="primary-button" href="#search">Explore your data <span>↗</span></a><span class="privacy-note"><span class="lock">⌑</span> Your dataset stays in this browser</span></div><div class="hero-tags"><span>CSV</span><span>JSONL</span><span>PARQUET</span><i></i><span>C++ WebAssembly bucket search</span></div></div><div class="hero-art"><div class="orbit orbit-one"></div><div class="orbit orbit-two"></div><div class="cube"><div class="cube-face cube-front"><b>VECTOR</b><span>0.14</span><span>0.82</span><span>-0.31</span><span>…</span></div><div class="cube-face cube-side"></div><div class="cube-face cube-top"></div></div><div class="art-chip chip-embed"><span class="chip-icon">✳</span><span><b>EMBEDDING</b><small>384 dimensions</small></span></div><div class="art-chip chip-hash"><span class="chip-icon purple">⌗</span><span><b>BUCKET CODE</b><small>1011 0010 …</small></span></div><div class="art-chip chip-result"><span class="chip-icon green">↗</span><span><b>TOP MATCH</b><small>cosine 0.917</small></span></div><div class="orbit-dot dot-a"></div><div class="orbit-dot dot-b"></div></div></section>
    <section class="diagram-section"><div class="section-heading"><div><div class="eyebrow">INSIDE THE ENGINE</div><h2>Follow a query through the index</h2></div><p>Hover over the flow to trace each step. Click a stage to inspect how it works.</p></div><div class="diagram-card"><iframe id="flow-frame" src="/diagram.html" title="Interactive data flow through semantic search" loading="lazy"></iframe></div></section>
    <section class="steps"><article><span>01</span><h3>Bring a dataset</h3><p>Drop a CSV, JSONL, or Parquet file and choose which columns describe each record.</p></article><article><span>02</span><h3>Build the vector index</h3><p>The browser embeds each record, hashes vectors into buckets, and prepares nearby-bucket probes.</p></article><article><span>03</span><h3>Search by meaning</h3><p>Write a natural-language query, compare approximate results with exact cosine search, and inspect every field.</p></article></section>`;
  darkMode(localStorage.getItem('semantic-search-theme') === 'dark');
  $('#flow-frame').addEventListener('load', () => {
    document.querySelector<HTMLIFrameElement>('#flow-frame')?.contentWindow?.postMessage({ type: 'theme', dark: document.documentElement.classList.contains('dark') }, '*');
  });
}

function renderSearch(): void {
  const defaultProbeCount = (index?.rows ?? rows.length) >= 1_000_000 ? 2048 : 16;
  $('#page').innerHTML = `<section class="search-page"><div class="page-intro"><div class="eyebrow">YOUR DATA, YOUR SEARCH</div><h1>Search your dataset</h1><p>Add a dataset, choose the fields that describe each row, create its embeddings, then search in plain language.</p></div><div class="workspace-grid"><section class="panel upload-panel"><div class="panel-title"><span class="step-number">1</span><div><h2>Add a dataset</h2><p>CSV · JSONL · Parquet</p></div></div><div id="dropzone" class="dropzone" role="button" tabindex="0"><div class="upload-icon">↑</div><strong>Drop your dataset here</strong><span>or <button id="browse" class="text-button">browse files</button></span><small>Files are read locally by your browser.</small><input id="file-input" type="file" accept=".csv,.jsonl,.parquet" hidden></div><div class="sample-option"><span>Don’t have a dataset handy?</span><button id="amazon-sample" class="sample-button" type="button">Try the Amazon sample <small>2,000 products · prepared vectors</small></button></div><div id="file-summary"></div></section><section class="panel setup-panel"><div class="panel-title"><span class="step-number">2</span><div><h2>Choose what to search</h2><p>Select descriptive fields to embed together</p></div></div><div id="column-setup" class="column-setup empty-state"><span class="empty-symbol">⌁</span><span>Your columns will appear after you add a dataset.</span></div><button id="build-button" class="primary-button full" disabled>Create embeddings &amp; build index <span>→</span></button><div class="model-note"><span>✳</span> Your uploads are embedded in-browser with MiniLM; first use downloads the model. The Amazon sample includes prepared title and feature vectors.</div></section></div><section id="build-status" class="build-status" hidden></section><section id="search-workspace" class="panel search-panel" hidden><div class="panel-title"><span class="step-number">3</span><div><h2>Search</h2><p>Describe what you are looking for</p></div><div class="index-stats" id="index-stats"></div></div><form id="query-form" class="query-form"><div class="query-input-wrap"><span>⌕</span><input id="query" placeholder="e.g. waterproof backpack for hiking" autocomplete="off" required></div><div class="search-controls"><label>Results<select id="top-k">${[5,10,20,50].map((n)=>`<option value="${n}" ${n===10?'selected':''}>${n}</option>`).join('')}</select></label><label>Bucket probes<select id="probe-count">${[16,32,64,128,256,512,1024,2048,4096].map((n)=>`<option value="${n}" ${n===defaultProbeCount?'selected':''}>${n.toLocaleString()}</option>`).join('')}</select></label><label class="toggle-line"><input type="checkbox" id="compare" checked><span>Compare with exact</span></label><button class="primary-button search-button" type="submit">Search <span>↗</span></button></div></form><div id="search-summary"></div><div id="results"></div></section><div class="privacy-footer">⌑ <span>Dataset rows and embeddings are processed on this device. The embedding model is fetched from Hugging Face when needed.</span></div></section>`;
  $('#build-button').addEventListener('click', () => void createIndex());
  const drop = $('#dropzone');
  const fileInput = $('#file-input') as HTMLInputElement;
  $('#browse').addEventListener('click', (event) => { event.stopPropagation(); fileInput.click(); });
  const sampleButton = $('#amazon-sample') as HTMLButtonElement;
  sampleButton.addEventListener('click', () => void loadAmazonSample(sampleButton));
  drop.addEventListener('click', () => fileInput.click());
  drop.addEventListener('keydown', (event) => { if (event.key === 'Enter' || event.key === ' ') fileInput.click(); });
  fileInput.addEventListener('change', () => { if (fileInput.files?.[0]) void loadFile(fileInput.files[0]); });
  drop.addEventListener('dragover', (event) => { event.preventDefault(); drop.classList.add('dragging'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
  drop.addEventListener('drop', (event) => { event.preventDefault(); drop.classList.remove('dragging'); const file = event.dataTransfer?.files[0]; if (file) void loadFile(file); });
  $('#query-form').addEventListener('submit', (event) => { event.preventDefault(); void runSearch(); });
  darkMode(localStorage.getItem('semantic-search-theme') === 'dark');
  if (activeFile && rows.length) showDatasetControls();
  if (index) showIndexReady();
}

async function loadAmazonSample(button: HTMLButtonElement): Promise<void> {
  button.disabled = true;
  button.textContent = 'Loading Amazon sample…';
  try {
    const sampleBase = new URL(`${import.meta.env.BASE_URL}samples/`, document.baseURI);
    const [dataResponse, manifestResponse] = await Promise.all([
      fetch(new URL('amazon_products.parquet', sampleBase)),
      fetch(new URL('amazon_product_embeddings.json', sampleBase)),
    ]);
    if (!dataResponse.ok) throw new Error(`Could not load the Amazon sample (HTTP ${dataResponse.status}).`);
    if (!manifestResponse.ok) throw new Error(`Could not load the Amazon embedding manifest (HTTP ${manifestResponse.status}).`);
    const manifest = await manifestResponse.json() as { rows: number; dimensions: number; text_columns: string[]; file: string };
    const [dataBlob, vectorResponse] = await Promise.all([
      dataResponse.blob(), fetch(new URL(manifest.file, sampleBase)),
    ]);
    if (!vectorResponse.ok) throw new Error(`Could not load prepared product vectors (HTTP ${vectorResponse.status}).`);
    const vectorBytes = await vectorResponse.arrayBuffer();
    if (vectorBytes.byteLength !== manifest.rows * manifest.dimensions * Float32Array.BYTES_PER_ELEMENT) {
      throw new Error('The bundled Amazon vectors do not match their manifest.');
    }
    const sample = new File([dataBlob], 'amazon_products.parquet', { type: 'application/octet-stream' });
    await loadFile(sample, {
      vectors: new Float32Array(vectorBytes),
      rows: manifest.rows,
      dimensions: manifest.dimensions,
      textColumns: manifest.text_columns,
    });
  } catch (error) {
    $('#column-setup').innerHTML = `<div class="error-box">${escape(error instanceof Error ? error.message : error)}</div>`;
  } finally {
    button.disabled = false;
    button.innerHTML = 'Try the Amazon sample <small>2,000 products · prepared vectors</small>';
  }
}

async function loadFile(file: File, prepared?: { vectors: Float32Array; rows: number; dimensions: number; textColumns: string[] }): Promise<void> {
  destroyIndex(index); index = undefined;
  bundledAmazonVectors = prepared?.vectors;
  bundledAmazonTextColumns = prepared?.textColumns ?? [];
  activeFile = file; rows = []; records = []; vectors = undefined; selectedText = []; idColumn = '';
  const buildButton = $('#build-button') as HTMLButtonElement;
  buildButton.disabled = true;
  buildButton.innerHTML = 'Create embeddings &amp; build index <span>→</span>';
  $('#column-setup').innerHTML = '<span class="loading-pulse"></span> Reading dataset…';
  $('#file-summary').innerHTML = '';
  $('#build-status').setAttribute('hidden', '');
  $('#search-workspace').setAttribute('hidden', '');
  try {
    const loaded = await readDataset(file);
    if (!loaded.length) throw new Error('The file has no data rows.');
    if (prepared && (loaded.length !== prepared.rows || prepared.vectors.length !== prepared.rows * prepared.dimensions)) {
      throw new Error('The bundled Amazon data and prepared vectors have different shapes.');
    }
    rows = loaded; columns = Object.keys(rows[0]);
    if (!columns.length) throw new Error('No columns were found in the dataset.');
    ($('#probe-count') as HTMLSelectElement).value = rows.length >= 1_000_000 ? '2048' : '16';
    showDatasetControls();
  } catch (error) {
    $('#column-setup').innerHTML = `<div class="error-box">${escape(error instanceof Error ? error.message : error)}</div>`;
  }
}

function showDatasetControls(): void {
  if (!rows.length) return;
  const suggestions = suggestColumns(rows, columns);
  selectedText = selectedText.length ? selectedText.filter((col) => columns.includes(col)) :
    bundledAmazonVectors ? bundledAmazonTextColumns.filter((col) => columns.includes(col)) : suggestions.text;
  if (!selectedText.length) selectedText = columns.filter((col) => rows.some((row) => scalarMeaningful(row[col]))).slice(0, 1);
  idColumn = idColumn && columns.includes(idColumn) ? idColumn : suggestions.id;
  $('#file-summary').innerHTML = `<div class="file-chip"><span class="file-type">${escape(activeFile?.name.split('.').pop()?.toUpperCase())}</span><span><b>${escape(activeFile?.name)}</b><small>${rows.length.toLocaleString()} rows · ${columns.length} columns · ${bytes(activeFile?.size ?? 0)}</small></span><button id="clear-file" aria-label="Remove dataset">×</button></div><div class="preview-label">PREVIEW <span>first ${Math.min(3, rows.length)} rows</span></div><div class="preview-table"><table><thead><tr>${columns.slice(0, 5).map((col) => `<th>${escape(col)}</th>`).join('')}${columns.length > 5 ? '<th>…</th>' : ''}</tr></thead><tbody>${rows.slice(0, 3).map((row) => `<tr>${columns.slice(0, 5).map((col) => `<td>${escape(scalarMeaningful(row[col]).slice(0, 90))}</td>`).join('')}${columns.length > 5 ? '<td>…</td>' : ''}</tr>`).join('')}</tbody></table></div>`;
  $('#clear-file').addEventListener('click', () => { destroyIndex(index); index=undefined; activeFile = undefined; rows=[]; records=[]; vectors=undefined; selectedText=[]; renderSearch(); });
  $('#column-setup').classList.remove('empty-state');
  $('#column-setup').innerHTML = `<div class="field-label">TEXT FIELDS <span>We suggested likely description columns</span></div><div class="column-list">${columns.map((col) => `<label class="column-option"><input type="checkbox" data-text-column="${escape(col)}" ${selectedText.includes(col)?'checked':''}><span class="checkbox-mark"></span><span>${escape(col)}</span>${suggestions.text.includes(col)?'<i>suggested</i>':''}</label>`).join('')}</div><label class="field-label id-label" for="id-column">ID FIELD <span>Optional</span></label><select id="id-column"><option value="">Use row number</option>${columns.map((col) => `<option value="${escape(col)}" ${idColumn===col?'selected':''}>${escape(col)}</option>`).join('')}</select>`;
  document.querySelectorAll<HTMLInputElement>('[data-text-column]').forEach((input) => input.addEventListener('change', () => { selectedText = [...document.querySelectorAll<HTMLInputElement>('[data-text-column]:checked')].map((item) => item.dataset.textColumn!); invalidateBuiltIndex(); $('#build-button').toggleAttribute('disabled', !selectedText.length); }));
  $('#id-column').addEventListener('change', (event) => { idColumn = (event.target as HTMLSelectElement).value; invalidateBuiltIndex(); });
  $('#build-button').removeAttribute('disabled');
}

function invalidateBuiltIndex(): void {
  destroyIndex(index); index = undefined; vectors = undefined; records = [];
  $('#search-workspace').setAttribute('hidden', '');
  $('#build-status').setAttribute('hidden', '');
  const button = $('#build-button') as HTMLButtonElement;
  button.innerHTML = 'Create embeddings &amp; build index <span>→</span>';
  button.disabled = !selectedText.length;
}

function scalarMeaningful(value: unknown): string {
  if (value === null || value === undefined) return '';
  if (typeof value === 'object') return Array.isArray(value) ? value.map(scalarMeaningful).filter(Boolean).join(', ') : '[object]';
  return String(value).trim();
}

function setStatus(message: string, percent: number): void {
  const box = $('#build-status'); box.removeAttribute('hidden');
  box.innerHTML = `<div class="status-top"><span class="loading-pulse"></span><span>${escape(message)}</span><b>${Math.round(percent)}%</b></div><div class="progress-track"><i style="width:${Math.max(0,Math.min(100,percent))}%"></i></div>`;
}

function getEmbedWorker(): Worker {
  if (!embedWorker) {
    embedWorker = new Worker(new URL('./embed.worker.ts', import.meta.url), { type: 'module' });
    embedWorker.addEventListener('message', (event: MessageEvent<EmbedResponse>) => {
      const pending = pendingEmbeddings.get(event.data.id);
      if (!pending) return;
      if (event.data.type === 'status') pending.progress?.(0, 0, event.data.message);
      else if (event.data.type === 'progress') pending.progress?.(event.data.done, event.data.total);
      else if (event.data.type === 'error') {
        pendingEmbeddings.delete(event.data.id);
        pending.reject(new Error(event.data.message));
      } else if (event.data.type === 'done') {
        const done = event.data as Extract<EmbedResponse, { type: 'done' }>;
        pendingEmbeddings.delete(done.id);
        pending.resolve(new Float32Array(done.buffer));
      }
    });
    embedWorker.addEventListener('error', (event) => {
      const error = new Error(event.message || 'The embedding worker stopped unexpectedly.');
      for (const pending of pendingEmbeddings.values()) pending.reject(error);
      pendingEmbeddings.clear();
      embedWorker?.terminate();
      embedWorker = undefined;
    });
  }
  return embedWorker;
}

function embed(texts: string[], progress?: (done: number, total: number, status?: string) => void): Promise<Float32Array> {
  const id = ++embedRequestId;
  return new Promise((resolve, reject) => {
    pendingEmbeddings.set(id, { resolve, reject, progress });
    getEmbedWorker().postMessage({ id, texts });
  });
}

async function createIndex(): Promise<void> {
  if (!selectedText.length || !rows.length) return;
  const button = $('#build-button') as HTMLButtonElement; button.disabled = true; button.innerHTML = '<span class="loading-pulse"></span> Building…';
  records = makeRecords(rows, selectedText, idColumn);
  if (!records.length) { $('#column-setup').insertAdjacentHTML('beforeend', '<div class="error-box">No rows contain text in the selected columns.</div>'); button.disabled=false; button.innerHTML='Create embeddings &amp; build index <span>→</span>'; return; }
  const usePreparedSample = Boolean(bundledAmazonVectors) &&
    selectedText.length === bundledAmazonTextColumns.length &&
    selectedText.every((column, i) => column === bundledAmazonTextColumns[i]);
  setStatus(usePreparedSample ? 'Loading prepared Amazon product embeddings' : 'Loading embedding model (first use downloads it to this browser)', 2);
  const embedStarted = performance.now();
  try {
    if (usePreparedSample) {
      vectors = bundledAmazonVectors;
      if (!vectors || vectors.length !== records.length * 384) throw new Error('Prepared Amazon vectors are missing or invalid.');
    } else {
      vectors = await embed(records.map((record) => record.text), (done, total, status) => {
        if (status) setStatus(status, 3);
        else setStatus(`Embedding records · ${done.toLocaleString()} of ${total.toLocaleString()}`, 5 + 72 * done / total);
      });
    }
    const embedMs = usePreparedSample ? 0 : performance.now() - embedStarted;
    const indexStarted = performance.now();
    const dimensions = vectors.length / records.length;
    index = await buildIndex(vectors, records.length, dimensions, (done, total) => {
      setStatus(done ? 'Building C++ WebAssembly bucket index' : 'Loading C++ WebAssembly search engine', done ? 90 : 78);
    });
    indexBuildMs = performance.now() - indexStarted;
    vectors = undefined;
    embeddingMs = embedMs;
    setStatus('Index ready', 100);
    button.innerHTML = 'Index ready ✓';
    showIndexReady();
    $('#search-workspace').scrollIntoView({ behavior: 'smooth', block: 'start' });
  } catch (error) {
    setStatus(`Could not build index: ${error instanceof Error ? error.message : error}`, 100);
    button.disabled = false; button.innerHTML = 'Retry embeddings &amp; index <span>→</span>';
  }
}
let embeddingMs = 0;
let indexBuildMs = 0;

function showIndexReady(): void {
  if (!index) return;
  $('#search-workspace').removeAttribute('hidden');
  $('#index-stats').innerHTML = `<div><b>${records.length.toLocaleString()}</b><small>records</small></div><div><b>${index.dimensions}</b><small>dimensions</small></div><div><b>${(indexBuildMs / 1000).toFixed(1)}s</b><small>C++ index build</small></div><div title="Float vectors retained in WebAssembly, hyperplanes, bucket tables, int8 vectors and scales. Excludes model weights, records and allocator overhead."><b>${bytes(index.memoryBytes)}</b><small>C++ index payload</small></div>`;
  setStatus(`Ready · embedded in ${(embeddingMs / 1000).toFixed(1)} s · bucket index built in ${(indexBuildMs / 1000).toFixed(2)} s`, 100);
}

async function runSearch(): Promise<void> {
  if (!index) return;
  const query = ($('#query') as HTMLInputElement).value.trim(); if (!query) return;
  const button = document.querySelector<HTMLButtonElement>('.search-button')!;
  button.disabled = true; button.innerHTML = '<span class="loading-pulse"></span> Searching…';
  $('#search-summary').innerHTML = '<div class="searching">Embedding query and probing nearby buckets…</div>';
  try {
    const embeddedAt = performance.now();
    const queryVector = await embed([query]);
    const queryEmbedMs = performance.now() - embeddedAt;
    const topK = Number(($('#top-k') as HTMLSelectElement).value);
    const probes = Number(($('#probe-count') as HTMLSelectElement).value);
    const start = performance.now();
    const approximate = searchIndex(index, queryVector, records, topK, probes);
    const searchMs = performance.now() - start;
    let exact: ReturnType<typeof exactSearch> | undefined;
    let exactMs = 0;
    if (($('#compare') as HTMLInputElement).checked) {
      const exactStart = performance.now(); exact = exactSearch(index, queryVector, records, topK); exactMs = performance.now() - exactStart;
    }
    const recall = exact ? exact.filter((expected) => approximate.hits.some((hit) => hit.row === expected.row)).length / exact.length : null;
    $('#search-summary').innerHTML = `<div class="summary-strip"><div><b>${searchMs.toFixed(2)} ms</b><small>bucket search</small></div><div><b>${queryEmbedMs.toFixed(1)} ms</b><small>query embedding</small></div><div><b>${approximate.candidates.toLocaleString()}</b><small>${approximate.fallback?'exact fallback':'candidate rows scored'}</small></div>${exact ? `<div><b>${exactMs.toFixed(2)} ms</b><small>exact cosine</small></div><div><b>${(recall! * 100).toFixed(0)}%</b><small>recall@${topK} vs exact</small></div>` : ''}</div><p class="honesty-note">${exact ? 'Recall is overlap with this dataset’s exact cosine top results; it is not human relevance.' : 'Scores are cosine similarities. Enable “Compare with exact” to measure overlap with exact search.'}</p>`;
    renderResults(approximate.hits);
  } catch (error) { $('#search-summary').innerHTML = `<div class="error-box">Search failed: ${escape(error instanceof Error ? error.message : error)}</div>`; }
  finally { button.disabled = false; button.innerHTML = 'Search <span>↗</span>'; }
}

function renderResults(hits: { record: SearchRecord; score: number; row: number }[]): void {
  const target = $('#results');
  if (!hits.length) { target.innerHTML = '<div class="empty-state">No results were found.</div>'; return; }
  target.innerHTML = `<div class="results-heading"><h3>Results</h3><span>Ranked by cosine similarity</span></div>${hits.map(({ record, score, row }, i) => {
    const titleKey = selectedText[0];
    const title = scalarMeaningful(record.metadata[titleKey]) || record.text;
    const imageUrl = findImageUrl(record.metadata);
    const image = imageUrl ? `<img class="result-image" src="${escape(imageUrl)}" alt="" loading="lazy" onerror="this.remove()">` : '';
    const meta = Object.entries(record.metadata).filter(([key, value]) => key !== titleKey && key.toLowerCase() !== 'text' && value !== null && value !== '').slice(0, 6).map(([key, value]) => `<span><b>${escape(key)}:</b> ${escape(scalarMeaningful(value).slice(0, 100))}</span>`).join('');
    const allFields = escape(JSON.stringify(record.metadata, (_key, value) => typeof value === 'bigint' ? value.toString() : value, 2));
    return `<article class="result-card">${image}<div class="result-content"><div class="result-rank">${String(i + 1).padStart(2, '0')} <span>ROW ${row + 1}</span></div><h4>${escape(title.slice(0, 180))}</h4><p>${escape(record.text.slice(0, 440))}${record.text.length > 440 ? '…' : ''}</p><div class="result-meta">${meta}</div><details class="all-fields"><summary>All fields</summary><pre>${allFields}</pre></details></div><div class="result-score"><small>COSINE</small><b>${score.toFixed(3)}</b><i><em style="width:${Math.max(4,Math.min(100,score*100))}%"></em></i></div></article>`;
  }).join('')}`;
}

function findImageUrl(value: unknown, key = ''): string | undefined {
  if (typeof value === 'string') return /image|photo|thumbnail|picture/i.test(key) && /^https?:\/\//i.test(value) ? value : undefined;
  if (Array.isArray(value)) { for (const item of value) { const found = findImageUrl(item, key); if (found) return found; } }
  else if (value && typeof value === 'object') { for (const [childKey, item] of Object.entries(value)) { const found = findImageUrl(item, childKey); if (found) return found; } }
  return undefined;
}

shell();
