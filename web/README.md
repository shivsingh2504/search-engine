# Browser build and free hosting

This is the static browser version of the dataset search interface. It accepts CSV, JSONL, and Parquet files, suggests text and ID columns, runs `all-MiniLM-L6-v2` embeddings in the browser, builds a multi-table random-hyperplane bucket index, and returns cosine-ranked results with the original metadata. The optional exact comparison reports overlap with exact cosine top-k on the same uploaded dataset.

Visitors can upload their own file or choose the bundled 2,000-product Amazon Parquet sample from the search page to try the full workflow without preparing a dataset.

The Amazon sample ships with precomputed, normalized `all-MiniLM-L6-v2` vectors for its `title` and `features` fields. This skips the 2,000-record embedding pass when building the demo index; users can change fields, which switches back to on-device embedding. The query model still loads on the first search. Rebuild the sample vectors from the repository root with `python web/scripts/build_amazon_sample_embeddings.py`.

Probe choices are 16 through 4096. The app starts at 16 probes for corpora below one million rows and 2048 for larger corpora; users can change this for their data. These defaults reflect a 2,000-row Amazon sample and a 1,183,514-vector GloVe run, not a guarantee for other datasets.

The browser downloads the quantized embedding model from Hugging Face the first time someone builds an index for their own data, or performs a query on the prepared Amazon sample. A Web Worker runs embedding inference so long builds do not block page interactions. The dataset and query text are processed locally; only model files are fetched. Device memory and speed limit practical dataset size. Browser data and indices are in memory for the current tab and disappear on reload.

The browser runs the same `cpp/bucket_index.cpp` implementation compiled to WebAssembly by Emscripten. Generated `cpp_bucket.js` and `cpp_bucket.wasm` files are checked in under `public/wasm` so local Vite development works without installing Emscripten; the Docker build regenerates them from the C++ sources. The browser prepares embeddings and random hyperplanes, then the C++ WebAssembly module builds bucket codes, probes buckets, scores the int8 candidate vectors, reranks with retained float vectors, and performs the optional exact-search comparison. The native pybind11 extension remains available to the Python app and benchmark. No uploaded dataset or query text is sent to the Render service.

## Run locally

```powershell
cd web
npm ci
npm run dev
```

## Deploy on Render Free

The root `render.yaml` defines one Docker-based web service with `plan: free`. Connect the repository to Render and deploy the Blueprint. The container compiles the C++ bucket engine to WebAssembly, builds the Vite app, and serves the output with a small Node HTTP server; it does not install Python, PyTorch, or the native extension. `/healthz` is checked by Render. The app uses no runtime disk: dataset rows and embeddings remain in the visitor's browser and are cleared on reload.

Render Free web services sleep after 15 minutes without traffic and can take about a minute to wake. The workspace has a shared monthly allowance for Free instance hours, outbound bandwidth, and build minutes. There is no persistent disk, so only the built app is present in the container. Keep the Render service on the Free plan and do not add a payment method; if shared quotas are exhausted without one, Render suspends service or pauses builds until the allowance resets.

## Local benchmark observations

These are single-run measurements for the current code on the local Windows 11 machine (12 logical CPUs, Python 3.12.10, NumPy 2.5.4). They are not resume claims or guarantees for other hardware. Amazon uses 20 varied text queries, `title` + `features`, top-10, and 16 tables × 5 bits. In the browser/WebAssembly run, 16 probes scored 1,401 rows on average (70.1% of 2,000), with 94.5% mean recall@10 and 70% minimum per-query recall; median bucket search was 1.1 ms in that sweep. At 32 probes, the browser scored 1,683 rows, mean recall was 98.5% (90% minimum), and median bucket search was 1.2 ms. Exact search was around 0.5–1.0 ms median across two short passes, so this small corpus does not establish a speed advantage. At 64 probes, recall reached 100% while the index scored 1,908 rows on average; at 256 and 512 it scored every row.

The native C++ extension benchmark on GloVe-100-angular used 200 queries starting at held-out test row 1,000, top-5, 14 bits × 16 tables, and single-threaded NumPy/OpenBLAS. Exact search measured 45.921 ms median and 56.435 ms p90. The bucket index measured 4.771/7.722 ms at 512 probes (81.6% recall@5, 101,612 mean rows scored), 7.778/12.186 ms at 1,024 (91.4%, 176,294 rows), 13.088/19.775 ms at 2,048 (97.4%, 297,765 rows), and 21.574/30.799 ms at 4,096 (99.3%, 475,667 rows). Index build was 3.898 s; reported index-array memory was 642.32 MiB versus 451.47 MiB for exact vectors. This tests the native C++ extension on Windows; browser WebAssembly performance on a million-row corpus remains unmeasured.
