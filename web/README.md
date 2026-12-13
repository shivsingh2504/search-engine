# Browser build and free hosting

This is the static browser version of the dataset search interface. It accepts CSV, JSONL, and Parquet files, suggests text and ID columns, runs `all-MiniLM-L6-v2` embeddings in the browser, builds a multi-table random-hyperplane bucket index, and returns cosine-ranked results with the original metadata. The optional exact comparison reports overlap with exact cosine top-k on the same uploaded dataset.

Visitors can upload their own file or choose the bundled 2,000-product Amazon Parquet sample from the search page to try the full workflow without preparing a dataset.

The browser downloads the quantized embedding model from Hugging Face the first time someone builds an index. A Web Worker runs embedding inference so long builds do not block page interactions. The dataset and query text are processed locally; only model files are fetched. Device memory and speed limit practical dataset size. Browser data and indices are in memory for the current tab and disappear on reload.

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
