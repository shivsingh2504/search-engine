FROM emscripten/emsdk:7.0.5 AS wasm-build
WORKDIR /src
COPY cpp/bucket_index.hpp cpp/bucket_index.cpp cpp/wasm_bindings.cpp ./
RUN mkdir -p /out && em++ bucket_index.cpp wasm_bindings.cpp \
    -std=c++20 -O3 -msimd128 -fexceptions \
    -s DISABLE_EXCEPTION_CATCHING=0 \
    -s MODULARIZE=1 -s EXPORT_ES6=1 \
    -s EXPORTED_RUNTIME_METHODS='["HEAPU8","HEAPU32","HEAPF32"]' \
    -s ENVIRONMENT=web,worker \
    -s ALLOW_MEMORY_GROWTH=1 -s MAXIMUM_MEMORY=4294967296 \
    -s INITIAL_MEMORY=67108864 \
    -s EXPORTED_FUNCTIONS='["_malloc","_free","_bucket_create","_bucket_destroy","_bucket_search","_bucket_exact_search","_bucket_vector_bytes","_bucket_hyperplane_bytes","_bucket_table_bytes","_bucket_quantized_bytes"]' \
    -o /out/cpp_bucket.js

FROM node:22-alpine AS build
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN mkdir -p public/wasm
COPY --from=wasm-build /out/cpp_bucket.js public/wasm/
COPY --from=wasm-build /out/cpp_bucket.wasm public/wasm/
RUN npm run build

FROM node:22-alpine AS runtime
ENV NODE_ENV=production
WORKDIR /app
COPY --from=build /app/web/dist ./dist
COPY web/server.mjs ./server.mjs
EXPOSE 10000
CMD ["node", "server.mjs"]


