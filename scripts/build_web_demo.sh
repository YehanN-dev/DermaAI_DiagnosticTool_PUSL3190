#!/usr/bin/env bash
# Put the browser demo together in _site: page, model, sample images and the ONNX runtime.
set -euo pipefail
cd "$(dirname "$0")/.."
ORT=1.31.1
rm -rf _site && mkdir -p _site/ort
cp web_demo/* _site/
[ -n "${SKIP_SAMPLES:-}" ] || python scripts/fetch_demo_samples.py _site/samples
tmp=$(mktemp -d)
(cd "$tmp" && npm pack --silent "onnxruntime-web@$ORT" > /dev/null && tar xzf ./*.tgz)
cp "$tmp"/package/dist/{ort.wasm.min.mjs,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} _site/ort/
rm -rf "$tmp"
du -sh _site
