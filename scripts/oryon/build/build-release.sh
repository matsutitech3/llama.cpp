#!/bin/bash
# build-release.sh <build-dir> -- cross-build the oryon release binaries from Linux with zig and zip them.
# Needs: cmake, ninja, llvm-ar, python3 with ziglang, $OPENCL_HEADERS (Khronos headers), $OPENCL_LIB (libOpenCL.dll.a for aarch64-windows-gnu).
# The Q4/iq4_nl quantizer in the zip must be the known-good one used to produce the validated model (see docs/oryon/BUILD.md).
set -e
B=${1:?usage: build-release.sh <build-dir>}
SRC=$(cd "$(dirname "$0")/../../.." && pwd)
W=$(cd "$(dirname "$0")/zigw" && pwd)
: "${OPENCL_HEADERS:?set OPENCL_HEADERS}" "${OPENCL_LIB:?set OPENCL_LIB}"
cmake -S "$SRC" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
 -DCMAKE_C_COMPILER=$W/zig-cc -DCMAKE_CXX_COMPILER=$W/zig-c++ -DCMAKE_AR=$(command -v llvm-ar || command -v llvm-ar-18) \
 -DCMAKE_RC_COMPILER=$W/windres -DCMAKE_SYSTEM_NAME=Windows -DCMAKE_SYSTEM_PROCESSOR=ARM64 \
 -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENCL=ON -DGGML_OPENCL_EMBED_KERNELS=ON \
 -DGGML_OPENCL_TARGET_VERSION=300 -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF -DGGML_OPENMP=OFF \
 -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+bf16+fp16 -DOpenCL_INCLUDE_DIR=$OPENCL_HEADERS -DOpenCL_LIBRARY=$OPENCL_LIB \
 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
ninja -C "$B" llama-server llama-bench llama-perplexity llama-completion llama-quantize llama-swap-tensor
REV=$(git -C "$SRC" rev-parse --short HEAD)
Z="$B/oryon-win-arm64-$REV.zip"; rm -f "$Z"
(cd "$B/bin" && zip -q "$Z" llama-server.exe llama-bench.exe llama-perplexity.exe llama-completion.exe llama-quantize.exe llama-swap-tensor.exe)
echo "$Z"; sha256sum "$Z"
