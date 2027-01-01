# Building the binaries

The release zip contains `llama-server.exe`, `llama-bench.exe`, `llama-perplexity.exe`, `llama-completion.exe`, `llama-swap-tensor.exe` and `llama-quantize.exe`, all static ARM64 Windows executables. Build them yourself only if you want to change the code; otherwise use the zip.

The branch is `oryon-v1` of the fork `matsutitech3/llama.cpp` (OpenCL backend with the hybrid mode, the QSA attention kernels and the Adreno fixes on top of upstream ggml-org/llama.cpp).
Nothing here is submitted upstream.

## Option A: natively on Windows 11 ARM64

Follow the upstream OpenCL guide for the tool setup (Git, CMake 3.29+, Clang 19, Ninja, Visual Studio or Build Tools, OpenCL headers and ICD loader): `docs/backend/OPENCL.md`, section "Windows 11 Arm64". Then configure with the flags the release build uses:

```powershell
cd ~/dev/llm/llama.cpp
mkdir build; cd build
cmake .. -G Ninja `
  -DCMAKE_TOOLCHAIN_FILE="$HOME/dev/llm/llama.cpp/cmake/arm64-windows-llvm.cmake" `
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$HOME/dev/llm/opencl" `
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF `
  -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_TARGET_VERSION=300 `
  -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF `
  -DGGML_CPU_ARM_ARCH="armv8.6-a+dotprod+i8mm+bf16+fp16" `
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
ninja llama-server llama-bench llama-perplexity llama-completion llama-quantize llama-swap-tensor
```

The release binaries use the built-in OpenCL kernels (`GGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF`), so nothing is downloaded at build or run time. The native route was not the one used for the release zip; if it fails on your machine please open an issue.
`GGML_CPU_ARM_ARCH` assumes i8mm, bf16 and fp16 on every core. The tested Oryon cores have them; for a first-generation chip check `llama-bench` system info before relying on it.

## Option B: cross-build from Linux with zig (how the release zip was made)

Needs Linux, CMake, Ninja, Python with `ziglang` (`pip install ziglang`), the Khronos OpenCL headers and an import library for `OpenCL.dll` built from the Khronos ICD loader for `aarch64-windows-gnu`.
`build/zigw/` holds the three wrapper scripts (`zig-cc`, `zig-c++`, `windres`); `build/build-release.sh` runs the configure and build and creates the zip.

```bash
export OPENCL_HEADERS=$HOME/OpenCL-Headers OPENCL_LIB=$HOME/ocl/libOpenCL.dll.a
scripts/oryon/build/build-release.sh /path/to/build-dir
```

The server needs the chat page. The build downloads it from Hugging Face; without access, build it once with npm 12 (npm 10 rejects the lock file) and the same build picks it up:

```bash
cmake -B /path/to/build-dir -DLLAMA_BUILD_UI=ON . && ninja -C /path/to/build-dir llama-ui-assets   # lays out the sources, may fail at npm ci
cd /path/to/build-dir/ui/apps/chat/ui-src/apps/chat && npx -y npm@12 ci && LLAMA_UI_OUT_DIR=/tmp/uidist npm run build
cp -r /tmp/uidist <source>/ui/apps/chat/dist
```

The script prints the SHA256 of the zip. The Linux and Windows builds of the same commit produced different absolute speeds by up to about 0.8 tok/s in our experience, so compare speeds only between builds from the same toolchain.

## Verifying a build

```powershell
.\oryon-check.ps1                 # pp2048 / tg128 (4 minutes)
```

and the soak test `scripts\oryon\dev\soak.ps1` (about 20 minutes): 160 unique 2K-token prompts over 4 slots, which must complete without the server dying.
