# Building Strata for gfx906 (MI50) on strata-dev — attempt log

Build box: LXC 111 (unprivileged), image `rocm/dev-ubuntu-24.04:6.4.4-complete`, cmake 3.28.3, ninja 1.11.1, 8 cores / 32 GB.
Source: this checkout (main, geometry q4_lite). All attempts are chronological; the working solution is at the end.

## A1 — wrong image tag, missing toolchain
- `rocm/dev-ubuntu-24.04:6.4.4` (plain `dev`): `find_package(hipblas)` fails — no hipblas cmake config in the image; apt cannot install `hipblas-dev` from it.
- `-full` tags do not exist on Docker Hub for this image; the correct suffix is `-complete`.
- `-complete` has no cmake/ninja on PATH — the build script installs them on the fly.

## A2 — build output through the mp0 mount
`/mnt/pve/data_nvme/strata-build` (mp0 into the CT): writes fail with Permission denied inside an unprivileged container even though the mount is rw — the host dir must be chowned to the container's mapped root (`chown 100000:100000`).

## A3 — docker inside the LXC
The `docker-default` AppArmor profile cannot load inside an unprivileged LXC: run with `--security-opt apparmor=unconfined --security-opt seccomp=unconfined`.

## A4 — compat-header gaps in TUs that never include `cuda_runtime.h`
`native_ple_postops.cu` failed on `__forceinline__` / `uint8_t`: the gfx906 compat layer only applies to TUs that include the shim. Fix: force-include the compat header on every compile (see A7).

## A5 — symbol inventory instead of TU-by-TU whack-a-mole
Inventory once (grep `cuda[A-Za-z0-9]+` over engine/src + engine/include, subtract names the shim already defines): 55 names had HIP equivalents but were missing from `strata_hip.h` — added as one `#define` block (device attributes incl. `Integrated`, error enumerators, structs like `cudaPointerAttributes`, graph/stream/occupancy names). The same file also needs `__host__`/`__device__`/`__forceinline__` defined as clang attributes when `__HIPCC__` is set but the hip wrapper is not active (plain-CXX pass).

## A6 — guard asymmetry at link time
Link failed on `ad102_qsa_gate_quantize`: the host guards (`q4_opt.hpp`, `native_mmvq.hpp`, `verify.cpp`) test `!defined(__HIPCC__)`. On hipcc `__HIPCC__` is defined even on the host pass, so the `.cu` definition is guarded out; a plain-CXX build without `__HIPCC__` compiles the `.cpp` call anyway → undefined symbol. Fix: define `__HIPCC__` for the CXX pass too, so host and device TUs agree.

## A7 — wrong compiler for CPU-only sources (hipcc as global CXX)
Making hipcc the global CXX breaks CPU-only TUs: `q4_moe_cpu.cpp` calls `__builtin_cpu_init` / `__builtin_cpu_supports` (x86 cpuid dispatch, guarded in the sources only against `__SYCL_DEVICE_ONLY__`). Under hipcc the file is also compiled for the gfx906 device pass, where x86 builtins do not exist → "builtin is not supported on this target".
Do NOT make hipcc the global CXX. Keep plain clang as CXX/C (x86); x86 builtins then work, and the `__host__`/`__device__`/`__forceinline__` keywords needed by the engine headers are supplied by the force-included `strata_hip.h` + `__HIPCC__` (clang accepts them as attributes on any target). hipcc is used only as the HIP compiler for `.cu`.

## Working solution
    cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=/opt/rocm/bin/clang \
      -DCMAKE_CXX_COMPILER=/opt/rocm/bin/clang++ \
      -DCMAKE_HIP_COMPILER=/opt/rocm/bin/hipcc \
      -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF \
      -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_PORTABLE=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_PREFIX_PATH=/opt/rocm \
      "-DCMAKE_C_FLAGS=-D__HIPCC__ -include strata_hip.h -isystem engine/include/strata/platform/hip_compat -isystem /opt/rocm/include" \
      (same flags for CXX and HIP)
    cmake --build build --target strata

Repo-side additions required: the `#define` block in `engine/include/strata/platform/hip_compat/strata_hip.h` (A5) and the attribute guard block (A5). Result (2026-12-27, strata-dev CT 111): build completed - `strata 0.1.96`, geometry q4_lite, binary at /out/build/strata. The two repo-side patch blocks in strata_hip.h (A5 mappings + attribute guards, and the device-pass no-op for x86 cpu builtins) are part of the solution.

Reproducible script: `tools/gfx906-build.sh` in this branch.

## Deploy attempt on strata-exp (CT 110)
- Binary + rocm runtime on CT 110: `--version` / `--geometry` fine, minimal single-kernel probe executed on the card (gfx906 execution path confirmed from 110).
- End-to-end generate on the live model (Qwen3.8-Flash-Next GSQ-RCO IQ2_XS) fails at pack load:
  `native_experts.txt: layer 0 blob is 1510400 B but its formats make 966656`.
  The head build's native format table (q4_lite geometry, types 22/42) does not match this model's stored IQ2_S blob sizes; the packaged image engine (0.2.18.1) has the matching table and serves the same pack fine. A freshly regenerated pack (terminal/tools/iq_pack.py) produces identical metadata - the mismatch is in the engine build, not in the pack.
  -> end-to-end on 110 needs either an engine built with the matching geometry/quant table, or the image engine. GPU note: engine on 109 holds ~33/34 GB VRAM, so any real run on 110 also requires an exclusive-card window (single engine per card).

### Follow-up: the rocBLAS/Tensile blocker (resolved)
The 6.4.4 runtime has no gfx906 Tensile set (SIGABRT at first rocBLAS use), while ROCm 7.2.1 does - the community image proves it, and a Tensile .dat from 7.2.1 is not readable by the 6.4.4 client. A binary built against 6.4.4 also cannot run in 7.2.1 (DT_NEEDED libhipblas.so.2 / libamdhip64.so.6 vs .so.3 / .so.7). The consistent deployment is therefore build+run on 7.2.1: `rocm/dev-ubuntu-24.04:7.2.1-complete` (hipblas-dev present) + the gfx906 Tensile files mounted in. The engine on CT 110 then reaches model load with everything validated (native table ok for Q2_0, 256k context, resident experts in RAM) and fails only when another engine holds the card - one engine per MI50.

### Working deploy on CT 110 (final recipe, verified end-to-end)
Build side (CT 111 or inside the image): official `rocm/dev-ubuntu-24.04:7.2.1-complete` (has hipblas-dev), apt cmake+ninja, same flags as the winning gfx906 attempt (C=plain clang from /opt/rocm/lib/llvm/bin, CXX=hipcc, HIP=clang++, force-include strata_hip.h on CXX+HIP, arch gfx906), geometry per model family: `flash_next` for Qwen3.8-Flash-Next, `q4_lite` for Qwen4-35B-A3B.
Run side (CT 110): same official 7.2.1 image + the gfx906 rocBLAS Tensile set mounted in (extracted from `xxdoman/strata-mi50:latest`, compatible because both are 7.2.1); run.sh installs python3+numpy+regex+jinja2 on first start, exports PYTHONPATH, `python3 -m serve.server --engine strata --config ... --port 8086` (the server binds `--port`; the `port` key in the JSON config is not the bind port); container `--restart unless-stopped`, CT onboot 1, docker.service enabled -> restarting CT 110 brings the engine up. One engine per MI50: CT 109's engine must be stopped before CT 110 loads a model.
