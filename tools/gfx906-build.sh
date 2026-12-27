#!/bin/bash
# Build the `strata` engine for AMD gfx906 (MI50) from this checkout.
# Run inside rocm/dev-ubuntu-24.04:6.4.4-complete with the repo mounted at /src and output at /out.
# See docs/gfx906-build-attempts.md for why each flag is what it is.
set -e
command -v cmake >/dev/null 2>&1 || { apt-get update -qq; apt-get install -y -qq cmake; }
command -v ninja >/dev/null 2>&1 || { apt-get install -y -qq ninja-build; }
EX="-include strata_hip.h -isystem /src/engine/include/strata/platform/hip_compat -isystem /opt/rocm/include"
cmake -G Ninja -S engine -B /out/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang \
  "-DCMAKE_C_FLAGS=" \
  -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_PORTABLE=ON -DSTRATA_GEOMETRY=q4_lite -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DCMAKE_SKIP_INSTALL_RULES=ON \
  "-DCMAKE_CXX_FLAGS=$EX" \
  "-DCMAKE_HIP_FLAGS=$EX"
cmake --build /out/build --target strata -j "${JOBS:-4}"
/out/build/strata --version
/out/build/strata --geometry
