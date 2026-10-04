#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLVM_DIR="${SCRIPT_DIR}/formosa-llvm"
export FORMOSA_TOOLS="${LLVM_DIR}/install"

cd "${LLVM_DIR}"

# Build LLVM
cmake -B llvm_build -G Ninja -S llvm \
  -D CMAKE_INSTALL_PREFIX=$FORMOSA_TOOLS \
  -D LLVM_ENABLE_PROJECTS="clang;lld;lldb" \
  -D CMAKE_BUILD_TYPE=Release \
  -D LLVM_DEFAULT_TARGET_TRIPLE=riscv64-unknown-elf \
  -D LLVM_TARGETS_TO_BUILD="RISCV;X86;NVPTX" \
  -D LIBCLC_TARGETS_TO_BUILD="riscv64-unknown-elf" \
  -D BUILD_SHARED_LIBS=ON \
  -D LLVM_USE_LINKER=lld \
  -D LLVM_ENABLE_BINDINGS=OFF \
  -D LLDB_ENABLE_LIBEDIT=ON \
  -D LLDB_ENABLE_PYTHON=ON

cmake --build llvm_build --target install

# Build compiler-rt
cmake -B build -G Ninja -S compiler-rt \
  -D CMAKE_INSTALL_PREFIX=$FORMOSA_TOOLS \
  -D CMAKE_C_COMPILER_TARGET="riscv64-unknown-elf" \
  -D CMAKE_ASM_COMPILER_TARGET="riscv64-unknown-elf" \
  -D COMPILER_RT_DEFAULT_TARGET_ONLY=ON \
  -D COMPILER_RT_BAREMETAL_BUILD=ON \
  -D COMPILER_RT_BUILD_BUILTINS=ON \
  -D COMPILER_RT_BUILD_LIBFUZZER=OFF \
  -D COMPILER_RT_BUILD_MEMPROF=OFF \
  -D COMPILER_RT_BUILD_PROFILE=OFF \
  -D COMPILER_RT_BUILD_SANITIZERS=OFF \
  -D COMPILER_RT_BUILD_XRAY=OFF \
  -D CMAKE_C_COMPILER_WORKS=1 \
  -D CMAKE_CXX_COMPILER_WORKS=1 \
  -D CMAKE_SIZEOF_VOID_P=4 \
  -D CMAKE_C_COMPILER="$FORMOSA_TOOLS/bin/clang" \
  -D CMAKE_C_FLAGS="-march=rv64im_zicsr_zicond -mabi=lp64 -mno-relax -mcmodel=medany" \
  -D CMAKE_ASM_FLAGS="-march=rv64im_zicsr_zicond -mabi=lp64 -mno-relax -mcmodel=medany" \
  -D CMAKE_AR=$FORMOSA_TOOLS/bin/llvm-ar \
  -D CMAKE_NM=$FORMOSA_TOOLS/bin/llvm-nm \
  -D CMAKE_RANLIB=$FORMOSA_TOOLS/bin/llvm-ranlib \
  -D LLVM_CONFIG_PATH=$FORMOSA_TOOLS/bin/llvm-config \
  -D COMPILER_RT_BUILD_CTX_PROFILE=OFF

cmake --build build --target install
rm -f $FORMOSA_TOOLS/lib/clang/20/lib/linux
ln -s $FORMOSA_TOOLS/lib/linux $FORMOSA_TOOLS/lib/clang/20/lib

# Build newlib
if [ ! -d "newlib" ]; then
    git clone https://github.com/millaker/newlib.git
fi
cd newlib && git checkout 363357c023ce01e936bdaedf0f479292a8fa4e0f
./configure --prefix=$FORMOSA_TOOLS \
    --target=riscv64-unknown-elf \
    CC_FOR_TARGET="$FORMOSA_TOOLS/bin/clang -march=rv64im_zicsr_zicond \
    -mno-relax -mcmodel=medany \
    -Wno-error-implicit-function-declaration \
    -Wno-unused-command-line-argument \
    -Wno-error=int-conversion" \
    AS_FOR_TARGET="$FORMOSA_TOOLS/bin/llvm-as -march=rv64im -mabi=lp64" \
    AR_FOR_TARGET=$FORMOSA_TOOLS/bin/llvm-ar \
    LD_FOR_TARGET=$FORMOSA_TOOLS/bin/llvm-ld \
    RANLIB_FOR_TARGET=$FORMOSA_TOOLS/bin/llvm-ranlib

make -j$(nproc) && make install
