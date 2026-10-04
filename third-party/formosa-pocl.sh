#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POCL_DIR="${SCRIPT_DIR}/formosa-pocl"
POCL_INSTALL="${POCL_DIR}/install"
FORMOSA_LLVM_INSTALL="${FORMOSA_LLVM_ROOT:-${SCRIPT_DIR}/formosa-llvm/install}"
SIMTSIM_ROOT="${SIMTSIM_ROOT:-${SIMTSIM_INSTALL_DIR:-$(pwd)/install}}"

cd "${POCL_DIR}"

cmake -B build -G Ninja \
    -D CMAKE_INSTALL_PREFIX="${POCL_INSTALL}" \
    -D CMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -D CMAKE_INSTALL_RPATH_USE_LINK_PATH=ON \
    -D WITH_LLVM_CONFIG="${FORMOSA_LLVM_INSTALL}/bin/llvm-config" \
    -D ENABLE_SIMTSIM=ON \
    -D SIMTSIM_ROOT="${SIMTSIM_ROOT}" \
    -D ENABLE_HOST_CPU_DEVICES=OFF \
    -D LLC_TRIPLE=x86_64-unknown-linux-gnu \
    -D ENABLE_CUDA=OFF \
    -D ENABLE_TCE=OFF \
    -D ENABLE_HSA=OFF \
    -D ENABLE_VULKAN=OFF \
    -D ENABLE_LEVEL0=OFF \
    -D ENABLE_LATEST_CXX_STD=ON \
    -D ENABLE_LIBLLVMOPENCL=ON \
    -D ENABLE_ICD=OFF

cmake --build build -t install
