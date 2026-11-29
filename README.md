# SIMTSIM

SIMTSIM is a fast Formosa GPGPU ISS exploiting host platform parallelism.

## Publication & Citation

If you use SIMTSIM in your research, please cite our paper:

> Chih-Mao Lin, Liang-Chou Chen, Yu-Yu Hsiao, Meng-Tsung Tsai, and Chung-Ho Chen. 2026. **SIMTSim: Exploiting Hardware Platform Parallelism for GPGPU Instruction Set Simulation**. *ACM Transactions on Architecture and Code Optimization*. DOI: [10.1145/3849876](https://dl.acm.org/doi/10.1145/3849876)

```bibtex
@article{Lin_2026,
  title = {SIMTSim: Exploiting Hardware Platform Parallelism for GPGPU Instruction Set Simulation},
  author = {Lin, Chih-Mao and Chen, Liang-Chou and Hsiao, Yu-Yu and Tsai, Meng-Tsung and Chen, Chung-Ho},
  journal = {ACM Transactions on Architecture and Code Optimization},
  year = {2026},
  month = {Oct},
  publisher = {Association for Computing Machinery (ACM)},
  doi = {10.1145/3849876},
  url = {https://doi.org/10.1145/3849876}
}
```

## Full simulator prerequisites

- CMake 3.28+
- Ninja build system
- C++20 compliant host compiler (GCC 13+ or Clang)
- CUDA Toolkit
- LLVM prerequisites
- PoCL prerequisites

## Build

### Standalone CPU AOT library

The scalar CPU AOT C API runs work-groups from a caller-owned guest memory
image. On x86-64 Linux it uses LLVM 20.1 with its native target, the fmt and
SoftFloat submodules, a C++20 compiler, and a four-lane guest warp.

```bash
git submodule update --init -- third-party/fmt third-party/softfloat
cmake -S . -B build-cpu -G Ninja -DSIMTSIM_CPU_AOT_ONLY=ON \
    -DLLVM_DIR=/path/to/llvm/lib/cmake/llvm -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PWD/install" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build build-cpu
ctest --test-dir build-cpu --output-on-failure
cmake --install build-cpu
```

Consumers include `<simtsim/cpu_aot.h>` and link `simtsim::cpu_aot` from
`find_package(Simtsim CONFIG REQUIRED)`. Point `CMAKE_PREFIX_PATH` at the
installation when configuring the consumer.

The work-group thread count determines how many four-lane warps to launch.
Every lane in those warps starts at the entry PC. FORMOSA guest startup reads
`mhartid` and `WGInfo.num_threads` so that padding lanes exit before running
the OpenCL kernel body.

### Native Toolchain

Build Formosa LLVM, bootstrap SIMTSIM, and build PoCL using the provided scripts:

```bash
git submodule update --init --recursive
# Build Formosa LLVM
bash third-party/formosa-llvm.sh

# Bootstrap SIMTSIM (required by PoCL)
cmake -B build -G Ninja -D CMAKE_INSTALL_PREFIX=$(pwd)/install -D ENABLE_CL=OFF
cmake --build build -t install

# Build PoCL with SIMTSIM driver support
bash third-party/formosa-pocl.sh

# Build SIMTSIM with OpenCL
cmake -B build -G Ninja -D CMAKE_INSTALL_PREFIX=$(pwd)/install -D ENABLE_CL=ON
cmake --build build
```

### Custom Toolchain

If using existing or custom installations of Formosa LLVM and PoCL:

```bash
cmake -B build -G Ninja \
    -D CMAKE_INSTALL_PREFIX=$(pwd)/install \
    -D FORMOSA_LLVM_ROOT=/path/to/llvm/install \
    -D SIMTSIM_POCL_ROOT=/path/to/pocl/install \
    -D ENABLE_CL=ON

cmake --build build
cmake --install build
```

---

## Testing & Execution

### Running the Test Suite
Run the test suite using `ctest`:

```bash
ctest --test-dir build --output-on-failure
```

### Running OpenCL Programs
```bash
SIMTSIM_CONFIG=simd ./build/bin/cl_hello
```

### Simulation Configurations (`SIMTSIM_CONFIG`)
The execution mode is controlled via the `SIMTSIM_CONFIG` environment variable:
- `""` (empty): Default scalar interpreter
- `"simd"`: SIMD vector execution engine
- `"mt2"`: Multi-threaded execution (`thread=N` specifies thread count)
- `"aot"`: Ahead-Of-Time translated native execution
- `"cuda"`: CUDA-accelerated simulation engine
- Combinations: `"aot,simd"`, `"simd,mt2"`, `"aot,cuda"`, `"simd,mt2,aot"`, etc.
