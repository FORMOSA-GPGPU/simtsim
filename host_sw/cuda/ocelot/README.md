# External simulator baseline: GPUOcelot

CUDA ports of the `taco_bench` workloads, run on
[GPUOcelot](https://github.com/gpuocelot/gpuocelot) so that SIMTSim has an
external point of comparison.

## What is measured

| axis | how |
| --- | --- |
| dynamic instructions | Ocelot's PTX emulator with a trace generator attached, summing the active lanes of every issue |
| wall clock | Ocelot's LLVM multicore CPU backend (PTX to LLVM to x86 JIT) |
| translation cost | per stage timers inside Ocelot, on the same front end and back end split SIMTSim reports |

The counting run sets `optimizationLevel: "none"` so the count is of the PTX
nvcc emitted rather than of PTX Ocelot rewrote; only the transformations Ocelot
needs to execute at all, such as barrier removal, still run. The timing run
sets `"full"`, which is the configuration Ocelot is meant to be used in, and 32
worker threads to match the thread count the SIMTSim PoCL driver defaults to.

Ocelot's instruction counts are never folded into the MIPS figures of
`taco_bench`; guest instruction counts do not carry across ISAs. They get their
own table.

The two counters also disagree on the unit. Ocelot's emulator is asked for the
active lanes of every issue, which is a per thread count. SIMTSim issues one
instruction for a whole four-lane warp, so `ocelot_compare` scales its warp
issue count by the warp width and by the lane utilisation `taco_bench_trace`
measured, which is what divergence costs.

## Layout

```
common/bench.{h,cc}          timing and the PTX instruction counter
*.cu                         one port per taco_bench workload
configure.llvm.ocelot        Ocelot's multicore CPU backend, 32 workers
configure.emulated.ocelot    Ocelot's PTX interpreter, single threaded
patches/                     the changes this baseline needs in Ocelot
```

Each port carries a CPU reference and exits non-zero on mismatch, so a wrong
result cannot be reported as a fast one. That includes the workloads whose
OpenCL hosts do not check themselves: `nw`, `srad` and `lavaMD` never look at
their output at all, and `hotspot3D` prints a residual without acting on it.

## Building and running

Everything happens inside the `gpuocelot` Docker image.

Build the image once, from the Ocelot source tree:

```bash
cd ~/code/gpuocelot/ocelot && docker build -t gpuocelot .
```

Apply the patches and build Ocelot into a directory the benchmarks link against:

```bash
cd ~/code/gpuocelot
git apply ~/code/simtsim/host_sw/cuda/ocelot/patches/gpuocelot-simtsim-baseline.patch
docker run --rm -v $PWD:$PWD -w $PWD --entrypoint bash gpuocelot -c \
  'mkdir -p build-docker && cd build-docker && \
   cmake -DBUILD_TESTS=OFF -G Ninja ../ocelot && ninja'
```

Then build and run the ports from the SIMTSim tree:

```bash
cmake --build build                      # installs the scripts
python3 build/bin/ocelot_bench --build   # builds the CUDA ports into build_ocelot/
python3 build/bin/ocelot_bench           # results/ocelot_bench.csv
python3 build/bin/ocelot_bench --translation
python3 build/bin/ocelot_compare         # ocelot_{instructions,time,translation}.tex
```

`ocelot_compare` reads `results/ocelot_bench.csv`, `results/taco_bench.csv` and
`results/taco_bench_trace.csv`, so run `taco_bench` and `taco_bench_trace` first
if those are stale.

`OCELOT_ROOT` and `OCELOT_IMAGE` override the Ocelot tree and the image name.

## Changes this baseline needs in Ocelot

`patches/gpuocelot-simtsim-baseline.patch` applies to `b16039dc` and holds six
independent changes.

**The modern launch ABI.** Ocelot implements only the pre-CUDA-9 launch path,
`cudaConfigureCall` / `cudaSetupArgument` / `cudaLaunch`. Every nvcc from 9
onward lowers `kernel<<<>>>()` into `__cudaPushCallConfiguration` and
`cudaLaunchKernel`, so a `<<<>>>` launch never reached Ocelot at all. Both
obvious workarounds fail: nvcc defaults to `--cudart static`, which bakes
libcudart into the binary so `LD_PRELOAD` overrides nothing and Ocelot is
silently never invoked; with `--cudart shared` the symbols bind version tagged
to `libcudart.so.11.0`, registration splits between Ocelot and the real runtime,
and the process segfaults. The project's own CUDA tests fail for this reason and
are not a working reference.

The patch adds `__cudaPushCallConfiguration`, `__cudaPopCallConfiguration`,
`__cudaRegisterFatBinaryEnd` and `cudaLaunchKernel`. The one part that is not
mechanical is that `cudaLaunchKernel` passes `void** args` with neither sizes
nor offsets, so the layout of the parameter block is recovered from the
arguments of the PTX kernel registered for that entry point, which Ocelot
already has from the parsed PTX. Linking with `--cudart none` then resolves
every `cuda*` symbol to Ocelot, and the ports are ordinary CUDA programs.

**The fat binary handle.** `__cudaRegisterFatBinary` returned a null handle,
which nvcc then hands to `__cudaRegisterFunction`, where modules are looked up
by it. It now returns the value the module was keyed on.

**Uncompressed PTX in a fat binary.** The fat binary loader assigned the
uncompressed case to a local that shadowed its own output parameter, so that
branch always reported an empty module. nvcc 11.8 compresses PTX and does not
reach it, but the branch is one character from correct.

**32-bit address wraparound.** PTX address arithmetic wraps in the width of the
address register, and nvcc routinely folds a load or store offset into a
register that is negative on its own — `add.s32 %r120, %r166, -140` followed by
`ld.shared.u32 [%r120+68]`. Both the emulator and the LLVM translator widened
the register before folding the offset in, which turns a shared memory access
into an address about four gigabytes past the window. The emulator caught it as
a bounds violation, the LLVM backend segfaulted. Both now fold the offset at the
width of the address register. Without this no kernel using `__shared__` runs.

**Phi nodes with more than two predecessors.** The translator emitted one LLVM
phi entry per register reaching the phi, labelled with the first predecessor
that register is alive out of. A block with five predecessors and two reaching
registers therefore got a two entry phi, which LLVM's verifier rejects. It now
walks the predecessors and picks the register alive out of each, so every edge
gets exactly one entry. Without this `lud` does not translate.

**Translation stage timing.** `util::TranslationTiming` accumulates wall clock
per stage and prints the totals at exit when `OCELOT_TRANSLATION_TIMING` is set.
`OCELOT_DUMP_LLVM` writes the generated module next to the process when the
verifier rejects it, which is how the phi bug above was found.

## Out of scope

Ocelot's NVIDIA GPU backend is a second dispatch target rather than a
translation contribution, and the Ocelot paper reports no GPU results to compare
against. It is unreachable here in any case: the PTX lexer accepts targets only
up to `sm_35` while driver 570 JITs `sm_50` and above, and the ranges do not
overlap.

Ocelot's PTX to AMD IL path is a genuine SIMT-on-SIMT translator, but it was
never evaluated in the paper, and AMD IL is itself a virtual ISA that CAL
compiles downstream. It does not change the input level argument above.
