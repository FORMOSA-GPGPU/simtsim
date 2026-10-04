#pragma once

#include <cstddef>

/* Measurement support shared by the CUDA ports of the taco_bench workloads.
   The ports run on GPUOcelot, so the numbers reported here are the external
   baseline: kernel_time is wall clock around the launches on Ocelot's LLVM
   multicore backend, and inst_count is the dynamic PTX instruction count
   collected from Ocelot's emulator through a trace generator. */
namespace ocelot_bench {

/* Installs the instruction counter when OCELOT_BENCH_COUNT is set in the
   environment. Call once before the first launch. */
void init();

/* Brackets a region containing one or more kernel launches. end() waits for
   the device before stopping the clock. */
void begin();
void end();

/* Prints kernel_time:<ns> and, when counting is enabled, inst_count:<n> in the
   format the benchmark scripts parse. */
void report();

/* Dynamic PTX instructions retired, summed over threads. Zero when counting is
   disabled. */
unsigned long long instructions();

/* Accumulated kernel wall clock in nanoseconds. */
unsigned long long nanoseconds();

}  // namespace ocelot_bench
