#include "bench.h"

#include <ocelot/api/ocelot.h>
#include <ocelot/cuda/cuda_runtime.h>
#include <ocelot/trace/TraceEvent.h>
#include <ocelot/trace/TraceGenerator.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

/* Counts one instruction per active thread per issue, so the unit is dynamic
   PTX instructions per thread. SIMTSim instead counts one per warp issue, and
   ocelot_compare converts. Only Ocelot's emulator raises these events; on the
   LLVM backend the counter stays at zero. */
class InstructionCounter : public trace::TraceGenerator {
 public:
  void event(const trace::TraceEvent &e) override;

  unsigned long long count = 0;
};

InstructionCounter counter;
bool counting = false;

std::chrono::steady_clock::time_point start;
unsigned long long elapsed = 0;

}  // namespace

void InstructionCounter::event(const trace::TraceEvent &e) {
  count += e.active.count();
}

/* Register the counter for every kernel launched from here on. */
void ocelot_bench::init() {
  const char *enabled = getenv("OCELOT_BENCH_COUNT");
  if (enabled == 0 || enabled[0] == '0') {
    return;
  }

  counting = true;
  ocelot::addTraceGenerator(counter, true);
}

void ocelot_bench::begin() { start = std::chrono::steady_clock::now(); }

void ocelot_bench::end() {
  cudaDeviceSynchronize();

  auto stop = std::chrono::steady_clock::now();
  elapsed += std::chrono::duration_cast<std::chrono::nanoseconds>(stop - start)
                 .count();
}

void ocelot_bench::report() {
  printf("kernel_time:%llu\n", elapsed);

  if (counting) {
    printf("inst_count:%llu\n", counter.count);
  }
}

unsigned long long ocelot_bench::instructions() { return counter.count; }

unsigned long long ocelot_bench::nanoseconds() { return elapsed; }
