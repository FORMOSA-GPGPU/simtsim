#ifndef EXECUTE_CUH
#define EXECUTE_CUH

#include "instr.cuh"
#include "thread_context.h"

namespace cuda {
enum class ExecResult {
  NORMAL = 0,
  EXCEPTIONED,
};

typedef ExecResult (*ExecOpCU)(ThreadContext &, const RVInstr &);

__device__ ExecResult exec_instr(ThreadContext &t, const RVInstr &instr);

}  // namespace cuda
#endif
