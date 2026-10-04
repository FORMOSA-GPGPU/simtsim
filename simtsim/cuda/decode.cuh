#ifndef DECODE_CUH
#define DECODE_CUH
#include <cstdint>

#include "instr.cuh"

namespace cuda {

__device__ void decode(RVInstr &instr, uint32_t word);

}

#endif
