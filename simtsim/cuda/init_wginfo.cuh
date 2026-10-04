#ifndef INIT_WGINFO_CUH
#define INIT_WGINFO_CUH

#include <cstdint>

namespace cuda {

__global__ void init_wginfo(uint8_t *mem_base, dim3 grid_dim, dim3 block_dim,
                            int num_threads, int num_blocks,
                            uint64_t trampoline, uint64_t arg_ptr,
                            uint64_t info_ptr, uint64_t stack_base,
                            uint64_t stack_size, uint64_t local_mem_base,
                            uint64_t local_mem_size);

}

#endif
