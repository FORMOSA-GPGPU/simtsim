#pragma once

#include <cstdint>
#include <cstring>

#include "types.h"

enum class GroupOrder { XFirst, ZFirst };

// Execute a prepared kernel (or an mt2 batch starting at info.wg_id).
// Each group gets a fresh copy of the launch metadata, even if its predecessor
// wrote to the guest slot. A positive result records a guest trap and
// continues.
template <typename RunGroup>
int execute_loaded_kernel(uint64_t entry, uint64_t slot, uint8_t *backing,
                          uint64_t size, WGInfo info, uint64_t local_stride,
                          GroupOrder order, RunGroup run, uint64_t limit = 0) {
  if (!info.num_groups[0] || !info.num_groups[1] || !info.num_groups[2] ||
      slot > size || sizeof(info) > size - slot)
    return -1;
  int result = 0;
  for (;;) {
    std::memcpy(backing + slot, &info, sizeof(info));
    int rc = run(entry, slot, info.num_threads);
    if (rc < 0) return rc;
    if (rc > 0) result = rc;
    if (limit && --limit == 0) return result;
    for (int i = 0; i < 3; ++i) {
      int axis = order == GroupOrder::XFirst ? i : 2 - i;
      if (++info.wg_id[axis] < info.num_groups[axis]) break;
      if (i == 2) return result;
      info.wg_id[axis] = 0;
    }
    info.local_mem_base += local_stride;
  }
}
