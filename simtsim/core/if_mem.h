#pragma once

#include <cstdint>

#include "../cpu_aot.h"

struct IF_MEM {
  virtual int64_t ld(uint64_t addr) = 0;
  virtual int64_t lw(uint64_t addr) = 0;
  virtual int64_t lh(uint64_t addr) = 0;
  virtual int64_t lb(uint64_t addr) = 0;
  virtual uint64_t lwu(uint64_t addr) = 0;
  virtual uint64_t lhu(uint64_t addr) = 0;
  virtual uint64_t lbu(uint64_t addr) = 0;

  virtual void sd(uint64_t addr, uint64_t value) = 0;
  virtual void sw(uint64_t addr, uint32_t value) = 0;
  virtual void sh(uint64_t addr, uint16_t value) = 0;
  virtual void sb(uint64_t addr, uint8_t value) = 0;

  /* Permission check for the shared backing used by loaded CPU AOT blocks. */
  virtual bool valid_access(uint64_t, uint32_t, SimtsimAotAccess) const {
    return false;
  }

  uint8_t *dmi = nullptr;

  /* Used to specify function order in vtable for LLVM to index the correct call
   * to interface functions */
  enum class FunctionOrder {
    ld = 0,
    lw,
    lh,
    lb,
    lwu,
    lhu,
    lbu,
    sd,
    sw,
    sh,
    sb,
  };
};
