#pragma once

#include <cstddef>
#include <memory>

#include "bin_raster_sim.h"
#include "if_mem.h"

struct BinRasterTester : public IF_MEM {
  explicit BinRasterTester(std::size_t mem_size);

  int64_t ld(uint64_t addr) override;
  int64_t lw(uint64_t addr) override;
  int64_t lh(uint64_t addr) override;
  int64_t lb(uint64_t addr) override;
  uint64_t lwu(uint64_t addr) override;
  uint64_t lhu(uint64_t addr) override;
  uint64_t lbu(uint64_t addr) override;

  void sd(uint64_t addr, uint64_t value) override;
  void sw(uint64_t addr, uint32_t value) override;
  void sh(uint64_t addr, uint16_t value) override;
  void sb(uint64_t addr, uint8_t value) override;

  std::unique_ptr<gfx::BinRasterSim> bin_raster_sim_;
  std::unique_ptr<uint8_t[]> mem_;
  size_t mem_size_;
};
