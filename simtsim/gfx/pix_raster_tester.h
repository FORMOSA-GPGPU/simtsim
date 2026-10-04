#pragma once

#include <cstddef>
#include <memory>

#include "if_mem.h"
#include "pix_raster_sim.h"
#include "simt.h"

struct USCSimPixRasterTransactor : public USCSimBase {
  explicit USCSimPixRasterTransactor(IF_MEM *mem_if);
  void launch_workgroup(uint64_t kernel_pc, uint64_t info_addr,
                        uint64_t num_threads,
                        TraceStats *stats = nullptr) override;
};

struct PixRasterTester : public IF_MEM {
  explicit PixRasterTester(std::size_t mem_size);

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

  std::unique_ptr<USCSimBase> usc_;
  std::unique_ptr<gfx::PixRasterSim> pix_raster_sim_;
  std::unique_ptr<uint8_t[]> mem_;
  size_t mem_size_;
};
