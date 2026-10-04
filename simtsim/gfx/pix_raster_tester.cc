#include "pix_raster_tester.h"

#include "util.h"

USCSimPixRasterTransactor::USCSimPixRasterTransactor(IF_MEM *mem_if)
    : USCSimBase(mem_if, false) {}

void USCSimPixRasterTransactor::launch_workgroup(uint64_t kernel_pc,
                                                 uint64_t info_addr,
                                                 uint64_t num_threads,
                                                 TraceStats *stats) {
  /* Read info and extract pixmask*/
  gfx::GfxFSInfo fs_info;
  for (size_t s = 0; s < sizeof(fs_info); s++) {
    reinterpret_cast<uint8_t *>(&fs_info)[s] = mem_if_->lb(info_addr + s);
  }
  uint8_t pix_mask = 0;
  pix_mask |= (fs_info.pix_mask[0]) << 7;
  pix_mask |= (fs_info.pix_mask[1]) << 6;
  pix_mask |= (fs_info.pix_mask[2]) << 5;
  pix_mask |= (fs_info.pix_mask[3]) << 4;

  /*
    Write to fixed address, see pix_raster_sim.lua `rast_result_base`
   */
  auto mask_addr_gen = [](int bin_id, int qid) {
    int bin_quad_base_x = (bin_id % 20) * (32 / 2);
    int bin_quad_base_y = (bin_id / 20) * (32 / 2);
    int x = qid % (640 / 2);
    int y = qid / (640 / 2);
    int qid_in_bin = (y - bin_quad_base_y) * (32 / 2) + (x - bin_quad_base_x);
    return qid_in_bin + 0x40000ULL;
  };
  mem_if_->sb(mask_addr_gen(fs_info.bin_id, fs_info.quad_id), pix_mask);
}

PixRasterTester::PixRasterTester(std::size_t mem_size) {
  gfx::check_warp_size();
  mem_ = std::make_unique<uint8_t[]>(mem_size);
  mem_size_ = mem_size;
  usc_ = std::make_unique<USCSimPixRasterTransactor>(this);
  pix_raster_sim_ =
      std::make_unique<gfx::PixRasterSim>(usc_.get(), this, false);
}

int64_t PixRasterTester::ld(uint64_t addr) {
  return *reinterpret_cast<int64_t *>(&mem_[addr]);
}
int64_t PixRasterTester::lw(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int32_t *>(&mem_[addr]));
}
int64_t PixRasterTester::lh(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int16_t *>(&mem_[addr]));
}
int64_t PixRasterTester::lb(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int8_t *>(&mem_[addr]));
}
uint64_t PixRasterTester::lwu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&mem_[addr]));
}
uint64_t PixRasterTester::lhu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint16_t *>(&mem_[addr]));
}
uint64_t PixRasterTester::lbu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint8_t *>(&mem_[addr]));
}

void PixRasterTester::sd(uint64_t addr, uint64_t value) {
  *reinterpret_cast<uint64_t *>(&mem_[addr]) = value;
}
void PixRasterTester::sw(uint64_t addr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(&mem_[addr]) = value;
}
void PixRasterTester::sh(uint64_t addr, uint16_t value) {
  *reinterpret_cast<uint16_t *>(&mem_[addr]) = value;
}
void PixRasterTester::sb(uint64_t addr, uint8_t value) {
  *reinterpret_cast<uint8_t *>(&mem_[addr]) = value;
}
