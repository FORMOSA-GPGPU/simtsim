#include "bin_raster_tester.h"

#include "util.h"

BinRasterTester::BinRasterTester(std::size_t mem_size) {
  gfx::check_warp_size();
  mem_ = std::make_unique<uint8_t[]>(mem_size);
  mem_size_ = mem_size;
  bin_raster_sim_ = std::make_unique<gfx::BinRasterSim>(this);
}

int64_t BinRasterTester::ld(uint64_t addr) {
  return *reinterpret_cast<int64_t *>(&mem_[addr]);
}
int64_t BinRasterTester::lw(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int32_t *>(&mem_[addr]));
}
int64_t BinRasterTester::lh(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int16_t *>(&mem_[addr]));
}
int64_t BinRasterTester::lb(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int8_t *>(&mem_[addr]));
}
uint64_t BinRasterTester::lwu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&mem_[addr]));
}
uint64_t BinRasterTester::lhu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint16_t *>(&mem_[addr]));
}
uint64_t BinRasterTester::lbu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint8_t *>(&mem_[addr]));
}

void BinRasterTester::sd(uint64_t addr, uint64_t value) {
  *reinterpret_cast<uint64_t *>(&mem_[addr]) = value;
}
void BinRasterTester::sw(uint64_t addr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(&mem_[addr]) = value;
}
void BinRasterTester::sh(uint64_t addr, uint16_t value) {
  *reinterpret_cast<uint16_t *>(&mem_[addr]) = value;
}
void BinRasterTester::sb(uint64_t addr, uint8_t value) {
  *reinterpret_cast<uint8_t *>(&mem_[addr]) = value;
}
