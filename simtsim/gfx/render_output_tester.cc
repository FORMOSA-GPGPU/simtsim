#include "render_output_tester.h"

#include "util.h"

RenderOutputTester::RenderOutputTester(std::size_t mem_size) {
  gfx::check_warp_size();
  mem_ = std::make_unique<uint8_t[]>(mem_size);
  mem_size_ = mem_size;
  render_output_sim_ = std::make_unique<gfx::RenderOutputSim>(this);
}

int64_t RenderOutputTester::ld(uint64_t addr) {
  return *reinterpret_cast<int64_t *>(&mem_[addr]);
}
int64_t RenderOutputTester::lw(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int32_t *>(&mem_[addr]));
}
int64_t RenderOutputTester::lh(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int16_t *>(&mem_[addr]));
}
int64_t RenderOutputTester::lb(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int8_t *>(&mem_[addr]));
}
uint64_t RenderOutputTester::lwu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&mem_[addr]));
}
uint64_t RenderOutputTester::lhu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint16_t *>(&mem_[addr]));
}
uint64_t RenderOutputTester::lbu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint8_t *>(&mem_[addr]));
}

void RenderOutputTester::sd(uint64_t addr, uint64_t value) {
  *reinterpret_cast<uint64_t *>(&mem_[addr]) = value;
}
void RenderOutputTester::sw(uint64_t addr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(&mem_[addr]) = value;
}
void RenderOutputTester::sh(uint64_t addr, uint16_t value) {
  *reinterpret_cast<uint16_t *>(&mem_[addr]) = value;
}
void RenderOutputTester::sb(uint64_t addr, uint8_t value) {
  *reinterpret_cast<uint8_t *>(&mem_[addr]) = value;
}
