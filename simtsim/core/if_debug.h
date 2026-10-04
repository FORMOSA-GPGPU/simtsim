#pragma once

#include <array>
#include <cstdint>

struct IF_DEBUG {
  virtual ~IF_DEBUG() {}

  virtual uint64_t get_pc(int lane, int tid) = 0;
  virtual uint64_t read_reg(int lane, unsigned idx) = 0;
  virtual void write_reg(int lane, unsigned idx, uint64_t val) = 0;
  virtual uint64_t get_infop(int tid) = 0;
  virtual uint64_t get_hartid(int lane, int tid) = 0;
  virtual uint64_t get_amask(int lane, int tid) = 0;
  virtual uint64_t get_bmask(int lane, int tid) = 0;
  virtual std::array<uint64_t, 32> get_regs(int lane) = 0;

  virtual uint8_t load_byte(uint64_t addr) = 0;
  virtual void store_byte(uint64_t addr, uint8_t val) = 0;

  virtual int get_num_threads() = 0;
  virtual int get_thread_id(int t) = 0;
  virtual void set_thread_c(int t) = 0;
  virtual void set_thread_g(int t) = 0;
  virtual int get_thread_c() = 0;
  virtual int get_thread_g() = 0;
};

struct IF_DEBUG_HOOK {
  virtual ~IF_DEBUG_HOOK() {}
  virtual bool should_break(int tid, uint64_t pc) = 0;
  virtual void on_break(int tid) = 0;
};
