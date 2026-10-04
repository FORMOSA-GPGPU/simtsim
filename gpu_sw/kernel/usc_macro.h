#ifndef USC_MACRO_H
#define USC_MACRO_H

#include "usc_type.h"

static inline WGInfo *get_wginfo() {
  uint64_t info_ptr;
  asm volatile("csrr %0, mscratch" : "=r"(info_ptr));
  return (WGInfo *)info_ptr;  // NOLINT(readability/casting)
}

static inline uint32_t local_id_x() {
  WGInfo *ptr = get_wginfo();
  uint32_t group_size_xy = ptr->local_size[0] * ptr->local_size[1];
  uint32_t thread_id;
  asm volatile("csrr %0, mhartid" : "=r"(thread_id));
  uint32_t remaining = thread_id % group_size_xy;
  return remaining % ptr->local_size[0];
}

static inline uint32_t local_id_y() {
  WGInfo *ptr = get_wginfo();
  uint32_t group_size_xy = ptr->local_size[0] * ptr->local_size[1];
  uint32_t thread_id;
  asm volatile("csrr %0, mhartid" : "=r"(thread_id));
  uint32_t remaining = thread_id % group_size_xy;
  return remaining / ptr->local_size[0];
}

static inline uint32_t local_id_z() {
  WGInfo *ptr = get_wginfo();
  uint32_t group_size_xy = ptr->local_size[0] * ptr->local_size[1];
  uint32_t thread_id;
  asm volatile("csrr %0, mhartid" : "=r"(thread_id));
  return thread_id / group_size_xy;
}

static inline uint32_t global_id_x() {
  WGInfo *ptr = get_wginfo();
  return ptr->wg_id[0] * ptr->local_size[0] + local_id_x();
}

static inline uint32_t global_id_y() {
  WGInfo *ptr = get_wginfo();
  return ptr->wg_id[1] * ptr->local_size[1] + local_id_y();
}

static inline uint32_t global_id_z() {
  WGInfo *ptr = get_wginfo();
  return ptr->wg_id[2] * ptr->local_size[2] + local_id_z();
}

static inline uint32_t get_global_id(uint32_t n) {
  switch (n) {
    case 0:
      return global_id_x();
    case 1:
      return global_id_y();
    case 2:
      return global_id_z();
  }
  return 0;
}

static inline uint32_t get_local_id(uint32_t n) {
  switch (n) {
    case 0:
      return local_id_x();
    case 1:
      return local_id_y();
    case 2:
      return local_id_z();
  }
  return 0;
}

static inline uint32_t amoswap_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amoswap.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint32_t amoadd_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amoadd.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint32_t amoxor_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amoxor.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint32_t amoand_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amoand.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint32_t amoor_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amoor.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline int32_t amomin_w(int32_t *addr, int32_t val) {
  int32_t old_val;
  __asm__ volatile("amomin.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline int32_t amomax_w(int32_t *addr, int32_t val) {
  int32_t old_val;
  __asm__ volatile("amomax.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint32_t amominu_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amominu.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint32_t amomaxu_w(uint32_t *addr, uint32_t val) {
  uint32_t old_val;
  __asm__ volatile("amomaxu.w %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amoswap_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amoswap.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amoadd_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amoadd.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amoxor_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amoxor.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amoand_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amoand.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amoor_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amoor.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline int64_t amomin_d(int64_t *addr, int64_t val) {
  int64_t old_val;
  __asm__ volatile("amomin.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline int64_t amomax_d(int64_t *addr, int64_t val) {
  int64_t old_val;
  __asm__ volatile("amomax.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amominu_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amominu.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

static inline uint64_t amomaxu_d(uint64_t *addr, uint64_t val) {
  uint64_t old_val;
  __asm__ volatile("amomaxu.d %0, %1, (%2)"
                   : "=r"(old_val)
                   : "r"(val), "r"(addr)
                   : "memory");
  return old_val;
}

#endif
