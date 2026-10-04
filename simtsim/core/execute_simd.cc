#include "execute_simd.h"

#include <immintrin.h>

#include <atomic>
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "fmt/core.h"
#include "simt.h"
#include "softfloat_util.h"

/* View a warp-wide register as its 4-lane __m256i chunks, valid for both
 * the plain __m256i form at warp size 4 and the chunked struct form */
static inline __m256i *vreg_chunks(VReg &r) {
  return reinterpret_cast<__m256i *>(&r);
}

static inline const __m256i *vreg_chunks(const VReg &r) {
  return reinterpret_cast<const __m256i *>(&r);
}

VectorRegister::VectorRegister(Warp &w) : warp_(&w) {
  for (int ci = 0; ci < kNumChunks; ci++) {
    __m128i temp128 = _mm_load_epi32(w.fcsr_.data() + 4 * ci);
    vreg_chunks(fcsr_)[ci] = _mm256_cvtepu32_epi64(temp128);

    temp128 = _mm_loadu_epi32(w.prio_.data() + 4 * ci);
    vreg_chunks(prio_)[ci] = _mm256_cvtepu32_epi64(temp128);

    vreg_chunks(mhartid_)[ci] = _mm256_load_si256(
        reinterpret_cast<const __m256i *>(w.mhartid_.data() + 4 * ci));
    vreg_chunks(mscratch_)[ci] = _mm256_set1_epi64x(w.mscratch());
    vreg_chunks(mcause_)[ci] = _mm256_set1_epi64x(w.mcause());
    vreg_chunks(pc_)[ci] = _mm256_load_si256(
        reinterpret_cast<const __m256i *>(w.pc_.data() + 4 * ci));

    for (int i = 0; i < 32; i++) {
      vreg_chunks(gpr_[i])[ci] = _mm256_load_si256(
          reinterpret_cast<const __m256i *>(w.gpr_[i].data() + 4 * ci));
    }
  }

  /* aggregate mask */
  uint64_t am = 0;
  uint64_t bm = 0;
  uint64_t dm = 0;
  for (int i = 0; i < NUM_THREADS; i++) {
    am |= static_cast<uint64_t>(!!w.amask_[i]) << i;
    bm |= static_cast<uint64_t>(!!w.bmask_[i]) << i;
    dm |= static_cast<uint64_t>(!!w.dmask_[i]) << i;
  }
  amask_ = static_cast<vmask_t>(am);
  bmask_ = static_cast<vmask_t>(bm);
  dmask_ = static_cast<vmask_t>(dm);

  if (warp_->dmem_if_->dmi == nullptr) {
    fmt::print("SIMD only supports dmi\n");
    abort();
  }
  mem_if_ = warp_->dmem_if_;
  dmi_ = warp_->dmem_if_->dmi;
  remapper_ = w.stack_remapper_;
}

VectorRegister::~VectorRegister() {
  /* decode mask */
  for (int i = 0; i < NUM_THREADS; i++) {
    warp_->amask_[i] = (amask_ >> i) & 1;
    warp_->bmask_[i] = (bmask_ >> i) & 1;
    warp_->dmask_[i] = (dmask_ >> i) & 1;
  }

  for (int ci = 0; ci < kNumChunks; ci++) {
    for (int i = 0; i < 32; i++) {
      _mm256_store_si256(
          reinterpret_cast<__m256i *>(warp_->gpr_[i].data() + 4 * ci),
          vreg_chunks(gpr_[i])[ci]);
    }

    _mm256_store_si256(reinterpret_cast<__m256i *>(warp_->pc_.data() + 4 * ci),
                       vreg_chunks(pc_)[ci]);

    __m128i temp128 = _mm256_cvtepi64_epi32(vreg_chunks(prio_)[ci]);
    _mm_store_epi32(warp_->prio_.data() + 4 * ci, temp128);
  }
  warp_->mcause() = _mm256_extract_epi64(vreg_chunks(mcause_)[0], 0);
}

VReg &VectorRegister::gpr(int idx) {
  if (idx == 0) {
    for (int ci = 0; ci < kNumChunks; ci++) {
      vreg_chunks(gpr_[0])[ci] = _mm256_set1_epi64x(0);
    }
    return gpr_[0];
  }
  return gpr_[idx];
}

VReg &VectorRegister::pc() { return pc_; }

VReg &VectorRegister::mscratch() { return mscratch_; }

VReg &VectorRegister::mepc() { return mepc_; }

VReg &VectorRegister::mcause() { return mcause_; }

VReg &VectorRegister::mtval() { return mtval_; }

VReg &VectorRegister::mhartid() { return mhartid_; }

VReg &VectorRegister::prio() { return prio_; }

vmask_t &VectorRegister::amask() { return amask_; }
vmask_t &VectorRegister::bmask() { return bmask_; }
vmask_t &VectorRegister::dmask() { return dmask_; }

uint8_t *VectorRegister::dmi() { return dmi_; }

const StackRemapper &VectorRegister::remapper() const { return remapper_; }

/* SIMD version of `find_new_warp`, they do the same operation */
uint64_t VectorRegister::renew_mask_and_pc() {
  uint64_t vmask = ~static_cast<uint64_t>(dmask_) &
                   ~static_cast<uint64_t>(bmask_) & kFullWarpMask;
  /* There is always at least one active thread */
  int pos = __builtin_ctzll(vmask);
  assert(pos < NUM_THREADS);

  alignas(32) uint64_t temp[NUM_THREADS];
  for (int ci = 0; ci < kNumChunks; ci++) {
    _mm256_store_si256(reinterpret_cast<__m256i *>(temp + 4 * ci),
                       vreg_chunks(pc_)[ci]);
  }

  /* Update amask with new pc */
  uint64_t npc = temp[pos];
  __m256i vnpc = _mm256_set1_epi64x(npc);
  uint64_t am = 0;
  for (int ci = 0; ci < kNumChunks; ci++) {
    am |= static_cast<uint64_t>(
              _mm256_cmpeq_epi64_mask(vreg_chunks(pc_)[ci], vnpc))
          << (4 * ci);
  }
  amask_ = static_cast<vmask_t>(am & vmask);
  return npc;
}

/* The SIMD interpreter ops below operate on 4-lane __m256i registers and are
 * only built at warp size 4; wider warps run through the AOT SIMD path */
#if NUM_THREADS == 4

template <typename OpBuilder>
ExecResult exec_itype(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  const __m256i &rs1 = v.gpr(instr.rs1());
  const __m256i &rs2 = _mm256_set1_epi64x(instr.simm());
  __m256i res = op(v.gpr(instr.rd()), v.amask(), rs1, rs2);
  v.gpr(instr.rd()) = res;
  /* Update pc */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

template <typename OpBuilder>
ExecResult exec_rtype(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  const __m256i &rs1 = v.gpr(instr.rs1());
  const __m256i &rs2 = v.gpr(instr.rs2());
  __m256i res = op(v.gpr(instr.rd()), v.amask(), rs1, rs2);
  v.gpr(instr.rd()) = res;
  /* Update pc */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

template <typename OpBuilder>
ExecResult exec_branch(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  const __m256i &rs1 = v.gpr(instr.rs1());
  const __m256i &rs2 = v.gpr(instr.rs2());
  __mmask8 cmp_res = op(rs1, rs2);
  __m256i addend = _mm256_set1_epi64x(4);
  addend = _mm256_mask_set1_epi64(addend, cmp_res, instr.simm());
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), addend);
  return {ExecResult::State::DIVERGED};
}

template <typename OpBuilder>
ExecResult exec_itype_32(VectorRegister &v, const RVInstr &instr,
                         OpBuilder op) {
  __m256i rs1 = v.gpr(instr.rs1());
  __m256i rs2 = _mm256_set1_epi64x(instr.simm());
  const __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFF);
  rs1 = _mm256_and_si256(rs1, mask32);
  rs2 = _mm256_and_si256(rs2, mask32);
  __m256i res = op(v.gpr(instr.rd()), v.amask(), rs1, rs2);
  res = _mm256_mask_slli_epi64(res, v.amask(), res, 32);
  res = _mm256_mask_srai_epi64(res, v.amask(), res, 32);
  v.gpr(instr.rd()) = res;
  /* Update pc */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

template <bool NeedSExt, typename OpBuilder>
ExecResult exec_rtype_32(VectorRegister &v, const RVInstr &instr,
                         OpBuilder op) {
  __m256i rs1 = v.gpr(instr.rs1());
  __m256i rs2 = v.gpr(instr.rs2());
  const __m256i mask32 = _mm256_set1_epi64x(0xFFFFFFFF);
  rs1 = _mm256_and_si256(rs1, mask32);
  rs2 = _mm256_and_si256(rs2, mask32);
  if constexpr (NeedSExt) {
    rs1 = _mm256_slli_epi64(rs1, 32);
    rs1 = _mm256_srai_epi64(rs1, 32);
    rs2 = _mm256_slli_epi64(rs2, 32);
    rs2 = _mm256_srai_epi64(rs2, 32);
  }
  __m256i res = op(v.gpr(instr.rd()), v.amask(), rs1, rs2);
  if constexpr (NeedSExt) {
    res = _mm256_mask_slli_epi64(res, v.amask(), res, 32);
    res = _mm256_mask_srai_epi64(res, v.amask(), res, 32);
  } else {
    res = _mm256_and_si256(res, mask32);
  }
  v.gpr(instr.rd()) = res;
  /* Update pc */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

static inline bool is_normal_rm(uint8_t rm) {
  return rm == 0b000 || rm == 0b111;
}

static uint32_t rv2x86_rm(uint8_t rm) {
  switch (rm) {
    case 0b000:
    case 0b111:
      return _MM_ROUND_NEAREST;
    case 0b001:
      return _MM_ROUND_TOWARD_ZERO;
    case 0b010:
      return _MM_ROUND_DOWN;
    case 0b011:
      return _MM_ROUND_UP;
    default:
      fmt::print("Unsupported rounding mode\n");
      abort();
  }
}

static inline uint32_t set_rounding_mode(uint8_t rm) {
  uint32_t mxcsr = _mm_getcsr();
  uint32_t new_csr = (mxcsr & ~_MM_ROUND_MASK) | rv2x86_rm(rm);
  _mm_setcsr(new_csr);
  return mxcsr;
}

template <typename VecType>
inline VecType cast_from_si256(__m256i val);

template <>
inline __m256 cast_from_si256<__m256>(__m256i val) {
  return _mm256_castsi256_ps(val);
}

template <>
inline __m256d cast_from_si256<__m256d>(__m256i val) {
  return _mm256_castsi256_pd(val);
}

template <>
inline __m256i cast_from_si256<__m256i>(__m256i val) {
  return val;
}

inline __m256i cast_to_si256(__m256 val) { return _mm256_castps_si256(val); }
inline __m256i cast_to_si256(__m256d val) { return _mm256_castpd_si256(val); }
inline __m256i cast_to_si256(__m256i val) { return val; }

static uint8_t bit_spread(uint8_t x) {
  x = (x | (x << 2)) & 0x3333;
  x = (x | (x << 1)) & 0x5555;
  return x;
}

static uint8_t bit_compact(uint8_t x) {
  x = x & 0x5555;
  x = (x | (x >> 1)) & 0x3333;
  x = (x | (x >> 2)) & 0x0F0F;
  x = (x | (x >> 4)) & 0x00FF;
  return x;
}

template <bool NeedSpreadMask, typename RType, typename DType,
          typename OpBuilder>
ExecResult exec_float(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  const RType &rs1 = cast_from_si256<RType>(v.gpr(instr.rs1()));
  const RType &rs2 = cast_from_si256<RType>(v.gpr(instr.rs2()));
  const DType &dst = cast_from_si256<DType>(v.gpr(instr.rd()));

  /* Runtime check of rounding mode. Assume default is RTN */
  uint32_t mxcsr;
  if (!is_normal_rm(instr.rm())) {
    mxcsr = set_rounding_mode(instr.rm());
  }

  /* cast ps from si256 will result in dont care elements, insert zeros to mask
   * out those lanes */
  __mmask8 amask = v.amask();
  if constexpr (NeedSpreadMask) {
    amask = bit_spread(amask);
  }

  auto res = op(dst, amask, rs1, rs2);

  /* Restore csr */
  if (!is_normal_rm(instr.rm())) {
    _mm_setcsr(mxcsr);
  }

  v.gpr(instr.rd()) = cast_to_si256(res);

  /* Zero out upper 32 bits of active lanes for 32-bit float results. */
  if constexpr (std::is_same_v<DType, __m256>) {
    auto &rd = v.gpr(instr.rd());
    rd = _mm256_mask_and_epi64(rd, v.amask(), rd,
                               _mm256_set1_epi64x(0xFFFFFFFFUL));
  }

  /* Update pc */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

template <bool NeedSpreadMask, typename FType, typename OpBuilder>
ExecResult exec_float(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  return exec_float<NeedSpreadMask, FType, FType, OpBuilder>(v, instr, op);
}

template <typename FType, typename OpBuilder>
ExecResult exec_fused(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  const FType &rs1 = cast_from_si256<FType>(v.gpr(instr.rs1()));
  const FType &rs2 = cast_from_si256<FType>(v.gpr(instr.rs2()));
  const FType &rs3 = cast_from_si256<FType>(v.gpr(instr.rs3()));
  const FType &dst = cast_from_si256<FType>(v.gpr(instr.rd()));

  uint32_t mxcsr;
  if (!is_normal_rm(instr.rm())) {
    mxcsr = set_rounding_mode(instr.rm());
  }

  /* cast ps from si256 will result in dont care elements, insert zeros to mask
   * out those lanes */
  __mmask8 amask = v.amask();
  if constexpr (std::is_same_v<FType, __m256>) {
    amask = (amask | (amask << 2)) & 0x3333;
    amask = (amask | (amask << 1)) & 0x5555;
  }

  auto res = op(dst, amask, rs1, rs2, rs3);

  /* Restore csr */
  if (!is_normal_rm(instr.rm())) {
    _mm_setcsr(mxcsr);
  }

  /* Zero out upper 32 for single precision values */
  if constexpr (std::is_same_v<FType, __m256>) {
    auto resi = cast_to_si256(res);
    resi = _mm256_mask_and_epi64(resi, v.amask(), resi,
                                 _mm256_set1_epi64x(0xFFFFFFFFUL));
    res = cast_from_si256<__m256>(resi);
  }

  v.gpr(instr.rd()) = cast_to_si256(res);

  /* Update pc */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

static __m256i simd_remap_addr(const __m256i &addr, const StackRemapper &r) {
  if (!r.enable) {
    return addr;
  }
  constexpr uint64_t bit_granularity = 3;
  constexpr uint64_t mask_granularity = 0x7;
  __m256i v_stack_start = _mm256_set1_epi64x(r.stack_start);
  __m256i v_stack_end = _mm256_set1_epi64x(r.stack_end);
  __m256i v_mask_stack = _mm256_set1_epi64x(r.mask_stack);
  __m256i v_mask_tid = _mm256_set1_epi64x(r.mask_tid);
  __m256i v_mask_base = _mm256_set1_epi64x(r.mask_base);
  __m256i v_bw_stack = _mm256_set1_epi64x(r.bit_width_stack);
  __m256i v_bw_tid_p3 = _mm256_set1_epi64x(r.bit_width_tid + bit_granularity);
  __m256i v_gran = _mm256_set1_epi64x(bit_granularity);
  __m256i v_gran_mask = _mm256_set1_epi64x(mask_granularity);

  /* Unsigned range check: addr >= stack_start && addr <= stack_end */
  __m256i flip = _mm256_set1_epi64x(INT64_MIN);
  __m256i addr_f = _mm256_xor_si256(addr, flip);
  __m256i ge_start = _mm256_or_si256(
      _mm256_cmpgt_epi64(addr_f, _mm256_xor_si256(v_stack_start, flip)),
      _mm256_cmpeq_epi64(addr, v_stack_start));
  __m256i le_end = _mm256_or_si256(
      _mm256_cmpgt_epi64(_mm256_xor_si256(v_stack_end, flip), addr_f),
      _mm256_cmpeq_epi64(addr, v_stack_end));
  __m256i is_stack = _mm256_and_si256(ge_start, le_end);

  __m256i relative_addr = _mm256_sub_epi64(addr, v_stack_start);
  __m256i local_off = _mm256_and_si256(relative_addr, v_mask_stack);
  __m256i tid = _mm256_and_si256(_mm256_srlv_epi64(relative_addr, v_bw_stack),
                                 v_mask_tid);
  __m256i base = _mm256_add_epi64(v_stack_start,
                                  _mm256_and_si256(relative_addr, v_mask_base));
  __m256i byte_off = _mm256_and_si256(local_off, v_gran_mask);
  __m256i stk_idx = _mm256_srlv_epi64(local_off, v_gran);
  __m256i new_idx = _mm256_sllv_epi64(stk_idx, v_bw_tid_p3);
  __m256i new_tid = _mm256_sllv_epi64(tid, v_gran);
  __m256i remapped = _mm256_add_epi64(
      _mm256_add_epi64(_mm256_add_epi64(base, new_idx), new_tid), byte_off);
  return _mm256_blendv_epi8(addr, remapped, is_stack);
}

template <typename OpBuilder>
ExecResult exec_load(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  __m256i rs1 = v.gpr(instr.rs1());
  __m256i addr =
      _mm256_maskz_add_epi64(v.amask(), rs1, _mm256_set1_epi64x(instr.simm()));
  addr = simd_remap_addr(addr, v.remapper());

  __m256i res = op(v.gpr(instr.rd()), addr, v.amask(), v.dmi());
  v.gpr(instr.rd()) = res;
  /* Update PC */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

template <typename OpBuilder>
ExecResult exec_store(VectorRegister &v, const RVInstr &instr, OpBuilder op) {
  __m256i rs1 = v.gpr(instr.rs1());
  __m256i data = v.gpr(instr.rs2());
  __m256i addr =
      _mm256_maskz_add_epi64(v.amask(), rs1, _mm256_set1_epi64x(instr.simm()));
  addr = simd_remap_addr(addr, v.remapper());

  op(addr, data, v.amask(), v.dmi());
  /* Update PC */
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

template <typename LType>
__m256i scalar_load(const __m256i &addr, const __mmask8 &amask,
                    const uint8_t *dmi) {
  uint64_t r0, r1, r2, r3;
  if (amask & (1 << 0)) {
    uint64_t p0 = _mm256_extract_epi64(addr, 0);
    LType d0;
    std::memcpy(&d0, &dmi[p0], sizeof(LType));
    r0 = static_cast<uint64_t>(d0);
  }
  if (amask & (1 << 1)) {
    uint64_t p1 = _mm256_extract_epi64(addr, 1);
    LType d1;
    std::memcpy(&d1, &dmi[p1], sizeof(LType));
    r1 = static_cast<uint64_t>(d1);
  }
  if (amask & (1 << 2)) {
    uint64_t p2 = _mm256_extract_epi64(addr, 2);
    LType d2;
    std::memcpy(&d2, &dmi[p2], sizeof(LType));
    r2 = static_cast<uint64_t>(d2);
  }
  if (amask & (1 << 3)) {
    uint64_t p3 = _mm256_extract_epi64(addr, 3);
    LType d3;
    std::memcpy(&d3, &dmi[p3], sizeof(LType));
    r3 = static_cast<uint64_t>(d3);
  }
  return _mm256_setr_epi64x(r0, r1, r2, r3);
}

template <typename SType>
void scalar_store(const __m256i &addr, const __m256i &data,
                  const __mmask8 &amask, uint8_t *dmi) {
  if (amask & (1 << 0)) {
    uint64_t p0 = _mm256_extract_epi64(addr, 0);
    SType d0 = static_cast<SType>(_mm256_extract_epi64(data, 0));
    std::memcpy(&dmi[p0], &d0, sizeof(SType));
  }
  if (amask & (1 << 1)) {
    uint64_t p1 = _mm256_extract_epi64(addr, 1);
    SType d1 = static_cast<SType>(_mm256_extract_epi64(data, 1));
    std::memcpy(&dmi[p1], &d1, sizeof(SType));
  }
  if (amask & (1 << 2)) {
    uint64_t p2 = _mm256_extract_epi64(addr, 2);
    SType d2 = static_cast<SType>(_mm256_extract_epi64(data, 2));
    std::memcpy(&dmi[p2], &d2, sizeof(SType));
  }
  if (amask & (1 << 3)) {
    uint64_t p3 = _mm256_extract_epi64(addr, 3);
    SType d3 = static_cast<SType>(_mm256_extract_epi64(data, 3));
    std::memcpy(&dmi[p3], &d3, sizeof(SType));
  }
}

ExecResult exec_lui(VectorRegister &v, const RVInstr &instr) {
  v.gpr(instr.rd()) =
      _mm256_mask_set1_epi64(v.gpr(instr.rd()), v.amask(), instr.simm());
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

ExecResult exec_auipc(VectorRegister &v, const RVInstr &instr) {
  __m256i res = _mm256_mask_add_epi64(v.gpr(instr.rd()), v.amask(), v.pc(),
                                      _mm256_set1_epi64x(instr.simm()));
  v.gpr(instr.rd()) = res;
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

ExecResult exec_jal(VectorRegister &v, const RVInstr &instr) {
  __m256i const4 = _mm256_set1_epi64x(4);
  __m256i res =
      _mm256_mask_add_epi64(v.gpr(instr.rd()), v.amask(), v.pc(), const4);
  v.gpr(instr.rd()) = res;
  __m256i addend = _mm256_set1_epi64x(instr.simm());
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), addend);
  return {ExecResult::State::DIVERGED};
}

ExecResult exec_jalr(VectorRegister &v, const RVInstr &instr) {
  __m256i tmp = v.pc();
  __m256i addend = _mm256_set1_epi64x(instr.simm());
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.gpr(instr.rs1()), addend);
  v.pc() = _mm256_mask_and_epi64(v.pc(), v.amask(), v.pc(),
                                 _mm256_set1_epi64x(~uint64_t{1}));
  v.gpr(instr.rd()) = _mm256_mask_add_epi64(v.gpr(instr.rd()), v.amask(), tmp,
                                            _mm256_set1_epi64x(4));
  return {ExecResult::State::DIVERGED};
}

ExecResult exec_beq(VectorRegister &v, const RVInstr &instr) {
  return exec_branch(v, instr, [](const __m256i &rs1, const __m256i &rs2) {
    return _mm256_cmp_epi64_mask(rs1, rs2, _MM_CMPINT_EQ);
  });
}

ExecResult exec_bne(VectorRegister &v, const RVInstr &instr) {
  return exec_branch(v, instr, [](const __m256i &rs1, const __m256i &rs2) {
    return _mm256_cmp_epi64_mask(rs1, rs2, _MM_CMPINT_NE);
  });
}

ExecResult exec_blt(VectorRegister &v, const RVInstr &instr) {
  return exec_branch(v, instr, [](const __m256i &rs1, const __m256i &rs2) {
    return _mm256_cmp_epi64_mask(rs1, rs2, _MM_CMPINT_LT);
  });
}

ExecResult exec_bge(VectorRegister &v, const RVInstr &instr) {
  return exec_branch(v, instr, [](const __m256i &rs1, const __m256i &rs2) {
    return _mm256_cmp_epi64_mask(rs1, rs2, _MM_CMPINT_NLT);
  });
}

ExecResult exec_bltu(VectorRegister &v, const RVInstr &instr) {
  return exec_branch(v, instr, [](const __m256i &rs1, const __m256i &rs2) {
    return _mm256_cmp_epu64_mask(rs1, rs2, _MM_CMPINT_LT);
  });
}

ExecResult exec_bgeu(VectorRegister &v, const RVInstr &instr) {
  return exec_branch(v, instr, [](const __m256i &rs1, const __m256i &rs2) {
    return _mm256_cmp_epu64_mask(rs1, rs2, _MM_CMPINT_NLT);
  });
}

ExecResult exec_sb(VectorRegister &v, const RVInstr &instr) {
  return exec_store(v, instr,
                    [](const __m256i &addr, const __m256i &data,
                       const __mmask8 &amask, uint8_t *dmi) {
                      scalar_store<uint8_t>(addr, data, amask, dmi);
                    });
}

ExecResult exec_sh(VectorRegister &v, const RVInstr &instr) {
  return exec_store(v, instr,
                    [](const __m256i &addr, const __m256i &data,
                       const __mmask8 &amask, uint8_t *dmi) {
                      scalar_store<uint16_t>(addr, data, amask, dmi);
                    });
}

ExecResult exec_sw(VectorRegister &v, const RVInstr &instr) {
  return exec_store(v, instr,
                    [](const __m256i &addr, const __m256i &data,
                       const __mmask8 &amask, uint8_t *dmi) {
                      __m128i d = _mm256_cvtepi64_epi32(data);
                      _mm256_mask_i64scatter_epi32(dmi, amask, addr, d, 1);
                    });
}

ExecResult exec_sd(VectorRegister &v, const RVInstr &instr) {
  return exec_store(v, instr,
                    [](const __m256i &addr, const __m256i &data,
                       const __mmask8 &amask, uint8_t *dmi) {
                      _mm256_mask_i64scatter_epi64(dmi, amask, addr, data, 1);
                    });
}

ExecResult exec_lbu(VectorRegister &v, const RVInstr &instr) {
  return exec_load(v, instr,
                   [](const __m256i &dst, const __m256i &addr,
                      const __mmask8 &amask, const uint8_t *dmi) {
                     __m256i res = scalar_load<uint8_t>(addr, amask, dmi);
                     return _mm256_mask_blend_epi64(amask, dst, res);
                   });
}

ExecResult exec_lb(VectorRegister &v, const RVInstr &instr) {
  return exec_load(v, instr,
                   [](const __m256i &dst, const __m256i &addr,
                      const __mmask8 &amask, const uint8_t *dmi) {
                     __m256i res = scalar_load<int8_t>(addr, amask, dmi);
                     return _mm256_mask_blend_epi64(amask, dst, res);
                   });
}

ExecResult exec_lhu(VectorRegister &v, const RVInstr &instr) {
  return exec_load(v, instr,
                   [](const __m256i &dst, const __m256i &addr,
                      const __mmask8 &amask, const uint8_t *dmi) {
                     __m256i res = scalar_load<uint16_t>(addr, amask, dmi);
                     return _mm256_mask_blend_epi64(amask, dst, res);
                   });
}

ExecResult exec_lh(VectorRegister &v, const RVInstr &instr) {
  return exec_load(v, instr,
                   [](const __m256i &dst, const __m256i &addr,
                      const __mmask8 &amask, const uint8_t *dmi) {
                     __m256i res = scalar_load<int16_t>(addr, amask, dmi);
                     return _mm256_mask_blend_epi64(amask, dst, res);
                   });
}

ExecResult exec_lwu(VectorRegister &v, const RVInstr &instr) {
  return exec_load(v, instr,
                   [](const __m256i &dst, const __m256i &addr,
                      const __mmask8 &amask, void *dmi) {
                     __m128i res = _mm256_i64gather_epi32(
                         static_cast<const int *>(dmi), addr, 1);
                     __m256i res_256 = _mm256_cvtepu32_epi64(res);
                     return _mm256_mask_mov_epi64(dst, amask, res_256);
                   });
}

ExecResult exec_lw(VectorRegister &v, const RVInstr &instr) {
  return exec_load(v, instr,
                   [](const __m256i &dst, const __m256i &addr,
                      const __mmask8 &amask, void *dmi) {
                     __m128i res = _mm256_i64gather_epi32(
                         static_cast<const int *>(dmi), addr, 1);
                     __m256i res_256 = _mm256_cvtepi32_epi64(res);
                     return _mm256_mask_mov_epi64(dst, amask, res_256);
                   });
}

ExecResult exec_ld(VectorRegister &v, const RVInstr &instr) {
  return exec_load(
      v, instr,
      [](const __m256i &dst, const __m256i &addr, const __mmask8 &amask,
         void *dmi) {
        __m256i res = _mm256_i64gather_epi64(
            static_cast<long long int const *>(dmi),  // NOLINT(runtime/int)
            addr, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_add(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_add_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_sub(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_sub_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_sll(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i shamt =
                          _mm256_and_si256(b, _mm256_set1_epi64x(0x3f));
                      return _mm256_mask_sllv_epi64(dst, amask, a, shamt);
                    });
}

ExecResult exec_slt(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __mmask8 cmp_res = _mm256_cmplt_epi64_mask(a, b);
                      __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_sltu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __mmask8 cmp_res = _mm256_cmplt_epu64_mask(a, b);
                      __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_xor(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_xor_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_sra(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i shamt =
                          _mm256_and_si256(b, _mm256_set1_epi64x(0x3f));
                      return _mm256_mask_srav_epi64(dst, amask, a, shamt);
                    });
}

ExecResult exec_srl(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i shamt =
                          _mm256_and_si256(b, _mm256_set1_epi64x(0x3f));
                      return _mm256_mask_srlv_epi64(dst, amask, a, shamt);
                    });
}

ExecResult exec_or(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_or_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_and(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_and_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_addi(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_add_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_slti(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __mmask8 cmp_res = _mm256_cmplt_epi64_mask(a, b);
                      __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_sltiu(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __mmask8 cmp_res = _mm256_cmplt_epu64_mask(a, b);
                      __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_xori(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_xor_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_ori(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_or_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_andi(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_and_epi64(dst, amask, a, b);
                    });
}

ExecResult exec_slli(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i shamt =
                          _mm256_and_si256(b, _mm256_set1_epi64x(0x3f));
                      return _mm256_mask_sllv_epi64(dst, amask, a, shamt);
                    });
}

ExecResult exec_srai(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i shamt =
                          _mm256_and_si256(b, _mm256_set1_epi64x(0x3f));
                      return _mm256_mask_srav_epi64(dst, amask, a, shamt);
                    });
}

ExecResult exec_srli(VectorRegister &v, const RVInstr &instr) {
  return exec_itype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i shamt =
                          _mm256_and_si256(b, _mm256_set1_epi64x(0x3f));
                      return _mm256_mask_srlv_epi64(dst, amask, a, shamt);
                    });
}

ExecResult exec_csrxx(VectorRegister &v, const RVInstr &instr) {
  __m256i csr_val;
  if (instr.csr() < CSRFIELD_CORE_END) {
    fmt::print("Unsupported csr field\n");
    abort();
  } else if (instr.csr() < CSRFIELD_THREAD_END) {
    /* CSR values are processed when VectorRegister is created, so we dont need
     * to deal with broadcast here */
    switch (instr.csr()) {
      case MSCRATCH:
        csr_val = v.mscratch();
        break;
      case MEPC:
        csr_val = v.mepc();
        break;
      case MCAUSE:
        csr_val = v.mcause();
        break;
      case MTVAL:
        csr_val = v.mtval();
        break;
      case MHARTID:
        csr_val = v.mhartid();
        break;
      default:
        fmt::print("Unsupported csr field\n");
        abort();
    }
  } else {
    fmt::print("Unsupported csr field\n");
    abort();
  }
  v.gpr(instr.rd()) =
      _mm256_mask_mov_epi64(v.gpr(instr.rd()), v.amask(), csr_val);

  v.pc() =
      _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), _mm256_set1_epi64x(4));
  return {ExecResult::State::NORMAL};
}

ExecResult exec_csrrw(VectorRegister &v, const RVInstr &instr) {
  return exec_csrxx(v, instr);
}

ExecResult exec_csrrs(VectorRegister &v, const RVInstr &instr) {
  return exec_csrxx(v, instr);
}

ExecResult exec_csrrc(VectorRegister &v, const RVInstr &instr) {
  return exec_csrxx(v, instr);
}

ExecResult exec_csrrwi(VectorRegister &v, const RVInstr &instr) {
  return exec_csrxx(v, instr);
}

ExecResult exec_csrrsi(VectorRegister &v, const RVInstr &instr) {
  return exec_csrxx(v, instr);
}

ExecResult exec_csrrci(VectorRegister &v, const RVInstr &instr) {
  return exec_csrxx(v, instr);
}

ExecResult exec_mul(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      return _mm256_mask_mullo_epi64(dst, amask, a, b);
                    });
}

/*
  Calc uint64_t * uint64_t higher 64-bit
  A = (A_hi << 32) + A_lo
  B = (B_hi << 32) + B_lo
  A * B = A_hi * B_hi + A_hi * B_lo + A_lo * B_hi + A_lo * B_lo
 */
__m512i mulhu_512(__m512i a, __m512i b) {
  __m512i lo_lo = _mm512_mul_epu32(a, b);
  __m512i hi_lo = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), b);
  __m512i lo_hi = _mm512_mul_epu32(a, _mm512_srli_epi64(b, 32));
  /* result base + carry from lower 32-bit results */
  __m512i hi_hi =
      _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));

  /* Calc carry in lower 32-bit */
  __m512i carry_lo = _mm512_srli_epi64(lo_lo, 32);
  __m512i sum = _mm512_add_epi64(
      carry_lo, _mm512_and_si512(hi_lo, _mm512_set1_epi64(0xFFFFFFFFULL)));
  sum = _mm512_add_epi64(
      sum, _mm512_and_si512(lo_hi, _mm512_set1_epi64(0xFFFFFFFFULL)));
  __m512i carry_hi = _mm512_srli_epi64(sum, 32);

  /* result = hi_hi + hi_lo >> 32 + lo_hi >> 32 + carry_hi */
  __m512i res = _mm512_add_epi64(hi_hi, _mm512_srli_epi64(hi_lo, 32));
  res = _mm512_add_epi64(res, _mm512_srli_epi64(lo_hi, 32));
  res = _mm512_add_epi64(res, carry_hi);

  return res;
}

/*
  A_signed = A_unsigned - (Asign * 2^64)
  B_signed = B_unsigned - (Bsign * 2^64)
  A * B = A_u * B_u - A_u * Bsign * 2 ^ 64 - B_u * Asign * 2 ^ 64 + (ignore)
*/
__m512i mulh_512(__m512i a, __m512i b) {
  __m512i res = mulhu_512(a, b);

  __mmask8 mask_a_neg = _mm512_movepi64_mask(a);
  res = _mm512_mask_sub_epi64(res, mask_a_neg, res, b);

  __mmask8 mask_b_neg = _mm512_movepi64_mask(b);
  res = _mm512_mask_sub_epi64(res, mask_b_neg, res, a);

  return res;
}

__m512i mulhsu_512(__m512i a, __m512i b) {
  __m512i res = mulhu_512(a, b);

  __mmask16 mask_a_neg = _mm512_movepi64_mask(a);
  res = _mm512_mask_sub_epi64(res, mask_a_neg, res, b);

  return res;
}

ExecResult exec_mulh(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m512i a_512 = _mm512_castsi256_si512(a);
                      __m512i b_512 = _mm512_castsi256_si512(b);
                      __m512i res_512 = mulh_512(a_512, b_512);
                      __m256i res = _mm512_castsi512_si256(res_512);

                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_mulhu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m512i a_512 = _mm512_castsi256_si512(a);
                      __m512i b_512 = _mm512_castsi256_si512(b);
                      __m512i res_512 = mulhu_512(a_512, b_512);
                      __m256i res = _mm512_castsi512_si256(res_512);

                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_mulhsu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m512i a_512 = _mm512_castsi256_si512(a);
                      __m512i b_512 = _mm512_castsi256_si512(b);
                      __m512i res_512 = mulhsu_512(a_512, b_512);
                      __m256i res = _mm512_castsi512_si256(res_512);

                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

#ifdef SCALAR_FALLBACK_LOADSTORE
/* AVX family does not contain integer division intrinsic, fallback to scalar */
ExecResult exec_div(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      alignas(32) int64_t av[4], bv[4], rv[4];
                      _mm256_store_si256(reinterpret_cast<__m256i *>(av), a);
                      _mm256_store_si256(reinterpret_cast<__m256i *>(bv), b);
                      for (int i = 0; i < 4; i++) {
                        rv[i] = (amask & (1 << i)) ? av[i] / bv[i] : 0;
                      }
                      return _mm256_mask_load_epi64(
                          dst, amask, reinterpret_cast<__m256i *>(rv));
                    });
}

ExecResult exec_divu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      alignas(32) uint64_t av[4], bv[4], rv[4];
                      _mm256_store_si256(reinterpret_cast<__m256i *>(av), a);
                      _mm256_store_si256(reinterpret_cast<__m256i *>(bv), b);
                      for (int i = 0; i < 4; i++) {
                        rv[i] = (amask & (1 << i)) ? av[i] / bv[i] : 0;
                      }
                      return _mm256_mask_load_epi64(
                          dst, amask, reinterpret_cast<__m256i *>(rv));
                    });
}

ExecResult exec_rem(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      alignas(32) int64_t av[4], bv[4], rv[4];
                      _mm256_store_si256(reinterpret_cast<__m256i *>(av), a);
                      _mm256_store_si256(reinterpret_cast<__m256i *>(bv), b);
                      for (int i = 0; i < 4; i++) {
                        rv[i] = (amask & (1 << i)) ? av[i] % bv[i] : 0;
                      }
                      return _mm256_mask_load_epi64(
                          dst, amask, reinterpret_cast<__m256i *>(rv));
                    });
}

ExecResult exec_remu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      alignas(32) uint64_t av[4], bv[4], rv[4];
                      _mm256_store_si256(reinterpret_cast<__m256i *>(av), a);
                      _mm256_store_si256(reinterpret_cast<__m256i *>(bv), b);
                      for (int i = 0; i < 4; i++) {
                        rv[i] = (amask & (1 << i)) ? av[i] % bv[i] : 0;
                      }
                      return _mm256_mask_load_epi64(
                          dst, amask, reinterpret_cast<__m256i *>(rv));
                    });
}
#else
ExecResult exec_div(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &rs1, const __m256i &rs2) {
                      /* Extract to scalar GPRs */
                      int64_t a0 = _mm256_extract_epi64(rs1, 0);
                      int64_t b0 = _mm256_extract_epi64(rs2, 0);

                      int64_t a1 = _mm256_extract_epi64(rs1, 1);
                      int64_t b1 = _mm256_extract_epi64(rs2, 1);

                      int64_t a2 = _mm256_extract_epi64(rs1, 2);
                      int64_t b2 = _mm256_extract_epi64(rs2, 2);

                      int64_t a3 = _mm256_extract_epi64(rs1, 3);
                      int64_t b3 = _mm256_extract_epi64(rs2, 3);

                      int64_t r0 = (amask & (1 << 0)) ? a0 / b0 : 0;
                      int64_t r1 = (amask & (1 << 1)) ? a1 / b1 : 0;
                      int64_t r2 = (amask & (1 << 2)) ? a2 / b2 : 0;
                      int64_t r3 = (amask & (1 << 3)) ? a3 / b3 : 0;

                      __m256i res = _mm256_set_epi64x(r3, r2, r1, r0);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_divu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &rs1, const __m256i &rs2) {
                      /* Extract to scalar GPRs */
                      uint64_t a0 = _mm256_extract_epi64(rs1, 0);
                      uint64_t b0 = _mm256_extract_epi64(rs2, 0);

                      uint64_t a1 = _mm256_extract_epi64(rs1, 1);
                      uint64_t b1 = _mm256_extract_epi64(rs2, 1);

                      uint64_t a2 = _mm256_extract_epi64(rs1, 2);
                      uint64_t b2 = _mm256_extract_epi64(rs2, 2);

                      uint64_t a3 = _mm256_extract_epi64(rs1, 3);
                      uint64_t b3 = _mm256_extract_epi64(rs2, 3);

                      uint64_t r0 = (amask & (1 << 0)) ? a0 / b0 : 0;
                      uint64_t r1 = (amask & (1 << 1)) ? a1 / b1 : 0;
                      uint64_t r2 = (amask & (1 << 2)) ? a2 / b2 : 0;
                      uint64_t r3 = (amask & (1 << 3)) ? a3 / b3 : 0;

                      __m256i res = _mm256_set_epi64x(r3, r2, r1, r0);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_rem(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &rs1, const __m256i &rs2) {
                      /* Extract to scalar GPRs */
                      int64_t a0 = _mm256_extract_epi64(rs1, 0);
                      int64_t b0 = _mm256_extract_epi64(rs2, 0);

                      int64_t a1 = _mm256_extract_epi64(rs1, 1);
                      int64_t b1 = _mm256_extract_epi64(rs2, 1);

                      int64_t a2 = _mm256_extract_epi64(rs1, 2);
                      int64_t b2 = _mm256_extract_epi64(rs2, 2);

                      int64_t a3 = _mm256_extract_epi64(rs1, 3);
                      int64_t b3 = _mm256_extract_epi64(rs2, 3);

                      int64_t r0 = (amask & (1 << 0)) ? a0 % b0 : 0;
                      int64_t r1 = (amask & (1 << 1)) ? a1 % b1 : 0;
                      int64_t r2 = (amask & (1 << 2)) ? a2 % b2 : 0;
                      int64_t r3 = (amask & (1 << 3)) ? a3 % b3 : 0;

                      __m256i res = _mm256_set_epi64x(r3, r2, r1, r0);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_remu(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &rs1, const __m256i &rs2) {
                      /* Extract to scalar GPRs */
                      uint64_t a0 = _mm256_extract_epi64(rs1, 0);
                      uint64_t b0 = _mm256_extract_epi64(rs2, 0);

                      uint64_t a1 = _mm256_extract_epi64(rs1, 1);
                      uint64_t b1 = _mm256_extract_epi64(rs2, 1);

                      uint64_t a2 = _mm256_extract_epi64(rs1, 2);
                      uint64_t b2 = _mm256_extract_epi64(rs2, 2);

                      uint64_t a3 = _mm256_extract_epi64(rs1, 3);
                      uint64_t b3 = _mm256_extract_epi64(rs2, 3);

                      uint64_t r0 = (amask & (1 << 0)) ? a0 % b0 : 0;
                      uint64_t r1 = (amask & (1 << 1)) ? a1 % b1 : 0;
                      uint64_t r2 = (amask & (1 << 2)) ? a2 % b2 : 0;
                      uint64_t r3 = (amask & (1 << 3)) ? a3 % b3 : 0;

                      __m256i res = _mm256_set_epi64x(r3, r2, r1, r0);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

#endif

ExecResult exec_addiw(VectorRegister &v, const RVInstr &instr) {
  return exec_itype_32(v, instr,
                       [](const __m256i &dst, const __mmask8 &amask,
                          const __m256i &a, const __m256i &b) {
                         return _mm256_mask_add_epi64(dst, amask, a, b);
                       });
}

ExecResult exec_slliw(VectorRegister &v, const RVInstr &instr) {
  return exec_itype_32(v, instr,
                       [](const __m256i &dst, const __mmask8 &amask,
                          const __m256i &a, const __m256i &b) {
                         __m256i shamt =
                             _mm256_and_si256(b, _mm256_set1_epi64x(0x1f));
                         return _mm256_mask_sllv_epi64(dst, amask, a, shamt);
                       });
}

ExecResult exec_srliw(VectorRegister &v, const RVInstr &instr) {
  return exec_itype_32(v, instr,
                       [](const __m256i &dst, const __mmask8 &amask,
                          const __m256i &a, const __m256i &b) {
                         __m256i shamt =
                             _mm256_and_si256(b, _mm256_set1_epi64x(0x1f));
                         return _mm256_mask_srlv_epi64(dst, amask, a, shamt);
                       });
}

ExecResult exec_sraiw(VectorRegister &v, const RVInstr &instr) {
  return exec_itype_32(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i sext_a = _mm256_slli_epi64(a, 32);
        sext_a = _mm256_srai_epi64(sext_a, 32);
        __m256i shamt = _mm256_and_si256(b, _mm256_set1_epi64x(0x1f));
        return _mm256_mask_srav_epi64(dst, amask, sext_a, shamt);
      });
}

ExecResult exec_addw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<true>(v, instr,
                             [](const __m256i &dst, const __mmask8 &amask,
                                const __m256i &a, const __m256i &b) {
                               return _mm256_mask_add_epi64(dst, amask, a, b);
                             });
}

ExecResult exec_subw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<true>(v, instr,
                             [](const __m256i &dst, const __mmask8 &amask,
                                const __m256i &a, const __m256i &b) {
                               return _mm256_mask_sub_epi64(dst, amask, a, b);
                             });
}

ExecResult exec_sllw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<true>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i shamt = _mm256_and_si256(b, _mm256_set1_epi64x(0x1f));
        return _mm256_mask_sllv_epi64(dst, amask, a, shamt);
      });
}

ExecResult exec_srlw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<false>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i shamt = _mm256_and_si256(b, _mm256_set1_epi64x(0x1f));
        return _mm256_mask_srlv_epi64(dst, amask, a, shamt);
      });
}

ExecResult exec_sraw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<true>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i shamt = _mm256_and_si256(b, _mm256_set1_epi64x(0x1f));
        return _mm256_mask_srav_epi64(dst, amask, a, shamt);
      });
}

ExecResult exec_mulw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<true>(v, instr,
                             [](const __m256i &dst, const __mmask8 &amask,
                                const __m256i &a, const __m256i &b) {
                               return _mm256_mask_mullo_epi64(dst, amask, a, b);
                             });
}

/* double can calculate precise arithmetic up to 53-bit, which fits 32-bit
 * values */
ExecResult exec_divw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<true>(v, instr,
                             [](const __m256i &dst, const __mmask8 &amask,
                                const __m256i &a, const __m256i &b) {
                               __m256d a_d = _mm256_cvtepi64_pd(a);
                               __m256d b_d = _mm256_cvtepi64_pd(b);
                               __m256d res_d = _mm256_div_pd(a_d, b_d);
                               return _mm256_mask_cvttpd_epi64(dst, amask,
                                                               res_d);
                             });
}

ExecResult exec_divuw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<false>(v, instr,
                              [](const __m256i &dst, const __mmask8 &amask,
                                 const __m256i &a, const __m256i &b) {
                                __m256d a_d = _mm256_cvtepu64_pd(a);
                                __m256d b_d = _mm256_cvtepu64_pd(b);
                                __m256d res_d = _mm256_div_pd(a_d, b_d);
                                return _mm256_mask_cvttpd_epi64(dst, amask,
                                                                res_d);
                              });
}

/* No modulo instruction in AVX family */
ExecResult exec_remw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &rs1, const __m256i &rs2) {
                      /* Extract to scalar GPRs */
                      int32_t a0 = _mm256_extract_epi32(rs1, 0);
                      int32_t b0 = _mm256_extract_epi32(rs2, 0);

                      int32_t a1 = _mm256_extract_epi32(rs1, 2);
                      int32_t b1 = _mm256_extract_epi32(rs2, 2);

                      int32_t a2 = _mm256_extract_epi32(rs1, 4);
                      int32_t b2 = _mm256_extract_epi32(rs2, 4);

                      int32_t a3 = _mm256_extract_epi32(rs1, 6);
                      int32_t b3 = _mm256_extract_epi32(rs2, 6);

                      int32_t r0 = (amask & (1 << 0)) ? a0 % b0 : 0;
                      int32_t r1 = (amask & (1 << 1)) ? a1 % b1 : 0;
                      int32_t r2 = (amask & (1 << 2)) ? a2 % b2 : 0;
                      int32_t r3 = (amask & (1 << 3)) ? a3 % b3 : 0;

                      __m256i res = _mm256_set_epi64x(r3, r2, r1, r0);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_remuw(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &rs1,
         const __m256i &rs2) {
        /* Extract to scalar GPRs */
        uint32_t a0 = _mm256_extract_epi32(rs1, 0);
        uint32_t b0 = _mm256_extract_epi32(rs2, 0);

        uint32_t a1 = _mm256_extract_epi32(rs1, 2);
        uint32_t b1 = _mm256_extract_epi32(rs2, 2);

        uint32_t a2 = _mm256_extract_epi32(rs1, 4);
        uint32_t b2 = _mm256_extract_epi32(rs2, 4);

        uint32_t a3 = _mm256_extract_epi32(rs1, 6);
        uint32_t b3 = _mm256_extract_epi32(rs2, 6);

        uint64_t r0 = (amask & (1 << 0)) ? static_cast<uint64_t>(a0 % b0) : 0;
        uint64_t r1 = (amask & (1 << 1)) ? static_cast<uint64_t>(a1 % b1) : 0;
        uint64_t r2 = (amask & (1 << 2)) ? static_cast<uint64_t>(a2 % b2) : 0;
        uint64_t r3 = (amask & (1 << 3)) ? static_cast<uint64_t>(a3 % b3) : 0;

        __m256i res = _mm256_set_epi64x(r3, r2, r1, r0);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_flw(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fsw(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fld(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fsd(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fmadd_s(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b, const __m256 &c) {
        __m256 res = _mm256_mask_fmadd_ps(a, amask, b, c);
        return _mm256_mask_mov_ps(dst, amask, res);
      });
}

ExecResult exec_fmsub_s(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b, const __m256 &c) {
        __m256 res = _mm256_mask_fmsub_ps(a, amask, b, c);
        return _mm256_mask_mov_ps(dst, amask, res);
      });
}

ExecResult exec_fnmadd_s(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b, const __m256 &c) {
        __m256 res = _mm256_mask_fnmsub_ps(a, amask, b, c);
        return _mm256_mask_mov_ps(dst, amask, res);
      });
}

ExecResult exec_fnmsub_s(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b, const __m256 &c) {
        __m256 res = _mm256_mask_fnmadd_ps(a, amask, b, c);
        return _mm256_mask_mov_ps(dst, amask, res);
      });
}

ExecResult exec_fadd_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(v, instr,
                                  [](const __m256 &dst, const __mmask8 &amask,
                                     const __m256 &a, const __m256 &b) {
                                    return _mm256_mask_add_ps(dst, amask, a, b);
                                  });
}

ExecResult exec_fsub_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(v, instr,
                                  [](const __m256 &dst, const __mmask8 &amask,
                                     const __m256 &a, const __m256 &b) {
                                    return _mm256_mask_sub_ps(dst, amask, a, b);
                                  });
}

ExecResult exec_fmul_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(v, instr,
                                  [](const __m256 &dst, const __mmask8 &amask,
                                     const __m256 &a, const __m256 &b) {
                                    return _mm256_mask_mul_ps(dst, amask, a, b);
                                  });
}

ExecResult exec_fdiv_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(v, instr,
                                  [](const __m256 &dst, const __mmask8 &amask,
                                     const __m256 &a, const __m256 &b) {
                                    return _mm256_mask_div_ps(dst, amask, a, b);
                                  });
}

ExecResult exec_fsqrt_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(v, instr,
                                  [](const __m256 &dst, const __mmask8 &amask,
                                     const __m256 &a, const __m256 &b) {
                                    return _mm256_mask_sqrt_ps(dst, amask, a);
                                  });
}

ExecResult exec_fsgnj_s(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i sign = _mm256_and_si256(b, _mm256_set1_epi64x(F32_SIGN));
        __m256i cleared = _mm256_and_si256(a, _mm256_set1_epi64x(~F32_SIGN));
        return _mm256_mask_or_epi64(dst, amask, cleared, sign);
      });
}

ExecResult exec_fsgnjn_s(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i not_b = _mm256_xor_epi64(b, _mm256_set1_epi64x(-1));
        __m256i sign = _mm256_and_si256(not_b, _mm256_set1_epi64x(F32_SIGN));
        __m256i cleared = _mm256_and_si256(a, _mm256_set1_epi64x(~F32_SIGN));
        return _mm256_mask_or_epi64(dst, amask, cleared, sign);
      });
}

ExecResult exec_fsgnjx_s(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i sign = _mm256_xor_epi64(a, b);
        sign = _mm256_and_si256(sign, _mm256_set1_epi64x(F32_SIGN));
        __m256i cleared = _mm256_and_si256(a, _mm256_set1_epi64x(~F32_SIGN));
        return _mm256_mask_or_epi64(dst, amask, cleared, sign);
      });
}

ExecResult exec_fmin_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __m256 res = _mm256_min_ps(a, b);
        __mmask8 eq = _mm256_cmp_ps_mask(a, b, _CMP_EQ_OQ);
        __m256 signed_zero = _mm256_castsi256_ps(
            _mm256_or_si256(_mm256_castps_si256(a), _mm256_castps_si256(b)));
        res = _mm256_mask_mov_ps(res, eq, signed_zero);
        return _mm256_mask_mov_ps(dst, amask, res);
      });
}

ExecResult exec_fmax_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __m256 res = _mm256_max_ps(a, b);
        __mmask8 eq = _mm256_cmp_ps_mask(a, b, _CMP_EQ_OQ);
        __m256 signed_zero = _mm256_castsi256_ps(
            _mm256_and_si256(_mm256_castps_si256(a), _mm256_castps_si256(b)));
        res = _mm256_mask_mov_ps(res, eq, signed_zero);
        return _mm256_mask_mov_ps(dst, amask, res);
      });
}

ExecResult exec_feq_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __mmask8 cmp_res = _mm256_cmp_ps_mask(a, b, _CMP_EQ_OQ);
        cmp_res = bit_compact(cmp_res);
        __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_flt_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __mmask8 cmp_res = _mm256_cmp_ps_mask(a, b, _CMP_LT_OQ);
        cmp_res = bit_compact(cmp_res);
        __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_fle_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __mmask8 cmp_res = _mm256_cmp_ps_mask(a, b, _CMP_LE_OQ);
        cmp_res = bit_compact(cmp_res);
        __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_fclass_s(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype_32<false>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        /* a: f32 bit pattern in bits [31:0] of each 64-bit lane
         * f32 layout: sign[31] | exp[30:23] | frac[22:0] */
        const __m256i exp_mask = _mm256_set1_epi64x(0xFF);
        const __m256i frac_mask = _mm256_set1_epi64x(0x7FFFFF);
        const __m256i zero = _mm256_setzero_si256();

        __m256i sign = _mm256_srli_epi64(a, 31);
        __m256i exp = _mm256_and_si256(_mm256_srli_epi64(a, 23), exp_mask);
        __m256i frac = _mm256_and_si256(a, frac_mask);

        __mmask8 neg = _mm256_cmpneq_epi64_mask(sign, zero);
        __mmask8 inf_or_nan = _mm256_cmpeq_epi64_mask(exp, exp_mask);
        __mmask8 sub_or_zero = _mm256_cmpeq_epi64_mask(exp, zero);
        __mmask8 frac_zero = _mm256_cmpeq_epi64_mask(frac, zero);
        __mmask8 is_nan = inf_or_nan & ~frac_zero;
        /* quiet bit: bit 22 of fraction */
        __mmask8 quiet =
            _mm256_cmpneq_epi64_mask(_mm256_srli_epi64(frac, 22), zero);
        __mmask8 is_snan = is_nan & ~quiet;

        __m256i res = _mm256_setzero_si256();
        /* bit 0: -inf */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & neg & inf_or_nan & frac_zero,
                                         1LL << 0));
        /* bit 1: -normal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(
                     amask & neg & ~inf_or_nan & ~sub_or_zero, 1LL << 1));
        /* bit 2: -subnormal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & neg & sub_or_zero & ~frac_zero,
                                         1LL << 2));
        /* bit 3: -0 */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & neg & sub_or_zero & frac_zero,
                                         1LL << 3));
        /* bit 4: +0 */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & ~neg & sub_or_zero & frac_zero,
                                         1LL << 4));
        /* bit 5: +subnormal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(
                     amask & ~neg & sub_or_zero & ~frac_zero, 1LL << 5));
        /* bit 6: +normal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(
                     amask & ~neg & ~inf_or_nan & ~sub_or_zero, 1LL << 6));
        /* bit 7: +inf */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & ~neg & inf_or_nan & frac_zero,
                                         1LL << 7));
        /* bit 8: signaling NaN */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & is_snan, 1LL << 8));
        /* bit 9: quiet NaN */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & is_nan & ~is_snan, 1LL << 9));

        return _mm256_mask_blend_epi64(amask, dst, res);
      });
}

ExecResult exec_fcvt_w_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __m256i res = _mm256_mask_cvtps_epi32(dst, amask, a);
        res = _mm256_slli_epi64(res, 32);
        return _mm256_srai_epi64(res, 32);
      });
}

ExecResult exec_fcvt_wu_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        /* Out of range neg number will result in 0, check first */
        __mmask8 is_neg =
            _mm256_cmp_ps_mask(a, _mm256_setzero_ps(), _CMP_LT_OQ);
        __m256 a_pos = _mm256_mask_blend_ps(is_neg, a, _mm256_setzero_ps());
        __m256i res = _mm256_mask_cvtps_epu32(dst, amask, a_pos);
        return _mm256_and_si256(res, _mm256_set1_epi64x(0xFFFFFFFFULL));
      });
}

ExecResult exec_fcvt_s_w(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256i, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        return _mm256_mask_cvtepi32_ps(dst, amask, a);
      });
}

ExecResult exec_fcvt_s_wu(VectorRegister &v, const RVInstr &instr) {
  return exec_float<true, __m256i, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        return _mm256_mask_cvtepu32_ps(dst, amask, a);
      });
}

ExecResult exec_fmv_x_w(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fmv_w_x(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fcvt_l_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __m256 packed = _mm256_maskz_compress_ps(0x55, a);
        __m128 lower = _mm256_castps256_ps128(packed);
        return _mm256_mask_cvtps_epi64(dst, amask, lower);
      });
}

ExecResult exec_fcvt_lu_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        /* Out of range neg number will result in 0, check first */
        __m256 packed = _mm256_maskz_compress_ps(0x55, a);
        __mmask8 is_neg =
            _mm256_cmp_ps_mask(packed, _mm256_setzero_ps(), _CMP_LT_OQ);
        __m256 a_pos =
            _mm256_mask_blend_ps(is_neg, packed, _mm256_setzero_ps());
        __m128 lower = _mm256_castps256_ps128(a_pos);
        return _mm256_mask_cvtps_epu64(dst, amask, lower);
      });
}

ExecResult exec_fcvt_s_l(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256i, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m128 res = _mm256_maskz_cvtepi64_ps(amask, a);
        res = _mm_maskz_compress_ps(amask, res);
        __m256 res_256 = _mm256_castps128_ps256(res);
        __mmask8 amask_spread = bit_spread(amask);
        return _mm256_mask_expand_ps(dst, amask_spread, res_256);
      });
}

ExecResult exec_fcvt_s_lu(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256i, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m128 res = _mm256_maskz_cvtepu64_ps(amask, a);
        res = _mm_maskz_compress_ps(amask, res);
        __m256 res_256 = _mm256_castps128_ps256(res);
        __mmask8 amask_spread = bit_spread(amask);
        return _mm256_mask_expand_ps(dst, amask_spread, res_256);
      });
}

ExecResult exec_fmadd_d(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b, const __m256d &c) {
        __m256d res = _mm256_mask_fmadd_pd(a, amask, b, c);
        return _mm256_mask_mov_pd(dst, amask, res);
      });
}

ExecResult exec_fmsub_d(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b, const __m256d &c) {
        __m256d res = _mm256_mask_fmsub_pd(a, amask, b, c);
        return _mm256_mask_mov_pd(dst, amask, res);
      });
}

ExecResult exec_fnmadd_d(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b, const __m256d &c) {
        __m256d res = _mm256_mask_fnmsub_pd(a, amask, b, c);
        return _mm256_mask_mov_pd(dst, amask, res);
      });
}

ExecResult exec_fnmsub_d(VectorRegister &v, const RVInstr &instr) {
  return exec_fused<__m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b, const __m256d &c) {
        __m256d res = _mm256_mask_fnmadd_pd(a, amask, b, c);
        return _mm256_mask_mov_pd(dst, amask, res);
      });
}

ExecResult exec_fadd_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        return _mm256_mask_add_pd(dst, amask, a, b);
      });
}

ExecResult exec_fsub_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        return _mm256_mask_sub_pd(dst, amask, a, b);
      });
}

ExecResult exec_fmul_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        return _mm256_mask_mul_pd(dst, amask, a, b);
      });
}

ExecResult exec_fdiv_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        return _mm256_mask_div_pd(dst, amask, a, b);
      });
}

ExecResult exec_fsqrt_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        return _mm256_mask_sqrt_pd(dst, amask, a);
      });
}

ExecResult exec_fsgnj_d(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i sign = _mm256_and_si256(b, _mm256_set1_epi64x(F64_SIGN));
        __m256i cleared = _mm256_and_si256(a, _mm256_set1_epi64x(~F64_SIGN));
        return _mm256_mask_or_epi64(dst, amask, cleared, sign);
      });
}

ExecResult exec_fsgnjn_d(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i not_b = _mm256_xor_epi64(b, _mm256_set1_epi64x(-1));
        __m256i sign = _mm256_and_si256(not_b, _mm256_set1_epi64x(F64_SIGN));
        __m256i cleared = _mm256_and_si256(a, _mm256_set1_epi64x(~F64_SIGN));
        return _mm256_mask_or_epi64(dst, amask, cleared, sign);
      });
}

ExecResult exec_fsgnjx_d(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m256i sign = _mm256_xor_epi64(a, b);
        sign = _mm256_and_si256(sign, _mm256_set1_epi64x(F64_SIGN));
        __m256i cleared = _mm256_and_si256(a, _mm256_set1_epi64x(~F64_SIGN));
        return _mm256_mask_or_epi64(dst, amask, cleared, sign);
      });
}

ExecResult exec_fmin_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __m256d res = _mm256_min_pd(a, b);
        __mmask8 eq = _mm256_cmp_pd_mask(a, b, _CMP_EQ_OQ);
        __m256d signed_zero = _mm256_castsi256_pd(
            _mm256_or_si256(_mm256_castpd_si256(a), _mm256_castpd_si256(b)));
        res = _mm256_mask_mov_pd(res, eq, signed_zero);
        return _mm256_mask_mov_pd(dst, amask, res);
      });
}

ExecResult exec_fmax_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __m256d res = _mm256_max_pd(a, b);
        __mmask8 eq = _mm256_cmp_pd_mask(a, b, _CMP_EQ_OQ);
        __m256d signed_zero = _mm256_castsi256_pd(
            _mm256_and_si256(_mm256_castpd_si256(a), _mm256_castpd_si256(b)));
        res = _mm256_mask_mov_pd(res, eq, signed_zero);
        return _mm256_mask_mov_pd(dst, amask, res);
      });
}

ExecResult exec_feq_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __mmask8 cmp_res = _mm256_cmp_pd_mask(a, b, _CMP_EQ_OQ);
        __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_flt_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __mmask8 cmp_res = _mm256_cmp_pd_mask(a, b, _CMP_LT_OQ);
        __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_fle_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __mmask8 cmp_res = _mm256_cmp_pd_mask(a, b, _CMP_LE_OQ);
        __m256i res = _mm256_maskz_set1_epi64(cmp_res, 1);
        return _mm256_mask_mov_epi64(dst, amask, res);
      });
}

ExecResult exec_fclass_d(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        /* a: f64 bit pattern, full 64-bit lane
         * f64 layout: sign[63] | exp[62:52] | frac[51:0] */
        const __m256i exp_mask = _mm256_set1_epi64x(0x7FF);
        const __m256i frac_mask = _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL);
        const __m256i zero = _mm256_setzero_si256();

        __m256i sign = _mm256_srli_epi64(a, 63);
        __m256i exp = _mm256_and_si256(_mm256_srli_epi64(a, 52), exp_mask);
        __m256i frac = _mm256_and_si256(a, frac_mask);

        __mmask8 neg = _mm256_cmpneq_epi64_mask(sign, zero);
        __mmask8 inf_or_nan = _mm256_cmpeq_epi64_mask(exp, exp_mask);
        __mmask8 sub_or_zero = _mm256_cmpeq_epi64_mask(exp, zero);
        __mmask8 frac_zero = _mm256_cmpeq_epi64_mask(frac, zero);
        __mmask8 is_nan = inf_or_nan & ~frac_zero;
        /* quiet bit: bit 51 of fraction */
        __mmask8 quiet =
            _mm256_cmpneq_epi64_mask(_mm256_srli_epi64(frac, 51), zero);
        __mmask8 is_snan = is_nan & ~quiet;

        __m256i res = _mm256_setzero_si256();
        /* bit 0: -inf */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & neg & inf_or_nan & frac_zero,
                                         1LL << 0));
        /* bit 1: -normal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(
                     amask & neg & ~inf_or_nan & ~sub_or_zero, 1LL << 1));
        /* bit 2: -subnormal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & neg & sub_or_zero & ~frac_zero,
                                         1LL << 2));
        /* bit 3: -0 */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & neg & sub_or_zero & frac_zero,
                                         1LL << 3));
        /* bit 4: +0 */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & ~neg & sub_or_zero & frac_zero,
                                         1LL << 4));
        /* bit 5: +subnormal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(
                     amask & ~neg & sub_or_zero & ~frac_zero, 1LL << 5));
        /* bit 6: +normal */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(
                     amask & ~neg & ~inf_or_nan & ~sub_or_zero, 1LL << 6));
        /* bit 7: +inf */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & ~neg & inf_or_nan & frac_zero,
                                         1LL << 7));
        /* bit 8: signaling NaN */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & is_snan, 1LL << 8));
        /* bit 9: quiet NaN */
        res = _mm256_or_si256(
            res, _mm256_maskz_set1_epi64(amask & is_nan & ~is_snan, 1LL << 9));

        return _mm256_mask_blend_epi64(amask, dst, res);
      });
}

ExecResult exec_fcvt_l_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        return _mm256_mask_cvtpd_epi64(dst, amask, a);
      });
}

ExecResult exec_fcvt_lu_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __mmask8 is_neg =
            _mm256_cmp_pd_mask(a, _mm256_setzero_pd(), _CMP_LT_OQ);
        __m256d a_pos = _mm256_mask_blend_pd(is_neg, a, _mm256_setzero_pd());
        return _mm256_mask_cvtpd_epu64(dst, amask, a_pos);
      });
}

ExecResult exec_fcvt_d_l(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256i, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        return _mm256_mask_cvtepi64_pd(dst, amask, a);
      });
}

ExecResult exec_fcvt_d_lu(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256i, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        return _mm256_mask_cvtepu64_pd(dst, amask, a);
      });
}

ExecResult exec_fmv_x_d(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fmv_d_x(VectorRegister &, const RVInstr &) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_fcvt_w_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __m128i res_i32 = _mm256_cvtpd_epi32(a);
        __m256i res_i64 = _mm256_cvtepi32_epi64(res_i32);
        return _mm256_mask_mov_epi64(dst, amask, res_i64);
      });
}

ExecResult exec_fcvt_wu_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256i>(
      v, instr,
      [](const __m256i &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __mmask8 is_neg =
            _mm256_cmp_pd_mask(a, _mm256_setzero_pd(), _CMP_LT_OQ);
        __m256d a_pos = _mm256_mask_blend_pd(is_neg, a, _mm256_setzero_pd());
        __m128i res_u32 = _mm256_cvtpd_epu32(a_pos);
        __m256i res_u64 = _mm256_cvtepu32_epi64(res_u32);
        return _mm256_mask_mov_epi64(dst, amask, res_u64);
      });
}

ExecResult exec_fcvt_d_w(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256i, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m128i low32 = _mm256_cvtepi64_epi32(a);
        return _mm256_mask_cvtepi32_pd(dst, amask, low32);
      });
}

ExecResult exec_fcvt_d_wu(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256i, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256i &a,
         const __m256i &b) {
        __m128i low32 = _mm256_cvtepi64_epi32(a);
        return _mm256_mask_cvtepu32_pd(dst, amask, low32);
      });
}

ExecResult exec_fcvt_s_d(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256d, __m256>(
      v, instr,
      [](const __m256 &dst, const __mmask8 &amask, const __m256d &a,
         const __m256d &b) {
        __m128 res = _mm256_maskz_cvtpd_ps(amask, a);
        res = _mm_maskz_compress_ps(amask, res);
        __m256 res_256 = _mm256_castps128_ps256(res);
        __mmask8 amask_spread = bit_spread(amask);
        return _mm256_mask_expand_ps(dst, amask_spread, res_256);
      });
}

ExecResult exec_fcvt_d_s(VectorRegister &v, const RVInstr &instr) {
  return exec_float<false, __m256, __m256d>(
      v, instr,
      [](const __m256d &dst, const __mmask8 &amask, const __m256 &a,
         const __m256 &b) {
        __m256 packed = _mm256_maskz_compress_ps(0x55, a);
        __m128 lower = _mm256_castps256_ps128(packed);
        return _mm256_mask_cvtps_pd(dst, amask, lower);
      });
}

ExecResult exec_fsa_pri_raise_n(VectorRegister &v, const RVInstr &instr) {
  v.prio() = _mm256_mask_add_epi64(v.prio(), v.amask(), v.prio(),
                                   _mm256_set1_epi64x(instr.simm()));
  v.prio() = _mm256_mask_min_epi64(v.prio(), v.amask(), v.prio(),
                                   _mm256_set1_epi64x(6));
  v.pc() =
      _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), _mm256_set1_epi64x(4));
  return {ExecResult::State::NORMAL};
}

ExecResult exec_fsa_pri_lower_n(VectorRegister &v, const RVInstr &instr) {
  v.prio() = _mm256_mask_sub_epi64(v.prio(), v.amask(), v.prio(),
                                   _mm256_set1_epi64x(instr.simm()));
  v.prio() = _mm256_mask_max_epi64(v.prio(), v.amask(), v.prio(),
                                   _mm256_set1_epi64x(0));
  v.pc() =
      _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), _mm256_set1_epi64x(4));
  return {ExecResult::State::NORMAL};
}

ExecResult exec_fsa_pri_reset(VectorRegister &v, const RVInstr &instr) {
  v.prio() = _mm256_mask_set1_epi64(v.prio(), v.amask(), 0);
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

ExecResult exec_czero_eqz(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i zero = _mm256_set1_epi64x(0);
                      __mmask8 cmp_res =
                          _mm256_cmp_epi64_mask(b, zero, _MM_CMPINT_EQ);
                      __m256i res = _mm256_maskz_mov_epi64(~cmp_res, a);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

ExecResult exec_czero_neq(VectorRegister &v, const RVInstr &instr) {
  return exec_rtype(v, instr,
                    [](const __m256i &dst, const __mmask8 &amask,
                       const __m256i &a, const __m256i &b) {
                      __m256i zero = _mm256_set1_epi64x(0);
                      __mmask8 cmp_res =
                          _mm256_cmp_epi64_mask(b, zero, _MM_CMPINT_NE);
                      __m256i res = _mm256_maskz_mov_epi64(~cmp_res, a);
                      return _mm256_mask_mov_epi64(dst, amask, res);
                    });
}

static inline bool all_one(__mmask8 n) {
  return !(n ^ ((1 << NUM_THREADS) - 1));
}

ExecResult exec_fsa_bar(VectorRegister &v, const RVInstr &instr) {
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);

  v.bmask() |= v.amask();

  if (all_one(v.bmask() | v.dmask())) {
    return {ExecResult::State::BARRED};
  } else {
    return {ExecResult::State::DIVERGED};
  }
}

ExecResult exec_ecall(VectorRegister &v, const RVInstr &instr) {
  v.dmask() |= v.amask();

  if (all_one(v.dmask())) {
    v.mcause() = _mm256_set1_epi64x(ECALL_FROM_M);
    return {ExecResult::State::EXCEPTIONED};
  } else {
    return {ExecResult::State::DIVERGED};
  }
}

template <typename T, typename Op>
static ExecResult exec_amo(VectorRegister &v, const RVInstr &instr, Op op) {
  const __m256i &rs1 = v.gpr(instr.rs1());
  const __m256i &rs2 = v.gpr(instr.rs2());
  const auto amask = v.amask();
  int64_t r0 = 0, r1 = 0, r2 = 0, r3 = 0;

  if (amask & (1 << 0)) {
    uint64_t addr = _mm256_extract_epi64(rs1, 0);
    v.remapper().remap(&addr);
    T val;
    if constexpr (sizeof(T) == 4) {
      val = static_cast<T>(_mm256_extract_epi32(rs2, 0));
    } else {
      val = static_cast<T>(_mm256_extract_epi64(rs2, 0));
    }
    r0 = op(v.dmi() + addr, val);
  }
  if (amask & (1 << 1)) {
    uint64_t addr = _mm256_extract_epi64(rs1, 1);
    v.remapper().remap(&addr);
    T val;
    if constexpr (sizeof(T) == 4) {
      val = static_cast<T>(_mm256_extract_epi32(rs2, 2));
    } else {
      val = static_cast<T>(_mm256_extract_epi64(rs2, 1));
    }
    r1 = op(v.dmi() + addr, val);
  }
  if (amask & (1 << 2)) {
    uint64_t addr = _mm256_extract_epi64(rs1, 2);
    v.remapper().remap(&addr);
    T val;
    if constexpr (sizeof(T) == 4) {
      val = static_cast<T>(_mm256_extract_epi32(rs2, 4));
    } else {
      val = static_cast<T>(_mm256_extract_epi64(rs2, 2));
    }
    r2 = op(v.dmi() + addr, val);
  }
  if (amask & (1 << 3)) {
    uint64_t addr = _mm256_extract_epi64(rs1, 3);
    v.remapper().remap(&addr);
    T val;
    if constexpr (sizeof(T) == 4) {
      val = static_cast<T>(_mm256_extract_epi32(rs2, 6));
    } else {
      val = static_cast<T>(_mm256_extract_epi64(rs2, 3));
    }
    r3 = op(v.dmi() + addr, val);
  }

  __m256i res = _mm256_setr_epi64x(r0, r1, r2, r3);
  v.gpr(instr.rd()) = _mm256_mask_blend_epi64(amask, v.gpr(instr.rd()), res);
  __m256i const4 = _mm256_set1_epi64x(4);
  v.pc() = _mm256_mask_add_epi64(v.pc(), v.amask(), v.pc(), const4);
  return {ExecResult::State::NORMAL};
}

ExecResult exec_amoswap_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    return amo.exchange(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoadd_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    return amo.fetch_add(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoxor_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    return amo.fetch_xor(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoand_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    return amo.fetch_and(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoor_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    return amo.fetch_or(val, std::memory_order_seq_cst);
  });
}

/* There is no fetch_min/max so we have to implement with CAS loop */
ExecResult exec_amomin_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    int32_t old_val = amo.load(std::memory_order_relaxed);
    int32_t new_val;
    do {
      new_val = (val < old_val) ? val : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    return static_cast<int64_t>(old_val);
  });
}

ExecResult exec_amomax_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int32_t>(v, instr, [](uint8_t *ptr, int32_t val) -> int64_t {
    std::atomic_ref<int32_t> amo(*reinterpret_cast<int32_t *>(ptr));
    int32_t old_val = amo.load(std::memory_order_relaxed);
    int32_t new_val;
    do {
      new_val = (val > old_val) ? val : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    return static_cast<int64_t>(old_val);
  });
}

ExecResult exec_amominu_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<uint32_t>(
      v, instr, [](uint8_t *ptr, uint32_t val) -> int64_t {
        std::atomic_ref<uint32_t> amo(*reinterpret_cast<uint32_t *>(ptr));
        uint32_t old_val = amo.load(std::memory_order_relaxed);
        uint32_t new_val;
        do {
          new_val = (val < old_val) ? val : old_val;
        } while (!amo.compare_exchange_weak(old_val, new_val,
                                            std::memory_order_seq_cst,
                                            std::memory_order_relaxed));
        return static_cast<int64_t>(static_cast<int32_t>(old_val));
      });
}

ExecResult exec_amomaxu_w(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<uint32_t>(
      v, instr, [](uint8_t *ptr, uint32_t val) -> int64_t {
        std::atomic_ref<uint32_t> amo(*reinterpret_cast<uint32_t *>(ptr));
        uint32_t old_val = amo.load(std::memory_order_relaxed);
        uint32_t new_val;
        do {
          new_val = (val > old_val) ? val : old_val;
        } while (!amo.compare_exchange_weak(old_val, new_val,
                                            std::memory_order_seq_cst,
                                            std::memory_order_relaxed));
        return static_cast<int64_t>(static_cast<int32_t>(old_val));
      });
}

ExecResult exec_amoswap_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    return amo.exchange(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoadd_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    return amo.fetch_add(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoxor_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    return amo.fetch_xor(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoand_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    return amo.fetch_and(val, std::memory_order_seq_cst);
  });
}

ExecResult exec_amoor_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    return amo.fetch_or(val, std::memory_order_seq_cst);
  });
}

/* There is no fetch_min/max so we have to implement with CAS loop */
ExecResult exec_amomin_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    int64_t old_val = amo.load(std::memory_order_relaxed);
    int64_t new_val;
    do {
      new_val = (val < old_val) ? val : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    return old_val;
  });
}

ExecResult exec_amomax_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<int64_t>(v, instr, [](uint8_t *ptr, int64_t val) -> int64_t {
    std::atomic_ref<int64_t> amo(*reinterpret_cast<int64_t *>(ptr));
    int64_t old_val = amo.load(std::memory_order_relaxed);
    int64_t new_val;
    do {
      new_val = (val > old_val) ? val : old_val;
    } while (!amo.compare_exchange_weak(old_val, new_val,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed));
    return old_val;
  });
}

ExecResult exec_amominu_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<uint64_t>(
      v, instr, [](uint8_t *ptr, uint64_t val) -> int64_t {
        std::atomic_ref<uint64_t> amo(*reinterpret_cast<uint64_t *>(ptr));
        uint64_t old_val = amo.load(std::memory_order_relaxed);
        uint64_t new_val;
        do {
          new_val = (val < old_val) ? val : old_val;
        } while (!amo.compare_exchange_weak(old_val, new_val,
                                            std::memory_order_seq_cst,
                                            std::memory_order_relaxed));
        return static_cast<int64_t>(old_val);
      });
}

ExecResult exec_amomaxu_d(VectorRegister &v, const RVInstr &instr) {
  return exec_amo<uint64_t>(
      v, instr, [](uint8_t *ptr, uint64_t val) -> int64_t {
        std::atomic_ref<uint64_t> amo(*reinterpret_cast<uint64_t *>(ptr));
        uint64_t old_val = amo.load(std::memory_order_relaxed);
        uint64_t new_val;
        do {
          new_val = (val > old_val) ? val : old_val;
        } while (!amo.compare_exchange_weak(old_val, new_val,
                                            std::memory_order_seq_cst,
                                            std::memory_order_relaxed));
        return static_cast<int64_t>(old_val);
      });
}

ExecResult exec_undef(VectorRegister &v, const RVInstr &instr) {
  fmt::print("Unsupported instruction\n");
  abort();
}

ExecResult exec_ebreak(VectorRegister &v, const RVInstr &instr) {
  fmt::print("Unsupported instruction\n");
  abort();
}

const ExecSIMDOp exec_simd_table[] = {
    exec_undef,  /* undef */
    exec_lui,    /* lui */
    exec_auipc,  /* auipc */
    exec_jal,    /* jal */
    exec_jalr,   /* jalr */
    exec_beq,    /* beq */
    exec_bne,    /* bne */
    exec_blt,    /* blt */
    exec_bge,    /* bge */
    exec_bltu,   /* bltu */
    exec_bgeu,   /* bgeu */
    exec_lb,     /* lb */
    exec_lh,     /* lh */
    exec_lw,     /* lw */
    exec_lbu,    /* lbu */
    exec_lhu,    /* lhu */
    exec_sb,     /* sb */
    exec_sh,     /* sh */
    exec_sw,     /* sw */
    exec_addi,   /* addi */
    exec_slti,   /* slti */
    exec_sltiu,  /* sltiu */
    exec_xori,   /* xori */
    exec_ori,    /* ori */
    exec_andi,   /* andi */
    exec_slli,   /* slli */
    exec_srli,   /* srli */
    exec_srai,   /* srai */
    exec_add,    /* add */
    exec_sub,    /* sub */
    exec_sll,    /* sll */
    exec_slt,    /* slt */
    exec_sltu,   /* sltu */
    exec_xor,    /* xor */
    exec_srl,    /* srl */
    exec_sra,    /* sra */
    exec_or,     /* or */
    exec_and,    /* and */
    exec_ecall,  /* ecall */
    exec_ebreak, /* ebreak */

    exec_csrrw,  /* csrrw */
    exec_csrrs,  /* csrrs */
    exec_csrrc,  /* csrrc */
    exec_csrrwi, /* csrrwi */
    exec_csrrsi, /* csrrsi */
    exec_csrrci, /* csrrci */

    exec_mul,    /* mul */
    exec_mulh,   /* mulh */
    exec_mulhsu, /* mulhsu */
    exec_mulhu,  /* mulhu */
    exec_div,    /* div */
    exec_divu,   /* divu */
    exec_rem,    /* rem */
    exec_remu,   /* remu */

    exec_lwu,   /* lwu */
    exec_ld,    /* ld */
    exec_sd,    /* sd */
    exec_addiw, /* addiw */
    exec_slliw, /* slliw */
    exec_srliw, /* srliw */
    exec_sraiw, /* sraiw */
    exec_addw,  /* addw */
    exec_subw,  /* subw */
    exec_sllw,  /* sllw */
    exec_srlw,  /* srlw */
    exec_sraw,  /* sraw */

    exec_mulw,  /* mulw */
    exec_divw,  /* divw */
    exec_divuw, /* divuw */
    exec_remw,  /* remw */
    exec_remuw, /* remuw */

    exec_flw,       /* flw */
    exec_fsw,       /* fsw */
    exec_fmadd_s,   /* fmadd_s */
    exec_fmsub_s,   /* fmsub_s */
    exec_fnmadd_s,  /* fnmadd_s */
    exec_fnmsub_s,  /* fnmsub_s */
    exec_fadd_s,    /* fadd_s */
    exec_fsub_s,    /* fsub_s */
    exec_fmul_s,    /* fmul_s */
    exec_fdiv_s,    /* fdiv_s */
    exec_fsqrt_s,   /* fsqrt_s */
    exec_fsgnj_s,   /* fsgnj_s */
    exec_fsgnjn_s,  /* fsgnjn_s */
    exec_fsgnjx_s,  /* fsgnjx_s */
    exec_fmin_s,    /* fmin_s */
    exec_fmax_s,    /* fmax_s */
    exec_fcvt_w_s,  /* fcvt_w_s */
    exec_fcvt_wu_s, /* fcvt_wu_s */
    exec_fmv_x_w,   /* fmv_x_w */
    exec_feq_s,     /* feq_s */
    exec_flt_s,     /* flt_s */
    exec_fle_s,     /* fle_s */
    exec_fclass_s,  /* fclass_s */
    exec_fcvt_s_w,  /* fcvt_s_w */
    exec_fcvt_s_wu, /* fcvt_s_wu */
    exec_fmv_w_x,   /* fmv_w_x */

    exec_fcvt_l_s,  /* fcvt_l_s */
    exec_fcvt_lu_s, /* fcvt_lu_s */
    exec_fcvt_s_l,  /* fcvt_s_l */
    exec_fcvt_s_lu, /* fcvt_s_lu */

    exec_fld,       /* fld */
    exec_fsd,       /* fsd */
    exec_fmadd_d,   /* fmadd_d */
    exec_fmsub_d,   /* fmsub_d */
    exec_fnmsub_d,  /* fnmsub_d */
    exec_fnmadd_d,  /* fnmadd_d */
    exec_fadd_d,    /* fadd_d */
    exec_fsub_d,    /* fsub_d */
    exec_fmul_d,    /* fmul_d */
    exec_fdiv_d,    /* fdiv_d */
    exec_fsqrt_d,   /* fsqrt_d */
    exec_fsgnj_d,   /* fsgnj_d */
    exec_fsgnjn_d,  /* fsgnjn_d */
    exec_fsgnjx_d,  /* fsgnjx_d */
    exec_fmin_d,    /* fmin_d */
    exec_fmax_d,    /* fmax_d */
    exec_fcvt_s_d,  /* fcvt_s_d */
    exec_fcvt_d_s,  /* fcvt_d_s */
    exec_feq_d,     /* feq_d */
    exec_flt_d,     /* flt_d */
    exec_fle_d,     /* fle_d */
    exec_fclass_d,  /* fclass_d */
    exec_fcvt_w_d,  /* fcvt_w_d */
    exec_fcvt_wu_d, /* fcvt_wu_d */
    exec_fcvt_d_w,  /* fcvt_d_w */
    exec_fcvt_d_wu, /* fcvt_d_wu */

    exec_fcvt_l_d,  /* fcvt_l_d */
    exec_fcvt_lu_d, /* fcvt_lu_d */
    exec_fmv_x_d,   /* fmv_x_d */
    exec_fcvt_d_l,  /* fcvt_d_l */
    exec_fcvt_d_lu, /* fcvt_d_lu */
    exec_fmv_d_x,   /* fmv_d_x */

    exec_czero_eqz, /* czero_eqz */
    exec_czero_neq, /* czero_neq */

    exec_amoswap_w, /* amoswap_w */
    exec_amoadd_w,  /* amoadd_w */
    exec_amoxor_w,  /* amoxor_w */
    exec_amoand_w,  /* amoand_w */
    exec_amoor_w,   /* amoor_w */
    exec_amomin_w,  /* amomin_w */
    exec_amomax_w,  /* amomax_w */
    exec_amominu_w, /* amominu_w */
    exec_amomaxu_w, /* amomaxu_w */
    exec_amoswap_d, /* amoswap_d */
    exec_amoadd_d,  /* amoadd_d */
    exec_amoxor_d,  /* amoxor_d */
    exec_amoand_d,  /* amoand_d */
    exec_amoor_d,   /* amoor_d */
    exec_amomin_d,  /* amomin_d */
    exec_amomax_d,  /* amomax_d */
    exec_amominu_d, /* amominu_d */
    exec_amomaxu_d, /* amomaxu_d */

    exec_fsa_pri_raise_n, /* fsa_pri_raise_n */
    exec_fsa_pri_lower_n, /* fsa_pri_lower_n */
    exec_fsa_pri_reset,   /* fsa_pri_reset */
    exec_fsa_bar,         /* fsa_bar */

    nullptr, /* gfx_rop */
    nullptr, /* gfx_tex */
    nullptr, /* fsa_swap */
};

#endif /* NUM_THREADS == 4 */
