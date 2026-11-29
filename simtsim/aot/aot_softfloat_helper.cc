#include "aot_softfloat_helper.h"  // IWYU pragma: keep

#include <bit>
#include <cstdint>

extern "C" {
#include "softfloat.h"
}

#define AOT_HELPER [[gnu::used, gnu::retain, gnu::visibility("default")]]

#define F32(x) (float32_t{.v = std::bit_cast<uint32_t>(x)})
#define F64(x) (float64_t{.v = std::bit_cast<uint64_t>(x)})
#define TO_F(x) std::bit_cast<float>(x.v)
#define TO_D(x) std::bit_cast<double>(x.v)

#define RM_RNE softfloat_round_near_even
#define RM_RTZ softfloat_round_minMag
#define RM_RDN softfloat_round_min
#define RM_RUP softfloat_round_max
#define RM_RMM softfloat_round_near_maxMag

/* Negation helper */
static inline float neg_f(float x) {
  return std::bit_cast<float>(std::bit_cast<uint32_t>(x) ^ 0x80000000);
}
static inline double neg_d(double x) {
  return std::bit_cast<double>(std::bit_cast<uint64_t>(x) ^ 0x8000000000000000);
}

/* Unary S */
#define DEFINE_UNARY_S(name, sf_func, rm_suffix, rm_val)               \
  extern "C" AOT_HELPER float __riscv_##name##_s##rm_suffix(float a) { \
    uint_fast8_t original_rm = softfloat_roundingMode;                 \
    softfloat_roundingMode = rm_val;                                   \
    float32_t res = sf_func(F32(a));                                   \
    softfloat_roundingMode = original_rm;                              \
    return TO_F(res);                                                  \
  }

/* Binary S */
#define DEFINE_BINARY_S(name, sf_func, rm_suffix, rm_val)              \
  extern "C" AOT_HELPER float __riscv_##name##_s##rm_suffix(float a,   \
                                                            float b) { \
    uint_fast8_t original_rm = softfloat_roundingMode;                 \
    softfloat_roundingMode = rm_val;                                   \
    float32_t res = sf_func(F32(a), F32(b));                           \
    softfloat_roundingMode = original_rm;                              \
    return TO_F(res);                                                  \
  }

/* FMA S */
#define DEFINE_FMA_S(name, a_mod, b_mod, c_mod, rm_suffix, rm_val)            \
  extern "C" AOT_HELPER float __riscv_##name##_s##rm_suffix(float a, float b, \
                                                            float c) {        \
    uint_fast8_t original_rm = softfloat_roundingMode;                        \
    softfloat_roundingMode = rm_val;                                          \
    float32_t res = f32_mulAdd(F32(a_mod), F32(b_mod), F32(c_mod));           \
    softfloat_roundingMode = original_rm;                                     \
    return TO_F(res);                                                         \
  }

#define DEFINE_ALL_RM_UNARY_S(name, sf_func)  \
  DEFINE_UNARY_S(name, sf_func, _rtz, RM_RTZ) \
  DEFINE_UNARY_S(name, sf_func, _rdn, RM_RDN) \
  DEFINE_UNARY_S(name, sf_func, _rup, RM_RUP) \
  DEFINE_UNARY_S(name, sf_func, _rmm, RM_RMM)

#define DEFINE_ALL_RM_BINARY_S(name, sf_func)  \
  DEFINE_BINARY_S(name, sf_func, _rtz, RM_RTZ) \
  DEFINE_BINARY_S(name, sf_func, _rdn, RM_RDN) \
  DEFINE_BINARY_S(name, sf_func, _rup, RM_RUP) \
  DEFINE_BINARY_S(name, sf_func, _rmm, RM_RMM)

#define DEFINE_ALL_RM_FMA_S(name, a_mod, b_mod, c_mod)  \
  DEFINE_FMA_S(name, a_mod, b_mod, c_mod, _rtz, RM_RTZ) \
  DEFINE_FMA_S(name, a_mod, b_mod, c_mod, _rdn, RM_RDN) \
  DEFINE_FMA_S(name, a_mod, b_mod, c_mod, _rup, RM_RUP) \
  DEFINE_FMA_S(name, a_mod, b_mod, c_mod, _rmm, RM_RMM)

/* Double Precision */
#define DEFINE_UNARY_D(name, sf_func, rm_suffix, rm_val)                 \
  extern "C" AOT_HELPER double __riscv_##name##_d##rm_suffix(double a) { \
    uint_fast8_t original_rm = softfloat_roundingMode;                   \
    softfloat_roundingMode = rm_val;                                     \
    float64_t res = sf_func(F64(a));                                     \
    softfloat_roundingMode = original_rm;                                \
    return TO_D(res);                                                    \
  }

#define DEFINE_BINARY_D(name, sf_func, rm_suffix, rm_val)                \
  extern "C" AOT_HELPER double __riscv_##name##_d##rm_suffix(double a,   \
                                                             double b) { \
    uint_fast8_t original_rm = softfloat_roundingMode;                   \
    softfloat_roundingMode = rm_val;                                     \
    float64_t res = sf_func(F64(a), F64(b));                             \
    softfloat_roundingMode = original_rm;                                \
    return TO_D(res);                                                    \
  }

#define DEFINE_FMA_D(name, a_mod, b_mod, c_mod, rm_suffix, rm_val)  \
  extern "C" AOT_HELPER double __riscv_##name##_d##rm_suffix(       \
      double a, double b, double c) {                               \
    uint_fast8_t original_rm = softfloat_roundingMode;              \
    softfloat_roundingMode = rm_val;                                \
    float64_t res = f64_mulAdd(F64(a_mod), F64(b_mod), F64(c_mod)); \
    softfloat_roundingMode = original_rm;                           \
    return TO_D(res);                                               \
  }

#define DEFINE_ALL_RM_UNARY_D(name, sf_func)  \
  DEFINE_UNARY_D(name, sf_func, _rtz, RM_RTZ) \
  DEFINE_UNARY_D(name, sf_func, _rdn, RM_RDN) \
  DEFINE_UNARY_D(name, sf_func, _rup, RM_RUP) \
  DEFINE_UNARY_D(name, sf_func, _rmm, RM_RMM)

#define DEFINE_ALL_RM_BINARY_D(name, sf_func)  \
  DEFINE_BINARY_D(name, sf_func, _rtz, RM_RTZ) \
  DEFINE_BINARY_D(name, sf_func, _rdn, RM_RDN) \
  DEFINE_BINARY_D(name, sf_func, _rup, RM_RUP) \
  DEFINE_BINARY_D(name, sf_func, _rmm, RM_RMM)

#define DEFINE_ALL_RM_FMA_D(name, a_mod, b_mod, c_mod)  \
  DEFINE_FMA_D(name, a_mod, b_mod, c_mod, _rtz, RM_RTZ) \
  DEFINE_FMA_D(name, a_mod, b_mod, c_mod, _rdn, RM_RDN) \
  DEFINE_FMA_D(name, a_mod, b_mod, c_mod, _rup, RM_RUP) \
  DEFINE_FMA_D(name, a_mod, b_mod, c_mod, _rmm, RM_RMM)

/* Conversions */
#define DEFINE_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type,  \
                           rm_suffix, rm_val)                            \
  extern "C" AOT_HELPER dst_type __riscv_##name##rm_suffix(src_type a) { \
    return sf_func(src_cast(a), rm_val, true);                           \
  }

#define DEFINE_ALL_RM_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type) \
  DEFINE_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type, _rne,        \
                     RM_RNE)                                                   \
  DEFINE_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type, _rtz,        \
                     RM_RTZ)                                                   \
  DEFINE_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type, _rdn,        \
                     RM_RDN)                                                   \
  DEFINE_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type, _rup,        \
                     RM_RUP)                                                   \
  DEFINE_FCVT_F_TO_I(name, sf_func, src_type, src_cast, dst_type, _rmm, RM_RMM)

#define DEFINE_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to,    \
                           rm_suffix, rm_val)                            \
  extern "C" AOT_HELPER dst_type __riscv_##name##rm_suffix(src_type a) { \
    uint_fast8_t original_rm = softfloat_roundingMode;                   \
    softfloat_roundingMode = rm_val;                                     \
    auto res = sf_func(a);                                               \
    softfloat_roundingMode = original_rm;                                \
    return dst_to(res);                                                  \
  }

#define DEFINE_ALL_RM_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to)  \
  DEFINE_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to, _rne, RM_RNE) \
  DEFINE_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to, _rtz, RM_RTZ) \
  DEFINE_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to, _rdn, RM_RDN) \
  DEFINE_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to, _rup, RM_RUP) \
  DEFINE_FCVT_I_TO_F(name, sf_func, src_type, dst_type, dst_to, _rmm, RM_RMM)

/* Implementations */

DEFINE_ALL_RM_BINARY_S(fadd, f32_add)
DEFINE_ALL_RM_BINARY_S(fsub, f32_sub)
DEFINE_ALL_RM_BINARY_S(fmul, f32_mul)
DEFINE_ALL_RM_BINARY_S(fdiv, f32_div)
DEFINE_ALL_RM_UNARY_S(fsqrt, f32_sqrt)

DEFINE_ALL_RM_FMA_S(fmadd, a, b, c)
DEFINE_ALL_RM_FMA_S(fmsub, a, b, neg_f(c))
DEFINE_ALL_RM_FMA_S(fnmadd, neg_f(a), b, neg_f(c))
DEFINE_ALL_RM_FMA_S(fnmsub, neg_f(a), b, c)

DEFINE_ALL_RM_BINARY_D(fadd, f64_add)
DEFINE_ALL_RM_BINARY_D(fsub, f64_sub)
DEFINE_ALL_RM_BINARY_D(fmul, f64_mul)
DEFINE_ALL_RM_BINARY_D(fdiv, f64_div)
DEFINE_ALL_RM_UNARY_D(fsqrt, f64_sqrt)

DEFINE_ALL_RM_FMA_D(fmadd, a, b, c)
DEFINE_ALL_RM_FMA_D(fmsub, a, b, neg_d(c))
DEFINE_ALL_RM_FMA_D(fnmadd, neg_d(a), b, neg_d(c))
DEFINE_ALL_RM_FMA_D(fnmsub, neg_d(a), b, c)

DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_w_s, f32_to_i32, float, F32, int32_t)
DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_wu_s, f32_to_ui32, float, F32, uint32_t)
DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_l_s, f32_to_i64, float, F32, int64_t)
DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_lu_s, f32_to_ui64, float, F32, uint64_t)

DEFINE_ALL_RM_FCVT_I_TO_F(fcvt_s_w, i32_to_f32, int32_t, float, TO_F)
DEFINE_ALL_RM_FCVT_I_TO_F(fcvt_s_wu, ui32_to_f32, uint32_t, float, TO_F)
DEFINE_ALL_RM_FCVT_I_TO_F(fcvt_s_l, i64_to_f32, int64_t, float, TO_F)
DEFINE_ALL_RM_FCVT_I_TO_F(fcvt_s_lu, ui64_to_f32, uint64_t, float, TO_F)

DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_w_d, f64_to_i32, double, F64, int32_t)
DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_wu_d, f64_to_ui32, double, F64, uint32_t)
DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_l_d, f64_to_i64, double, F64, int64_t)
DEFINE_ALL_RM_FCVT_F_TO_I(fcvt_lu_d, f64_to_ui64, double, F64, uint64_t)

DEFINE_ALL_RM_FCVT_I_TO_F(fcvt_d_l, i64_to_f64, int64_t, double, TO_D)
DEFINE_ALL_RM_FCVT_I_TO_F(fcvt_d_lu, ui64_to_f64, uint64_t, double, TO_D)

/* Double to Float */
#define DEFINE_FCVT_S_D(rm_suffix, rm_val)                            \
  extern "C" AOT_HELPER float __riscv_fcvt_s_d##rm_suffix(double a) { \
    uint_fast8_t original_rm = softfloat_roundingMode;                \
    softfloat_roundingMode = rm_val;                                  \
    float32_t res = f64_to_f32(F64(a));                               \
    softfloat_roundingMode = original_rm;                             \
    return TO_F(res);                                                 \
  }
DEFINE_FCVT_S_D(_rne, RM_RNE)
DEFINE_FCVT_S_D(_rtz, RM_RTZ)
DEFINE_FCVT_S_D(_rdn, RM_RDN)
DEFINE_FCVT_S_D(_rup, RM_RUP)
DEFINE_FCVT_S_D(_rmm, RM_RMM)

namespace {
struct FpInputs {
  uint64_t a, b, c;
};
float32_t single_bits(uint64_t bits) { return {static_cast<uint32_t>(bits)}; }
float64_t double_bits(uint64_t bits) { return {bits}; }
uint64_t register_bits(float32_t value) {
  return static_cast<int32_t>(value.v);
}
uint64_t register_bits(float64_t value) { return value.v; }
uint64_t register_bits(uint64_t value) { return value; }

template <typename Int, typename Fn, typename Float>
Int rounded_integer(Fn convert, Float input) {
  return static_cast<Int>(convert(input, softfloat_roundingMode, true));
}

template <auto operation>
uint64_t execute_loaded_fp(uint32_t *fcsr, uint32_t rm, uint64_t a, uint64_t b,
                           uint64_t c) {
  // The linked RISC-V SoftFloat specialization uses thread-local state.
  const auto previous_rm = softfloat_roundingMode;
  const auto previous_flags = softfloat_exceptionFlags;
  softfloat_roundingMode = rm;
  softfloat_exceptionFlags = 0;
  const uint64_t result = register_bits(operation(FpInputs{a, b, c}));
  *fcsr |= softfloat_exceptionFlags;
  softfloat_exceptionFlags = previous_flags;
  softfloat_roundingMode = previous_rm;
  return result;
}
}  // namespace

// Each entry is a distinct native callee. Translation resolves its name once.
std::span<const LoadedFpHelper> loaded_fp_helpers() {
#define FP(op, arity, expr)                                    \
  {                                                            \
    op, "aot_" #op, arity, execute_loaded_fp<[](FpInputs in) { \
      return expr;                                             \
    }>                                                         \
  }
  constexpr uint64_t sign_s = UINT32_C(1) << 31;
  constexpr uint64_t sign_d = UINT64_C(1) << 63;
  static constexpr LoadedFpHelper helpers[] = {
      FP(FADD_S, 2, f32_add(single_bits(in.a), single_bits(in.b))),
      FP(FSUB_S, 2, f32_sub(single_bits(in.a), single_bits(in.b))),
      FP(FMUL_S, 2, f32_mul(single_bits(in.a), single_bits(in.b))),
      FP(FDIV_S, 2, f32_div(single_bits(in.a), single_bits(in.b))),
      FP(FSQRT_S, 1, f32_sqrt(single_bits(in.a))),
      FP(FADD_D, 2, f64_add(double_bits(in.a), double_bits(in.b))),
      FP(FSUB_D, 2, f64_sub(double_bits(in.a), double_bits(in.b))),
      FP(FMUL_D, 2, f64_mul(double_bits(in.a), double_bits(in.b))),
      FP(FDIV_D, 2, f64_div(double_bits(in.a), double_bits(in.b))),
      FP(FSQRT_D, 1, f64_sqrt(double_bits(in.a))),
      FP(FMADD_S, 3,
         f32_mulAdd(single_bits(in.a), single_bits(in.b), single_bits(in.c))),
      FP(FMSUB_S, 3,
         f32_mulAdd(single_bits(in.a), single_bits(in.b),
                    single_bits(in.c ^ sign_s))),
      FP(FNMSUB_S, 3,
         f32_mulAdd(single_bits(in.a ^ sign_s), single_bits(in.b),
                    single_bits(in.c))),
      FP(FNMADD_S, 3,
         f32_mulAdd(single_bits(in.a ^ sign_s), single_bits(in.b),
                    single_bits(in.c ^ sign_s))),
      FP(FCVT_W_S, 1, rounded_integer<int32_t>(f32_to_i32, single_bits(in.a))),
      FP(FCVT_WU_S, 1,
         rounded_integer<int32_t>(f32_to_ui32, single_bits(in.a))),
      FP(FCVT_L_S, 1, rounded_integer<int64_t>(f32_to_i64, single_bits(in.a))),
      FP(FCVT_LU_S, 1,
         rounded_integer<uint64_t>(f32_to_ui64, single_bits(in.a))),
      FP(FCVT_S_W, 1, i32_to_f32(static_cast<int32_t>(in.a))),
      FP(FCVT_S_WU, 1, ui32_to_f32(static_cast<uint32_t>(in.a))),
      FP(FCVT_S_L, 1, i64_to_f32(static_cast<int64_t>(in.a))),
      FP(FCVT_S_LU, 1, ui64_to_f32(in.a)),
      FP(FMADD_D, 3,
         f64_mulAdd(double_bits(in.a), double_bits(in.b), double_bits(in.c))),
      FP(FMSUB_D, 3,
         f64_mulAdd(double_bits(in.a), double_bits(in.b),
                    double_bits(in.c ^ sign_d))),
      FP(FNMSUB_D, 3,
         f64_mulAdd(double_bits(in.a ^ sign_d), double_bits(in.b),
                    double_bits(in.c))),
      FP(FNMADD_D, 3,
         f64_mulAdd(double_bits(in.a ^ sign_d), double_bits(in.b),
                    double_bits(in.c ^ sign_d))),
      FP(FCVT_W_D, 1, rounded_integer<int32_t>(f64_to_i32, double_bits(in.a))),
      FP(FCVT_WU_D, 1,
         rounded_integer<int32_t>(f64_to_ui32, double_bits(in.a))),
      FP(FCVT_L_D, 1, rounded_integer<int64_t>(f64_to_i64, double_bits(in.a))),
      FP(FCVT_LU_D, 1,
         rounded_integer<uint64_t>(f64_to_ui64, double_bits(in.a))),
      FP(FCVT_D_W, 1, i32_to_f64(static_cast<int32_t>(in.a))),
      FP(FCVT_D_WU, 1, ui32_to_f64(static_cast<uint32_t>(in.a))),
      FP(FCVT_D_L, 1, i64_to_f64(static_cast<int64_t>(in.a))),
      FP(FCVT_D_LU, 1, ui64_to_f64(in.a)),
      FP(FCVT_S_D, 1, f64_to_f32(double_bits(in.a))),
      FP(FCVT_D_S, 1, f32_to_f64(single_bits(in.a))),
  };
#undef FP
  return helpers;
}
