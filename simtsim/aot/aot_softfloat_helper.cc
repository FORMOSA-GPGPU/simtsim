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
