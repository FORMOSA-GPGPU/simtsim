#pragma once
#include <cstdint>
#include <span>

#include "../core/riscv_defs.h"

struct LoadedFpHelper {
  InstrType type;
  const char *name;
  unsigned operands;
  uint64_t (*execute)(uint32_t *fcsr, uint32_t rm, uint64_t a, uint64_t b,
                      uint64_t c);
};
std::span<const LoadedFpHelper> loaded_fp_helpers();

extern "C" {
/* Single precision */
float __riscv_fadd_s_rtz(float a, float b);
float __riscv_fadd_s_rdn(float a, float b);
float __riscv_fadd_s_rup(float a, float b);
float __riscv_fadd_s_rmm(float a, float b);

float __riscv_fsub_s_rtz(float a, float b);
float __riscv_fsub_s_rdn(float a, float b);
float __riscv_fsub_s_rup(float a, float b);
float __riscv_fsub_s_rmm(float a, float b);

float __riscv_fmul_s_rtz(float a, float b);
float __riscv_fmul_s_rdn(float a, float b);
float __riscv_fmul_s_rup(float a, float b);
float __riscv_fmul_s_rmm(float a, float b);

float __riscv_fdiv_s_rtz(float a, float b);
float __riscv_fdiv_s_rdn(float a, float b);
float __riscv_fdiv_s_rup(float a, float b);
float __riscv_fdiv_s_rmm(float a, float b);

float __riscv_fsqrt_s_rtz(float a);
float __riscv_fsqrt_s_rdn(float a);
float __riscv_fsqrt_s_rup(float a);
float __riscv_fsqrt_s_rmm(float a);

float __riscv_fmadd_s_rtz(float a, float b, float c);
float __riscv_fmadd_s_rdn(float a, float b, float c);
float __riscv_fmadd_s_rup(float a, float b, float c);
float __riscv_fmadd_s_rmm(float a, float b, float c);

float __riscv_fmsub_s_rtz(float a, float b, float c);
float __riscv_fmsub_s_rdn(float a, float b, float c);
float __riscv_fmsub_s_rup(float a, float b, float c);
float __riscv_fmsub_s_rmm(float a, float b, float c);

float __riscv_fnmadd_s_rtz(float a, float b, float c);
float __riscv_fnmadd_s_rdn(float a, float b, float c);
float __riscv_fnmadd_s_rup(float a, float b, float c);
float __riscv_fnmadd_s_rmm(float a, float b, float c);

float __riscv_fnmsub_s_rtz(float a, float b, float c);
float __riscv_fnmsub_s_rdn(float a, float b, float c);
float __riscv_fnmsub_s_rup(float a, float b, float c);
float __riscv_fnmsub_s_rmm(float a, float b, float c);

/* Double precision */
double __riscv_fadd_d_rtz(double a, double b);
double __riscv_fadd_d_rdn(double a, double b);
double __riscv_fadd_d_rup(double a, double b);
double __riscv_fadd_d_rmm(double a, double b);

double __riscv_fsub_d_rtz(double a, double b);
double __riscv_fsub_d_rdn(double a, double b);
double __riscv_fsub_d_rup(double a, double b);
double __riscv_fsub_d_rmm(double a, double b);

double __riscv_fmul_d_rtz(double a, double b);
double __riscv_fmul_d_rdn(double a, double b);
double __riscv_fmul_d_rup(double a, double b);
double __riscv_fmul_d_rmm(double a, double b);

double __riscv_fdiv_d_rtz(double a, double b);
double __riscv_fdiv_d_rdn(double a, double b);
double __riscv_fdiv_d_rup(double a, double b);
double __riscv_fdiv_d_rmm(double a, double b);

double __riscv_fsqrt_d_rtz(double a);
double __riscv_fsqrt_d_rdn(double a);
double __riscv_fsqrt_d_rup(double a);
double __riscv_fsqrt_d_rmm(double a);

double __riscv_fmadd_d_rtz(double a, double b, double c);
double __riscv_fmadd_d_rdn(double a, double b, double c);
double __riscv_fmadd_d_rup(double a, double b, double c);
double __riscv_fmadd_d_rmm(double a, double b, double c);

double __riscv_fmsub_d_rtz(double a, double b, double c);
double __riscv_fmsub_d_rdn(double a, double b, double c);
double __riscv_fmsub_d_rup(double a, double b, double c);
double __riscv_fmsub_d_rmm(double a, double b, double c);

double __riscv_fnmadd_d_rtz(double a, double b, double c);
double __riscv_fnmadd_d_rdn(double a, double b, double c);
double __riscv_fnmadd_d_rup(double a, double b, double c);
double __riscv_fnmadd_d_rmm(double a, double b, double c);

double __riscv_fnmsub_d_rtz(double a, double b, double c);
double __riscv_fnmsub_d_rdn(double a, double b, double c);
double __riscv_fnmsub_d_rup(double a, double b, double c);
double __riscv_fnmsub_d_rmm(double a, double b, double c);

/* Conversions */
int32_t __riscv_fcvt_w_s_rne(float a);
int32_t __riscv_fcvt_w_s_rtz(float a);
int32_t __riscv_fcvt_w_s_rdn(float a);
int32_t __riscv_fcvt_w_s_rup(float a);
int32_t __riscv_fcvt_w_s_rmm(float a);

uint32_t __riscv_fcvt_wu_s_rne(float a);
uint32_t __riscv_fcvt_wu_s_rtz(float a);
uint32_t __riscv_fcvt_wu_s_rdn(float a);
uint32_t __riscv_fcvt_wu_s_rup(float a);
uint32_t __riscv_fcvt_wu_s_rmm(float a);

int64_t __riscv_fcvt_l_s_rne(float a);
int64_t __riscv_fcvt_l_s_rtz(float a);
int64_t __riscv_fcvt_l_s_rdn(float a);
int64_t __riscv_fcvt_l_s_rup(float a);
int64_t __riscv_fcvt_l_s_rmm(float a);

uint64_t __riscv_fcvt_lu_s_rne(float a);
uint64_t __riscv_fcvt_lu_s_rtz(float a);
uint64_t __riscv_fcvt_lu_s_rdn(float a);
uint64_t __riscv_fcvt_lu_s_rup(float a);
uint64_t __riscv_fcvt_lu_s_rmm(float a);

float __riscv_fcvt_s_w_rne(int32_t a);
float __riscv_fcvt_s_w_rtz(int32_t a);
float __riscv_fcvt_s_w_rdn(int32_t a);
float __riscv_fcvt_s_w_rup(int32_t a);
float __riscv_fcvt_s_w_rmm(int32_t a);

float __riscv_fcvt_s_wu_rne(uint32_t a);
float __riscv_fcvt_s_wu_rtz(uint32_t a);
float __riscv_fcvt_s_wu_rdn(uint32_t a);
float __riscv_fcvt_s_wu_rup(uint32_t a);
float __riscv_fcvt_s_wu_rmm(uint32_t a);

float __riscv_fcvt_s_l_rne(int64_t a);
float __riscv_fcvt_s_l_rtz(int64_t a);
float __riscv_fcvt_s_l_rdn(int64_t a);
float __riscv_fcvt_s_l_rup(int64_t a);
float __riscv_fcvt_s_l_rmm(int64_t a);

float __riscv_fcvt_s_lu_rne(uint64_t a);
float __riscv_fcvt_s_lu_rtz(uint64_t a);
float __riscv_fcvt_s_lu_rdn(uint64_t a);
float __riscv_fcvt_s_lu_rup(uint64_t a);
float __riscv_fcvt_s_lu_rmm(uint64_t a);

int32_t __riscv_fcvt_w_d_rne(double a);
int32_t __riscv_fcvt_w_d_rtz(double a);
int32_t __riscv_fcvt_w_d_rdn(double a);
int32_t __riscv_fcvt_w_d_rup(double a);
int32_t __riscv_fcvt_w_d_rmm(double a);

uint32_t __riscv_fcvt_wu_d_rne(double a);
uint32_t __riscv_fcvt_wu_d_rtz(double a);
uint32_t __riscv_fcvt_wu_d_rdn(double a);
uint32_t __riscv_fcvt_wu_d_rup(double a);
uint32_t __riscv_fcvt_wu_d_rmm(double a);

int64_t __riscv_fcvt_l_d_rne(double a);
int64_t __riscv_fcvt_l_d_rtz(double a);
int64_t __riscv_fcvt_l_d_rdn(double a);
int64_t __riscv_fcvt_l_d_rup(double a);
int64_t __riscv_fcvt_l_d_rmm(double a);

uint64_t __riscv_fcvt_lu_d_rne(double a);
uint64_t __riscv_fcvt_lu_d_rtz(double a);
uint64_t __riscv_fcvt_lu_d_rdn(double a);
uint64_t __riscv_fcvt_lu_d_rup(double a);
uint64_t __riscv_fcvt_lu_d_rmm(double a);

float __riscv_fcvt_s_d_rne(double a);
float __riscv_fcvt_s_d_rtz(double a);
float __riscv_fcvt_s_d_rdn(double a);
float __riscv_fcvt_s_d_rup(double a);
float __riscv_fcvt_s_d_rmm(double a);

double __riscv_fcvt_d_l_rne(int64_t a);
double __riscv_fcvt_d_l_rtz(int64_t a);
double __riscv_fcvt_d_l_rdn(int64_t a);
double __riscv_fcvt_d_l_rup(int64_t a);
double __riscv_fcvt_d_l_rmm(int64_t a);

double __riscv_fcvt_d_lu_rne(uint64_t a);
double __riscv_fcvt_d_lu_rtz(uint64_t a);
double __riscv_fcvt_d_lu_rdn(uint64_t a);
double __riscv_fcvt_d_lu_rup(uint64_t a);
double __riscv_fcvt_d_lu_rmm(uint64_t a);
}
