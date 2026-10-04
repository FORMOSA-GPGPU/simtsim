#include <cstdio>
#include <functional>
#include <map>
#include <string>

#include "cuda/riscv_aot_cuda.h"
#include "instr.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Value.h"

/*
  Dump the PTX for a single AOT CUDA instruction.
  Usage: aot_cuda_dump <instr_name>
  Example: aot_cuda_dump addi
*/
namespace {

using BuildFn = std::function<void(cuda::AOTCUDABuilder &, llvm::Function *,
                                   const RVInstr &)>;

struct Builder {
  BuildFn build;
  RVInstr instr;
};

static RVInstr make_itype(int rd, int rs1, int64_t imm) {
  RVInstr instr;
  instr.set_rd(rd);
  instr.set_rs1(rs1);
  instr.set_simm(imm);
  return instr;
}

static RVInstr make_rtype(int rd, int rs1, int rs2) {
  RVInstr instr;
  instr.set_rd(rd);
  instr.set_rs1(rs1);
  instr.set_rs2(rs2);
  return instr;
}

static RVInstr make_ftype(int rd, int rs1, int rs2, uint8_t rm) {
  RVInstr instr;
  instr.set_rd(rd);
  instr.set_rs1(rs1);
  instr.set_rs2(rs2);
  instr.set_rm(rm);
  return instr;
}

static RVInstr make_f4type(int rd, int rs1, int rs2, int rs3, uint8_t rm) {
  RVInstr instr;
  instr.set_rd(rd);
  instr.set_rs1(rs1);
  instr.set_rs2(rs2);
  instr.set_rs3(rs3);
  instr.set_rm(rm);
  return instr;
}

static RVInstr make_csrtype(int rd, int rs1, CSRField csr) {
  RVInstr instr;
  instr.set_rd(rd);
  instr.set_rs1(rs1);
  instr.set_csr(csr);
  return instr;
}

static RVInstr make_utype(int rd, int64_t imm) {
  RVInstr instr;
  instr.set_rd(rd);
  instr.set_simm(imm);
  return instr;
}

enum {
  RNE = 0,
  RTZ = 1,
  RDN = 2,
  RUP = 3,
  RMM = 4,
};

static const std::map<std::string, Builder> kBuilders = {
    {"addi",
     {[](auto &b, auto *f, auto &i) {
        b.build_addi(f, i);
      },
      make_itype(1, 1, 5)}},
    {"slti",
     {[](auto &b, auto *f, auto &i) {
        b.build_slti(f, i);
      },
      make_itype(1, 1, 5)}},
    {"sltiu",
     {[](auto &b, auto *f, auto &i) {
        b.build_sltiu(f, i);
      },
      make_itype(1, 1, 5)}},
    {"xori",
     {[](auto &b, auto *f, auto &i) {
        b.build_xori(f, i);
      },
      make_itype(1, 1, 5)}},
    {"ori",
     {[](auto &b, auto *f, auto &i) {
        b.build_ori(f, i);
      },
      make_itype(1, 1, 5)}},
    {"andi",
     {[](auto &b, auto *f, auto &i) {
        b.build_andi(f, i);
      },
      make_itype(1, 1, 5)}},
    {"slli",
     {[](auto &b, auto *f, auto &i) {
        b.build_slli(f, i);
      },
      make_itype(1, 1, 5)}},
    {"srli",
     {[](auto &b, auto *f, auto &i) {
        b.build_srli(f, i);
      },
      make_itype(1, 1, 5)}},
    {"srai",
     {[](auto &b, auto *f, auto &i) {
        b.build_srai(f, i);
      },
      make_itype(1, 1, 5)}},
    {"add",
     {[](auto &b, auto *f, auto &i) {
        b.build_add(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"sub",
     {[](auto &b, auto *f, auto &i) {
        b.build_sub(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"sll",
     {[](auto &b, auto *f, auto &i) {
        b.build_sll(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"slt",
     {[](auto &b, auto *f, auto &i) {
        b.build_slt(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"sltu",
     {[](auto &b, auto *f, auto &i) {
        b.build_sltu(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"xor",
     {[](auto &b, auto *f, auto &i) {
        b.build_xor(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"srl",
     {[](auto &b, auto *f, auto &i) {
        b.build_srl(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"sra",
     {[](auto &b, auto *f, auto &i) {
        b.build_sra(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"or",
     {[](auto &b, auto *f, auto &i) {
        b.build_or(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"and",
     {[](auto &b, auto *f, auto &i) {
        b.build_and(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"mul",
     {[](auto &b, auto *f, auto &i) {
        b.build_mul(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"mulh",
     {[](auto &b, auto *f, auto &i) {
        b.build_mulh(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"mulhsu",
     {[](auto &b, auto *f, auto &i) {
        b.build_mulhsu(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"mulhu",
     {[](auto &b, auto *f, auto &i) {
        b.build_mulhu(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"div",
     {[](auto &b, auto *f, auto &i) {
        b.build_div(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"divu",
     {[](auto &b, auto *f, auto &i) {
        b.build_divu(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"rem",
     {[](auto &b, auto *f, auto &i) {
        b.build_rem(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"remu",
     {[](auto &b, auto *f, auto &i) {
        b.build_remu(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"addiw",
     {[](auto &b, auto *f, auto &i) {
        b.build_addiw(f, i);
      },
      make_itype(1, 1, 5)}},
    {"slliw",
     {[](auto &b, auto *f, auto &i) {
        b.build_slliw(f, i);
      },
      make_itype(1, 1, 5)}},
    {"srliw",
     {[](auto &b, auto *f, auto &i) {
        b.build_srliw(f, i);
      },
      make_itype(1, 1, 5)}},
    {"sraiw",
     {[](auto &b, auto *f, auto &i) {
        b.build_sraiw(f, i);
      },
      make_itype(1, 1, 5)}},
    {"addw",
     {[](auto &b, auto *f, auto &i) {
        b.build_addw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"subw",
     {[](auto &b, auto *f, auto &i) {
        b.build_subw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"sllw",
     {[](auto &b, auto *f, auto &i) {
        b.build_sllw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"srlw",
     {[](auto &b, auto *f, auto &i) {
        b.build_srlw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"sraw",
     {[](auto &b, auto *f, auto &i) {
        b.build_sraw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"mulw",
     {[](auto &b, auto *f, auto &i) {
        b.build_mulw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"divw",
     {[](auto &b, auto *f, auto &i) {
        b.build_divw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"divuw",
     {[](auto &b, auto *f, auto &i) {
        b.build_divuw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"remw",
     {[](auto &b, auto *f, auto &i) {
        b.build_remw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"remuw",
     {[](auto &b, auto *f, auto &i) {
        b.build_remuw(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"lui",
     {[](auto &b, auto *f, auto &i) {
        b.build_lui(f, i);
      },
      make_utype(1, 0x1234000)}},
    {"auipc",
     {[](auto &b, auto *f, auto &i) {
        b.build_auipc(f, i);
      },
      make_utype(1, 0x1234000)}},
    {"fadd.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_s(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fadd.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_s(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fadd.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_s(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fadd.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_s(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fadd.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_s(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fsub.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_s(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fsub.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_s(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fsub.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_s(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fsub.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_s(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fsub.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_s(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fmul.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_s(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fmul.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_s(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fmul.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_s(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fmul.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_s(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fmul.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_s(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fdiv.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_s(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fdiv.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_s(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fdiv.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_s(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fdiv.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_s(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fdiv.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_s(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fsqrt.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_s(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fsqrt.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_s(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fsqrt.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_s(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fsqrt.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_s(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fsqrt.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_s(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fsgnj.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsgnj_s(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"fsgnjn.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsgnjn_s(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"fsgnjx.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsgnjx_s(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"feq.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_feq_s(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"flt.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_flt_s(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fle.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fle_s(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fmin.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmin_s(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fmax.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmax_s(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fmadd.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fmadd.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fmadd.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fmadd.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fmadd.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fmsub.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fmsub.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fmsub.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fmsub.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fmsub.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fnmadd.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fnmadd.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fnmadd.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fnmadd.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fnmadd.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fnmsub.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fnmsub.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fnmsub.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fnmsub.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fnmsub.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_s(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fcvt.w.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_s(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.w.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_s(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.w.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_s(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.w.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_s(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.w.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_s(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.wu.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_s(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.wu.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_s(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.wu.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_s(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.wu.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_s(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.wu.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_s(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.l.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_s(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.l.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_s(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.l.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_s(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.l.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_s(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.l.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_s(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.lu.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_s(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.lu.s.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_s(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.lu.s.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_s(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.lu.s.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_s(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.lu.s.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_s(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.s.w",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_w(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.s.w.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_w(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.s.w.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_w(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.s.w.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_w(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.s.w.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_w(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.s.wu",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_wu(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.s.wu.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_wu(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.s.wu.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_wu(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.s.wu.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_wu(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.s.wu.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_wu(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.s.l",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_l(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.s.l.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_l(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.s.l.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_l(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.s.l.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_l(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.s.l.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_l(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fcvt.s.lu",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_lu(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.s.lu.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_lu(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.s.lu.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_lu(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.s.lu.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_lu(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.s.lu.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_lu(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fadd.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_d(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fadd.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_d(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fadd.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_d(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fadd.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_d(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fadd.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fadd_d(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fsub.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_d(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fsub.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_d(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fsub.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_d(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fsub.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_d(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fsub.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsub_d(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fmul.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_d(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fmul.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_d(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fmul.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_d(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fmul.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_d(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fmul.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmul_d(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fdiv.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_d(f, i);
      },
      make_ftype(1, 2, 3, RNE)}},
    {"fdiv.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_d(f, i);
      },
      make_ftype(1, 2, 3, RTZ)}},
    {"fdiv.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_d(f, i);
      },
      make_ftype(1, 2, 3, RDN)}},
    {"fdiv.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_d(f, i);
      },
      make_ftype(1, 2, 3, RUP)}},
    {"fdiv.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fdiv_d(f, i);
      },
      make_ftype(1, 2, 3, RMM)}},
    {"fsqrt.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_d(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fsqrt.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_d(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fsqrt.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_d(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fsqrt.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_d(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fsqrt.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsqrt_d(f, i);
      },
      make_ftype(1, 2, 0, RMM)}},
    {"fsgnj.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsgnj_d(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"fsgnjn.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsgnjn_d(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"fsgnjx.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fsgnjx_d(f, i);
      },
      make_rtype(1, 2, 3)}},
    {"feq.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_feq_d(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"flt.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_flt_d(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fle.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fle_d(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fmin.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmin_d(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fmax.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmax_d(f, i);
      },
      make_ftype(1, 2, 3, 0)}},
    {"fmadd.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fmadd.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fmadd.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fmadd.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fmadd.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fmsub.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fmsub.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fmsub.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fmsub.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fmsub.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fnmadd.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fnmadd.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fnmadd.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fnmadd.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fnmadd.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmadd_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fnmsub.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RNE)}},
    {"fnmsub.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RTZ)}},
    {"fnmsub.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RDN)}},
    {"fnmsub.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RUP)}},
    {"fnmsub.d.rmm",
     {[](auto &b, auto *f, auto &i) {
        b.build_fnmsub_d(f, i);
      },
      make_f4type(1, 2, 3, 4, RMM)}},
    {"fcvt.w.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_d(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.w.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_d(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.w.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_d(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.w.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_w_d(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.wu.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_d(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.wu.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_d(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.wu.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_d(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.wu.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_wu_d(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.l.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_d(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.l.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_d(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.l.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_d(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.l.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_l_d(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.lu.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_d(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.lu.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_d(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.lu.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_d(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.lu.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_lu_d(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.d.w",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_w(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.d.w.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_w(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.d.w.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_w(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.d.w.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_w(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.d.wu",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_wu(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.d.wu.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_wu(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.d.wu.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_wu(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.d.wu.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_wu(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.d.l",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_l(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.d.l.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_l(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.d.l.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_l(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.d.l.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_l(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.d.lu",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_lu(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.d.lu.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_lu(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.d.lu.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_lu(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.d.lu.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_lu(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.s.d",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_d(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"fcvt.s.d.rtz",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_d(f, i);
      },
      make_ftype(1, 2, 0, RTZ)}},
    {"fcvt.s.d.rdn",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_d(f, i);
      },
      make_ftype(1, 2, 0, RDN)}},
    {"fcvt.s.d.rup",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_s_d(f, i);
      },
      make_ftype(1, 2, 0, RUP)}},
    {"fcvt.d.s",
     {[](auto &b, auto *f, auto &i) {
        b.build_fcvt_d_s(f, i);
      },
      make_ftype(1, 2, 0, RNE)}},
    {"csrrw",
     {[](auto &b, auto *f, auto &i) {
        b.build_csrrw(f, i);
      },
      make_csrtype(1, 2, MSCRATCH)}},
    {"csrrs",
     {[](auto &b, auto *f, auto &i) {
        b.build_csrrs(f, i);
      },
      make_csrtype(1, 2, MSCRATCH)}},
    {"csrrc",
     {[](auto &b, auto *f, auto &i) {
        b.build_csrrc(f, i);
      },
      make_csrtype(1, 2, MSCRATCH)}},
    {"csrrwi",
     {[](auto &b, auto *f, auto &i) {
        b.build_csrrwi(f, i);
      },
      make_csrtype(1, 5, MSCRATCH)}},
    {"csrrsi",
     {[](auto &b, auto *f, auto &i) {
        b.build_csrrsi(f, i);
      },
      make_csrtype(1, 5, MSCRATCH)}},
    {"csrrci",
     {[](auto &b, auto *f, auto &i) {
        b.build_csrrci(f, i);
      },
      make_csrtype(1, 5, MSCRATCH)}},
};

/* Create a dispatch device function for inspection */
static llvm::Function *make_dump_func(cuda::AOTCUDABuilder &aot,
                                      const std::string &name) {
  llvm::Function *func = aot.build_dispatch_func();
  func->setName(name);
  aot.set_insert_point(&func->getEntryBlock());
  return func;
}

/* Flush all GPR and PC values to mem_base, then ret void.
 * Stores through mem_base give the alloca computation observable side effects
 * so the optimizer cannot DCE the instruction IR. */
static void finalize_dump_func(cuda::AOTCUDABuilder &aot,
                               llvm::Function *func) {
  llvm::LLVMContext &ctx = func->getContext();
  llvm::Type *i64t = llvm::Type::getInt64Ty(ctx);

  /* Read all GPRs and PC via the aot builder (inserts loads at block end) */
  llvm::SmallVector<llvm::Value *, 32> gpr_vals;
  for (int r = 0; r < 32; ++r) {
    gpr_vals.push_back(aot.build_gpr_read(r));
  }
  llvm::Value *pc_val = aot.build_pc_read();

  /* Store results through mem_base[0..31] = GPRs, mem_base[32] = PC */
  llvm::IRBuilder<> b(ctx);
  b.SetInsertPoint(&func->getEntryBlock());
  llvm::Value *mem_base = func->getArg(1);
  for (int r = 0; r < 32; ++r) {
    llvm::Value *gep = b.CreateGEP(i64t, mem_base, b.getInt64(r));
    b.CreateStore(gpr_vals[r], gep);
  }
  llvm::Value *pc_gep = b.CreateGEP(i64t, mem_base, b.getInt64(32));
  b.CreateStore(pc_val, pc_gep);
  b.CreateRetVoid();
}

} /* namespace */

int main(int argc, char *argv[]) {
  if (argc != 2) {
    fprintf(stderr, "Usage: %s <instr_name>\n", argv[0]);
    fprintf(stderr, "Available:");
    for (auto &[name, _] : kBuilders) {
      fprintf(stderr, " %s", name.c_str());
    }
    fprintf(stderr, "\n");
    return 1;
  }

  auto it = kBuilders.find(argv[1]);
  if (it == kBuilders.end()) {
    fprintf(stderr, "Unknown instruction: %s\n", argv[1]);
    return 1;
  }

  cuda::AOTCUDABuilder aot;
  llvm::Function *func = make_dump_func(aot, argv[1]);
  it->second.build(aot, func, it->second.instr);
  finalize_dump_func(aot, func);

  aot.verify_module();
  aot.print_module();
  printf("%s", aot.dump_asm().c_str());
  return 0;
}
