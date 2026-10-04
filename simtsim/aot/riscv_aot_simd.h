#pragma once

#include <array>
#include <memory>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "binary_translate_cache.h"
#include "execute_simd.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"
#include "trace.h"

class AOTSIMDBuilder {
 public:
  explicit AOTSIMDBuilder(bool sremap = false);
  ~AOTSIMDBuilder() = default;

  std::unique_ptr<llvm::LLVMContext> take_context();
  std::unique_ptr<llvm::Module> take_module();

  std::string dump_module() const;
  std::string dump_asm();
  void optimize_module();

  std::unique_ptr<llvm::IRBuilder<>::InsertPointGuard> insert_point_guard();

  /* build entry */
  void build_instr(llvm::Function *func, const RVInstr &instr);

  /* building util */
  llvm::Function *build_start_aot(const std::string &func_name);
  void build_end_aot(llvm::Function *func, llvm::Value *res);

  llvm::Value *build_print_scalar(llvm::Value *scalar_val,
                                  llvm::StringRef name);
  llvm::Value *build_print_vec4(llvm::Value *val, llvm::StringRef name);

  llvm::Value *get_vreg_ptr(llvm::Function *func);
  llvm::Value *build_exec_result(ExecResult::State ret);
  llvm::Value *build_gpr_read(llvm::Value *vreg, int gpr);
  llvm::Value *build_pc_read(llvm::Value *vreg);
  llvm::Value *build_amask_read(llvm::Value *vreg);
  llvm::Value *build_bmask_read(llvm::Value *vreg);
  llvm::Value *build_dmask_read(llvm::Value *vreg);
  llvm::Value *build_prio_read(llvm::Value *vreg);
  llvm::Value *build_mscratch_read(llvm::Value *vreg);
  llvm::Value *build_mepc_read(llvm::Value *vreg);
  llvm::Value *build_mtval_read(llvm::Value *reg);
  llvm::Value *build_mcause_read(llvm::Value *reg);
  llvm::Value *build_fcsr_read(llvm::Value *reg);
  llvm::Value *build_mhartid_read(llvm::Value *reg);
  llvm::Value *build_dmi_read(llvm::Value *reg);

  void build_gpr_write(llvm::Value *vreg, int gpr, llvm::Value *mask,
                       llvm::Value *val);
  void build_mcause_write(llvm::Value *vreg, llvm::Value *mask,
                          llvm::Value *val);
  void build_amask_write(llvm::Value *vreg, llvm::Value *mask,
                         llvm::Value *val);
  void build_bmask_write(llvm::Value *vreg, llvm::Value *mask,
                         llvm::Value *val);
  void build_dmask_write(llvm::Value *vreg, llvm::Value *mask,
                         llvm::Value *val);
  void build_prio_write(llvm::Value *vreg, llvm::Value *mask, llvm::Value *val);
  void build_pc_write(llvm::Value *vreg, llvm::Value *mask, llvm::Value *val);
  void build_pc_plus_4(llvm::Value *vreg, llvm::Value *mask);

  template <typename CmpBuilder>
  std::pair<llvm::Value *, llvm::Value *> build_branch(llvm::Function *func,
                                                       const RVInstr &instr,
                                                       CmpBuilder cmp);
  template <typename OpBuilder>
  void build_itype(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <typename OpBuilder>
  void build_rtype(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <typename OpBuilder>
  void build_itype_32(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <bool SExt = true, typename OpBuilder>
  void build_rtype_32(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <int NumOp, typename OpBuilder>
  void build_float(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <int NumOp, typename OpBuilder>
  void build_double(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  enum class RvFuse {
    FMADD = 0,
    FMSUB,
    FNMSUB,
    FNMADD,
  };
  void build_fuse_s(llvm::Function *func, const RVInstr &instr, RvFuse kind);
  void build_fuse_d(llvm::Function *func, const RVInstr &instr, RvFuse kind);
  template <llvm::Intrinsic::ID OpID>
  llvm::Value *build_constrained_fp_mxcsr(llvm::Function *func,
                                          llvm::Type *ret_type,
                                          llvm::ArrayRef<llvm::Value *> args,
                                          uint8_t rm);
  template <typename OpBuilder>
  void build_fcvt(llvm::Function *func, const RVInstr &instr,
                  llvm::Type *src_type, llvm::Type *dst_type, bool sext,
                  OpBuilder op);
  template <llvm::Intrinsic::ID OpID>
  llvm::Value *build_constrained_fp_conversion_mxcsr(
      llvm::Function *func, llvm::Type *ret_type,
      llvm::ArrayRef<llvm::Value *> args, uint8_t rm);
  bool is_normal_fop(uint8_t rm);
  llvm::Value *build_fsqrt_xx_rne(llvm::Value *val);
  void build_csrxx(llvm::Function *func, const RVInstr &instr);
  llvm::Value *get_if_mem(llvm::Value *vreg);
  llvm::Value *build_if_mem_get_func(llvm::Value *mem,
                                     IF_MEM::FunctionOrder which);
  llvm::Value *build_if_mem_read(llvm::Value *vreg, IF_MEM::FunctionOrder which,
                                 llvm::Value *addr);
  void build_if_mem_write(llvm::Value *vreg, IF_MEM::FunctionOrder which,
                          llvm::Value *addr, llvm::Value *val);
  /* 32/64-bit loads could use SIMD instructions */
  void build_vload(llvm::Function *func, const RVInstr &instr,
                   llvm::Type *ele_type, bool sext);
  /* Fall back to scalar for other bitwidth loads */
  void build_sload(llvm::Function *func, const RVInstr &instr,
                   IF_MEM::FunctionOrder mem_op);
  void build_vstore(llvm::Function *func, const RVInstr &instr,
                    llvm::Type *ele_type);
  void build_sstore(llvm::Function *func, const RVInstr &instr,
                    IF_MEM::FunctionOrder mem_op);
  void build_block_call(llvm::BasicBlock *BB, llvm::Function *func,
                        llvm::Value *vreg);
  llvm::BasicBlock *build_uniform_uncond_jump(llvm::Function *func,
                                              uint64_t pc);
  void build_opt_ret(llvm::Function *func, llvm::Value *uniform);
  llvm::BasicBlock *build_uniform_br_cond_jump(llvm::Function *func,
                                               llvm::Value *cond, uint64_t pc);
  /* Instr translation */
  void build_addi(llvm::Function *func, const RVInstr &instr);
  void build_slti(llvm::Function *func, const RVInstr &instr);
  void build_sltiu(llvm::Function *func, const RVInstr &instr);
  void build_xori(llvm::Function *func, const RVInstr &instr);
  void build_ori(llvm::Function *func, const RVInstr &instr);
  void build_andi(llvm::Function *func, const RVInstr &instr);
  void build_slli(llvm::Function *func, const RVInstr &instr);
  void build_srli(llvm::Function *func, const RVInstr &instr);
  void build_srai(llvm::Function *func, const RVInstr &instr);
  void build_add(llvm::Function *func, const RVInstr &instr);
  void build_sub(llvm::Function *func, const RVInstr &instr);
  void build_sll(llvm::Function *func, const RVInstr &instr);
  void build_slt(llvm::Function *func, const RVInstr &instr);
  void build_sltu(llvm::Function *func, const RVInstr &instr);
  void build_xor(llvm::Function *func, const RVInstr &instr);
  void build_srl(llvm::Function *func, const RVInstr &instr);
  void build_sra(llvm::Function *func, const RVInstr &instr);
  void build_or(llvm::Function *func, const RVInstr &instr);
  void build_and(llvm::Function *func, const RVInstr &instr);
  void build_mul(llvm::Function *func, const RVInstr &instr);
  void build_mulh(llvm::Function *func, const RVInstr &instr);
  void build_mulhsu(llvm::Function *func, const RVInstr &instr);
  void build_mulhu(llvm::Function *func, const RVInstr &instr);
  void build_div(llvm::Function *func, const RVInstr &instr);
  void build_divu(llvm::Function *func, const RVInstr &instr);
  void build_rem(llvm::Function *func, const RVInstr &instr);
  void build_remu(llvm::Function *func, const RVInstr &instr);
  void build_addiw(llvm::Function *func, const RVInstr &instr);
  void build_slliw(llvm::Function *func, const RVInstr &instr);
  void build_srliw(llvm::Function *func, const RVInstr &instr);
  void build_sraiw(llvm::Function *func, const RVInstr &instr);
  void build_addw(llvm::Function *func, const RVInstr &instr);
  void build_subw(llvm::Function *func, const RVInstr &instr);
  void build_sllw(llvm::Function *func, const RVInstr &instr);
  void build_srlw(llvm::Function *func, const RVInstr &instr);
  void build_sraw(llvm::Function *func, const RVInstr &instr);
  void build_mulw(llvm::Function *func, const RVInstr &instr);
  void build_divw(llvm::Function *func, const RVInstr &instr);
  void build_divuw(llvm::Function *func, const RVInstr &instr);
  void build_remw(llvm::Function *func, const RVInstr &instr);
  void build_remuw(llvm::Function *func, const RVInstr &instr);
  void build_lui(llvm::Function *func, const RVInstr &instr);
  void build_auipc(llvm::Function *func, const RVInstr &instr);
  void build_ld(llvm::Function *func, const RVInstr &instr);
  void build_lw(llvm::Function *func, const RVInstr &instr);
  void build_lh(llvm::Function *func, const RVInstr &instr);
  void build_lb(llvm::Function *func, const RVInstr &instr);
  void build_lwu(llvm::Function *func, const RVInstr &instr);
  void build_lhu(llvm::Function *func, const RVInstr &instr);
  void build_lbu(llvm::Function *func, const RVInstr &instr);
  void build_sd(llvm::Function *func, const RVInstr &instr);
  void build_sw(llvm::Function *func, const RVInstr &instr);
  void build_sh(llvm::Function *func, const RVInstr &instr);
  void build_sb(llvm::Function *func, const RVInstr &instr);
  void build_jal(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_jalr(llvm::Function *func, const RVInstr &instr);
  /* build_b* functions return the condition result value used for later pc
   * decision */
  std::pair<llvm::Value *, llvm::Value *> build_beq(llvm::Function *func,
                                                    const RVInstr &instr);
  std::pair<llvm::Value *, llvm::Value *> build_bne(llvm::Function *func,
                                                    const RVInstr &instr);
  std::pair<llvm::Value *, llvm::Value *> build_blt(llvm::Function *func,
                                                    const RVInstr &instr);
  std::pair<llvm::Value *, llvm::Value *> build_bge(llvm::Function *func,
                                                    const RVInstr &instr);
  std::pair<llvm::Value *, llvm::Value *> build_bltu(llvm::Function *func,
                                                     const RVInstr &instr);
  std::pair<llvm::Value *, llvm::Value *> build_bgeu(llvm::Function *func,
                                                     const RVInstr &instr);
  void build_fmadd_s(llvm::Function *func, const RVInstr &instr);
  void build_fmsub_s(llvm::Function *func, const RVInstr &instr);
  void build_fnmadd_s(llvm::Function *func, const RVInstr &instr);
  void build_fnmsub_s(llvm::Function *func, const RVInstr &instr);
  void build_fadd_s(llvm::Function *func, const RVInstr &instr);
  void build_fsub_s(llvm::Function *func, const RVInstr &instr);
  void build_fmul_s(llvm::Function *func, const RVInstr &instr);
  void build_fdiv_s(llvm::Function *func, const RVInstr &instr);
  void build_fsqrt_s(llvm::Function *func, const RVInstr &instr);
  void build_fsgnj_s(llvm::Function *func, const RVInstr &instr);
  void build_fsgnjn_s(llvm::Function *func, const RVInstr &instr);
  void build_fsgnjx_s(llvm::Function *func, const RVInstr &instr);
  void build_fmin_s(llvm::Function *func, const RVInstr &instr);
  void build_fmax_s(llvm::Function *func, const RVInstr &instr);
  void build_feq_s(llvm::Function *func, const RVInstr &instr);
  void build_flt_s(llvm::Function *func, const RVInstr &instr);
  void build_fle_s(llvm::Function *func, const RVInstr &instr);
  void build_fclass_s(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_w_s(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_wu_s(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_s_w(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_s_wu(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_l_s(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_lu_s(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_s_l(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_s_lu(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_s_d(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_d_s(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_w_d(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_wu_d(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_d_w(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_d_wu(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_l_d(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_lu_d(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_d_l(llvm::Function *func, const RVInstr &instr);
  void build_fcvt_d_lu(llvm::Function *func, const RVInstr &instr);
  void build_fmadd_d(llvm::Function *func, const RVInstr &instr);
  void build_fmsub_d(llvm::Function *func, const RVInstr &instr);
  void build_fnmadd_d(llvm::Function *func, const RVInstr &instr);
  void build_fnmsub_d(llvm::Function *func, const RVInstr &instr);
  void build_fadd_d(llvm::Function *func, const RVInstr &instr);
  void build_fsub_d(llvm::Function *func, const RVInstr &instr);
  void build_fmul_d(llvm::Function *func, const RVInstr &instr);
  void build_fdiv_d(llvm::Function *func, const RVInstr &instr);
  void build_fsqrt_d(llvm::Function *func, const RVInstr &instr);
  void build_fsgnj_d(llvm::Function *func, const RVInstr &instr);
  void build_fsgnjn_d(llvm::Function *func, const RVInstr &instr);
  void build_fsgnjx_d(llvm::Function *func, const RVInstr &instr);
  void build_fmin_d(llvm::Function *func, const RVInstr &instr);
  void build_fmax_d(llvm::Function *func, const RVInstr &instr);
  void build_feq_d(llvm::Function *func, const RVInstr &instr);
  void build_flt_d(llvm::Function *func, const RVInstr &instr);
  void build_fle_d(llvm::Function *func, const RVInstr &instr);
  void build_fclass_d(llvm::Function *func, const RVInstr &instr);
  void build_csrrw(llvm::Function *func, const RVInstr &instr);
  void build_csrrs(llvm::Function *func, const RVInstr &instr);
  void build_csrrc(llvm::Function *func, const RVInstr &instr);
  void build_csrrwi(llvm::Function *func, const RVInstr &instr);
  void build_csrrsi(llvm::Function *func, const RVInstr &instr);
  void build_csrrci(llvm::Function *func, const RVInstr &instr);
  void build_fsa_pri_reset(llvm::Function *func, const RVInstr &instr);
  void build_fsa_pri_lower_n(llvm::Function *func, const RVInstr &instr);
  void build_fsa_pri_raise_n(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_fsa_bar(llvm::Function *func, const RVInstr &instr);
  void build_gfx_rop(llvm::Function *func, const RVInstr &instr);
  void build_gfx_tex(llvm::Function *func, const RVInstr &instr);
  void build_gfx_swap(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_ecall(llvm::Function *func, const RVInstr &instr);
  void build_czero_eqz(llvm::Function *func, const RVInstr &instr);
  void build_czero_neq(llvm::Function *func, const RVInstr &instr);
  void build_amoswap_w(llvm::Function *func, const RVInstr &instr);
  void build_amoadd_w(llvm::Function *func, const RVInstr &instr);
  void build_amoxor_w(llvm::Function *func, const RVInstr &instr);
  void build_amoand_w(llvm::Function *func, const RVInstr &instr);
  void build_amoor_w(llvm::Function *func, const RVInstr &instr);
  void build_amomin_w(llvm::Function *func, const RVInstr &instr);
  void build_amomax_w(llvm::Function *func, const RVInstr &instr);
  void build_amominu_w(llvm::Function *func, const RVInstr &instr);
  void build_amomaxu_w(llvm::Function *func, const RVInstr &instr);
  void build_amoswap_d(llvm::Function *func, const RVInstr &instr);
  void build_amoadd_d(llvm::Function *func, const RVInstr &instr);
  void build_amoxor_d(llvm::Function *func, const RVInstr &instr);
  void build_amoand_d(llvm::Function *func, const RVInstr &instr);
  void build_amoor_d(llvm::Function *func, const RVInstr &instr);
  void build_amomin_d(llvm::Function *func, const RVInstr &instr);
  void build_amomax_d(llvm::Function *func, const RVInstr &instr);
  void build_amominu_d(llvm::Function *func, const RVInstr &instr);
  void build_amomaxu_d(llvm::Function *func, const RVInstr &instr);

  void verify_module();
  void print_module();

  void translate(const std::vector<ExecSection> &sections);
  void finalize();
  const AOTCache &get_aot_cache() const;
  const std::string &get_opt_ir() const;
  const std::string &get_unopt_ir() const;
  const std::string &get_opt_asm() const;

 private:
  std::unique_ptr<llvm::LLVMContext> context_;
  std::unique_ptr<llvm::Module> module_;
  std::unique_ptr<llvm::IRBuilder<>> builder_;
  std::array<llvm::Value *, 32> gpr_ssa_;
  llvm::Value *pc_ssa_;

  int curr_rm_ = -1;
  llvm::Value *mxcsr_alloca_ = nullptr;
  llvm::Value *orig_mxcsr_ = nullptr;
  void ensure_mxcsr_alloca();
  void reset_mxcsr_state();
  void set_mxcsr_rm(llvm::Function *func, int rm);
  void restore_mxcsr_rm();
  void flush_all_ssa(llvm::Value *vreg, llvm::Value *amask);
  void build_amo_w(llvm::Function *func, const RVInstr &instr,
                   llvm::AtomicRMWInst::BinOp op);
  void build_amo_d(llvm::Function *func, const RVInstr &instr,
                   llvm::AtomicRMWInst::BinOp op);
  llvm::Value *build_simd_remap_addr(llvm::Value *vreg, llvm::Value *v_addr);

#ifdef SIMTSIM_TRACE
  /* Translation time probes. The lane addresses are spilled through a slot
     reserved in the block entry so that a block with many memory operations
     does not grow the host stack. */
  llvm::Value *build_warp_ptr(llvm::Value *vreg);
  llvm::Value *build_amask_bits(llvm::Value *amask);
  void build_trace_instr(llvm::Function *func, InstrClass cls);
  void build_trace_mem(llvm::Function *func, llvm::Value *v_addr,
                       llvm::Value *amask);
  llvm::Value *trace_addr_alloca_ = nullptr;
#endif

  /* Shortcut for getting llvm::Type */
  llvm::Type *voidt;
  llvm::Type *i1;
  llvm::Type *iw;
  /* Integer type matching the in-memory width of vmask_t */
  llvm::Type *maskt;
  llvm::Type *i8;
  llvm::Type *i16;
  llvm::Type *i32;
  llvm::Type *i64;
  llvm::Type *f16;
  llvm::Type *f32;
  llvm::Type *f64;
  llvm::Type *ptrt;
  llvm::Type *exec_res_t;
  llvm::FixedVectorType *vwi1;
  llvm::FixedVectorType *vwi8;
  llvm::FixedVectorType *vwi16;
  llvm::FixedVectorType *vwi32;
  llvm::FixedVectorType *vwi64;
  llvm::FixedVectorType *vwf32;
  llvm::FixedVectorType *vwf64;
  llvm::FixedVectorType *vwptrt;

  llvm::Value *i8_0;
  llvm::Value *i16_0;
  llvm::Value *i32_0;
  llvm::Value *i64_0;
  llvm::Value *i64_1;
  llvm::Value *f32_0;
  llvm::Value *f64_0;
  llvm::Value *f32_1;
  llvm::Value *f64_1;
  llvm::Value *f32_nan;
  llvm::Value *f64_nan;
  llvm::Value *vwi64_0;
  llvm::Value *vwi64_1;
  llvm::Value *vwf32_0;
  llvm::Value *vwf64_0;
  llvm::Value *vwf32_1;
  llvm::Value *vwf64_1;
  llvm::Value *vwf32_nan;
  llvm::Value *vwf64_nan;

  std::unique_ptr<llvm::TargetMachine> get_target_machine();

  struct VRegOffsets {
    static size_t mscratch();
    static size_t mepc();
    static size_t mcause();
    static size_t mtval();
    static size_t fcsr();
    static size_t prio();
    static size_t mhartid();
    static size_t pc();
    static size_t amask();
    static size_t bmask();
    static size_t dmask();
    static size_t gpr();
    static size_t dmi();
    static size_t mem_if();
    static size_t remapper();
    static size_t warp();
  };

  enum class InstType {
    TERMINATOR_WITH_TARGET,
    TERMINATOR,
    NORMAL,
  };
  static InstType is_terminate(InstrType type);
  static uint64_t get_branch_target(const RVInstr &inst, uint64_t pc);
  static std::string func_name(uint64_t pc);
  void compile_block(const ExecSection &sec, uint64_t offset);
  void terminator(llvm::Function *func, const RVInstr &inst);
  void terminator_with_target_cond(llvm::Function *func, const RVInstr &inst,
                                   uint64_t pc);
  void terminator_with_target_uncond(llvm::Function *func, const RVInstr &inst,
                                     uint64_t pc);
  std::queue<uint64_t> block_queue_;
  std::unordered_map<uint64_t, llvm::Function *> func_cache_;
  std::vector<std::tuple<uint64_t, llvm::BasicBlock *, llvm::Value *>>
      unlinked_BB_;
  bool sremap_;
  std::unique_ptr<llvm::orc::LLJIT> jit_;
  AOTCache aot_cache_;
  std::string opt_ir_;
  std::string unopt_ir_;
  std::string opt_asm_;
};
