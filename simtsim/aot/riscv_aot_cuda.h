#pragma once

#include <map>
#include <memory>
#include <queue>
#include <string>
#include <tuple>
#include <vector>

#include "instr.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"
#include "real.h"
#include "riscv_defs.h"
#include "trace.h"

namespace cuda {
class AOTCUDABuilder {
 public:
  explicit AOTCUDABuilder(bool sremap = false, bool gfx = false);
  ~AOTCUDABuilder() = default;

  std::unique_ptr<llvm::LLVMContext> take_context();
  std::unique_ptr<llvm::Module> take_module();

  std::string dump_module() const;
  std::string dump_asm();
  void optimize_module();

  /* build entry */
  bool build_instr(llvm::Function *func, const RVInstr &instr);

  /* building util */
  llvm::Function *build_dispatch_func();
  void build_dispatch_end(
      llvm::Function *func,
      const std::map<uint64_t, llvm::BasicBlock *> &bb_map,
      const std::vector<std::tuple<uint64_t, llvm::BasicBlock *>> &unlinked_bb);
  llvm::BasicBlock *build_start_block(llvm::Function *func, uint64_t pc);
  llvm::BasicBlock *get_basic_block();
  llvm::BasicBlock *build_cond_br(llvm::Function *func, llvm::Value *cond);
  void build_end_block();

  llvm::Value *build_gpr_read(int gpr);
  llvm::Value *build_pc_read();
  llvm::Value *build_mscratch_read();
  llvm::Value *build_mhartid_read();
  llvm::Value *build_mem_base_read();
  void build_gpr_write(int gpr, llvm::Value *val);
  void build_pc_write(llvm::Value *val);

  void build_pc_plus_4();

  template <typename CmpBuilder>
  llvm::BasicBlock *build_branch(llvm::Function *func, const RVInstr &instr,
                                 CmpBuilder cmp);
  template <typename OpBuilder>
  void build_itype(llvm::Function *func, const RVInstr &instr, OpBuilder);
  template <typename OpBuilder>
  void build_rtype(llvm::Function *func, const RVInstr &instr, OpBuilder);
  template <typename OpBuilder>
  void build_itype_32(llvm::Function *func, const RVInstr &instr, OpBuilder);
  template <typename OpBuilder>
  void build_rtype_32(llvm::Function *func, const RVInstr &instr, OpBuilder);
  template <typename OpBuilder, typename ZeroResultBuilder>
  void build_divrem(llvm::Function *func, const RVInstr &instr, OpBuilder op,
                    ZeroResultBuilder zero_result);
  template <typename OpBuilder, typename ZeroResultBuilder>
  void build_divrem_32(llvm::Function *func, const RVInstr &instr, OpBuilder op,
                       ZeroResultBuilder zero_result);
  template <int NumOp, typename OpBuilder>
  void build_float(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <int NumOp, typename OpBuilder>
  void build_double(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  llvm::Value *build_fp_nvvm_intrinsic(llvm::StringRef op, uint8_t rm,
                                       llvm::Type *ret_type,
                                       llvm::ArrayRef<llvm::Value *> args);
  llvm::Value *build_fcvt_nvvm_intrinsic(uint8_t rm, llvm::Type *dest_type,
                                         bool dest_signed, llvm::Type *src_type,
                                         bool src_signed, llvm::Value *src_val);
  void build_csrxx(llvm::Function *func, const RVInstr &instr);
  /* Graphics device ops (gfx mode). The three special graphics instructions are
     lowered to calls into LLVM-IR helper functions built once into this module,
     so they inline/optimize with the shader before ptxas. */
  void build_gfx_rop(llvm::Function *func, const RVInstr &instr);
  void build_gfx_tex(llvm::Function *func, const RVInstr &instr);
  void build_gfx_swap(llvm::Function *func, const RVInstr &instr);
  void build_load(llvm::Function *func, const RVInstr &instr, llvm::Type *type,
                  bool sext);
  void build_store(llvm::Function *func, const RVInstr &instr,
                   llvm::Type *type);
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
  void build_mulh_generic(llvm::Function *func, const RVInstr &instr,
                          bool rs1_signed, bool rs2_signed, bool res_signed);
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
  void build_jalr(llvm::Function *func, const RVInstr &instr);
  /* build_b* functions return the condition result value used for later pc
   * decision */
  llvm::BasicBlock *build_beq(llvm::Function *func, const RVInstr &instr);
  llvm::BasicBlock *build_bne(llvm::Function *func, const RVInstr &instr);
  llvm::BasicBlock *build_blt(llvm::Function *func, const RVInstr &instr);
  llvm::BasicBlock *build_bge(llvm::Function *func, const RVInstr &instr);
  llvm::BasicBlock *build_bltu(llvm::Function *func, const RVInstr &instr);
  llvm::BasicBlock *build_bgeu(llvm::Function *func, const RVInstr &instr);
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
  void build_fsa_bar(llvm::Function *func, const RVInstr &instr);
  void build_ecall(llvm::Function *func, const RVInstr &instr);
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

  std::string translate_loaded(const SimtsimRealMemory &memory,
                               const SimtsimKernelLaunch &launch);
  void translate(const std::vector<ExecSection> &sections);
  void finalize();
  const std::string &get_ptx_code() const;
  const std::string &get_opt_ir() const;
  const std::string &get_unopt_ir() const;

  /* Expose some of the features for testing util */
  llvm::LLVMContext &llvm_context() { return *context_; }
  llvm::Module &llvm_module() { return *module_; }
  void set_insert_point(llvm::BasicBlock *bb) { builder_->SetInsertPoint(bb); }

 private:
  void build_amo_w(llvm::Function *func, const RVInstr &instr,
                   llvm::AtomicRMWInst::BinOp op);
  void build_amo_d(llvm::Function *func, const RVInstr &instr,
                   llvm::AtomicRMWInst::BinOp op);

  llvm::Value *build_remap_addr(llvm::Value *addr);

#ifdef SIMTSIM_TRACE
  /* Probes resolved at link time against the device functions in aot_sim.cu */
  void build_trace_instr(InstrClass cls);
  void build_trace_mem(llvm::Value *addr);
#endif

  /* gfx-mode helpers (built into the module by build_gfx_op_functions) */
  void build_gfx_op_functions();
  llvm::Function *build_gfx_rop_fn();
  llvm::Function *build_gfx_tex_fn();
  llvm::Function *build_gfx_swap_fn();
  llvm::Value *build_gfx_blend(llvm::Value *src, llvm::Value *dst);
  llvm::Value *build_gfx_tex_wrap(llvm::Function *func, llvm::Value *mode,
                                  llvm::Value *val);
  llvm::Value *build_gfx_ptr(llvm::Value *vaddr);

  std::unique_ptr<llvm::LLVMContext> context_;
  std::unique_ptr<llvm::Module> module_;
  std::unique_ptr<llvm::IRBuilder<>> builder_;
  std::array<llvm::Value *, 32> gpr_allocas_;
  llvm::Value *pc_alloca_;
  llvm::Value *mem_base_ssa_;
  llvm::Value *mhartid_ssa_;
  llvm::Value *mscratch_ssa_;

  /* Cached WGInfo constants for address remapping */
  llvm::Value *stack_base_ssa_ = nullptr;
  llvm::Value *stack_size_ssa_ = nullptr;
  llvm::Value *stack_end_ssa_ = nullptr;
  llvm::Value *bw_stack_ssa_ = nullptr;
  llvm::Value *mask_stack_ssa_ = nullptr;
  llvm::Value *mask_base_ssa_ = nullptr;

  /* gfx-mode dispatch context (the 4 extra graphics dispatch arguments) */
  bool gfx_ = false;
  llvm::Value *gfx_internal_fb_ssa_ = nullptr;
  llvm::Value *gfx_lane_base_ssa_ = nullptr;
  llvm::Value *gfx_packed_base_ssa_ = nullptr;
  llvm::Value *gfx_rop_atomic_ssa_ = nullptr;
  /* gfx device-op helper functions (built once into the module) */
  llvm::Function *gfx_rop_fn_ = nullptr;
  llvm::Function *gfx_tex_fn_ = nullptr;
  llvm::Function *gfx_swap_fn_ = nullptr;

  llvm::Type *voidt;
  llvm::Type *i1;
  llvm::Type *i4;
  llvm::Type *i8;
  llvm::Type *i16;
  llvm::Type *i32;
  llvm::Type *i64;
  llvm::Type *f16;
  llvm::Type *f32;
  llvm::Type *f64;
  llvm::Type *ptrt;

  llvm::Value *i8_0;
  llvm::Value *i16_0;
  llvm::Value *i32_0;
  llvm::Value *i32_1;
  llvm::Value *i64_0;
  llvm::Value *i64_1;
  llvm::Value *f32_0;
  llvm::Value *f64_0;
  llvm::Value *f32_1;
  llvm::Value *f64_1;
  llvm::Value *f32_nan;
  llvm::Value *f64_nan;
  llvm::Value *exec_res_normal;
  llvm::Value *exec_res_exception;

  std::unique_ptr<llvm::TargetMachine> get_target_machine();
  enum class RvFuse {
    FMADD = 0,
    FMSUB,
    FNMSUB,
    FNMADD,
  };
  void build_ffuse_s(llvm::Function *func, const RVInstr &instr, RvFuse kind);
  void build_ffuse_d(llvm::Function *func, const RVInstr &instr, RvFuse kind);

  enum class InstType {
    NORMAL,
    JAL,
    JALR,
    BRANCH,
    SYSTEM,
    BARRIER,
  };
  static InstType get_inst_type(InstrType type);
  static uint64_t get_branch_target(const RVInstr &inst, uint64_t pc);
  void compile_pending(llvm::Function *func, const ExecSection &sec);
  void compile_block(llvm::Function *func, const ExecSection &sec,
                     uint64_t offset);
  void terminator_jalr(llvm::Function *func, const RVInstr &inst, uint64_t pc);
  void terminator_with_target_cond(llvm::Function *func, const RVInstr &inst,
                                   uint64_t pc);
  void terminator_with_target_uncond(llvm::Function *func, const RVInstr &inst,
                                     uint64_t pc);
  llvm::Value *build_memory_ptr(llvm::Value *addr, llvm::Type *type,
                                bool store);
  void build_trap(unsigned cause, llvm::Value *value);
  bool build_loaded_csr(uint32_t word);
  const SimtsimRealMemory *loaded_ = nullptr;
  unsigned translated_ = 0;
  std::map<unsigned, llvm::Value *> csrs_;
  bool sremap_;
  std::queue<uint64_t> block_queue_;
  std::map<uint64_t, llvm::BasicBlock *> block_map_;
  std::vector<std::tuple<uint64_t, llvm::BasicBlock *>> unlinked_BB_;
  /* When true, the next build_pc_write is skipped. Set by terminators whose
   * target BB is statically known and direct-linked, so the PC variable does
   * not stay live across the entire dispatch function. */
  bool suppress_pc_write_ = false;
  std::string ptx_code_;
  std::string opt_ir_;
  std::string unopt_ir_;
};
}  // namespace cuda
