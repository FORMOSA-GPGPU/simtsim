#pragma once

#include <cstdlib>
#include <memory>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "binary_translate_cache.h"
#include "if_mem.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Target/TargetMachine.h"
#include "real.h"
#include "riscv_defs.h"
#include "trace.h"

class Warp;

class AOTBuilder {
 public:
  AOTBuilder();
  ~AOTBuilder() = default;

  std::unique_ptr<llvm::LLVMContext> take_context();
  std::unique_ptr<llvm::Module> take_module();

  std::string dump_module() const;
  void optimize_module();

  /* build entry */
  void build_instr(llvm::Function *func, const RVInstr &instr);
  bool build_loaded_special(llvm::Function *func, const RVInstr &instr,
                            uint32_t word, uint64_t pc);

  /* building util */
  llvm::Function *build_start_aot(const std::string &func_name);
  void build_end_aot(llvm::Function *func, llvm::Value *res);
  llvm::Value *build_dmask_check(llvm::Function *func);
  llvm::Value *build_bmask_check(llvm::Function *func);
  std::unique_ptr<llvm::IRBuilder<>::InsertPointGuard> insert_point_guard();

  template <typename Ops>
  llvm::Value *build_for_active_threads_loop(llvm::Function *func, Ops op);
  template <typename Ops>
  llvm::Value *build_for_active_threads_loop_unroll(llvm::Function *func,
                                                    Ops op);
  template <typename OpBuilder>
  void build_rtype(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <typename OpBuilder>
  void build_itype(llvm::Function *func, const RVInstr &instr, OpBuilder op);
  template <typename OpBuilder, typename ZeroResultBuilder>
  void build_divrem(llvm::Function *func, const RVInstr &instr, OpBuilder op,
                    ZeroResultBuilder zero_result);
  void build_load(llvm::Function *func, const RVInstr &instr,
                  IF_MEM::FunctionOrder mem_op, const std::string &name);
  void build_store(llvm::Function *func, const RVInstr &instr,
                   IF_MEM::FunctionOrder mem_op, const std::string &name,
                   llvm::Type *trunc_type);
  template <typename OpBuilder>
  void build_i32_rtype(llvm::Function *func, const RVInstr &instr,
                       OpBuilder op);
  template <typename OpBuilder>
  void build_i32_itype(llvm::Function *func, const RVInstr &instr,
                       OpBuilder op);
  void build_mulh_generic(llvm::Function *func, const RVInstr &instr,
                          bool rs1_signed, bool rs2_signed,
                          bool shift_arithmetic);

  llvm::Value *build_ret_exec_result(llvm::Function *func,
                                     ExecResult::State res, llvm::Value *pc);
  void build_printf(llvm::Value *val, const std::string &msg);
  llvm::Value *get_warp_ptr(llvm::Function *func);
  llvm::Value *get_gpr_ptr(llvm::Value *warp, int thread, int gpr);
  llvm::Value *build_gpr_read(llvm::Value *warp, int thread, int gpr);
  llvm::Value *build_pc_read(llvm::Value *warp, int thread);
  llvm::Value *build_amask_read(llvm::Value *warp, int thread);
  llvm::Value *build_bmask_read(llvm::Value *warp, int thread);
  llvm::Value *build_dmask_read(llvm::Value *warp, int thread);
  llvm::Value *build_prio_read(llvm::Value *warp, int thread);
  llvm::Value *build_dmi_read(llvm::Value *warp);
  void build_pc_write(llvm::Value *warp, int thread, llvm::Value *val);
  void build_amask_write(llvm::Value *warp, int thread, llvm::Value *val);
  void build_bmask_write(llvm::Value *warp, int thread, llvm::Value *val);
  void build_dmask_write(llvm::Value *warp, int thread, llvm::Value *val);
  void build_prio_write(llvm::Value *warp, int thread, llvm::Value *val);
  void build_gpr_write(llvm::Value *warp, int thread, int gpr,
                       llvm::Value *val);
  void build_pc_normal_update(llvm::Value *warp, int thread);
  std::pair<llvm::BasicBlock *, llvm::BasicBlock *> build_exception_handle(
      llvm::Function *func);
  std::string if_mem_order_to_str(IF_MEM::FunctionOrder which);
  llvm::Value *get_mem_if_ptr(llvm::Value *warp);
  llvm::Value *build_if_mem_get_func(llvm::Value *mem_if,
                                     IF_MEM::FunctionOrder which);
  llvm::Value *build_if_mem_read(llvm::Value *warp, IF_MEM::FunctionOrder which,
                                 llvm::Value *addr);
  void build_if_mem_write(llvm::Value *warp, IF_MEM::FunctionOrder which,
                          llvm::Value *addr, llvm::Value *val);
  llvm::Value *build_gpr_read_f32(llvm::Value *warp, int thread, int gpr);
  llvm::Value *build_gpr_read_f64(llvm::Value *warp, int thread, int gpr);
  llvm::Value *build_gpr_read_i32(llvm::Value *warp, int thread, int gpr);
  void build_gpr_write_f32(llvm::Value *warp, int thread, int gpr,
                           llvm::Value *val);
  void build_gpr_write_f64(llvm::Value *warp, int thread, int gpr,
                           llvm::Value *val);
  bool is_normal_fop(uint8_t rm);
  llvm::StringRef get_rm_str(uint8_t rm);

  llvm::Value *get_mscratch_ptr(llvm::Value *warp);
  llvm::Value *get_mepc_ptr(llvm::Value *warp);
  llvm::Value *get_mcause_ptr(llvm::Value *warp);
  llvm::Value *get_mtval_ptr(llvm::Value *warp);
  llvm::Value *get_minstret_ptr(llvm::Value *warp);
  llvm::Value *get_fcsr_ptr(llvm::Value *warp, int thread);
  llvm::Value *get_mhartid_ptr(llvm::Value *warp, int thread);
  llvm::Value *build_mcause_read(llvm::Value *warp);
  llvm::Value *build_mscratch_read(llvm::Value *warp);
  llvm::Value *build_mepc_read(llvm::Value *warp);
  llvm::Value *build_mtval_read(llvm::Value *warp);
  llvm::Value *build_minstret_read(llvm::Value *warp);
  llvm::Value *build_fcsr_read(llvm::Value *warp, int thread);
  llvm::Value *build_mhartid_read(llvm::Value *warp, int thread);
  void build_mcause_write(llvm::Value *warp, llvm::Value *val);
  void build_mscratch_write(llvm::Value *warp, llvm::Value *val);
  void build_mepc_write(llvm::Value *warp, llvm::Value *val);
  void build_mtval_write(llvm::Value *warp, llvm::Value *val);
  void build_minstret_write(llvm::Value *warp, llvm::Value *val);
  void build_fcsr_write(llvm::Value *warp, int thread, llvm::Value *val);
  void build_mhartid_write(llvm::Value *warp, int thread, llvm::Value *val);

  llvm::Value *build_warp_csr_read(llvm::Value *warp, CSRField csr);
  llvm::Value *build_thread_csr_read(llvm::Value *warp, int thread,
                                     CSRField csr);
  void build_warp_csr_write(llvm::Value *warp, CSRField csr, llvm::Value *val);
  void build_thread_csr_write(llvm::Value *warp, int thread, CSRField csr,
                              llvm::Value *val);
  llvm::Function *get_or_create_helper(
      const std::string &name, llvm::Type *ret_type,
      const std::vector<llvm::Type *> &arg_types);
  void build_csrxx(llvm::Function *func, const RVInstr &instr);
  bool build_loaded_csr(llvm::Function *func, uint32_t word);
  bool build_loaded_rounded_fp(llvm::Function *func, const RVInstr &inst,
                               uint32_t word, uint64_t pc);
  llvm::Value *build_checked_address(llvm::Function *func, int lane,
                                     llvm::Value *address, unsigned width,
                                     SimtsimRealAccess access);
  void build_check_uniform_opt_return(llvm::Function *func);
  /* Set insert point to NTBB, return TBB for future reference */
  llvm::BasicBlock *build_uniform_br_cond_jump(llvm::Function *func,
                                               llvm::Value *cond, uint64_t pc);
  llvm::BasicBlock *build_uniform_uncond_jump(llvm::Function *func,
                                              uint64_t pc);
  void build_block_call(llvm::BasicBlock *BB, llvm::Function *func,
                        llvm::Value *warp);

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
  llvm::Value *build_jal(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_jalr(llvm::Function *func, const RVInstr &instr);
  /* build_b* functions return the condition result value used for later pc
   * decision */
  llvm::Value *build_beq(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_bne(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_blt(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_bge(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_bltu(llvm::Function *func, const RVInstr &instr);
  llvm::Value *build_bgeu(llvm::Function *func, const RVInstr &instr);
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
  void build_gfx_rop(llvm::Function *func, const RVInstr &instr);
  void build_gfx_tex(llvm::Function *func, const RVInstr &instr);
  void build_gfx_swap(llvm::Function *func, const RVInstr &instr);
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

  void translate(const std::vector<ExecSection> &sections);
  /* Materialize a block in the dispatch's JIT. Fetch may stop at a mapping
   * boundary; its caller has already validated the entry PC. */
  llvm::Expected<AOTFunc> compile_loaded_block(
      llvm::orc::LLJIT &jit, llvm::TargetMachine &target, uint64_t pc,
      llvm::function_ref<bool(uint64_t, uint32_t &)> fetch, bool &warp_barrier);
  void finalize();
  const AOTCache &get_aot_cache() const;
  const std::string &get_opt_ir() const;
  const std::string &get_unopt_ir() const;

 private:
  void accrue_invalid(llvm::Value *warp, int lane, llvm::Value *a,
                      llvm::Value *b, unsigned classes);
  void build_fminmax(llvm::Function *func, const RVInstr &instr, bool single,
                     bool maximum);
  void build_fcmp(llvm::Function *func, const RVInstr &instr, bool single,
                  llvm::CmpInst::Predicate predicate);
  bool loaded_code_ = false;
  void build_join_check(llvm::Function *func, uint64_t pc);
  void build_trap(llvm::Function *func, uint64_t cause, uint64_t pc,
                  llvm::Value *tval);
  void build_target_alignment_check(llvm::Function *func, uint64_t pc);
  llvm::Value *build_branch(llvm::Function *func, const RVInstr &inst);
  void build_amo_w(llvm::Function *func, const RVInstr &instr,
                   llvm::AtomicRMWInst::BinOp op);
  void build_amo_d(llvm::Function *func, const RVInstr &instr,
                   llvm::AtomicRMWInst::BinOp op);

  llvm::Value *build_remap_addr(llvm::Value *warp, llvm::Value *addr);

#ifdef SIMTSIM_TRACE
  void build_trace_instr(llvm::Function *func, InstrClass cls);
  void build_trace_mem(llvm::Function *func, llvm::Value *a0, llvm::Value *a1,
                       llvm::Value *a2, llvm::Value *a3);
#endif

  /* Generic helpers for per-thread CSR access */
  llvm::Value *get_per_thread_csr_i32_ptr(llvm::Value *warp, int thread,
                                          size_t offset,
                                          const std::string &name);
  llvm::Value *get_per_thread_csr_i64_ptr(llvm::Value *warp, int thread,
                                          size_t offset,
                                          const std::string &name);
  llvm::Value *build_per_thread_csr_i32_read(llvm::Value *warp, int thread,
                                             size_t offset,
                                             const std::string &name);
  llvm::Value *build_per_thread_csr_i64_read(llvm::Value *warp, int thread,
                                             size_t offset,
                                             const std::string &name);
  void build_per_thread_csr_i32_write(llvm::Value *warp, int thread,
                                      size_t offset, const std::string &name,
                                      llvm::Value *val);
  void build_per_thread_csr_i64_write(llvm::Value *warp, int thread,
                                      size_t offset, const std::string &name,
                                      llvm::Value *val);

  /* Generic helpers for per-warp CSR access */
  llvm::Value *get_per_warp_csr_ptr(llvm::Value *warp, size_t offset,
                                    const std::string &name);
  llvm::Value *build_per_warp_csr_i32_read(llvm::Value *warp, size_t offset,
                                           const std::string &name);
  llvm::Value *build_per_warp_csr_i64_read(llvm::Value *warp, size_t offset,
                                           const std::string &name);
  void build_per_warp_csr_i32_write(llvm::Value *warp, size_t offset,
                                    const std::string &name, llvm::Value *val);
  void build_per_warp_csr_i64_write(llvm::Value *warp, size_t offset,
                                    const std::string &name, llvm::Value *val);

  struct WarpOffsets {
    static size_t state();
    static size_t mscratch();
    static size_t mepc();
    static size_t mcause();
    static size_t mtval();
    static size_t minstret();
    static size_t fcsr();
    static size_t pc();
    static size_t mhartid();
    static size_t amask();
    static size_t bmask();
    static size_t dmask();
    static size_t gpr();
    static size_t prio();
    static size_t dmem_if();
    static size_t dmi();
  };

  std::unique_ptr<llvm::LLVMContext> context_;
  std::unique_ptr<llvm::Module> module_;
  std::unique_ptr<llvm::IRBuilder<>> builder_;

  enum class RvFuse {
    FMADD = 0,
    FMSUB,
    FNMSUB,
    FNMADD,
  };
  void build_ffuse_s(llvm::Function *func, const RVInstr &inst, RvFuse kind);
  void build_ffuse_d(llvm::Function *func, const RVInstr &inst, RvFuse kind);

  std::unique_ptr<llvm::TargetMachine> get_target_machine();

  /* Shortcut for getting llvm::Type */
  llvm::Type *voidt;
  llvm::Type *i1;
  llvm::Type *i8;
  llvm::Type *i16;
  llvm::Type *i32;
  llvm::Type *i64;
  llvm::Type *f16;
  llvm::Type *f32;
  llvm::Type *f64;
  llvm::Type *ptrt;
  llvm::Type *exec_res_t;

  llvm::Value *i8_0;
  llvm::Value *i16_0;
  llvm::Value *i32_0;
  llvm::Value *i64_0;
  llvm::Value *f32_0;
  llvm::Value *f64_0;
  llvm::Value *f32_1;
  llvm::Value *f64_1;
  llvm::Value *f32_nan;
  llvm::Value *f64_nan;
  /* Single precision */
  llvm::Function *build_fadd_s_rne();
  llvm::Function *build_fadd_s_rtz();
  llvm::Function *build_fadd_s_rdn();
  llvm::Function *build_fadd_s_rup();
  llvm::Function *build_fadd_s_rmm();

  llvm::Function *build_fsub_s_rne();
  llvm::Function *build_fsub_s_rtz();
  llvm::Function *build_fsub_s_rdn();
  llvm::Function *build_fsub_s_rup();
  llvm::Function *build_fsub_s_rmm();

  llvm::Function *build_fmul_s_rne();
  llvm::Function *build_fmul_s_rtz();
  llvm::Function *build_fmul_s_rdn();
  llvm::Function *build_fmul_s_rup();
  llvm::Function *build_fmul_s_rmm();

  llvm::Function *build_fdiv_s_rne();
  llvm::Function *build_fdiv_s_rtz();
  llvm::Function *build_fdiv_s_rdn();
  llvm::Function *build_fdiv_s_rup();
  llvm::Function *build_fdiv_s_rmm();

  llvm::Function *build_fsqrt_s_rne();
  llvm::Function *build_fsqrt_s_rtz();
  llvm::Function *build_fsqrt_s_rdn();
  llvm::Function *build_fsqrt_s_rup();
  llvm::Function *build_fsqrt_s_rmm();

  llvm::Function *build_fmadd_s_rne();
  llvm::Function *build_fmadd_s_rtz();
  llvm::Function *build_fmadd_s_rdn();
  llvm::Function *build_fmadd_s_rup();
  llvm::Function *build_fmadd_s_rmm();

  llvm::Function *build_fmsub_s_rne();
  llvm::Function *build_fmsub_s_rtz();
  llvm::Function *build_fmsub_s_rdn();
  llvm::Function *build_fmsub_s_rup();
  llvm::Function *build_fmsub_s_rmm();

  llvm::Function *build_fnmadd_s_rne();
  llvm::Function *build_fnmadd_s_rtz();
  llvm::Function *build_fnmadd_s_rdn();
  llvm::Function *build_fnmadd_s_rup();
  llvm::Function *build_fnmadd_s_rmm();

  llvm::Function *build_fnmsub_s_rne();
  llvm::Function *build_fnmsub_s_rtz();
  llvm::Function *build_fnmsub_s_rdn();
  llvm::Function *build_fnmsub_s_rup();
  llvm::Function *build_fnmsub_s_rmm();

  /* Double precision */
  llvm::Function *build_fadd_d_rne();
  llvm::Function *build_fadd_d_rtz();
  llvm::Function *build_fadd_d_rdn();
  llvm::Function *build_fadd_d_rup();
  llvm::Function *build_fadd_d_rmm();

  llvm::Function *build_fsub_d_rne();
  llvm::Function *build_fsub_d_rtz();
  llvm::Function *build_fsub_d_rdn();
  llvm::Function *build_fsub_d_rup();
  llvm::Function *build_fsub_d_rmm();

  llvm::Function *build_fmul_d_rne();
  llvm::Function *build_fmul_d_rtz();
  llvm::Function *build_fmul_d_rdn();
  llvm::Function *build_fmul_d_rup();
  llvm::Function *build_fmul_d_rmm();

  llvm::Function *build_fdiv_d_rne();
  llvm::Function *build_fdiv_d_rtz();
  llvm::Function *build_fdiv_d_rdn();
  llvm::Function *build_fdiv_d_rup();
  llvm::Function *build_fdiv_d_rmm();

  llvm::Function *build_fsqrt_d_rne();
  llvm::Function *build_fsqrt_d_rtz();
  llvm::Function *build_fsqrt_d_rdn();
  llvm::Function *build_fsqrt_d_rup();
  llvm::Function *build_fsqrt_d_rmm();

  llvm::Function *build_fmadd_d_rne();
  llvm::Function *build_fmadd_d_rtz();
  llvm::Function *build_fmadd_d_rdn();
  llvm::Function *build_fmadd_d_rup();
  llvm::Function *build_fmadd_d_rmm();

  llvm::Function *build_fmsub_d_rne();
  llvm::Function *build_fmsub_d_rtz();
  llvm::Function *build_fmsub_d_rdn();
  llvm::Function *build_fmsub_d_rup();
  llvm::Function *build_fmsub_d_rmm();

  llvm::Function *build_fnmadd_d_rne();
  llvm::Function *build_fnmadd_d_rtz();
  llvm::Function *build_fnmadd_d_rdn();
  llvm::Function *build_fnmadd_d_rup();
  llvm::Function *build_fnmadd_d_rmm();

  llvm::Function *build_fnmsub_d_rne();
  llvm::Function *build_fnmsub_d_rtz();
  llvm::Function *build_fnmsub_d_rdn();
  llvm::Function *build_fnmsub_d_rup();
  llvm::Function *build_fnmsub_d_rmm();

  /* Conversions */
  llvm::Function *build_fcvt_w_s_rne();
  llvm::Function *build_fcvt_w_s_rtz();
  llvm::Function *build_fcvt_w_s_rdn();
  llvm::Function *build_fcvt_w_s_rup();
  llvm::Function *build_fcvt_w_s_rmm();

  llvm::Function *build_fcvt_wu_s_rne();
  llvm::Function *build_fcvt_wu_s_rtz();
  llvm::Function *build_fcvt_wu_s_rdn();
  llvm::Function *build_fcvt_wu_s_rup();
  llvm::Function *build_fcvt_wu_s_rmm();

  llvm::Function *build_fcvt_l_s_rne();
  llvm::Function *build_fcvt_l_s_rtz();
  llvm::Function *build_fcvt_l_s_rdn();
  llvm::Function *build_fcvt_l_s_rup();
  llvm::Function *build_fcvt_l_s_rmm();

  llvm::Function *build_fcvt_lu_s_rne();
  llvm::Function *build_fcvt_lu_s_rtz();
  llvm::Function *build_fcvt_lu_s_rdn();
  llvm::Function *build_fcvt_lu_s_rup();
  llvm::Function *build_fcvt_lu_s_rmm();

  llvm::Function *build_fcvt_s_w_rne();
  llvm::Function *build_fcvt_s_w_rtz();
  llvm::Function *build_fcvt_s_w_rdn();
  llvm::Function *build_fcvt_s_w_rup();
  llvm::Function *build_fcvt_s_w_rmm();

  llvm::Function *build_fcvt_s_wu_rne();
  llvm::Function *build_fcvt_s_wu_rtz();
  llvm::Function *build_fcvt_s_wu_rdn();
  llvm::Function *build_fcvt_s_wu_rup();
  llvm::Function *build_fcvt_s_wu_rmm();

  llvm::Function *build_fcvt_s_l_rne();
  llvm::Function *build_fcvt_s_l_rtz();
  llvm::Function *build_fcvt_s_l_rdn();
  llvm::Function *build_fcvt_s_l_rup();
  llvm::Function *build_fcvt_s_l_rmm();

  llvm::Function *build_fcvt_s_lu_rne();
  llvm::Function *build_fcvt_s_lu_rtz();
  llvm::Function *build_fcvt_s_lu_rdn();
  llvm::Function *build_fcvt_s_lu_rup();
  llvm::Function *build_fcvt_s_lu_rmm();

  llvm::Function *build_fcvt_w_d_rne();
  llvm::Function *build_fcvt_w_d_rtz();
  llvm::Function *build_fcvt_w_d_rdn();
  llvm::Function *build_fcvt_w_d_rup();
  llvm::Function *build_fcvt_w_d_rmm();

  llvm::Function *build_fcvt_wu_d_rne();
  llvm::Function *build_fcvt_wu_d_rtz();
  llvm::Function *build_fcvt_wu_d_rdn();
  llvm::Function *build_fcvt_wu_d_rup();
  llvm::Function *build_fcvt_wu_d_rmm();

  llvm::Function *build_fcvt_l_d_rne();
  llvm::Function *build_fcvt_l_d_rtz();
  llvm::Function *build_fcvt_l_d_rdn();
  llvm::Function *build_fcvt_l_d_rup();
  llvm::Function *build_fcvt_l_d_rmm();

  llvm::Function *build_fcvt_lu_d_rne();
  llvm::Function *build_fcvt_lu_d_rtz();
  llvm::Function *build_fcvt_lu_d_rdn();
  llvm::Function *build_fcvt_lu_d_rup();
  llvm::Function *build_fcvt_lu_d_rmm();

  llvm::Function *build_fcvt_s_d_rne();
  llvm::Function *build_fcvt_s_d_rtz();
  llvm::Function *build_fcvt_s_d_rdn();
  llvm::Function *build_fcvt_s_d_rup();
  llvm::Function *build_fcvt_s_d_rmm();

  llvm::Function *build_fcvt_d_l_rne();
  llvm::Function *build_fcvt_d_l_rtz();
  llvm::Function *build_fcvt_d_l_rdn();
  llvm::Function *build_fcvt_d_l_rup();
  llvm::Function *build_fcvt_d_l_rmm();

  llvm::Function *build_fcvt_d_lu_rne();
  llvm::Function *build_fcvt_d_lu_rtz();
  llvm::Function *build_fcvt_d_lu_rdn();
  llvm::Function *build_fcvt_d_lu_rup();
  llvm::Function *build_fcvt_d_lu_rmm();
  llvm::Value *build_fsqrt_xx_rne(llvm::Value *val);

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
  std::unique_ptr<llvm::orc::LLJIT> jit_;
  AOTCache aot_cache_;
  std::string opt_ir_;
  std::string unopt_ir_;
};
