#include "riscv_aot.h"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "aot_helper_registry.h"
#include "decode.h"
#include "execute.h"
#include "fmt/core.h"
#include "instr.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "llvm/Transforms/IPO/AlwaysInliner.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/Scalar/Reassociate.h"
#include "llvm/Transforms/Scalar/SCCP.h"
#include "llvm/Transforms/Utils/Mem2Reg.h"
#include "simt.h"
#include "trace.h"

#ifdef SIMTSIM_TRACE
extern "C" void aot_trace_instr(Warp *w, int cls) {
  const auto &mask = w->amask();
  int lane_count = std::count(mask.begin(), mask.end(), 1);
  w->trace_instr(static_cast<InstrClass>(cls), lane_count);
}

extern "C" void aot_trace_mem(Warp *w, uint64_t a0, uint64_t a1, uint64_t a2,
                              uint64_t a3) {
  const auto &mask = w->amask();
  uint64_t addrs[NUM_THREADS] = {a0, a1, a2, a3};
  int lane_count = 0;
  int num_cacheline = 0;
  for (int i = 0; i < NUM_THREADS; i++) {
    if (mask[i]) lane_count++;
  }
  for (int i = 0; i < NUM_THREADS; i++) {
    if (!mask[i]) continue;
    bool seen = false;
    for (int j = 0; j < i; j++) {
      if (!mask[j]) continue;
      if (trace_cacheline(addrs[i]) == trace_cacheline(addrs[j])) {
        seen = true;
        break;
      }
    }
    if (!seen) num_cacheline++;
  }
  w->trace_mem(lane_count, num_cacheline);
}
#endif

extern "C" uint64_t aot_remap_addr(Warp *w, uint64_t addr) {
  w->remap_stack_addr(&addr);
  return addr;
}

extern "C" uint8_t *aot_checked_address(Warp *w, uint32_t lane, uint64_t addr,
                                        uint32_t width, uint32_t access) {
  uint64_t physical = addr;
  w->remap_stack_addr(&physical);
  const bool misaligned = (addr & (width - 1)) != 0;
  const auto kind = static_cast<SimtsimAotAccess>(access);
  if (!misaligned && w->dmem_if()->valid_access(physical, width, kind)) {
    return w->dmi() + physical;
  }
  if (kind == SIMTSIM_AOT_LOAD) {
    w->mcause() = misaligned ? LOAD_ADDRESS_MISALIGNED : LOAD_ACCESS_FAULT;
  } else {
    w->mcause() =
        misaligned ? STORE_AMO_ADDRESS_MISALIGNED : STORE_AMO_ACCESS_FAULT;
  }
  w->mepc() = w->pc(lane);
  w->mtval() = addr;
  return nullptr;
}

extern "C" void aot_gfx_rop(Warp *w, uint32_t pos, uint32_t depth,
                            uint32_t color) {
  w->rop_if()->rop_submit(pos, depth, color);
}

extern "C" uint32_t aot_gfx_tex(Warp *w, uint8_t tex_id, uint32_t u, uint32_t v,
                                uint32_t lod) {
  return w->tex_if()->tex_sample(tex_id, u, v, lod);
}

AOTBuilder::AOTBuilder() {
  context_ = std::make_unique<llvm::LLVMContext>();
  module_ = std::make_unique<llvm::Module>("AOT", *context_);
  builder_ = std::make_unique<llvm::IRBuilder<>>(*context_);

  llvm::LLVMContext &ctx = *context_;
  voidt = llvm::Type::getVoidTy(ctx);
  i1 = llvm::Type::getInt1Ty(ctx);
  i8 = llvm::Type::getInt8Ty(ctx);
  i16 = llvm::Type::getInt16Ty(ctx);
  i32 = llvm::Type::getInt32Ty(ctx);
  i64 = llvm::Type::getInt64Ty(ctx);
  f16 = llvm::Type::getHalfTy(ctx);
  f32 = llvm::Type::getFloatTy(ctx);
  f64 = llvm::Type::getDoubleTy(ctx);
  ptrt = llvm::PointerType::getUnqual(ctx);
  exec_res_t = llvm::StructType::create(ctx, "ExecResult");

  i8_0 = builder_->getInt8(0);
  i16_0 = builder_->getInt16(0);
  i32_0 = builder_->getInt32(0);
  i64_0 = builder_->getInt64(0);

  f32_0 = llvm::ConstantFP::get(llvm::Type::getFloatTy(*context_), 0.0);
  f64_0 = llvm::ConstantFP::get(llvm::Type::getDoubleTy(*context_), 0.0);
  f32_1 = llvm::ConstantFP::get(llvm::Type::getFloatTy(*context_), 1.0);
  f64_1 = llvm::ConstantFP::get(llvm::Type::getDoubleTy(*context_), 1.0);
  f32_nan = llvm::ConstantFP::getNaN(llvm::Type::getFloatTy(*context_));
  f64_nan = llvm::ConstantFP::getNaN(llvm::Type::getDoubleTy(*context_));

  reinterpret_cast<llvm::StructType *>(exec_res_t)->setBody({i32});

  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  llvm::InitializeNativeTargetAsmParser();
}

llvm::Value *AOTBuilder::get_warp_ptr(llvm::Function *func) {
  return func->getArg(0);
}

size_t AOTBuilder::WarpOffsets::state() { return offsetof(Warp, state_); }
size_t AOTBuilder::WarpOffsets::mscratch() { return offsetof(Warp, mscratch_); }
size_t AOTBuilder::WarpOffsets::mepc() { return offsetof(Warp, mepc_); }
size_t AOTBuilder::WarpOffsets::mcause() { return offsetof(Warp, mcause_); }
size_t AOTBuilder::WarpOffsets::mtval() { return offsetof(Warp, mtval_); }
size_t AOTBuilder::WarpOffsets::minstret() { return offsetof(Warp, minstret_); }
size_t AOTBuilder::WarpOffsets::fcsr() { return offsetof(Warp, fcsr_); }
size_t AOTBuilder::WarpOffsets::pc() { return offsetof(Warp, pc_); }
size_t AOTBuilder::WarpOffsets::mhartid() { return offsetof(Warp, mhartid_); }
size_t AOTBuilder::WarpOffsets::amask() { return offsetof(Warp, amask_); }
size_t AOTBuilder::WarpOffsets::bmask() { return offsetof(Warp, bmask_); }
size_t AOTBuilder::WarpOffsets::dmask() { return offsetof(Warp, dmask_); }
size_t AOTBuilder::WarpOffsets::gpr() { return offsetof(Warp, gpr_); }
size_t AOTBuilder::WarpOffsets::prio() { return offsetof(Warp, prio_); }
size_t AOTBuilder::WarpOffsets::dmem_if() { return offsetof(Warp, dmem_if_); }
size_t AOTBuilder::WarpOffsets::dmi() { return offsetof(Warp, dmi_); }

llvm::Function *AOTBuilder::build_start_aot(const std::string &func_name) {
  /* AOTBlock entry: func(Warp&) */
  std::vector<llvm::Type *> args = {ptrt};
  llvm::FunctionType *ft = llvm::FunctionType::get(exec_res_t, args, false);
  llvm::Function *func = llvm::Function::Create(
      ft, llvm::Function::ExternalLinkage, func_name, *module_);
  llvm::BasicBlock *entry =
      llvm::BasicBlock::Create(*context_, "block_entry", func);
  get_warp_ptr(func)->setName("warp_ptr");
  builder_->SetInsertPoint(entry);
  return func;
}

void AOTBuilder::build_end_aot(llvm::Function *func, llvm::Value *res) {
  llvm::BasicBlock *func_exit =
      llvm::BasicBlock::Create(*context_, "block_exit", func);
  builder_->CreateBr(func_exit);
  builder_->SetInsertPoint(func_exit);
  builder_->CreateRet(res);
}

/* Generic helpers for per-thread CSR access */
llvm::Value *AOTBuilder::get_per_thread_csr_i32_ptr(llvm::Value *warp,
                                                    int thread, size_t offset,
                                                    const std::string &name) {
  llvm::Value *base = builder_->CreateInBoundsGEP(
      i8, warp, builder_->getInt64(offset), name + ".base");
  llvm::Value *thread_idx = builder_->getInt64(thread);
  return builder_->CreateInBoundsGEP(i32, base, {thread_idx}, name + ".ptr");
}

llvm::Value *AOTBuilder::get_per_thread_csr_i64_ptr(llvm::Value *warp,
                                                    int thread, size_t offset,
                                                    const std::string &name) {
  llvm::Value *base = builder_->CreateInBoundsGEP(
      i8, warp, builder_->getInt64(offset), name + ".base");
  llvm::Value *thread_idx = builder_->getInt64(thread);
  return builder_->CreateInBoundsGEP(i64, base, {thread_idx}, name + ".ptr");
}

llvm::Value *AOTBuilder::build_per_thread_csr_i32_read(
    llvm::Value *warp, int thread, size_t offset, const std::string &name) {
  llvm::Value *ptr = get_per_thread_csr_i32_ptr(warp, thread, offset, name);
  return builder_->CreateLoad(i32, ptr, name + ".val");
}

llvm::Value *AOTBuilder::build_per_thread_csr_i64_read(
    llvm::Value *warp, int thread, size_t offset, const std::string &name) {
  llvm::Value *ptr = get_per_thread_csr_i64_ptr(warp, thread, offset, name);
  return builder_->CreateLoad(i64, ptr, name + ".val");
}

void AOTBuilder::build_per_thread_csr_i32_write(llvm::Value *warp, int thread,
                                                size_t offset,
                                                const std::string &name,
                                                llvm::Value *val) {
  llvm::Value *ptr = get_per_thread_csr_i32_ptr(warp, thread, offset, name);
  builder_->CreateStore(val, ptr);
}

void AOTBuilder::build_per_thread_csr_i64_write(llvm::Value *warp, int thread,
                                                size_t offset,
                                                const std::string &name,
                                                llvm::Value *val) {
  llvm::Value *ptr = get_per_thread_csr_i64_ptr(warp, thread, offset, name);
  builder_->CreateStore(val, ptr);
}

/* Generic helpers for per-warp CSR access */
llvm::Value *AOTBuilder::get_per_warp_csr_ptr(llvm::Value *warp, size_t offset,
                                              const std::string &name) {
  return builder_->CreateInBoundsGEP(i8, warp, builder_->getInt64(offset),
                                     name + ".base");
}

llvm::Value *AOTBuilder::build_per_warp_csr_i32_read(llvm::Value *warp,
                                                     size_t offset,
                                                     const std::string &name) {
  llvm::Value *ptr = get_per_warp_csr_ptr(warp, offset, name);
  return builder_->CreateLoad(i32, ptr, name + ".val");
}

llvm::Value *AOTBuilder::build_per_warp_csr_i64_read(llvm::Value *warp,
                                                     size_t offset,
                                                     const std::string &name) {
  llvm::Value *ptr = get_per_warp_csr_ptr(warp, offset, name);
  return builder_->CreateLoad(i64, ptr, name + ".val");
}

void AOTBuilder::build_per_warp_csr_i32_write(llvm::Value *warp, size_t offset,
                                              const std::string &name,
                                              llvm::Value *val) {
  llvm::Value *ptr = get_per_warp_csr_ptr(warp, offset, name);
  builder_->CreateStore(val, ptr);
}

void AOTBuilder::build_per_warp_csr_i64_write(llvm::Value *warp, size_t offset,
                                              const std::string &name,
                                              llvm::Value *val) {
  llvm::Value *ptr = get_per_warp_csr_ptr(warp, offset, name);
  builder_->CreateStore(val, ptr);
}

/* Not maintained */
template <typename Ops>
[[deprecated("Not maintained")]] llvm::Value *
AOTBuilder::build_for_active_threads_loop(llvm::Function *func, Ops op) {
  llvm::BasicBlock *entryBB =
      llvm::BasicBlock::Create(*context_, "entry", func);
  llvm::BasicBlock *loopHeadBB =
      llvm::BasicBlock::Create(*context_, "loop_head", func);
  llvm::BasicBlock *checkMaskBB =
      llvm::BasicBlock::Create(*context_, "check_mask", func);
  llvm::BasicBlock *bodyBB = llvm::BasicBlock::Create(*context_, "body", func);
  llvm::BasicBlock *latchBB =
      llvm::BasicBlock::Create(*context_, "latch", func);
  llvm::BasicBlock *exitBB = llvm::BasicBlock::Create(*context_, "exit", func);

  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *amask_offset = builder_->getInt64(WarpOffsets::amask());
  llvm::Value *amask_base_i8 =
      builder_->CreateInBoundsGEP(i8, warp, amask_offset, "amask.i8base");
  llvm::Value *amask_ptr =
      builder_->CreateBitCast(amask_base_i8, ptrt, "amask.ptr");

  llvm::Value *pc_offset = builder_->getInt64(WarpOffsets::pc());
  llvm::Value *pc_base_i8 =
      builder_->CreateInBoundsGEP(i8, warp, pc_offset, "pc.i8base");
  llvm::Value *pc_ptr = builder_->CreateBitCast(pc_base_i8, ptrt, "pc.ptr");
  /* entry */
  builder_->SetInsertPoint(entryBB);
  builder_->CreateBr(loopHeadBB);

  /* loop head */
  builder_->SetInsertPoint(loopHeadBB);
  llvm::PHINode *phi_i = builder_->CreatePHI(i32, 2, "i");
  phi_i->addIncoming(builder_->getInt32(0), entryBB);
  llvm::PHINode *phi_pc = builder_->CreatePHI(i64, 2, "pc");
  phi_pc->addIncoming(builder_->getInt64(0), entryBB);

  builder_->CreateBr(checkMaskBB);

  /* check mask */
  builder_->SetInsertPoint(checkMaskBB);
  llvm::Value *amask_gep =
      builder_->CreateInBoundsGEP(i32, amask_ptr, phi_i, "amask.gep");
  llvm::Value *amask_val = builder_->CreateLoad(i32, amask_gep, "amask.val");
  llvm::Value *is_active =
      builder_->CreateICmpNE(amask_val, builder_->getInt32(0), "amask.active");
  builder_->CreateCondBr(is_active, bodyBB, latchBB);

  /* body */
  builder_->SetInsertPoint(bodyBB);
  op();
  llvm::Value *pc_gep =
      builder_->CreateInBoundsGEP(i64, pc_ptr, phi_i, "pc.gep");
  llvm::Value *pc_val = builder_->CreateLoad(i64, pc_gep, "pc.val");
  builder_->CreateBr(latchBB);

  /* latch */
  builder_->SetInsertPoint(latchBB);
  llvm::PHINode *phi_pc_merged = builder_->CreatePHI(i64, 2, "pc_merged");
  phi_pc_merged->addIncoming(phi_pc, checkMaskBB);
  phi_pc_merged->addIncoming(pc_val, bodyBB);
  llvm::Value *i_next =
      builder_->CreateAdd(phi_i, builder_->getInt32(1), "i.next");
  llvm::Value *loop_cond = builder_->CreateICmpULT(
      i_next, builder_->getInt32(NUM_THREADS), "loop_cond");

  phi_i->addIncoming(i_next, bodyBB);
  phi_pc->addIncoming(phi_pc_merged, bodyBB);

  builder_->CreateCondBr(loop_cond, loopHeadBB, exitBB);
  /* exit */
  builder_->SetInsertPoint(exitBB);
  llvm::Value *res = llvm::UndefValue::get(exec_res_t);
  res = builder_->CreateInsertValue(res, builder_->getInt32(0), {0});
  return res;
}

template <typename Ops>
llvm::Value *AOTBuilder::build_for_active_threads_loop_unroll(
    llvm::Function *func, Ops op) {
  llvm::BasicBlock *entryBB =
      llvm::BasicBlock::Create(*context_, "entry", func);
  llvm::Value *warp = get_warp_ptr(func);

  builder_->CreateBr(entryBB);
  builder_->SetInsertPoint(entryBB);

  llvm::Value *curr_pc = builder_->getInt64(0);

  /* Unroll manually to eliminate loop controls in translated code */
  for (int i = 0; i < NUM_THREADS; i++) {
    std::string prefix = "t" + std::to_string(i) + ".";
    llvm::BasicBlock *checkBB =
        llvm::BasicBlock::Create(*context_, prefix + "check", func);
    llvm::BasicBlock *bodyBB =
        llvm::BasicBlock::Create(*context_, prefix + "body", func);
    llvm::BasicBlock *mergeBB =
        llvm::BasicBlock::Create(*context_, prefix + "merge", func);

    /* Jump from previous block to the start of this thread */
    builder_->CreateBr(checkBB);
    builder_->SetInsertPoint(checkBB);
    llvm::Value *amask_val = build_amask_read(warp, i);
    llvm::Value *amask_active = builder_->CreateICmpNE(
        amask_val, builder_->getInt32(0), prefix + "amask.active");
    builder_->CreateCondBr(amask_active, bodyBB, mergeBB);

    /* Body */
    builder_->SetInsertPoint(bodyBB);
    op(i);

    /* Read updated pc from op */
    llvm::Value *pc_val = build_pc_read(warp, i);
    llvm::BasicBlock *completedBB = builder_->GetInsertBlock();
    builder_->CreateBr(mergeBB);
    builder_->SetInsertPoint(mergeBB);
    llvm::PHINode *phi = builder_->CreatePHI(i64, 2, prefix + "pc.merged");
    phi->addIncoming(pc_val, completedBB);
    phi->addIncoming(curr_pc, checkBB);
    curr_pc = phi;
  }

  return curr_pc;
}

llvm::Function *AOTBuilder::get_or_create_helper(
    const std::string &name, llvm::Type *ret_type,
    const std::vector<llvm::Type *> &arg_types) {
  if (llvm::Function *f = module_->getFunction(name)) return f;
  llvm::FunctionType *ft = llvm::FunctionType::get(ret_type, arg_types, false);
  return llvm::Function::Create(ft, llvm::Function::ExternalLinkage, name,
                                module_.get());
}

#define DEFINE_FP_HELPERS(name, helper_base, ret, ...)               \
  llvm::Function *AOTBuilder::build_##name##_rne() {                 \
    return get_or_create_helper("__riscv_" #helper_base "_rne", ret, \
                                {__VA_ARGS__});                      \
  }                                                                  \
  llvm::Function *AOTBuilder::build_##name##_rtz() {                 \
    return get_or_create_helper("__riscv_" #helper_base "_rtz", ret, \
                                {__VA_ARGS__});                      \
  }                                                                  \
  llvm::Function *AOTBuilder::build_##name##_rdn() {                 \
    return get_or_create_helper("__riscv_" #helper_base "_rdn", ret, \
                                {__VA_ARGS__});                      \
  }                                                                  \
  llvm::Function *AOTBuilder::build_##name##_rup() {                 \
    return get_or_create_helper("__riscv_" #helper_base "_rup", ret, \
                                {__VA_ARGS__});                      \
  }                                                                  \
  llvm::Function *AOTBuilder::build_##name##_rmm() {                 \
    return get_or_create_helper("__riscv_" #helper_base "_rmm", ret, \
                                {__VA_ARGS__});                      \
  }

/* Single precision */
DEFINE_FP_HELPERS(fadd_s, fadd_s, f32, f32, f32)
DEFINE_FP_HELPERS(fsub_s, fsub_s, f32, f32, f32)
DEFINE_FP_HELPERS(fmul_s, fmul_s, f32, f32, f32)
DEFINE_FP_HELPERS(fdiv_s, fdiv_s, f32, f32, f32)
DEFINE_FP_HELPERS(fsqrt_s, fsqrt_s, f32, f32)
DEFINE_FP_HELPERS(fmadd_s, fmadd_s, f32, f32, f32, f32)
DEFINE_FP_HELPERS(fmsub_s, fmsub_s, f32, f32, f32, f32)
DEFINE_FP_HELPERS(fnmadd_s, fnmadd_s, f32, f32, f32, f32)
DEFINE_FP_HELPERS(fnmsub_s, fnmsub_s, f32, f32, f32, f32)

/* Double precision */
DEFINE_FP_HELPERS(fadd_d, fadd_d, f64, f64, f64)
DEFINE_FP_HELPERS(fsub_d, fsub_d, f64, f64, f64)
DEFINE_FP_HELPERS(fmul_d, fmul_d, f64, f64, f64)
DEFINE_FP_HELPERS(fdiv_d, fdiv_d, f64, f64, f64)
DEFINE_FP_HELPERS(fsqrt_d, fsqrt_d, f64, f64)
DEFINE_FP_HELPERS(fmadd_d, fmadd_d, f64, f64, f64, f64)
DEFINE_FP_HELPERS(fmsub_d, fmsub_d, f64, f64, f64, f64)
DEFINE_FP_HELPERS(fnmadd_d, fnmadd_d, f64, f64, f64, f64)
DEFINE_FP_HELPERS(fnmsub_d, fnmsub_d, f64, f64, f64, f64)

/* Conversions */
DEFINE_FP_HELPERS(fcvt_w_s, fcvt_w_s, i32, f32)
DEFINE_FP_HELPERS(fcvt_wu_s, fcvt_wu_s, i32, f32)
DEFINE_FP_HELPERS(fcvt_l_s, fcvt_l_s, i64, f32)
DEFINE_FP_HELPERS(fcvt_lu_s, fcvt_lu_s, i64, f32)

DEFINE_FP_HELPERS(fcvt_s_w, fcvt_s_w, f32, i32)
DEFINE_FP_HELPERS(fcvt_s_wu, fcvt_s_wu, f32, i32)
DEFINE_FP_HELPERS(fcvt_s_l, fcvt_s_l, f32, i64)
DEFINE_FP_HELPERS(fcvt_s_lu, fcvt_s_lu, f32, i64)

DEFINE_FP_HELPERS(fcvt_w_d, fcvt_w_d, i32, f64)
DEFINE_FP_HELPERS(fcvt_wu_d, fcvt_wu_d, i32, f64)
DEFINE_FP_HELPERS(fcvt_l_d, fcvt_l_d, i64, f64)
DEFINE_FP_HELPERS(fcvt_lu_d, fcvt_lu_d, i64, f64)

DEFINE_FP_HELPERS(fcvt_s_d, fcvt_s_d, f32, f64)
DEFINE_FP_HELPERS(fcvt_d_l, fcvt_d_l, f64, i64)
DEFINE_FP_HELPERS(fcvt_d_lu, fcvt_d_lu, f64, i64)

/* TODO: Remove pc argument */
llvm::Value *AOTBuilder::build_ret_exec_result(llvm::Function *func,
                                               ExecResult::State res,
                                               llvm::Value *pc) {
  llvm::BasicBlock *exitBB = llvm::BasicBlock::Create(*context_, "exit", func);
  builder_->CreateBr(exitBB);
  builder_->SetInsertPoint(exitBB);
  llvm::Value *ret = llvm::UndefValue::get(exec_res_t);
  ret = builder_->CreateInsertValue(
      ret, builder_->getInt32(static_cast<int>(res)), {0});
  return ret;
}

llvm::Value *AOTBuilder::build_amask_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i32_read(warp, thread, WarpOffsets::amask(),
                                       "amask");
}

void AOTBuilder::build_amask_write(llvm::Value *warp, int thread,
                                   llvm::Value *val) {
  build_per_thread_csr_i32_write(warp, thread, WarpOffsets::amask(), "amask",
                                 val);
}

llvm::Value *AOTBuilder::build_bmask_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i32_read(warp, thread, WarpOffsets::bmask(),
                                       "bmask");
}

void AOTBuilder::build_bmask_write(llvm::Value *warp, int thread,
                                   llvm::Value *val) {
  build_per_thread_csr_i32_write(warp, thread, WarpOffsets::bmask(), "bmask",
                                 val);
}

llvm::Value *AOTBuilder::build_dmask_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i32_read(warp, thread, WarpOffsets::dmask(),
                                       "dmask");
}

void AOTBuilder::build_dmask_write(llvm::Value *warp, int thread,
                                   llvm::Value *val) {
  build_per_thread_csr_i32_write(warp, thread, WarpOffsets::dmask(), "dmask",
                                 val);
}

llvm::Value *AOTBuilder::build_prio_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i32_read(warp, thread, WarpOffsets::prio(),
                                       "prio");
}

void AOTBuilder::build_prio_write(llvm::Value *warp, int thread,
                                  llvm::Value *val) {
  build_per_thread_csr_i32_write(warp, thread, WarpOffsets::prio(), "prio",
                                 val);
}

/*
  Registers are layout as:
  | t0.x1 | t1.x1 | t2.x1 | t3.x1 |
  ...
*/
llvm::Value *AOTBuilder::get_gpr_ptr(llvm::Value *warp, int thread, int gpr) {
  llvm::Type *reg_t = llvm::ArrayType::get(i64, NUM_THREADS);
  llvm::Type *gpr_t = llvm::ArrayType::get(reg_t, 32);

  llvm::Value *gpr_base = builder_->CreateInBoundsGEP(
      i8, warp, builder_->getInt64(WarpOffsets::gpr()), "gpr.base");
  llvm::Value *gpr_idx = builder_->getInt64(gpr);
  llvm::Value *thread_idx = builder_->getInt64(thread);

  llvm::SmallVector<llvm::Value *> indices = {i64_0, gpr_idx, thread_idx};
  llvm::Value *gpr_ptr =
      builder_->CreateInBoundsGEP(gpr_t, gpr_base, indices, "gpr.ptr");
  return gpr_ptr;
}

llvm::Value *AOTBuilder::build_gpr_read(llvm::Value *warp, int thread,
                                        int gpr) {
  if (gpr == 0) {
    return i64_0;
  }
  llvm::Value *gpr_ptr = get_gpr_ptr(warp, thread, gpr);
  llvm::Value *gpr_val = builder_->CreateLoad(i64, gpr_ptr, "gpr.val");
  return gpr_val;
}

llvm::Value *AOTBuilder::build_dmi_read(llvm::Value *warp) {
  llvm::Value *val =
      build_per_warp_csr_i64_read(warp, WarpOffsets::dmi(), "dmi");
  return builder_->CreateIntToPtr(val, ptrt);
}

void AOTBuilder::build_gpr_write(llvm::Value *warp, int thread, int gpr,
                                 llvm::Value *val) {
  if (gpr == 0) {
    return;
  }
  llvm::Value *gpr_ptr = get_gpr_ptr(warp, thread, gpr);
  builder_->CreateStore(val, gpr_ptr);
}

llvm::Value *AOTBuilder::build_pc_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i64_read(warp, thread, WarpOffsets::pc(), "pc");
}

void AOTBuilder::build_pc_write(llvm::Value *warp, int thread,
                                llvm::Value *val) {
  build_per_thread_csr_i64_write(warp, thread, WarpOffsets::pc(), "pc", val);
}

std::unique_ptr<llvm::LLVMContext> AOTBuilder::take_context() {
  return std::move(context_);
}

std::unique_ptr<llvm::Module> AOTBuilder::take_module() {
  return std::move(module_);
}

void AOTBuilder::verify_module() {
  std::string str;
  llvm::raw_string_ostream os(str);

  if (llvm::verifyModule(*module_, &os)) {
    llvm::errs() << "LLVM module verification failed:\n";
    llvm::errs() << str << "\n";
    module_->print(llvm::errs(), nullptr);
    abort();
  }
}

void AOTBuilder::build_printf(llvm::Value *val, const std::string &msg) {
  llvm::FunctionType *printfType = llvm::FunctionType::get(
      builder_->getInt32Ty(), {builder_->getPtrTy()}, true);
  llvm::FunctionCallee printfFunc =
      module_->getOrInsertFunction("printf", printfType);

  std::string fmtStr = msg + ": %lx\n";
  llvm::Constant *fmtConst =
      llvm::ConstantDataArray::getString(*context_, fmtStr);
  llvm::GlobalVariable *fmtVar = new llvm::GlobalVariable(
      *module_, fmtConst->getType(), true, llvm::GlobalValue::PrivateLinkage,
      fmtConst, ".str");

  /* Call printf */
  llvm::SmallVector<llvm::Value *> indices = {i64_0, builder_->getInt64(0)};
  llvm::Value *fmtPtr =
      builder_->CreateInBoundsGEP(fmtConst->getType(), fmtVar, indices);
  builder_->CreateCall(printfFunc, {fmtPtr, val});
}

llvm::Value *AOTBuilder::get_mcause_ptr(llvm::Value *warp) {
  return get_per_warp_csr_ptr(warp, WarpOffsets::mcause(), "mcause");
}

llvm::Value *AOTBuilder::get_mepc_ptr(llvm::Value *warp) {
  return get_per_warp_csr_ptr(warp, WarpOffsets::mepc(), "mepc");
}

llvm::Value *AOTBuilder::get_mtval_ptr(llvm::Value *warp) {
  return get_per_warp_csr_ptr(warp, WarpOffsets::mtval(), "mtval");
}

llvm::Value *AOTBuilder::get_minstret_ptr(llvm::Value *warp) {
  return get_per_warp_csr_ptr(warp, WarpOffsets::minstret(), "minstret");
}

llvm::Value *AOTBuilder::build_mcause_read(llvm::Value *warp) {
  return build_per_warp_csr_i32_read(warp, WarpOffsets::mcause(), "mcause");
}

void AOTBuilder::build_mcause_write(llvm::Value *warp, llvm::Value *val) {
  build_per_warp_csr_i32_write(warp, WarpOffsets::mcause(), "mcause", val);
}

llvm::Value *AOTBuilder::build_mepc_read(llvm::Value *warp) {
  return build_per_warp_csr_i64_read(warp, WarpOffsets::mepc(), "mepc");
}

void AOTBuilder::build_mepc_write(llvm::Value *warp, llvm::Value *val) {
  build_per_warp_csr_i64_write(warp, WarpOffsets::mepc(), "mepc", val);
}

llvm::Value *AOTBuilder::build_mtval_read(llvm::Value *warp) {
  return build_per_warp_csr_i64_read(warp, WarpOffsets::mtval(), "mtval");
}

void AOTBuilder::build_mtval_write(llvm::Value *warp, llvm::Value *val) {
  build_per_warp_csr_i64_write(warp, WarpOffsets::mtval(), "mtval", val);
}

llvm::Value *AOTBuilder::build_minstret_read(llvm::Value *warp) {
  return build_per_warp_csr_i64_read(warp, WarpOffsets::minstret(), "minstret");
}

void AOTBuilder::build_minstret_write(llvm::Value *warp, llvm::Value *val) {
  build_per_warp_csr_i64_write(warp, WarpOffsets::minstret(), "minstret", val);
}

void AOTBuilder::build_pc_normal_update(llvm::Value *warp, int thread) {
  llvm::Value *pc = build_pc_read(warp, thread);
  pc = builder_->CreateAdd(pc, builder_->getInt64(4));
  build_pc_write(warp, thread, pc);
  return;
}

std::pair<llvm::BasicBlock *, llvm::BasicBlock *>
AOTBuilder::build_exception_handle(llvm::Function *func) {
  llvm::BasicBlock *exceptionBB =
      llvm::BasicBlock::Create(*context_, "exception", func);
  llvm::BasicBlock *normalBB =
      llvm::BasicBlock::Create(*context_, "normal", func);

  builder_->SetInsertPoint(exceptionBB);
  llvm::Value *warp = get_warp_ptr(func);
  /* Set mcause to excpetion  */
  build_mcause_write(warp, builder_->getInt64(ILLEGAL_INSTRUCTION));
  /* Prepare ExecResult with exception */
  llvm::Value *res = llvm::UndefValue::get(exec_res_t);
  res = builder_->CreateInsertValue(
      res, builder_->getInt32(static_cast<int>(ExecResult::State::EXCEPTIONED)),
      {0});
  builder_->CreateRet(res);
  return {exceptionBB, normalBB};
}

std::string AOTBuilder::if_mem_order_to_str(IF_MEM::FunctionOrder which) {
  using order = IF_MEM::FunctionOrder;
  switch (which) {
    case order::lb:
      return "lb";
    case order::lbu:
      return "lbu";
    case order::lh:
      return "lh";
    case order::lhu:
      return "lhu";
    case order::lw:
      return "lw";
    case order::lwu:
      return "lwu";
    case order::ld:
      return "ld";
    case order::sb:
      return "sb";
    case order::sh:
      return "sh";
    case order::sw:
      return "sw";
    case order::sd:
      return "sd";
    default:
      fmt::print("Unsupported data type\n");
      abort();
  }
}

/* imem_if will not be used in translated code */
llvm::Value *AOTBuilder::get_mem_if_ptr(llvm::Value *warp) {
  llvm::Value *mem_if_ptr_ptr = builder_->CreateInBoundsGEP(
      i8, warp, {builder_->getInt64(WarpOffsets::dmem_if())}, "mem_if_ptr");
  return mem_if_ptr_ptr;
}

llvm::Value *AOTBuilder::build_if_mem_get_func(llvm::Value *mem_if,
                                               IF_MEM::FunctionOrder which) {
  llvm::Value *vtable = builder_->CreateLoad(ptrt, mem_if, "vtable");
  llvm::Value *func_ptr_ptr = builder_->CreateConstInBoundsGEP1_64(
      ptrt, vtable, static_cast<uint64_t>(which), "vfn.ptr_ptr");
  llvm::Value *func_ptr = builder_->CreateLoad(ptrt, func_ptr_ptr, "vfn.ptr");
  return func_ptr;
}

llvm::Value *AOTBuilder::build_if_mem_read(llvm::Value *warp,
                                           IF_MEM::FunctionOrder which,
                                           llvm::Value *addr) {
  llvm::Value *mem_if_ptr = get_mem_if_ptr(warp);
  llvm::Value *mem_if = builder_->CreateLoad(ptrt, mem_if_ptr, "mem_if");
  llvm::Value *func_ptr = build_if_mem_get_func(mem_if, which);
  llvm::SmallVector<llvm::Value *> args = {mem_if, addr};
  llvm::SmallVector<llvm::Type *> arg_type = {ptrt, i64};
  llvm::FunctionType *func_type = llvm::FunctionType::get(i64, arg_type, false);
  std::string prefix = if_mem_order_to_str(which);
  return builder_->CreateCall(func_type, func_ptr, args, prefix + ".val");
}

void AOTBuilder::build_if_mem_write(llvm::Value *warp,
                                    IF_MEM::FunctionOrder which,
                                    llvm::Value *addr, llvm::Value *val) {
  llvm::Value *mem_if_ptr = get_mem_if_ptr(warp);
  llvm::Value *mem_if = builder_->CreateLoad(ptrt, mem_if_ptr, "mem_if");
  llvm::Value *func_ptr = build_if_mem_get_func(mem_if, which);
  llvm::SmallVector<llvm::Value *> args = {mem_if, addr, val};
  llvm::Type *store_type;
  switch (which) {
    case IF_MEM::FunctionOrder::sb:
      store_type = i8;
      break;
    case IF_MEM::FunctionOrder::sh:
      store_type = i16;
      break;
    case IF_MEM::FunctionOrder::sw:
      store_type = i32;
      break;
    case IF_MEM::FunctionOrder::sd:
      store_type = i64;
      break;
    default:
      fmt::print("Load should not call mem write\n");
      abort();
  }
  llvm::SmallVector<llvm::Type *> arg_type = {ptrt, i64, store_type};
  llvm::FunctionType *func_type =
      llvm::FunctionType::get(voidt, arg_type, false);
  std::string prefix = if_mem_order_to_str(which);
  builder_->CreateCall(func_type, func_ptr, args);
}

llvm::Value *AOTBuilder::build_gpr_read_f32(llvm::Value *warp, int thread,
                                            int gpr) {
  llvm::Value *gpr_64 = build_gpr_read(warp, thread, gpr);
  llvm::Value *gpr_32 = builder_->CreateTrunc(gpr_64, i32);
  llvm::Value *gpr_f32 = builder_->CreateBitCast(gpr_32, f32);
  return gpr_f32;
}

llvm::Value *AOTBuilder::build_gpr_read_f64(llvm::Value *warp, int thread,
                                            int gpr) {
  llvm::Value *gpr_64 = build_gpr_read(warp, thread, gpr);
  llvm::Value *gpr_f64 = builder_->CreateBitCast(gpr_64, f64);
  return gpr_f64;
}

llvm::Value *AOTBuilder::build_gpr_read_i32(llvm::Value *warp, int thread,
                                            int gpr) {
  return builder_->CreateTrunc(build_gpr_read(warp, thread, gpr), i32);
}

void AOTBuilder::build_gpr_write_f32(llvm::Value *warp, int thread, int gpr,
                                     llvm::Value *val) {
  llvm::Value *val_32 = builder_->CreateBitCast(val, i32);
  llvm::Value *val_64 = builder_->CreateZExt(val_32, i64);
  build_gpr_write(warp, thread, gpr, val_64);
}

void AOTBuilder::build_gpr_write_f64(llvm::Value *warp, int thread, int gpr,
                                     llvm::Value *val) {
  llvm::Value *val_64 = builder_->CreateBitCast(val, i64);
  build_gpr_write(warp, thread, gpr, val_64);
}

/* Generic template for I-type instructions */
template <typename OpBuilder>
void AOTBuilder::build_itype(llvm::Function *func, const RVInstr &instr,
                             OpBuilder op) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *imm = builder_->getInt64(instr.uimm());
    llvm::Value *res = op(rs1, imm);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* Instruction translation */
void AOTBuilder::build_addi(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAdd(rs1, imm);
  });
}

void AOTBuilder::build_slti(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *cmp = builder_->CreateICmpSLT(rs1, imm);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTBuilder::build_sltiu(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *cmp = builder_->CreateICmpULT(rs1, imm);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTBuilder::build_xori(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateXor(rs1, imm);
  });
}

void AOTBuilder::build_ori(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateOr(rs1, imm);
  });
}

void AOTBuilder::build_andi(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAnd(rs1, imm);
  });
}

void AOTBuilder::build_slli(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shmt = builder_->CreateAnd(imm, builder_->getInt64(0x3f));
    return builder_->CreateShl(rs1, shmt);
  });
}

void AOTBuilder::build_srli(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shmt = builder_->CreateAnd(imm, builder_->getInt64(0x3f));
    return builder_->CreateLShr(rs1, shmt);
  });
}

void AOTBuilder::build_srai(llvm::Function *func, const RVInstr &instr) {
  return build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shmt = builder_->CreateAnd(imm, builder_->getInt64(0x3f));
    return builder_->CreateAShr(rs1, shmt);
  });
}

void AOTBuilder::build_lui(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *simm = builder_->getInt64(instr.simm());
    build_gpr_write(warp, i, instr.rd(), simm);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_auipc(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *res = builder_->CreateAdd(pc, simm);
    build_gpr_write(warp, i, instr.rd(), res);

    build_pc_normal_update(warp, i);
  });
}

/* Generic template for binary R-type instructions */
template <typename OpBuilder>
void AOTBuilder::build_rtype(llvm::Function *func, const RVInstr &instr,
                             OpBuilder op) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *res = op(rs1, rs2);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_add(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateAdd(a, b);
  });
}

void AOTBuilder::build_sub(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateSub(a, b);
  });
}

void AOTBuilder::build_sll(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *shmt = builder_->CreateAnd(b, builder_->getInt64(0x3f));
    return builder_->CreateShl(a, shmt);
  });
}

void AOTBuilder::build_slt(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *cmp = builder_->CreateICmpSLT(a, b);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTBuilder::build_sltu(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *cmp = builder_->CreateICmpULT(a, b);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTBuilder::build_xor(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateXor(a, b);
  });
}

void AOTBuilder::build_srl(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *shmt = builder_->CreateAnd(b, builder_->getInt64(0x3f));
    return builder_->CreateLShr(a, shmt);
  });
}

void AOTBuilder::build_sra(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *shmt = builder_->CreateAnd(b, builder_->getInt64(0x3f));
    return builder_->CreateAShr(a, shmt);
  });
}

void AOTBuilder::build_or(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateOr(a, b);
  });
}

void AOTBuilder::build_and(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateAnd(a, b);
  });
}

void AOTBuilder::build_mul(llvm::Function *func, const RVInstr &instr) {
  return build_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateMul(a, b);
  });
}

void AOTBuilder::build_mulh(llvm::Function *func, const RVInstr &instr) {
  return build_mulh_generic(func, instr, true, true, true);
}

void AOTBuilder::build_mulhsu(llvm::Function *func, const RVInstr &instr) {
  return build_mulh_generic(func, instr, true, false, true);
}

void AOTBuilder::build_mulhu(llvm::Function *func, const RVInstr &instr) {
  return build_mulh_generic(func, instr, false, false, false);
}

/* Generic template for division/remainder with zero check */
template <typename OpBuilder, typename ZeroResultBuilder>
void AOTBuilder::build_divrem(llvm::Function *func, const RVInstr &instr,
                              OpBuilder op, ZeroResultBuilder zero_result) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());

    /* Replace zero divisor with 1 */
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, i64_0);
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, builder_->getInt64(1), rs2);
    llvm::Value *op_res = op(rs1, safe_rs2);
    llvm::Value *res =
        builder_->CreateSelect(is_zero, zero_result(rs1), op_res);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

// RISC-V defines MIN / -1 as MIN and MIN % -1 as zero. Dividing by one
// gives both results without LLVM poison or a host arithmetic exception.
static llvm::Value *signed_divisor(llvm::IRBuilder<> &builder, llvm::Value *lhs,
                                   llvm::Value *rhs) {
  auto *type = llvm::cast<llvm::IntegerType>(lhs->getType());
  auto *min = llvm::ConstantInt::get(
      type, llvm::APInt::getSignedMinValue(type->getBitWidth()));
  auto *overflow = builder.CreateAnd(
      builder.CreateICmpEQ(lhs, min),
      builder.CreateICmpEQ(rhs, llvm::ConstantInt::get(type, -1)));
  return builder.CreateSelect(overflow, llvm::ConstantInt::get(type, 1), rhs);
}

void AOTBuilder::build_div(llvm::Function *func, const RVInstr &instr) {
  return build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateSDiv(a, signed_divisor(*builder_, a, b));
      },
      [&](llvm::Value *rs1) {
        return builder_->getInt64(-1);
      });
}

void AOTBuilder::build_divu(llvm::Function *func, const RVInstr &instr) {
  return build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateUDiv(a, b);
      },
      [&](llvm::Value *rs1) {
        return builder_->getInt64(-1);
      });
}

void AOTBuilder::build_rem(llvm::Function *func, const RVInstr &instr) {
  return build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateSRem(a, signed_divisor(*builder_, a, b));
      },
      [&](llvm::Value *rs1) {
        return rs1;
      });
}

void AOTBuilder::build_remu(llvm::Function *func, const RVInstr &instr) {
  return build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateURem(a, b);
      },
      [&](llvm::Value *rs1) {
        return rs1;
      });
}

void AOTBuilder::build_mulw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateMul(a, b);
  });
}

void AOTBuilder::build_addiw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAdd(rs1, imm);
  });
}

void AOTBuilder::build_slliw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shmt = builder_->CreateAnd(imm, builder_->getInt32(31));
    return builder_->CreateShl(rs1, shmt);
  });
}

void AOTBuilder::build_srliw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shmt = builder_->CreateAnd(imm, builder_->getInt32(31));
    return builder_->CreateLShr(rs1, shmt);
  });
}

void AOTBuilder::build_sraiw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shmt = builder_->CreateAnd(imm, builder_->getInt32(31));
    return builder_->CreateAShr(rs1, shmt);
  });
}

/* Generic template for 32-bit W-variant R-type instructions */
template <typename OpBuilder>
void AOTBuilder::build_i32_rtype(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, i32);
    llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
    llvm::Value *res_32 = op(rs1_32, rs2_32);
    llvm::Value *res = builder_->CreateSExt(res_32, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* Generic template for 32-bit W-variant I-type instructions */
template <typename OpBuilder>
void AOTBuilder::build_i32_itype(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, i32);
    llvm::Value *uimm = builder_->getInt64(instr.uimm());
    llvm::Value *uimm_32 = builder_->CreateTrunc(uimm, i32);
    llvm::Value *res_32 = op(rs1_32, uimm_32);
    llvm::Value *res = builder_->CreateSExt(res_32, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* Generic helper for mulh family instructions */
void AOTBuilder::build_mulh_generic(llvm::Function *func, const RVInstr &instr,
                                    bool rs1_signed, bool rs2_signed,
                                    bool shift_arithmetic) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Type *i128 = llvm::Type::getInt128Ty(*context_);
    llvm::Value *rs1_128 = rs1_signed ? builder_->CreateSExt(rs1, i128)
                                      : builder_->CreateZExt(rs1, i128);
    llvm::Value *rs2_128 = rs2_signed ? builder_->CreateSExt(rs2, i128)
                                      : builder_->CreateZExt(rs2, i128);
    llvm::Value *res_128 = builder_->CreateMul(rs1_128, rs2_128);
    llvm::Value *res_shifted = shift_arithmetic
                                   ? builder_->CreateAShr(res_128, 64)
                                   : builder_->CreateLShr(res_128, 64);
    llvm::Value *res = builder_->CreateTrunc(res_shifted, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_addw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateAdd(a, b);
  });
}

void AOTBuilder::build_subw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    return builder_->CreateSub(a, b);
  });
}

void AOTBuilder::build_sllw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *mask = builder_->getInt32(0x1F);
    llvm::Value *b_masked = builder_->CreateAnd(b, mask);
    return builder_->CreateShl(a, b_masked);
  });
}

void AOTBuilder::build_srlw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *mask = builder_->getInt32(0x1F);
    llvm::Value *b_masked = builder_->CreateAnd(b, mask);
    return builder_->CreateLShr(a, b_masked);
  });
}

void AOTBuilder::build_sraw(llvm::Function *func, const RVInstr &instr) {
  return build_i32_rtype(func, instr, [&](llvm::Value *a, llvm::Value *b) {
    llvm::Value *mask = builder_->getInt32(0x1F);
    llvm::Value *b_masked = builder_->CreateAnd(b, mask);
    return builder_->CreateAShr(a, b_masked);
  });
}

void AOTBuilder::build_divw(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, i32);
    llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
    /* Replace zero divisor with 1 */
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2_32, i32_0);
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, builder_->getInt32(1), rs2_32);
    llvm::Value *div_res = builder_->CreateSDiv(
        rs1_32, signed_divisor(*builder_, rs1_32, safe_rs2));
    /* divw by zero returns -1 */
    llvm::Value *res_32 =
        builder_->CreateSelect(is_zero, builder_->getInt32(-1), div_res);
    llvm::Value *res = builder_->CreateSExt(res_32, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_divuw(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, i32);
    llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
    /* Replace zero divisor with 1 */
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2_32, i32_0);
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, builder_->getInt32(1), rs2_32);
    llvm::Value *div_res = builder_->CreateUDiv(rs1_32, safe_rs2);
    /* Scalar reference stores divuw as a zero-extended uint32_t. */
    llvm::Value *res_32 =
        builder_->CreateSelect(is_zero, builder_->getInt32(-1), div_res);
    llvm::Value *res = builder_->CreateIntCast(res_32, i64, loaded_code_);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_remw(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, i32);
    llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
    /* Replace zero divisor with 1 */
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2_32, i32_0);
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, builder_->getInt32(1), rs2_32);
    llvm::Value *rem_res = builder_->CreateSRem(
        rs1_32, signed_divisor(*builder_, rs1_32, safe_rs2));
    /* remw by zero returns rs1 */
    llvm::Value *res_32 = builder_->CreateSelect(is_zero, rs1_32, rem_res);
    llvm::Value *res = builder_->CreateIntCast(res_32, i64, loaded_code_);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_remuw(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, i32);
    llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
    /* Replace zero divisor with 1 */
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2_32, i32_0);
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, builder_->getInt32(1), rs2_32);
    llvm::Value *rem_res = builder_->CreateURem(rs1_32, safe_rs2);
    /* remuw by zero returns rs1 */
    llvm::Value *res_32 = builder_->CreateSelect(is_zero, rs1_32, rem_res);
    llvm::Value *res = builder_->CreateIntCast(res_32, i64, loaded_code_);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

llvm::Value *AOTBuilder::build_checked_address(llvm::Function *func, int lane,
                                               llvm::Value *address,
                                               unsigned width,
                                               SimtsimAotAccess access) {
  auto *helper = get_or_create_helper("aot_checked_address", ptrt,
                                      {ptrt, i32, i64, i32, i32});
  auto *ptr = builder_->CreateCall(
      helper, {get_warp_ptr(func), builder_->getInt32(lane), address,
               builder_->getInt32(width), builder_->getInt32(access)});
  auto *fault = llvm::BasicBlock::Create(*context_, "memory.fault", func);
  auto *valid = llvm::BasicBlock::Create(*context_, "memory.valid", func);
  builder_->CreateCondBr(builder_->CreateIsNull(ptr), fault, valid);
  builder_->SetInsertPoint(fault);
  builder_->CreateRet(llvm::ConstantStruct::get(
      llvm::cast<llvm::StructType>(exec_res_t),
      {builder_->getInt32(static_cast<int>(ExecResult::State::EXCEPTIONED))}));
  builder_->SetInsertPoint(valid);
  return ptr;
}

/* Generic helper for load instructions */
void AOTBuilder::build_load(llvm::Function *func, const RVInstr &instr,
                            IF_MEM::FunctionOrder mem_op,
                            const std::string &name) {
  llvm::Value *warp = get_warp_ptr(func);
#ifdef SIMTSIM_TRACE
  llvm::Value *simm_trace = builder_->getInt64(instr.simm());
  llvm::Value *trace_addrs[NUM_THREADS];
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *raw =
        builder_->CreateAdd(rs1, simm_trace, name + ".trace_addr");
    trace_addrs[i] = build_remap_addr(warp, raw);
  }
  build_trace_mem(func, trace_addrs[0], trace_addrs[1], trace_addrs[2],
                  trace_addrs[3]);
#endif
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *addr = builder_->CreateAdd(rs1, simm, name + ".addr");
    llvm::Value *res;
    if (loaded_code_) {
      const unsigned width = 1u << ((instr.inst() >> 12) & 3);
      auto *ptr = build_checked_address(func, i, addr, width, SIMTSIM_AOT_LOAD);
      res = builder_->CreateLoad(builder_->getIntNTy(width * 8), ptr);
      const bool sign_extend = ((instr.inst() >> 14) & 1) == 0;
      res = builder_->CreateIntCast(res, i64, sign_extend);
    } else {
      addr = build_remap_addr(warp, addr);
      res = build_if_mem_read(warp, mem_op, addr);
    }
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_ld(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::ld, "ld");
}

void AOTBuilder::build_lw(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::lw, "lw");
}

void AOTBuilder::build_lh(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::lh, "lh");
}

void AOTBuilder::build_lb(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::lb, "lb");
}

void AOTBuilder::build_lwu(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::lwu, "lwu");
}

void AOTBuilder::build_lhu(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::lhu, "lhu");
}

void AOTBuilder::build_lbu(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, IF_MEM::FunctionOrder::lbu, "lbu");
}

/* Generic helper for store instructions */
void AOTBuilder::build_store(llvm::Function *func, const RVInstr &instr,
                             IF_MEM::FunctionOrder mem_op,
                             const std::string &name, llvm::Type *trunc_type) {
  llvm::Value *warp = get_warp_ptr(func);
#ifdef SIMTSIM_TRACE
  llvm::Value *simm_trace = builder_->getInt64(instr.simm());
  llvm::Value *trace_addrs[NUM_THREADS];
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *raw =
        builder_->CreateAdd(rs1, simm_trace, name + ".trace_addr");
    trace_addrs[i] = build_remap_addr(warp, raw);
  }
  build_trace_mem(func, trace_addrs[0], trace_addrs[1], trace_addrs[2],
                  trace_addrs[3]);
#endif
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *addr = builder_->CreateAdd(rs1, simm, name + ".addr");
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *val =
        trunc_type ? builder_->CreateTrunc(rs2, trunc_type, name + ".val")
                   : rs2;
    if (loaded_code_) {
      const unsigned width = val->getType()->getIntegerBitWidth() / 8;
      auto *ptr =
          build_checked_address(func, i, addr, width, SIMTSIM_AOT_STORE);
      builder_->CreateStore(val, ptr);
    } else {
      addr = build_remap_addr(warp, addr);
      build_if_mem_write(warp, mem_op, addr, val);
    }
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_sd(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, IF_MEM::FunctionOrder::sd, "sd", nullptr);
}

void AOTBuilder::build_sw(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, IF_MEM::FunctionOrder::sw, "sw", i32);
}

void AOTBuilder::build_sh(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, IF_MEM::FunctionOrder::sh, "sh", i16);
}

void AOTBuilder::build_sb(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, IF_MEM::FunctionOrder::sb, "sb", i8);
}

llvm::Value *AOTBuilder::build_jal(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *pc = build_pc_read(warp, i);
    llvm::Value *pc_plus_4 =
        builder_->CreateAdd(pc, builder_->getInt64(4), "pc_plus_4");
    build_gpr_write(warp, i, instr.rd(), pc_plus_4);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *next_pc = builder_->CreateAdd(pc, simm, "jal.pc");
    build_pc_write(warp, i, next_pc);
  });
  return build_ret_exec_result(func, ExecResult::State::DIVERGED, i64_0);
}

llvm::Value *AOTBuilder::build_jalr(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *curr_pc_plus_4 =
        builder_->CreateAdd(curr_pc, builder_->getInt64(4), "pc_plus_4");
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *next_pc = builder_->CreateAdd(rs1, simm, "jalr.pc");
    if (loaded_code_) next_pc = builder_->CreateAnd(next_pc, ~uint64_t{1});
    build_gpr_write(warp, i, instr.rd(), curr_pc_plus_4);
    build_pc_write(warp, i, next_pc);
  });
  return build_ret_exec_result(func, ExecResult::State::DIVERGED, i64_0);
}

llvm::Value *AOTBuilder::build_beq(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "beq.cond");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *const4 = builder_->getInt64(4);
    llvm::Value *new_cond = builder_->CreateICmpEQ(rs1, rs2, "beq.cond");
    builder_->CreateStore(new_cond, cond);
    llvm::Value *addend =
        builder_->CreateSelect(new_cond, simm, const4, "beq.addend");
    llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend, "beq.next_pc");
    build_pc_write(warp, i, next_pc);
  });
  return builder_->CreateLoad(i1, cond);
}

llvm::Value *AOTBuilder::build_bne(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "bne.cond");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *const4 = builder_->getInt64(4);
    llvm::Value *new_cond = builder_->CreateICmpNE(rs1, rs2, "bne.cond");
    builder_->CreateStore(new_cond, cond);
    llvm::Value *addend =
        builder_->CreateSelect(new_cond, simm, const4, "bne.addend");
    llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend, "bne.next_pc");
    build_pc_write(warp, i, next_pc);
  });
  return builder_->CreateLoad(i1, cond);
}

llvm::Value *AOTBuilder::build_blt(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "blt.cond");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *const4 = builder_->getInt64(4);
    llvm::Value *new_cond = builder_->CreateICmpSLT(rs1, rs2, "blt.cond");
    builder_->CreateStore(new_cond, cond);
    llvm::Value *addend =
        builder_->CreateSelect(new_cond, simm, const4, "blt.addend");
    llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend, "blt.next_pc");
    build_pc_write(warp, i, next_pc);
  });
  return builder_->CreateLoad(i1, cond);
}

llvm::Value *AOTBuilder::build_bge(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "bge.cond");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *const4 = builder_->getInt64(4);
    llvm::Value *new_cond = builder_->CreateICmpSGE(rs1, rs2, "bge.cond");
    builder_->CreateStore(new_cond, cond);
    llvm::Value *addend =
        builder_->CreateSelect(new_cond, simm, const4, "bge.addend");
    llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend, "bge.next_pc");
    build_pc_write(warp, i, next_pc);
  });
  return builder_->CreateLoad(i1, cond);
}

llvm::Value *AOTBuilder::build_bltu(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "bltu.cond");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *const4 = builder_->getInt64(4);
    llvm::Value *new_cond = builder_->CreateICmpULT(rs1, rs2, "bltu.cond");
    builder_->CreateStore(new_cond, cond);
    llvm::Value *addend =
        builder_->CreateSelect(new_cond, simm, const4, "bltu.addend");
    llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend, "bltu.next_pc");
    build_pc_write(warp, i, next_pc);
  });
  return builder_->CreateLoad(i1, cond);
}

llvm::Value *AOTBuilder::build_bgeu(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "bgeu.cond");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *curr_pc = build_pc_read(warp, i);
    llvm::Value *simm = builder_->getInt64(instr.simm());
    llvm::Value *const4 = builder_->getInt64(4);
    llvm::Value *new_cond = builder_->CreateICmpUGE(rs1, rs2, "bgeu.cond");
    builder_->CreateStore(new_cond, cond);
    llvm::Value *addend =
        builder_->CreateSelect(new_cond, simm, const4, "bgeu.addend");
    llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend, "bgeu.next_pc");
    build_pc_write(warp, i, next_pc);
  });
  return builder_->CreateLoad(i1, cond);
}

bool AOTBuilder::is_normal_fop(uint8_t rm) {
  switch (rm) {
    case 0b000:
    case 0b111:
      return true;
    default:
      return false;
  }
}

llvm::StringRef AOTBuilder::get_rm_str(uint8_t rm) {
  switch (rm) {
    case 0b001: /* RTZ */
      return "round.towardzero";
    case 0b010: /* RDN */
      return "round.downward";
    case 0b011: /* RUP */
      return "round.upward";
    default:
      return "round.tonearest";
  }
}

void AOTBuilder::build_fadd_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFAdd(rs1, rs2, "fadd.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fadd_s_rtz();
          break;
        case 0b010:
          helper = build_fadd_s_rdn();
          break;
        case 0b011:
          helper = build_fadd_s_rup();
          break;
        case 0b100:
          helper = build_fadd_s_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsub_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFSub(rs1, rs2, "fsub.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fsub_s_rtz();
          break;
        case 0b010:
          helper = build_fsub_s_rdn();
          break;
        case 0b011:
          helper = build_fsub_s_rup();
          break;
        case 0b100:
          helper = build_fsub_s_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmul_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFMul(rs1, rs2, "fmul.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fmul_s_rtz();
          break;
        case 0b010:
          helper = build_fmul_s_rdn();
          break;
        case 0b011:
          helper = build_fmul_s_rup();
          break;
        case 0b100:
          helper = build_fmul_s_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fdiv_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFDiv(rs1, rs2, "fdiv.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fdiv_s_rtz();
          break;
        case 0b010:
          helper = build_fdiv_s_rdn();
          break;
        case 0b011:
          helper = build_fdiv_s_rup();
          break;
        case 0b100:
          helper = build_fdiv_s_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/*
  fmadd  | fma(a, b, c)  |   a  * b +   c
  fmsub  | fma(a, b, -c) |   a  * b + (−c)
  fnmsub | fma(-a, b, c) | (−a) * b +   c
  fnmadd | fma(-a, b, -c)| (−a) * b + (−c)
*/
void AOTBuilder::build_ffuse_s(llvm::Function *func, const RVInstr &instr,
                               RvFuse kind) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *rs3 = build_gpr_read_f32(warp, i, instr.rs3());

    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      switch (kind) {
        case RvFuse::FMADD:
          break;
        case RvFuse::FMSUB:
          rs3 = builder_->CreateFNeg(rs3);
          break;
        case RvFuse::FNMSUB:
          rs1 = builder_->CreateFNeg(rs1);
          break;
        case RvFuse::FNMADD:
          rs1 = builder_->CreateFNeg(rs1);
          rs3 = builder_->CreateFNeg(rs3);
          break;
      }

      llvm::Function *intrin = llvm::Intrinsic::getOrInsertDeclaration(
          module_.get(), llvm::Intrinsic::fma, {rs1->getType()});
      res = builder_->CreateCall(intrin, {rs1, rs2, rs3});
    } else {
      llvm::Function *helper = nullptr;
      switch (kind) {
        case RvFuse::FMADD:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fmadd_s_rtz();
              break;
            case 0b010:
              helper = build_fmadd_s_rdn();
              break;
            case 0b011:
              helper = build_fmadd_s_rup();
              break;
            case 0b100:
              helper = build_fmadd_s_rmm();
              break;
          }
          break;
        case RvFuse::FMSUB:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fmsub_s_rtz();
              break;
            case 0b010:
              helper = build_fmsub_s_rdn();
              break;
            case 0b011:
              helper = build_fmsub_s_rup();
              break;
            case 0b100:
              helper = build_fmsub_s_rmm();
              break;
          }
          break;
        case RvFuse::FNMSUB:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fnmsub_s_rtz();
              break;
            case 0b010:
              helper = build_fnmsub_s_rdn();
              break;
            case 0b011:
              helper = build_fnmsub_s_rup();
              break;
            case 0b100:
              helper = build_fnmsub_s_rmm();
              break;
          }
          break;
        case RvFuse::FNMADD:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fnmadd_s_rtz();
              break;
            case 0b010:
              helper = build_fnmadd_s_rdn();
              break;
            case 0b011:
              helper = build_fnmadd_s_rup();
              break;
            case 0b100:
              helper = build_fnmadd_s_rmm();
              break;
          }
          break;
      }
      if (!helper) {
        fmt::print("Unsupported rounding mode\n");
        abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2, rs3});
    }
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmadd_s(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_s(func, instr, RvFuse::FMADD);
}

void AOTBuilder::build_fmsub_s(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_s(func, instr, RvFuse::FMSUB);
}

void AOTBuilder::build_fnmadd_s(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_s(func, instr, RvFuse::FNMADD);
}

void AOTBuilder::build_fnmsub_s(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_s(func, instr, RvFuse::FNMSUB);
}

llvm::Value *AOTBuilder::build_fsqrt_xx_rne(llvm::Value *val) {
  llvm::Function *intrin = llvm::Intrinsic::getOrInsertDeclaration(
      module_.get(), llvm::Intrinsic::sqrt, {val->getType()});
  llvm::Value *raw_res = builder_->CreateCall(intrin, {val});
  llvm::Function *canon = llvm::Intrinsic::getOrInsertDeclaration(
      module_.get(), llvm::Intrinsic::fabs, {val->getType()});
  llvm::Value *abs_res = builder_->CreateCall(canon, {raw_res});
  llvm::Value *is_nan = builder_->CreateFCmpUNO(raw_res, raw_res, "is_nan");
  return builder_->CreateSelect(is_nan, abs_res, raw_res);
}

void AOTBuilder::build_fsqrt_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = build_fsqrt_xx_rne(rs1);
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fsqrt_s_rtz();
          break;
        case 0b010:
          helper = build_fsqrt_s_rdn();
          break;
        case 0b011:
          helper = build_fsqrt_s_rup();
          break;
        case 0b100:
          helper = build_fsqrt_s_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1});
    }
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsgnj_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *sign =
        builder_->CreateAnd(rs2, builder_->getInt32(0x80000000));
    llvm::Value *mag = builder_->CreateAnd(rs1, builder_->getInt32(0x7FFFFFFF));
    llvm::Value *res = builder_->CreateOr(sign, mag);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsgnjn_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *sign = builder_->CreateAnd(builder_->CreateNot(rs2),
                                            builder_->getInt32(0x80000000));
    llvm::Value *mag = builder_->CreateAnd(rs1, builder_->getInt32(0x7FFFFFFF));
    llvm::Value *res = builder_->CreateOr(sign, mag);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsgnjx_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *sign = builder_->CreateAnd(builder_->CreateXor(rs1, rs2),
                                            builder_->getInt32(0x80000000));
    llvm::Value *mag = builder_->CreateAnd(rs1, builder_->getInt32(0x7FFFFFFF));
    llvm::Value *res = builder_->CreateOr(sign, mag);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmin_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs1_lt_rs2 = builder_->CreateFCmpULT(rs1, rs2, "rs1.lt.rs2");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs1_bits = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *rs1_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(rs1_bits, builder_->getInt32(0x80000000u)), i32_0,
        "rs1.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs1_lt_rs2;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs1_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmin.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    res = builder_->CreateSelect(nan_cond, f32_nan, res, "fmin.val");
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmax_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs2_lte_rs1 = builder_->CreateFCmpULT(rs2, rs1, "rs2.lte.rs1");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs2_bits = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *rs2_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(rs2_bits, builder_->getInt32(0x80000000u)), i32_0,
        "rs2.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs2_lte_rs1;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs2_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmax.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    res = builder_->CreateSelect(nan_cond, f32_nan, res, "fmax.val");
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_feq_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *cmp = builder_->CreateFCmpUEQ(rs1, rs2, "feq.cmp");
    llvm::Value *res = builder_->CreateZExt(cmp, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_flt_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *cmp = builder_->CreateFCmpOLT(rs1, rs2, "flt.cmp");
    llvm::Value *res = builder_->CreateZExt(cmp, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fle_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f32(warp, i, instr.rs2());
    llvm::Value *cmp = builder_->CreateFCmpOLE(rs1, rs2, "fle.cmp");
    llvm::Value *res = builder_->CreateZExt(cmp, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fclass_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *a = build_gpr_read_i32(warp, i, instr.rs1());

    llvm::Value *sign = builder_->CreateAnd(
        builder_->CreateLShr(a, builder_->getInt32(31)), builder_->getInt32(1));
    llvm::Value *exp =
        builder_->CreateAnd(builder_->CreateLShr(a, builder_->getInt32(23)),
                            builder_->getInt32(0xFF));
    llvm::Value *frac = builder_->CreateAnd(a, builder_->getInt32(0x007FFFFF));

    /* conds */
    llvm::Value *sign_b = builder_->CreateICmpNE(sign, i32_0);
    llvm::Value *not_sign_b = builder_->CreateNot(sign_b);
    llvm::Value *inf_or_nan =
        builder_->CreateICmpEQ(exp, builder_->getInt32(0xFF));
    llvm::Value *not_inf_or_nan = builder_->CreateNot(inf_or_nan);
    llvm::Value *subnorm_or_zero = builder_->CreateICmpEQ(exp, i32_0);
    llvm::Value *not_subnorm_or_zero = builder_->CreateNot(subnorm_or_zero);
    llvm::Value *frac_zero = builder_->CreateICmpEQ(frac, i32_0);
    llvm::Value *frac_non_zero = builder_->CreateNot(frac_zero);

    llvm::Value *is_nan = builder_->CreateAnd(inf_or_nan, frac_non_zero);
    llvm::Value *is_snan = builder_->CreateAnd(
        builder_->CreateICmpEQ(
            builder_->CreateAnd(a, builder_->getInt32(0x7FC00000)),
            builder_->getInt32(0x7F800000)),
        builder_->CreateICmpNE(
            builder_->CreateAnd(a, builder_->getInt32(0x003FFFFF)), i32_0));

    llvm::Value *bit0 =
        builder_->CreateAnd(builder_->CreateAnd(sign_b, inf_or_nan), frac_zero);
    llvm::Value *bit1 = builder_->CreateAnd(
        builder_->CreateAnd(sign_b, not_inf_or_nan), not_subnorm_or_zero);
    llvm::Value *bit2 = builder_->CreateAnd(
        builder_->CreateAnd(sign_b, subnorm_or_zero), frac_non_zero);
    llvm::Value *bit3 = builder_->CreateAnd(
        builder_->CreateAnd(sign_b, subnorm_or_zero), frac_zero);
    llvm::Value *bit4 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, subnorm_or_zero), frac_zero);
    llvm::Value *bit5 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, subnorm_or_zero), frac_non_zero);
    llvm::Value *bit6 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, not_inf_or_nan), not_subnorm_or_zero);
    llvm::Value *bit7 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, inf_or_nan), frac_zero);
    llvm::Value *bit8 = builder_->CreateAnd(is_nan, is_snan);
    llvm::Value *bit9 =
        builder_->CreateAnd(is_nan, builder_->CreateNot(is_snan));

    auto shift_bit = [&](llvm::Value *bit, int pos) -> llvm::Value * {
      return builder_->CreateShl(builder_->CreateZExt(bit, i32),
                                 builder_->getInt32(pos));
    };

    llvm::Value *res = shift_bit(bit0, 0);
    res = builder_->CreateOr(res, shift_bit(bit1, 1));
    res = builder_->CreateOr(res, shift_bit(bit2, 2));
    res = builder_->CreateOr(res, shift_bit(bit3, 3));
    res = builder_->CreateOr(res, shift_bit(bit4, 4));
    res = builder_->CreateOr(res, shift_bit(bit5, 5));
    res = builder_->CreateOr(res, shift_bit(bit6, 6));
    res = builder_->CreateOr(res, shift_bit(bit7, 7));
    res = builder_->CreateOr(res, shift_bit(bit8, 8));
    res = builder_->CreateOr(res, shift_bit(bit9, 9));

    build_gpr_write(warp, i, instr.rd(), builder_->CreateZExt(res, i64));
    build_pc_normal_update(warp, i);
  });
}

/* fcvt: float -> signed int */
void AOTBuilder::build_fcvt_w_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_w_s_rne();
        break;
      case 0b001:
        helper = build_fcvt_w_s_rtz();
        break;
      case 0b010:
        helper = build_fcvt_w_s_rdn();
        break;
      case 0b011:
        helper = build_fcvt_w_s_rup();
        break;
      case 0b100:
        helper = build_fcvt_w_s_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), builder_->CreateSExt(res, i64));
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_l_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_l_s_rne();
        break;
      case 0b001:
        helper = build_fcvt_l_s_rtz();
        break;
      case 0b010:
        helper = build_fcvt_l_s_rdn();
        break;
      case 0b011:
        helper = build_fcvt_l_s_rup();
        break;
      case 0b100:
        helper = build_fcvt_l_s_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_w_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_w_d_rne();
        break;
      case 0b001:
        helper = build_fcvt_w_d_rtz();
        break;
      case 0b010:
        helper = build_fcvt_w_d_rdn();
        break;
      case 0b011:
        helper = build_fcvt_w_d_rup();
        break;
      case 0b100:
        helper = build_fcvt_w_d_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), builder_->CreateSExt(res, i64));
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_l_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_l_d_rne();
        break;
      case 0b001:
        helper = build_fcvt_l_d_rtz();
        break;
      case 0b010:
        helper = build_fcvt_l_d_rdn();
        break;
      case 0b011:
        helper = build_fcvt_l_d_rup();
        break;
      case 0b100:
        helper = build_fcvt_l_d_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* fcvt: float -> unsigned int */
void AOTBuilder::build_fcvt_wu_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_wu_s_rne();
        break;
      case 0b001:
        helper = build_fcvt_wu_s_rtz();
        break;
      case 0b010:
        helper = build_fcvt_wu_s_rdn();
        break;
      case 0b011:
        helper = build_fcvt_wu_s_rup();
        break;
      case 0b100:
        helper = build_fcvt_wu_s_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), builder_->CreateZExt(res, i64));
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_lu_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_lu_s_rne();
        break;
      case 0b001:
        helper = build_fcvt_lu_s_rtz();
        break;
      case 0b010:
        helper = build_fcvt_lu_s_rdn();
        break;
      case 0b011:
        helper = build_fcvt_lu_s_rup();
        break;
      case 0b100:
        helper = build_fcvt_lu_s_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_wu_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_wu_d_rne();
        break;
      case 0b001:
        helper = build_fcvt_wu_d_rtz();
        break;
      case 0b010:
        helper = build_fcvt_wu_d_rdn();
        break;
      case 0b011:
        helper = build_fcvt_wu_d_rup();
        break;
      case 0b100:
        helper = build_fcvt_wu_d_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), builder_->CreateZExt(res, i64));
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_lu_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_lu_d_rne();
        break;
      case 0b001:
        helper = build_fcvt_lu_d_rtz();
        break;
      case 0b010:
        helper = build_fcvt_lu_d_rdn();
        break;
      case 0b011:
        helper = build_fcvt_lu_d_rup();
        break;
      case 0b100:
        helper = build_fcvt_lu_d_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* fcvt: signed int -> float */

void AOTBuilder::build_fcvt_s_w(llvm::Function *func,

                                const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_s_w_rne();
        break;
      case 0b001:
        helper = build_fcvt_s_w_rtz();
        break;
      case 0b010:
        helper = build_fcvt_s_w_rdn();
        break;
      case 0b011:
        helper = build_fcvt_s_w_rup();
        break;
      case 0b100:
        helper = build_fcvt_s_w_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_s_l(llvm::Function *func,

                                const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_s_l_rne();
        break;
      case 0b001:
        helper = build_fcvt_s_l_rtz();
        break;
      case 0b010:
        helper = build_fcvt_s_l_rdn();
        break;
      case 0b011:
        helper = build_fcvt_s_l_rup();
        break;
      case 0b100:
        helper = build_fcvt_s_l_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_d_w(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *res = builder_->CreateSIToFP(rs1, f64);
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_d_l(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_d_l_rne();
        break;
      case 0b001:
        helper = build_fcvt_d_l_rtz();
        break;
      case 0b010:
        helper = build_fcvt_d_l_rdn();
        break;
      case 0b011:
        helper = build_fcvt_d_l_rup();
        break;
      case 0b100:
        helper = build_fcvt_d_l_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* fcvt: unsigned int -> float */
void AOTBuilder::build_fcvt_s_wu(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_s_wu_rne();
        break;
      case 0b001:
        helper = build_fcvt_s_wu_rtz();
        break;
      case 0b010:
        helper = build_fcvt_s_wu_rdn();
        break;
      case 0b011:
        helper = build_fcvt_s_wu_rup();
        break;
      case 0b100:
        helper = build_fcvt_s_wu_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_s_lu(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_s_lu_rne();
        break;
      case 0b001:
        helper = build_fcvt_s_lu_rtz();
        break;
      case 0b010:
        helper = build_fcvt_s_lu_rdn();
        break;
      case 0b011:
        helper = build_fcvt_s_lu_rup();
        break;
      case 0b100:
        helper = build_fcvt_s_lu_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_d_wu(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *res = builder_->CreateUIToFP(rs1, f64);
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_d_lu(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_d_lu_rne();
        break;
      case 0b001:
        helper = build_fcvt_d_lu_rtz();
        break;
      case 0b010:
        helper = build_fcvt_d_lu_rdn();
        break;
      case 0b011:
        helper = build_fcvt_d_lu_rup();
        break;
      case 0b100:
        helper = build_fcvt_d_lu_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* fcvt: float <-> float */
void AOTBuilder::build_fcvt_s_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Function *helper = nullptr;
    switch (instr.rm()) {
      case 0b000:
      case 0b111:
        helper = build_fcvt_s_d_rne();
        break;
      case 0b001:
        helper = build_fcvt_s_d_rtz();
        break;
      case 0b010:
        helper = build_fcvt_s_d_rdn();
        break;
      case 0b011:
        helper = build_fcvt_s_d_rup();
        break;
      case 0b100:
        helper = build_fcvt_s_d_rmm();
        break;
      default:
        fmt::print("Unsupported rounding mode\n");
        abort();
    }
    llvm::Value *res = builder_->CreateCall(helper, {rs1});
    build_gpr_write_f32(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fcvt_d_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f32(warp, i, instr.rs1());
    llvm::Value *res = builder_->CreateFPExt(rs1, f64);
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

/* fma: double precision */
void AOTBuilder::build_ffuse_d(llvm::Function *func, const RVInstr &instr,
                               RvFuse kind) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *rs3 = build_gpr_read_f64(warp, i, instr.rs3());

    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      switch (kind) {
        case RvFuse::FMADD:
          break;
        case RvFuse::FMSUB:
          rs3 = builder_->CreateFNeg(rs3);
          break;
        case RvFuse::FNMSUB:
          rs1 = builder_->CreateFNeg(rs1);
          break;
        case RvFuse::FNMADD:
          rs1 = builder_->CreateFNeg(rs1);
          rs3 = builder_->CreateFNeg(rs3);
          break;
      }

      llvm::Function *intrin = llvm::Intrinsic::getOrInsertDeclaration(
          module_.get(), llvm::Intrinsic::fma, {rs1->getType()});
      res = builder_->CreateCall(intrin, {rs1, rs2, rs3});
    } else {
      llvm::Function *helper = nullptr;
      switch (kind) {
        case RvFuse::FMADD:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fmadd_d_rtz();
              break;
            case 0b010:
              helper = build_fmadd_d_rdn();
              break;
            case 0b011:
              helper = build_fmadd_d_rup();
              break;
            case 0b100:
              helper = build_fmadd_d_rmm();
              break;
          }
          break;
        case RvFuse::FMSUB:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fmsub_d_rtz();
              break;
            case 0b010:
              helper = build_fmsub_d_rdn();
              break;
            case 0b011:
              helper = build_fmsub_d_rup();
              break;
            case 0b100:
              helper = build_fmsub_d_rmm();
              break;
          }
          break;
        case RvFuse::FNMSUB:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fnmsub_d_rtz();
              break;
            case 0b010:
              helper = build_fnmsub_d_rdn();
              break;
            case 0b011:
              helper = build_fnmsub_d_rup();
              break;
            case 0b100:
              helper = build_fnmsub_d_rmm();
              break;
          }
          break;
        case RvFuse::FNMADD:
          switch (instr.rm()) {
            case 0b001:
              helper = build_fnmadd_d_rtz();
              break;
            case 0b010:
              helper = build_fnmadd_d_rdn();
              break;
            case 0b011:
              helper = build_fnmadd_d_rup();
              break;
            case 0b100:
              helper = build_fnmadd_d_rmm();
              break;
          }
          break;
      }
      if (!helper) {
        fmt::print("Unsupported rounding mode\n");
        abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2, rs3});
    }
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmadd_d(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_d(func, instr, RvFuse::FMADD);
}

void AOTBuilder::build_fmsub_d(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_d(func, instr, RvFuse::FMSUB);
}

void AOTBuilder::build_fnmadd_d(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_d(func, instr, RvFuse::FNMADD);
}

void AOTBuilder::build_fnmsub_d(llvm::Function *func, const RVInstr &instr) {
  return build_ffuse_d(func, instr, RvFuse::FNMSUB);
}

void AOTBuilder::build_fadd_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFAdd(rs1, rs2, "fadd.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fadd_d_rtz();
          break;
        case 0b010:
          helper = build_fadd_d_rdn();
          break;
        case 0b011:
          helper = build_fadd_d_rup();
          break;
        case 0b100:
          helper = build_fadd_d_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsub_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFSub(rs1, rs2, "fsub.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fsub_d_rtz();
          break;
        case 0b010:
          helper = build_fsub_d_rdn();
          break;
        case 0b011:
          helper = build_fsub_d_rup();
          break;
        case 0b100:
          helper = build_fsub_d_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmul_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFMul(rs1, rs2, "fmul.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fmul_d_rtz();
          break;
        case 0b010:
          helper = build_fmul_d_rdn();
          break;
        case 0b011:
          helper = build_fmul_d_rup();
          break;
        case 0b100:
          helper = build_fmul_d_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fdiv_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = builder_->CreateFDiv(rs1, rs2, "fdiv.res");
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fdiv_d_rtz();
          break;
        case 0b010:
          helper = build_fdiv_d_rdn();
          break;
        case 0b011:
          helper = build_fdiv_d_rup();
          break;
        case 0b100:
          helper = build_fdiv_d_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1, rs2});
    }
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsqrt_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *res;
    if (is_normal_fop(instr.rm())) {
      res = build_fsqrt_xx_rne(rs1);
    } else {
      llvm::Function *helper = nullptr;
      switch (instr.rm()) {
        case 0b001:
          helper = build_fsqrt_d_rtz();
          break;
        case 0b010:
          helper = build_fsqrt_d_rdn();
          break;
        case 0b011:
          helper = build_fsqrt_d_rup();
          break;
        case 0b100:
          helper = build_fsqrt_d_rmm();
          break;
        default:
          fmt::print("Unsupported rounding mode\n");
          abort();
      }
      res = builder_->CreateCall(helper, {rs1});
    }
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsgnj_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *sign =
        builder_->CreateAnd(rs2, builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *mag =
        builder_->CreateAnd(rs1, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    llvm::Value *res = builder_->CreateOr(sign, mag);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsgnjn_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *sign = builder_->CreateAnd(
        builder_->CreateNot(rs2), builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *mag =
        builder_->CreateAnd(rs1, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    llvm::Value *res = builder_->CreateOr(sign, mag);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsgnjx_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *sign =
        builder_->CreateAnd(builder_->CreateXor(rs1, rs2),
                            builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *mag =
        builder_->CreateAnd(rs1, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    llvm::Value *res = builder_->CreateOr(sign, mag);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmin_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs1_lt_rs2 = builder_->CreateFCmpULT(rs1, rs2, "rs1.lt.rs2");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs1_bits = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs1_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(rs1_bits,
                            builder_->getInt64(0x8000000000000000ULL)),
        i64_0, "rs1.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs1_lt_rs2;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs1_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmin.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    res = builder_->CreateSelect(nan_cond, f64_nan, res, "fmin.val");
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fmax_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs2_lte_rs1 = builder_->CreateFCmpULT(rs2, rs1, "rs2.lte.rs1");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs2_bits = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs2_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(rs2_bits,
                            builder_->getInt64(0x8000000000000000ULL)),
        i64_0, "rs2.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs2_lte_rs1;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs2_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmax.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    res = builder_->CreateSelect(nan_cond, f64_nan, res, "fmax.val");
    build_gpr_write_f64(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_feq_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *cmp = builder_->CreateFCmpUEQ(rs1, rs2, "feq.cmp");
    llvm::Value *res = builder_->CreateZExt(cmp, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_flt_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *cmp = builder_->CreateFCmpOLT(rs1, rs2, "flt.cmp");
    llvm::Value *res = builder_->CreateZExt(cmp, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fle_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read_f64(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read_f64(warp, i, instr.rs2());
    llvm::Value *cmp = builder_->CreateFCmpOLE(rs1, rs2, "fle.cmp");
    llvm::Value *res = builder_->CreateZExt(cmp, i64);
    build_gpr_write(warp, i, instr.rd(), res);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fclass_d(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *a = build_gpr_read(warp, i, instr.rs1());

    /* sign[63], exp[62:52], frac[51:0] */
    llvm::Value *sign = builder_->CreateAnd(
        builder_->CreateLShr(a, builder_->getInt64(63)), builder_->getInt64(1));
    llvm::Value *exp =
        builder_->CreateAnd(builder_->CreateLShr(a, builder_->getInt64(52)),
                            builder_->getInt64(0x7FF));
    llvm::Value *frac =
        builder_->CreateAnd(a, builder_->getInt64(0x000FFFFFFFFFFFFFULL));

    /* conds */
    llvm::Value *sign_b = builder_->CreateICmpNE(sign, i64_0);
    llvm::Value *not_sign_b = builder_->CreateNot(sign_b);
    llvm::Value *inf_or_nan =
        builder_->CreateICmpEQ(exp, builder_->getInt64(0x7FF));
    llvm::Value *not_inf_or_nan = builder_->CreateNot(inf_or_nan);
    llvm::Value *subnorm_or_zero = builder_->CreateICmpEQ(exp, i64_0);
    llvm::Value *not_subnorm_or_zero = builder_->CreateNot(subnorm_or_zero);
    llvm::Value *frac_zero = builder_->CreateICmpEQ(frac, i64_0);
    llvm::Value *frac_non_zero = builder_->CreateNot(frac_zero);

    llvm::Value *is_nan = builder_->CreateAnd(inf_or_nan, frac_non_zero);
    llvm::Value *is_snan = builder_->CreateAnd(
        builder_->CreateICmpEQ(
            builder_->CreateAnd(a, builder_->getInt64(0x7FF8000000000000ULL)),
            builder_->getInt64(0x7FF0000000000000ULL)),
        builder_->CreateICmpNE(
            builder_->CreateAnd(a, builder_->getInt64(0x0007FFFFFFFFFFFFULL)),
            i64_0));

    llvm::Value *bit_0 =
        builder_->CreateAnd(builder_->CreateAnd(sign_b, inf_or_nan), frac_zero);
    llvm::Value *bit_1 = builder_->CreateAnd(
        builder_->CreateAnd(sign_b, not_inf_or_nan), not_subnorm_or_zero);
    llvm::Value *bit_2 = builder_->CreateAnd(
        builder_->CreateAnd(sign_b, subnorm_or_zero), frac_non_zero);
    llvm::Value *bit_3 = builder_->CreateAnd(
        builder_->CreateAnd(sign_b, subnorm_or_zero), frac_zero);
    llvm::Value *bit_4 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, subnorm_or_zero), frac_zero);
    llvm::Value *bit_5 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, subnorm_or_zero), frac_non_zero);
    llvm::Value *bit_6 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, not_inf_or_nan), not_subnorm_or_zero);
    llvm::Value *bit_7 = builder_->CreateAnd(
        builder_->CreateAnd(not_sign_b, inf_or_nan), frac_zero);
    llvm::Value *bit_8 = builder_->CreateAnd(is_nan, is_snan);
    llvm::Value *bit_9 =
        builder_->CreateAnd(is_nan, builder_->CreateNot(is_snan));

    auto shift_bit = [&](llvm::Value *bit, int pos) -> llvm::Value * {
      return builder_->CreateShl(builder_->CreateZExt(bit, i32),
                                 builder_->getInt32(pos));
    };

    llvm::Value *res = shift_bit(bit_0, 0);
    res = builder_->CreateOr(res, shift_bit(bit_1, 1));
    res = builder_->CreateOr(res, shift_bit(bit_2, 2));
    res = builder_->CreateOr(res, shift_bit(bit_3, 3));
    res = builder_->CreateOr(res, shift_bit(bit_4, 4));
    res = builder_->CreateOr(res, shift_bit(bit_5, 5));
    res = builder_->CreateOr(res, shift_bit(bit_6, 6));
    res = builder_->CreateOr(res, shift_bit(bit_7, 7));
    res = builder_->CreateOr(res, shift_bit(bit_8, 8));
    res = builder_->CreateOr(res, shift_bit(bit_9, 9));

    build_gpr_write(warp, i, instr.rd(), builder_->CreateZExt(res, i64));
    build_pc_normal_update(warp, i);
  });
}

llvm::Value *AOTBuilder::get_mscratch_ptr(llvm::Value *warp) {
  return get_per_warp_csr_ptr(warp, WarpOffsets::mscratch(), "mscratch");
}

llvm::Value *AOTBuilder::build_mscratch_read(llvm::Value *warp) {
  return build_per_warp_csr_i64_read(warp, WarpOffsets::mscratch(), "mscratch");
}

void AOTBuilder::build_mscratch_write(llvm::Value *warp, llvm::Value *val) {
  build_per_warp_csr_i64_write(warp, WarpOffsets::mscratch(), "mscratch", val);
}

llvm::Value *AOTBuilder::get_fcsr_ptr(llvm::Value *warp, int thread) {
  return get_per_thread_csr_i32_ptr(warp, thread, WarpOffsets::fcsr(), "fcsr");
}

llvm::Value *AOTBuilder::build_fcsr_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i32_read(warp, thread, WarpOffsets::fcsr(),
                                       "fcsr");
}

void AOTBuilder::build_fcsr_write(llvm::Value *warp, int thread,
                                  llvm::Value *val) {
  build_per_thread_csr_i32_write(warp, thread, WarpOffsets::fcsr(), "fcsr",
                                 val);
}

llvm::Value *AOTBuilder::get_mhartid_ptr(llvm::Value *warp, int thread) {
  return get_per_thread_csr_i64_ptr(warp, thread, WarpOffsets::mhartid(),
                                    "mhartid");
}

llvm::Value *AOTBuilder::build_mhartid_read(llvm::Value *warp, int thread) {
  return build_per_thread_csr_i64_read(warp, thread, WarpOffsets::mhartid(),
                                       "mhartid");
}

void AOTBuilder::build_mhartid_write(llvm::Value *warp, int thread,
                                     llvm::Value *val) {
  build_per_thread_csr_i64_write(warp, thread, WarpOffsets::mhartid(),
                                 "mhartid", val);
}

llvm::Value *AOTBuilder::build_warp_csr_read(llvm::Value *warp, CSRField csr) {
  switch (csr) {
    case MSCRATCH:
      return build_mscratch_read(warp);
    case MEPC:
      return build_mepc_read(warp);
    case MCAUSE:
      return build_mcause_read(warp);
    case MTVAL:
      return build_mtval_read(warp);
    case MINSTRET:
      return build_minstret_read(warp);
    default:
      fmt::print("CSR not supported\n");
      abort();
  }
}

llvm::Value *AOTBuilder::build_thread_csr_read(llvm::Value *warp, int thread,
                                               CSRField csr) {
  switch (csr) {
    case MHARTID:
      return build_mhartid_read(warp, thread);
    case XLANEID:
      return builder_->getInt64(thread);
    default:
      fmt::print("CSR not supported\n");
      abort();
  }
}

void AOTBuilder::build_warp_csr_write(llvm::Value *warp, CSRField csr,
                                      llvm::Value *val) {
  switch (csr) {
    case MSCRATCH:
      build_mscratch_write(warp, val);
      break;
    case MEPC:
      build_mepc_write(warp, val);
      break;
    case MCAUSE:
      build_mcause_write(warp, val);
      break;
    case MTVAL:
      build_mtval_write(warp, val);
      break;
    default:
      fmt::print("CSR not supported\n");
      abort();
  }
}

void AOTBuilder::build_thread_csr_write(llvm::Value *warp, int thread,
                                        CSRField csr, llvm::Value *val) {
  switch (csr) {
    case MHARTID:
      build_mhartid_write(warp, thread, val);
      break;
    default:
      fmt::print("CSR not supported\n");
      abort();
  }
}

/* The loaded-code profile follows FORMOSA's lane-ordered CSR operation. A
 * shared CSR may therefore observe a previous active lane's write. Resolve
 * the CSR number here so the native block only contains the selected access. */
bool AOTBuilder::build_loaded_csr(llvm::Function *func, uint32_t word) {
  const unsigned csr = word >> 20;
  const unsigned op = (word >> 12) & 7;
  const unsigned rs1 = (word >> 15) & 31;
  const unsigned rd = (word >> 7) & 31;
  struct CsrRange {
    unsigned first, count;
    size_t offset, axis_stride, lane_stride;
  };
  constexpr CsrRange slots[] = {
      {0x340, 1, offsetof(Warp, mscratch_), 0, 0},
      {0x341, 1, offsetof(Warp, mepc_), 0, 0},
      {0x342, 1, offsetof(Warp, mcause_), 0, 0},
      {0x343, 1, offsetof(Warp, mtval_), 0, 0},
      {0xb02, 1, offsetof(Warp, instret_bias_), 0, 0},
      {0xbc0, 1, offsetof(Warp, subgroup_size_), 0, 0},
      {0xbd0, 3, offsetof(Warp, local_id_), NUM_THREADS * 8, 8},
      {0xbf0, 3, offsetof(Warp, group_id_), 8, 0},
      {0xbf4, 3, offsetof(Warp, local_size_), 8, 0},
      {0xbf8, 3, offsetof(Warp, global_offset_), 8, 0},
  };
  const CsrRange *slot = nullptr;
  for (const auto &range : slots) {
    if (csr >= range.first && csr - range.first < range.count) {
      slot = &range;
      break;
    }
  }
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *uniform = nullptr;
  const bool fp = csr >= 1 && csr <= 3;
  const unsigned fp_shift = csr == 2 ? 5 : 0;
  const unsigned fp_mask = csr == 1 ? 31 : csr == 2 ? 7 : 255;
  if (!slot && !fp) {
    switch (csr) {
      case 0xb00:  // mcycle
      case 0xc00:  // cycle
        uniform = build_minstret_read(warp);
        break;
      case 0xfc0:  // xwid
        uniform = builder_->CreateZExt(
            build_per_warp_csr_i32_read(warp, offsetof(Warp, wid_), "wid"),
            i64);
        break;
      case 0xfc2:  // xactivemask
        uniform = i64_0;
        for (int lane = 0; lane < NUM_THREADS; ++lane) {
          auto *active =
              builder_->CreateZExt(build_amask_read(warp, lane), i64);
          uniform =
              builder_->CreateOr(uniform, builder_->CreateShl(active, lane));
        }
        break;
      case 0xfe0:  // xlanes
        uniform = builder_->getInt64(NUM_THREADS);
        break;
      case 0xfd0:  // xlaneid
      case 0xf14:  // mhartid
        break;
      default:
        return false;
    }
  }
  build_for_active_threads_loop_unroll(func, [&](int lane) {
    llvm::Value *old = uniform;
    llvm::Value *ptr = nullptr;
    llvm::Value *fp_old = nullptr;
    if (slot) {
      const size_t offset = slot->offset +
                            (csr - slot->first) * slot->axis_stride +
                            lane * slot->lane_stride;
      ptr = get_per_warp_csr_ptr(warp, offset, "csr");
      old = builder_->CreateLoad(i64, ptr);
      if (csr == 0xb02)
        old = builder_->CreateAdd(old, build_minstret_read(warp));
    } else if (fp) {
      fp_old = build_fcsr_read(warp, lane);
      auto *field =
          builder_->CreateAnd(builder_->CreateLShr(fp_old, fp_shift), fp_mask);
      old = builder_->CreateZExt(field, i64);
    } else if (!uniform) {
      old = csr == 0xfd0 ? builder_->getInt64(lane)
                         : build_mhartid_read(warp, lane);
    }
    if ((slot || fp) && ((op & 3) == 1 || rs1 != 0)) {
      llvm::Value *v =
          (op & 4) ? builder_->getInt64(rs1) : build_gpr_read(warp, lane, rs1);
      if ((op & 3) == 2) v = builder_->CreateOr(old, v);
      if ((op & 3) == 3) v = builder_->CreateAnd(old, builder_->CreateNot(v));
      if (fp) {
        auto *field =
            builder_->CreateAnd(builder_->CreateTrunc(v, i32), fp_mask);
        auto *keep = builder_->CreateAnd(fp_old, ~(fp_mask << fp_shift));
        build_fcsr_write(
            warp, lane,
            builder_->CreateOr(keep, builder_->CreateShl(field, fp_shift)));
      } else {
        if (csr == 0xb02) v = builder_->CreateSub(v, build_minstret_read(warp));
        builder_->CreateStore(v, ptr);
      }
    }
    build_gpr_write(warp, lane, rd, old);
    build_pc_normal_update(warp, lane);
  });
  return true;
}

/* The original decoder assumes compiler-produced input and tolerates reserved
 * fields. A loaded compute image must raise an illegal-instruction trap for
 * reserved encodings, including graphics opcodes and FP-register operations
 * outside the Zfinx/Zdinx profile. */
static bool valid_compute_encoding(const RVInstr &inst, uint32_t word) {
  if (inst.type() == UNDEF) return false;
  const unsigned funct3 = (word >> 12) & 7;
  const unsigned funct7 = word >> 25;
  const unsigned rs2 = (word >> 20) & 31;
  switch (word & 0x7f) {
    case 0x13:  // OP-IMM: RV64 shifts have a six-bit shift amount.
      if (funct3 == 1) return (funct7 >> 1) == 0;
      if (funct3 == 5) return (funct7 >> 1) == 0 || (funct7 >> 1) == 0x10;
      break;
    case 0x1b:  // OP-IMM-32
      if (funct3 == 1) return funct7 == 0;
      if (funct3 == 5) return funct7 == 0 || funct7 == 0x20;
      break;
    case 0x33:  // OP and Zicond
      if (funct7 == 7) return funct3 == 5 || funct3 == 7;
      [[fallthrough]];
    case 0x3b:  // OP-32
      return funct7 == 0 || funct7 == 1 ||
             (funct7 == 0x20 && (funct3 == 0 || funct3 == 5));
    case 0x2f:  // AMO.W / AMO.D
      return funct3 == 2 || funct3 == 3;
    case 0x67:
      return funct3 == 0;
    case 0x73:
      return word == 0x73;  // ECALL; CSR instructions are handled separately.
    case 0x2b:
      switch (inst.type()) {
        case FSA_PRI_RESET:
          return word == 0x0200002b;
        case FSA_PRI_LOWER_N:
          return (word & 0xfc0fffff) == 0x302b;
        case FSA_PRI_RAISE_N:
          return (word & 0xfc0fffff) == 0x502b;
        case FSA_BAR:
          return word == 0x102b || word == 0x10102b;
        default:
          return false;
      }
    case 0x0b:  // Graphics unit
    case 0x07:  // LOAD-FP
    case 0x27:  // STORE-FP
      return false;
    case 0x53:
      switch (funct7 & ~1u) {
        case 0x70:
          return rs2 == 0 && funct3 == 1;  // FCLASS
        case 0x78:
          return false;  // FMV to an FP register.
        case 0x14:
          return funct3 <= 1;  // FMIN, FMAX
        case 0x2c:
          if (rs2 != 0) return false;
          break;  // FSQRT
        case 0x20:
          if (rs2 != (1u - (funct7 & 1))) return false;
          break;
      }
      [[fallthrough]];
    case 0x43:
    case 0x47:
    case 0x4b:
    case 0x4f:
      return funct3 != 5 && funct3 != 6;
  }
  return true;
}

bool AOTBuilder::build_loaded_special(llvm::Function *func, const RVInstr &inst,
                                      uint32_t word, uint64_t pc) {
  auto *warp = get_warp_ptr(func);
  const unsigned funct3 = (word >> 12) & 7;
  if ((word & 0x7f) == 0x73 && (funct3 & 3) && build_loaded_csr(func, word))
    return true;
  if ((word & 0x707f) == 0x0f) {  // FENCE
    builder_->CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
    build_for_active_threads_loop_unroll(func, [&](int lane) {
      build_pc_normal_update(warp, lane);
    });
    return true;
  }
  if ((word & 0xf800007f) == 0x2800002f && (funct3 == 2 || funct3 == 3)) {
    const unsigned width = 1u << funct3;
    auto *type = builder_->getIntNTy(width * 8);
    build_for_active_threads_loop_unroll(func, [&](int lane) {
      auto *addr = build_checked_address(func, lane,
                                         build_gpr_read(warp, lane, inst.rs1()),
                                         width, SIMTSIM_AOT_ATOMIC);
      auto *compare = builder_->CreateTruncOrBitCast(
          build_gpr_read(warp, lane, inst.rd()), type);
      auto *desired = builder_->CreateTruncOrBitCast(
          build_gpr_read(warp, lane, inst.rs2()), type);
      auto order = llvm::AtomicOrdering::SequentiallyConsistent;
      auto *pair = builder_->CreateAtomicCmpXchg(
          addr, compare, desired, llvm::Align(width), order, order);
      auto *old = builder_->CreateExtractValue(pair, 0);
      build_gpr_write(warp, lane, inst.rd(),
                      builder_->CreateSExtOrTrunc(old, i64));
      build_pc_normal_update(warp, lane);
    });
    return true;
  }
  if (valid_compute_encoding(inst, word)) return false;
  build_mcause_write(warp, builder_->getInt64(ILLEGAL_INSTRUCTION));
  build_mepc_write(warp, builder_->getInt64(pc));
  build_mtval_write(warp, builder_->getInt64(word));
  builder_->CreateRet(
      build_ret_exec_result(func, ExecResult::State::EXCEPTIONED, i64_0));
  return true;
}

/* Legacy ELF execution supports CSR reads. */
void AOTBuilder::build_csrxx(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  if (instr.csr() < CSRFIELD_CORE_END) {
    fmt::print("CSR not supported\n");
    abort();
  } else if (instr.csr() < CSRFIELD_WARP_END) {
    llvm::Value *csr_val = build_warp_csr_read(warp, instr.csr());
    build_for_active_threads_loop_unroll(func, [&](int i) {
      build_gpr_write(warp, i, instr.rd(), csr_val);
    });
  } else if (instr.csr() < CSRFIELD_THREAD_END) {
    build_for_active_threads_loop_unroll(func, [&](int i) {
      llvm::Value *csr_val = build_thread_csr_read(warp, i, instr.csr());
      build_gpr_write(warp, i, instr.rd(), csr_val);
    });
  } else {
    fmt::print("CSR not supported\n");
    abort();
  }

  build_for_active_threads_loop_unroll(func, [&](int i) {
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_csrrw(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTBuilder::build_csrrs(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTBuilder::build_csrrc(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTBuilder::build_csrrwi(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTBuilder::build_csrrsi(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTBuilder::build_csrrci(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTBuilder::build_fsa_pri_lower_n(llvm::Function *func,
                                       const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *prio_val = build_prio_read(warp, i);
    llvm::Value *rs2_const = builder_->getInt32(instr.rs2());
    prio_val = builder_->CreateSub(prio_val, rs2_const, "prio.lower");
    if (loaded_code_) {
      build_prio_write(warp, i, builder_->CreateAnd(prio_val, 0xff));
      build_pc_normal_update(warp, i);
      return;
    }
    llvm::Value *lt_0 = builder_->CreateICmpSLT(prio_val, i32_0);
    prio_val =
        builder_->CreateSelect(lt_0, i32_0, prio_val, "prio.lower.select");
    build_prio_write(warp, i, prio_val);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsa_pri_raise_n(llvm::Function *func,
                                       const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *prio_val = build_prio_read(warp, i);
    llvm::Value *rs2_const = builder_->getInt32(instr.rs2());
    prio_val = builder_->CreateAdd(prio_val, rs2_const, "prio.raise");
    if (loaded_code_) {
      build_prio_write(warp, i, builder_->CreateAnd(prio_val, 0xff));
      build_pc_normal_update(warp, i);
      return;
    }
    llvm::Value *const_6 = builder_->getInt32(6);
    llvm::Value *gt_6 = builder_->CreateICmpSGT(prio_val, const_6);
    prio_val =
        builder_->CreateSelect(gt_6, const_6, prio_val, "prio.raise.select");
    build_prio_write(warp, i, prio_val);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsa_pri_reset(llvm::Function *func,
                                     const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    build_prio_write(warp, i, i32_0);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_fsa_bar(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *i32_1 = builder_->getInt32(1);
    build_bmask_write(warp, i, i32_1);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_gfx_rop(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Function *helper =
      get_or_create_helper("aot_gfx_rop", voidt, {ptrt, i32, i32, i32});
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *pos = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *depth = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *color = build_gpr_read_i32(warp, i, instr.rs3());
    builder_->CreateCall(helper, {warp, pos, depth, color});
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_gfx_tex(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Function *helper =
      get_or_create_helper("aot_gfx_tex", i32, {ptrt, i8, i32, i32, i32});
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *u = build_gpr_read_i32(warp, i, instr.rs1());
    llvm::Value *v = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *lod = build_gpr_read_i32(warp, i, instr.rs3());
    llvm::Value *tex_id = builder_->getInt8(instr.rm());
    llvm::Value *color =
        builder_->CreateCall(helper, {warp, tex_id, u, v, lod}, "gfx.color");
    build_gpr_write(warp, i, instr.rd(),
                    builder_->CreateZExt(color, i64, "gfx.color.ext"));
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_gfx_swap(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Type *reg_t = llvm::ArrayType::get(i64, NUM_THREADS);
  llvm::Type *gpr_t = llvm::ArrayType::get(reg_t, 32);
  llvm::Type *values_t = llvm::ArrayType::get(i64, NUM_THREADS);
  llvm::Value *values = builder_->CreateAlloca(values_t, nullptr, "swap.vals");
  llvm::Value *gpr_base = builder_->CreateInBoundsGEP(
      i8, warp, builder_->getInt64(WarpOffsets::gpr()), "gpr.base");

  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *lane = build_gpr_read_i32(warp, i, instr.rs2());
    llvm::Value *value = i64_0;
    if (instr.rs1() != 0) {
      llvm::SmallVector<llvm::Value *> gpr_indices = {
          i64_0, builder_->getInt64(instr.rs1()), lane};
      llvm::Value *gpr_ptr = builder_->CreateInBoundsGEP(
          gpr_t, gpr_base, gpr_indices, "swap.src.ptr");
      value = builder_->CreateLoad(i64, gpr_ptr, "swap.src");
    }
    llvm::SmallVector<llvm::Value *> value_indices = {i64_0,
                                                      builder_->getInt64(i)};
    llvm::Value *value_ptr = builder_->CreateInBoundsGEP(
        values_t, values, value_indices, "swap.val.ptr");
    builder_->CreateStore(value, value_ptr);
  });

  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::SmallVector<llvm::Value *> value_indices = {i64_0,
                                                      builder_->getInt64(i)};
    llvm::Value *value_ptr = builder_->CreateInBoundsGEP(
        values_t, values, value_indices, "swap.val.ptr");
    llvm::Value *value = builder_->CreateLoad(i64, value_ptr, "swap.val");
    build_gpr_write(warp, i, instr.rd(), value);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_ecall(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    build_dmask_write(warp, i, builder_->getInt32(1));
    build_mcause_write(warp, builder_->getInt64(ECALL_FROM_M));
  });
}

void AOTBuilder::build_czero_eqz(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs2_eq_0 = builder_->CreateICmpEQ(rs2, i64_0, "rs2.eq.0");
    llvm::Value *val =
        builder_->CreateSelect(rs2_eq_0, i64_0, rs1, "czero.eqz.val");
    build_gpr_write(warp, i, instr.rd(), val);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_czero_neq(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());
    llvm::Value *rs2_neq_0 = builder_->CreateICmpNE(rs2, i64_0, "rs2.neq.0");
    llvm::Value *val =
        builder_->CreateSelect(rs2_neq_0, i64_0, rs1, "czero.neq.val");
    build_gpr_write(warp, i, instr.rd(), val);
    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_check_uniform_opt_return(llvm::Function *func) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Value *cmp_pc = builder_->CreateAlloca(i64, nullptr, "cmp_pc");
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *pc = build_pc_read(warp, i);
    builder_->CreateStore(pc, cmp_pc);
  });
  /* Check pc uniform for active threads */
  llvm::Value *cond = builder_->CreateAlloca(i1, nullptr, "cond");
  builder_->CreateStore(builder_->getTrue(), cond);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *pc = build_pc_read(warp, i);
    llvm::Value *target_pc = builder_->CreateLoad(i64, cmp_pc);
    llvm::Value *is_eq = builder_->CreateICmpEQ(target_pc, pc);
    llvm::Value *cond_val = builder_->CreateLoad(i1, cond);
    cond_val = builder_->CreateAnd(cond_val, is_eq);
    builder_->CreateStore(cond_val, cond);
  });
  /* If no then return from block */
  llvm::BasicBlock *retBB = llvm::BasicBlock::Create(*context_, "retBB", func);
  llvm::BasicBlock *normalBB =
      llvm::BasicBlock::Create(*context_, "normalBB", func);
  llvm::Value *cond_val = builder_->CreateLoad(i1, cond);
  builder_->CreateCondBr(cond_val, normalBB, retBB);

  /* retBB */
  builder_->SetInsertPoint(retBB);
  llvm::Value *ret_exp = llvm::UndefValue::get(exec_res_t);
  ret_exp = builder_->CreateInsertValue(
      ret_exp,
      builder_->getInt32(static_cast<int>(ExecResult::State::DIVERGED)), {0});
  ret_exp = builder_->CreateInsertValue(ret_exp, i64_0, {1});
  builder_->CreateRet(ret_exp);

  /* normalBB */
  builder_->SetInsertPoint(normalBB);
}

llvm::Value *AOTBuilder::build_dmask_check(llvm::Function *func) {
  llvm::Value *warp = get_warp_ptr(func);
  /* Check if all dmask has been set */
  llvm::Value *ones = builder_->getInt32(1);
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *b = build_dmask_read(warp, i);
    ones = builder_->CreateAnd(ones, b);
  }

  llvm::BasicBlock *expBB = llvm::BasicBlock::Create(*context_, "expBB", func);
  llvm::BasicBlock *divergeBB =
      llvm::BasicBlock::Create(*context_, "divergeBB", func);
  llvm::BasicBlock *mergeBB =
      llvm::BasicBlock::Create(*context_, "mergeBB", func);
  llvm::Value *all_done = builder_->CreateICmpNE(ones, i32_0, "all_done");
  builder_->CreateCondBr(all_done, expBB, divergeBB);

  /* expBB */
  builder_->SetInsertPoint(expBB);
  builder_->CreateBr(mergeBB);

  /* divergeBB */
  builder_->SetInsertPoint(divergeBB);
  builder_->CreateBr(mergeBB);

  /* mergeBB */
  builder_->SetInsertPoint(mergeBB);
  llvm::PHINode *state = builder_->CreatePHI(i32, 2, "state");

  state->addIncoming(
      builder_->getInt32(static_cast<int>(ExecResult::State::EXCEPTIONED)),
      expBB);
  state->addIncoming(
      builder_->getInt32(static_cast<int>(ExecResult::State::DIVERGED)),
      divergeBB);

  llvm::Value *ret = llvm::UndefValue::get(exec_res_t);
  ret = builder_->CreateInsertValue(ret, state, {0});
  return ret;
}

llvm::Value *AOTBuilder::build_bmask_check(llvm::Function *func) {
  llvm::Value *warp = get_warp_ptr(func);
  /* Check if all bmask has been set */
  llvm::Value *ones = builder_->getInt32(1);
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *b = build_bmask_read(warp, i);
    ones = builder_->CreateAnd(ones, b);
  }

  llvm::BasicBlock *barBB = llvm::BasicBlock::Create(*context_, "barBB", func);
  llvm::BasicBlock *divergeBB =
      llvm::BasicBlock::Create(*context_, "divergeBB", func);
  llvm::BasicBlock *mergeBB =
      llvm::BasicBlock::Create(*context_, "mergeBB", func);
  llvm::Value *all_bar = builder_->CreateICmpNE(ones, i32_0, "all_bar");
  builder_->CreateCondBr(all_bar, barBB, divergeBB);

  /* barBB */
  builder_->SetInsertPoint(barBB);
  builder_->CreateBr(mergeBB);

  /* divergeBB */
  builder_->SetInsertPoint(divergeBB);
  builder_->CreateBr(mergeBB);

  builder_->SetInsertPoint(mergeBB);

  llvm::PHINode *state = builder_->CreatePHI(i32, 2, "state");

  state->addIncoming(
      builder_->getInt32(static_cast<int>(ExecResult::State::BARRED)), barBB);
  state->addIncoming(
      builder_->getInt32(static_cast<int>(ExecResult::State::DIVERGED)),
      divergeBB);

  llvm::Value *ret = llvm::UndefValue::get(exec_res_t);
  ret = builder_->CreateInsertValue(ret, state, {0});

  return ret;
}

void AOTBuilder::build_amo_w(llvm::Function *func, const RVInstr &instr,
                             llvm::AtomicRMWInst::BinOp op) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());

    llvm::Value *addr =
        loaded_code_
            ? build_checked_address(func, i, rs1, 4, SIMTSIM_AOT_ATOMIC)
            : builder_->CreateGEP(i8, build_dmi_read(warp), rs1);
    llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
    llvm::Value *res_32 =
        builder_->CreateAtomicRMW(op, addr, rs2_32, llvm::Align(4),
                                  llvm::AtomicOrdering::SequentiallyConsistent);

    llvm::Value *res = builder_->CreateSExt(res_32, i64);
    build_gpr_write(warp, i, instr.rd(), res);

    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_amo_d(llvm::Function *func, const RVInstr &instr,
                             llvm::AtomicRMWInst::BinOp op) {
  llvm::Value *warp = get_warp_ptr(func);
  build_for_active_threads_loop_unroll(func, [&](int i) {
    llvm::Value *rs1 = build_gpr_read(warp, i, instr.rs1());
    llvm::Value *rs2 = build_gpr_read(warp, i, instr.rs2());

    llvm::Value *addr =
        loaded_code_
            ? build_checked_address(func, i, rs1, 8, SIMTSIM_AOT_ATOMIC)
            : builder_->CreateGEP(i8, build_dmi_read(warp), rs1);
    llvm::Value *res =
        builder_->CreateAtomicRMW(op, addr, rs2, llvm::Align(8),
                                  llvm::AtomicOrdering::SequentiallyConsistent);

    build_gpr_write(warp, i, instr.rd(), res);

    build_pc_normal_update(warp, i);
  });
}

void AOTBuilder::build_amoswap_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Xchg);
}

void AOTBuilder::build_amoadd_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Add);
}

void AOTBuilder::build_amoxor_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Xor);
}

void AOTBuilder::build_amoand_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::And);
}

void AOTBuilder::build_amoor_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Or);
}

void AOTBuilder::build_amomin_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Min);
}

void AOTBuilder::build_amomax_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Max);
}

void AOTBuilder::build_amominu_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::UMin);
}

void AOTBuilder::build_amomaxu_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::UMax);
}

void AOTBuilder::build_amoswap_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Xchg);
}

void AOTBuilder::build_amoadd_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Add);
}

void AOTBuilder::build_amoxor_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Xor);
}

void AOTBuilder::build_amoand_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::And);
}

void AOTBuilder::build_amoor_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Or);
}

void AOTBuilder::build_amomin_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Min);
}

void AOTBuilder::build_amomax_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Max);
}

void AOTBuilder::build_amominu_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::UMin);
}

void AOTBuilder::build_amomaxu_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::UMax);
}

#ifdef SIMTSIM_TRACE
void AOTBuilder::build_trace_instr(llvm::Function *func, InstrClass cls) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Function *helper =
      get_or_create_helper("aot_trace_instr", voidt, {ptrt, i32});
  builder_->CreateCall(helper,
                       {warp, builder_->getInt32(static_cast<int>(cls))});
}

void AOTBuilder::build_trace_mem(llvm::Function *func, llvm::Value *a0,
                                 llvm::Value *a1, llvm::Value *a2,
                                 llvm::Value *a3) {
  llvm::Value *warp = get_warp_ptr(func);
  llvm::Function *helper =
      get_or_create_helper("aot_trace_mem", voidt, {ptrt, i64, i64, i64, i64});
  builder_->CreateCall(helper, {warp, a0, a1, a2, a3});
}
#endif

llvm::Value *AOTBuilder::build_remap_addr(llvm::Value *warp,
                                          llvm::Value *addr) {
  llvm::Function *helper =
      get_or_create_helper("aot_remap_addr", i64, {ptrt, i64});
  return builder_->CreateCall(helper, {warp, addr}, "remap.addr");
}

void AOTBuilder::build_instr(llvm::Function *func, const RVInstr &inst) {
#ifdef SIMTSIM_TRACE
  if (inst.type() != GFX_ROP && inst.type() != GFX_TEX) {
    build_trace_instr(func, get_instr_class(inst));
  }
#endif
  switch (inst.type()) {
    case LUI:
      build_lui(func, inst);
      break;
    case AUIPC:
      build_auipc(func, inst);
      break;
    case LB:
      build_lb(func, inst);
      break;
    case LH:
      build_lh(func, inst);
      break;
    case LW:
      build_lw(func, inst);
      break;
    case LBU:
      build_lbu(func, inst);
      break;
    case LHU:
      build_lhu(func, inst);
      break;
    case SB:
      build_sb(func, inst);
      break;
    case SH:
      build_sh(func, inst);
      break;
    case SW:
      build_sw(func, inst);
      break;
    case ADDI:
      build_addi(func, inst);
      break;
    case SLTI:
      build_slti(func, inst);
      break;
    case SLTIU:
      build_sltiu(func, inst);
      break;
    case XORI:
      build_xori(func, inst);
      break;
    case ORI:
      build_ori(func, inst);
      break;
    case ANDI:
      build_andi(func, inst);
      break;
    case SLLI:
      build_slli(func, inst);
      break;
    case SRLI:
      build_srli(func, inst);
      break;
    case SRAI:
      build_srai(func, inst);
      break;
    case ADD:
      build_add(func, inst);
      break;
    case SUB:
      build_sub(func, inst);
      break;
    case SLL:
      build_sll(func, inst);
      break;
    case SLT:
      build_slt(func, inst);
      break;
    case SLTU:
      build_sltu(func, inst);
      break;
    case XOR:
      build_xor(func, inst);
      break;
    case SRL:
      build_srl(func, inst);
      break;
    case SRA:
      build_sra(func, inst);
      break;
    case OR:
      build_or(func, inst);
      break;
    case AND:
      build_and(func, inst);
      break;
    case CSRRW:
      build_csrrw(func, inst);
      break;
    case CSRRS:
      build_csrrs(func, inst);
      break;
    case CSRRC:
      build_csrrc(func, inst);
      break;
    case CSRRWI:
      build_csrrwi(func, inst);
      break;
    case CSRRSI:
      build_csrrsi(func, inst);
      break;
    case CSRRCI:
      build_csrrci(func, inst);
      break;
    case MUL:
      build_mul(func, inst);
      break;
    case MULH:
      build_mulh(func, inst);
      break;
    case MULHSU:
      build_mulhsu(func, inst);
      break;
    case MULHU:
      build_mulhu(func, inst);
      break;
    case DIV:
      build_div(func, inst);
      break;
    case DIVU:
      build_divu(func, inst);
      break;
    case REM:
      build_rem(func, inst);
      break;
    case REMU:
      build_remu(func, inst);
      break;
    case LWU:
      build_lwu(func, inst);
      break;
    case LD:
      build_ld(func, inst);
      break;
    case SD:
      build_sd(func, inst);
      break;
    case ADDIW:
      build_addiw(func, inst);
      break;
    case SLLIW:
      build_slliw(func, inst);
      break;
    case SRLIW:
      build_srliw(func, inst);
      break;
    case SRAIW:
      build_sraiw(func, inst);
      break;
    case ADDW:
      build_addw(func, inst);
      break;
    case SUBW:
      build_subw(func, inst);
      break;
    case SLLW:
      build_sllw(func, inst);
      break;
    case SRLW:
      build_srlw(func, inst);
      break;
    case SRAW:
      build_sraw(func, inst);
      break;
    case MULW:
      build_mulw(func, inst);
      break;
    case DIVW:
      build_divw(func, inst);
      break;
    case DIVUW:
      build_divuw(func, inst);
      break;
    case REMW:
      build_remw(func, inst);
      break;
    case REMUW:
      build_remuw(func, inst);
      break;
    case FMADD_S:
      build_fmadd_s(func, inst);
      break;
    case FMSUB_S:
      build_fmsub_s(func, inst);
      break;
    case FNMADD_S:
      build_fnmadd_s(func, inst);
      break;
    case FNMSUB_S:
      build_fnmsub_s(func, inst);
      break;
    case FADD_S:
      build_fadd_s(func, inst);
      break;
    case FSUB_S:
      build_fsub_s(func, inst);
      break;
    case FMUL_S:
      build_fmul_s(func, inst);
      break;
    case FDIV_S:
      build_fdiv_s(func, inst);
      break;
    case FSQRT_S:
      build_fsqrt_s(func, inst);
      break;
    case FSGNJ_S:
      build_fsgnj_s(func, inst);
      break;
    case FSGNJN_S:
      build_fsgnjn_s(func, inst);
      break;
    case FSGNJX_S:
      build_fsgnjx_s(func, inst);
      break;
    case FMIN_S:
      build_fmin_s(func, inst);
      break;
    case FMAX_S:
      build_fmax_s(func, inst);
      break;
    case FCVT_W_S:
      build_fcvt_w_s(func, inst);
      break;
    case FCVT_WU_S:
      build_fcvt_wu_s(func, inst);
      break;
    case FEQ_S:
      build_feq_s(func, inst);
      break;
    case FLT_S:
      build_flt_s(func, inst);
      break;
    case FLE_S:
      build_fle_s(func, inst);
      break;
    case FCLASS_S:
      build_fclass_s(func, inst);
      break;
    case FCVT_S_W:
      build_fcvt_s_w(func, inst);
      break;
    case FCVT_S_WU:
      build_fcvt_s_wu(func, inst);
      break;
    case FCVT_L_S:
      build_fcvt_l_s(func, inst);
      break;
    case FCVT_LU_S:
      build_fcvt_lu_s(func, inst);
      break;
    case FCVT_S_L:
      build_fcvt_s_l(func, inst);
      break;
    case FCVT_S_LU:
      build_fcvt_s_lu(func, inst);
      break;
    case FMADD_D:
      build_fmadd_d(func, inst);
      break;
    case FMSUB_D:
      build_fmsub_d(func, inst);
      break;
    case FNMSUB_D:
      build_fnmsub_d(func, inst);
      break;
    case FNMADD_D:
      build_fnmadd_d(func, inst);
      break;
    case FADD_D:
      build_fadd_d(func, inst);
      break;
    case FSUB_D:
      build_fsub_d(func, inst);
      break;
    case FMUL_D:
      build_fmul_d(func, inst);
      break;
    case FDIV_D:
      build_fdiv_d(func, inst);
      break;
    case FSQRT_D:
      build_fsqrt_d(func, inst);
      break;
    case FSGNJ_D:
      build_fsgnj_d(func, inst);
      break;
    case FSGNJN_D:
      build_fsgnjn_d(func, inst);
      break;
    case FSGNJX_D:
      build_fsgnjx_d(func, inst);
      break;
    case FMIN_D:
      build_fmin_d(func, inst);
      break;
    case FMAX_D:
      build_fmax_d(func, inst);
      break;
    case FCVT_S_D:
      build_fcvt_s_d(func, inst);
      break;
    case FCVT_D_S:
      build_fcvt_d_s(func, inst);
      break;
    case FEQ_D:
      build_feq_d(func, inst);
      break;
    case FLT_D:
      build_flt_d(func, inst);
      break;
    case FLE_D:
      build_fle_d(func, inst);
      break;
    case FCLASS_D:
      build_fclass_d(func, inst);
      break;
    case FCVT_W_D:
      build_fcvt_w_d(func, inst);
      break;
    case FCVT_WU_D:
      build_fcvt_wu_d(func, inst);
      break;
    case FCVT_D_W:
      build_fcvt_d_w(func, inst);
      break;
    case FCVT_D_WU:
      build_fcvt_d_wu(func, inst);
      break;
    case FCVT_L_D:
      build_fcvt_l_d(func, inst);
      break;
    case FCVT_LU_D:
      build_fcvt_lu_d(func, inst);
      break;
    case FCVT_D_L:
      build_fcvt_d_l(func, inst);
      break;
    case FCVT_D_LU:
      build_fcvt_d_lu(func, inst);
      break;
    case CZERO_EQZ:
      build_czero_eqz(func, inst);
      break;
    case CZERO_NEQ:
      build_czero_neq(func, inst);
      break;
    case AMOSWAP_W:
      build_amoswap_w(func, inst);
      break;
    case AMOADD_W:
      build_amoadd_w(func, inst);
      break;
    case AMOXOR_W:
      build_amoxor_w(func, inst);
      break;
    case AMOAND_W:
      build_amoand_w(func, inst);
      break;
    case AMOOR_W:
      build_amoor_w(func, inst);
      break;
    case AMOMIN_W:
      build_amomin_w(func, inst);
      break;
    case AMOMAX_W:
      build_amomax_w(func, inst);
      break;
    case AMOMINU_W:
      build_amominu_w(func, inst);
      break;
    case AMOMAXU_W:
      build_amomaxu_w(func, inst);
      break;
    case AMOSWAP_D:
      build_amoswap_d(func, inst);
      break;
    case AMOADD_D:
      build_amoadd_d(func, inst);
      break;
    case AMOXOR_D:
      build_amoxor_d(func, inst);
      break;
    case AMOAND_D:
      build_amoand_d(func, inst);
      break;
    case AMOOR_D:
      build_amoor_d(func, inst);
      break;
    case AMOMIN_D:
      build_amomin_d(func, inst);
      break;
    case AMOMAX_D:
      build_amomax_d(func, inst);
      break;
    case AMOMINU_D:
      build_amominu_d(func, inst);
      break;
    case AMOMAXU_D:
      build_amomaxu_d(func, inst);
      break;
    case FSA_PRI_RAISE_N:
      build_fsa_pri_raise_n(func, inst);
      break;
    case FSA_PRI_LOWER_N:
      build_fsa_pri_lower_n(func, inst);
      break;
    case FSA_PRI_RESET:
      build_fsa_pri_reset(func, inst);
      break;
    case GFX_ROP:
      build_gfx_rop(func, inst);
      break;
    case GFX_TEX:
      build_gfx_tex(func, inst);
      break;
    case FSA_SWAP:
      build_gfx_swap(func, inst);
      break;
    default:
      fmt::print("Unsupported instruction type {}\n",
                 static_cast<int>(inst.type()));
      abort();
  }
}

llvm::BasicBlock *AOTBuilder::build_uniform_br_cond_jump(llvm::Function *func,
                                                         llvm::Value *cond,
                                                         uint64_t pc) {
  llvm::BasicBlock *NTBB = llvm::BasicBlock::Create(
      *context_, fmt::format("br_{:x}_NTBB", pc), func);
  llvm::BasicBlock *TBB =
      llvm::BasicBlock::Create(*context_, fmt::format("br_{:x}_TBB", pc), func);
  builder_->CreateCondBr(cond, TBB, NTBB);
  builder_->SetInsertPoint(NTBB);
  return TBB;
}

llvm::BasicBlock *AOTBuilder::build_uniform_uncond_jump(llvm::Function *func,
                                                        uint64_t pc) {
  llvm::BasicBlock *TBB =
      llvm::BasicBlock::Create(*context_, fmt::format("j_{:x}_TBB", pc), func);
  builder_->CreateBr(TBB);
  builder_->SetInsertPoint(TBB);
  return TBB;
}

void AOTBuilder::build_block_call(llvm::BasicBlock *BB, llvm::Function *func,
                                  llvm::Value *warp) {
  llvm::IRBuilder<>::InsertPointGuard guard(*builder_);
  builder_->SetInsertPoint(BB);
  llvm::Value *ret = builder_->CreateCall(func, {warp});
  builder_->CreateRet(ret);
}

std::unique_ptr<llvm::IRBuilder<>::InsertPointGuard>
AOTBuilder::insert_point_guard() {
  return std::make_unique<llvm::IRBuilder<>::InsertPointGuard>(*builder_);
}

std::string AOTBuilder::dump_module() const {
  std::string res;
  llvm::raw_string_ostream OS(res);
  module_->print(OS, nullptr);
  return res;
}

std::unique_ptr<llvm::TargetMachine> AOTBuilder::get_target_machine() {
  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  llvm::InitializeNativeTargetAsmParser();

  auto jtmb = llvm::cantFail(llvm::orc::JITTargetMachineBuilder::detectHost());
  auto tm = llvm::cantFail(jtmb.createTargetMachine());
  return tm;
}

static void optimize(llvm::Module &module, llvm::TargetMachine &target,
                     llvm::OptimizationLevel level) {
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  module.setDataLayout(target.createDataLayout());
  llvm::PassBuilder PB(&target);

  /* Register all analyses */
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);

  PB.buildPerModuleDefaultPipeline(level).run(module, MAM);
}

void AOTBuilder::optimize_module() {
  optimize(*module_, *get_target_machine(), llvm::OptimizationLevel::O3);
}

AOTBuilder::InstType AOTBuilder::is_terminate(InstrType type) {
  switch (type) {
    default:
      return InstType::NORMAL;
    case JAL:
    case BEQ:
    case BNE:
    case BLT:
    case BGE:
    case BLTU:
    case BGEU:
      return InstType::TERMINATOR_WITH_TARGET;
    case ECALL:
    case EBREAK:
    case FSA_BAR:
    case JALR:
      return InstType::TERMINATOR;
  }
}

uint64_t AOTBuilder::get_branch_target(const RVInstr &inst, uint64_t pc) {
  switch (inst.type()) {
    default:
      fmt::print(
          "Non-terminating-with-target instruction should not go here\n");
      __builtin_unreachable();
    case JAL:
    case BEQ:
    case BNE:
    case BLT:
    case BGE:
    case BLTU:
    case BGEU:
      return pc + inst.simm();
  }
}

std::string AOTBuilder::func_name(uint64_t pc) {
  return fmt::format("pc_{:x}_entry", pc);
}

void AOTBuilder::terminator_with_target_uncond(llvm::Function *func,
                                               const RVInstr &inst,
                                               uint64_t pc) {
#ifdef SIMTSIM_TRACE
  build_trace_instr(func, get_instr_class(inst));
#endif
  build_jal(func, inst);
  uint64_t taken_addr = get_branch_target(inst, pc);
  llvm::BasicBlock *TBB = build_uniform_uncond_jump(func, pc);
  auto target_it = func_cache_.find(taken_addr);
  if (target_it == func_cache_.end()) {
    block_queue_.push(taken_addr);
    unlinked_BB_.push_back({taken_addr, TBB, get_warp_ptr(func)});
    return;
  }
  build_block_call(TBB, target_it->second, get_warp_ptr(func));
}

llvm::Value *AOTBuilder::build_branch(llvm::Function *func,
                                      const RVInstr &inst) {
  switch (inst.type()) {
    case BEQ:
      return build_beq(func, inst);
    case BNE:
      return build_bne(func, inst);
    case BLT:
      return build_blt(func, inst);
    case BGE:
      return build_bge(func, inst);
    case BLTU:
      return build_bltu(func, inst);
    case BGEU:
      return build_bgeu(func, inst);
    default:
      fmt::print("Unsupported terminator with target type\n");
      abort();
  }
}

void AOTBuilder::terminator_with_target_cond(llvm::Function *func,
                                             const RVInstr &inst, uint64_t pc) {
#ifdef SIMTSIM_TRACE
  build_trace_instr(func, get_instr_class(inst));
#endif
  llvm::Value *cond = build_branch(func, inst);
  build_check_uniform_opt_return(func);
  uint64_t taken_addr = get_branch_target(inst, pc);
  uint64_t not_taken_addr = pc + 4;
  llvm::BasicBlock *TBB = build_uniform_br_cond_jump(func, cond, pc + 4);

  auto fall_it = func_cache_.find(not_taken_addr);
  if (fall_it == func_cache_.end()) {
    block_queue_.push(not_taken_addr);
  }

  auto target_it = func_cache_.find(taken_addr);
  if (target_it == func_cache_.end()) {
    block_queue_.push(taken_addr);
    unlinked_BB_.push_back({taken_addr, TBB, get_warp_ptr(func)});
    return;
  }

  auto guard = insert_point_guard();
  build_block_call(TBB, target_it->second, get_warp_ptr(func));
  guard.reset();
}

void AOTBuilder::terminator(llvm::Function *func, const RVInstr &inst) {
#ifdef SIMTSIM_TRACE
  build_trace_instr(func, get_instr_class(inst));
#endif
  llvm::Value *ret = nullptr;
  switch (inst.type()) {
    case ECALL:
      build_ecall(func, inst);
      ret = build_dmask_check(func);
      break;
    case FSA_BAR:
      build_fsa_bar(func, inst);
      ret = build_bmask_check(func);
      break;
    case JALR:
      ret = build_jalr(func, inst);
      break;
    default:
      fmt::print("Unsupported terminator type\n");
      abort();
  }
  build_end_aot(func, ret);
}

void AOTBuilder::compile_block(const ExecSection &sec, uint64_t offset) {
  uint32_t start_check = *reinterpret_cast<const uint32_t *>(&sec.data[offset]);
  if (start_check == 0) {
    return;
  }

  RVInstr inst;
  int terminated = false;
  llvm::Function *func = build_start_aot(func_name(sec.addr + offset));
  func_cache_[sec.addr + offset] = func;

  while (offset < sec.size) {
    uint32_t pc = sec.addr + offset;
    uint32_t word = *reinterpret_cast<const uint32_t *>(&sec.data[offset]);
    decode(&inst, word);
    switch (is_terminate(inst.type())) {
      case InstType::NORMAL:
        build_instr(func, inst);
        break;
      case InstType::TERMINATOR_WITH_TARGET:
        if (inst.type() == JAL) {
          terminator_with_target_uncond(func, inst, pc);
          terminated = true;
        } else {
          terminator_with_target_cond(func, inst, pc);
        }
        break;
      case InstType::TERMINATOR:
        terminator(func, inst);
        terminated = true;
        break;
    }

    offset += 4;

    if (terminated) {
      break;
    }
  }

  if (offset < sec.size) {
    block_queue_.push(sec.addr + offset);
  }
}

void AOTBuilder::translate(const std::vector<ExecSection> &sections) {
  for (const auto &sec : sections) {
    block_queue_.push(sec.addr);
    while (!block_queue_.empty()) {
      uint64_t pc = block_queue_.front();
      block_queue_.pop();
      if (func_cache_.count(pc)) {
        continue;
      }
      compile_block(sec, pc);
    }
  }

  for (const auto &[pc, BB, warp] : unlinked_BB_) {
    auto func_it = func_cache_.find(pc);
    assert(func_it != func_cache_.end());
    build_block_call(BB, func_it->second, warp);
  }

  verify_module();
}

void AOTBuilder::build_join_check(llvm::Function *func, uint64_t pc) {
  auto *join = build_per_warp_csr_i64_read(get_warp_ptr(func),
                                           offsetof(Warp, join_pc_), "join.pc");
  auto *resume = llvm::BasicBlock::Create(*context_, "join", func);
  auto *next = llvm::BasicBlock::Create(*context_, "continue", func);
  builder_->CreateCondBr(builder_->CreateICmpEQ(join, builder_->getInt64(pc)),
                         resume, next);
  builder_->SetInsertPoint(resume);
  builder_->CreateRet(
      build_ret_exec_result(func, ExecResult::State::DIVERGED, i64_0));
  builder_->SetInsertPoint(next);
}

void AOTBuilder::build_target_alignment_check(llvm::Function *func,
                                              uint64_t pc) {
  auto *warp = get_warp_ptr(func);
  for (int lane = 0; lane < NUM_THREADS; ++lane) {
    auto *active = builder_->CreateICmpNE(build_amask_read(warp, lane), i32_0);
    auto *target = build_pc_read(warp, lane);
    auto *misaligned =
        builder_->CreateICmpNE(builder_->CreateAnd(target, 3), i64_0);
    auto *trap = llvm::BasicBlock::Create(*context_, "bad.target", func);
    auto *next = llvm::BasicBlock::Create(*context_, "target.ok", func);
    builder_->CreateCondBr(builder_->CreateAnd(active, misaligned), trap, next);
    builder_->SetInsertPoint(trap);
    build_mcause_write(warp,
                       builder_->getInt64(INSTRUCTION_ADDRESS_MISALIGNED));
    build_mepc_write(warp, builder_->getInt64(pc));
    build_mtval_write(warp, target);
    builder_->CreateRet(
        build_ret_exec_result(func, ExecResult::State::EXCEPTIONED, i64_0));
    builder_->SetInsertPoint(next);
  }
}

llvm::Expected<AOTFunc> AOTBuilder::compile_loaded_block(
    llvm::orc::LLJIT &jit, llvm::TargetMachine &target, uint64_t start,
    llvm::function_ref<bool(uint64_t, uint32_t &)> fetch, bool &warp_barrier) {
  loaded_code_ = true;
  const std::string name = func_name(start);
  auto *func = build_start_aot(name);
  auto *warp = get_warp_ptr(func);
  // Bound compilation latency for long straight-line programs. The next
  // instruction is a valid entry, even in the middle of a previous block.
  constexpr unsigned max_instructions = 64;
  for (unsigned n = 0; n < max_instructions; ++n) {
    uint64_t pc = start + n * 4;
    uint32_t word;
    if (!fetch(pc, word)) break;
    if (n) build_join_check(func, pc);
    build_minstret_write(warp, builder_->CreateAdd(build_minstret_read(warp),
                                                   builder_->getInt64(1)));
    RVInstr inst{};
    decode(&inst, word);
    if (build_loaded_special(func, inst, word, pc)) {
      if (builder_->GetInsertBlock()->getTerminator()) break;
      continue;
    }
    const auto type = inst.type();
    if (type == JALR ||
        is_terminate(type) == InstType::TERMINATOR_WITH_TARGET) {
      if (type == JALR) {
        build_jalr(func, inst);
      } else if (type == JAL) {
        build_jal(func, inst);
      } else {
        build_branch(func, inst);
      }
      if (type == JALR || (inst.simm() & 3))
        build_target_alignment_check(func, pc);
      break;
    }
    if (type == ECALL || type == FSA_BAR) {
      warp_barrier = type == FSA_BAR && (word >> 20) == 1;
      terminator(func, inst);
      break;
    }
    build_instr(func, inst);
    if (type == FSA_PRI_RAISE_N || type == FSA_PRI_LOWER_N ||
        type == FSA_PRI_RESET)
      break;
  }
  if (!builder_->GetInsertBlock()->getTerminator()) {
    builder_->CreateRet(
        build_ret_exec_result(func, ExecResult::State::DIVERGED, i64_0));
  }
  module_->setTargetTriple(jit.getTargetTriple().str());
  if (llvm::verifyModule(*module_, &llvm::errs())) {
    return llvm::createStringError("invalid translated SIMTSim block");
  }
  optimize(*module_, target, llvm::OptimizationLevel::O2);
  builder_.reset();
  if (auto err = jit.addIRModule({take_module(), take_context()})) return err;
  auto symbol = jit.lookup(name);
  if (!symbol) return symbol.takeError();
  return symbol->toPtr<AOTFunc>();
}

void AOTBuilder::finalize() {
  unopt_ir_ = dump_module();
  optimize_module();
  opt_ir_ = dump_module();

  auto mod = take_module();
  auto context = take_context();

  auto jtmb = llvm::cantFail(llvm::orc::JITTargetMachineBuilder::detectHost());
  jtmb.setCodeGenOptLevel(llvm::CodeGenOptLevel::Aggressive);

  jit_ = llvm::cantFail(llvm::orc::LLJITBuilder()
                            .setJITTargetMachineBuilder(std::move(jtmb))
                            .create());

  llvm::orc::JITDylib &MainJD = jit_->getMainJITDylib();
  const llvm::DataLayout &DL = jit_->getDataLayout();
  register_aot_helpers(*jit_);
  MainJD.addGenerator(llvm::cantFail(
      llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
          DL.getGlobalPrefix())));

  llvm::orc::ThreadSafeModule tsm(std::move(mod), std::move(context));
  llvm::cantFail(jit_->addIRModule(std::move(tsm)));

  for (const auto &[pc, _] : func_cache_) {
    auto name = func_name(pc);
    auto sym = llvm::cantFail(jit_->lookup(name));
    aot_cache_[pc] = sym.toPtr<AOTFunc>();
  }
}

const AOTCache &AOTBuilder::get_aot_cache() const { return aot_cache_; }

const std::string &AOTBuilder::get_opt_ir() const { return opt_ir_; }

const std::string &AOTBuilder::get_unopt_ir() const { return unopt_ir_; }
