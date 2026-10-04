#include "riscv_aot_simd.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "aot_helper_registry.h"
#include "decode.h"
#include "execute_simd.h"
#include "fmt/core.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicsX86.h"
#include "llvm/IR/LegacyPassManager.h"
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
#include "simt.h"
#include "trace.h"

#ifdef SIMTSIM_TRACE
/* The SIMD lowering keeps the active mask inside the VectorRegister, therefore
   the probes receive it explicitly instead of reading it back from the warp. */
extern "C" void aot_simd_trace_instr(Warp *w, int cls, uint64_t amask) {
  int lane_count = 0;
  for (int i = 0; i < NUM_THREADS; i++) {
    if ((amask >> i) & 1) {
      lane_count++;
    }
  }
  w->trace_instr(static_cast<InstrClass>(cls), lane_count);
}

extern "C" void aot_simd_trace_mem(Warp *w, uint64_t amask,
                                   const uint64_t *addrs) {
  int lane_count = 0;
  int num_cacheline = 0;
  for (int i = 0; i < NUM_THREADS; i++) {
    if ((amask >> i) & 1) {
      lane_count++;
    }
  }
  for (int i = 0; i < NUM_THREADS; i++) {
    if (!((amask >> i) & 1)) {
      continue;
    }
    bool seen = false;
    for (int j = 0; j < i; j++) {
      if (!((amask >> j) & 1)) {
        continue;
      }
      if (trace_cacheline(addrs[i]) == trace_cacheline(addrs[j])) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      num_cacheline++;
    }
  }
  w->trace_mem(lane_count, num_cacheline);
}
#endif

AOTSIMDBuilder::AOTSIMDBuilder(bool sremap) : sremap_(sremap) {
  context_ = std::make_unique<llvm::LLVMContext>();
  module_ = std::make_unique<llvm::Module>("AOTSIMD", *context_);
  builder_ = std::make_unique<llvm::IRBuilder<>>(*context_);

  llvm::LLVMContext &ctx = *context_;
  voidt = llvm::Type::getVoidTy(ctx);
  i1 = llvm::Type::getInt1Ty(ctx);
  iw = llvm::Type::getIntNTy(ctx, NUM_THREADS);
  maskt = llvm::Type::getIntNTy(ctx, sizeof(vmask_t) * 8);
  i8 = llvm::Type::getInt8Ty(ctx);
  i16 = llvm::Type::getInt16Ty(ctx);
  i32 = llvm::Type::getInt32Ty(ctx);
  i64 = llvm::Type::getInt64Ty(ctx);
  f16 = llvm::Type::getHalfTy(ctx);
  f32 = llvm::Type::getFloatTy(ctx);
  f64 = llvm::Type::getDoubleTy(ctx);
  ptrt = llvm::PointerType::getUnqual(ctx);
  exec_res_t = llvm::StructType::create(ctx, "ExecResult");

  vwi1 = llvm::FixedVectorType::get(i1, NUM_THREADS);
  vwi8 = llvm::FixedVectorType::get(i8, NUM_THREADS);
  vwi16 = llvm::FixedVectorType::get(i16, NUM_THREADS);
  vwi32 = llvm::FixedVectorType::get(i32, NUM_THREADS);
  vwi64 = llvm::FixedVectorType::get(i64, NUM_THREADS);
  vwf32 = llvm::FixedVectorType::get(f32, NUM_THREADS);
  vwf64 = llvm::FixedVectorType::get(f64, NUM_THREADS);
  vwptrt = llvm::FixedVectorType::get(ptrt, NUM_THREADS);

  i8_0 = builder_->getInt8(0);
  i16_0 = builder_->getInt16(0);
  i32_0 = builder_->getInt32(0);
  i64_0 = builder_->getInt64(0);
  i64_1 = builder_->getInt64(1);

  f32_0 = llvm::ConstantFP::get(llvm::Type::getFloatTy(*context_), 0.0);
  f64_0 = llvm::ConstantFP::get(llvm::Type::getDoubleTy(*context_), 0.0);
  f32_1 = llvm::ConstantFP::get(llvm::Type::getFloatTy(*context_), 1.0);
  f64_1 = llvm::ConstantFP::get(llvm::Type::getDoubleTy(*context_), 1.0);
  f32_nan = llvm::ConstantFP::getNaN(llvm::Type::getFloatTy(*context_));
  f64_nan = llvm::ConstantFP::getNaN(llvm::Type::getDoubleTy(*context_));
  llvm::Constant *f32_nan_const = llvm::cast<llvm::Constant>(f32_nan);
  llvm::Constant *f64_nan_const = llvm::cast<llvm::Constant>(f64_nan);
  llvm::Constant *f32_0_const = llvm::cast<llvm::Constant>(f32_0);
  llvm::Constant *f64_0_const = llvm::cast<llvm::Constant>(f64_0);
  llvm::Constant *f32_1_const = llvm::cast<llvm::Constant>(f32_1);
  llvm::Constant *f64_1_const = llvm::cast<llvm::Constant>(f64_1);
  llvm::Constant *i64_0_const = llvm::cast<llvm::Constant>(i64_0);
  llvm::Constant *i64_1_const = llvm::cast<llvm::Constant>(i64_1);

  vwf32_nan =
      llvm::ConstantVector::getSplat(vwf32->getElementCount(), f32_nan_const);
  vwf64_nan =
      llvm::ConstantVector::getSplat(vwf64->getElementCount(), f64_nan_const);
  vwf32_0 =
      llvm::ConstantVector::getSplat(vwf32->getElementCount(), f32_0_const);
  vwf64_0 =
      llvm::ConstantVector::getSplat(vwf64->getElementCount(), f64_0_const);
  vwf32_1 =
      llvm::ConstantVector::getSplat(vwf32->getElementCount(), f32_1_const);
  vwf64_1 =
      llvm::ConstantVector::getSplat(vwf64->getElementCount(), f64_1_const);
  vwi64_0 =
      llvm::ConstantVector::getSplat(vwi64->getElementCount(), i64_0_const);
  vwi64_1 =
      llvm::ConstantVector::getSplat(vwi64->getElementCount(), i64_1_const);

  reinterpret_cast<llvm::StructType *>(exec_res_t)->setBody({i32});

  llvm::InitializeNativeTarget();
  llvm::InitializeNativeTargetAsmPrinter();
  llvm::InitializeNativeTargetAsmParser();
}

size_t AOTSIMDBuilder::VRegOffsets::mscratch() {
  return offsetof(VectorRegister, mscratch_);
}

size_t AOTSIMDBuilder::VRegOffsets::mepc() {
  return offsetof(VectorRegister, mepc_);
}

size_t AOTSIMDBuilder::VRegOffsets::mcause() {
  return offsetof(VectorRegister, mcause_);
}

size_t AOTSIMDBuilder::VRegOffsets::mtval() {
  return offsetof(VectorRegister, mtval_);
}

size_t AOTSIMDBuilder::VRegOffsets::fcsr() {
  return offsetof(VectorRegister, fcsr_);
}

size_t AOTSIMDBuilder::VRegOffsets::prio() {
  return offsetof(VectorRegister, prio_);
}

size_t AOTSIMDBuilder::VRegOffsets::mhartid() {
  return offsetof(VectorRegister, mhartid_);
}

size_t AOTSIMDBuilder::VRegOffsets::pc() {
  return offsetof(VectorRegister, pc_);
}

size_t AOTSIMDBuilder::VRegOffsets::amask() {
  return offsetof(VectorRegister, amask_);
}

size_t AOTSIMDBuilder::VRegOffsets::bmask() {
  return offsetof(VectorRegister, bmask_);
}

size_t AOTSIMDBuilder::VRegOffsets::dmask() {
  return offsetof(VectorRegister, dmask_);
}

size_t AOTSIMDBuilder::VRegOffsets::gpr() {
  return offsetof(VectorRegister, gpr_);
}

size_t AOTSIMDBuilder::VRegOffsets::dmi() {
  return offsetof(VectorRegister, dmi_);
}

size_t AOTSIMDBuilder::VRegOffsets::mem_if() {
  return offsetof(VectorRegister, mem_if_);
}

size_t AOTSIMDBuilder::VRegOffsets::remapper() {
  return offsetof(VectorRegister, remapper_);
}

size_t AOTSIMDBuilder::VRegOffsets::warp() {
  return offsetof(VectorRegister, warp_);
}

llvm::Function *AOTSIMDBuilder::build_start_aot(const std::string &func_name) {
  /* AOTSIMDBlock entry: func(VectorRegister&) */
  std::vector<llvm::Type *> args = {ptrt};
  llvm::FunctionType *ft = llvm::FunctionType::get(exec_res_t, args, false);
  llvm::Function *func = llvm::Function::Create(
      ft, llvm::Function::ExternalLinkage, func_name, *module_);
  llvm::BasicBlock *entry =
      llvm::BasicBlock::Create(*context_, "block_entry", func);
  func->getArg(0)->setName("vreg_ptr");
  /* For constrained fp operations */
  func->addFnAttr(llvm::Attribute::StrictFP);
  builder_->SetInsertPoint(entry);
  reset_mxcsr_state();
  gpr_ssa_.fill(nullptr);
  pc_ssa_ = nullptr;
#ifdef SIMTSIM_TRACE
  trace_addr_alloca_ = builder_->CreateAlloca(vwi64, nullptr, "trace.addrs");
#endif
  return func;
}

void AOTSIMDBuilder::build_end_aot(llvm::Function *func, llvm::Value *res) {
  llvm::BasicBlock *func_exit =
      llvm::BasicBlock::Create(*context_, "block_exit", func);
  builder_->CreateBr(func_exit);
  builder_->SetInsertPoint(func_exit);
  restore_mxcsr_rm();
  llvm::Value *vreg = get_vreg_ptr(func);
  flush_all_ssa(vreg, build_amask_read(vreg));
  builder_->CreateRet(res);
}

llvm::Value *AOTSIMDBuilder::build_gpr_read(llvm::Value *vreg, int gpr) {
  if (gpr == 0) {
    return vwi64_0;
  }
  if (gpr_ssa_[gpr] != nullptr) {
    return gpr_ssa_[gpr];
  }
  llvm::Value *base_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::gpr()), "");
  llvm::Value *gpr_ptr =
      builder_->CreateInBoundsGEP(vwi64, base_ptr, builder_->getInt64(gpr), "");
  return builder_->CreateLoad(vwi64, gpr_ptr, "");
}

void AOTSIMDBuilder::build_gpr_write(llvm::Value *vreg, int gpr,
                                     llvm::Value *amask, llvm::Value *val) {
  /* x0 is hardwired to zero */
  if (gpr == 0) {
    return;
  }
  llvm::Value *old_val = build_gpr_read(vreg, gpr);
  llvm::Value *blend = builder_->CreateSelect(amask, val, old_val, "gpr.blend");
  /* Update SSA value */
  gpr_ssa_[gpr] = blend;
}

void AOTSIMDBuilder::flush_all_ssa(llvm::Value *vreg, llvm::Value *amask) {
  for (int i = 1; i < 32; i++) {
    if (gpr_ssa_[i]) {
      llvm::Value *base_ptr = builder_->CreateInBoundsGEP(
          i8, vreg, builder_->getInt64(VRegOffsets::gpr()), "gpr.base");
      llvm::Value *gpr_ptr = builder_->CreateInBoundsGEP(
          vwi64, base_ptr, builder_->getInt64(i), "gpr.ptr");
      /* Using masked store will lose the opportunity to optimize store to load
       * forwarding between instructions, so use select to construct a new vec4
       */
      llvm::Value *old_val = builder_->CreateLoad(vwi64, gpr_ptr, "gpr.old");
      llvm::Value *blend =
          builder_->CreateSelect(amask, gpr_ssa_[i], old_val, "gpr.blend");
      builder_->CreateStore(blend, gpr_ptr);
    }
    gpr_ssa_[i] = nullptr;
  }

  if (pc_ssa_) {
    llvm::Value *pc_ptr = builder_->CreateInBoundsGEP(
        i8, vreg, builder_->getInt64(VRegOffsets::pc()), "pc.ptr");
    llvm::Value *old_val = builder_->CreateLoad(vwi64, pc_ptr, "pc.old");
    llvm::Value *blend =
        builder_->CreateSelect(amask, pc_ssa_, old_val, "pc.blend");
    builder_->CreateStore(blend, pc_ptr);
    pc_ssa_ = nullptr;
  }
}

void AOTSIMDBuilder::build_mcause_write(llvm::Value *vreg, llvm::Value *mask,
                                        llvm::Value *val) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::mcause()), "mcause.ptr");
  llvm::Value *old_val = build_mcause_read(vreg);
  llvm::Value *blend = builder_->CreateSelect(mask, val, old_val);
  builder_->CreateStore(blend, ptr);
}

llvm::Value *AOTSIMDBuilder::get_vreg_ptr(llvm::Function *func) {
  return func->getArg(0);
}

#ifdef SIMTSIM_TRACE
llvm::Value *AOTSIMDBuilder::build_warp_ptr(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::warp()), "warp.ptr");
  return builder_->CreateLoad(ptrt, ptr, "warp");
}

/* Widen the lane predicate vector into the bit mask the probes expect */
llvm::Value *AOTSIMDBuilder::build_amask_bits(llvm::Value *amask) {
  llvm::Value *bits = builder_->CreateBitCast(amask, iw, "trace.amask_bits");
  return builder_->CreateZExt(bits, i64, "trace.amask64");
}

void AOTSIMDBuilder::build_trace_instr(llvm::Function *func, InstrClass cls) {
  llvm::Function *helper = module_->getFunction("aot_simd_trace_instr");
  if (!helper) {
    llvm::FunctionType *type =
        llvm::FunctionType::get(voidt, {ptrt, i32, i64}, false);
    helper = llvm::Function::Create(type, llvm::Function::ExternalLinkage,
                                    "aot_simd_trace_instr", *module_);
  }
  llvm::Value *vreg = get_vreg_ptr(func);
  llvm::Value *warp = build_warp_ptr(vreg);
  llvm::Value *amask = build_amask_bits(build_amask_read(vreg));
  builder_->CreateCall(
      helper, {warp, builder_->getInt32(static_cast<int>(cls)), amask});
}

void AOTSIMDBuilder::build_trace_mem(llvm::Function *func, llvm::Value *v_addr,
                                     llvm::Value *amask) {
  llvm::Function *helper = module_->getFunction("aot_simd_trace_mem");
  if (!helper) {
    llvm::FunctionType *type =
        llvm::FunctionType::get(voidt, {ptrt, i64, ptrt}, false);
    helper = llvm::Function::Create(type, llvm::Function::ExternalLinkage,
                                    "aot_simd_trace_mem", *module_);
  }
  llvm::Value *vreg = get_vreg_ptr(func);
  llvm::Value *warp = build_warp_ptr(vreg);
  builder_->CreateStore(v_addr, trace_addr_alloca_);
  builder_->CreateCall(helper,
                       {warp, build_amask_bits(amask), trace_addr_alloca_});
}
#endif

llvm::Value *AOTSIMDBuilder::build_exec_result(ExecResult::State ret) {
  llvm::Value *res = llvm::UndefValue::get(exec_res_t);
  return builder_->CreateInsertValue(
      res, builder_->getInt32(static_cast<int>(ret)), {0});
}

llvm::Value *AOTSIMDBuilder::build_pc_read(llvm::Value *vreg) {
  if (pc_ssa_) {
    return pc_ssa_;
  }
  llvm::Value *pc_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::pc()), "pc.ptr");
  return builder_->CreateLoad(vwi64, pc_ptr, "pc.val");
}

llvm::Value *AOTSIMDBuilder::build_amask_read(llvm::Value *vreg) {
  llvm::Value *amask_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::amask()), "amask.ptr");
  llvm::Value *amask = builder_->CreateLoad(maskt, amask_ptr, "amask.val");
  llvm::Value *i4_amask = builder_->CreateTrunc(amask, iw, "amask.trunc");
  return builder_->CreateBitCast(i4_amask, vwi1, "amask.vec");
}

llvm::Value *AOTSIMDBuilder::build_bmask_read(llvm::Value *vreg) {
  llvm::Value *bmask_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::bmask()), "bmask.ptr");
  llvm::Value *bmask = builder_->CreateLoad(maskt, bmask_ptr, "bmask.val");
  llvm::Value *i4_bmask = builder_->CreateTrunc(bmask, iw, "bmask.trunc");
  return builder_->CreateBitCast(i4_bmask, vwi1, "bmask.vec");
}

llvm::Value *AOTSIMDBuilder::build_dmask_read(llvm::Value *vreg) {
  llvm::Value *dmask_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::dmask()), "dmask.ptr");
  llvm::Value *dmask = builder_->CreateLoad(maskt, dmask_ptr, "dmask.val");
  llvm::Value *i4_dmask = builder_->CreateTrunc(dmask, iw, "dmask.trunc");
  return builder_->CreateBitCast(i4_dmask, vwi1, "dmask.vec");
}

llvm::Value *AOTSIMDBuilder::build_mscratch_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::mscratch()), "mscratch.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "mscratch.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_prio_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::prio()), "prio.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "prio.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_mepc_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::mepc()), "mepc.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "mepc.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_mtval_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::mtval()), "mtval.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "mtval.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_mcause_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::mcause()), "mcause.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "mcause.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_fcsr_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::fcsr()), "fcsr.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "fcsr.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_mhartid_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::mhartid()), "mhartid.ptr");
  llvm::Value *val = builder_->CreateLoad(vwi64, ptr, "mhartid.val");
  return val;
}

llvm::Value *AOTSIMDBuilder::build_dmi_read(llvm::Value *vreg) {
  llvm::Value *ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::dmi()), "dmi.ptr");
  llvm::Value *val = builder_->CreateLoad(i64, ptr, "dmi.val");
  val = builder_->CreateVectorSplat(NUM_THREADS, val);
  return val;
}

llvm::Value *AOTSIMDBuilder::build_simd_remap_addr(llvm::Value *vreg,
                                                   llvm::Value *v_addr) {
  if (!sremap_) {
    return v_addr;
  }

  size_t base = VRegOffsets::remapper();
  auto load_splat = [&](size_t field_off) -> llvm::Value * {
    llvm::Value *ptr = builder_->CreateInBoundsGEP(
        i8, vreg, builder_->getInt64(base + field_off));
    return builder_->CreateVectorSplat(NUM_THREADS,
                                       builder_->CreateLoad(i64, ptr));
  };

  llvm::Value *v_stack_start = load_splat(offsetof(StackRemapper, stack_start));
  llvm::Value *v_stack_end = load_splat(offsetof(StackRemapper, stack_end));
  llvm::Value *v_mask_stack = load_splat(offsetof(StackRemapper, mask_stack));
  llvm::Value *v_mask_tid = load_splat(offsetof(StackRemapper, mask_tid));
  llvm::Value *v_mask_base = load_splat(offsetof(StackRemapper, mask_base));
  llvm::Value *v_bw_stack =
      load_splat(offsetof(StackRemapper, bit_width_stack));
  llvm::Value *v_bw_tid = load_splat(offsetof(StackRemapper, bit_width_tid));

  llvm::Value *ge_start = builder_->CreateICmpUGE(v_addr, v_stack_start);
  llvm::Value *le_end = builder_->CreateICmpULE(v_addr, v_stack_end);
  llvm::Value *is_stack = builder_->CreateAnd(ge_start, le_end);

  llvm::Value *gran3 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(3));
  llvm::Value *mask7 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(0x7));

  llvm::Value *relative_addr = builder_->CreateSub(v_addr, v_stack_start);
  llvm::Value *local_off = builder_->CreateAnd(relative_addr, v_mask_stack);
  llvm::Value *tid = builder_->CreateAnd(
      builder_->CreateLShr(relative_addr, v_bw_stack), v_mask_tid);
  llvm::Value *base_addr = builder_->CreateAdd(
      v_stack_start, builder_->CreateAnd(relative_addr, v_mask_base));
  llvm::Value *byte_off = builder_->CreateAnd(local_off, mask7);
  llvm::Value *stk_idx = builder_->CreateLShr(local_off, gran3);
  llvm::Value *idx_shift = builder_->CreateAdd(v_bw_tid, gran3);
  llvm::Value *new_idx = builder_->CreateShl(stk_idx, idx_shift);
  llvm::Value *new_tid = builder_->CreateShl(tid, gran3);
  llvm::Value *remapped = builder_->CreateAdd(
      builder_->CreateAdd(builder_->CreateAdd(base_addr, new_idx), new_tid),
      byte_off);

  return builder_->CreateSelect(is_stack, remapped, v_addr);
}

void AOTSIMDBuilder::build_amask_write(llvm::Value *vreg, llvm::Value *mask,
                                       llvm::Value *val) {
  llvm::Value *old_mask = build_amask_read(vreg);
  llvm::Value *v4i1_mask = builder_->CreateTrunc(val, vwi1, "amask.vwi1");
  llvm::Value *v4i1_blend =
      builder_->CreateSelect(mask, v4i1_mask, old_mask, "amask.blend");
  llvm::Value *i4_amask = builder_->CreateBitCast(v4i1_blend, iw, "amask.iw");
  llvm::Value *i8_amask = builder_->CreateZExt(i4_amask, maskt, "amask.store");
  llvm::Value *amask_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::amask()), "amask.ptr");
  builder_->CreateStore(i8_amask, amask_ptr);
}

void AOTSIMDBuilder::build_bmask_write(llvm::Value *vreg, llvm::Value *mask,
                                       llvm::Value *val) {
  llvm::Value *old_mask = build_bmask_read(vreg);
  llvm::Value *v4i1_mask = builder_->CreateTrunc(val, vwi1, "bmask.vwi1");
  llvm::Value *v4i1_blend =
      builder_->CreateSelect(mask, v4i1_mask, old_mask, "bmask.blend");
  llvm::Value *i4_bmask = builder_->CreateBitCast(v4i1_blend, iw, "bmask.iw");
  llvm::Value *i8_bmask = builder_->CreateZExt(i4_bmask, maskt, "bmask.store");
  llvm::Value *bmask_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::bmask()), "bmask.ptr");
  builder_->CreateStore(i8_bmask, bmask_ptr);
}

void AOTSIMDBuilder::build_dmask_write(llvm::Value *vreg, llvm::Value *mask,
                                       llvm::Value *val) {
  llvm::Value *old_mask = build_dmask_read(vreg);
  llvm::Value *v4i1_mask = builder_->CreateTrunc(val, vwi1, "dmask.vwi1");
  llvm::Value *v4i1_blend =
      builder_->CreateSelect(mask, v4i1_mask, old_mask, "dmask.blend");
  llvm::Value *i4_dmask = builder_->CreateBitCast(v4i1_blend, iw, "dmask.iw");
  llvm::Value *i8_dmask = builder_->CreateZExt(i4_dmask, maskt, "dmask.store");
  llvm::Value *dmask_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::dmask()), "dmask.ptr");
  builder_->CreateStore(i8_dmask, dmask_ptr);
}

void AOTSIMDBuilder::build_prio_write(llvm::Value *vreg, llvm::Value *mask,
                                      llvm::Value *val) {
  llvm::Value *prio_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, builder_->getInt64(VRegOffsets::prio()), "prio.ptr");
  llvm::Value *old_val = builder_->CreateLoad(vwi64, prio_ptr, "prio.old");
  llvm::Value *blend = builder_->CreateSelect(mask, val, old_val, "prio.blend");
  builder_->CreateStore(blend, prio_ptr);
}

void AOTSIMDBuilder::build_pc_write(llvm::Value *vreg, llvm::Value *mask,
                                    llvm::Value *val) {
  pc_ssa_ = val;
}

void AOTSIMDBuilder::build_pc_plus_4(llvm::Value *vreg, llvm::Value *mask) {
  llvm::Value *pc_val = build_pc_read(vreg);
  llvm::Value *const_4 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(4));
  llvm::Value *pc_new = builder_->CreateAdd(pc_val, const_4, "pc.new");
  build_pc_write(vreg, mask, pc_new);
}

template <typename OpBuilder>
void AOTSIMDBuilder::build_itype(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *imm = builder_->getInt64(instr.simm());
  llvm::Value *v4i64_imm =
      builder_->CreateVectorSplat(NUM_THREADS, imm, "vwi64.imm");
  llvm::Value *res = op(rs1, v4i64_imm);
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <typename OpBuilder>
void AOTSIMDBuilder::build_rtype(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *res = op(rs1, rs2);
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <typename OpBuilder>
void AOTSIMDBuilder::build_itype_32(llvm::Function *func, const RVInstr &instr,
                                    OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, vwi32);
  llvm::Value *imm = builder_->getInt64(instr.simm());
  llvm::Value *imm_32 = builder_->CreateTrunc(imm, i32);
  llvm::Value *imm_v4i32 =
      builder_->CreateVectorSplat(NUM_THREADS, imm_32, "vwi32.imm");
  llvm::Value *res_32 = op(rs1_32, imm_v4i32);
  llvm::Value *res = builder_->CreateSExt(res_32, vwi64);
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <bool SExt, typename OpBuilder>
void AOTSIMDBuilder::build_rtype_32(llvm::Function *func, const RVInstr &instr,
                                    OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, vwi32);
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, vwi32);
  llvm::Value *res_32 = op(rs1_32, rs2_32);
  llvm::Value *res;
  if constexpr (SExt) {
    res = builder_->CreateSExt(res_32, vwi64);
  } else {
    res = builder_->CreateZExt(res_32, vwi64);
  }
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <int NumOp, typename OpBuilder>
void AOTSIMDBuilder::build_float(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1, *rs2;

  if constexpr (NumOp >= 1) {
    rs1 = build_gpr_read(v, instr.rs1());
    rs1 = builder_->CreateTrunc(rs1, vwi32);
    rs1 = builder_->CreateBitCast(rs1, vwf32);
  }
  if constexpr (NumOp >= 2) {
    rs2 = build_gpr_read(v, instr.rs2());
    rs2 = builder_->CreateTrunc(rs2, vwi32);
    rs2 = builder_->CreateBitCast(rs2, vwf32);
  }

  llvm::Value *res_f32 = nullptr;

  if constexpr (NumOp == 1) {
    res_f32 = op(rs1);
  } else if constexpr (NumOp == 2) {
    res_f32 = op(rs1, rs2);
  }

  llvm::Value *res;

  /* Check ret type bitwidth */
  unsigned bitwidth = res_f32->getType()->getScalarSizeInBits();
  assert(bitwidth == 32 || bitwidth == 64);

  if (bitwidth == 32) {
    res = builder_->CreateBitCast(res_f32, vwi32);
    res = builder_->CreateZExt(res, vwi64);
  } else if (bitwidth == 64) {
    res = builder_->CreateBitCast(res_f32, vwi64);
  }

  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <int NumOp, typename OpBuilder>
void AOTSIMDBuilder::build_double(llvm::Function *func, const RVInstr &instr,
                                  OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1, *rs2;

  if constexpr (NumOp >= 1) {
    rs1 = build_gpr_read(v, instr.rs1());
    rs1 = builder_->CreateBitCast(rs1, vwf64);
  }
  if constexpr (NumOp >= 2) {
    rs2 = build_gpr_read(v, instr.rs2());
    rs2 = builder_->CreateBitCast(rs2, vwf64);
  }

  llvm::Value *res_f64 = nullptr;

  if constexpr (NumOp == 1) {
    res_f64 = op(rs1);
  } else if constexpr (NumOp == 2) {
    res_f64 = op(rs1, rs2);
  }

  llvm::Value *res;

  /* Check ret type bitwidth */
  unsigned bitwidth = res_f64->getType()->getScalarSizeInBits();
  assert(bitwidth == 32 || bitwidth == 64);

  if (bitwidth == 32) {
    res = builder_->CreateBitCast(res_f64, vwi32);
    res = builder_->CreateZExt(res, vwi64);
  } else if (bitwidth == 64) {
    res = builder_->CreateBitCast(res_f64, vwi64);
  }

  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <typename CmpBuilder>
std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_branch(
    llvm::Function *func, const RVInstr &instr, CmpBuilder cmp) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *curr_pc = build_pc_read(v);
  llvm::Value *simm = builder_->getInt64(instr.simm());
  simm = builder_->CreateVectorSplat(NUM_THREADS, simm, "vwi64.simm");
  llvm::Value *const_4 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(4));
  llvm::Value *cond = cmp(rs1, rs2);
  llvm::Value *addend = builder_->CreateSelect(cond, simm, const_4);
  llvm::Value *new_pc = builder_->CreateAdd(curr_pc, addend);
  build_pc_write(v, amask, new_pc);
  /* branchs may form a loop and never updates the real value in memory (only in
   * SSA), so we must flush gpr */
  flush_all_ssa(v, amask);

  /* USCSim will execute both path if there is a diverge, so we only need to
   * check if its uniform and return the correct direction */
  llvm::Value *amask_i4 = builder_->CreateBitCast(amask, iw);
  llvm::Value *cond_i4 = builder_->CreateBitCast(cond, iw);
  llvm::Value *active_cond = builder_->CreateAnd(cond_i4, amask_i4);
  llvm::Value *i4_0 = builder_->getIntN(NUM_THREADS, 0);
  llvm::Value *is_all_false = builder_->CreateICmpEQ(active_cond, i4_0);
  llvm::Value *is_all_true = builder_->CreateICmpEQ(active_cond, amask_i4);

  llvm::Value *uniform = builder_->CreateOr(is_all_true, is_all_false);
  /* If `is_all_true` is false, we will fall through the branch and execute the
   * opposite dir in the future */
  return {uniform, is_all_true};
}

void AOTSIMDBuilder::build_fuse_s(llvm::Function *func, const RVInstr &instr,
                                  RvFuse kind) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *rs3 = build_gpr_read(v, instr.rs3());
  llvm::Value *rs1_32 = builder_->CreateTrunc(rs1, vwi32);
  llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, vwi32);
  llvm::Value *rs3_32 = builder_->CreateTrunc(rs3, vwi32);
  llvm::Value *rs1_f32 = builder_->CreateBitCast(rs1_32, vwf32);
  llvm::Value *rs2_f32 = builder_->CreateBitCast(rs2_32, vwf32);
  llvm::Value *rs3_f32 = builder_->CreateBitCast(rs3_32, vwf32);

  switch (kind) {
    case RvFuse::FMADD:
      break;
    case RvFuse::FMSUB:
      rs3_f32 = builder_->CreateFNeg(rs3_f32);
      break;
    case RvFuse::FNMSUB:
      rs1_f32 = builder_->CreateFNeg(rs1_f32);
      break;
    case RvFuse::FNMADD:
      rs1_f32 = builder_->CreateFNeg(rs1_f32);
      rs3_f32 = builder_->CreateFNeg(rs3_f32);
      break;
  }

  llvm::Value *res_f32;

  if (is_normal_fop(instr.rm())) {
    llvm::Function *intrin = llvm::Intrinsic::getOrInsertDeclaration(
        module_.get(), llvm::Intrinsic::fma, {vwf32});
    res_f32 = builder_->CreateCall(intrin, {rs1_f32, rs2_f32, rs3_f32});
  } else {
    res_f32 = build_constrained_fp_mxcsr<
        llvm::Intrinsic::experimental_constrained_fma>(
        func, vwf32, {rs1_f32, rs2_f32, rs3_f32}, instr.rm());
  }

  llvm::Value *res_32 = builder_->CreateBitCast(res_f32, vwi32);
  llvm::Value *res = builder_->CreateZExt(res_32, vwi64);
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_fuse_d(llvm::Function *func, const RVInstr &instr,
                                  RvFuse kind) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);

  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *rs3 = build_gpr_read(v, instr.rs3());

  llvm::Value *rs1_f64 = builder_->CreateBitCast(rs1, vwf64);
  llvm::Value *rs2_f64 = builder_->CreateBitCast(rs2, vwf64);
  llvm::Value *rs3_f64 = builder_->CreateBitCast(rs3, vwf64);

  switch (kind) {
    case RvFuse::FMADD:
      break;
    case RvFuse::FMSUB:
      rs3_f64 = builder_->CreateFNeg(rs3_f64);
      break;
    case RvFuse::FNMSUB:
      rs1_f64 = builder_->CreateFNeg(rs1_f64);
      break;
    case RvFuse::FNMADD:
      rs1_f64 = builder_->CreateFNeg(rs1_f64);
      rs3_f64 = builder_->CreateFNeg(rs3_f64);
      break;
  }

  llvm::Value *res_f64;

  if (is_normal_fop(instr.rm())) {
    llvm::Function *intrin = llvm::Intrinsic::getOrInsertDeclaration(
        module_.get(), llvm::Intrinsic::fma, {rs1_f64->getType()});
    res_f64 = builder_->CreateCall(intrin, {rs1_f64, rs2_f64, rs3_f64});
  } else {
    res_f64 = build_constrained_fp_mxcsr<
        llvm::Intrinsic::experimental_constrained_fma>(
        func, vwf64, {rs1_f64, rs2_f64, rs3_f64}, instr.rm());
  }

  llvm::Value *res = builder_->CreateBitCast(res_f64, vwi64);
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

template <typename OpBuilder>
void AOTSIMDBuilder::build_fcvt(llvm::Function *func, const RVInstr &instr,
                                llvm::Type *src_type, llvm::Type *dst_type,
                                bool sext, OpBuilder op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());

  if (src_type == vwf32 || src_type == vwi32) {
    rs1 = builder_->CreateTrunc(rs1, vwi32);
  }
  if (rs1->getType() != src_type) {
    rs1 = builder_->CreateBitCast(rs1, src_type);
  }

  llvm::Value *res = op(rs1);

  if (dst_type == vwf32) {
    res = builder_->CreateBitCast(res, vwi32);
  } else if (dst_type == vwf64) {
    res = builder_->CreateBitCast(res, vwi64);
  }

  if (res->getType() == vwi32) {
    res = sext ? builder_->CreateSExt(res, vwi64)
               : builder_->CreateZExt(res, vwi64);
  }

  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

llvm::Value *AOTSIMDBuilder::get_if_mem(llvm::Value *vreg) {
  llvm::Value *mem_if_ptr = builder_->CreateInBoundsGEP(
      i8, vreg, {builder_->getInt64(VRegOffsets::mem_if())}, "mem_if.ptr");
  llvm::Value *mem_if = builder_->CreateLoad(ptrt, mem_if_ptr, "mem_if.val");
  return mem_if;
}

llvm::Value *AOTSIMDBuilder::build_if_mem_get_func(
    llvm::Value *mem_if, IF_MEM::FunctionOrder which) {
  llvm::Value *vtable = builder_->CreateLoad(ptrt, mem_if, "vtable");
  llvm::Value *func_ptr_ptr = builder_->CreateConstInBoundsGEP1_64(
      ptrt, vtable, static_cast<uint64_t>(which), "vfn.ptr_ptr");
  llvm::Value *func_ptr = builder_->CreateLoad(ptrt, func_ptr_ptr, "vfn.ptr");
  return func_ptr;
}

llvm::Value *AOTSIMDBuilder::build_if_mem_read(llvm::Value *vreg,
                                               IF_MEM::FunctionOrder which,
                                               llvm::Value *addr) {
  llvm::Value *mem_if = get_if_mem(vreg);
  llvm::Value *func_ptr = build_if_mem_get_func(mem_if, which);
  llvm::SmallVector<llvm::Value *> args = {mem_if, addr};
  llvm::SmallVector<llvm::Type *> arg_type = {ptrt, i64};
  llvm::FunctionType *func_type = llvm::FunctionType::get(i64, arg_type, false);
  return builder_->CreateCall(func_type, func_ptr, args);
}

void AOTSIMDBuilder::build_if_mem_write(llvm::Value *vreg,
                                        IF_MEM::FunctionOrder which,
                                        llvm::Value *addr, llvm::Value *val) {
  llvm::Value *mem_if = get_if_mem(vreg);
  llvm::Value *func_ptr = build_if_mem_get_func(mem_if, which);
  llvm::Type *store_type;
  switch (which) {
    case IF_MEM::FunctionOrder::sb:
      store_type = i8;
      break;
    case IF_MEM::FunctionOrder::sh:
      store_type = i16;
      break;
    case IF_MEM::FunctionOrder::sw:
    case IF_MEM::FunctionOrder::sd:
      fmt::print("sw/sd should use vscatter\n");
      abort();
      break;
    default:
      fmt::print("Load should not call mem write\n");
      abort();
  }
  val = builder_->CreateTrunc(val, store_type);
  llvm::SmallVector<llvm::Value *> args = {mem_if, addr, val};
  llvm::SmallVector<llvm::Type *> arg_type = {ptrt, i64, store_type};
  llvm::FunctionType *func_type =
      llvm::FunctionType::get(voidt, arg_type, false);
  builder_->CreateCall(func_type, func_ptr, args);
}

void AOTSIMDBuilder::build_lui(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return imm;
  });
}

void AOTSIMDBuilder::build_auipc(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *v = get_vreg_ptr(func);
    llvm::Value *pc = build_pc_read(v);
    return builder_->CreateAdd(pc, imm);
  });
}

void AOTSIMDBuilder::build_sload(llvm::Function *func, const RVInstr &instr,
                                 IF_MEM::FunctionOrder mem_op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *v_rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *simm = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(instr.simm()));
  llvm::Value *v_addr = builder_->CreateAdd(v_rs1, simm);
  v_addr = build_simd_remap_addr(v, v_addr);
#ifdef SIMTSIM_TRACE
  build_trace_mem(func, v_addr, amask);
#endif
  llvm::Value *v_res = llvm::UndefValue::get(vwi64);
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *addr = builder_->CreateExtractElement(v_addr, index);
    llvm::Value *mask = builder_->CreateExtractElement(amask, index);

    llvm::BasicBlock *curr_bb = builder_->GetInsertBlock();
    llvm::BasicBlock *load_bb =
        llvm::BasicBlock::Create(*context_, "loadBB", func);
    llvm::BasicBlock *next_bb =
        llvm::BasicBlock::Create(*context_, "nextBB", func);

    /* inactive lanes will be skipped and go to nextBB */
    builder_->CreateCondBr(mask, load_bb, next_bb);

    builder_->SetInsertPoint(load_bb);
    llvm::Value *loaded_val = build_if_mem_read(v, mem_op, addr);
    llvm::BasicBlock *load_end_bb = builder_->GetInsertBlock();
    builder_->CreateBr(next_bb);

    builder_->SetInsertPoint(next_bb);
    llvm::PHINode *phi = builder_->CreatePHI(i64, 2, "load.phi");
    phi->addIncoming(llvm::PoisonValue::get(i64), curr_bb);
    phi->addIncoming(loaded_val, load_end_bb);

    v_res = builder_->CreateInsertElement(v_res, phi, index);
  }
  build_gpr_write(v, instr.rd(), amask, v_res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_sstore(llvm::Function *func, const RVInstr &instr,
                                  IF_MEM::FunctionOrder mem_op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *v_rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *v_rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *simm = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(instr.simm()));
  llvm::Value *v_addr = builder_->CreateAdd(v_rs1, simm);
  v_addr = build_simd_remap_addr(v, v_addr);
#ifdef SIMTSIM_TRACE
  build_trace_mem(func, v_addr, amask);
#endif
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *addr = builder_->CreateExtractElement(v_addr, index);
    llvm::Value *val = builder_->CreateExtractElement(v_rs2, index);
    llvm::Value *mask = builder_->CreateExtractElement(amask, index);

    /* inactive lanes will be skipped and go to nextBB */
    llvm::BasicBlock *store_bb =
        llvm::BasicBlock::Create(*context_, "storeBB", func);
    llvm::BasicBlock *next_bb =
        llvm::BasicBlock::Create(*context_, "nextBB", func);

    builder_->CreateCondBr(mask, store_bb, next_bb);

    builder_->SetInsertPoint(store_bb);
    build_if_mem_write(v, mem_op, addr, val);
    builder_->CreateBr(next_bb);

    builder_->SetInsertPoint(next_bb);
  }
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_vload(llvm::Function *func, const RVInstr &instr,
                                 llvm::Type *ele_type, bool sext) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *v_rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *simm = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(instr.simm()));
  llvm::Value *v_addr = builder_->CreateAdd(v_rs1, simm);
  v_addr = build_simd_remap_addr(v, v_addr);
#ifdef SIMTSIM_TRACE
  build_trace_mem(func, v_addr, amask);
#endif
  llvm::Value *v_dmi = build_dmi_read(v);
  v_addr = builder_->CreateAdd(v_addr, v_dmi);
  llvm::Value *v_ptr = builder_->CreateIntToPtr(v_addr, vwptrt);
  llvm::Type *undef_type = ele_type == i64 ? vwi64 : vwi32;
  llvm::Align align(ele_type == i64 ? 8 : 4);
  llvm::Value *pass = llvm::PoisonValue::get(undef_type);
  llvm::Value *v_res =
      builder_->CreateMaskedGather(undef_type, v_ptr, align, amask, pass);
  if (ele_type == i32) {
    v_res = sext ? builder_->CreateSExt(v_res, vwi64)
                 : builder_->CreateZExt(v_res, vwi64);
  }
  build_gpr_write(v, instr.rd(), amask, v_res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_vstore(llvm::Function *func, const RVInstr &instr,
                                  llvm::Type *ele_type) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *v_rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *simm = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(instr.simm()));
  llvm::Value *v_addr = builder_->CreateAdd(v_rs1, simm);
  v_addr = build_simd_remap_addr(v, v_addr);
#ifdef SIMTSIM_TRACE
  build_trace_mem(func, v_addr, amask);
#endif
  llvm::Value *v_dmi = build_dmi_read(v);
  v_addr = builder_->CreateAdd(v_addr, v_dmi);
  llvm::Value *v_ptr = builder_->CreateIntToPtr(v_addr, vwptrt);
  llvm::Value *v_rs2 = build_gpr_read(v, instr.rs2());
  llvm::Align align(ele_type == i64 ? 8 : 4);
  if (ele_type == i32) {
    v_rs2 = builder_->CreateTrunc(v_rs2, vwi32);
  }
  builder_->CreateMaskedScatter(v_rs2, v_ptr, align, amask);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_jal(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *const_4 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(4));
  llvm::Value *pc = build_pc_read(v);
  llvm::Value *pc_plus_4 = builder_->CreateAdd(pc, const_4);
  build_gpr_write(v, instr.rd(), amask, pc_plus_4);
  llvm::Value *simm = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(instr.simm()));
  llvm::Value *next_pc = builder_->CreateAdd(pc, simm);
  build_pc_write(v, amask, next_pc);
  flush_all_ssa(v, amask);
}

llvm::Value *AOTSIMDBuilder::build_jalr(llvm::Function *func,
                                        const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *const_4 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(4));
  llvm::Value *pc = build_pc_read(v);
  llvm::Value *pc_plus_4 = builder_->CreateAdd(pc, const_4);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *simm = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(instr.simm()));
  llvm::Value *next_pc = builder_->CreateAdd(rs1, simm);
  llvm::Value *low_bit_clear = builder_->CreateVectorSplat(
      NUM_THREADS, builder_->getInt64(~uint64_t{1}));
  next_pc = builder_->CreateAnd(next_pc, low_bit_clear);
  build_gpr_write(v, instr.rd(), amask, pc_plus_4);
  build_pc_write(v, amask, next_pc);
  flush_all_ssa(v, amask);
  return build_exec_result(ExecResult::State::DIVERGED);
}

std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_beq(
    llvm::Function *func, const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpEQ(rs1, rs2);
  });
}

std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_bne(
    llvm::Function *func, const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpNE(rs1, rs2);
  });
}

std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_blt(
    llvm::Function *func, const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpSLT(rs1, rs2);
  });
}

std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_bge(
    llvm::Function *func, const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpSGE(rs1, rs2);
  });
}

std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_bltu(
    llvm::Function *func, const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpULT(rs1, rs2);
  });
}

std::pair<llvm::Value *, llvm::Value *> AOTSIMDBuilder::build_bgeu(
    llvm::Function *func, const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpUGE(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_addi(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAdd(rs1, imm);
  });
}

void AOTSIMDBuilder::build_slti(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *cmp = builder_->CreateICmpSLT(rs1, imm);
    return builder_->CreateZExt(cmp, vwi64);
  });
}

void AOTSIMDBuilder::build_sltiu(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *cmp = builder_->CreateICmpULT(rs1, imm);
    return builder_->CreateZExt(cmp, vwi64);
  });
}

void AOTSIMDBuilder::build_xori(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateXor(rs1, imm);
  });
}

void AOTSIMDBuilder::build_ori(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateOr(rs1, imm);
  });
}

void AOTSIMDBuilder::build_andi(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAnd(rs1, imm);
  });
}

void AOTSIMDBuilder::build_slli(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x3f), "slli.mask");
    llvm::Value *shamt = builder_->CreateAnd(imm, mask, "slli.shamt");
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_srli(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x3f), "srli.mask");
    llvm::Value *shamt = builder_->CreateAnd(imm, mask, "srli.shamt");
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_srai(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x3f), "srai.mask");
    llvm::Value *shamt = builder_->CreateAnd(imm, mask, "srai.shamt");
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_add(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateAdd(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_sub(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateSub(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_sll(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x3f), "sll.mask");
    llvm::Value *shamt = builder_->CreateAnd(rs2, mask, "sll.shamt");
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_slt(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateICmpSLT(rs1, rs2);
    return builder_->CreateZExt(cmp, vwi64);
  });
}

void AOTSIMDBuilder::build_sltu(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateICmpULT(rs1, rs2);
    return builder_->CreateZExt(cmp, vwi64);
  });
}

void AOTSIMDBuilder::build_xor(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateXor(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_srl(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x3f), "srl.mask");
    llvm::Value *shamt = builder_->CreateAnd(rs2, mask, "srl.shamt");
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_sra(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x3f), "sra.mask");
    llvm::Value *shamt = builder_->CreateAnd(rs2, mask, "sra.shamt");
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_or(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateOr(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_and(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateAnd(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_mul(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateMul(rs1, rs2);
  });
}

/* TODO: Remove i128 ai slop and use math equivalent like exec_simd */
void AOTSIMDBuilder::build_mulh(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Type *i128 = llvm::Type::getIntNTy(*context_, 128);
    llvm::FixedVectorType *vwi128 =
        llvm::FixedVectorType::get(i128, NUM_THREADS);
    llvm::Value *ext1 = builder_->CreateSExt(rs1, vwi128, "mulh.sext1");
    llvm::Value *ext2 = builder_->CreateSExt(rs2, vwi128, "mulh.sext2");
    llvm::Value *prod = builder_->CreateMul(ext1, ext2, "mulh.prod");
    llvm::Value *shift = builder_->CreateVectorSplat(
        NUM_THREADS, llvm::ConstantInt::get(i128, 64), "mulh.shift");
    llvm::Value *high = builder_->CreateAShr(prod, shift, "mulh.high");
    return builder_->CreateTrunc(high, vwi64, "mulh.trunc");
  });
}

void AOTSIMDBuilder::build_mulhsu(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Type *i128 = llvm::Type::getIntNTy(*context_, 128);
    llvm::FixedVectorType *vwi128 =
        llvm::FixedVectorType::get(i128, NUM_THREADS);
    llvm::Value *ext1 = builder_->CreateSExt(rs1, vwi128, "mulhsu.sext");
    llvm::Value *ext2 = builder_->CreateZExt(rs2, vwi128, "mulhsu.zext");
    llvm::Value *prod = builder_->CreateMul(ext1, ext2, "mulhsu.prod");
    llvm::Value *shift = builder_->CreateVectorSplat(
        NUM_THREADS, llvm::ConstantInt::get(i128, 64), "mulhsu.shift");
    llvm::Value *high = builder_->CreateAShr(prod, shift, "mulhsu.high");
    return builder_->CreateTrunc(high, vwi64, "mulhsu.trunc");
  });
}

void AOTSIMDBuilder::build_mulhu(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Type *i128 = llvm::Type::getIntNTy(*context_, 128);
    llvm::FixedVectorType *vwi128 =
        llvm::FixedVectorType::get(i128, NUM_THREADS);
    llvm::Value *ext1 = builder_->CreateZExt(rs1, vwi128, "mulhu.zext1");
    llvm::Value *ext2 = builder_->CreateZExt(rs2, vwi128, "mulhu.zext2");
    llvm::Value *prod = builder_->CreateMul(ext1, ext2, "mulhu.prod");
    llvm::Value *shift = builder_->CreateVectorSplat(
        NUM_THREADS, llvm::ConstantInt::get(i128, 64), "mulhu.shift");
    llvm::Value *high = builder_->CreateLShr(prod, shift, "mulhu.high");
    return builder_->CreateTrunc(high, vwi64, "mulhu.trunc");
  });
}

void AOTSIMDBuilder::build_div(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* div(x, 0) = -1; div(INT64_MIN, -1) = INT64_MIN */
    llvm::Value *neg_one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(~0ULL), "div.neg_one");
    llvm::Value *int64_min = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x8000000000000000ULL),
        "div.int64_min");
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(1), "div.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0), "div.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "div.is_zero");
    llvm::Value *is_overflow = builder_->CreateAnd(
        builder_->CreateICmpEQ(rs1, int64_min),
        builder_->CreateICmpEQ(rs2, neg_one), "div.overflow");
    llvm::Value *safe_rs2 = builder_->CreateSelect(
        builder_->CreateOr(is_zero, is_overflow), one, rs2, "div.safe_rs2");
    llvm::Value *quotient = builder_->CreateSDiv(rs1, safe_rs2, "div.quot");
    return builder_->CreateSelect(is_zero, neg_one, quotient, "div.res");
  });
}

void AOTSIMDBuilder::build_divu(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* divu(x, 0) = UINT64_MAX */
    llvm::Value *uint64_max = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(~0ULL), "divu.max");
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(1), "divu.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0), "divu.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "divu.is_zero");
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, one, rs2, "divu.safe_rs2");
    llvm::Value *quotient = builder_->CreateUDiv(rs1, safe_rs2, "divu.quot");
    return builder_->CreateSelect(is_zero, uint64_max, quotient, "divu.res");
  });
}

void AOTSIMDBuilder::build_rem(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* rem(x, 0) = x; rem(INT64_MIN, -1) = 0 */
    llvm::Value *neg_one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(~0ULL), "rem.neg_one");
    llvm::Value *int64_min = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x8000000000000000ULL),
        "rem.int64_min");
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(1), "rem.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0), "rem.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "rem.is_zero");
    llvm::Value *is_overflow = builder_->CreateAnd(
        builder_->CreateICmpEQ(rs1, int64_min),
        builder_->CreateICmpEQ(rs2, neg_one), "rem.overflow");
    llvm::Value *safe_rs2 = builder_->CreateSelect(
        builder_->CreateOr(is_zero, is_overflow), one, rs2, "rem.safe_rs2");
    llvm::Value *remainder = builder_->CreateSRem(rs1, safe_rs2, "rem.rem");
    llvm::Value *res =
        builder_->CreateSelect(is_zero, rs1, remainder, "rem.res");
    return builder_->CreateSelect(is_overflow, zero, res, "rem.final");
  });
}

void AOTSIMDBuilder::build_remu(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* remu(x, 0) = x */
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(1), "remu.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0), "remu.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "remu.is_zero");
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, one, rs2, "remu.safe_rs2");
    llvm::Value *remainder = builder_->CreateURem(rs1, safe_rs2, "remu.rem");
    return builder_->CreateSelect(is_zero, rs1, remainder, "remu.res");
  });
}

void AOTSIMDBuilder::build_addiw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAdd(rs1, imm);
  });
}

void AOTSIMDBuilder::build_slliw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x1f), "slliw.mask");
    llvm::Value *shamt = builder_->CreateAnd(imm, mask, "slliw.shamt");
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_srliw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x1f), "srliw.mask");
    llvm::Value *shamt = builder_->CreateAnd(imm, mask, "srliw.shamt");
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_sraiw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x1f), "sraiw.mask");
    llvm::Value *shamt = builder_->CreateAnd(imm, mask, "sraiw.shamt");
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_addw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateAdd(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_subw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateSub(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_sllw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x1f), "sllw.mask");
    llvm::Value *shamt = builder_->CreateAnd(rs2, mask, "sllw.shamt");
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_srlw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x1f), "srlw.mask");
    llvm::Value *shamt = builder_->CreateAnd(rs2, mask, "srlw.shamt");
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_sraw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *mask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x1f), "sraw.mask");
    llvm::Value *shamt = builder_->CreateAnd(rs2, mask, "sraw.shamt");
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTSIMDBuilder::build_mulw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateMul(rs1, rs2);
  });
}

void AOTSIMDBuilder::build_divw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* divw(x, 0) = -1 */
    llvm::Value *neg_one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(-1), "divw.neg_one");
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(1), "divw.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0), "divw.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "divw.is_zero");
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, one, rs2, "divw.safe_rs2");
    llvm::Value *quotient = builder_->CreateSDiv(rs1, safe_rs2, "divw.quot");
    return builder_->CreateSelect(is_zero, neg_one, quotient, "divw.res");
  });
}

void AOTSIMDBuilder::build_divuw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32<false>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* divuw(x, 0) = UINT32_MAX */
    llvm::Value *uint32_max = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(-1), "divuw.max");
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(1), "divuw.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0), "divuw.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "divuw.is_zero");
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, one, rs2, "divuw.safe_rs2");
    llvm::Value *quotient = builder_->CreateUDiv(rs1, safe_rs2, "divuw.quot");
    return builder_->CreateSelect(is_zero, uint32_max, quotient, "divuw.res");
  });
}

void AOTSIMDBuilder::build_remw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* remw(x, 0) = x */
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(1), "remw.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0), "remw.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "remw.is_zero");
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, one, rs2, "remw.safe_rs2");
    llvm::Value *remainder = builder_->CreateSRem(rs1, safe_rs2, "remw.rem");
    return builder_->CreateSelect(is_zero, rs1, remainder, "remw.res");
  });
}

void AOTSIMDBuilder::build_remuw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32<false>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* remuw(x, 0) = x */
    llvm::Value *one = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(1), "remuw.one");
    llvm::Value *zero = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0), "remuw.zero");
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, zero, "remuw.is_zero");
    llvm::Value *safe_rs2 =
        builder_->CreateSelect(is_zero, one, rs2, "remuw.safe_rs2");
    llvm::Value *remainder = builder_->CreateURem(rs1, safe_rs2, "remuw.rem");
    return builder_->CreateSelect(is_zero, rs1, remainder, "remuw.res");
  });
}

void AOTSIMDBuilder::build_ld(llvm::Function *func, const RVInstr &instr) {
  build_vload(func, instr, i64, false);
}

void AOTSIMDBuilder::build_lw(llvm::Function *func, const RVInstr &instr) {
  build_vload(func, instr, i32, true);
}

void AOTSIMDBuilder::build_lwu(llvm::Function *func, const RVInstr &instr) {
  build_vload(func, instr, i32, false);
}

void AOTSIMDBuilder::build_lh(llvm::Function *func, const RVInstr &instr) {
  build_sload(func, instr, IF_MEM::FunctionOrder::lh);
}

void AOTSIMDBuilder::build_lhu(llvm::Function *func, const RVInstr &instr) {
  build_sload(func, instr, IF_MEM::FunctionOrder::lhu);
}

void AOTSIMDBuilder::build_lb(llvm::Function *func, const RVInstr &instr) {
  build_sload(func, instr, IF_MEM::FunctionOrder::lb);
}

void AOTSIMDBuilder::build_lbu(llvm::Function *func, const RVInstr &instr) {
  build_sload(func, instr, IF_MEM::FunctionOrder::lbu);
}

void AOTSIMDBuilder::build_sd(llvm::Function *func, const RVInstr &instr) {
  build_vstore(func, instr, i64);
}

void AOTSIMDBuilder::build_sw(llvm::Function *func, const RVInstr &instr) {
  build_vstore(func, instr, i32);
}

void AOTSIMDBuilder::build_sh(llvm::Function *func, const RVInstr &instr) {
  build_sstore(func, instr, IF_MEM::FunctionOrder::sh);
}

void AOTSIMDBuilder::build_sb(llvm::Function *func, const RVInstr &instr) {
  build_sstore(func, instr, IF_MEM::FunctionOrder::sb);
}

bool AOTSIMDBuilder::is_normal_fop(uint8_t rm) {
  switch (rm) {
    case 0b000:
    case 0b111:
      return true;
    default:
      return false;
  }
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

void AOTSIMDBuilder::reset_mxcsr_state() {
  curr_rm_ = -1;
  mxcsr_alloca_ = nullptr;
  orig_mxcsr_ = nullptr;
}

void AOTSIMDBuilder::ensure_mxcsr_alloca() {
  if (!mxcsr_alloca_) {
    mxcsr_alloca_ = builder_->CreateAlloca(i32, nullptr, "mxcsr_loc");
  }
}

static inline bool is_rm_same(int rm, int curr_rm) {
  if (rm == 0b000 || rm == 0b111) {
    return curr_rm == 0b000 || curr_rm == 0b111 || curr_rm == -1;
  }
  return rm == curr_rm;
}

void AOTSIMDBuilder::set_mxcsr_rm(llvm::Function *func, int rm) {
  ensure_mxcsr_alloca();

  llvm::Function *stmxcsr = llvm::Intrinsic::getOrInsertDeclaration(
      func->getParent(), llvm::Intrinsic::x86_sse_stmxcsr);
  llvm::Function *ldmxcsr = llvm::Intrinsic::getOrInsertDeclaration(
      func->getParent(), llvm::Intrinsic::x86_sse_ldmxcsr);

  /* Store mxcsr when first call */
  if (curr_rm_ == -1) {
    builder_->CreateCall(stmxcsr, {mxcsr_alloca_});
    orig_mxcsr_ = builder_->CreateLoad(i32, mxcsr_alloca_, "orig_mxcsr");
  }

  llvm::Value *cleared = builder_->CreateAnd(
      orig_mxcsr_, builder_->getInt32(~0x6000), "cleared_mxcsr");
  llvm::Value *new_mxcsr = builder_->CreateOr(
      cleared, builder_->getInt32(rv2x86_rm(rm)), "new_mxcsr");
  builder_->CreateStore(new_mxcsr, mxcsr_alloca_);
  builder_->CreateCall(ldmxcsr, {mxcsr_alloca_});

  curr_rm_ = rm;
}

void AOTSIMDBuilder::restore_mxcsr_rm() {
  if (curr_rm_ == -1) {
    return;
  }
  llvm::Function *ldmxcsr = llvm::Intrinsic::getOrInsertDeclaration(
      builder_->GetInsertBlock()->getParent()->getParent(),
      llvm::Intrinsic::x86_sse_ldmxcsr);

  builder_->CreateStore(orig_mxcsr_, mxcsr_alloca_);
  builder_->CreateCall(ldmxcsr, {mxcsr_alloca_});

  curr_rm_ = -1;
}

template <llvm::Intrinsic::ID OpID>
llvm::Value *AOTSIMDBuilder::build_constrained_fp_mxcsr(
    llvm::Function *func, llvm::Type *ret_type,
    llvm::ArrayRef<llvm::Value *> args, uint8_t rm) {
  if (!is_rm_same(rm, curr_rm_)) {
    set_mxcsr_rm(func, rm);
  }

  llvm::Value *round_mode = llvm::MetadataAsValue::get(
      *context_, llvm::MDString::get(*context_, "round.dynamic"));
  llvm::Value *exp_mode = llvm::MetadataAsValue::get(
      *context_, llvm::MDString::get(*context_, "fpexcept.ignore"));

  /* Append the required metadata */
  llvm::SmallVector<llvm::Value *, 5> intrinsic_args(args.begin(), args.end());
  intrinsic_args.push_back(round_mode);
  intrinsic_args.push_back(exp_mode);

  llvm::Value *res =
      builder_->CreateIntrinsic(OpID, {ret_type}, intrinsic_args);
  return res;
}

template <llvm::Intrinsic::ID OpID>
llvm::Value *AOTSIMDBuilder::build_constrained_fp_conversion_mxcsr(
    llvm::Function *func, llvm::Type *ret_type,
    llvm::ArrayRef<llvm::Value *> args, uint8_t rm) {
  if (!is_rm_same(rm, curr_rm_)) {
    set_mxcsr_rm(func, rm);
  }

  llvm::Value *round_mode = llvm::MetadataAsValue::get(
      *context_, llvm::MDString::get(*context_, "round.dynamic"));
  llvm::Value *exp_mode = llvm::MetadataAsValue::get(
      *context_, llvm::MDString::get(*context_, "fpexcept.ignore"));

  llvm::SmallVector<llvm::Value *, 5> intrinsic_args(args.begin(), args.end());

  /* These three intrinsic do not accept rounding mode arg */
  if constexpr (OpID != llvm::Intrinsic::experimental_constrained_fptosi &&
                OpID != llvm::Intrinsic::experimental_constrained_fptoui &&
                OpID != llvm::Intrinsic::experimental_constrained_fpext) {
    intrinsic_args.push_back(round_mode);
  }
  intrinsic_args.push_back(exp_mode);

  /* Conversion requires the src type and dest type */
  llvm::Value *res = builder_->CreateIntrinsic(
      OpID, {ret_type, args[0]->getType()}, intrinsic_args);
  return res;
}

void AOTSIMDBuilder::build_fadd_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFAdd(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fadd>(
          func, vwf32, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fsub_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFSub(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fsub>(
          func, vwf32, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fmul_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFMul(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fmul>(
          func, vwf32, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fdiv_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFDiv(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fdiv>(
          func, vwf32, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fmadd_s(llvm::Function *func, const RVInstr &instr) {
  build_fuse_s(func, instr, RvFuse::FMADD);
}

void AOTSIMDBuilder::build_fmsub_s(llvm::Function *func, const RVInstr &instr) {
  build_fuse_s(func, instr, RvFuse::FMSUB);
}

void AOTSIMDBuilder::build_fnmadd_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fuse_s(func, instr, RvFuse::FNMADD);
}

void AOTSIMDBuilder::build_fnmsub_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fuse_s(func, instr, RvFuse::FNMSUB);
}

llvm::Value *AOTSIMDBuilder::build_fsqrt_xx_rne(llvm::Value *val) {
  llvm::Function *intrin = llvm::Intrinsic::getOrInsertDeclaration(
      module_.get(), llvm::Intrinsic::sqrt, {val->getType()});
  llvm::Value *raw_res = builder_->CreateCall(intrin, {val});
  llvm::Function *canon = llvm::Intrinsic::getOrInsertDeclaration(
      module_.get(), llvm::Intrinsic::fabs, {val->getType()});
  llvm::Value *abs_res = builder_->CreateCall(canon, {raw_res});
  llvm::Value *is_nan = builder_->CreateFCmpUNO(raw_res, raw_res, "is_nan");
  return builder_->CreateSelect(is_nan, abs_res, raw_res);
}

void AOTSIMDBuilder::build_fsqrt_s(llvm::Function *func, const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return build_fsqrt_xx_rne(rs1);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_sqrt>(func, vwf32, {rs1},
                                                          instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fsgnj_s(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32<false>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *smask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x80000000));
    llvm::Value *nsmask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x7FFFFFFF));
    llvm::Value *sign = builder_->CreateAnd(rs2, smask);
    llvm::Value *mag = builder_->CreateAnd(rs1, nsmask);
    return builder_->CreateOr(sign, mag);
  });
}

void AOTSIMDBuilder::build_fsgnjn_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_rtype_32<false>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *smask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x80000000));
    llvm::Value *nsmask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x7FFFFFFF));
    llvm::Value *sign = builder_->CreateAnd(builder_->CreateNot(rs2), smask);
    llvm::Value *mag = builder_->CreateAnd(rs1, nsmask);
    return builder_->CreateOr(sign, mag);
  });
}

void AOTSIMDBuilder::build_fsgnjx_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_rtype_32<false>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *smask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x80000000));
    llvm::Value *nsmask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt32(0x7FFFFFFF));
    llvm::Value *sign =
        builder_->CreateAnd(builder_->CreateXor(rs1, rs2), smask);
    llvm::Value *mag = builder_->CreateAnd(rs1, nsmask);
    return builder_->CreateOr(sign, mag);
  });
}

void AOTSIMDBuilder::build_fmin_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs1_lt_rs2 = builder_->CreateFCmpULT(rs1, rs2, "rs1.lt.rs2");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs1_bits = builder_->CreateBitCast(rs1, vwi32);
    llvm::Value *rs1_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(rs1_bits,
                            builder_->CreateVectorSplat(
                                NUM_THREADS, builder_->getInt32(0x80000000u))),
        builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt32(0)),
        "rs1.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs1_lt_rs2;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs1_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmin.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    return builder_->CreateSelect(nan_cond, vwf32_nan, res, "fmin.val");
  });
}

void AOTSIMDBuilder::build_fmax_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs2_lte_rs1 = builder_->CreateFCmpULT(rs2, rs1, "rs2.lte.rs1");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs2_bits = builder_->CreateBitCast(rs2, vwi32);
    llvm::Value *rs2_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(rs2_bits,
                            builder_->CreateVectorSplat(
                                NUM_THREADS, builder_->getInt32(0x80000000u))),
        builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt32(0)),
        "rs2.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs2_lte_rs1;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs2_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmax.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    return builder_->CreateSelect(nan_cond, vwf32_nan, res, "fmax.val");
  });
}

void AOTSIMDBuilder::build_feq_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res = builder_->CreateFCmpUEQ(rs1, rs2, "feq.cmp");
    return builder_->CreateZExt(res, vwi32);
  });
}

void AOTSIMDBuilder::build_flt_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res = builder_->CreateFCmpOLT(rs1, rs2, "feq.cmp");
    return builder_->CreateZExt(res, vwi32);
  });
}

void AOTSIMDBuilder::build_fle_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res = builder_->CreateFCmpOLE(rs1, rs2, "feq.cmp");
    return builder_->CreateZExt(res, vwi32);
  });
}

void AOTSIMDBuilder::build_fclass_s(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *a = builder_->CreateTrunc(rs1, vwi32);

  auto i32_splat = [&](uint32_t val) {
    return builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt32(val));
  };

  llvm::Value *sign =
      builder_->CreateAnd(builder_->CreateLShr(a, i32_splat(31)), i32_splat(1));
  llvm::Value *exp = builder_->CreateAnd(builder_->CreateLShr(a, i32_splat(23)),
                                         i32_splat(0xFF));
  llvm::Value *frac = builder_->CreateAnd(a, i32_splat(0x007FFFFF));

  /* conds */
  llvm::Value *sign_b = builder_->CreateICmpNE(sign, i32_splat(0));
  llvm::Value *inf_or_nan = builder_->CreateICmpEQ(exp, i32_splat(0xFF));
  llvm::Value *subnorm_or_zero = builder_->CreateICmpEQ(exp, i32_splat(0));
  llvm::Value *frac_zero = builder_->CreateICmpEQ(frac, i32_splat(0));
  llvm::Value *frac_non_zero = builder_->CreateNot(frac_zero);

  llvm::Value *is_nan = builder_->CreateAnd(inf_or_nan, frac_non_zero);
  llvm::Value *is_snan = builder_->CreateAnd(
      builder_->CreateICmpEQ(builder_->CreateAnd(a, i32_splat(0x7FC00000)),
                             i32_splat(0x7F800000)),
      builder_->CreateICmpNE(builder_->CreateAnd(a, i32_splat(0x003FFFFF)),
                             i32_splat(0)));

  llvm::Value *bit0 =
      builder_->CreateAnd(builder_->CreateAnd(sign_b, inf_or_nan), frac_zero);
  llvm::Value *bit1 = builder_->CreateAnd(
      builder_->CreateAnd(sign_b, builder_->CreateNot(inf_or_nan)),
      builder_->CreateNot(subnorm_or_zero));
  llvm::Value *bit2 = builder_->CreateAnd(
      builder_->CreateAnd(sign_b, subnorm_or_zero), frac_non_zero);
  llvm::Value *bit3 = builder_->CreateAnd(
      builder_->CreateAnd(sign_b, subnorm_or_zero), frac_zero);
  llvm::Value *bit4 = builder_->CreateAnd(
      builder_->CreateAnd(builder_->CreateNot(sign_b), subnorm_or_zero),
      frac_zero);
  llvm::Value *bit5 = builder_->CreateAnd(
      builder_->CreateAnd(builder_->CreateNot(sign_b), subnorm_or_zero),
      frac_non_zero);
  llvm::Value *bit6 =
      builder_->CreateAnd(builder_->CreateAnd(builder_->CreateNot(sign_b),
                                              builder_->CreateNot(inf_or_nan)),
                          builder_->CreateNot(subnorm_or_zero));
  llvm::Value *bit7 = builder_->CreateAnd(
      builder_->CreateAnd(builder_->CreateNot(sign_b), inf_or_nan), frac_zero);
  llvm::Value *bit8 = builder_->CreateAnd(is_nan, is_snan);
  llvm::Value *bit9 = builder_->CreateAnd(is_nan, builder_->CreateNot(is_snan));

  auto shift_bit = [&](llvm::Value *bit, int pos) -> llvm::Value * {
    return builder_->CreateShl(builder_->CreateZExt(bit, vwi32),
                               i32_splat(pos));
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

  build_gpr_write(v, instr.rd(), amask, builder_->CreateZExt(res, vwi64));
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_fcvt_w_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwf32, vwi32, true, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf32, {rs1},
                                                          instr.rm());
    }
    return builder_->CreateFPToSI(rounded, vwi32);
  });
}

void AOTSIMDBuilder::build_fcvt_s_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwi32, vwf32, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateSIToFP(rs1, vwf32);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_sitofp>(func, vwf32, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_s_wu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwi32, vwf32, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateUIToFP(rs1, vwf32);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_uitofp>(func, vwf32, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_wu_s(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwf32, vwi32, false, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf32, {rs1},
                                                          instr.rm());
    }
    /* clamp negative to zero for unsigned conversion.
     * User guarantees no positive overflow or NaN in production. */
    llvm::Value *clamped = builder_->CreateBinaryIntrinsic(
        llvm::Intrinsic::maxnum, rounded, vwf32_0);
    return builder_->CreateFPToUI(clamped, vwi32);
  });
}

void AOTSIMDBuilder::build_fcvt_l_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwf32, vwi64, true, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf32, {rs1},
                                                          instr.rm());
    }
    return builder_->CreateFPToSI(rounded, vwi64);
  });
}

void AOTSIMDBuilder::build_fcvt_lu_s(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwf32, vwi64, false, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf32, {rs1},
                                                          instr.rm());
    }
    /* clamp negative to zero for unsigned conversion.
     * User guarantees no positive overflow or NaN in production. */
    llvm::Value *clamped = builder_->CreateBinaryIntrinsic(
        llvm::Intrinsic::maxnum, rounded, vwf32_0);
    return builder_->CreateFPToUI(clamped, vwi64);
  });
}

void AOTSIMDBuilder::build_fcvt_s_l(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwi64, vwf32, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateSIToFP(rs1, vwf32);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_sitofp>(func, vwf32, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_s_lu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwi64, vwf32, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateUIToFP(rs1, vwf32);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_uitofp>(func, vwf32, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_s_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwf64, vwf32, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFPTrunc(rs1, vwf32);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_fptrunc>(func, vwf32, {rs1},
                                                             instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_d_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwf32, vwf64, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFPExt(rs1, vwf64);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_fpext>(func, vwf64, {rs1},
                                                           instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_w_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwf64, vwi32, true, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf64, {rs1},
                                                          instr.rm());
    }
    return builder_->CreateFPToSI(rounded, vwi32);
  });
}

void AOTSIMDBuilder::build_fcvt_wu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwf64, vwi32, false, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf64, {rs1},
                                                          instr.rm());
    }
    /* clamp negative to zero for unsigned conversion.
     * User guarantees no positive overflow or NaN in production. */
    llvm::Value *clamped = builder_->CreateBinaryIntrinsic(
        llvm::Intrinsic::maxnum, rounded, vwf64_0);
    return builder_->CreateFPToUI(clamped, vwi32);
  });
}

void AOTSIMDBuilder::build_fcvt_d_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwi32, vwf64, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateSIToFP(rs1, vwf64);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_sitofp>(func, vwf64, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_d_wu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwi32, vwf64, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateUIToFP(rs1, vwf64);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_uitofp>(func, vwf64, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_l_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwf64, vwi64, true, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf64, {rs1},
                                                          instr.rm());
    }
    return builder_->CreateFPToSI(rounded, vwi64);
  });
}

void AOTSIMDBuilder::build_fcvt_lu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwf64, vwi64, false, [&](llvm::Value *rs1) {
    llvm::Value *rounded;
    if (instr.rm() == 0b001) {
      rounded = rs1;
    } else {
      rounded = build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_rint>(func, vwf64, {rs1},
                                                          instr.rm());
    }
    /* clamp negative to zero for unsigned conversion.
     * User guarantees no positive overflow or NaN in production. */
    llvm::Value *clamped = builder_->CreateBinaryIntrinsic(
        llvm::Intrinsic::maxnum, rounded, vwf64_0);
    return builder_->CreateFPToUI(clamped, vwi64);
  });
}

void AOTSIMDBuilder::build_fcvt_d_l(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fcvt(func, instr, vwi64, vwf64, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateSIToFP(rs1, vwf64);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_sitofp>(func, vwf64, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fcvt_d_lu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_fcvt(func, instr, vwi64, vwf64, false, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateUIToFP(rs1, vwf64);
    } else {
      return build_constrained_fp_conversion_mxcsr<
          llvm::Intrinsic::experimental_constrained_uitofp>(func, vwf64, {rs1},
                                                            instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fmadd_d(llvm::Function *func, const RVInstr &instr) {
  build_fuse_d(func, instr, RvFuse::FMADD);
}

void AOTSIMDBuilder::build_fmsub_d(llvm::Function *func, const RVInstr &instr) {
  build_fuse_d(func, instr, RvFuse::FMSUB);
}

void AOTSIMDBuilder::build_fnmadd_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fuse_d(func, instr, RvFuse::FNMADD);
}

void AOTSIMDBuilder::build_fnmsub_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_fuse_d(func, instr, RvFuse::FNMSUB);
}

void AOTSIMDBuilder::build_fadd_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFAdd(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fadd>(
          func, vwf64, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fsub_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFSub(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fsub>(
          func, vwf64, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fmul_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFMul(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fmul>(
          func, vwf64, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fdiv_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    if (is_normal_fop(instr.rm())) {
      return builder_->CreateFDiv(rs1, rs2);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_fdiv>(
          func, vwf64, {rs1, rs2}, instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fsqrt_d(llvm::Function *func, const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    if (is_normal_fop(instr.rm())) {
      return build_fsqrt_xx_rne(rs1);
    } else {
      return build_constrained_fp_mxcsr<
          llvm::Intrinsic::experimental_constrained_sqrt>(func, vwf64, {rs1},
                                                          instr.rm());
    }
  });
}

void AOTSIMDBuilder::build_fsgnj_d(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *smask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *nsmask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    llvm::Value *sign = builder_->CreateAnd(rs2, smask);
    llvm::Value *mag = builder_->CreateAnd(rs1, nsmask);
    return builder_->CreateOr(sign, mag);
  });
}

void AOTSIMDBuilder::build_fsgnjn_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *smask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *nsmask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    llvm::Value *sign = builder_->CreateAnd(builder_->CreateNot(rs2), smask);
    llvm::Value *mag = builder_->CreateAnd(rs1, nsmask);
    return builder_->CreateOr(sign, mag);
  });
}

void AOTSIMDBuilder::build_fsgnjx_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *smask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *nsmask = builder_->CreateVectorSplat(
        NUM_THREADS, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    llvm::Value *sign =
        builder_->CreateAnd(builder_->CreateXor(rs1, rs2), smask);
    llvm::Value *mag = builder_->CreateAnd(rs1, nsmask);
    return builder_->CreateOr(sign, mag);
  });
}

void AOTSIMDBuilder::build_fmin_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs1_lt_rs2 = builder_->CreateFCmpULT(rs1, rs2, "rs1.lt.rs2");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs1_bits = builder_->CreateBitCast(rs1, vwi64);
    llvm::Value *rs1_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(
            rs1_bits,
            builder_->CreateVectorSplat(
                NUM_THREADS, builder_->getInt64(0x8000000000000000ULL))),
        vwi64_0, "rs1.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs1_lt_rs2;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs1_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmin.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    return builder_->CreateSelect(nan_cond, vwf64_nan, res, "fmin.val");
  });
}

void AOTSIMDBuilder::build_fmax_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *rs1_is_nan = builder_->CreateFCmpUNO(rs1, rs1, "rs1.is_nan");
    llvm::Value *rs2_is_nan = builder_->CreateFCmpUNO(rs2, rs2, "rs2.is_nan");
    llvm::Value *rs2_lte_rs1 = builder_->CreateFCmpULT(rs2, rs1, "rs2.lte.rs1");
    llvm::Value *rs1_eq_rs2 = builder_->CreateFCmpUEQ(rs1, rs2, "rs1.eq.rs2");
    llvm::Value *rs2_bits = builder_->CreateBitCast(rs2, vwi64);
    llvm::Value *rs2_sign = builder_->CreateICmpNE(
        builder_->CreateAnd(
            rs2_bits,
            builder_->CreateVectorSplat(
                NUM_THREADS, builder_->getInt64(0x8000000000000000ULL))),
        vwi64_0, "rs2.sign");

    llvm::Value *nan_cond = builder_->CreateAnd(rs1_is_nan, rs2_is_nan);

    llvm::Value *rs1_cond0 = rs2_lte_rs1;
    llvm::Value *rs1_cond1 = builder_->CreateAnd(rs1_eq_rs2, rs2_sign);
    llvm::Value *rs1_cond2 = rs2_is_nan;
    llvm::Value *rs1_cond = builder_->CreateOr(rs1_cond0, rs1_cond1);
    rs1_cond = builder_->CreateOr(rs1_cond, rs1_cond2, "fmax.rs1.cond");

    llvm::Value *res = builder_->CreateSelect(rs1_cond, rs1, rs2);
    return builder_->CreateSelect(nan_cond, vwf64_nan, res, "fmax.val");
  });
}

void AOTSIMDBuilder::build_feq_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res = builder_->CreateFCmpUEQ(rs1, rs2, "feq.cmp");
    return builder_->CreateZExt(res, vwi64);
  });
}

void AOTSIMDBuilder::build_flt_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res = builder_->CreateFCmpOLT(rs1, rs2, "feq.cmp");
    return builder_->CreateZExt(res, vwi64);
  });
}

void AOTSIMDBuilder::build_fle_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res = builder_->CreateFCmpOLE(rs1, rs2, "feq.cmp");
    return builder_->CreateZExt(res, vwi64);
  });
}

void AOTSIMDBuilder::build_fclass_d(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *a = build_gpr_read(v, instr.rs1());

  auto i64_splat = [&](uint64_t val) {
    return builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(val));
  };

  /* sign[63], exp[62:52], frac[51:0] */
  llvm::Value *sign =
      builder_->CreateAnd(builder_->CreateLShr(a, i64_splat(63)), i64_splat(1));
  llvm::Value *exp = builder_->CreateAnd(builder_->CreateLShr(a, i64_splat(52)),
                                         i64_splat(0x7FF));
  llvm::Value *frac = builder_->CreateAnd(a, i64_splat(0x000FFFFFFFFFFFFFULL));

  /* conds */
  llvm::Value *sign_b = builder_->CreateICmpNE(sign, i64_splat(0));
  llvm::Value *inf_or_nan = builder_->CreateICmpEQ(exp, i64_splat(0x7FF));
  llvm::Value *subnorm_or_zero = builder_->CreateICmpEQ(exp, i64_splat(0));
  llvm::Value *frac_zero = builder_->CreateICmpEQ(frac, i64_splat(0));
  llvm::Value *frac_non_zero = builder_->CreateNot(frac_zero);

  llvm::Value *is_nan = builder_->CreateAnd(inf_or_nan, frac_non_zero);
  llvm::Value *is_snan = builder_->CreateAnd(
      builder_->CreateICmpEQ(
          builder_->CreateAnd(a, i64_splat(0x7FF8000000000000ULL)),
          i64_splat(0x7FF0000000000000ULL)),
      builder_->CreateICmpNE(
          builder_->CreateAnd(a, i64_splat(0x0007FFFFFFFFFFFFULL)),
          i64_splat(0)));

  llvm::Value *bit_0 =
      builder_->CreateAnd(builder_->CreateAnd(sign_b, inf_or_nan), frac_zero);
  llvm::Value *bit_1 = builder_->CreateAnd(
      builder_->CreateAnd(sign_b, builder_->CreateNot(inf_or_nan)),
      builder_->CreateNot(subnorm_or_zero));
  llvm::Value *bit_2 = builder_->CreateAnd(
      builder_->CreateAnd(sign_b, subnorm_or_zero), frac_non_zero);
  llvm::Value *bit_3 = builder_->CreateAnd(
      builder_->CreateAnd(sign_b, subnorm_or_zero), frac_zero);
  llvm::Value *bit_4 = builder_->CreateAnd(
      builder_->CreateAnd(builder_->CreateNot(sign_b), subnorm_or_zero),
      frac_zero);
  llvm::Value *bit_5 = builder_->CreateAnd(
      builder_->CreateAnd(builder_->CreateNot(sign_b), subnorm_or_zero),
      frac_non_zero);
  llvm::Value *bit_6 =
      builder_->CreateAnd(builder_->CreateAnd(builder_->CreateNot(sign_b),
                                              builder_->CreateNot(inf_or_nan)),
                          builder_->CreateNot(subnorm_or_zero));
  llvm::Value *bit_7 = builder_->CreateAnd(
      builder_->CreateAnd(builder_->CreateNot(sign_b), inf_or_nan), frac_zero);
  llvm::Value *bit_8 = builder_->CreateAnd(is_nan, is_snan);
  llvm::Value *bit_9 =
      builder_->CreateAnd(is_nan, builder_->CreateNot(is_snan));

  auto shift_bit = [&](llvm::Value *bit, int pos) -> llvm::Value * {
    return builder_->CreateShl(builder_->CreateZExt(bit, vwi64),
                               i64_splat(pos));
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

  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_csrxx(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *res = nullptr;
  if (instr.csr() < CSRFIELD_CORE_END) {
    fmt::print("CSR not supported\n");
    abort();
  } else if (instr.csr() < CSRFIELD_THREAD_END) {
    switch (instr.csr()) {
      case MSCRATCH:
        res = build_mscratch_read(v);
        break;
      case MEPC:
        res = build_mepc_read(v);
        break;
      case MCAUSE:
        res = build_mcause_read(v);
        break;
      case MTVAL:
        res = build_mtval_read(v);
        break;
      case MHARTID:
        res = build_mhartid_read(v);
        break;
      case XLANEID: {
        std::vector<llvm::Constant *> elems;
        for (int i = 0; i < NUM_THREADS; i++) {
          elems.push_back(builder_->getInt64(i));
        }
        res = llvm::ConstantVector::get(elems);
        break;
      }
      default:
        fmt::print("CSR not supported\n");
        abort();
    }
  } else {
    fmt::print("CSR not supported\n");
    abort();
  }
  build_gpr_write(v, instr.rd(), amask, res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_csrrw(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTSIMDBuilder::build_csrrs(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTSIMDBuilder::build_csrrc(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTSIMDBuilder::build_csrrwi(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTSIMDBuilder::build_csrrsi(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTSIMDBuilder::build_csrrci(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

llvm::Value *AOTSIMDBuilder::build_print_vec4(llvm::Value *val,
                                              llvm::StringRef name) {
  llvm::Function *printf_func = module_->getFunction("printf");
  if (!printf_func) {
    llvm::FunctionType *printf_type = llvm::FunctionType::get(i32, ptrt, true);
    printf_func = llvm::Function::Create(
        printf_type, llvm::Function::ExternalLinkage, "printf", *module_);
  }

  std::string format_string = name.str() + ":";
  for (int i = 0; i < NUM_THREADS; i++) {
    format_string += " %llx";
  }
  format_string += "\n";
  llvm::Value *format_str =
      builder_->CreateGlobalString(format_string, "vec4.fmt");

  std::vector<llvm::Value *> printf_args = {format_str};
  for (int i = 0; i < NUM_THREADS; i++) {
    printf_args.push_back(builder_->CreateExtractElement(
        val, builder_->getInt64(i), "printf.ele"));
  }
  return builder_->CreateCall(printf_func, printf_args, "printf.call");
}

llvm::Value *AOTSIMDBuilder::build_print_scalar(llvm::Value *scalar_val,
                                                llvm::StringRef name) {
  llvm::Function *printf_func = module_->getFunction("printf");
  if (!printf_func) {
    llvm::FunctionType *printf_type = llvm::FunctionType::get(i32, ptrt, true);
    printf_func = llvm::Function::Create(
        printf_type, llvm::Function::ExternalLinkage, "printf", *module_);
  }

  std::string format_string = name.str() + ": %llx\n";
  llvm::Value *format_str =
      builder_->CreateGlobalString(format_string, "scalar.fmt");

  std::vector<llvm::Value *> printf_args = {format_str, scalar_val};
  return builder_->CreateCall(printf_func, printf_args, "printf.call");
}

void AOTSIMDBuilder::build_fsa_pri_raise_n(llvm::Function *func,
                                           const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *prio = build_prio_read(v);
  llvm::Value *addend = builder_->getInt64(instr.simm());
  addend = builder_->CreateVectorSplat(NUM_THREADS, addend);
  llvm::Value *res = builder_->CreateAdd(prio, addend);
  llvm::Value *v_6 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(6));
  res = builder_->CreateBinaryIntrinsic(llvm::Intrinsic::smin, res, v_6);
  build_prio_write(v, amask, res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_fsa_pri_lower_n(llvm::Function *func,
                                           const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *prio = build_prio_read(v);
  llvm::Value *addend = builder_->getInt64(instr.simm());
  addend = builder_->CreateVectorSplat(NUM_THREADS, addend);
  llvm::Value *res = builder_->CreateSub(prio, addend);
  llvm::Value *v_0 =
      builder_->CreateVectorSplat(NUM_THREADS, builder_->getInt64(0));
  res = builder_->CreateBinaryIntrinsic(llvm::Intrinsic::smax, res, v_0);
  build_prio_write(v, amask, res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_fsa_pri_reset(llvm::Function *func,
                                         const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  build_prio_write(v, amask, vwi64_0);
  build_pc_plus_4(v, amask);
}

llvm::Value *AOTSIMDBuilder::build_fsa_bar(llvm::Function *func,
                                           const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  build_bmask_write(v, amask, vwi64_1);
  build_pc_plus_4(v, amask);
  /* Flush SSA before branching so both BARRED and DIVERGED paths have
     updated PC and GPR values committed to memory */
  flush_all_ssa(v, amask);
  /* Check if all bmask has been set */
  llvm::Value *bmask = build_bmask_read(v);
  llvm::Value *bmask_i4 = builder_->CreateBitCast(bmask, iw);
  llvm::Value *mask = builder_->getIntN(NUM_THREADS, (1ULL << NUM_THREADS) - 1);
  llvm::Value *all_one = builder_->CreateICmpEQ(
      builder_->getIntN(NUM_THREADS, 0), builder_->CreateXor(bmask_i4, mask));

  llvm::BasicBlock *barBB = llvm::BasicBlock::Create(*context_, "barBB", func);
  llvm::BasicBlock *divergeBB =
      llvm::BasicBlock::Create(*context_, "divergeBB", func);
  llvm::BasicBlock *mergeBB =
      llvm::BasicBlock::Create(*context_, "mergeBB", func);
  builder_->CreateCondBr(all_one, barBB, divergeBB);

  /* barBB */
  builder_->SetInsertPoint(barBB);
  builder_->CreateBr(mergeBB);

  /* divergeBB */
  builder_->SetInsertPoint(divergeBB);
  builder_->CreateBr(mergeBB);

  builder_->SetInsertPoint(mergeBB);

  llvm::PHINode *state = builder_->CreatePHI(i32, 1, "state");

  state->addIncoming(
      builder_->getInt32(static_cast<int>(ExecResult::State::BARRED)), barBB);
  state->addIncoming(
      builder_->getInt32(static_cast<int>(ExecResult::State::DIVERGED)),
      divergeBB);

  llvm::Value *ret = llvm::UndefValue::get(exec_res_t);
  ret = builder_->CreateInsertValue(ret, state, {0});

  return ret;
}

void AOTSIMDBuilder::build_gfx_rop(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *pos = build_gpr_read(v, instr.rs1());
  llvm::Value *depth = build_gpr_read(v, instr.rs2());
  llvm::Value *color = build_gpr_read(v, instr.rs3());
  llvm::Value *warp_ptr = builder_->CreateInBoundsGEP(
      i8, v, builder_->getInt64(VRegOffsets::warp()), "warp.ptr");
  llvm::Value *warp = builder_->CreateLoad(ptrt, warp_ptr, "warp");
  llvm::FunctionType *helper_type =
      llvm::FunctionType::get(voidt, {ptrt, i32, i32, i32}, false);
  llvm::FunctionCallee helper =
      module_->getOrInsertFunction("aot_gfx_rop", helper_type);

  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *mask = builder_->CreateExtractElement(amask, index);
    llvm::BasicBlock *call_bb =
        llvm::BasicBlock::Create(*context_, "gfx.rop.call", func);
    llvm::BasicBlock *next_bb =
        llvm::BasicBlock::Create(*context_, "gfx.rop.next", func);
    builder_->CreateCondBr(mask, call_bb, next_bb);

    builder_->SetInsertPoint(call_bb);
    llvm::Value *lane_pos =
        builder_->CreateTrunc(builder_->CreateExtractElement(pos, index), i32);
    llvm::Value *lane_depth = builder_->CreateTrunc(
        builder_->CreateExtractElement(depth, index), i32);
    llvm::Value *lane_color = builder_->CreateTrunc(
        builder_->CreateExtractElement(color, index), i32);
    builder_->CreateCall(helper, {warp, lane_pos, lane_depth, lane_color});
    builder_->CreateBr(next_bb);

    builder_->SetInsertPoint(next_bb);
  }

  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_gfx_tex(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *u = build_gpr_read(v, instr.rs1());
  llvm::Value *tex_v = build_gpr_read(v, instr.rs2());
  llvm::Value *lod = build_gpr_read(v, instr.rs3());
  llvm::Value *warp_ptr = builder_->CreateInBoundsGEP(
      i8, v, builder_->getInt64(VRegOffsets::warp()), "warp.ptr");
  llvm::Value *warp = builder_->CreateLoad(ptrt, warp_ptr, "warp");
  llvm::FunctionType *helper_type =
      llvm::FunctionType::get(i32, {ptrt, i8, i32, i32, i32}, false);
  llvm::FunctionCallee helper =
      module_->getOrInsertFunction("aot_gfx_tex", helper_type);
  llvm::Value *tex_id = builder_->getInt8(instr.rm());
  llvm::Value *result = llvm::PoisonValue::get(vwi64);

  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *mask = builder_->CreateExtractElement(amask, index);
    llvm::BasicBlock *curr_bb = builder_->GetInsertBlock();
    llvm::BasicBlock *call_bb =
        llvm::BasicBlock::Create(*context_, "gfx.tex.call", func);
    llvm::BasicBlock *next_bb =
        llvm::BasicBlock::Create(*context_, "gfx.tex.next", func);
    builder_->CreateCondBr(mask, call_bb, next_bb);

    builder_->SetInsertPoint(call_bb);
    llvm::Value *lane_u =
        builder_->CreateTrunc(builder_->CreateExtractElement(u, index), i32);
    llvm::Value *lane_v = builder_->CreateTrunc(
        builder_->CreateExtractElement(tex_v, index), i32);
    llvm::Value *lane_lod =
        builder_->CreateTrunc(builder_->CreateExtractElement(lod, index), i32);
    llvm::Value *lane_color = builder_->CreateCall(
        helper, {warp, tex_id, lane_u, lane_v, lane_lod}, "gfx.color");
    lane_color = builder_->CreateZExt(lane_color, i64, "gfx.color.ext");
    llvm::BasicBlock *call_end_bb = builder_->GetInsertBlock();
    builder_->CreateBr(next_bb);

    builder_->SetInsertPoint(next_bb);
    llvm::PHINode *color_phi = builder_->CreatePHI(i64, 2, "gfx.color.phi");
    color_phi->addIncoming(llvm::PoisonValue::get(i64), curr_bb);
    color_phi->addIncoming(lane_color, call_end_bb);
    result = builder_->CreateInsertElement(result, color_phi, index);
  }

  build_gpr_write(v, instr.rd(), amask, result);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_gfx_swap(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *source = build_gpr_read(v, instr.rs1());
  llvm::Value *lanes = build_gpr_read(v, instr.rs2());
  llvm::Value *result = llvm::PoisonValue::get(vwi64);

  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *lane =
        builder_->CreateExtractElement(lanes, index, "swap.lane");
    lane = builder_->CreateTrunc(lane, i32, "swap.lane.i32");
    llvm::Value *value =
        builder_->CreateExtractElement(source, lane, "swap.value");
    result = builder_->CreateInsertElement(result, value, index);
  }

  build_gpr_write(v, instr.rd(), amask, result);
  build_pc_plus_4(v, amask);
}

llvm::Value *AOTSIMDBuilder::build_ecall(llvm::Function *func,
                                         const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  build_dmask_write(v, amask, vwi64_1);
  llvm::Value *cause = builder_->getInt64(ECALL_FROM_M);
  llvm::Value *v_cause =
      builder_->CreateVectorSplat(NUM_THREADS, cause, "ecall.cause");
  build_mcause_write(v, amask, v_cause);

  /* Check if all dmask has been set */
  llvm::Value *dmask = build_dmask_read(v);
  llvm::Value *dmask_i4 = builder_->CreateBitCast(dmask, iw);
  llvm::Value *mask = builder_->getIntN(NUM_THREADS, (1ULL << NUM_THREADS) - 1);
  llvm::Value *all_one = builder_->CreateICmpEQ(
      builder_->getIntN(NUM_THREADS, 0), builder_->CreateXor(dmask_i4, mask));

  llvm::BasicBlock *expBB = llvm::BasicBlock::Create(*context_, "expBB", func);
  llvm::BasicBlock *divergeBB =
      llvm::BasicBlock::Create(*context_, "divergeBB", func);
  llvm::BasicBlock *mergeBB =
      llvm::BasicBlock::Create(*context_, "mergeBB", func);
  builder_->CreateCondBr(all_one, expBB, divergeBB);

  /* expBB */
  builder_->SetInsertPoint(expBB);
  builder_->CreateBr(mergeBB);

  /* divergeBB */
  builder_->SetInsertPoint(divergeBB);
  flush_all_ssa(v, amask);
  builder_->CreateBr(mergeBB);

  /* mergeBB */
  builder_->SetInsertPoint(mergeBB);
  llvm::PHINode *state = builder_->CreatePHI(i32, 1, "state");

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

void AOTSIMDBuilder::build_czero_eqz(llvm::Function *func,
                                     const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *cmp_res = builder_->CreateICmpEQ(rs2, vwi64_0);
  llvm::Value *result = builder_->CreateSelect(cmp_res, vwi64_0, rs1);
  build_gpr_write(v, instr.rd(), amask, result);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_czero_neq(llvm::Function *func,
                                     const RVInstr &instr) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *cmp_res = builder_->CreateICmpNE(rs2, vwi64_0);
  llvm::Value *result = builder_->CreateSelect(cmp_res, vwi64_0, rs1);
  build_gpr_write(v, instr.rd(), amask, result);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_amo_w(llvm::Function *func, const RVInstr &instr,
                                 llvm::AtomicRMWInst::BinOp op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *v_rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *v_rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *v_dmi = build_dmi_read(v);
  llvm::Value *v_addr = builder_->CreateAdd(v_dmi, v_rs1);
  llvm::Value *v_res = llvm::UndefValue::get(vwi64);
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *addr = builder_->CreateExtractElement(v_addr, index);
    llvm::Value *val = builder_->CreateExtractElement(v_rs2, index);
    llvm::Value *mask = builder_->CreateExtractElement(amask, index);

    llvm::BasicBlock *curr_bb = builder_->GetInsertBlock();
    llvm::BasicBlock *amo_bb =
        llvm::BasicBlock::Create(*context_, "amoBB", func);
    llvm::BasicBlock *next_bb =
        llvm::BasicBlock::Create(*context_, "nextBB", func);

    /* inactive lanes will be skipped and go to nextBB */
    builder_->CreateCondBr(mask, amo_bb, next_bb);

    builder_->SetInsertPoint(amo_bb);
    llvm::Value *host_addr = builder_->CreateIntToPtr(addr, ptrt);
    llvm::Value *val_32 = builder_->CreateTrunc(val, i32);
    llvm::Value *res_32 =
        builder_->CreateAtomicRMW(op, host_addr, val_32, llvm::Align(4),
                                  llvm::AtomicOrdering::SequentiallyConsistent);
    llvm::Value *res = builder_->CreateSExt(res_32, i64);
    llvm::BasicBlock *amo_end_bb = builder_->GetInsertBlock();
    builder_->CreateBr(next_bb);

    builder_->SetInsertPoint(next_bb);
    llvm::PHINode *phi = builder_->CreatePHI(i64, 2, "amo.phi");
    phi->addIncoming(llvm::PoisonValue::get(i64), curr_bb);
    phi->addIncoming(res, amo_end_bb);

    v_res = builder_->CreateInsertElement(v_res, phi, index);
  }
  build_gpr_write(v, instr.rd(), amask, v_res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_amo_d(llvm::Function *func, const RVInstr &instr,
                                 llvm::AtomicRMWInst::BinOp op) {
  llvm::Value *v = get_vreg_ptr(func);
  llvm::Value *amask = build_amask_read(v);
  llvm::Value *v_rs1 = build_gpr_read(v, instr.rs1());
  llvm::Value *v_rs2 = build_gpr_read(v, instr.rs2());
  llvm::Value *v_dmi = build_dmi_read(v);
  llvm::Value *v_addr = builder_->CreateAdd(v_dmi, v_rs1);
  llvm::Value *v_res = llvm::UndefValue::get(vwi64);
  for (int i = 0; i < NUM_THREADS; i++) {
    llvm::Value *index = builder_->getInt64(i);
    llvm::Value *addr = builder_->CreateExtractElement(v_addr, index);
    llvm::Value *val = builder_->CreateExtractElement(v_rs2, index);
    llvm::Value *mask = builder_->CreateExtractElement(amask, index);

    llvm::BasicBlock *curr_bb = builder_->GetInsertBlock();
    llvm::BasicBlock *amo_bb =
        llvm::BasicBlock::Create(*context_, "amoBB", func);
    llvm::BasicBlock *next_bb =
        llvm::BasicBlock::Create(*context_, "nextBB", func);

    /* inactive lanes will be skipped and go to nextBB */
    builder_->CreateCondBr(mask, amo_bb, next_bb);

    builder_->SetInsertPoint(amo_bb);
    llvm::Value *host_addr = builder_->CreateIntToPtr(addr, ptrt);
    llvm::Value *res =
        builder_->CreateAtomicRMW(op, host_addr, val, llvm::Align(8),
                                  llvm::AtomicOrdering::SequentiallyConsistent);
    llvm::BasicBlock *amo_end_bb = builder_->GetInsertBlock();
    builder_->CreateBr(next_bb);

    builder_->SetInsertPoint(next_bb);
    llvm::PHINode *phi = builder_->CreatePHI(i64, 2, "amo.phi");
    phi->addIncoming(llvm::PoisonValue::get(i64), curr_bb);
    phi->addIncoming(res, amo_end_bb);

    v_res = builder_->CreateInsertElement(v_res, phi, index);
  }
  build_gpr_write(v, instr.rd(), amask, v_res);
  build_pc_plus_4(v, amask);
}

void AOTSIMDBuilder::build_amoswap_w(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Xchg);
}

void AOTSIMDBuilder::build_amoadd_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Add);
}

void AOTSIMDBuilder::build_amoxor_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Xor);
}

void AOTSIMDBuilder::build_amoand_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::And);
}

void AOTSIMDBuilder::build_amoor_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Or);
}

void AOTSIMDBuilder::build_amomin_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Min);
}

void AOTSIMDBuilder::build_amomax_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Max);
}

void AOTSIMDBuilder::build_amominu_w(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::UMin);
}

void AOTSIMDBuilder::build_amomaxu_w(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::UMax);
}

void AOTSIMDBuilder::build_amoswap_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Xchg);
}

void AOTSIMDBuilder::build_amoadd_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Add);
}

void AOTSIMDBuilder::build_amoxor_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Xor);
}

void AOTSIMDBuilder::build_amoand_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::And);
}

void AOTSIMDBuilder::build_amoor_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Or);
}

void AOTSIMDBuilder::build_amomin_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Min);
}

void AOTSIMDBuilder::build_amomax_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Max);
}

void AOTSIMDBuilder::build_amominu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::UMin);
}

void AOTSIMDBuilder::build_amomaxu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::UMax);
}

void AOTSIMDBuilder::build_instr(llvm::Function *func, const RVInstr &inst) {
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
    case JAL:
      build_jal(func, inst);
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
    default:
      fmt::print("Unsupported instruction type {}\n",
                 static_cast<int>(inst.type()));
      abort();
  }
}

void AOTSIMDBuilder::build_block_call(llvm::BasicBlock *BB,
                                      llvm::Function *func, llvm::Value *vreg) {
  llvm::IRBuilder<>::InsertPointGuard guard(*builder_);
  builder_->SetInsertPoint(BB);
  llvm::Value *ret = builder_->CreateCall(func, {vreg});
  restore_mxcsr_rm();
  flush_all_ssa(vreg, build_amask_read(vreg));
  builder_->CreateRet(ret);
}

llvm::BasicBlock *AOTSIMDBuilder::build_uniform_uncond_jump(
    llvm::Function *func, uint64_t pc) {
  llvm::BasicBlock *TBB =
      llvm::BasicBlock::Create(*context_, fmt::format("j_{:x}_TBB", pc), func);
  builder_->CreateBr(TBB);
  builder_->SetInsertPoint(TBB);
  return TBB;
}

/* uniform check is done in `build_branch` */
void AOTSIMDBuilder::build_opt_ret(llvm::Function *func, llvm::Value *uniform) {
  llvm::BasicBlock *retBB = llvm::BasicBlock::Create(*context_, "retBB", func);
  llvm::BasicBlock *normalBB =
      llvm::BasicBlock::Create(*context_, "normalBB", func);
  builder_->CreateCondBr(uniform, normalBB, retBB);

  /* retBB */
  builder_->SetInsertPoint(retBB);
  llvm::Value *ret = build_exec_result(ExecResult::State::DIVERGED);
  restore_mxcsr_rm();
  llvm::Value *vreg = get_vreg_ptr(func);
  flush_all_ssa(vreg, build_amask_read(vreg));
  builder_->CreateRet(ret);

  /* normalBB */
  builder_->SetInsertPoint(normalBB);
}

llvm::BasicBlock *AOTSIMDBuilder::build_uniform_br_cond_jump(
    llvm::Function *func, llvm::Value *cond, uint64_t pc) {
  llvm::BasicBlock *NTBB = llvm::BasicBlock::Create(
      *context_, fmt::format("br_{:x}_NTBB", pc), func);
  llvm::BasicBlock *TBB =
      llvm::BasicBlock::Create(*context_, fmt::format("br_{:x}_TBB", pc), func);
  builder_->CreateCondBr(cond, TBB, NTBB);
  builder_->SetInsertPoint(NTBB);
  return TBB;
}

std::unique_ptr<llvm::LLVMContext> AOTSIMDBuilder::take_context() {
  return std::move(context_);
}

std::unique_ptr<llvm::Module> AOTSIMDBuilder::take_module() {
  return std::move(module_);
}

void AOTSIMDBuilder::verify_module() {
  std::string str;
  llvm::raw_string_ostream os(str);
  if (llvm::verifyModule(*module_, &os)) {
    llvm::errs() << "LLVM module verification failed:\n" << str << "\n";
    module_->print(llvm::errs(), nullptr);
    abort();
  }
}

void AOTSIMDBuilder::print_module() { module_->print(llvm::outs(), nullptr); }

std::string AOTSIMDBuilder::dump_module() const {
  std::string res;
  llvm::raw_string_ostream os(res);
  module_->print(os, nullptr);
  return res;
}

std::unique_ptr<llvm::TargetMachine> AOTSIMDBuilder::get_target_machine() {
  auto jtmb = llvm::cantFail(llvm::orc::JITTargetMachineBuilder::detectHost());
  auto tm = llvm::cantFail(jtmb.createTargetMachine());
  return tm;
}

void AOTSIMDBuilder::optimize_module() {
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  auto tm = get_target_machine();
  module_->setDataLayout(tm->createDataLayout());
  llvm::PassBuilder PB(tm.get());
  PB.registerModuleAnalyses(MAM);
  PB.registerCGSCCAnalyses(CGAM);
  PB.registerFunctionAnalyses(FAM);
  PB.registerLoopAnalyses(LAM);
  PB.crossRegisterProxies(LAM, FAM, CGAM, MAM);
  llvm::ModulePassManager MPM =
      PB.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
  MPM.run(*module_, MAM);
}

std::unique_ptr<llvm::IRBuilder<>::InsertPointGuard>
AOTSIMDBuilder::insert_point_guard() {
  return std::make_unique<llvm::IRBuilder<>::InsertPointGuard>(*builder_);
}

std::string AOTSIMDBuilder::dump_asm() {
  auto tm = get_target_machine();
  module_->setDataLayout(tm->createDataLayout());
  llvm::SmallString<0> asm_out;
  llvm::raw_svector_ostream os(asm_out);
  llvm::legacy::PassManager PM;
  tm->addPassesToEmitFile(PM, os, nullptr, llvm::CodeGenFileType::AssemblyFile);
  PM.run(*module_);
  return std::string(asm_out.str());
}
AOTSIMDBuilder::InstType AOTSIMDBuilder::is_terminate(InstrType type) {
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

uint64_t AOTSIMDBuilder::get_branch_target(const RVInstr &inst, uint64_t pc) {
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

std::string AOTSIMDBuilder::func_name(uint64_t pc) {
  return fmt::format("pc_{:x}_entry", pc);
}

void AOTSIMDBuilder::terminator_with_target_uncond(llvm::Function *func,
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
    unlinked_BB_.push_back({taken_addr, TBB, get_vreg_ptr(func)});
    return;
  }
  build_block_call(TBB, target_it->second, get_vreg_ptr(func));
}

void AOTSIMDBuilder::terminator_with_target_cond(llvm::Function *func,
                                                 const RVInstr &inst,
                                                 uint64_t pc) {
#ifdef SIMTSIM_TRACE
  build_trace_instr(func, get_instr_class(inst));
#endif
  std::pair<llvm::Value *, llvm::Value *> ret;
  switch (inst.type()) {
    case BEQ:
      ret = build_beq(func, inst);
      break;
    case BNE:
      ret = build_bne(func, inst);
      break;
    case BLT:
      ret = build_blt(func, inst);
      break;
    case BGE:
      ret = build_bge(func, inst);
      break;
    case BLTU:
      ret = build_bltu(func, inst);
      break;
    case BGEU:
      ret = build_bgeu(func, inst);
      break;
    default:
      fmt::print("Unsupported terminator with target type\n");
      abort();
  }
  build_opt_ret(func, ret.first);
  uint64_t taken_addr = get_branch_target(inst, pc);
  uint64_t not_taken_addr = pc + 4;
  llvm::BasicBlock *TBB = build_uniform_br_cond_jump(func, ret.second, pc + 4);

  auto fall_it = func_cache_.find(not_taken_addr);
  if (fall_it == func_cache_.end()) {
    block_queue_.push(not_taken_addr);
  }

  auto target_it = func_cache_.find(taken_addr);
  if (target_it == func_cache_.end()) {
    block_queue_.push(taken_addr);
    unlinked_BB_.push_back({taken_addr, TBB, get_vreg_ptr(func)});
    return;
  }

  auto guard = insert_point_guard();
  build_block_call(TBB, target_it->second, get_vreg_ptr(func));
  guard.reset();
}

void AOTSIMDBuilder::terminator(llvm::Function *func, const RVInstr &inst) {
#ifdef SIMTSIM_TRACE
  build_trace_instr(func, get_instr_class(inst));
#endif
  llvm::Value *ret = nullptr;
  switch (inst.type()) {
    case ECALL:
      ret = build_ecall(func, inst);
      break;
    case FSA_BAR:
      ret = build_fsa_bar(func, inst);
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

void AOTSIMDBuilder::compile_block(const ExecSection &sec, uint64_t offset) {
  uint32_t start_check = *reinterpret_cast<const uint32_t *>(&sec.data[offset]);
  if (start_check == 0) {
    return;
  }

  RVInstr inst;
  int terminated = false;
  llvm::Function *func = build_start_aot(func_name(sec.addr + offset));
  func_cache_[sec.addr + offset] = func;

  while (offset < sec.size) {
    uint64_t pc = sec.addr + offset;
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

void AOTSIMDBuilder::translate(const std::vector<ExecSection> &sections) {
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

  for (const auto &[pc, BB, vreg] : unlinked_BB_) {
    auto func_it = func_cache_.find(pc);
    assert(func_it != func_cache_.end());
    build_block_call(BB, func_it->second, vreg);
  }

  verify_module();
}

void AOTSIMDBuilder::finalize() {
  unopt_ir_ = dump_module();
  optimize_module();
  opt_ir_ = dump_module();
  /* opt_asm_ = dump_asm(); */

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

const AOTCache &AOTSIMDBuilder::get_aot_cache() const { return aot_cache_; }

const std::string &AOTSIMDBuilder::get_opt_ir() const { return opt_ir_; }

const std::string &AOTSIMDBuilder::get_unopt_ir() const { return unopt_ir_; }

const std::string &AOTSIMDBuilder::get_opt_asm() const { return opt_asm_; }
