#include "riscv_aot_cuda.h"

#include <bit>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>

#include "decode.h"
#include "fmt/core.h"
#include "gfx/types.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/CommandFlags.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Passes/StandardInstrumentations.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/SubtargetFeature.h"
#include "types.h"
#include "warp_size.h"
namespace cuda {
AOTCUDABuilder::AOTCUDABuilder(bool sremap, bool gfx)
    : sremap_(sremap), gfx_(gfx) {
  context_ = std::make_unique<llvm::LLVMContext>();
  module_ = std::make_unique<llvm::Module>("AOTCUDA", *context_);
  builder_ = std::make_unique<llvm::IRBuilder<>>(*context_);

  llvm::LLVMContext &ctx = *context_;
  voidt = llvm::Type::getVoidTy(ctx);
  i1 = llvm::Type::getInt1Ty(ctx);
  i4 = llvm::Type::getIntNTy(ctx, 4);
  i8 = llvm::Type::getInt8Ty(ctx);
  i16 = llvm::Type::getInt16Ty(ctx);
  i32 = llvm::Type::getInt32Ty(ctx);
  i64 = llvm::Type::getInt64Ty(ctx);
  f16 = llvm::Type::getHalfTy(ctx);
  f32 = llvm::Type::getFloatTy(ctx);
  f64 = llvm::Type::getDoubleTy(ctx);
  ptrt = llvm::PointerType::getUnqual(ctx);

  i8_0 = builder_->getInt8(0);
  i16_0 = builder_->getInt16(0);
  i32_0 = builder_->getInt32(0);
  i32_1 = builder_->getInt32(1);
  i64_0 = builder_->getInt64(0);
  i64_1 = builder_->getInt64(1);
  f32_0 = llvm::ConstantFP::get(llvm::Type::getFloatTy(*context_), 0.0);
  f64_0 = llvm::ConstantFP::get(llvm::Type::getDoubleTy(*context_), 0.0);
  f32_1 = llvm::ConstantFP::get(llvm::Type::getFloatTy(*context_), 1.0);
  f64_1 = llvm::ConstantFP::get(llvm::Type::getDoubleTy(*context_), 1.0);
  f32_nan = llvm::ConstantFP::getNaN(llvm::Type::getFloatTy(*context_));
  f64_nan = llvm::ConstantFP::getNaN(llvm::Type::getDoubleTy(*context_));
  exec_res_normal = builder_->getInt32(0);
  exec_res_exception = builder_->getInt32(1);

  mem_base_ssa_ = nullptr;
  mhartid_ssa_ = nullptr;
  mscratch_ssa_ = nullptr;

  stack_base_ssa_ = nullptr;
  stack_size_ssa_ = nullptr;
  stack_end_ssa_ = nullptr;
  bw_stack_ssa_ = nullptr;
  mask_stack_ssa_ = nullptr;
  mask_base_ssa_ = nullptr;

  module_->setTargetTriple("nvptx64-nvidia-cuda");
  module_->setDataLayout("e-i64:64-i128:128-v16:16-v32:32-n16:32:64");

  LLVMInitializeNVPTXTargetInfo();
  LLVMInitializeNVPTXTarget();
  LLVMInitializeNVPTXTargetMC();
  LLVMInitializeNVPTXAsmPrinter();
}

llvm::Function *AOTCUDABuilder::build_dispatch_func() {
  /* Build the device-op helpers first so dispatch can call them. */
  if (gfx_) {
    build_gfx_op_functions();
  }

  /* dispatch ABI: (pc, mem_base, mhartid, mscratch); gfx appends the per-launch
     context (internal_fb_base, lane_base, packed_base, rop_atomic). The shader
     reads its stack base from the info struct (GfxVSInfo/GfxFSInfo.stack_base),
     so no stack arena is passed here. Must match the extern dispatch decl in
     aot_gfx.cu. */
  llvm::SmallVector<llvm::Type *> args = {i64, ptrt, i64, i64};
  if (gfx_) {
    args.append({i64, i32, i64, i32});
  }
  llvm::FunctionType *func_type = llvm::FunctionType::get(voidt, args, false);
  llvm::Function *func = llvm::Function::Create(
      func_type, llvm::Function::ExternalLinkage, "dispatch", *module_);
  func->getArg(0)->setName("pc");
  func->getArg(1)->setName("mem_base");
  func->getArg(2)->setName("mhartid");
  func->getArg(3)->setName("mscratch");

  llvm::BasicBlock *entry =
      llvm::BasicBlock::Create(*context_, "dispatch_entry", func);
  builder_->SetInsertPoint(entry);

  pc_alloca_ = builder_->CreateAlloca(i64, nullptr, "pc.alloca");
  gpr_allocas_[0] = nullptr;
  for (int i = 1; i < 32; ++i) {
    gpr_allocas_[i] =
        builder_->CreateAlloca(i64, nullptr, fmt::format("gpr{}.alloca", i));
  }

  builder_->CreateStore(func->getArg(0), pc_alloca_);
  for (int i = 1; i < 32; ++i) {
    builder_->CreateStore(i64_0, gpr_allocas_[i]);
  }

  mem_base_ssa_ =
      builder_->CreatePtrToInt(func->getArg(1), i64, "mem_base.val");
  mhartid_ssa_ = func->getArg(2);
  mscratch_ssa_ = func->getArg(3);

  if (gfx_) {
    func->getArg(4)->setName("internal_fb_base");
    func->getArg(5)->setName("lane_base");
    func->getArg(6)->setName("packed_base");
    func->getArg(7)->setName("rop_atomic");
    gfx_internal_fb_ssa_ = func->getArg(4);
    gfx_lane_base_ssa_ = func->getArg(5);
    gfx_packed_base_ssa_ = func->getArg(6);
    gfx_rop_atomic_ssa_ = func->getArg(7);
    /* Graphics never installs a StackRemapper, and the shader self-assigns its
       stack from the info struct, so the stack is just mem_base + addr like any
       other access. Skip the WGInfo sremap setup. */
    return func;
  }

  if (sremap_) {
    /* Load stack parameters from WGInfo; mscratch holds a simulated address. */
    llvm::Value *wginfo_addr =
        builder_->CreateAdd(mem_base_ssa_, mscratch_ssa_, "wginfo.addr");
    llvm::Value *wginfo_ptr =
        builder_->CreateIntToPtr(wginfo_addr, ptrt, "wginfo");
    auto load_field = [&](size_t off, llvm::Type *ty, const char *name) {
      llvm::Value *ptr =
          builder_->CreateInBoundsGEP(i8, wginfo_ptr, builder_->getInt64(off));
      return builder_->CreateLoad(ty, ptr, name);
    };
    stack_base_ssa_ =
        load_field(offsetof(WGInfo, stack_base), i64, "stack_base");
    llvm::Value *stack_size32 =
        load_field(offsetof(WGInfo, stack_size), i32, "stack_size");
    stack_size_ssa_ = builder_->CreateZExt(stack_size32, i64, "stack_size64");
    llvm::Value *num_threads32 =
        load_field(offsetof(WGInfo, num_threads), i32, "num_threads");
    llvm::Value *num_threads =
        builder_->CreateZExt(num_threads32, i64, "num_threads64");

    /* stack_end = stack_base + num_threads * stack_size - 1 */
    stack_end_ssa_ = builder_->CreateSub(
        builder_->CreateAdd(stack_base_ssa_,
                            builder_->CreateMul(num_threads, stack_size_ssa_)),
        i64_1, "stack_end");

    /* bit_width_stack = cttz(stack_size) since stack_size is a power of two */
    llvm::Function *cttz_fn = llvm::Intrinsic::getOrInsertDeclaration(
        module_.get(), llvm::Intrinsic::cttz, {i64});
    bw_stack_ssa_ = builder_->CreateCall(
        cttz_fn, {stack_size_ssa_, builder_->getInt1(true)}, "bw_stack");

    /* mask_stack = (1 << bw_stack) - 1 */
    mask_stack_ssa_ = builder_->CreateSub(
        builder_->CreateShl(i64_1, bw_stack_ssa_), i64_1, "mask_stack");

    /* mask_base = ~((mask_tid << bw_stack) | mask_stack) */
    /* mask_tid = NUM_THREADS - 1 */
    llvm::Value *mask_tid = builder_->getInt64(NUM_THREADS - 1);
    mask_base_ssa_ = builder_->CreateNot(
        builder_->CreateOr(builder_->CreateShl(mask_tid, bw_stack_ssa_),
                           mask_stack_ssa_),
        "mask_base");
  }

  return func;
}

template <typename OpBuilder>
void AOTCUDABuilder::build_itype(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *imm = builder_->getInt64(instr.simm());
  llvm::Value *res = op(rs1, imm);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

template <typename OpBuilder>
void AOTCUDABuilder::build_rtype(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  llvm::Value *res = op(rs1, rs2);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

template <typename OpBuilder>
void AOTCUDABuilder::build_itype_32(llvm::Function *func, const RVInstr &instr,
                                    OpBuilder op) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  rs1 = builder_->CreateTrunc(rs1, i32);
  llvm::Value *imm = builder_->getInt64(instr.simm());
  imm = builder_->CreateTrunc(imm, i32);
  llvm::Value *res = op(rs1, imm);
  res = builder_->CreateSExt(res, i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

template <typename OpBuilder>
void AOTCUDABuilder::build_rtype_32(llvm::Function *func, const RVInstr &instr,
                                    OpBuilder op) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  rs1 = builder_->CreateTrunc(rs1, i32);
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  rs2 = builder_->CreateTrunc(rs2, i32);
  llvm::Value *res = op(rs1, rs2);
  res = builder_->CreateSExt(res, i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

template <int NumOp, typename OpBuilder>
void AOTCUDABuilder::build_float(llvm::Function *func, const RVInstr &instr,
                                 OpBuilder op) {
  llvm::Value *rs1 = nullptr, *rs2 = nullptr;

  if constexpr (NumOp >= 1) {
    rs1 = build_gpr_read(instr.rs1());
    rs1 = builder_->CreateTrunc(rs1, i32);
    rs1 = builder_->CreateBitCast(rs1, f32);
  }
  if constexpr (NumOp >= 2) {
    rs2 = build_gpr_read(instr.rs2());
    rs2 = builder_->CreateTrunc(rs2, i32);
    rs2 = builder_->CreateBitCast(rs2, f32);
  }

  llvm::Value *res = nullptr;
  if constexpr (NumOp == 1) {
    res = op(rs1);
  } else if constexpr (NumOp == 2) {
    res = op(rs1, rs2);
  }

  unsigned bitwidth = res->getType()->getPrimitiveSizeInBits();
  if (bitwidth == 32) {
    res = builder_->CreateBitCast(res, i32);
    res = builder_->CreateZExt(res, i64);
  } else {
    res = builder_->CreateBitCast(res, i64);
  }

  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

template <int NumOp, typename OpBuilder>
void AOTCUDABuilder::build_double(llvm::Function *func, const RVInstr &instr,
                                  OpBuilder op) {
  llvm::Value *rs1 = nullptr, *rs2 = nullptr;

  if constexpr (NumOp >= 1) {
    rs1 = build_gpr_read(instr.rs1());
    rs1 = builder_->CreateBitCast(rs1, f64);
  }
  if constexpr (NumOp >= 2) {
    rs2 = build_gpr_read(instr.rs2());
    rs2 = builder_->CreateBitCast(rs2, f64);
  }

  llvm::Value *res = nullptr;
  if constexpr (NumOp == 1) {
    res = op(rs1);
  } else if constexpr (NumOp == 2) {
    res = op(rs1, rs2);
  }

  unsigned bitwidth = res->getType()->getPrimitiveSizeInBits();
  if (bitwidth == 32) {
    res = builder_->CreateBitCast(res, i32);
    res = builder_->CreateZExt(res, i64);
  } else {
    res = builder_->CreateBitCast(res, i64);
  }

  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

llvm::Value *AOTCUDABuilder::build_gpr_read(int gpr) {
  if (gpr == 0) {
    return i64_0;
  }
  return builder_->CreateLoad(i64, gpr_allocas_[gpr], "");
}

llvm::Value *AOTCUDABuilder::build_pc_read() {
  return builder_->CreateLoad(i64, pc_alloca_, "");
}

llvm::Value *AOTCUDABuilder::build_mscratch_read() { return mscratch_ssa_; }

llvm::Value *AOTCUDABuilder::build_mhartid_read() { return mhartid_ssa_; }

llvm::Value *AOTCUDABuilder::build_mem_base_read() { return mem_base_ssa_; }

void AOTCUDABuilder::build_gpr_write(int gpr, llvm::Value *val) {
  if (gpr == 0) {
    return;
  }
  builder_->CreateStore(val, gpr_allocas_[gpr]);
}

void AOTCUDABuilder::build_pc_write(llvm::Value *val) {
  // Report a misaligned target at the jump, before linking or dispatching it.
  if (loaded_) {
    auto *aligned = builder_->CreateICmpEQ(builder_->CreateAnd(val, 3), i64_0);
    auto *next = build_cond_br(get_basic_block()->getParent(), aligned);
    build_trap(INSTRUCTION_ADDRESS_MISALIGNED, val);
    builder_->CreateRetVoid();
    builder_->SetInsertPoint(next);
  }
  if (suppress_pc_write_) {
    suppress_pc_write_ = false;
    return;
  }
  builder_->CreateStore(val, pc_alloca_);
}

void AOTCUDABuilder::build_jal(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *pc = build_pc_read();
  llvm::Value *pc_plus_4 = builder_->CreateAdd(pc, builder_->getInt64(4));
  build_gpr_write(instr.rd(), pc_plus_4);
  llvm::Value *simm = builder_->getInt64(instr.simm());
  llvm::Value *next_pc = builder_->CreateAdd(pc, simm);
  build_pc_write(next_pc);
}

void AOTCUDABuilder::build_jalr(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *pc = build_pc_read();
  llvm::Value *pc_plus_4 = builder_->CreateAdd(pc, builder_->getInt64(4));
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *simm = builder_->getInt64(instr.simm());
  llvm::Value *next_pc = builder_->CreateAdd(rs1, simm);
  next_pc = builder_->CreateAnd(next_pc, builder_->getInt64(~uint64_t{1}));
  build_gpr_write(instr.rd(), pc_plus_4);
  build_pc_write(next_pc);
}

llvm::BasicBlock *AOTCUDABuilder::build_cond_br(llvm::Function *func,
                                                llvm::Value *cond) {
  llvm::BasicBlock *TBB = llvm::BasicBlock::Create(*context_, "TBB", func);
  llvm::BasicBlock *NTBB = llvm::BasicBlock::Create(*context_, "NTBB", func);
  builder_->CreateCondBr(cond, TBB, NTBB);
  builder_->SetInsertPoint(NTBB);
  return TBB;
}

template <typename CmpBuilder>
llvm::BasicBlock *AOTCUDABuilder::build_branch(llvm::Function *func,
                                               const RVInstr &instr,
                                               CmpBuilder cmp) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  llvm::Value *curr_pc = build_pc_read();
  llvm::Value *simm = builder_->getInt64(instr.simm());
  llvm::Value *const4 = builder_->getInt64(4);
  llvm::Value *cond = cmp(rs1, rs2);
  llvm::Value *addend = builder_->CreateSelect(cond, simm, const4);
  llvm::Value *next_pc = builder_->CreateAdd(curr_pc, addend);
  build_pc_write(next_pc);
  return build_cond_br(func, cond);
}

llvm::BasicBlock *AOTCUDABuilder::build_beq(llvm::Function *func,
                                            const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpEQ(rs1, rs2);
  });
}

llvm::BasicBlock *AOTCUDABuilder::build_bne(llvm::Function *func,
                                            const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpNE(rs1, rs2);
  });
}

llvm::BasicBlock *AOTCUDABuilder::build_blt(llvm::Function *func,
                                            const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpSLT(rs1, rs2);
  });
}

llvm::BasicBlock *AOTCUDABuilder::build_bge(llvm::Function *func,
                                            const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpSGE(rs1, rs2);
  });
}

llvm::BasicBlock *AOTCUDABuilder::build_bltu(llvm::Function *func,
                                             const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpULT(rs1, rs2);
  });
}

llvm::BasicBlock *AOTCUDABuilder::build_bgeu(llvm::Function *func,
                                             const RVInstr &instr) {
  return build_branch(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateICmpUGE(rs1, rs2);
  });
}

#ifdef SIMTSIM_TRACE
void AOTCUDABuilder::build_trace_instr(InstrClass cls) {
  llvm::Function *helper = module_->getFunction("aot_trace_instr");
  if (!helper) {
    llvm::FunctionType *type = llvm::FunctionType::get(voidt, {i32}, false);
    helper = llvm::Function::Create(type, llvm::Function::ExternalLinkage,
                                    "aot_trace_instr", *module_);
  }
  builder_->CreateCall(helper, {builder_->getInt32(static_cast<int>(cls))});
}

void AOTCUDABuilder::build_trace_mem(llvm::Value *addr) {
  llvm::Function *helper = module_->getFunction("aot_trace_mem");
  if (!helper) {
    llvm::FunctionType *type = llvm::FunctionType::get(voidt, {i64}, false);
    helper = llvm::Function::Create(type, llvm::Function::ExternalLinkage,
                                    "aot_trace_mem", *module_);
  }
  builder_->CreateCall(helper, {addr});
}
#endif

llvm::Value *AOTCUDABuilder::build_memory_ptr(llvm::Value *addr,
                                              llvm::Type *type, bool store) {
  if (loaded_) {
    auto check = module_->getOrInsertFunction("checked_address", i64, i64, i64,
                                              i64, i32, i32);
    addr = builder_->CreateCall(
        check, {mem_base_ssa_, addr, build_pc_read(),
                builder_->getInt32(type->getScalarSizeInBits() / 8),
                builder_->getInt32(store)});
  } else {
    addr = builder_->CreateAdd(addr, mem_base_ssa_);
  }
  return builder_->CreateIntToPtr(addr, ptrt);
}

void AOTCUDABuilder::build_load(llvm::Function *func, const RVInstr &instr,
                                llvm::Type *type, bool sext) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *imm = builder_->getInt64(instr.simm());
  llvm::Value *addr = builder_->CreateAdd(rs1, imm);
  llvm::Value *ptr;
  if (gfx_) {
    ptr = build_gfx_ptr(addr);
  } else {
    addr = build_remap_addr(addr);
#ifdef SIMTSIM_TRACE
    build_trace_mem(addr);
#endif
    ptr = build_memory_ptr(addr, type, false);
  }
  llvm::Value *res = builder_->CreateLoad(type, ptr);
  res = sext ? builder_->CreateSExt(res, i64) : builder_->CreateZExt(res, i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_store(llvm::Function *func, const RVInstr &instr,
                                 llvm::Type *type) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *imm = builder_->getInt64(instr.simm());
  llvm::Value *addr = builder_->CreateAdd(rs1, imm);
  llvm::Value *ptr;
  if (gfx_) {
    ptr = build_gfx_ptr(addr);
  } else {
    addr = build_remap_addr(addr);
#ifdef SIMTSIM_TRACE
    build_trace_mem(addr);
#endif
    ptr = build_memory_ptr(addr, type, true);
  }
  llvm::Value *val = builder_->CreateTrunc(build_gpr_read(instr.rs2()), type);
  builder_->CreateStore(val, ptr);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_ld(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i64, true);
}

void AOTCUDABuilder::build_lw(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i32, true);
}

void AOTCUDABuilder::build_lh(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i16, true);
}

void AOTCUDABuilder::build_lb(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i8, true);
}

void AOTCUDABuilder::build_lwu(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i32, false);
}

void AOTCUDABuilder::build_lhu(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i16, false);
}

void AOTCUDABuilder::build_lbu(llvm::Function *func, const RVInstr &instr) {
  build_load(func, instr, i8, false);
}

void AOTCUDABuilder::build_sd(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, i64);
}

void AOTCUDABuilder::build_sw(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, i32);
}

void AOTCUDABuilder::build_sh(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, i16);
}

void AOTCUDABuilder::build_sb(llvm::Function *func, const RVInstr &instr) {
  build_store(func, instr, i8);
}

void AOTCUDABuilder::build_lui(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *imm = builder_->getInt64(instr.simm());
  build_gpr_write(instr.rd(), imm);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_auipc(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *pc = build_pc_read();
  llvm::Value *imm = builder_->getInt64(instr.simm());
  llvm::Value *res = builder_->CreateAdd(pc, imm);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_addi(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAdd(rs1, imm);
  });
}

void AOTCUDABuilder::build_slti(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *cmp = builder_->CreateICmpSLT(rs1, imm);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_sltiu(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *cmp = builder_->CreateICmpULT(rs1, imm);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_xori(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateXor(rs1, imm);
  });
}

void AOTCUDABuilder::build_ori(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateOr(rs1, imm);
  });
}

void AOTCUDABuilder::build_andi(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAnd(rs1, imm);
  });
}

void AOTCUDABuilder::build_slli(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shamt = builder_->CreateAnd(imm, builder_->getInt64(0x3F));
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTCUDABuilder::build_srli(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shamt = builder_->CreateAnd(imm, builder_->getInt64(0x3F));
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_srai(llvm::Function *func, const RVInstr &instr) {
  build_itype(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shamt = builder_->CreateAnd(imm, builder_->getInt64(0x3F));
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_add(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateAdd(rs1, rs2);
  });
}

void AOTCUDABuilder::build_sub(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateSub(rs1, rs2);
  });
}

void AOTCUDABuilder::build_sll(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *shamt = builder_->CreateAnd(rs2, builder_->getInt64(0x3F));
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTCUDABuilder::build_slt(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateICmpSLT(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_sltu(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateICmpULT(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_xor(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateXor(rs1, rs2);
  });
}

void AOTCUDABuilder::build_srl(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *shamt = builder_->CreateAnd(rs2, builder_->getInt64(0x3F));
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_sra(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *shamt = builder_->CreateAnd(rs2, builder_->getInt64(0x3F));
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_or(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateOr(rs1, rs2);
  });
}

void AOTCUDABuilder::build_and(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateAnd(rs1, rs2);
  });
}

void AOTCUDABuilder::build_addiw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    return builder_->CreateAdd(rs1, imm);
  });
}

void AOTCUDABuilder::build_slliw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shamt = builder_->CreateAnd(imm, builder_->getInt32(0x1F));
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTCUDABuilder::build_srliw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shamt = builder_->CreateAnd(imm, builder_->getInt32(0x1F));
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_sraiw(llvm::Function *func, const RVInstr &instr) {
  build_itype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *imm) {
    llvm::Value *shamt = builder_->CreateAnd(imm, builder_->getInt32(0x1F));
    return builder_->CreateAShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_addw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateAdd(rs1, rs2);
  });
}

void AOTCUDABuilder::build_subw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateSub(rs1, rs2);
  });
}

void AOTCUDABuilder::build_sllw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *shamt = builder_->CreateAnd(rs2, builder_->getInt32(0x1F));
    return builder_->CreateShl(rs1, shamt);
  });
}

void AOTCUDABuilder::build_srlw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *shamt = builder_->CreateAnd(rs2, builder_->getInt32(0x1F));
    return builder_->CreateLShr(rs1, shamt);
  });
}

void AOTCUDABuilder::build_sraw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *shamt = builder_->CreateAnd(rs2, builder_->getInt32(0x1F));
    return builder_->CreateAShr(rs1, shamt);
  });
}

template <typename OpBuilder, typename ZeroResultBuilder>
void AOTCUDABuilder::build_divrem(llvm::Function *func, const RVInstr &instr,
                                  OpBuilder op, ZeroResultBuilder zero_result) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, i64_0);
    llvm::Value *safe_rs2 = builder_->CreateSelect(is_zero, i64_1, rs2);
    llvm::Value *op_res = op(rs1, safe_rs2);
    return builder_->CreateSelect(is_zero, zero_result(rs1), op_res);
  });
}

template <typename OpBuilder, typename ZeroResultBuilder>
void AOTCUDABuilder::build_divrem_32(llvm::Function *func, const RVInstr &instr,
                                     OpBuilder op,
                                     ZeroResultBuilder zero_result) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, i32_0);
    llvm::Value *safe_rs2 = builder_->CreateSelect(is_zero, i32_1, rs2);
    llvm::Value *op_res = op(rs1, safe_rs2);
    return builder_->CreateSelect(is_zero, zero_result(rs1), op_res);
  });
}

void AOTCUDABuilder::build_div(llvm::Function *func, const RVInstr &instr) {
  build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateSDiv(a, b);
      },
      [&](llvm::Value *rs1) {
        return builder_->getInt64(-1);
      });
}

void AOTCUDABuilder::build_divu(llvm::Function *func, const RVInstr &instr) {
  build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateUDiv(a, b);
      },
      [&](llvm::Value *rs1) {
        return builder_->getInt64(-1);
      });
}

void AOTCUDABuilder::build_rem(llvm::Function *func, const RVInstr &instr) {
  build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateSRem(a, b);
      },
      [&](llvm::Value *rs1) {
        return rs1;
      });
}

void AOTCUDABuilder::build_remu(llvm::Function *func, const RVInstr &instr) {
  build_divrem(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateURem(a, b);
      },
      [&](llvm::Value *rs1) {
        return rs1;
      });
}

void AOTCUDABuilder::build_divw(llvm::Function *func, const RVInstr &instr) {
  build_divrem_32(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateSDiv(a, b);
      },
      [&](llvm::Value *rs1) {
        return builder_->getInt32(-1);
      });
}

void AOTCUDABuilder::build_divuw(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *rs2 = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, i32_0);
  llvm::Value *safe_rs2 = builder_->CreateSelect(is_zero, i32_1, rs2);
  llvm::Value *op_res = builder_->CreateUDiv(rs1, safe_rs2);
  llvm::Value *res32 =
      builder_->CreateSelect(is_zero, builder_->getInt32(-1), op_res);
  build_gpr_write(instr.rd(), builder_->CreateZExt(res32, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_remw(llvm::Function *func, const RVInstr &instr) {
  build_divrem_32(
      func, instr,
      [&](llvm::Value *a, llvm::Value *b) {
        return builder_->CreateSRem(a, b);
      },
      [&](llvm::Value *rs1) {
        return rs1;
      });
}

void AOTCUDABuilder::build_remuw(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *rs2 = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *is_zero = builder_->CreateICmpEQ(rs2, i32_0);
  llvm::Value *safe_rs2 = builder_->CreateSelect(is_zero, i32_1, rs2);
  llvm::Value *op_res = builder_->CreateURem(rs1, safe_rs2);
  llvm::Value *res32 = builder_->CreateSelect(is_zero, rs1, op_res);
  build_gpr_write(instr.rd(), builder_->CreateZExt(res32, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_mul(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateMul(rs1, rs2);
  });
}

void AOTCUDABuilder::build_mulh_generic(llvm::Function *func,
                                        const RVInstr &instr, bool rs1_signed,
                                        bool rs2_signed, bool res_signed) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Type *i128 = llvm::Type::getInt128Ty(*context_);
    llvm::Value *rs1_128 = rs1_signed ? builder_->CreateSExt(rs1, i128)
                                      : builder_->CreateZExt(rs1, i128);
    llvm::Value *rs2_128 = rs2_signed ? builder_->CreateSExt(rs2, i128)
                                      : builder_->CreateZExt(rs2, i128);
    llvm::Value *res_128 = builder_->CreateMul(rs1_128, rs2_128);
    llvm::Value *res_shifted = res_signed ? builder_->CreateAShr(res_128, 64)
                                          : builder_->CreateLShr(res_128, 64);
    llvm::Value *res = builder_->CreateTrunc(res_shifted, i64);
    return res;
  });
}

void AOTCUDABuilder::build_mulh(llvm::Function *func, const RVInstr &instr) {
  build_mulh_generic(func, instr, true, true, true);
}

void AOTCUDABuilder::build_mulhsu(llvm::Function *func, const RVInstr &instr) {
  build_mulh_generic(func, instr, true, false, true);
}

void AOTCUDABuilder::build_mulhu(llvm::Function *func, const RVInstr &instr) {
  build_mulh_generic(func, instr, false, false, false);
}

void AOTCUDABuilder::build_mulw(llvm::Function *func, const RVInstr &instr) {
  build_rtype_32(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return builder_->CreateMul(rs1, rs2);
  });
}

void AOTCUDABuilder::build_csrxx(llvm::Function *func, const RVInstr &instr) {
  /* Mirror exec_csrxx (execute.cu): warp-scoped CSRs read mscratch (or -1 for
     the unimplemented ones); thread-scoped CSRs (MHARTID, XLANEID) read
     mhartid. */
  CSRField type = instr.csr();
  llvm::Value *res;
  if (type < CSRFIELD_WARP_END) {
    res = (type == MSCRATCH) ? build_mscratch_read() : builder_->getInt64(-1);
  } else {
    res = build_mhartid_read();
  }
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_csrrw(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTCUDABuilder::build_csrrs(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTCUDABuilder::build_csrrc(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTCUDABuilder::build_csrrwi(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTCUDABuilder::build_csrrsi(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

void AOTCUDABuilder::build_csrrci(llvm::Function *func, const RVInstr &instr) {
  build_csrxx(func, instr);
}

llvm::Value *AOTCUDABuilder::build_fp_nvvm_intrinsic(
    llvm::StringRef op, uint8_t rm, llvm::Type *ret_type,
    llvm::ArrayRef<llvm::Value *> args) {
  std::string rm_str;
  switch (rm) {
    case 1:
      rm_str = "rz";
      break;
    case 2:
      rm_str = "rm";
      break;
    case 3:
      rm_str = "rp";
      break;
    case 0:
    default:
      rm_str = "rn";
      break;
  }

  std::string type_str;
  if (ret_type->isFloatTy()) {
    type_str = "f";
  } else if (ret_type->isDoubleTy()) {
    type_str = "d";
  } else {
    llvm_unreachable("NVVM math intrinsics only support f32 and f64");
  }

  std::string intrinsic_name =
      "llvm.nvvm." + op.str() + "." + rm_str + "." + type_str;

  llvm::Intrinsic::ID iid = llvm::Intrinsic::lookupIntrinsicID(intrinsic_name);

  if (iid == llvm::Intrinsic::not_intrinsic) {
    llvm::errs() << "Failed to find intrinsic: " << intrinsic_name << "\n";
    llvm_unreachable("Invalid NVVM math intrinsic!");
  }

  llvm::Function *intrinsic =
      llvm::Intrinsic::getOrInsertDeclaration(module_.get(), iid);

  return builder_->CreateCall(intrinsic, args);
}

llvm::Value *AOTCUDABuilder::build_fcvt_nvvm_intrinsic(
    uint8_t rm, llvm::Type *dest_type, bool dest_signed, llvm::Type *src_type,
    bool src_signed, llvm::Value *src_val) {
  std::string rm_str;
  switch (rm) {
    case 0b000:
    case 0b111:
      rm_str = "rn";
      break;
    case 0b001:
      rm_str = "rz";
      break;
    case 0b010:
      rm_str = "rm";
      break;
    case 0b011:
      rm_str = "rp";
      break;
    default:
      llvm_unreachable("Unsupported rounding mode!");
  }

  auto getTypePrefix = [](llvm::Type *ty, bool is_signed) -> std::string {
    if (ty->isFloatTy()) return "f";
    if (ty->isDoubleTy()) return "d";
    if (ty->isIntegerTy(32)) return is_signed ? "i" : "ui";
    if (ty->isIntegerTy(64)) return is_signed ? "ll" : "ull";
    llvm_unreachable("Unsupported type for NVVM conversion");
  };

  std::string src_prefix = getTypePrefix(src_type, src_signed);
  std::string dest_prefix = getTypePrefix(dest_type, dest_signed);
  std::string conv_op = src_prefix + "2" + dest_prefix;

  if (src_type->isIntegerTy() && dest_type->isIntegerTy()) {
    return builder_->CreateIntCast(src_val, dest_type, src_signed);
  }

  std::string intrinsic_name = "llvm.nvvm." + conv_op + "." + rm_str;

  llvm::Intrinsic::ID iid = llvm::Intrinsic::lookupIntrinsicID(intrinsic_name);

  if (iid == llvm::Intrinsic::not_intrinsic) {
    llvm::errs() << "Failed to find intrinsic: " << intrinsic_name << "\n";
    llvm_unreachable("Invalid NVVM conversion intrinsic!");
  }

  llvm::Function *intrinsic =
      llvm::Intrinsic::getOrInsertDeclaration(module_.get(), iid);

  return builder_->CreateCall(intrinsic, {src_val});
}

void AOTCUDABuilder::build_fadd_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return build_fp_nvvm_intrinsic("add", instr.rm(), f32, {rs1, rs2});
  });
}

void AOTCUDABuilder::build_fsub_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* PTX has no sub intrinsic; negate rs2 and use add */
    llvm::Value *neg_rs2 = builder_->CreateFNeg(rs2);
    return build_fp_nvvm_intrinsic("add", instr.rm(), f32, {rs1, neg_rs2});
  });
}

void AOTCUDABuilder::build_fmul_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return build_fp_nvvm_intrinsic("mul", instr.rm(), f32, {rs1, rs2});
  });
}

void AOTCUDABuilder::build_fdiv_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return build_fp_nvvm_intrinsic("div", instr.rm(), f32, {rs1, rs2});
  });
}

void AOTCUDABuilder::build_fsqrt_s(llvm::Function *func, const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fp_nvvm_intrinsic("sqrt", instr.rm(), f32, {rs1});
  });
}

void AOTCUDABuilder::build_fsgnj_s(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *rs2 = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *sign = builder_->CreateAnd(rs2, builder_->getInt32(0x80000000));
  llvm::Value *mag = builder_->CreateAnd(rs1, builder_->getInt32(0x7FFFFFFF));
  /* ZExt: float bit-patterns must not sign-extend into upper 32 bits */
  llvm::Value *res = builder_->CreateZExt(builder_->CreateOr(sign, mag), i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fsgnjn_s(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *rs2 = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *sign = builder_->CreateAnd(builder_->CreateNot(rs2),
                                          builder_->getInt32(0x80000000));
  llvm::Value *mag = builder_->CreateAnd(rs1, builder_->getInt32(0x7FFFFFFF));
  llvm::Value *res = builder_->CreateZExt(builder_->CreateOr(sign, mag), i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fsgnjx_s(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *rs2 = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *sign = builder_->CreateAnd(builder_->CreateXor(rs1, rs2),
                                          builder_->getInt32(0x80000000));
  llvm::Value *mag = builder_->CreateAnd(rs1, builder_->getInt32(0x7FFFFFFF));
  llvm::Value *res = builder_->CreateZExt(builder_->CreateOr(sign, mag), i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fmadd_s(llvm::Function *func, const RVInstr &instr) {
  build_ffuse_s(func, instr, RvFuse::FMADD);
}

void AOTCUDABuilder::build_fmsub_s(llvm::Function *func, const RVInstr &instr) {
  build_ffuse_s(func, instr, RvFuse::FMSUB);
}

void AOTCUDABuilder::build_fnmadd_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_ffuse_s(func, instr, RvFuse::FNMADD);
}

void AOTCUDABuilder::build_fnmsub_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_ffuse_s(func, instr, RvFuse::FNMSUB);
}

void AOTCUDABuilder::build_ffuse_s(llvm::Function *func, const RVInstr &instr,
                                   RvFuse kind) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  llvm::Value *rs3 = build_gpr_read(instr.rs3());

  rs1 = builder_->CreateTrunc(rs1, i32);
  rs1 = builder_->CreateBitCast(rs1, f32);
  rs2 = builder_->CreateTrunc(rs2, i32);
  rs2 = builder_->CreateBitCast(rs2, f32);
  rs3 = builder_->CreateTrunc(rs3, i32);
  rs3 = builder_->CreateBitCast(rs3, f32);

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
  llvm::Value *res =
      build_fp_nvvm_intrinsic("fma", instr.rm(), f32, {rs1, rs2, rs3});

  res = builder_->CreateBitCast(res, i32);
  res = builder_->CreateZExt(res, i64);

  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_feq_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateFCmpOEQ(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_flt_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateFCmpOLT(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_fle_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateFCmpOLE(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_fmin_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res =
        builder_->CreateBinaryIntrinsic(llvm::Intrinsic::minnum, rs1, rs2);
    llvm::Value *eq = builder_->CreateFCmpOEQ(rs1, rs2);
    llvm::Value *signed_zero = builder_->CreateBitCast(
        builder_->CreateOr(builder_->CreateBitCast(rs1, i32),
                           builder_->CreateBitCast(rs2, i32)),
        f32);
    return builder_->CreateSelect(eq, signed_zero, res);
  });
}

void AOTCUDABuilder::build_fmax_s(llvm::Function *func, const RVInstr &instr) {
  build_float<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res =
        builder_->CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, rs1, rs2);
    llvm::Value *eq = builder_->CreateFCmpOEQ(rs1, rs2);
    llvm::Value *signed_zero = builder_->CreateBitCast(
        builder_->CreateAnd(builder_->CreateBitCast(rs1, i32),
                            builder_->CreateBitCast(rs2, i32)),
        f32);
    return builder_->CreateSelect(eq, signed_zero, res);
  });
}

void AOTCUDABuilder::build_fclass_s(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *bits = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);

  llvm::Value *neg = builder_->CreateICmpNE(
      builder_->CreateAnd(bits, builder_->getInt32(0x80000000)), i32_0);
  llvm::Value *exp =
      builder_->CreateAnd(builder_->CreateLShr(bits, builder_->getInt32(23)),
                          builder_->getInt32(0xFF));
  llvm::Value *frac = builder_->CreateAnd(bits, builder_->getInt32(0x007FFFFF));

  llvm::Value *inf_or_nan =
      builder_->CreateICmpEQ(exp, builder_->getInt32(0xFF));
  llvm::Value *sub_or_zero = builder_->CreateICmpEQ(exp, i32_0);
  llvm::Value *frac_zero = builder_->CreateICmpEQ(frac, i32_0);
  llvm::Value *frac_non_zero = builder_->CreateICmpNE(frac, i32_0);

  llvm::Value *is_nan = builder_->CreateAnd(inf_or_nan, frac_non_zero);
  llvm::Value *is_snan = builder_->CreateAnd(
      is_nan,
      builder_->CreateICmpEQ(
          builder_->CreateAnd(frac, builder_->getInt32(0x00400000)), i32_0));

  llvm::Value *not_neg = builder_->CreateNot(neg);
  llvm::Value *not_inf_or_nan = builder_->CreateNot(inf_or_nan);
  llvm::Value *not_sub_or_zero = builder_->CreateNot(sub_or_zero);

  /* bit 0: -inf */
  llvm::Value *bit0 =
      builder_->CreateAnd(builder_->CreateAnd(neg, inf_or_nan), frac_zero);
  /* bit 1: -normal */
  llvm::Value *bit1 = builder_->CreateAnd(
      builder_->CreateAnd(neg, not_inf_or_nan), not_sub_or_zero);
  /* bit 2: -subnormal */
  llvm::Value *bit2 =
      builder_->CreateAnd(builder_->CreateAnd(neg, sub_or_zero), frac_non_zero);
  /* bit 3: -0 */
  llvm::Value *bit3 =
      builder_->CreateAnd(builder_->CreateAnd(neg, sub_or_zero), frac_zero);
  /* bit 4: +0 */
  llvm::Value *bit4 =
      builder_->CreateAnd(builder_->CreateAnd(not_neg, sub_or_zero), frac_zero);
  /* bit 5: +subnormal */
  llvm::Value *bit5 = builder_->CreateAnd(
      builder_->CreateAnd(not_neg, sub_or_zero), frac_non_zero);
  /* bit 6: +normal */
  llvm::Value *bit6 = builder_->CreateAnd(
      builder_->CreateAnd(not_neg, not_inf_or_nan), not_sub_or_zero);
  /* bit 7: +inf */
  llvm::Value *bit7 =
      builder_->CreateAnd(builder_->CreateAnd(not_neg, inf_or_nan), frac_zero);
  /* bit 8: signaling NaN */
  llvm::Value *bit8 = is_snan;
  /* bit 9: quiet NaN */
  llvm::Value *bit9 = builder_->CreateAnd(is_nan, builder_->CreateNot(is_snan));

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

  build_gpr_write(instr.rd(), builder_->CreateZExt(res, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fclass_d(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *bits = build_gpr_read(instr.rs1());

  /* sign[63], exp[62:52], frac[51:0] */
  llvm::Value *neg = builder_->CreateICmpNE(
      builder_->CreateAnd(bits, builder_->getInt64(0x8000000000000000ULL)),
      i64_0);
  llvm::Value *exp =
      builder_->CreateAnd(builder_->CreateLShr(bits, builder_->getInt64(52)),
                          builder_->getInt64(0x7FF));
  llvm::Value *frac =
      builder_->CreateAnd(bits, builder_->getInt64(0x000FFFFFFFFFFFFFULL));

  llvm::Value *inf_or_nan =
      builder_->CreateICmpEQ(exp, builder_->getInt64(0x7FF));
  llvm::Value *sub_or_zero = builder_->CreateICmpEQ(exp, i64_0);
  llvm::Value *frac_zero = builder_->CreateICmpEQ(frac, i64_0);
  llvm::Value *frac_non_zero = builder_->CreateICmpNE(frac, i64_0);

  llvm::Value *is_nan = builder_->CreateAnd(inf_or_nan, frac_non_zero);
  llvm::Value *is_snan = builder_->CreateAnd(
      is_nan,
      builder_->CreateICmpEQ(
          builder_->CreateAnd(frac, builder_->getInt64(0x0008000000000000ULL)),
          i64_0));

  llvm::Value *not_neg = builder_->CreateNot(neg);
  llvm::Value *not_inf_or_nan = builder_->CreateNot(inf_or_nan);
  llvm::Value *not_sub_or_zero = builder_->CreateNot(sub_or_zero);

  /* bit 0: -inf */
  llvm::Value *bit0 =
      builder_->CreateAnd(builder_->CreateAnd(neg, inf_or_nan), frac_zero);
  /* bit 1: -normal */
  llvm::Value *bit1 = builder_->CreateAnd(
      builder_->CreateAnd(neg, not_inf_or_nan), not_sub_or_zero);
  /* bit 2: -subnormal */
  llvm::Value *bit2 =
      builder_->CreateAnd(builder_->CreateAnd(neg, sub_or_zero), frac_non_zero);
  /* bit 3: -0 */
  llvm::Value *bit3 =
      builder_->CreateAnd(builder_->CreateAnd(neg, sub_or_zero), frac_zero);
  /* bit 4: +0 */
  llvm::Value *bit4 =
      builder_->CreateAnd(builder_->CreateAnd(not_neg, sub_or_zero), frac_zero);
  /* bit 5: +subnormal */
  llvm::Value *bit5 = builder_->CreateAnd(
      builder_->CreateAnd(not_neg, sub_or_zero), frac_non_zero);
  /* bit 6: +normal */
  llvm::Value *bit6 = builder_->CreateAnd(
      builder_->CreateAnd(not_neg, not_inf_or_nan), not_sub_or_zero);
  /* bit 7: +inf */
  llvm::Value *bit7 =
      builder_->CreateAnd(builder_->CreateAnd(not_neg, inf_or_nan), frac_zero);
  /* bit 8: signaling NaN */
  llvm::Value *bit8 = is_snan;
  /* bit 9: quiet NaN */
  llvm::Value *bit9 = builder_->CreateAnd(is_nan, builder_->CreateNot(is_snan));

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

  build_gpr_write(instr.rd(), builder_->CreateZExt(res, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fcvt_w_s(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  rs1 = builder_->CreateBitCast(rs1, f32);
  llvm::Value *res =
      build_fcvt_nvvm_intrinsic(instr.rm(), i32, true, f32, false, rs1);
  build_gpr_write(instr.rd(), builder_->CreateSExt(res, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fcvt_wu_s(llvm::Function *func,
                                     const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), i32, false, f32, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_l_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), i64, true, f32, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_lu_s(llvm::Function *func,
                                     const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), i64, false, f32, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_s_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i32);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f32, false, i32, true, src);
  });
}

void AOTCUDABuilder::build_fcvt_s_wu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i32);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f32, false, i32, false, src);
  });
}

void AOTCUDABuilder::build_fcvt_s_l(llvm::Function *func,
                                    const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i64);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f32, false, i64, true, src);
  });
}

void AOTCUDABuilder::build_fcvt_s_lu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i64);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f32, false, i64, false, src);
  });
}

void AOTCUDABuilder::build_fadd_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return build_fp_nvvm_intrinsic("add", instr.rm(), f64, {rs1, rs2});
  });
}

void AOTCUDABuilder::build_fsub_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    /* PTX has no sub intrinsic; negate rs2 and use add */
    llvm::Value *neg_rs2 = builder_->CreateFNeg(rs2);
    return build_fp_nvvm_intrinsic("add", instr.rm(), f64, {rs1, neg_rs2});
  });
}

void AOTCUDABuilder::build_fmul_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return build_fp_nvvm_intrinsic("mul", instr.rm(), f64, {rs1, rs2});
  });
}

void AOTCUDABuilder::build_fdiv_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    return build_fp_nvvm_intrinsic("div", instr.rm(), f64, {rs1, rs2});
  });
}

void AOTCUDABuilder::build_fsqrt_d(llvm::Function *func, const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fp_nvvm_intrinsic("sqrt", instr.rm(), f64, {rs1});
  });
}

void AOTCUDABuilder::build_fsgnj_d(llvm::Function *func, const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *sign =
        builder_->CreateAnd(rs2, builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *mag =
        builder_->CreateAnd(rs1, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    return builder_->CreateOr(sign, mag);
  });
}

void AOTCUDABuilder::build_fsgnjn_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *sign = builder_->CreateAnd(
        builder_->CreateNot(rs2), builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *mag =
        builder_->CreateAnd(rs1, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    return builder_->CreateOr(sign, mag);
  });
}

void AOTCUDABuilder::build_fsgnjx_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *sign =
        builder_->CreateAnd(builder_->CreateXor(rs1, rs2),
                            builder_->getInt64(0x8000000000000000ULL));
    llvm::Value *mag =
        builder_->CreateAnd(rs1, builder_->getInt64(0x7FFFFFFFFFFFFFFFULL));
    return builder_->CreateOr(sign, mag);
  });
}

void AOTCUDABuilder::build_fmadd_d(llvm::Function *func, const RVInstr &instr) {
  build_ffuse_d(func, instr, RvFuse::FMADD);
}

void AOTCUDABuilder::build_fmsub_d(llvm::Function *func, const RVInstr &instr) {
  build_ffuse_d(func, instr, RvFuse::FMSUB);
}

void AOTCUDABuilder::build_fnmadd_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_ffuse_d(func, instr, RvFuse::FNMADD);
}

void AOTCUDABuilder::build_fnmsub_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_ffuse_d(func, instr, RvFuse::FNMSUB);
}

void AOTCUDABuilder::build_ffuse_d(llvm::Function *func, const RVInstr &instr,
                                   RvFuse kind) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  llvm::Value *rs3 = build_gpr_read(instr.rs3());

  rs1 = builder_->CreateBitCast(rs1, f64);
  rs2 = builder_->CreateBitCast(rs2, f64);
  rs3 = builder_->CreateBitCast(rs3, f64);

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
  llvm::Value *res =
      build_fp_nvvm_intrinsic("fma", instr.rm(), f64, {rs1, rs2, rs3});

  res = builder_->CreateBitCast(res, i64);

  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_feq_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateFCmpOEQ(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_flt_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateFCmpOLT(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_fle_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateFCmpOLE(rs1, rs2);
    return builder_->CreateZExt(cmp, i64);
  });
}

void AOTCUDABuilder::build_fmin_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res =
        builder_->CreateBinaryIntrinsic(llvm::Intrinsic::minnum, rs1, rs2);
    llvm::Value *eq = builder_->CreateFCmpOEQ(rs1, rs2);
    llvm::Value *signed_zero = builder_->CreateBitCast(
        builder_->CreateOr(builder_->CreateBitCast(rs1, i64),
                           builder_->CreateBitCast(rs2, i64)),
        f64);
    return builder_->CreateSelect(eq, signed_zero, res);
  });
}

void AOTCUDABuilder::build_fmax_d(llvm::Function *func, const RVInstr &instr) {
  build_double<2>(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *res =
        builder_->CreateBinaryIntrinsic(llvm::Intrinsic::maxnum, rs1, rs2);
    llvm::Value *eq = builder_->CreateFCmpOEQ(rs1, rs2);
    llvm::Value *signed_zero = builder_->CreateBitCast(
        builder_->CreateAnd(builder_->CreateBitCast(rs1, i64),
                            builder_->CreateBitCast(rs2, i64)),
        f64);
    return builder_->CreateSelect(eq, signed_zero, res);
  });
}

void AOTCUDABuilder::build_fcvt_w_d(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *rs1 = builder_->CreateBitCast(build_gpr_read(instr.rs1()), f64);
  llvm::Value *res =
      build_fcvt_nvvm_intrinsic(instr.rm(), i32, true, f64, false, rs1);
  build_gpr_write(instr.rd(), builder_->CreateSExt(res, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fcvt_wu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), i32, false, f64, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_l_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), i64, true, f64, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_lu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), i64, false, f64, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_d_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i32);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f64, false, i32, true, src);
  });
}

void AOTCUDABuilder::build_fcvt_d_wu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i32);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f64, false, i32, false, src);
  });
}

void AOTCUDABuilder::build_fcvt_d_l(llvm::Function *func,
                                    const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i64);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f64, false, i64, true, src);
  });
}

void AOTCUDABuilder::build_fcvt_d_lu(llvm::Function *func,
                                     const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    llvm::Value *src = builder_->CreateBitCast(rs1, i64);
    return build_fcvt_nvvm_intrinsic(instr.rm(), f64, false, i64, false, src);
  });
}

void AOTCUDABuilder::build_fcvt_s_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_double<1>(func, instr, [&](llvm::Value *rs1) {
    return build_fcvt_nvvm_intrinsic(instr.rm(), f32, false, f64, false, rs1);
  });
}

void AOTCUDABuilder::build_fcvt_d_s(llvm::Function *func,
                                    const RVInstr &instr) {
  build_float<1>(func, instr, [&](llvm::Value *rs1) {
    return builder_->CreateFPExt(rs1, f64);
  });
}

void AOTCUDABuilder::build_fsa_pri_reset(llvm::Function *func,
                                         const RVInstr &instr) {
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fsa_pri_lower_n(llvm::Function *func,
                                           const RVInstr &instr) {
  build_pc_plus_4();
}

void AOTCUDABuilder::build_fsa_pri_raise_n(llvm::Function *func,
                                           const RVInstr &instr) {
  build_pc_plus_4();
}

void AOTCUDABuilder::build_czero_eqz(llvm::Function *func,
                                     const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateICmpEQ(rs2, i64_0);
    return builder_->CreateSelect(cmp, i64_0, rs1);
  });
}

void AOTCUDABuilder::build_czero_neq(llvm::Function *func,
                                     const RVInstr &instr) {
  build_rtype(func, instr, [&](llvm::Value *rs1, llvm::Value *rs2) {
    llvm::Value *cmp = builder_->CreateICmpNE(rs2, i64_0);
    return builder_->CreateSelect(cmp, i64_0, rs1);
  });
}

void AOTCUDABuilder::build_fsa_bar(llvm::Function *func, const RVInstr &instr) {
  llvm::Function *sync_thread_func = module_->getFunction("execute_barrier");
  if (!sync_thread_func) {
    llvm::FunctionType *sync_type = llvm::FunctionType::get(voidt, false);
    sync_thread_func =
        llvm::Function::Create(sync_type, llvm::Function::ExternalLinkage,
                               "execute_barrier", module_.get());
    sync_thread_func->addFnAttr(llvm::Attribute::Convergent);
    sync_thread_func->addFnAttr(llvm::Attribute::NoDuplicate);
    sync_thread_func->addFnAttr(llvm::Attribute::NoInline);
  }
  builder_->CreateCall(sync_thread_func);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_ecall(llvm::Function *func, const RVInstr &instr) {
  build_pc_plus_4();
  builder_->CreateRetVoid();
}

llvm::BasicBlock *AOTCUDABuilder::build_start_block(llvm::Function *func,
                                                    uint64_t pc) {
  llvm::BasicBlock *bb = llvm::BasicBlock::Create(
      *context_, fmt::format("pc_{:x}_entry", pc), func);
  builder_->SetInsertPoint(bb);
  /* Initialize pc_alloca_ to the compile-time block PC so that
   * PC-dependent instructions (AUIPC, JAL, JALR) see the correct PC even
   * when this block is entered via a direct link that suppressed the
   * preceding pc_alloca_ store. */
  builder_->CreateStore(builder_->getInt64(pc), pc_alloca_);
  return bb;
}

void AOTCUDABuilder::build_dispatch_end(
    llvm::Function *func, const std::map<uint64_t, llvm::BasicBlock *> &bb_map,
    const std::vector<std::tuple<uint64_t, llvm::BasicBlock *>> &unlinked_bb) {
  llvm::BasicBlock *entryBB = &func->getEntryBlock();
  llvm::BasicBlock *dispatchBB =
      llvm::BasicBlock::Create(*context_, "dispatch", func);
  llvm::BasicBlock *errBB = llvm::BasicBlock::Create(*context_, "err", func);

  /* Optionally print error message */
  builder_->SetInsertPoint(errBB);
  if (loaded_) build_trap(INSTRUCTION_ACCESS_FAULT, build_pc_read());
  builder_->CreateRetVoid();

  builder_->SetInsertPoint(entryBB);
  builder_->CreateBr(dispatchBB);
  builder_->SetInsertPoint(dispatchBB);

  /* Construct dispatch switch table */
  llvm::Value *pc = build_pc_read();
  llvm::SwitchInst *sw = builder_->CreateSwitch(pc, errBB, bb_map.size());
  for (auto const &[key, val] : bb_map) {
    sw->addCase(builder_->getInt64(key), val);
  }

  /* Resolve all BB links */
  for (auto &[pc, bb] : unlinked_bb) {
    if (pc == -1) {
      builder_->SetInsertPoint(bb);
      builder_->CreateBr(dispatchBB);
      continue;
    }
    auto *target_bb = bb_map.find(pc)->second;
    builder_->SetInsertPoint(bb);
    builder_->CreateBr(target_bb);
  }
}

void AOTCUDABuilder::build_amo_w(llvm::Function *func, const RVInstr &instr,
                                 llvm::AtomicRMWInst::BinOp op) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  llvm::Value *ptr = build_memory_ptr(rs1, i32, true);
  llvm::Value *rs2_32 = builder_->CreateTrunc(rs2, i32);
  llvm::Value *res_32 =
      builder_->CreateAtomicRMW(op, ptr, rs2_32, llvm::Align(4),
                                llvm::AtomicOrdering::SequentiallyConsistent);
  llvm::Value *res = builder_->CreateSExt(res_32, i64);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_amo_d(llvm::Function *func, const RVInstr &instr,
                                 llvm::AtomicRMWInst::BinOp op) {
  llvm::Value *rs1 = build_gpr_read(instr.rs1());
  llvm::Value *rs2 = build_gpr_read(instr.rs2());
  llvm::Value *ptr = build_memory_ptr(rs1, i64, true);
  llvm::Value *res =
      builder_->CreateAtomicRMW(op, ptr, rs2, llvm::Align(8),
                                llvm::AtomicOrdering::SequentiallyConsistent);
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

llvm::Value *AOTCUDABuilder::build_remap_addr(llvm::Value *addr) {
  if (!sremap_) {
    return addr;
  }

  llvm::Value *is_stack = builder_->CreateAnd(
      builder_->CreateICmpUGE(addr, stack_base_ssa_),
      builder_->CreateICmpULE(addr, stack_end_ssa_), "is_stack");

  /* stack_group_size = NUM_THREADS, so bit_width_tid = log2(NUM_THREADS) and
     mask_tid = NUM_THREADS - 1 */
  llvm::Value *bw_tid =
      builder_->getInt64(std::countr_zero(unsigned(NUM_THREADS)));
  llvm::Value *mask_tid = builder_->getInt64(NUM_THREADS - 1);

  llvm::Value *relative_addr =
      builder_->CreateSub(addr, stack_base_ssa_, "relative_addr");
  llvm::Value *local_off =
      builder_->CreateAnd(relative_addr, mask_stack_ssa_, "local_off");
  llvm::Value *tid = builder_->CreateAnd(
      builder_->CreateLShr(relative_addr, bw_stack_ssa_), mask_tid, "tid");
  llvm::Value *base_addr = builder_->CreateAdd(
      stack_base_ssa_, builder_->CreateAnd(relative_addr, mask_base_ssa_),
      "base_addr");
  llvm::Value *byte_off =
      builder_->CreateAnd(local_off, builder_->getInt64(7), "byte_off");
  llvm::Value *stk_idx =
      builder_->CreateLShr(local_off, builder_->getInt64(3), "stk_idx");
  llvm::Value *new_idx = builder_->CreateShl(
      stk_idx, builder_->CreateAdd(bw_tid, builder_->getInt64(3)), "new_idx");
  llvm::Value *new_tid =
      builder_->CreateShl(tid, builder_->getInt64(3), "new_tid");
  llvm::Value *remapped = builder_->CreateAdd(
      builder_->CreateAdd(builder_->CreateAdd(base_addr, new_idx), new_tid),
      byte_off, "remapped");

  return builder_->CreateSelect(is_stack, remapped, addr, "remap.addr");
}

/* Graphics addresses (including the shader stack, which the shader self-assigns
   from GfxVSInfo/GfxFSInfo.stack_base into the simulated arena) map straight to
   mem_base + vaddr, identical to the CPU interpreter. */
llvm::Value *AOTCUDABuilder::build_gfx_ptr(llvm::Value *vaddr) {
  llvm::Value *mem_base = build_mem_base_read();
  return builder_->CreateIntToPtr(builder_->CreateAdd(mem_base, vaddr), ptrt);
}

/* Alpha blend src over dst, mirroring gfx_blend_color (execute.cu). Inline,
   straight-line integer math. */
llvm::Value *AOTCUDABuilder::build_gfx_blend(llvm::Value *src,
                                             llvm::Value *dst) {
  llvm::Value *src_alpha = builder_->CreateLShr(src, builder_->getInt32(24));
  llvm::Value *dst_factor =
      builder_->CreateSub(builder_->getInt32(255), src_alpha);
  llvm::Value *result = builder_->getInt32(0xff000000);
  for (int shift = 0; shift < 24; shift += 8) {
    llvm::Value *sc = builder_->CreateAnd(
        builder_->CreateLShr(src, builder_->getInt32(shift)),
        builder_->getInt32(0xff));
    llvm::Value *dc = builder_->CreateAnd(
        builder_->CreateLShr(dst, builder_->getInt32(shift)),
        builder_->getInt32(0xff));
    llvm::Value *num = builder_->CreateAdd(
        builder_->CreateAdd(builder_->CreateMul(sc, src_alpha),
                            builder_->CreateMul(dc, dst_factor)),
        builder_->getInt32(127));
    llvm::Value *ch = builder_->CreateUDiv(num, builder_->getInt32(255));
    result = builder_->CreateOr(
        result, builder_->CreateShl(ch, builder_->getInt32(shift)));
  }
  return result;
}

/* Texture coordinate wrapping, mirroring gfx_tex_wrap (execute.cu). Builds a
   switch over the GfxTexWrap mode inside func and returns the wrapped value;
   leaves the insert point at the merge block. */
llvm::Value *AOTCUDABuilder::build_gfx_tex_wrap(llvm::Function *func,
                                                llvm::Value *mode,
                                                llvm::Value *val) {
  llvm::BasicBlock *bb_repeat =
      llvm::BasicBlock::Create(*context_, "wrap.repeat", func);
  llvm::BasicBlock *bb_clamp =
      llvm::BasicBlock::Create(*context_, "wrap.clamp", func);
  llvm::BasicBlock *bb_mirror =
      llvm::BasicBlock::Create(*context_, "wrap.mirror", func);
  llvm::BasicBlock *bb_mclamp =
      llvm::BasicBlock::Create(*context_, "wrap.mclamp", func);
  llvm::BasicBlock *bb_default =
      llvm::BasicBlock::Create(*context_, "wrap.default", func);
  llvm::BasicBlock *bb_merge =
      llvm::BasicBlock::Create(*context_, "wrap.merge", func);

  llvm::SwitchInst *sw = builder_->CreateSwitch(mode, bb_default, 4);
  sw->addCase(builder_->getInt32(0), bb_repeat); /* GFX_WRAP_REPEAT */
  sw->addCase(builder_->getInt32(1), bb_clamp);  /* CLAMP_TO_EDGE */
  sw->addCase(builder_->getInt32(3), bb_mirror); /* MIRRORED_REPEAT */
  sw->addCase(builder_->getInt32(4), bb_mclamp); /* MIRROR_CLAMP_TO_EDGE */

  /* repeat: val - floor(val) */
  builder_->SetInsertPoint(bb_repeat);
  llvm::Value *r_repeat = builder_->CreateFSub(
      val, builder_->CreateUnaryIntrinsic(llvm::Intrinsic::floor, val));
  builder_->CreateBr(bb_merge);
  bb_repeat = builder_->GetInsertBlock();

  /* clamp_to_edge: max(0, min(1, val)) */
  builder_->SetInsertPoint(bb_clamp);
  llvm::Value *r_clamp = builder_->CreateBinaryIntrinsic(
      llvm::Intrinsic::maxnum, f32_0,
      builder_->CreateBinaryIntrinsic(llvm::Intrinsic::minnum, f32_1, val));
  builder_->CreateBr(bb_merge);
  bb_clamp = builder_->GetInsertBlock();

  /* mirrored_repeat */
  builder_->SetInsertPoint(bb_mirror);
  llvm::Value *a = builder_->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, val);
  llvm::Value *integer = builder_->CreateFPToSI(a, i32);
  llvm::Value *frac = builder_->CreateFSub(
      a, builder_->CreateUnaryIntrinsic(llvm::Intrinsic::floor, a));
  llvm::Value *even =
      builder_->CreateICmpEQ(builder_->CreateAnd(integer, i32_1), i32_0);
  llvm::Value *r_mirror =
      builder_->CreateSelect(even, frac, builder_->CreateFSub(f32_1, frac));
  builder_->CreateBr(bb_merge);
  bb_mirror = builder_->GetInsertBlock();

  /* mirror_clamp_to_edge: max(0, min(1, fabs(val))) */
  builder_->SetInsertPoint(bb_mclamp);
  llvm::Value *fa = builder_->CreateUnaryIntrinsic(llvm::Intrinsic::fabs, val);
  llvm::Value *r_mclamp = builder_->CreateBinaryIntrinsic(
      llvm::Intrinsic::maxnum, f32_0,
      builder_->CreateBinaryIntrinsic(llvm::Intrinsic::minnum, f32_1, fa));
  builder_->CreateBr(bb_merge);
  bb_mclamp = builder_->GetInsertBlock();

  /* default (incl. CLAMP_TO_BORDER): 0.0 */
  builder_->SetInsertPoint(bb_default);
  builder_->CreateBr(bb_merge);

  builder_->SetInsertPoint(bb_merge);
  llvm::PHINode *phi = builder_->CreatePHI(f32, 5);
  phi->addIncoming(r_repeat, bb_repeat);
  phi->addIncoming(r_clamp, bb_clamp);
  phi->addIncoming(r_mirror, bb_mirror);
  phi->addIncoming(r_mclamp, bb_mclamp);
  phi->addIncoming(f32_0, bb_default);
  return phi;
}

/* exec_gfx_rop: cuda_full packed framebuffer (packed_base != 0; atomicMin when
   rop_atomic, else a depth-test/blend RMW) or the per-bin internal-fb tile. The
   packed-RMW and tile branches share one 64-bit depth-test/blend RMW, selected
   only by which pixel pointer feeds it. */
llvm::Function *AOTCUDABuilder::build_gfx_rop_fn() {
  llvm::FunctionType *ft = llvm::FunctionType::get(
      voidt, {i64, i64, i64, i32, i32, i32, i64, i32}, false);
  llvm::Function *fn = llvm::Function::Create(
      ft, llvm::Function::InternalLinkage, "gfx_rop", *module_);
  llvm::Value *mem_base = fn->getArg(0);
  llvm::Value *mscratch = fn->getArg(1);
  llvm::Value *internal_fb = fn->getArg(2);
  llvm::Value *pos = fn->getArg(3);
  llvm::Value *depth = fn->getArg(4);
  llvm::Value *color = fn->getArg(5);
  llvm::Value *packed_base = fn->getArg(6);
  llvm::Value *rop_atomic = fn->getArg(7);

  llvm::BasicBlock *entry = llvm::BasicBlock::Create(*context_, "entry", fn);
  builder_->SetInsertPoint(entry);

  auto load_at = [&](llvm::Value *phys, llvm::Type *ty) {
    return builder_->CreateLoad(ty, builder_->CreateIntToPtr(phys, ptrt));
  };

  llvm::Value *x =
      builder_->CreateAnd(builder_->CreateLShr(pos, builder_->getInt32(16)),
                          builder_->getInt32(0xffff));
  llvm::Value *y = builder_->CreateAnd(pos, builder_->getInt32(0xffff));

  llvm::BasicBlock *bb_packed =
      llvm::BasicBlock::Create(*context_, "rop.packed", fn);
  llvm::BasicBlock *bb_atomic =
      llvm::BasicBlock::Create(*context_, "rop.atomic", fn);
  llvm::BasicBlock *bb_tile =
      llvm::BasicBlock::Create(*context_, "rop.tile", fn);
  llvm::BasicBlock *bb_rmw = llvm::BasicBlock::Create(*context_, "rop.rmw", fn);
  llvm::BasicBlock *bb_rmw_write =
      llvm::BasicBlock::Create(*context_, "rop.rmw.write", fn);
  llvm::BasicBlock *bb_done =
      llvm::BasicBlock::Create(*context_, "rop.done", fn);

  builder_->CreateCondBr(builder_->CreateICmpNE(packed_base, i64_0), bb_packed,
                         bb_tile);

  /* cuda_full packed framebuffer: 8 bytes/pixel (depth|color), absolute pixel.
   */
  builder_->SetInsertPoint(bb_packed);
  llvm::Value *pix =
      builder_->CreateAdd(builder_->CreateMul(builder_->CreateZExt(y, i64),
                                              builder_->getInt64(640)),
                          builder_->CreateZExt(x, i64));
  llvm::Value *packed_ptr = builder_->CreateIntToPtr(
      builder_->CreateAdd(builder_->CreateAdd(mem_base, packed_base),
                          builder_->CreateMul(pix, builder_->getInt64(8))),
      ptrt);
  builder_->CreateCondBr(builder_->CreateICmpNE(rop_atomic, i32_0), bb_atomic,
                         bb_rmw);

  /* One-launch opaque path: depth in the high 32 bits makes a 64-bit atomicMin
     keep the nearest fragment's color, so all primitives' quads can run in one
     launch order-independently. */
  builder_->SetInsertPoint(bb_atomic);
  llvm::Value *pval =
      builder_->CreateOr(builder_->CreateShl(builder_->CreateZExt(depth, i64),
                                             builder_->getInt64(32)),
                         builder_->CreateZExt(color, i64));
  builder_->CreateAtomicRMW(llvm::AtomicRMWInst::UMin, packed_ptr, pval,
                            llvm::Align(8), llvm::AtomicOrdering::Monotonic);
  builder_->CreateBr(bb_done);

  /* Per-bin internal-fb tile branch: 32x32 tile, 8 bytes (depth|color). */
  builder_->SetInsertPoint(bb_tile);
  llvm::Value *tx = builder_->CreateAnd(x, builder_->getInt32(31));
  llvm::Value *ty = builder_->CreateAnd(y, builder_->getInt32(31));
  llvm::Value *tile_pix =
      builder_->CreateAdd(builder_->CreateMul(builder_->CreateZExt(ty, i64),
                                              builder_->getInt64(32)),
                          builder_->CreateZExt(tx, i64));
  llvm::Value *tile_ptr = builder_->CreateIntToPtr(
      builder_->CreateAdd(builder_->CreateAdd(mem_base, internal_fb),
                          builder_->CreateMul(tile_pix, builder_->getInt64(8))),
      ptrt);
  builder_->CreateBr(bb_rmw);

  /* Shared non-atomic depth-test/blend RMW of a 64-bit packed pixel. */
  builder_->SetInsertPoint(bb_rmw);
  llvm::PHINode *fb_ptr = builder_->CreatePHI(ptrt, 2);
  fb_ptr->addIncoming(packed_ptr, bb_packed);
  fb_ptr->addIncoming(tile_ptr, bb_tile);
  llvm::Value *info_addr = builder_->CreateAdd(mem_base, mscratch);
  llvm::Value *gfx_state_addr = load_at(
      builder_->CreateAdd(info_addr, builder_->getInt64(offsetof(
                                         gfx::GfxFSInfo, gfx_state_addr))),
      i64);
  llvm::Value *state_addr = builder_->CreateAdd(mem_base, gfx_state_addr);
  llvm::Value *dt = builder_->CreateICmpNE(
      load_at(builder_->CreateAdd(
                  state_addr, builder_->getInt64(
                                  offsetof(gfx::GfxState, depth_test_enable))),
              i32),
      i32_0);
  llvm::Value *bl = builder_->CreateICmpNE(
      load_at(builder_->CreateAdd(
                  state_addr,
                  builder_->getInt64(offsetof(gfx::GfxState, blend_enable))),
              i32),
      i32_0);
  llvm::Value *fb_val = builder_->CreateLoad(i64, fb_ptr);
  llvm::Value *old_depth = builder_->CreateTrunc(
      builder_->CreateLShr(fb_val, builder_->getInt64(32)), i32);
  llvm::Value *fb_depth = builder_->CreateBitCast(old_depth, f32);
  llvm::Value *fdepth = builder_->CreateBitCast(depth, f32);
  llvm::Value *early =
      builder_->CreateAnd(dt, builder_->CreateFCmpOGE(fdepth, fb_depth));
  builder_->CreateCondBr(early, bb_done, bb_rmw_write);

  builder_->SetInsertPoint(bb_rmw_write);
  llvm::Value *cur_color = builder_->CreateTrunc(fb_val, i32);
  llvm::Value *out_color =
      builder_->CreateSelect(bl, build_gfx_blend(color, cur_color), color);
  llvm::Value *out_depth = builder_->CreateSelect(dt, depth, old_depth);
  llvm::Value *new_val = builder_->CreateOr(
      builder_->CreateShl(builder_->CreateZExt(out_depth, i64),
                          builder_->getInt64(32)),
      builder_->CreateZExt(out_color, i64));
  builder_->CreateStore(new_val, fb_ptr);
  builder_->CreateBr(bb_done);

  builder_->SetInsertPoint(bb_done);
  builder_->CreateRetVoid();
  return fn;
}

/* gfx_tex(mem_base, mscratch, u, v, tex_id) -> texel, mirroring exec_gfx_tex.
 */
llvm::Function *AOTCUDABuilder::build_gfx_tex_fn() {
  llvm::FunctionType *ft =
      llvm::FunctionType::get(i32, {i64, i64, i32, i32, i8}, false);
  llvm::Function *fn = llvm::Function::Create(
      ft, llvm::Function::InternalLinkage, "gfx_tex", *module_);
  llvm::Value *mem_base = fn->getArg(0);
  llvm::Value *mscratch = fn->getArg(1);
  llvm::Value *u = fn->getArg(2);
  llvm::Value *v = fn->getArg(3);
  llvm::Value *tex_id = fn->getArg(4);

  llvm::BasicBlock *entry = llvm::BasicBlock::Create(*context_, "entry", fn);
  builder_->SetInsertPoint(entry);

  auto load_at = [&](llvm::Value *phys, llvm::Type *ty) {
    return builder_->CreateLoad(ty, builder_->CreateIntToPtr(phys, ptrt));
  };

  llvm::Value *info_addr = builder_->CreateAdd(mem_base, mscratch);
  llvm::Value *gfx_state_addr = load_at(
      builder_->CreateAdd(info_addr, builder_->getInt64(offsetof(
                                         gfx::GfxFSInfo, gfx_state_addr))),
      i64);
  llvm::Value *state_addr = builder_->CreateAdd(mem_base, gfx_state_addr);
  llvm::Value *ts_addr = builder_->CreateAdd(
      state_addr,
      builder_->CreateAdd(
          builder_->getInt64(offsetof(gfx::GfxState, tex_state)),
          builder_->CreateMul(builder_->CreateZExt(tex_id, i64),
                              builder_->getInt64(sizeof(gfx::TexState)))));
  llvm::Value *width =
      load_at(builder_->CreateAdd(
                  ts_addr, builder_->getInt64(offsetof(gfx::TexState, width))),
              i32);
  llvm::Value *height =
      load_at(builder_->CreateAdd(
                  ts_addr, builder_->getInt64(offsetof(gfx::TexState, height))),
              i32);
  llvm::Value *base =
      load_at(builder_->CreateAdd(
                  ts_addr, builder_->getInt64(offsetof(gfx::TexState, base))),
              i64);
  llvm::Value *wrap_u =
      load_at(builder_->CreateAdd(
                  ts_addr, builder_->getInt64(offsetof(gfx::TexState, wrap_u))),
              i32);
  llvm::Value *wrap_v =
      load_at(builder_->CreateAdd(
                  ts_addr, builder_->getInt64(offsetof(gfx::TexState, wrap_v))),
              i32);

  llvm::Value *f_u = builder_->CreateBitCast(u, f32);
  llvm::Value *f_v = builder_->CreateBitCast(v, f32);
  llvm::Value *wu = build_gfx_tex_wrap(fn, wrap_u, f_u);
  llvm::Value *wv = build_gfx_tex_wrap(fn, wrap_v, f_v);
  llvm::Value *mapped_u = builder_->CreateFPToUI(
      builder_->CreateFMul(wu, builder_->CreateUIToFP(width, f32)), i32);
  llvm::Value *mapped_v = builder_->CreateFPToUI(
      builder_->CreateFMul(wv, builder_->CreateUIToFP(height, f32)), i32);
  llvm::Value *idx = builder_->CreateMul(
      builder_->CreateAdd(
          builder_->CreateMul(builder_->CreateZExt(mapped_v, i64),
                              builder_->CreateZExt(width, i64)),
          builder_->CreateZExt(mapped_u, i64)),
      builder_->getInt64(4));
  llvm::Value *texel = load_at(
      builder_->CreateAdd(builder_->CreateAdd(mem_base, base), idx), i32);
  builder_->CreateRet(texel);
  return fn;
}

/* fsa_swap(my_rs1, lane, lane_base) -> u64: quad-confined cross-lane shuffle of
   a 64-bit value, mirroring exec_fsa_swap's packed branch (lane_base=0 also
   covers the unpacked single-workgroup case). */
llvm::Function *AOTCUDABuilder::build_gfx_swap_fn() {
  llvm::FunctionType *ft = llvm::FunctionType::get(i64, {i64, i32, i32}, false);
  llvm::Function *fn = llvm::Function::Create(
      ft, llvm::Function::InternalLinkage, "gfx_swap", *module_);
  llvm::Value *my = fn->getArg(0);
  llvm::Value *lane = fn->getArg(1);
  llvm::Value *lane_base = fn->getArg(2);

  llvm::BasicBlock *entry = llvm::BasicBlock::Create(*context_, "entry", fn);
  builder_->SetInsertPoint(entry);

  llvm::Value *mask = builder_->CreateShl(builder_->getInt32(0xF), lane_base);
  llvm::Value *target = builder_->CreateAdd(
      lane_base, builder_->CreateAnd(lane, builder_->getInt32(3)));
  llvm::Value *lo = builder_->CreateTrunc(my, i32);
  llvm::Value *hi = builder_->CreateTrunc(
      builder_->CreateLShr(my, builder_->getInt64(32)), i32);
  llvm::Value *c = builder_->getInt32(0x1f);
  llvm::Function *shfl = llvm::Intrinsic::getOrInsertDeclaration(
      module_.get(), llvm::Intrinsic::nvvm_shfl_sync_idx_i32);
  llvm::Value *lo2 = builder_->CreateCall(shfl, {mask, lo, target, c});
  llvm::Value *hi2 = builder_->CreateCall(shfl, {mask, hi, target, c});
  llvm::Value *res =
      builder_->CreateOr(builder_->CreateShl(builder_->CreateZExt(hi2, i64),
                                             builder_->getInt64(32)),
                         builder_->CreateZExt(lo2, i64));
  builder_->CreateRet(res);
  return fn;
}

void AOTCUDABuilder::build_gfx_op_functions() {
  gfx_rop_fn_ = build_gfx_rop_fn();
  gfx_tex_fn_ = build_gfx_tex_fn();
  gfx_swap_fn_ = build_gfx_swap_fn();
}

void AOTCUDABuilder::build_gfx_rop(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *pos = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *depth = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *color = builder_->CreateTrunc(build_gpr_read(instr.rs3()), i32);
  builder_->CreateCall(
      gfx_rop_fn_,
      {build_mem_base_read(), build_mscratch_read(), gfx_internal_fb_ssa_, pos,
       depth, color, gfx_packed_base_ssa_, gfx_rop_atomic_ssa_});
  build_pc_plus_4();
}

void AOTCUDABuilder::build_gfx_tex(llvm::Function *func, const RVInstr &instr) {
  llvm::Value *u = builder_->CreateTrunc(build_gpr_read(instr.rs1()), i32);
  llvm::Value *v = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *tex_id = builder_->getInt8(instr.rm());
  llvm::Value *res = builder_->CreateCall(
      gfx_tex_fn_,
      {build_mem_base_read(), build_mscratch_read(), u, v, tex_id});
  build_gpr_write(instr.rd(), builder_->CreateZExt(res, i64));
  build_pc_plus_4();
}

void AOTCUDABuilder::build_gfx_swap(llvm::Function *func,
                                    const RVInstr &instr) {
  llvm::Value *my = build_gpr_read(instr.rs1());
  llvm::Value *lane = builder_->CreateTrunc(build_gpr_read(instr.rs2()), i32);
  llvm::Value *res =
      builder_->CreateCall(gfx_swap_fn_, {my, lane, gfx_lane_base_ssa_});
  build_gpr_write(instr.rd(), res);
  build_pc_plus_4();
}

void AOTCUDABuilder::build_amoswap_w(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Xchg);
}

void AOTCUDABuilder::build_amoadd_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Add);
}

void AOTCUDABuilder::build_amoxor_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Xor);
}

void AOTCUDABuilder::build_amoand_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::And);
}

void AOTCUDABuilder::build_amoor_w(llvm::Function *func, const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Or);
}

void AOTCUDABuilder::build_amomin_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Min);
}

void AOTCUDABuilder::build_amomax_w(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::Max);
}

void AOTCUDABuilder::build_amominu_w(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::UMin);
}

void AOTCUDABuilder::build_amomaxu_w(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_w(func, instr, llvm::AtomicRMWInst::UMax);
}

void AOTCUDABuilder::build_amoswap_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Xchg);
}

void AOTCUDABuilder::build_amoadd_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Add);
}

void AOTCUDABuilder::build_amoxor_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Xor);
}

void AOTCUDABuilder::build_amoand_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::And);
}

void AOTCUDABuilder::build_amoor_d(llvm::Function *func, const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Or);
}

void AOTCUDABuilder::build_amomin_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Min);
}

void AOTCUDABuilder::build_amomax_d(llvm::Function *func,
                                    const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::Max);
}

void AOTCUDABuilder::build_amominu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::UMin);
}

void AOTCUDABuilder::build_amomaxu_d(llvm::Function *func,
                                     const RVInstr &instr) {
  build_amo_d(func, instr, llvm::AtomicRMWInst::UMax);
}

bool AOTCUDABuilder::build_instr(llvm::Function *func, const RVInstr &inst) {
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
      if (loaded_) return false;
      fmt::print("Unsupported instruction type {}\n",
                 static_cast<int>(inst.type()));
      abort();
  }
  return true;
}

void AOTCUDABuilder::build_pc_plus_4() {
  llvm::Value *pc = build_pc_read();
  llvm::Value *new_pc = builder_->CreateAdd(pc, builder_->getInt64(4), "");
  builder_->CreateStore(new_pc, pc_alloca_);
}

llvm::BasicBlock *AOTCUDABuilder::get_basic_block() {
  return builder_->GetInsertBlock();
}

void AOTCUDABuilder::verify_module() {
  std::string str;
  llvm::raw_string_ostream os(str);
  if (llvm::verifyModule(*module_, &os)) {
    if (loaded_) throw std::runtime_error(os.str());
    llvm::errs() << "LLVM module verification failed:\n" << str << "\n";
    module_->print(llvm::errs(), nullptr);
    abort();
  }
}

void AOTCUDABuilder::print_module() { module_->print(llvm::outs(), nullptr); }

std::string AOTCUDABuilder::dump_module() const {
  std::string res;
  llvm::raw_string_ostream os(res);
  module_->print(os, nullptr);
  return res;
}

std::unique_ptr<llvm::TargetMachine> AOTCUDABuilder::get_target_machine() {
  std::string error;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget("nvptx64", error);
  if (!target) {
    llvm::errs() << "Failed to lookup NVPTX target: " << error << "\n";
    abort();
  }
  return std::unique_ptr<llvm::TargetMachine>(target->createTargetMachine(
      "nvptx64-nvidia-cuda", loaded_ ? "sm_75" : "sm_89", "+ptx80",
      llvm::TargetOptions(), llvm::Reloc::PIC_, std::nullopt,
      llvm::CodeGenOptLevel::Aggressive));
}

std::unique_ptr<llvm::LLVMContext> AOTCUDABuilder::take_context() {
  return std::move(context_);
}

std::unique_ptr<llvm::Module> AOTCUDABuilder::take_module() {
  return std::move(module_);
}

void AOTCUDABuilder::optimize_module() {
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

std::string AOTCUDABuilder::dump_asm() {
  auto tm = get_target_machine();
  module_->setDataLayout(tm->createDataLayout());
  llvm::SmallString<0> asm_out;
  llvm::raw_svector_ostream os(asm_out);
  llvm::legacy::PassManager PM;
  tm->addPassesToEmitFile(PM, os, nullptr, llvm::CodeGenFileType::AssemblyFile);
  PM.run(*module_);
  return std::string(asm_out.str());
}

AOTCUDABuilder::InstType AOTCUDABuilder::get_inst_type(InstrType type) {
  switch (type) {
    case JAL:
      return InstType::JAL;
    case BEQ:
    case BNE:
    case BLT:
    case BGE:
    case BLTU:
    case BGEU:
      return InstType::BRANCH;
    case JALR:
      return InstType::JALR;
    case ECALL:
    case EBREAK:
      return InstType::SYSTEM;
    case FSA_BAR:
      return InstType::BARRIER;
    default:
      return InstType::NORMAL;
  }
}

uint64_t AOTCUDABuilder::get_branch_target(const RVInstr &inst, uint64_t pc) {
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

void AOTCUDABuilder::terminator_with_target_uncond(llvm::Function *func,
                                                   const RVInstr &inst,
                                                   uint64_t pc) {
  /* Target is statically known and direct-linked; skip the target PC store
   * to keep pc_alloca_ out of the live-range across the dispatch function.
   * pc_alloca_ already holds the correct JAL PC because build_start_block
   * initialized it and build_pc_plus_4 incremented it per instruction. */
  suppress_pc_write_ = true;
  build_jal(func, inst);
  uint64_t taken_addr = get_branch_target(inst, pc);
  llvm::BasicBlock *BB = get_basic_block();
  auto target_it = block_map_.find(taken_addr);
  if (target_it == block_map_.end()) {
    block_queue_.push(taken_addr);
  }
  unlinked_BB_.push_back({taken_addr, BB});
}

void AOTCUDABuilder::terminator_with_target_cond(llvm::Function *func,
                                                 const RVInstr &inst,
                                                 uint64_t pc) {
  /* Both taken and fall-through targets are static and direct-linked. */
  suppress_pc_write_ = true;
  llvm::BasicBlock *tbb = nullptr;
  switch (inst.type()) {
    case BEQ:
      tbb = build_beq(func, inst);
      break;
    case BNE:
      tbb = build_bne(func, inst);
      break;
    case BLT:
      tbb = build_blt(func, inst);
      break;
    case BGE:
      tbb = build_bge(func, inst);
      break;
    case BLTU:
      tbb = build_bltu(func, inst);
      break;
    case BGEU:
      tbb = build_bgeu(func, inst);
      break;
    default:
      fmt::print("Unsupported terminator with target type\n");
      abort();
  }
  uint64_t taken_addr = get_branch_target(inst, pc);
  auto it = block_map_.find(taken_addr);
  if (it == block_map_.end()) {
    block_queue_.push(taken_addr);
  }
  unlinked_BB_.push_back({taken_addr, tbb});

  uint64_t not_taken_addr = pc + 4;
  it = block_map_.find(not_taken_addr);
  if (it == block_map_.end()) {
    block_queue_.push(not_taken_addr);
  }
  unlinked_BB_.push_back({not_taken_addr, get_basic_block()});
}

void AOTCUDABuilder::terminator_jalr(llvm::Function *func, const RVInstr &inst,
                                     uint64_t pc) {
  build_jalr(func, inst);
  unlinked_BB_.push_back({-1ULL, get_basic_block()});
}

void AOTCUDABuilder::build_trap(unsigned cause, llvm::Value *value) {
  auto trap =
      module_->getOrInsertFunction("guest_trap", voidt, i64, i64, i64, i64);
  builder_->CreateCall(
      trap, {mem_base_ssa_, builder_->getInt64(cause), build_pc_read(), value});
}

// The loaded-kernel wrapper populates work-item CSRs before calling the kernel.
bool AOTCUDABuilder::build_loaded_csr(uint32_t word) {
  unsigned id = word >> 20, op = (word >> 12) & 7, rs = (word >> 15) & 31;
  if (!(op & 3)) return false;
  if ((id == 0xc00 || id == 0xb00) && (op & 3) != 1 && !rs) {
    auto timer = module_->getOrInsertFunction(
        "llvm.nvvm.read.ptx.sreg.globaltimer", i64);
    build_gpr_write((word >> 7) & 31, builder_->CreateCall(timer));
    build_pc_plus_4();
    return true;
  }
  auto it = csrs_.find(id);
  if (it == csrs_.end()) return false;
  // Writable CSRs are stack slots. Read-only CSRs are SSA values.
  auto *old = it->second;
  if (old->getType()->isPointerTy()) {
    old = builder_->CreateLoad(i64, it->second);
    auto *val = op & 4 ? builder_->getInt64(rs) : build_gpr_read(rs);
    if ((op & 3) == 2) val = builder_->CreateOr(old, val);
    if ((op & 3) == 3) val = builder_->CreateAnd(old, builder_->CreateNot(val));
    builder_->CreateStore(val, it->second);
  } else if ((op & 3) == 1 || rs) {
    return false;
  }
  build_gpr_write((word >> 7) & 31, old);
  build_pc_plus_4();
  return true;
}

void AOTCUDABuilder::compile_pending(llvm::Function *func,
                                     const ExecSection &sec) {
  while (!block_queue_.empty()) {
    auto pc = block_queue_.front();
    block_queue_.pop();
    if (!block_map_.count(pc)) compile_block(func, sec, pc);
  }
}

void AOTCUDABuilder::compile_block(llvm::Function *func, const ExecSection &sec,
                                   uint64_t offset) {
  if (!loaded_ && !*reinterpret_cast<const uint32_t *>(&sec.data[offset])) {
    return;
  }

  RVInstr inst;
  int terminated = false;
  uint64_t pc = sec.addr + offset;
  llvm::BasicBlock *block = build_start_block(func, pc);
  block_map_[pc] = block;

  if (loaded_) {
    auto stop = module_->getOrInsertFunction("check_stop", voidt, i64);
    builder_->CreateCall(stop, mem_base_ssa_);
  }
  uint32_t word = 0;
  while (loaded_ || offset < sec.size) {
    pc = sec.addr + offset;
    const uint32_t prev = word;
    if (loaded_) {
      if (++translated_ > 65536)
        throw std::runtime_error("CUDA translation limit exceeded");
      if ((pc & 3) || pc > loaded_->size - 4 ||
          !loaded_->validate(loaded_->user, pc, 4, SIMTSIM_REAL_FETCH)) {
        build_trap(
            pc & 3 ? INSTRUCTION_ADDRESS_MISALIGNED : INSTRUCTION_ACCESS_FAULT,
            builder_->getInt64(pc));
        builder_->CreateRetVoid();
        return;
      }
      std::memcpy(&word, loaded_->backing + pc, sizeof(word));
      if ((word & 0x7f) == 0x73 && (word & 0x7000) && build_loaded_csr(word)) {
        offset += 4;
        continue;
      }
    } else {
      std::memcpy(&word, sec.data + offset, sizeof(word));
    }
    decode(&inst, word);
    if (loaded_) {
      if ((word & 0x707f) == 0x0f) {  // FENCE
        builder_->CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
        build_pc_plus_4();
        offset += 4;
        continue;
      }
      unsigned funct3 = (word >> 12) & 7;
      if ((word & 0xf800007f) == 0x2800002f && (funct3 == 2 || funct3 == 3)) {
        // AMOCAS.W/D uses rd as both the expected value and the result.
        auto *type = funct3 == 2 ? i32 : i64;
        auto *ptr = build_memory_ptr(build_gpr_read(inst.rs1()), type, true);
        auto *cmp =
            builder_->CreateTruncOrBitCast(build_gpr_read(inst.rd()), type);
        auto *val =
            builder_->CreateTruncOrBitCast(build_gpr_read(inst.rs2()), type);
        auto order = llvm::AtomicOrdering::SequentiallyConsistent;
        auto *pair = builder_->CreateAtomicCmpXchg(
            ptr, cmp, val, llvm::Align(1u << funct3), order, order);
        auto *old = builder_->CreateExtractValue(pair, 0);
        build_gpr_write(inst.rd(), builder_->CreateSExtOrTrunc(old, i64));
        build_pc_plus_4();
        offset += 4;
        continue;
      }
      if (word != 0x100073 && !valid_compute_encoding(inst, word))
        inst.set_type(UNDEF);
      if ((word & 0x7f) == 0x53 && inst.rm() >= 4 && inst.rm() <= 6 &&
          ((word >> 27) == 0x18 || (word >> 27) == 0x1a || (word >> 27) == 8))
        inst.set_type(UNDEF);
      if (inst.type() == FSA_BAR && word == 0x10102b) {
        auto sync = module_->getOrInsertFunction("warp_barrier", voidt);
        builder_->CreateCall(sync)->setConvergent();
        build_pc_plus_4();
        offset += 4;
        continue;
      }
      if (inst.type() == EBREAK) {
        build_trap(BREAKPOINT, builder_->getInt64(word));
        builder_->CreateRetVoid();
        return;
      }
    }
#ifdef SIMTSIM_TRACE
    /* Shader modules link against aot_gfx.cu, which carries no probes */
    if (!gfx_ && inst.type() != GFX_ROP && inst.type() != GFX_TEX) {
      build_trace_instr(get_instr_class(inst));
    }
#endif
    switch (get_inst_type(inst.type())) {
      case InstType::NORMAL:
        if (!build_instr(func, inst)) {
          build_trap(ILLEGAL_INSTRUCTION, builder_->getInt64(word));
          builder_->CreateRetVoid();
          return;
        }
        break;
      case InstType::JAL:
        terminator_with_target_uncond(func, inst, pc);
        terminated = true;
        break;
      case InstType::BRANCH:
        terminator_with_target_cond(func, inst, pc);
        terminated = true;
        break;
      case InstType::JALR:
        // Queue the static target of an AUIPC/JALR pair.
        if (loaded_ && (prev & 0x7f) == 0x17 && inst.rs1() &&
            ((prev >> 7) & 31) == inst.rs1()) {
          auto target = pc - 4 + int32_t(prev & 0xfffff000) + inst.simm();
          block_queue_.push(target & ~uint64_t{1});
        }
        terminator_jalr(func, inst, pc);
        terminated = true;
        break;
      case InstType::SYSTEM:
        build_ecall(func, inst);
        terminated = true;
        break;
      case InstType::BARRIER:
        build_fsa_bar(func, inst);
        break;
    }

    offset += 4;

    if (terminated) {
      break;
    }
  }

  if (offset < sec.size ||
      (loaded_ && (inst.type() == JAL || inst.type() == JALR) && inst.rd()))
    block_queue_.push(sec.addr + offset);
}

std::string AOTCUDABuilder::translate_loaded(
    const SimtsimRealMemory &memory, const SimtsimKernelLaunch &launch) {
  loaded_ = &memory;
  auto *func = build_dispatch_func();
  auto *lanes = builder_->getInt64(NUM_THREADS);
  csrs_ = {{0x340, mscratch_ssa_},
           {0xf14, mhartid_ssa_},
           {0xfc0, builder_->CreateUDiv(mhartid_ssa_, lanes)},
           {0xfd0, builder_->CreateURem(mhartid_ssa_, lanes)},
           {0xfe0, lanes}};
  for (unsigned id : {0xbc0, 0xbd0, 0xbd1, 0xbd2, 0xbf0, 0xbf1, 0xbf2, 0xbf4,
                      0xbf5, 0xbf6, 0xbf8, 0xbf9, 0xbfa}) {
    csrs_[id] = builder_->CreateAlloca(i64);
    builder_->CreateStore(i64_0, csrs_[id]);
  }
  block_queue_.push(launch.entry_pc);
  if (launch.trampoline_pc) block_queue_.push(launch.trampoline_pc);
  compile_pending(func, {});
  build_dispatch_end(func, block_map_, unlinked_BB_);
  verify_module();
  optimize_module();
  return dump_asm();
}

void AOTCUDABuilder::translate(const std::vector<ExecSection> &sections) {
  llvm::Function *dispatch_func = build_dispatch_func();
  for (const auto &sec : sections) {
    block_queue_.push(sec.addr);
    compile_pending(dispatch_func, sec);
  }

  build_dispatch_end(dispatch_func, block_map_, unlinked_BB_);
  verify_module();
}

void AOTCUDABuilder::finalize() {
  unopt_ir_ = dump_module();
  optimize_module();
  opt_ir_ = dump_module();

  auto context = take_context();
  auto mod = take_module();

  std::string error;

  llvm::SmallString<0> ptx_buffer;
  llvm::raw_svector_ostream ptx_stream(ptx_buffer);
  llvm::legacy::PassManager pass;

  auto tm = get_target_machine();
  if (tm->addPassesToEmitFile(pass, ptx_stream, nullptr,
                              llvm::CodeGenFileType::AssemblyFile)) {
    fmt::print("TargetMachine can't emit a file of this type\n");
    abort();
  }

  pass.run(*mod);
  ptx_code_ = ptx_buffer.str().str();
}

const std::string &AOTCUDABuilder::get_ptx_code() const { return ptx_code_; }

const std::string &AOTCUDABuilder::get_opt_ir() const { return opt_ir_; }

const std::string &AOTCUDABuilder::get_unopt_ir() const { return unopt_ir_; }

}  // namespace cuda
