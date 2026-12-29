#include "nvptx_compiler.h"

#include <stdexcept>

#include "llvm/ADT/ScopeExit.h"

void cuda::check(CUresult r) {
  if (r == CUDA_SUCCESS) return;
  const char *msg = nullptr;
  cuGetErrorString(r, &msg);
  throw std::runtime_error(msg ? msg : "CUDA driver error");
}

NVPTXCompiler::NVPTXCompiler(const std::string &guest,
                             const std::string &driver) {
  CUlinkState state;
  cuda::check(cuLinkCreate(0, nullptr, nullptr, &state));
  link(state, driver, guest, false);
}

void NVPTXCompiler::link(CUlinkState state, const std::string &driver,
                         const std::string &guest, bool gfx) {
  auto cleanup = llvm::make_scope_exit([&] {
    cuLinkDestroy(state);
  });
  auto add = [&](const std::string &ptx, const char *name) {
    cuda::check(cuLinkAddData(state, CU_JIT_INPUT_PTX,
                              const_cast<char *>(ptx.c_str()), ptx.size() + 1,
                              name, 0, nullptr, nullptr));
  };
  add(driver, "driver.ptx");
  add(guest, "aot_ptx.ptx");
  void *image;
  size_t bytes;
  cuda::check(cuLinkComplete(state, &image, &bytes));
  cuda::check(cuModuleLoadData(&module_, image));
  if (!gfx) {
    auto result = cuModuleGetFunction(&kernel_, module_, "aot_sim");
    if (result != CUDA_SUCCESS) {
      cuModuleUnload(module_);
      cuda::check(result);
    }
  }
}

NVPTXCompiler::~NVPTXCompiler() {
  cuModuleUnload(module_);
  if (owns_context_) cuCtxDestroy(context_);
}
