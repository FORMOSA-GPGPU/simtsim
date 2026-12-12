#include "sim_device.h"

#include <fmt/core.h>

#include <chrono>
#include <cstdio>
#include <elfio/elfio.hpp>
#include <fstream>
#include <future>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/trace.h"
#include "core/wginfo.h"
#include "gfx/types.h"
#ifdef SIMTSIM_CUDA
#include "core/uscsim_cu.h"
#endif

SimDevice::SimDevice(std::size_t mem_size, SimDeviceConfig config)
    : config_(config) {
  mem_ = std::make_unique<uint8_t[]>(mem_size);
  dmi = mem_.get();
  mem_size_ = mem_size;

  validate_config(config_);
#ifdef SIMTSIM_CUDA
  if (config_.cuda) {
    usc_ = std::make_unique<USCSimCU>(this, mem_size, config_.bench,
                                      config_.maxreg);
  } else
#endif
      if (config_.mt2) {
    int threads = config_.num_threads > 0 ? config_.num_threads
                                          : std::thread::hardware_concurrency();
    thread_pool_ = std::make_unique<BS::thread_pool<>>(
        threads, [threads](std::optional<std::size_t> opt_index) {
          if (opt_index.has_value()) {
            std::size_t index = opt_index.value();
            std::vector<bool> affinity_mask(threads, false);
            affinity_mask[index] = true;
            BS::this_thread::set_os_thread_affinity(affinity_mask);
          }
        });
    for (int i = 0; i < threads; i++) {
      usc_arr_.emplace_back(USCSim(this, mem_size, config_.simd, config_.ct,
                                   config_.aot, config_.bench));
    }
  } else {
    auto usc_ = std::make_unique<USCSim>(
        this, mem_size, config_.simd, config_.ct, config_.aot, config_.bench);
    if (config_.debug) {
      rsp_stub_ = std::make_unique<RSPStub>(mem_size, 9981, false);
      rsp_stub_->set_debug_if(usc_.get());
      usc_->set_debug_hook(rsp_stub_.get());
    }
    this->usc_ = std::move(usc_);
  }
}

SimDevice::~SimDevice() {}

void SimDevice::validate_config(const SimDeviceConfig &cfg) {
  if (cfg.mt) {
    fmt::print(stderr, "Config 'mt' is deprecated. Use 'mt2' instead.\n");
    abort();
  }

  struct Rule {
    bool invalid;
    const std::string msg;
  };
  const Rule rules[] = {
      {cfg.ct && cfg.debug, "Call threading and debugging"},
      {cfg.aot && cfg.debug, "AOT translation and debugging"},
      {cfg.ct && cfg.aot, "Call threading and AOT translation"},
      {cfg.simd && cfg.debug, "SIMD and debugging"},
      {cfg.simd && cfg.ct, "SIMD and Call threading"},
      {cfg.cuda && cfg.mt2, "CUDA and Multithread2"},
      {cfg.cuda && cfg.debug, "CUDA and debugging"},
  };

  for (const auto r : rules) {
    if (r.invalid) {
      fmt::print("Conflicting feature:{}", r.msg);
      abort();
    }
  }

#if NUM_THREADS != 4
  /* Only the AOT SIMD and AOT CUDA paths support warp sizes other than 4 */
  if (!(cfg.simd && cfg.aot) && !(cfg.cuda && cfg.aot)) {
    fmt::print(stderr,
               "Warp size {} supports only 'simd,aot' or 'cuda,aot' configs\n",
               NUM_THREADS);
    abort();
  }
#endif
}

WGInfo SimDevice::kernel_info(Dim3 global, Dim3 local,
                              uint64_t trampoline) const {
  if (!local.x || !local.y || !local.z) return {};
  return {.dim = global.z > 1   ? 3u
                 : global.y > 1 ? 2u
                                : 1u,
          .local_size = {local.x, local.y, local.z},
          .num_groups = {global.x / local.x, global.y / local.y,
                         global.z / local.z},
          .num_threads = local.x * local.y * local.z,
          .trampoline = trampoline,
          .kargs = arg_ptr,
          .stack_base = stack_base,
          .stack_size = static_cast<uint32_t>(stack_size),
          .local_mem_base = local_mem_base,
          .local_mem_size = local_mem_size};
}

int SimDevice::execute_kernel(USCSim &usc, uint64_t entry, uint64_t slot,
                              WGInfo info, TraceStats &stats, uint64_t limit) {
  return execute_loaded_kernel(
      entry, slot, mem_.get(), mem_size_, info, info.local_mem_size,
      GroupOrder::XFirst,
      [&](auto pc, auto addr, auto threads) {
        usc.launch_workgroup(pc, addr, threads, &stats);
        return 0;
      },
      limit);
}

int SimDevice::load_elf(Program *k) {
  /* Skip loading program if its the same one */
  static std::string active_program = "";
  if (active_program == k->get_name()) {
    return 0;
  }
  active_program = k->get_name();

  for (auto &pseg : k->get_reader().segments) {
    if (pseg->get_type() == ELFIO::PT_LOAD) {
      uint8_t *data = const_cast<uint8_t *>(
          reinterpret_cast<const uint8_t *>(pseg->get_data()));
      size_t size = pseg->get_file_size();
      uint64_t addr = pseg->get_virtual_address();
      if (write_mem(addr, size, data)) {
        fmt::print("Error: Cannot load memory\n");
        return -1;
      }
    }
  }

#ifdef SIMTSIM_CUDA
  if (config_.cuda && config_.aot) {
    auto *usc_cu = reinterpret_cast<USCSimCU *>(usc_.get());
    const std::string &ptx = k->get_ptx_code();
    if (!config_.ptx_file.empty()) {
      std::ofstream f(config_.ptx_file);
      f << ptx;
    }
    usc_cu->set_aot_ptx(ptx);
    return 0;
  }
#endif

  if (config_.mt2) {
    for (auto &u : usc_arr_) {
      if (config_.ct) {
        u.set_ct_cache(k->get_ct_cache());
      }
      if (config_.aot) {
        u.set_aot_cache(k->get_aot_cache());
      }
    }
    return 0;
  }

  if (config_.ct) {
    usc_->set_ct_cache(k->get_ct_cache());
  }
  if (config_.aot) {
    usc_->set_aot_cache(k->get_aot_cache());
  }
  return 0;
}

void SimDevice::set_pointer(PtrType ptr, uint64_t value) {
  switch (ptr) {
    case PtrType::kInfo:
      info_ptr = value;
      break;
    case PtrType::kArg:
      arg_ptr = value;
      break;
    case PtrType::kState:
      gfxstate_ptr = value;
      break;
    case PtrType::kStackBase:
      stack_base = value;
      break;
    case PtrType::kStackSize:
      stack_size = value;
      break;
    case PtrType::kLocalMemBase:
      local_mem_base = value;
      break;
    case PtrType::kLocalMemSize:
      local_mem_size = value;
      break;
  }
}

int SimDevice::launch_vs(Program *k, uint32_t wg_size) {
  if (load_elf(k) < 0) {
    return -1;
  }
  gfx::GfxVSInfo info = {
      .gfx_state_addr = gfxstate_ptr, .wg_id = 0, .wg_size = wg_size};
  write_mem(info_ptr, sizeof(gfx::GfxVSInfo),
            reinterpret_cast<uint8_t *>(&info));

  usc_->launch_workgroup(k->get_entry(), info_ptr, wg_size);
  return 0;
}

int SimDevice::launch_kernel(Program *k, const std::string &kernel_name,
                             Dim3 global_size, Dim3 local_size) {
  if (load_elf(k) < 0) {
    return -1;
  }
  const auto entry = k->get_entry();
  const auto info =
      kernel_info(global_size, local_size, k->find_sym_addr(kernel_name));
  auto *usc = static_cast<USCSim *>(usc_.get());
  usc->reset_inst_count();
  if (config_.sremap && stack_size > 0) {
    StackRemapper remapper;
    remapper.enable = true;
    remapper.stack_group_size = NUM_THREADS;
    remapper.stack_start = stack_base;
    remapper.stack_size_per_thread = stack_size;
    uint64_t wg_threads = local_size.x * local_size.y * local_size.z;
    remapper.stack_end = stack_base + wg_threads * stack_size - 1;
    remapper.init();
    usc->set_stack_remapper(remapper);
  }
  TraceStats agg{};
  auto start = std::chrono::high_resolution_clock::now();
  int rc = execute_kernel(*usc, entry, info_ptr, info, agg);
  auto end = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
  if (config_.bench) {
    fmt::print("kernel_time:{}\n", duration.count());
    fmt::print("inst_count:{}\n", usc->get_inst_count());
    for (int i = 0; i < IC_COUNT; i++) {
      fmt::print("instr_count_{}:{}\n", i, agg.instr_count_[i]);
    }
    for (int i = 0; i < NUM_THREADS + 1; i++) {
      fmt::print("lane_hist_{}:{}\n", i, agg.lane_hist_[i]);
    }
    fmt::print("mem_warp_count:{}\n", agg.mem_warp_count_);
    fmt::print("mem_lane_count:{}\n", agg.mem_lane_count_);
    fmt::print("mem_cacheline_count:{}\n", agg.mem_cacheline_count_);
  }
  return rc;
}

int SimDevice::launch_kernel_mt(Program *k, const std::string &kernel_name,
                                Dim3 global_size, Dim3 local_size) {
  if (load_elf(k) < 0) {
    return -1;
  }
  const auto entry = k->get_entry();
  const auto info =
      kernel_info(global_size, local_size, k->find_sym_addr(kernel_name));
  if (config_.sremap && stack_size > 0) {
    uint64_t wg_threads = local_size.x * local_size.y * local_size.z;
    for (std::size_t i = 0; i < usc_arr_.size(); i++) {
      StackRemapper remapper;
      remapper.enable = true;
      remapper.stack_group_size = NUM_THREADS;
      remapper.stack_start = stack_base + i * stack_size * wg_threads;
      remapper.stack_size_per_thread = stack_size;
      remapper.stack_end = stack_base + i * stack_size * wg_threads +
                           wg_threads * stack_size - 1;
      remapper.init();
      usc_arr_[i].set_stack_remapper(remapper);
    }
  }
  const auto &groups = info.num_groups;
  uint64_t count = uint64_t{groups[0]} * groups[1];
  if (!count || !groups[2] || count > UINT64_MAX / groups[2]) return -1;
  count *= groups[2];
  const auto batch_size = 1 + (count - 1) / usc_arr_.size();
  const auto num_valid_batch = 1 + (count - 1) / batch_size;
  auto start = std::chrono::high_resolution_clock::now();
  std::vector<TraceStats> batch_stats(num_valid_batch);
  std::vector<std::future<int>> wg_batch_futures(num_valid_batch);
  for (size_t i = 0; i < num_valid_batch; i++) {
    wg_batch_futures[i] = thread_pool_->submit_task([&, i] {
      uint64_t first = i * batch_size;
      WGInfo batch = info;
      batch.wg_id[0] = first % groups[0];
      batch.wg_id[1] = first / groups[0] % groups[1];
      batch.wg_id[2] = first / groups[0] / groups[1];
      batch.stack_base += i * stack_size * info.num_threads;
      batch.local_mem_base += first * local_mem_size;
      return execute_kernel(usc_arr_[i], entry, info_ptr + i * sizeof(WGInfo),
                            batch, batch_stats[i], batch_size);
    });
  }

  int rc = 0;
  for (auto &future : wg_batch_futures) {
    if (future.get() < 0) rc = -1;
  }
  auto end = std::chrono::high_resolution_clock::now();
  auto duration =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
  if (config_.bench) {
    TraceStats agg = {};
    for (auto &s : batch_stats) {
      for (int i = 0; i < IC_COUNT; i++) {
        agg.instr_count_[i] += s.instr_count_[i];
      }
      for (int i = 0; i < NUM_THREADS + 1; i++) {
        agg.lane_hist_[i] += s.lane_hist_[i];
      }
      agg.mem_warp_count_ += s.mem_warp_count_;
      agg.mem_lane_count_ += s.mem_lane_count_;
      agg.mem_cacheline_count_ += s.mem_cacheline_count_;
    }
    fmt::print("kernel_time:{}\n", duration.count());
    for (int i = 0; i < IC_COUNT; i++) {
      fmt::print("instr_count_{}:{}\n", i, agg.instr_count_[i]);
    }
    for (int i = 0; i < NUM_THREADS + 1; i++) {
      fmt::print("lane_hist_{}:{}\n", i, agg.lane_hist_[i]);
    }
    fmt::print("mem_warp_count:{}\n", agg.mem_warp_count_);
    fmt::print("mem_lane_count:{}\n", agg.mem_lane_count_);
    fmt::print("mem_cacheline_count:{}\n", agg.mem_cacheline_count_);
  }
  return rc;
}

#ifdef SIMTSIM_CUDA
int SimDevice::launch_kernel_cu(Program *k, const std::string &kernel_name,
                                Dim3 global_size, Dim3 local_size) {
  if (load_elf(k) < 0) {
    return -1;
  }
  uint64_t trampoline = k->find_sym_addr(kernel_name);
  Dim3 grid_dim = {
      global_size.x / local_size.x,
      global_size.y / local_size.y,
      global_size.z / local_size.z,
  };
  Dim3 block_dim = {local_size.x, local_size.y, local_size.z};

  auto *usc_cu = reinterpret_cast<USCSimCU *>(usc_.get());
  if (config_.sremap && stack_size > 0) {
    StackRemapper remapper;
    remapper.enable = true;
    remapper.stack_group_size = NUM_THREADS;
    remapper.stack_start = stack_base;
    remapper.stack_size_per_thread = stack_size;
    uint64_t wg_threads = local_size.x * local_size.y * local_size.z;
    uint64_t num_wg =
        static_cast<uint64_t>(grid_dim.x) * grid_dim.y * grid_dim.z;
    remapper.stack_end = stack_base + num_wg * wg_threads * stack_size - 1;
    remapper.init();
    usc_cu->set_stack_remapper(remapper);
  }
  usc_cu->launch_kernel(k->get_entry(), info_ptr, stack_base, stack_size,
                        grid_dim, block_dim, arg_ptr, trampoline,
                        local_mem_base, local_mem_size, config_.aot);
  return 0;
}
#endif

int SimDevice::write_mem(uint64_t addr, size_t size, const uint8_t *buf) {
  if (addr + size >= mem_size_) {
    return -1;
  }
#ifdef SIMTSIM_CUDA
  if (config_.cuda) {
    auto *usc_cu = reinterpret_cast<USCSimCU *>(usc_.get());
    usc_cu->load_mem(buf, size, addr);
    return 0;
  }
#endif
  for (size_t i = 0; i < size; i++) {
    sb(addr + i, buf[i]);
  }
  return 0;
}

int SimDevice::read_mem(uint8_t *buf, uint64_t addr, size_t size) {
  if (addr + size >= mem_size_) {
    return -1;
  }
#ifdef SIMTSIM_CUDA
  if (config_.cuda) {
    auto *usc_cu = reinterpret_cast<USCSimCU *>(usc_.get());
    usc_cu->unload_mem(buf, size, addr);
    return 0;
  }
#endif
  for (size_t i = 0; i < size; i++) {
    buf[i] = lbu(addr + i);
  }
  return 0;
}

int64_t SimDevice::ld(uint64_t addr) {
  return *reinterpret_cast<int64_t *>(&mem_[addr]);
}
int64_t SimDevice::lw(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int32_t *>(&mem_[addr]));
}
int64_t SimDevice::lh(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int16_t *>(&mem_[addr]));
}
int64_t SimDevice::lb(uint64_t addr) {
  return static_cast<int64_t>(*reinterpret_cast<int8_t *>(&mem_[addr]));
}
uint64_t SimDevice::lwu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&mem_[addr]));
}
uint64_t SimDevice::lhu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint16_t *>(&mem_[addr]));
}
uint64_t SimDevice::lbu(uint64_t addr) {
  return static_cast<uint64_t>(*reinterpret_cast<uint8_t *>(&mem_[addr]));
}

void SimDevice::sd(uint64_t addr, uint64_t value) {
  *reinterpret_cast<uint64_t *>(&mem_[addr]) = value;
}
void SimDevice::sw(uint64_t addr, uint32_t value) {
  *reinterpret_cast<uint32_t *>(&mem_[addr]) = value;
}
void SimDevice::sh(uint64_t addr, uint16_t value) {
  *reinterpret_cast<uint16_t *>(&mem_[addr]) = value;
}
void SimDevice::sb(uint64_t addr, uint8_t value) {
  *reinterpret_cast<uint8_t *>(&mem_[addr]) = value;
}

size_t SimDevice::max_mem_size() const { return mem_size_; }
