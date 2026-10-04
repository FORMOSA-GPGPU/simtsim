#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <algorithm>
#include <argparse/argparse.hpp>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemma_transformer_layer.h"
#include "model_loader.h"

static std::string read_kernel_source(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Failed to open kernel file: " + path);
  }
  std::ostringstream source;
  source << file.rdbuf();
  return source.str();
}

static cl::Buffer upload_weights(cl::Context &ctx, float *data, size_t count) {
  return cl::Buffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(float) * count, data);
}

int main(int argc, char *argv[]) {
  argparse::ArgumentParser args("bench_single_pass");
  args.add_argument("-m", "--model")
      .help("Path to model binary")
      .default_value(std::string("gemma-3-270m.bin"));
  args.add_argument("-w", "--warmup")
      .help("Number of warm-up passes")
      .default_value(0)
      .scan<'i', int>();
  args.add_argument("-n", "--iters")
      .help("Number of timed passes")
      .default_value(1)
      .scan<'i', int>();
  args.add_argument("-s", "--seq-pos")
      .help(
          "Sequence position for the single forward pass (controls RoPE and KV "
          "cache slot)")
      .default_value(0)
      .scan<'i', int>();
  args.add_argument("-b", "--breakdown")
      .help(
          "After the timed passes, replay the pass with every kernel of every "
          "layer instrumented, printing per-stage kernel times")
      .default_value(false)
      .implicit_value(true);

  try {
    args.parse_args(argc, argv);
  } catch (const std::exception &err) {
    fmt::print(stderr, "{}\n", err.what());
    fmt::print(stderr, "{}\n", args.help().str());
    return 1;
  }

  const std::string model_path = args.get<std::string>("--model");
  const int warmup_iters = args.get<int>("--warmup");
  const int bench_iters = args.get<int>("--iters");
  const int seq_pos = args.get<int>("--seq-pos");
  const int seq_len = seq_pos + 1;
  const bool breakdown = args.get<bool>("--breakdown");

  std::vector<cl::Platform> platforms;
  cl::Platform::get(&platforms);
  if (platforms.empty()) {
    fmt::print("No OpenCL platforms available\n");
    return 1;
  }

  std::vector<cl::Device> devices;
  platforms[0].getDevices(CL_DEVICE_TYPE_ALL, &devices);
  if (devices.empty()) {
    fmt::print("No OpenCL devices available\n");
    return 1;
  }
  cl::Device device = devices[0];
  fmt::print("Device: {}\n", device.getInfo<CL_DEVICE_NAME>());

  cl::Context ctx(device);
#ifdef USE_HOST_CL
  /* The per-stage breakdown reads event profiling info on the native build. */
  cl::CommandQueue cq(ctx, device, CL_QUEUE_PROFILING_ENABLE);
#else
  cl::CommandQueue cq(ctx, device);
#endif

  const std::string kernel_prefix =
      std::string(SIMTSIM_ROOT) + "/host_sw/opencl/gemma/";
  cl::Program::Sources sources;
  const std::vector<std::string> kernel_files = {
      "embedding.cl",    "rmsnorm.cl",         "qk_norm.cl", "gemm.cl",
      "rope.cl",         "kv_cache_update.cl", "gqa.cl",     "geglu.cl",
      "residual_add.cl", "argmax.cl",
  };
  for (const std::string &file : kernel_files) {
    sources.push_back(read_kernel_source(kernel_prefix + file));
  }

  cl::Program program(ctx, sources);
  try {
    program.build({device});
  } catch (cl::Error &) {
    fmt::print("Build error:\n{}\n",
               program.getBuildInfo<CL_PROGRAM_BUILD_LOG>(device));
    return 1;
  }

  ModelLoader model(model_path);
  const int dim = model.config.dim;
  const int n_layers = model.config.n_layers;
  const int vocab_size = model.config.vocab_size;
  fmt::print("Model: dim={} n_layers={} vocab_size={}\n", dim, n_layers,
             vocab_size);

  cl::Buffer d_embed_table =
      upload_weights(ctx, model.embed_tokens, model.embed_tokens_size);
  cl::Buffer d_final_norm =
      upload_weights(ctx, model.final_norm, model.final_norm_size);

  cl::Buffer d_hidden(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
  cl::Buffer d_norm_out(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
  cl::Buffer d_logits(ctx, CL_MEM_READ_WRITE, sizeof(float) * vocab_size);

  const int max_seq_len = 512;
  const LayerConfig base_cfg = make_layer_config(model.config, 0, max_seq_len);

  std::vector<GemmaTransformerLayer> transformer_layers;
  transformer_layers.reserve(n_layers);
  for (int i = 0; i < n_layers; ++i) {
    const LayerWeights &w = model.layers[i];

    transformer_layers.emplace_back(
        ctx, cq, program, make_layer_config(model.config, i, max_seq_len),
        upload_weights(ctx, w.input_layernorm, w.input_layernorm_size),
        upload_weights(ctx, w.q_norm, w.q_norm_size),
        upload_weights(ctx, w.k_norm, w.k_norm_size),
        upload_weights(ctx, w.q_proj, w.q_proj_size),
        upload_weights(ctx, w.k_proj, w.k_proj_size),
        upload_weights(ctx, w.v_proj, w.v_proj_size),
        upload_weights(ctx, w.o_proj, w.o_proj_size),
        upload_weights(ctx, w.post_attn_layernorm, w.post_attn_layernorm_size),
        upload_weights(ctx, w.pre_ff_layernorm, w.pre_ff_layernorm_size),
        upload_weights(ctx, w.post_ff_layernorm, w.post_ff_layernorm_size),
        upload_weights(ctx, w.gate_proj, w.gate_proj_size),
        upload_weights(ctx, w.up_proj, w.up_proj_size),
        upload_weights(ctx, w.down_proj, w.down_proj_size));
  }

  cl::Kernel embedding_k(program, "embedding_lookup");
  cl::Kernel rmsnorm_k(program, "rmsnorm");
  cl::Kernel gemm_k(program, "gemm");

  const size_t local_size = 128;
  const size_t embed_global =
      ((dim + local_size - 1) / local_size) * local_size;
  const size_t norm_global = ((dim + local_size - 1) / local_size) * local_size;
  const size_t vocab_global =
      ((vocab_size + local_size - 1) / local_size) * local_size;

  /* Use token ID 1 as a fixed, stable input for all benchmark passes */
  const int bench_token = 1;

  /* Set while replaying the pass for the per-stage breakdown. */
  bool instrument = false;

  /* Mirrors GemmaTransformerLayer::forward_bench so that the kernels outside
     the transformer layers report their time in the same format. On the
     simulator builds the simulator prints kernel_time itself for every launch,
     therefore only the native build times the stage here. */
  auto run_stage = [&](const std::string &name, auto enqueue_fn) {
    if (!instrument) {
      enqueue_fn(nullptr);
      return;
    }
    fmt::print("--- stage:{} ---\n", name);
#ifdef USE_HOST_CL
    cq.finish();
    cl::Event ev;
    enqueue_fn(&ev);
    cq.finish();
    cl_ulong t_start, t_end;
    ev.getProfilingInfo(CL_PROFILING_COMMAND_START, &t_start);
    ev.getProfilingInfo(CL_PROFILING_COMMAND_END, &t_end);
    fmt::print("kernel_time:{}\n", static_cast<long>(t_end - t_start));
#else
    enqueue_fn(nullptr);
#endif
  };

  auto run_single_pass = [&]() {
    embedding_k.setArg(0, d_embed_table);
    embedding_k.setArg(1, d_hidden);
    embedding_k.setArg(2, bench_token);
    embedding_k.setArg(3, dim);
    run_stage("embedding", [&](cl::Event *ev) {
      cq.enqueueNDRangeKernel(embedding_k, cl::NullRange,
                              cl::NDRange(embed_global),
                              cl::NDRange(local_size), nullptr, ev);
    });

    const cl::Buffer *h = &d_hidden;
    for (int l = 0; l < n_layers; ++l) {
      h = instrument
              ? &transformer_layers[l].forward_bench(*h, seq_pos, seq_len, {})
              : &transformer_layers[l].forward(*h, seq_pos, seq_len);
    }

    rmsnorm_k.setArg(0, *h);
    rmsnorm_k.setArg(1, d_final_norm);
    rmsnorm_k.setArg(2, d_norm_out);
    rmsnorm_k.setArg(3, dim);
    rmsnorm_k.setArg(4, base_cfg.epsilon);
    run_stage("final_norm", [&](cl::Event *ev) {
      cq.enqueueNDRangeKernel(rmsnorm_k, cl::NullRange,
                              cl::NDRange(norm_global), cl::NDRange(local_size),
                              nullptr, ev);
    });

    gemm_k.setArg(0, d_logits);
    gemm_k.setArg(1, d_embed_table);
    gemm_k.setArg(2, d_norm_out);
    gemm_k.setArg(3, vocab_size);
    gemm_k.setArg(4, 1);
    gemm_k.setArg(5, dim);
    run_stage("lm_head", [&](cl::Event *ev) {
      cq.enqueueNDRangeKernel(gemm_k, cl::NullRange,
                              cl::NDRange(vocab_global, 1),
                              cl::NDRange(local_size, 1), nullptr, ev);
    });

    cq.finish();
  };

  fmt::print("Warm-up ({} passes)...\n", warmup_iters);
  for (int i = 0; i < warmup_iters; ++i) {
    run_single_pass();
  }

  fmt::print("Benchmarking ({} passes, seq_pos={})...\n", bench_iters, seq_pos);
  std::vector<double> times_ms(bench_iters);
  for (int i = 0; i < bench_iters; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    run_single_pass();
    auto t1 = std::chrono::high_resolution_clock::now();
    times_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  std::sort(times_ms.begin(), times_ms.end());
  const double sum = std::accumulate(times_ms.begin(), times_ms.end(), 0.0);
  const double mean = sum / bench_iters;

  fmt::print("\nSingle-pass latency over {} iterations:\n", bench_iters);
  fmt::print("  mean   {:.2f} ms  ({:.1f} t/s)\n", mean, 1000.0 / mean);

  /* Replay the pass with every kernel instrumented. This is kept apart from
     the loop above because the per-stage timing serializes the queue, which
     would inflate the wall clock latency reported there. */
  if (breakdown) {
    fmt::print("\nPer-stage breakdown ({} passes, all {} layers)\n",
               bench_iters, n_layers);
    instrument = true;
    for (int i = 0; i < bench_iters; ++i) {
      fmt::print("=== pass ===\n");
      run_single_pass();
    }
    instrument = false;
  }

  return 0;
}
