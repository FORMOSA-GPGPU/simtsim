#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <argparse/argparse.hpp>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemma_transformer_layer.h"
#include "model_loader.h"

namespace {

std::string read_kernel_source(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Failed to open kernel file: " + path);
  }
  std::ostringstream source;
  source << file.rdbuf();
  return source.str();
}

cl::Buffer upload_weights(cl::Context &ctx, float *data, size_t count) {
  return cl::Buffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(float) * count, data);
}

size_t round_up(size_t value, size_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

constexpr int kMaxSeqLen = 512;

GemmaTransformerLayer make_transformer_layer(cl::Context &ctx,
                                             cl::CommandQueue &cq,
                                             const cl::Program &program,
                                             const ModelConfig &model_config,
                                             const LayerWeights &weights,
                                             int layer_idx) {
  return GemmaTransformerLayer(
      ctx, cq, program, make_layer_config(model_config, layer_idx, kMaxSeqLen),
      upload_weights(ctx, weights.input_layernorm,
                     weights.input_layernorm_size),
      upload_weights(ctx, weights.q_norm, weights.q_norm_size),
      upload_weights(ctx, weights.k_norm, weights.k_norm_size),
      upload_weights(ctx, weights.q_proj, weights.q_proj_size),
      upload_weights(ctx, weights.k_proj, weights.k_proj_size),
      upload_weights(ctx, weights.v_proj, weights.v_proj_size),
      upload_weights(ctx, weights.o_proj, weights.o_proj_size),
      upload_weights(ctx, weights.post_attn_layernorm,
                     weights.post_attn_layernorm_size),
      upload_weights(ctx, weights.pre_ff_layernorm,
                     weights.pre_ff_layernorm_size),
      upload_weights(ctx, weights.post_ff_layernorm,
                     weights.post_ff_layernorm_size),
      upload_weights(ctx, weights.gate_proj, weights.gate_proj_size),
      upload_weights(ctx, weights.up_proj, weights.up_proj_size),
      upload_weights(ctx, weights.down_proj, weights.down_proj_size));
}

} /* namespace */

int main(int argc, char *argv[]) {
  argparse::ArgumentParser args("bench_layer_breakdown");
  args.add_argument("-m", "--model")
      .help("Path to model binary")
      .default_value(std::string("gemma-3-270m.bin"));
  args.add_argument("-l", "--layer")
      .help("Layer index to benchmark")
      .default_value(0)
      .scan<'i', int>();
  args.add_argument("-t", "--token")
      .help("Token ID for the prompt embedding")
      .default_value(1)
      .scan<'i', int>();
  args.add_argument("-s", "--seq-pos")
      .help("Sequence position (KV cache slot)")
      .default_value(0)
      .scan<'i', int>();
  args.add_argument("-w", "--warmup")
      .help("Number of warm-up passes (uses forward(), no output)")
      .default_value(0)
      .scan<'i', int>();
  args.add_argument("-n", "--iters")
      .help("Number of timed passes")
      .default_value(1)
      .scan<'i', int>();
  args.add_argument("stages")
      .help("Stage names to benchmark (empty = all)")
      .nargs(argparse::nargs_pattern::any);

  try {
    args.parse_args(argc, argv);
  } catch (const std::exception &err) {
    fmt::print(stderr, "{}\n", err.what());
    fmt::print(stderr, "{}\n", args.help().str());
    return 1;
  }

  const std::string model_path = args.get<std::string>("--model");
  const int layer_idx = args.get<int>("--layer");
  const int token_id = args.get<int>("--token");
  const int seq_pos = args.get<int>("--seq-pos");
  const int warmup_iters = args.get<int>("--warmup");
  const int bench_iters = args.get<int>("--iters");
  const std::vector<std::string> stages =
      args.get<std::vector<std::string>>("stages");

  try {
    std::vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty()) {
      throw std::runtime_error("No OpenCL platforms available");
    }

    std::vector<cl::Device> devices;
    platforms[0].getDevices(CL_DEVICE_TYPE_ALL, &devices);
    if (devices.empty()) {
      throw std::runtime_error("No OpenCL devices available");
    }

    cl::Device device = devices[0];
    fmt::print("Device: {}\n", device.getInfo<CL_DEVICE_NAME>());

    cl::Context ctx(device);
#ifdef USE_HOST_CL
    cl::CommandQueue cq(ctx, device, CL_QUEUE_PROFILING_ENABLE);
#else
    cl::CommandQueue cq(ctx, device);
#endif

    const std::string kernel_prefix =
        std::string(SIMTSIM_ROOT) + "/host_sw/opencl/gemma/";
    const std::vector<std::string> kernel_files = {
        "embedding.cl", "rmsnorm.cl", "qk_norm.cl",
        "gemm.cl",      "rope.cl",    "kv_cache_update.cl",
        "gqa.cl",       "geglu.cl",   "residual_add.cl",
    };

    cl::Program::Sources sources;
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
    if (layer_idx < 0 || layer_idx >= model.config.n_layers) {
      throw std::runtime_error("Layer index out of range");
    }
    if (token_id < 0 || token_id >= model.config.vocab_size) {
      throw std::runtime_error("Token id out of range");
    }
    if (seq_pos < 0 || seq_pos >= 512) {
      throw std::runtime_error("Sequence position out of range");
    }

    fmt::print("Model: dim={} n_layers={}\n", model.config.dim,
               model.config.n_layers);

    std::vector<GemmaTransformerLayer> transformer_layers;
    transformer_layers.reserve(layer_idx + 1);
    for (int i = 0; i <= layer_idx; ++i) {
      transformer_layers.push_back(make_transformer_layer(
          ctx, cq, program, model.config, model.layers[i], i));
    }

    const int dim = model.config.dim;
    const size_t local_size = 128;
    const size_t embed_global = round_up(dim, local_size);

    cl::Buffer d_embed_table =
        upload_weights(ctx, model.embed_tokens, model.embed_tokens_size);
    cl::Buffer d_hidden(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
    cl::Kernel embedding_k(program, "embedding_lookup");

    /* Embed the input token and prefill layers 0..(layer_idx-1) */
    embedding_k.setArg(0, d_embed_table);
    embedding_k.setArg(1, d_hidden);
    embedding_k.setArg(2, token_id);
    embedding_k.setArg(3, dim);
    cq.enqueueNDRangeKernel(embedding_k, cl::NullRange,
                            cl::NDRange(embed_global), cl::NDRange(local_size));

    const cl::Buffer *hidden = &d_hidden;
    for (int i = 0; i < layer_idx; ++i) {
      hidden = &transformer_layers[i].forward(*hidden, seq_pos, seq_pos + 1);
    }
    cq.finish();

    for (int i = 0; i < warmup_iters; ++i) {
      transformer_layers[layer_idx].forward(*hidden, seq_pos, seq_pos + 1);
    }
    if (warmup_iters > 0) {
      cq.finish();
    }

    fmt::print("Benchmarking layer {} ({} iter(s), seq_pos={})\n", layer_idx,
               bench_iters, seq_pos);
    for (int i = 0; i < bench_iters; ++i) {
      transformer_layers[layer_idx].forward_bench(*hidden, seq_pos, seq_pos + 1,
                                                  stages);
    }
    cq.finish();

  } catch (const std::exception &e) {
    fmt::print(stderr, "error: {}\n", e.what());
    return 1;
  }

  return 0;
}
