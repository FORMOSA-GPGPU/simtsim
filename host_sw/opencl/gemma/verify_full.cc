#include <fmt/core.h>

#include <CL/opencl.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemma_transformer_layer.h"
#include "model_loader.h"

namespace {

struct Args {
  std::string model_path = "gemma-3-270m.bin";
  std::string output_prefix = "full_model";
  std::vector<int> token_ids = {2, 100, 101};
};

std::string read_kernel_source(const std::string &path) {
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("Failed to open kernel file: " + path);
  }
  std::ostringstream source;
  source << file.rdbuf();
  return source.str();
}

int parse_int(const std::string &value, const std::string &name) {
  try {
    size_t pos = 0;
    int result = std::stoi(value, &pos);
    if (pos != value.size()) {
      throw std::invalid_argument("trailing characters");
    }
    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error("Invalid " + name + ": " + value);
  }
}

Args parse_args(int argc, char *argv[]) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      args.model_path = argv[++i];
    } else if (arg == "--token" && i + 1 < argc) {
      args.token_ids = {parse_int(argv[++i], "--token")};
    } else if (arg == "--tokens" && i + 1 < argc) {
      args.token_ids.clear();
      std::stringstream ss(argv[++i]);
      std::string item;
      while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
          args.token_ids.push_back(parse_int(item, "--tokens"));
        }
      }
      if (args.token_ids.empty()) {
        throw std::runtime_error("Invalid --tokens: empty token list");
      }
    } else if (arg == "--output-prefix" && i + 1 < argc) {
      args.output_prefix = argv[++i];
    } else if (arg == "--help") {
      fmt::print(
          "Usage: verify_full [--model PATH] [--token ID] "
          "[--tokens ID0,ID1,...] "
          "[--output-prefix PREFIX]\n");
      std::exit(0);
    } else {
      throw std::runtime_error("Unknown or incomplete argument: " + arg);
    }
  }
  return args;
}

cl::Buffer upload_weights(cl::Context &ctx, float *data, size_t count) {
  return cl::Buffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(float) * count, data);
}

void dump_buffer(cl::CommandQueue &cq, const cl::Buffer &buf, int num_floats,
                 const std::string &path) {
  std::vector<float> host(num_floats);
  cq.enqueueReadBuffer(buf, CL_TRUE, 0, sizeof(float) * num_floats,
                       host.data());

  std::ofstream f(path);
  if (!f) {
    throw std::runtime_error("Failed to open dump file: " + path);
  }
  f << std::fixed
    << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (float v : host) {
    f << v << "\n";
  }
}

size_t round_up(size_t value, size_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

std::string position_prefix(const std::string &prefix, int pos) {
  return prefix + "_pos" + std::to_string(pos);
}

} /* namespace */

int main(int argc, char *argv[]) {
  try {
    const Args args = parse_args(argc, argv);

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
    cl::CommandQueue cq(ctx, device);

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

    ModelLoader model(args.model_path);
    for (int token_id : args.token_ids) {
      if (token_id < 0 || token_id >= model.config.vocab_size) {
        throw std::runtime_error("Token id out of range");
      }
    }

    const int dim = model.config.dim;
    const int vocab_size = model.config.vocab_size;
    const int max_seq_len = 512;
    const size_t local_size = 128;
    const size_t embed_global = round_up(dim, local_size);
    const size_t norm_global = round_up(dim, local_size);
    const size_t vocab_global = round_up(vocab_size, local_size);

    const LayerConfig base_cfg =
        make_layer_config(model.config, 0, max_seq_len);

    std::vector<GemmaTransformerLayer> transformer_layers;
    transformer_layers.reserve(model.config.n_layers);
    for (int i = 0; i < model.config.n_layers; ++i) {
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
          upload_weights(ctx, w.post_attn_layernorm,
                         w.post_attn_layernorm_size),
          upload_weights(ctx, w.pre_ff_layernorm, w.pre_ff_layernorm_size),
          upload_weights(ctx, w.post_ff_layernorm, w.post_ff_layernorm_size),
          upload_weights(ctx, w.gate_proj, w.gate_proj_size),
          upload_weights(ctx, w.up_proj, w.up_proj_size),
          upload_weights(ctx, w.down_proj, w.down_proj_size));
    }

    cl::Buffer d_embed_table =
        upload_weights(ctx, model.embed_tokens, model.embed_tokens_size);
    cl::Buffer d_final_norm =
        upload_weights(ctx, model.final_norm, model.final_norm_size);
    cl::Buffer d_hidden(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
    cl::Buffer d_norm_out(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
    cl::Buffer d_logits(ctx, CL_MEM_READ_WRITE, sizeof(float) * vocab_size);

    cl::Kernel embedding_k(program, "embedding_lookup");
    cl::Kernel rmsnorm_k(program, "rmsnorm");
    cl::Kernel gemm_k(program, "gemm");

    auto dump_model_outputs = [&](const cl::Buffer &hidden,
                                  const std::string &prefix) {
      dump_buffer(cq, hidden, dim, prefix + "_hidden.dump");

      rmsnorm_k.setArg(0, hidden);
      rmsnorm_k.setArg(1, d_final_norm);
      rmsnorm_k.setArg(2, d_norm_out);
      rmsnorm_k.setArg(3, dim);
      rmsnorm_k.setArg(4, base_cfg.epsilon);
      cq.enqueueNDRangeKernel(rmsnorm_k, cl::NullRange,
                              cl::NDRange(norm_global),
                              cl::NDRange(local_size));
      cq.finish();
      dump_buffer(cq, d_norm_out, dim, prefix + "_norm.dump");

      gemm_k.setArg(0, d_logits);
      gemm_k.setArg(1, d_embed_table);
      gemm_k.setArg(2, d_norm_out);
      gemm_k.setArg(3, vocab_size);
      gemm_k.setArg(4, 1);
      gemm_k.setArg(5, dim);
      cq.enqueueNDRangeKernel(gemm_k, cl::NullRange,
                              cl::NDRange(vocab_global, 1),
                              cl::NDRange(local_size, 1));
      cq.finish();
      dump_buffer(cq, d_logits, vocab_size, prefix + "_logits.dump");
    };

    const cl::Buffer *hidden = nullptr;
    for (int pos = 0; pos < static_cast<int>(args.token_ids.size()); ++pos) {
      embedding_k.setArg(0, d_embed_table);
      embedding_k.setArg(1, d_hidden);
      embedding_k.setArg(2, args.token_ids[pos]);
      embedding_k.setArg(3, dim);
      cq.enqueueNDRangeKernel(embedding_k, cl::NullRange,
                              cl::NDRange(embed_global),
                              cl::NDRange(local_size));
      cq.finish();

      hidden = &d_hidden;
      for (int i = 0; i < model.config.n_layers; ++i) {
        hidden = &transformer_layers[i].forward(*hidden, pos, pos + 1);
      }
      cq.finish();
      dump_model_outputs(*hidden, position_prefix(args.output_prefix, pos));
    }

    const int final_pos = static_cast<int>(args.token_ids.size()) - 1;
    dump_model_outputs(*hidden, args.output_prefix);

    fmt::print("Dumped positions 0..{} and final prefix {}\n", final_pos,
               args.output_prefix);
  } catch (const std::exception &e) {
    fmt::print(stderr, "error: {}\n", e.what());
    return 1;
  }

  return 0;
}
