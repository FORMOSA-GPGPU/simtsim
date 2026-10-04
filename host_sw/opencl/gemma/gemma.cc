#include <fmt/core.h>
#include <fmt/ranges.h>

#include <CL/opencl.hpp>
#include <algorithm>
#include <argparse/argparse.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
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

static int hex_value(char c) {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  throw std::runtime_error("Invalid hex character in vocab.dump");
}

static std::string decode_hex(const std::string &hex) {
  if ((hex.size() % 2) != 0) {
    throw std::runtime_error("Invalid hex token length in vocab.dump");
  }

  std::string out;
  out.reserve(hex.size() / 2);
  for (size_t i = 0; i < hex.size(); i += 2) {
    const int hi = hex_value(hex[i]);
    const int lo = hex_value(hex[i + 1]);
    out.push_back(static_cast<char>((hi << 4) | lo));
  }
  return out;
}

static std::vector<std::string> load_vocab(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("Failed to open vocab file: " + path);
  }
  std::vector<std::string> vocab;
  std::string line;
  while (std::getline(f, line)) {
    vocab.push_back(decode_hex(line));
  }
  return vocab;
}

/* Decode one SentencePiece token piece to a printable UTF-8 string.
 * Handles two special forms produced by convert_ids_to_tokens():
 *   ▁word  -> " word"   (U+2581 = word-start space marker)
 *   <0xNN> -> raw byte  (byte-fallback tokens for out-of-vocab characters) */
static std::string decode_piece(const std::string &piece) {
  /* Byte-fallback token: exactly "<0xNN>" where NN is a hex byte */
  if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' &&
      piece[2] == 'x' && piece[5] == '>') {
    char byte_val =
        static_cast<char>(std::stoi(piece.substr(3, 2), nullptr, 16));
    return std::string(1, byte_val);
  }

  /* Replace ▁ (UTF-8: E2 96 81) with a regular space */
  const std::string marker = "\xe2\x96\x81";
  std::string result;
  result.reserve(piece.size());
  size_t i = 0;
  while (i < piece.size()) {
    if (piece.compare(i, marker.size(), marker) == 0) {
      result += ' ';
      i += marker.size();
    } else {
      result += piece[i++];
    }
  }
  return result;
}

static cl::Buffer upload_weights(cl::Context &ctx, float *data, size_t count) {
  return cl::Buffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                    sizeof(float) * count, data);
}

int main(int argc, char *argv[]) {
  argparse::ArgumentParser args("gemma");
  args.add_argument("-m", "--model")
      .help("Path to model binary")
      .default_value(std::string("gemma-3-270m.bin"));
  args.add_argument("tokens")
      .help("Token IDs for the prompt")
      .nargs(argparse::nargs_pattern::any);

  try {
    args.parse_args(argc, argv);
  } catch (const std::exception &err) {
    fmt::print(stderr, "{}\n", err.what());
    fmt::print(stderr, "{}\n", args.help().str());
    return 1;
  }

  std::string model_path = args.get<std::string>("--model");
  auto token_strings = args.get<std::vector<std::string>>("tokens");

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
  cl::CommandQueue cq(ctx, device);

  /* Build OpenCL program from all kernel sources */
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

  /* Load model weights from binary file */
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

  /* Working buffers */
  cl::Buffer d_hidden(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
  cl::Buffer d_norm_out(ctx, CL_MEM_READ_WRITE, sizeof(float) * dim);
  cl::Buffer d_logits(ctx, CL_MEM_READ_WRITE, sizeof(float) * vocab_size);
  cl::Buffer d_next_token(ctx, CL_MEM_READ_WRITE, sizeof(int));

  /* Base layer config; the RoPE fields are per layer, see make_layer_config */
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

  const std::vector<std::string> vocab = load_vocab("vocab.dump");

  cl::Kernel embedding_k(program, "embedding_lookup");
  cl::Kernel rmsnorm_k(program, "rmsnorm");
  cl::Kernel gemm_k(program, "gemm");
  cl::Kernel argmax_k(program, "argmax_sampling");

  const size_t local_size = 128;
  const size_t argmax_local = 256;
  const int max_new_tokens = 200;
  const int repeat_window = 64;
  const float repetition_penalty = 1.08f;
  const int bos_token = 2;
  const int eos_token = 1;

  const size_t embed_global =
      ((dim + local_size - 1) / local_size) * local_size;
  const size_t norm_global = ((dim + local_size - 1) / local_size) * local_size;
  const size_t vocab_global =
      ((vocab_size + local_size - 1) / local_size) * local_size;

  /* Build prompt token sequence: BOS followed by any IDs from argv */
  std::vector<int> prompt_tokens;
  prompt_tokens.push_back(bos_token);
  for (const auto &ts : token_strings) {
    prompt_tokens.push_back(std::stoi(ts));
  }
  std::vector<int> all_tokens = prompt_tokens;

  /* Print echoed prompt text (skip BOS) */
  fmt::print("Prompt:");
  for (int i = 1; i < static_cast<int>(prompt_tokens.size()); ++i) {
    int t = prompt_tokens[i];
    if (static_cast<size_t>(t) < vocab.size()) {
      fmt::print("{}", decode_piece(vocab[t]));
    }
  }
  fmt::print("\nOutput:");
  std::fflush(stdout);

  /* Helper: run embedding + all layers for one token at seq_pos, return
   * pointer to the last layer's output hidden state. */
  auto run_layers = [&](int token, int seq_pos) -> const cl::Buffer * {
    int seq_len = seq_pos + 1;
    embedding_k.setArg(0, d_embed_table);
    embedding_k.setArg(1, d_hidden);
    embedding_k.setArg(2, token);
    embedding_k.setArg(3, dim);
    cq.enqueueNDRangeKernel(embedding_k, cl::NullRange,
                            cl::NDRange(embed_global), cl::NDRange(local_size));
    const cl::Buffer *h = &d_hidden;
    for (int l = 0; l < n_layers; ++l) {
      h = &transformer_layers[l].forward(*h, seq_pos, seq_len);
    }
    return h;
  };

  /* Helper: run final norm + lm-head + repeat-penalized argmax on a hidden
   * state buffer, return the sampled token ID. */
  auto sample_next = [&](const cl::Buffer &hidden) -> int {
    rmsnorm_k.setArg(0, hidden);
    rmsnorm_k.setArg(1, d_final_norm);
    rmsnorm_k.setArg(2, d_norm_out);
    rmsnorm_k.setArg(3, dim);
    rmsnorm_k.setArg(4, base_cfg.epsilon);
    cq.enqueueNDRangeKernel(rmsnorm_k, cl::NullRange, cl::NDRange(norm_global),
                            cl::NDRange(local_size));

    gemm_k.setArg(0, d_logits);
    gemm_k.setArg(1, d_embed_table);
    gemm_k.setArg(2, d_norm_out);
    gemm_k.setArg(3, vocab_size);
    gemm_k.setArg(4, 1);
    gemm_k.setArg(5, dim);
    cq.enqueueNDRangeKernel(gemm_k, cl::NullRange, cl::NDRange(vocab_global, 1),
                            cl::NDRange(local_size, 1));

    std::vector<float> logits(vocab_size);
    cq.enqueueReadBuffer(d_logits, CL_TRUE, 0, sizeof(float) * vocab_size,
                         logits.data());

    const int recent_start =
        std::max(0, static_cast<int>(all_tokens.size()) - repeat_window);
    for (int i = recent_start; i < static_cast<int>(all_tokens.size()); ++i) {
      int token = all_tokens[i];
      if (token >= 0 && token < vocab_size) {
        if (logits[token] > 0.0f) {
          logits[token] /= repetition_penalty;
        } else {
          logits[token] *= repetition_penalty;
        }
      }
    }

    int next_token = 0;
    float best_logit = -std::numeric_limits<float>::infinity();
    for (int token = 0; token < vocab_size; ++token) {
      if (logits[token] > best_logit) {
        best_logit = logits[token];
        next_token = token;
      }
    }
    return next_token;
  };

  /* Prefill: process all prompt tokens to populate the KV cache.
   * Sample only from the last prompt token's hidden state. */
  auto start_time = std::chrono::high_resolution_clock::now();
  const cl::Buffer *hidden = nullptr;
  for (int i = 0; i < static_cast<int>(prompt_tokens.size()); ++i) {
    hidden = run_layers(prompt_tokens[i], i);
  }

  int current_token = sample_next(*hidden);
  int seq_pos = static_cast<int>(prompt_tokens.size());

  /* Autoregressive generation */
  for (int step = 0; step < max_new_tokens; ++step) {
    if (current_token == eos_token) {
      break;
    }

    if (static_cast<size_t>(current_token) < vocab.size()) {
      fmt::print("{}", decode_piece(vocab[current_token]));
    }
    std::fflush(stdout);

    hidden = run_layers(current_token, seq_pos);
    all_tokens.push_back(current_token);
    current_token = sample_next(*hidden);
    ++seq_pos;
  }
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
      end_time - start_time);

  fmt::print("\n{}t/s\n", max_new_tokens * 1000 / duration.count());
  return 0;
}
