#include "model_loader.h"

#include <fcntl.h>
#include <fmt/core.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <string>

ModelLoader::ModelLoader(const std::string &path) {
  fd_ = open(path.c_str(), O_RDONLY);
  if (fd_ == -1) {
    fmt::print("Error opening file {}: {}\n", path, std::strerror(errno));
    abort();
  }

  size_ = lseek(fd_, 0, SEEK_END);
  lseek(fd_, 0, SEEK_SET);

  data_ = mmap(NULL, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (data_ == MAP_FAILED) {
    fmt::print("Map failed: {} (errno: {})\n", std::strerror(errno), errno);
    abort();
  }

  config = *static_cast<ModelConfig *>(data_);
  /* Legacy files leave this slot zeroed; treat that as "no RoPE scaling" */
  if (config.rope_scale <= 0.0f) {
    config.rope_scale = 1.0f;
  }
  float *ptr = reinterpret_cast<float *>(static_cast<uint8_t *>(data_) +
                                         sizeof(ModelConfig));

  fmt::print("Model {} Config:\n", path);
  fmt::print("  vocab_size: {}\n", config.vocab_size);
  fmt::print("  dim: {}\n", config.dim);
  fmt::print("  hidden_dim: {}\n", config.hidden_dim);
  fmt::print("  n_layers: {}\n", config.n_layers);
  fmt::print("  n_heads: {}\n", config.n_heads);
  fmt::print("  n_kv_heads: {}\n", config.n_kv_heads);
  fmt::print("  head_dim: {}\n", config.head_dim);
  fmt::print("  rope_scale: {}\n", config.rope_scale);

  embed_tokens = ptr;
  embed_tokens_size = static_cast<size_t>(config.vocab_size) * config.dim;
  ptr += embed_tokens_size;

  layers.resize(config.n_layers);
  for (int i = 0; i < config.n_layers; i++) {
    LayerWeights &l = layers[i];

    l.q_proj = ptr;
    l.q_proj_size = config.n_heads * config.head_dim * config.dim;
    ptr += l.q_proj_size;

    l.k_proj = ptr;
    l.k_proj_size = config.n_kv_heads * config.head_dim * config.dim;
    ptr += l.k_proj_size;

    l.v_proj = ptr;
    l.v_proj_size = config.n_kv_heads * config.head_dim * config.dim;
    ptr += l.v_proj_size;

    l.o_proj = ptr;
    l.o_proj_size = config.dim * config.n_heads * config.head_dim;
    ptr += l.o_proj_size;

    l.q_norm = ptr;
    l.q_norm_size = config.head_dim;
    ptr += l.q_norm_size;

    l.k_norm = ptr;
    l.k_norm_size = config.head_dim;
    ptr += l.k_norm_size;

    l.gate_proj = ptr;
    l.gate_proj_size = config.hidden_dim * config.dim;
    ptr += l.gate_proj_size;

    l.up_proj = ptr;
    l.up_proj_size = config.hidden_dim * config.dim;
    ptr += l.up_proj_size;

    l.down_proj = ptr;
    l.down_proj_size = config.dim * config.hidden_dim;
    ptr += l.down_proj_size;

    l.input_layernorm = ptr;
    l.input_layernorm_size = config.dim;
    ptr += l.input_layernorm_size;

    l.post_attn_layernorm = ptr;
    l.post_attn_layernorm_size = config.dim;
    ptr += l.post_attn_layernorm_size;

    l.pre_ff_layernorm = ptr;
    l.pre_ff_layernorm_size = config.dim;
    ptr += l.pre_ff_layernorm_size;

    l.post_ff_layernorm = ptr;
    l.post_ff_layernorm_size = config.dim;
    ptr += l.post_ff_layernorm_size;
  }

  final_norm = ptr;
  final_norm_size = config.dim;
  ptr += final_norm_size;

  /* Nothing above dereferences the mapping, so a header that does not match
   * the file can still be caught here instead of faulting mid-inference */
  const size_t expected =
      reinterpret_cast<uint8_t *>(ptr) - static_cast<uint8_t *>(data_);
  if (expected != size_) {
    fmt::print(
        "Model {} size mismatch: header describes {} bytes, file has {}\n",
        path, expected, size_);
    abort();
  }
}

ModelLoader::~ModelLoader() {
  munmap(data_, size_);
  close(fd_);
}
