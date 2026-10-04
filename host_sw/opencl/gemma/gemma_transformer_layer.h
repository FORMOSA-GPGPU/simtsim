#pragma once

#include <CL/opencl.hpp>
#include <string>
#include <vector>

#include "model_loader.h"

struct LayerConfig {
  int hidden_dim;
  int num_heads;
  int num_kv_heads;
  int head_dim;
  int mlp_hidden_dim;
  int max_seq_len;
  float epsilon;
  float theta_base;
  float attn_scale;
  float rope_scale;
};

/* Build the config of one decoder layer from the model header. Every Gemma3
 * variant alternates five sliding-window layers with one global layer, and the
 * two kinds differ in their RoPE parameters. */
LayerConfig make_layer_config(const ModelConfig &model_cfg, int layer_idx,
                              int max_seq_len);

class GemmaTransformerLayer {
 public:
  GemmaTransformerLayer(cl::Context ctx, cl::CommandQueue cq,
                        const cl::Program &program, const LayerConfig &cfg,
                        cl::Buffer input_layernorm_w, cl::Buffer q_norm_w,
                        cl::Buffer k_norm_w, cl::Buffer q_proj_w,
                        cl::Buffer k_proj_w, cl::Buffer v_proj_w,
                        cl::Buffer o_proj_w,
                        cl::Buffer post_attention_layernorm_w,
                        cl::Buffer pre_feedforward_layernorm_w,
                        cl::Buffer post_feedforward_layernorm_w,
                        cl::Buffer gate_proj_w, cl::Buffer up_proj_w,
                        cl::Buffer down_proj_w);

  /* Enqueues the full transformer block and returns the output hidden state.
   * seq_len must equal seq_pos + 1 for autoregressive decoding. */
  const cl::Buffer &forward(const cl::Buffer &input, int seq_pos, int seq_len);

  /* Same computation as forward() but stalls after each stage and writes
   * every intermediate tensor to {stage_name}.dump, one float per line. */
  const cl::Buffer &forward_debug(const cl::Buffer &input, int seq_pos,
                                  int seq_len);

  /* Same computation as forward() but times each requested stage and prints
   * "--- stage:NAME ---" + "kernel_time:X" (microseconds) when
   * SIMTSIM_CONFIG=bench. Empty stages vector benchmarks all stages. */
  const cl::Buffer &forward_bench(const cl::Buffer &input, int seq_pos,
                                  int seq_len,
                                  const std::vector<std::string> &stages);

 private:
  cl::CommandQueue cq_;
  LayerConfig cfg_;

  /* Weight buffers */
  cl::Buffer input_layernorm_w_;
  cl::Buffer q_norm_w_;
  cl::Buffer k_norm_w_;
  cl::Buffer q_proj_w_;
  cl::Buffer k_proj_w_;
  cl::Buffer v_proj_w_;
  cl::Buffer o_proj_w_;
  cl::Buffer post_attention_layernorm_w_;
  cl::Buffer pre_feedforward_layernorm_w_;
  cl::Buffer post_feedforward_layernorm_w_;
  cl::Buffer gate_proj_w_;
  cl::Buffer up_proj_w_;
  cl::Buffer down_proj_w_;

  /* Kernels */
  cl::Kernel rmsnorm_k_;
  cl::Kernel qk_norm_k_;
  cl::Kernel gemm_k_;
  cl::Kernel rope_k_;
  cl::Kernel update_kv_cache_k_;
  cl::Kernel attention_k_;
  cl::Kernel geglu_k_;
  cl::Kernel residual_add_k_;

  /* Intermediate buffers — allocated once, reused every forward pass */
  cl::Buffer pre_att_norm_;
  cl::Buffer q_state_;
  cl::Buffer k_state_;
  cl::Buffer v_state_;
  cl::Buffer att_out_;
  cl::Buffer hidden_state_;
  cl::Buffer post_attn_normed_;
  cl::Buffer pre_mlp_norm_;
  cl::Buffer gate_state_;
  cl::Buffer up_state_;
  cl::Buffer mlp_act_;
  cl::Buffer mlp_out_;
  cl::Buffer scratch_scores_;

  /* Persistent KV cache for this layer */
  cl::Buffer k_cache_;
  cl::Buffer v_cache_;

  void enqueue_rmsnorm(const cl::Buffer &input, const cl::Buffer &weights,
                       cl::Buffer &output, cl::Event *ev = nullptr);
  void enqueue_qk_norm(cl::Buffer &buf, const cl::Buffer &weights,
                       int num_heads, cl::Event *ev = nullptr);
  void enqueue_gemm(cl::Buffer &C, const cl::Buffer &A, const cl::Buffer &B,
                    int M, int N, int K, cl::Event *ev = nullptr);
  void enqueue_rope(cl::Buffer &buf, int num_pairs, int seq_pos,
                    cl::Event *ev = nullptr);
  void enqueue_update_kv_cache(cl::Buffer &cache, const cl::Buffer &current_kv,
                               int seq_pos, cl::Event *ev = nullptr);
  void enqueue_attention(int seq_len, cl::Event *ev = nullptr);
  void enqueue_geglu(cl::Event *ev = nullptr);
  void enqueue_residual_add(cl::Buffer &target, const cl::Buffer &residual,
                            cl::Event *ev = nullptr);
  void dump_buffer(const cl::Buffer &buf, int num_floats,
                   const std::string &name);
};
