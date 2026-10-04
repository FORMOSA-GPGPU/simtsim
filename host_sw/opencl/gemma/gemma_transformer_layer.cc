#include "gemma_transformer_layer.h"

#include <fmt/core.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace {
constexpr size_t kLocalSize1D = 128;
constexpr size_t kGemmLocalRows = 1;
constexpr size_t kGemmLocalCols = 128;

size_t round_up(size_t value, size_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}
}  // namespace

/* Fill in one decoder layer's config from the model header */
LayerConfig make_layer_config(const ModelConfig &model_cfg, int layer_idx,
                              int max_seq_len) {
  LayerConfig cfg;
  cfg.hidden_dim = model_cfg.dim;
  cfg.num_heads = model_cfg.n_heads;
  cfg.num_kv_heads = model_cfg.n_kv_heads;
  cfg.head_dim = model_cfg.head_dim;
  cfg.mlp_hidden_dim = model_cfg.hidden_dim;
  cfg.max_seq_len = max_seq_len;
  cfg.epsilon = 1e-6f;
  cfg.attn_scale = 1.0f / std::sqrt(static_cast<float>(model_cfg.head_dim));

  /* Every sixth layer (indices 5, 11, 17, ...) attends globally; the rest use
   * sliding-window attention. Only the global layers carry RoPE scaling. */
  const bool full_attention = ((layer_idx % 6) == 5);
  cfg.theta_base = full_attention ? 1000000.0f : 10000.0f;
  cfg.rope_scale = full_attention ? model_cfg.rope_scale : 1.0f;
  return cfg;
}

GemmaTransformerLayer::GemmaTransformerLayer(
    cl::Context ctx, cl::CommandQueue cq, const cl::Program &program,
    const LayerConfig &cfg, cl::Buffer input_layernorm_w, cl::Buffer q_norm_w,
    cl::Buffer k_norm_w, cl::Buffer q_proj_w, cl::Buffer k_proj_w,
    cl::Buffer v_proj_w, cl::Buffer o_proj_w,
    cl::Buffer post_attention_layernorm_w,
    cl::Buffer pre_feedforward_layernorm_w,
    cl::Buffer post_feedforward_layernorm_w, cl::Buffer gate_proj_w,
    cl::Buffer up_proj_w, cl::Buffer down_proj_w)
    : cq_(cq),
      cfg_(cfg),
      input_layernorm_w_(input_layernorm_w),
      q_norm_w_(q_norm_w),
      k_norm_w_(k_norm_w),
      q_proj_w_(q_proj_w),
      k_proj_w_(k_proj_w),
      v_proj_w_(v_proj_w),
      o_proj_w_(o_proj_w),
      post_attention_layernorm_w_(post_attention_layernorm_w),
      pre_feedforward_layernorm_w_(pre_feedforward_layernorm_w),
      post_feedforward_layernorm_w_(post_feedforward_layernorm_w),
      gate_proj_w_(gate_proj_w),
      up_proj_w_(up_proj_w),
      down_proj_w_(down_proj_w),
      rmsnorm_k_(program, "rmsnorm"),
      qk_norm_k_(program, "qk_norm"),
      gemm_k_(program, "gemm"),
      rope_k_(program, "rope"),
      update_kv_cache_k_(program, "update_kv_cache"),
      attention_k_(program, "attention_gqa"),
      geglu_k_(program, "geglu"),
      residual_add_k_(program, "residual_add") {
  const size_t fsize = sizeof(float);
  const int h = cfg_.hidden_dim;
  const int q_dim = cfg_.num_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;
  const int mlp = cfg_.mlp_hidden_dim;
  const int cache_elems = cfg_.num_kv_heads * cfg_.max_seq_len * cfg_.head_dim;

  pre_att_norm_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * h);
  q_state_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * q_dim);
  k_state_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * kv_dim);
  v_state_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * kv_dim);
  att_out_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * q_dim);
  hidden_state_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * h);
  post_attn_normed_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * h);
  pre_mlp_norm_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * h);
  gate_state_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * mlp);
  up_state_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * mlp);
  mlp_act_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * mlp);
  mlp_out_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * h);
  scratch_scores_ = cl::Buffer(ctx, CL_MEM_READ_WRITE,
                               fsize * cfg_.num_heads * cfg_.max_seq_len);
  k_cache_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * cache_elems);
  v_cache_ = cl::Buffer(ctx, CL_MEM_READ_WRITE, fsize * cache_elems);
}

void GemmaTransformerLayer::enqueue_rmsnorm(const cl::Buffer &input,
                                            const cl::Buffer &weights,
                                            cl::Buffer &output, cl::Event *ev) {
  rmsnorm_k_.setArg(0, input);
  rmsnorm_k_.setArg(1, weights);
  rmsnorm_k_.setArg(2, output);
  rmsnorm_k_.setArg(3, cfg_.hidden_dim);
  rmsnorm_k_.setArg(4, cfg_.epsilon);
  cq_.enqueueNDRangeKernel(rmsnorm_k_, cl::NullRange,
                           cl::NDRange(round_up(cfg_.hidden_dim, kLocalSize1D)),
                           cl::NDRange(kLocalSize1D), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_qk_norm(cl::Buffer &buf,
                                            const cl::Buffer &weights,
                                            int num_heads, cl::Event *ev) {
  /* In-place: non-overlapping per-head regions make aliased in/out safe. */
  qk_norm_k_.setArg(0, buf);
  qk_norm_k_.setArg(1, weights);
  qk_norm_k_.setArg(2, buf);
  qk_norm_k_.setArg(3, num_heads);
  qk_norm_k_.setArg(4, cfg_.head_dim);
  qk_norm_k_.setArg(5, cfg_.epsilon);
  cq_.enqueueNDRangeKernel(qk_norm_k_, cl::NullRange,
                           cl::NDRange(round_up(num_heads, kLocalSize1D)),
                           cl::NDRange(kLocalSize1D), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_gemm(cl::Buffer &C, const cl::Buffer &A,
                                         const cl::Buffer &B, int M, int N,
                                         int K, cl::Event *ev) {
  gemm_k_.setArg(0, C);
  gemm_k_.setArg(1, A);
  gemm_k_.setArg(2, B);
  gemm_k_.setArg(3, M);
  gemm_k_.setArg(4, N);
  gemm_k_.setArg(5, K);
  cq_.enqueueNDRangeKernel(
      gemm_k_, cl::NullRange,
      cl::NDRange(round_up(M, kGemmLocalRows), round_up(N, kGemmLocalCols)),
      cl::NDRange(kGemmLocalRows, kGemmLocalCols), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_rope(cl::Buffer &buf, int num_pairs,
                                         int seq_pos, cl::Event *ev) {
  /* In-place: each work item reads its pair into locals before writing,
   * so aliased output/input pointers are safe here. */
  rope_k_.setArg(0, buf);
  rope_k_.setArg(1, buf);
  rope_k_.setArg(2, num_pairs);
  rope_k_.setArg(3, cfg_.head_dim);
  rope_k_.setArg(4, seq_pos);
  rope_k_.setArg(5, cfg_.theta_base);
  rope_k_.setArg(6, cfg_.rope_scale);
  cq_.enqueueNDRangeKernel(rope_k_, cl::NullRange,
                           cl::NDRange(round_up(num_pairs, kLocalSize1D)),
                           cl::NDRange(kLocalSize1D), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_update_kv_cache(
    cl::Buffer &cache, const cl::Buffer &current_kv, int seq_pos,
    cl::Event *ev) {
  update_kv_cache_k_.setArg(0, cache);
  update_kv_cache_k_.setArg(1, current_kv);
  update_kv_cache_k_.setArg(2, seq_pos);
  update_kv_cache_k_.setArg(3, cfg_.max_seq_len);
  update_kv_cache_k_.setArg(4, cfg_.num_kv_heads);
  update_kv_cache_k_.setArg(5, cfg_.head_dim);
  const int elems = cfg_.num_kv_heads * cfg_.head_dim;
  cq_.enqueueNDRangeKernel(update_kv_cache_k_, cl::NullRange,
                           cl::NDRange(round_up(elems, kLocalSize1D)),
                           cl::NDRange(kLocalSize1D), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_attention(int seq_len, cl::Event *ev) {
  attention_k_.setArg(0, att_out_);
  attention_k_.setArg(1, q_state_);
  attention_k_.setArg(2, k_cache_);
  attention_k_.setArg(3, v_cache_);
  attention_k_.setArg(4, scratch_scores_);
  attention_k_.setArg(5, cfg_.num_heads);
  attention_k_.setArg(6, cfg_.num_kv_heads);
  attention_k_.setArg(7, seq_len);
  attention_k_.setArg(8, cfg_.max_seq_len);
  attention_k_.setArg(9, cfg_.head_dim);
  attention_k_.setArg(10, cfg_.attn_scale);
  cq_.enqueueNDRangeKernel(attention_k_, cl::NullRange,
                           cl::NDRange(round_up(cfg_.num_heads, kLocalSize1D)),
                           cl::NDRange(kLocalSize1D), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_geglu(cl::Event *ev) {
  geglu_k_.setArg(0, mlp_act_);
  geglu_k_.setArg(1, gate_state_);
  geglu_k_.setArg(2, up_state_);
  geglu_k_.setArg(3, cfg_.mlp_hidden_dim);
  cq_.enqueueNDRangeKernel(
      geglu_k_, cl::NullRange,
      cl::NDRange(round_up(cfg_.mlp_hidden_dim, kLocalSize1D)),
      cl::NDRange(kLocalSize1D), nullptr, ev);
}

void GemmaTransformerLayer::enqueue_residual_add(cl::Buffer &target,
                                                 const cl::Buffer &residual,
                                                 cl::Event *ev) {
  residual_add_k_.setArg(0, target);
  residual_add_k_.setArg(1, residual);
  residual_add_k_.setArg(2, cfg_.hidden_dim);
  cq_.enqueueNDRangeKernel(residual_add_k_, cl::NullRange,
                           cl::NDRange(round_up(cfg_.hidden_dim, kLocalSize1D)),
                           cl::NDRange(kLocalSize1D), nullptr, ev);
}

const cl::Buffer &GemmaTransformerLayer::forward(const cl::Buffer &input,
                                                 int seq_pos, int seq_len) {
  const int q_dim = cfg_.num_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

  /* RMSNorm: input -> pre_att_norm */
  enqueue_rmsnorm(input, input_layernorm_w_, pre_att_norm_);

  /* Q/K/V projections */
  enqueue_gemm(q_state_, pre_att_norm_, q_proj_w_, 1, q_dim, cfg_.hidden_dim);
  enqueue_gemm(k_state_, pre_att_norm_, k_proj_w_, 1, kv_dim, cfg_.hidden_dim);
  enqueue_gemm(v_state_, pre_att_norm_, v_proj_w_, 1, kv_dim, cfg_.hidden_dim);

  /* Per-head QK normalization before RoPE */
  enqueue_qk_norm(q_state_, q_norm_w_, cfg_.num_heads);
  enqueue_qk_norm(k_state_, k_norm_w_, cfg_.num_kv_heads);

  /* Rotary position encoding */
  enqueue_rope(q_state_, cfg_.num_heads * cfg_.head_dim / 2, seq_pos);
  enqueue_rope(k_state_, cfg_.num_kv_heads * cfg_.head_dim / 2, seq_pos);

  /* Write current K and V into the persistent cache */
  enqueue_update_kv_cache(k_cache_, k_state_, seq_pos);
  enqueue_update_kv_cache(v_cache_, v_state_, seq_pos);

  /* GQA attention */
  enqueue_attention(seq_len);

  /* O projection: att_out * o_proj -> hidden_state */
  enqueue_gemm(hidden_state_, att_out_, o_proj_w_, 1, cfg_.hidden_dim, q_dim);

  /* Post-attention norm applied to o_proj output before first residual add */
  enqueue_rmsnorm(hidden_state_, post_attention_layernorm_w_,
                  post_attn_normed_);

  /* First residual add: post_attn_normed = post_attn_normed + input */
  enqueue_residual_add(post_attn_normed_, input);

  /* Pre-feedforward RMSNorm */
  enqueue_rmsnorm(post_attn_normed_, pre_feedforward_layernorm_w_,
                  pre_mlp_norm_);

  /* Gate and Up projections */
  enqueue_gemm(gate_state_, pre_mlp_norm_, gate_proj_w_, 1, cfg_.mlp_hidden_dim,
               cfg_.hidden_dim);
  enqueue_gemm(up_state_, pre_mlp_norm_, up_proj_w_, 1, cfg_.mlp_hidden_dim,
               cfg_.hidden_dim);

  /* GeGLU activation */
  enqueue_geglu();

  /* Down projection: mlp_act * down_proj -> mlp_out */
  enqueue_gemm(mlp_out_, mlp_act_, down_proj_w_, 1, cfg_.hidden_dim,
               cfg_.mlp_hidden_dim);

  /* Post-feedforward norm applied to mlp_out before second residual add */
  enqueue_rmsnorm(mlp_out_, post_feedforward_layernorm_w_, hidden_state_);

  /* Second residual add: hidden_state = hidden_state + post_attn_normed */
  enqueue_residual_add(hidden_state_, post_attn_normed_);

  return hidden_state_;
}

void GemmaTransformerLayer::dump_buffer(const cl::Buffer &buf, int num_floats,
                                        const std::string &name) {
  std::vector<float> host(num_floats);
  cq_.enqueueReadBuffer(buf, CL_TRUE, 0, sizeof(float) * num_floats,
                        host.data());

  std::ofstream f(name + ".dump");
  if (!f) {
    throw std::runtime_error("failed to open " + name + ".dump");
  }
  f << std::fixed
    << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (float v : host) {
    f << v << "\n";
  }
}

const cl::Buffer &GemmaTransformerLayer::forward_debug(const cl::Buffer &input,
                                                       int seq_pos,
                                                       int seq_len) {
  const int q_dim = cfg_.num_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

  fmt::print("pre_att_norm\n");
  enqueue_rmsnorm(input, input_layernorm_w_, pre_att_norm_);
  cq_.finish();
  dump_buffer(pre_att_norm_, cfg_.hidden_dim, "pre_att_norm");

  fmt::print("q_proj\n");
  enqueue_gemm(q_state_, pre_att_norm_, q_proj_w_, 1, q_dim, cfg_.hidden_dim);
  cq_.finish();
  dump_buffer(q_state_, q_dim, "q_proj");

  fmt::print("k_proj\n");
  enqueue_gemm(k_state_, pre_att_norm_, k_proj_w_, 1, kv_dim, cfg_.hidden_dim);
  cq_.finish();
  dump_buffer(k_state_, kv_dim, "k_proj");

  fmt::print("v_proj\n");
  enqueue_gemm(v_state_, pre_att_norm_, v_proj_w_, 1, kv_dim, cfg_.hidden_dim);
  cq_.finish();
  dump_buffer(v_state_, kv_dim, "v_proj");

  fmt::print("q_qknorm\n");
  enqueue_qk_norm(q_state_, q_norm_w_, cfg_.num_heads);
  cq_.finish();
  dump_buffer(q_state_, q_dim, "q_qknorm");

  fmt::print("k_qknorm\n");
  enqueue_qk_norm(k_state_, k_norm_w_, cfg_.num_kv_heads);
  cq_.finish();
  dump_buffer(k_state_, kv_dim, "k_qknorm");

  fmt::print("q_rope\n");
  enqueue_rope(q_state_, cfg_.num_heads * cfg_.head_dim / 2, seq_pos);
  cq_.finish();
  dump_buffer(q_state_, q_dim, "q_rope");

  fmt::print("k_rope\n");
  enqueue_rope(k_state_, cfg_.num_kv_heads * cfg_.head_dim / 2, seq_pos);
  cq_.finish();
  dump_buffer(k_state_, kv_dim, "k_rope");

  fmt::print("k_cache_update\n");
  enqueue_update_kv_cache(k_cache_, k_state_, seq_pos);
  fmt::print("v_cache_update\n");
  enqueue_update_kv_cache(v_cache_, v_state_, seq_pos);
  cq_.finish();

  fmt::print("att_out\n");
  enqueue_attention(seq_len);
  cq_.finish();
  dump_buffer(att_out_, q_dim, "att_out");

  fmt::print("o_proj\n");
  enqueue_gemm(hidden_state_, att_out_, o_proj_w_, 1, cfg_.hidden_dim, q_dim);
  cq_.finish();
  dump_buffer(hidden_state_, cfg_.hidden_dim, "o_proj");

  fmt::print("post_attn_norm\n");
  enqueue_rmsnorm(hidden_state_, post_attention_layernorm_w_,
                  post_attn_normed_);
  cq_.finish();
  dump_buffer(post_attn_normed_, cfg_.hidden_dim, "post_attn_norm");

  fmt::print("post_attn_residual\n");
  enqueue_residual_add(post_attn_normed_, input);
  cq_.finish();
  dump_buffer(post_attn_normed_, cfg_.hidden_dim, "post_attn_residual");

  fmt::print("pre_mlp_norm\n");
  enqueue_rmsnorm(post_attn_normed_, pre_feedforward_layernorm_w_,
                  pre_mlp_norm_);
  cq_.finish();
  dump_buffer(pre_mlp_norm_, cfg_.hidden_dim, "pre_mlp_norm");

  fmt::print("gate_proj\n");
  enqueue_gemm(gate_state_, pre_mlp_norm_, gate_proj_w_, 1, cfg_.mlp_hidden_dim,
               cfg_.hidden_dim);
  cq_.finish();
  dump_buffer(gate_state_, cfg_.mlp_hidden_dim, "gate_proj");

  fmt::print("up_proj\n");
  enqueue_gemm(up_state_, pre_mlp_norm_, up_proj_w_, 1, cfg_.mlp_hidden_dim,
               cfg_.hidden_dim);
  cq_.finish();
  dump_buffer(up_state_, cfg_.mlp_hidden_dim, "up_proj");

  fmt::print("mlp_act\n");
  enqueue_geglu();
  cq_.finish();
  dump_buffer(mlp_act_, cfg_.mlp_hidden_dim, "mlp_act");

  fmt::print("down_proj\n");
  enqueue_gemm(mlp_out_, mlp_act_, down_proj_w_, 1, cfg_.hidden_dim,
               cfg_.mlp_hidden_dim);
  cq_.finish();
  dump_buffer(mlp_out_, cfg_.hidden_dim, "down_proj");

  fmt::print("post_ff_norm\n");
  enqueue_rmsnorm(mlp_out_, post_feedforward_layernorm_w_, hidden_state_);
  cq_.finish();
  dump_buffer(hidden_state_, cfg_.hidden_dim, "post_ff_norm");

  fmt::print("output\n");
  enqueue_residual_add(hidden_state_, post_attn_normed_);
  cq_.finish();
  dump_buffer(hidden_state_, cfg_.hidden_dim, "output");

  return hidden_state_;
}

const cl::Buffer &GemmaTransformerLayer::forward_bench(
    const cl::Buffer &input, int seq_pos, int seq_len,
    const std::vector<std::string> &stages) {
  const char *cfg = std::getenv("SIMTSIM_CONFIG");
  const bool bench = cfg != nullptr && std::string(cfg) == "bench";
  const std::unordered_set<std::string> requested(stages.begin(), stages.end());
  const bool all = requested.empty();

  const int q_dim = cfg_.num_heads * cfg_.head_dim;
  const int kv_dim = cfg_.num_kv_heads * cfg_.head_dim;

  auto run_stage = [&](const std::string &name, auto enqueue_fn) {
    const bool active = all || requested.count(name);
    if (active) {
      fmt::print("--- stage:{} ---\n", name);
    }
    if (bench && active) {
      cq_.finish();
#ifdef USE_HOST_CL
      cl::Event ev;
      enqueue_fn(&ev);
      cq_.finish();
      cl_ulong t_start, t_end;
      ev.getProfilingInfo(CL_PROFILING_COMMAND_START, &t_start);
      ev.getProfilingInfo(CL_PROFILING_COMMAND_END, &t_end);
      const long ns = static_cast<long>(t_end - t_start);
#else
      const auto t0 = std::chrono::high_resolution_clock::now();
      enqueue_fn(nullptr);
      cq_.finish();
      const long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::high_resolution_clock::now() - t0)
                          .count();
#endif
      fmt::print("kernel_time:{}\n", ns);
    } else {
      enqueue_fn(nullptr);
    }
  };

  run_stage("pre_att_norm", [&](cl::Event *ev) {
    enqueue_rmsnorm(input, input_layernorm_w_, pre_att_norm_, ev);
  });
  run_stage("q_proj", [&](cl::Event *ev) {
    enqueue_gemm(q_state_, pre_att_norm_, q_proj_w_, 1, q_dim, cfg_.hidden_dim,
                 ev);
  });
  run_stage("k_proj", [&](cl::Event *ev) {
    enqueue_gemm(k_state_, pre_att_norm_, k_proj_w_, 1, kv_dim, cfg_.hidden_dim,
                 ev);
  });
  run_stage("v_proj", [&](cl::Event *ev) {
    enqueue_gemm(v_state_, pre_att_norm_, v_proj_w_, 1, kv_dim, cfg_.hidden_dim,
                 ev);
  });
  run_stage("q_qknorm", [&](cl::Event *ev) {
    enqueue_qk_norm(q_state_, q_norm_w_, cfg_.num_heads, ev);
  });
  run_stage("k_qknorm", [&](cl::Event *ev) {
    enqueue_qk_norm(k_state_, k_norm_w_, cfg_.num_kv_heads, ev);
  });
  run_stage("q_rope", [&](cl::Event *ev) {
    enqueue_rope(q_state_, cfg_.num_heads * cfg_.head_dim / 2, seq_pos, ev);
  });
  run_stage("k_rope", [&](cl::Event *ev) {
    enqueue_rope(k_state_, cfg_.num_kv_heads * cfg_.head_dim / 2, seq_pos, ev);
  });
  run_stage("k_cache_update", [&](cl::Event *ev) {
    enqueue_update_kv_cache(k_cache_, k_state_, seq_pos, ev);
  });
  run_stage("v_cache_update", [&](cl::Event *ev) {
    enqueue_update_kv_cache(v_cache_, v_state_, seq_pos, ev);
  });
  run_stage("att_out", [&](cl::Event *ev) {
    enqueue_attention(seq_len, ev);
  });
  run_stage("o_proj", [&](cl::Event *ev) {
    enqueue_gemm(hidden_state_, att_out_, o_proj_w_, 1, cfg_.hidden_dim, q_dim,
                 ev);
  });
  run_stage("post_attn_norm", [&](cl::Event *ev) {
    enqueue_rmsnorm(hidden_state_, post_attention_layernorm_w_,
                    post_attn_normed_, ev);
  });
  run_stage("post_attn_residual", [&](cl::Event *ev) {
    enqueue_residual_add(post_attn_normed_, input, ev);
  });
  run_stage("pre_mlp_norm", [&](cl::Event *ev) {
    enqueue_rmsnorm(post_attn_normed_, pre_feedforward_layernorm_w_,
                    pre_mlp_norm_, ev);
  });
  run_stage("gate_proj", [&](cl::Event *ev) {
    enqueue_gemm(gate_state_, pre_mlp_norm_, gate_proj_w_, 1,
                 cfg_.mlp_hidden_dim, cfg_.hidden_dim, ev);
  });
  run_stage("up_proj", [&](cl::Event *ev) {
    enqueue_gemm(up_state_, pre_mlp_norm_, up_proj_w_, 1, cfg_.mlp_hidden_dim,
                 cfg_.hidden_dim, ev);
  });
  run_stage("mlp_act", [&](cl::Event *ev) {
    enqueue_geglu(ev);
  });
  run_stage("down_proj", [&](cl::Event *ev) {
    enqueue_gemm(mlp_out_, mlp_act_, down_proj_w_, 1, cfg_.hidden_dim,
                 cfg_.mlp_hidden_dim, ev);
  });
  run_stage("post_ff_norm", [&](cl::Event *ev) {
    enqueue_rmsnorm(mlp_out_, post_feedforward_layernorm_w_, hidden_state_, ev);
  });
  run_stage("output", [&](cl::Event *ev) {
    enqueue_residual_add(hidden_state_, post_attn_normed_, ev);
  });

  return hidden_state_;
}
