"""Verify C++ GemmaTransformerLayer forward_debug() stage dumps."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from download_model import DEFAULT_MODEL_KEY, default_model_bin, get_model_id

# Tolerance slack proportional to the largest element of the reference tensor.
# Larger models carry much larger activations, which fp32 accumulation cannot
# reproduce to a fixed absolute tolerance.
SCALE_RTOL = 1e-5

DEFAULT_TOKEN_ID = 100
DEFAULT_SEQ_POS = 0
DEFAULT_LAYER_IDX = 0


_passed = 0
_failed = 0
_skipped = 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default=None, help="Path to verify_layer_breakdown")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help="Model key (270m, 1b, 4b) or HuggingFace ID",
    )
    parser.add_argument("--model-bin", default=None)
    parser.add_argument("--token", type=int, default=DEFAULT_TOKEN_ID)
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER_IDX)
    parser.add_argument("--seq-pos", type=int, default=DEFAULT_SEQ_POS)
    parser.add_argument("--skip-cpp", action="store_true")
    args = parser.parse_args()
    args.model_id = get_model_id(args.model)
    if args.model_bin is None:
        args.model_bin = default_model_bin(args.model_id)
    return args


def default_cpp_binary():
    root = Path(__file__).resolve().parents[3]
    return root / "build" / "bin" / "verify_layer_breakdown"


def run_cpp(args, cpp_bin):
    cmd = [
        str(cpp_bin),
        "--model",
        args.model_bin,
        "--token",
        str(args.token),
        "--layer",
        str(args.layer),
        "--seq-pos",
        str(args.seq_pos),
    ]
    env = os.environ.copy()
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


args = parse_args()
if args.seq_pos != DEFAULT_SEQ_POS:
    raise ValueError("verify_layer_breakdown.py currently supports --seq-pos 0 only")
TOKEN_ID = args.token
SEQ_POS = args.seq_pos
LAYER_IDX = args.layer
if not args.skip_cpp:
    cpp_bin = Path(args.bin) if args.bin is not None else default_cpp_binary()
    run_cpp(args, cpp_bin)

import numpy as np
import torch

from hf_reference import get_text_config, get_text_model, load_reference_model


def load_dump(name):
    try:
        with open(f"{name}.dump") as f:
            return np.array([float(l) for l in f if l.strip()], dtype=np.float32)
    except FileNotFoundError:
        return None


def verify(name, golden, atol=2e-4):
    global _passed, _failed, _skipped
    actual = load_dump(name)
    if actual is None:
        print(f"SKIP  {name:<35}  (no .dump file)")
        _skipped += 1
        return

    expected = np.asarray(golden, dtype=np.float32).flatten()
    if expected.shape != actual.shape:
        print(
            f"FAIL  {name:<35}  shape mismatch expected={expected.shape} got={actual.shape}"
        )
        _failed += 1
        return

    tol = atol + SCALE_RTOL * float(np.abs(expected).max())
    max_diff = float(np.abs(expected - actual).max())
    ok = bool(np.allclose(expected, actual, atol=tol, rtol=0))
    print(
        f"{'PASS' if ok else 'FAIL'}  {name:<35}  "
        f"max_diff={max_diff:.6e}  tol={tol:.6e}"
    )
    if ok:
        _passed += 1
    else:
        _failed += 1


def rmsnorm(x, weight, eps):
    """Matches the C++ rmsnorm kernel exactly."""
    x = x.astype(np.float32)
    sum_sq = np.sum(x**2, dtype=np.float32)
    mean_sq = sum_sq / np.float32(len(x))
    inv_rms = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    return x * inv_rms * (weight.astype(np.float32) + np.float32(1.0))


def qk_norm(x_flat, num_heads, head_dim, weight, eps):
    """Per-head QK normalization, matches the C++ qk_norm kernel exactly."""
    x = x_flat.reshape(num_heads, head_dim).astype(np.float32).copy()
    w = weight.astype(np.float32)
    for h in range(num_heads):
        sum_sq = np.sum(x[h] ** 2, dtype=np.float32)
        inv_rms = np.float32(1.0) / np.sqrt(
            sum_sq / np.float32(head_dim) + np.float32(eps)
        )
        x[h] = x[h] * inv_rms * (w + np.float32(1.0))
    return x.flatten()


def apply_rope(x_flat, num_heads, head_dim, seq_pos, theta_base, rope_scale):
    """Matches the C++ rope kernel exactly (in-place per-head rotation)."""
    x = x_flat.reshape(num_heads, head_dim).astype(np.float32).copy()
    half_dim = head_dim // 2
    dim_idx = np.arange(0, half_dim, dtype=np.float32)
    inv_freq = np.float32(theta_base) ** (
        -(dim_idx * np.float32(2.0) / np.float32(head_dim))
    )
    theta = np.float32(seq_pos) * inv_freq / np.float32(rope_scale)
    cos_t = np.cos(theta).astype(np.float32)
    sin_t = np.sin(theta).astype(np.float32)
    x_first = x[:, :half_dim].copy()
    x_second = x[:, half_dim:].copy()
    x[:, :half_dim] = x_first * cos_t - x_second * sin_t
    x[:, half_dim:] = x_second * cos_t + x_first * sin_t
    return x.flatten()


def geglu(gate, up):
    """Matches the C++ geglu kernel (approximate GELU * up)."""
    x = gate.astype(np.float32)
    tanh_arg = np.float32(0.79788456) * (x + np.float32(0.044715) * x**3)
    gelu_x = (
        np.float32(0.5) * x * (np.float32(1.0) + np.tanh(tanh_arg).astype(np.float32))
    )
    return gelu_x * up.astype(np.float32)


def gqa_attention(q, k_heads, v_heads, num_heads, num_kv_heads, head_dim, scale):
    """
    Matches the C++ attention_gqa kernel.
    q:       [num_heads, head_dim]
    k_heads: [num_kv_heads, seq_len, head_dim]
    v_heads: [num_kv_heads, seq_len, head_dim]
    """
    kv_groups = num_heads // num_kv_heads
    out = np.zeros_like(q)
    for h in range(num_heads):
        kv_h = h // kv_groups
        scores = (q[h] @ k_heads[kv_h].T).astype(np.float32) * np.float32(scale)
        max_s = scores.max()
        exp_s = np.exp(scores - max_s).astype(np.float32)
        weights = (exp_s / exp_s.sum()).astype(np.float32)
        out[h] = (weights @ v_heads[kv_h]).astype(np.float32)
    return out.flatten()


# ── Load model ────────────────────────────────────────────────────────────────

model = load_reference_model(args.model_id)

cfg = get_text_config(model)
text_model = get_text_model(model)
layer = text_model.layers[LAYER_IDX]
attn = layer.self_attn
mlp = layer.mlp

hidden_dim = cfg.hidden_size
num_heads = cfg.num_attention_heads
num_kv_heads = cfg.num_key_value_heads
head_dim = cfg.head_dim
mlp_hidden_dim = cfg.intermediate_size
eps = float(cfg.rms_norm_eps)
scale = float(head_dim) ** -0.5

layer_type = cfg.layer_types[LAYER_IDX]
rope_params = cfg.rope_parameters[layer_type]
theta_base = float(rope_params["rope_theta"])
rope_scale = (
    float(rope_params["factor"]) if rope_params.get("rope_type") == "linear" else 1.0
)

print(
    f"  layer_type={layer_type}  hidden={hidden_dim}  heads={num_heads}"
    f"  kv_heads={num_kv_heads}  head_dim={head_dim}  mlp_dim={mlp_hidden_dim}"
)
print(
    f"  eps={eps}  theta={theta_base}  rope_scale={rope_scale}" f"  scale={scale:.6f}\n"
)

with torch.no_grad():
    w_input_norm = layer.input_layernorm.weight.numpy().astype(np.float32)
    w_q_norm = attn.q_norm.weight.numpy().astype(np.float32)
    w_k_norm = attn.k_norm.weight.numpy().astype(np.float32)
    w_post_attn_norm = layer.post_attention_layernorm.weight.numpy().astype(np.float32)
    w_pre_ff_norm = layer.pre_feedforward_layernorm.weight.numpy().astype(np.float32)
    w_post_ff_norm = layer.post_feedforward_layernorm.weight.numpy().astype(np.float32)
    wq = attn.q_proj.weight.numpy().astype(np.float32)  # [q_dim,   hidden]
    wk = attn.k_proj.weight.numpy().astype(np.float32)  # [kv_dim,  hidden]
    wv = attn.v_proj.weight.numpy().astype(np.float32)  # [kv_dim,  hidden]
    wo = attn.o_proj.weight.numpy().astype(np.float32)  # [hidden,  q_dim ]
    w_gate = mlp.gate_proj.weight.numpy().astype(np.float32)  # [mlp_dim, hidden]
    w_up = mlp.up_proj.weight.numpy().astype(np.float32)  # [mlp_dim, hidden]
    w_down = mlp.down_proj.weight.numpy().astype(np.float32)  # [hidden,  mlp_dim]

    token = torch.tensor([[TOKEN_ID]], dtype=torch.long)
    if LAYER_IDX == 0:
        hidden = text_model.embed_tokens(token)[0, 0].numpy().astype(np.float32)
    else:
        out = model(input_ids=token, output_hidden_states=True, use_cache=False)
        hidden = out.hidden_states[LAYER_IDX][0, 0].numpy().astype(np.float32)

# Verification
pre_att_norm = rmsnorm(hidden, w_input_norm, eps)
verify("pre_att_norm", pre_att_norm)

q = (wq @ pre_att_norm).astype(np.float32)
k = (wk @ pre_att_norm).astype(np.float32)
v = (wv @ pre_att_norm).astype(np.float32)
verify("q_proj", q)
verify("k_proj", k)
verify("v_proj", v)

q = qk_norm(q, num_heads, head_dim, w_q_norm, eps)
k = qk_norm(k, num_kv_heads, head_dim, w_k_norm, eps)
verify("q_qknorm", q)
verify("k_qknorm", k)

q_rope = apply_rope(q, num_heads, head_dim, SEQ_POS, theta_base, rope_scale)
k_rope = apply_rope(k, num_kv_heads, head_dim, SEQ_POS, theta_base, rope_scale)
verify("q_rope", q_rope)
verify("k_rope", k_rope)

seq_len = SEQ_POS + 1
k_cache = k_rope.reshape(num_kv_heads, head_dim)[:, np.newaxis, :]  # [nkv, 1, hd]
v_cache = v.reshape(num_kv_heads, head_dim)[:, np.newaxis, :]  # [nkv, 1, hd]
att_out = gqa_attention(
    q_rope.reshape(num_heads, head_dim),
    k_cache,
    v_cache,
    num_heads,
    num_kv_heads,
    head_dim,
    scale,
)
verify("att_out", att_out)

o_out = (wo @ att_out).astype(np.float32)
verify("o_proj", o_out)

o_normed = rmsnorm(o_out, w_post_attn_norm, eps)
verify("post_attn_norm", o_normed)

post_attn = (o_normed + hidden).astype(np.float32)
verify("post_attn_residual", post_attn)

pre_mlp_norm = rmsnorm(post_attn, w_pre_ff_norm, eps)
verify("pre_mlp_norm", pre_mlp_norm)

gate = (w_gate @ pre_mlp_norm).astype(np.float32)
up = (w_up @ pre_mlp_norm).astype(np.float32)
verify("gate_proj", gate)
verify("up_proj", up)

mlp_act = geglu(gate, up)
verify("mlp_act", mlp_act)

down_out = (w_down @ mlp_act).astype(np.float32)
verify("down_proj", down_out)

down_normed = rmsnorm(down_out, w_post_ff_norm, eps)
verify("post_ff_norm", down_normed)

output = (post_attn + down_normed).astype(np.float32)
verify("output", output)

# ── Summary ───────────────────────────────────────────────────────────────────

print(f"\n{_passed} passed  {_failed} failed  {_skipped} skipped")
sys.exit(0 if _failed == 0 else 1)
