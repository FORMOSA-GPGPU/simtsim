import argparse
import os
import struct
import torch
import numpy as np
from transformers import AutoModelForCausalLM

from download_model import (
    DEFAULT_MODEL_KEY,
    default_model_bin,
    download_model,
    get_model_dir,
    get_model_id,
    is_model_downloaded,
)


EMBED_SUFFIX = "embed_tokens.weight"


def get_state_prefix(state):
    """Return the state-dict prefix in front of the decoder weights.

    Text-only checkpoints use "model.", multimodal ones (gemma-3-4b and up)
    nest the decoder under "model.language_model.". The vision tower has no
    embed_tokens entry, so this match stays unique.
    """
    matches = [key for key in state if key.endswith(EMBED_SUFFIX)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {EMBED_SUFFIX} key, got {matches}")
    return matches[0][: -len(EMBED_SUFFIX)]


def get_rope_scale(text_config):
    """Return the linear RoPE scaling factor of the global-attention layers.

    Gemma3 keeps a separate RoPE setup per layer type. Only the global
    ("full_attention") layers are ever scaled; the sliding-window layers always
    use the unscaled local base frequency.
    """
    params = getattr(text_config, "rope_parameters", None)
    if params is None:
        params = getattr(text_config, "rope_scaling", None)
    if not params:
        return 1.0

    entry = params.get("full_attention", params)
    rope_type = entry.get("rope_type", "default")
    if rope_type == "default":
        return 1.0
    if rope_type == "linear":
        return float(entry["factor"])
    raise ValueError(f"Unsupported rope_type '{rope_type}'")


def export_model(model_id):
    model_dir = get_model_dir(model_id)
    if not is_model_downloaded(model_dir):
        model_dir = download_model(model_id=model_id)

    print(f"Loading {model_dir}...")
    output_file = default_model_bin(model_id)
    if os.path.exists(output_file):
        print(f"File {output_file} already exists. Overwriting.")

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float32,
        use_safetensors=True,
    )
    # Multimodal checkpoints keep the decoder dimensions in a sub-config
    config = getattr(model.config, "text_config", model.config)

    # Extract Model Dimensions
    vocab_size = config.vocab_size
    dim = config.hidden_size
    hidden_dim = config.intermediate_size
    n_layers = config.num_hidden_layers
    n_heads = config.num_attention_heads
    n_kv_heads = getattr(config, "num_key_value_heads", n_heads)
    head_dim = getattr(config, "head_dim", dim // n_heads)
    rope_scale = get_rope_scale(config)

    # The C++ side reuses the embedding table as the lm-head
    if not getattr(config, "tie_word_embeddings", True):
        raise ValueError("Untied lm_head is not supported by the OpenCL runtime")

    state = model.state_dict()
    prefix = get_state_prefix(state)
    print(f"State dict prefix: '{prefix}', rope_scale: {rope_scale}")

    def write_tensor(f, name, transpose=False):
        tensor = state[name].detach().cpu().numpy().astype(np.float32)
        if transpose:
            if tensor.ndim != 2:
                raise ValueError(f"{name} must be 2D to transpose, got {tensor.shape}")
            tensor = tensor.T
        tensor = np.ascontiguousarray(tensor)
        f.write(tensor.flatten().tobytes())
        layout = "transposed" if transpose else "native"
        print(
            f"Wrote {name}: {tensor.shape} {layout} " f"({tensor.nbytes / 1e6:.2f} MB)"
        )

    with open(output_file, "wb") as f:
        # Write the fixed-size header struct
        header = struct.pack(
            "i" * 7 + "f",
            vocab_size,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_scale,
        )
        f.write(header)
        print("Wrote header dimensions.")

        # The C++ loader expects this exact order. Linear weights are exported
        # as [in_features, out_features] for the OpenCL GEMM kernel's B[K, N].
        write_tensor(f, f"{prefix}{EMBED_SUFFIX}")

        for i in range(n_layers):
            layer_prefix = f"{prefix}layers.{i}"
            attn_prefix = f"{layer_prefix}.self_attn"
            mlp_prefix = f"{layer_prefix}.mlp"

            write_tensor(f, f"{attn_prefix}.q_proj.weight", transpose=True)
            write_tensor(f, f"{attn_prefix}.k_proj.weight", transpose=True)
            write_tensor(f, f"{attn_prefix}.v_proj.weight", transpose=True)
            write_tensor(f, f"{attn_prefix}.o_proj.weight", transpose=True)
            write_tensor(f, f"{attn_prefix}.q_norm.weight")
            write_tensor(f, f"{attn_prefix}.k_norm.weight")
            write_tensor(f, f"{mlp_prefix}.gate_proj.weight", transpose=True)
            write_tensor(f, f"{mlp_prefix}.up_proj.weight", transpose=True)
            write_tensor(f, f"{mlp_prefix}.down_proj.weight", transpose=True)
            write_tensor(f, f"{layer_prefix}.input_layernorm.weight")
            write_tensor(f, f"{layer_prefix}.post_attention_layernorm.weight")
            write_tensor(f, f"{layer_prefix}.pre_feedforward_layernorm.weight")
            write_tensor(f, f"{layer_prefix}.post_feedforward_layernorm.weight")

        write_tensor(f, f"{prefix}norm.weight")

    print(f"Export complete: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Gemma model to binary format")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_KEY,
        help="Model key (270m, 1b, etc.) or HuggingFace ID",
    )
    args = parser.parse_args()

    model_id = get_model_id(args.model)
    export_model(model_id)
