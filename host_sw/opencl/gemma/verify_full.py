"""Compare OpenCL Gemma full-model output with Hugging Face."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from download_model import DEFAULT_MODEL_KEY, default_model_bin, get_model_id
from hf_reference import get_text_model, load_reference_model


DEFAULT_TOKENS = [2, 100, 101]
HIDDEN_ATOL = 2e-3
HIDDEN_RTOL = 1e-4
# Gemma3 hidden states hold a handful of very large activations (~1.5e5 in 4B)
# next to near-zero ones, and fp32 accumulation cannot resolve the small
# elements to a fixed absolute tolerance. Allow slack proportional to the
# largest element of the tensor on top of HIDDEN_ATOL.
HIDDEN_SCALE_RTOL = 1e-5
NORM_ATOL = 5e-3
NORM_RTOL = 1e-4
LOGITS_ATOL = 1e-3
LOGITS_RTOL = 0.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default=None, help="Path to verify_full")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help="Model key (270m, 1b, 4b) or HuggingFace ID",
    )
    parser.add_argument("--model-bin", default=None)
    parser.add_argument("--token", type=int, default=None)
    parser.add_argument("--tokens", default=None, help="Comma-separated token IDs")
    parser.add_argument("--prefix", default="full_model")
    parser.add_argument("--skip-cpp", action="store_true")
    args = parser.parse_args()
    args.model_id = get_model_id(args.model)
    if args.model_bin is None:
        args.model_bin = default_model_bin(args.model_id)
    if args.tokens is not None:
        args.token_ids = [int(item) for item in args.tokens.split(",") if item]
    elif args.token is not None:
        args.token_ids = [args.token]
    else:
        args.token_ids = DEFAULT_TOKENS
    if not args.token_ids:
        raise ValueError("empty token list")
    return args


def default_cpp_binary():
    root = Path(__file__).resolve().parents[3]
    return root / "build" / "bin" / "verify_full"


def load_dump(path):
    with open(path) as f:
        return np.array([float(line) for line in f if line.strip()], dtype=np.float32)


def compare(name, actual, expected, atol, rtol):
    if actual.shape != expected.shape:
        print(f"FAIL  {name:<16} shape expected={expected.shape} got={actual.shape}")
        return False

    diff = np.abs(actual - expected)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    ok = bool(np.allclose(actual, expected, atol=atol, rtol=rtol))
    print(
        f"{'PASS' if ok else 'FAIL'}  {name:<16} "
        f"max_diff={max_diff:.6e} mean_diff={mean_diff:.6e}"
    )
    if not ok:
        idx = int(diff.argmax())
        print(
            f"      worst_idx={idx} cpp={actual[idx]:.9g} "
            f"python={expected[idx]:.9g}"
        )
    return ok


def run_cpp(args, cpp_bin):
    cmd = [
        str(cpp_bin),
        "--model",
        args.model_bin,
        "--tokens",
        ",".join(str(token_id) for token_id in args.token_ids),
        "--output-prefix",
        args.prefix,
    ]
    env = os.environ.copy()
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def python_outputs(model_id, token_ids):
    model = load_reference_model(model_id)

    captured = {}

    def capture_last_layer(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["final_hidden"] = hidden.detach().cpu().numpy().astype(np.float32)

    handle = get_text_model(model).layers[-1].register_forward_hook(capture_last_layer)
    with torch.no_grad():
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    handle.remove()

    final_hidden = captured["final_hidden"][0]
    final_norm = out.hidden_states[-1][0].detach().cpu().numpy().astype(np.float32)
    logits = out.logits[0].detach().cpu().numpy().astype(np.float32)
    return final_hidden, final_norm, logits


def compare_position(prefix, pos, py_hidden, py_norm, py_logits):
    cpp_hidden = load_dump(f"{prefix}_pos{pos}_hidden.dump")
    cpp_norm = load_dump(f"{prefix}_pos{pos}_norm.dump")
    cpp_logits = load_dump(f"{prefix}_pos{pos}_logits.dump")

    ok = True
    print(f"seq_pos={pos}")
    hidden_atol = HIDDEN_ATOL + HIDDEN_SCALE_RTOL * float(np.abs(py_hidden[pos]).max())
    ok &= compare("final_hidden", cpp_hidden, py_hidden[pos], hidden_atol, HIDDEN_RTOL)
    ok &= compare("final_norm", cpp_norm, py_norm[pos], NORM_ATOL, NORM_RTOL)
    ok &= compare("logits", cpp_logits, py_logits[pos], LOGITS_ATOL, LOGITS_RTOL)

    cpp_next = int(cpp_logits.argmax())
    py_next = int(py_logits[pos].argmax())
    print(f"argmax cpp={cpp_next} python={py_next}")
    return ok and cpp_next == py_next


def main():
    args = parse_args()
    cpp_bin = Path(args.bin) if args.bin is not None else default_cpp_binary()
    print(f"tokens={args.token_ids} final_seq_pos={len(args.token_ids) - 1}")
    if not args.skip_cpp:
        run_cpp(args, cpp_bin)

    py_hidden, py_norm, py_logits = python_outputs(args.model_id, args.token_ids)

    ok = True
    for pos in range(len(args.token_ids)):
        ok &= compare_position(args.prefix, pos, py_hidden, py_norm, py_logits)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
