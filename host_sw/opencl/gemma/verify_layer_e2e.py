"""Compare one OpenCL Gemma layer against Hugging Face model inference.

The C++ helper dumps the hidden state entering and leaving one layer for a
single-token sequence. This script runs that helper, asks the Python model for
the corresponding hidden states, and reports max/mean differences.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from download_model import DEFAULT_MODEL_KEY, default_model_bin, get_model_id
from hf_reference import load_reference_model

# Tolerance slack proportional to the largest element of the reference tensor.
# Larger models carry much larger activations, which fp32 accumulation cannot
# reproduce to a fixed absolute tolerance.
SCALE_RTOL = 1e-5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default=None, help="Path to verify_layer_e2e")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_KEY,
        help="Model key (270m, 1b, 4b) or HuggingFace ID",
    )
    parser.add_argument("--model-bin", default=None)
    parser.add_argument("--token", type=int, default=100)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--prefix", default="single_layer")
    parser.add_argument("--atol", type=float, default=2e-4)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--skip-cpp", action="store_true")
    args = parser.parse_args()
    args.model_id = get_model_id(args.model)
    if args.model_bin is None:
        args.model_bin = default_model_bin(args.model_id)
    return args


def default_cpp_binary():
    root = Path(__file__).resolve().parents[3]
    return root / "build" / "bin" / "verify_layer_e2e"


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
        "--token",
        str(args.token),
        "--layer",
        str(args.layer),
        "--output-prefix",
        args.prefix,
    ]
    if args.debug:
        cmd.append("--debug")

    env = os.environ.copy()
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def python_hidden_states(model_id, token_id):
    model = load_reference_model(model_id)

    with torch.no_grad():
        input_ids = torch.tensor([[token_id]], dtype=torch.long)
        out = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    return [
        h[0, 0].detach().cpu().numpy().astype(np.float32) for h in out.hidden_states
    ]


def main():
    args = parse_args()
    cpp_bin = Path(args.bin) if args.bin is not None else default_cpp_binary()
    if not args.skip_cpp:
        run_cpp(args, cpp_bin)

    input_dump = load_dump(f"{args.prefix}_input.dump")
    output_dump = load_dump(f"{args.prefix}_output.dump")
    hidden_states = python_hidden_states(args.model_id, args.token)

    if args.layer + 1 >= len(hidden_states):
        raise ValueError(f"Layer index {args.layer} is out of range")

    def scaled_atol(expected):
        return args.atol + SCALE_RTOL * float(np.abs(expected).max())

    expected_input = hidden_states[args.layer]
    expected_output = hidden_states[args.layer + 1]
    ok_input = compare(
        "layer_input",
        input_dump,
        expected_input,
        scaled_atol(expected_input),
        args.rtol,
    )
    ok_output = compare(
        "layer_output",
        output_dump,
        expected_output,
        scaled_atol(expected_output),
        args.rtol,
    )
    return 0 if ok_input and ok_output else 1


if __name__ == "__main__":
    sys.exit(main())
