"""Tokenize a prompt string and print space-separated token IDs to stdout.

Usage:
    python tokenize_prompt.py "Your prompt here"

The output (e.g. "1234 5678 910") can be passed directly to the gemma binary:
    ./gemma $(python tokenize_prompt.py "Your prompt here")
"""

import argparse
import sys
from transformers import AutoTokenizer
from download_model import DEFAULT_MODEL_KEY, get_model_dir, get_model_id

parser = argparse.ArgumentParser(description="Tokenize a prompt for Gemma")
parser.add_argument("prompt", type=str, help="The prompt to tokenize")
parser.add_argument(
    "--model",
    type=str,
    default=DEFAULT_MODEL_KEY,
    help="Model key (270m, 1b, etc.) or HuggingFace ID",
)
args = parser.parse_args()

model_id = get_model_id(args.model)
tokenizer = AutoTokenizer.from_pretrained(get_model_dir(model_id))

# add_special_tokens=False: we prepend BOS manually in C++
ids = tokenizer.encode(args.prompt, add_special_tokens=False)
print(" ".join(str(t) for t in ids))
