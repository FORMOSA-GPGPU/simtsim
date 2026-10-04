"""Export Gemma tokenizer vocabulary to a flat text file.

One UTF-8 hex-encoded token piece per line, in token-ID order. Hex encoding
keeps tokens containing newlines from shifting later token IDs.
"""

import argparse

from transformers import AutoTokenizer
from download_model import DEFAULT_MODEL_KEY, get_model_dir, get_model_id

parser = argparse.ArgumentParser(description="Export Gemma tokenizer vocabulary")
parser.add_argument(
    "--model",
    type=str,
    default=DEFAULT_MODEL_KEY,
    help="Model key (270m, 1b, etc.) or HuggingFace ID",
)
args = parser.parse_args()

model_id = get_model_id(args.model)
tokenizer = AutoTokenizer.from_pretrained(get_model_dir(model_id))
# len() instead of vocab_size so added tokens above the base vocab are covered
pieces = tokenizer.convert_ids_to_tokens(range(len(tokenizer)))

output_path = "vocab.dump"

with open(output_path, "w", encoding="ascii") as f:
    for piece in pieces:
        f.write(piece.encode("utf-8").hex() + "\n")

print(f"Exported {len(pieces)} tokens to {output_path}")
