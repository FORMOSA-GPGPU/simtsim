import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_MAP = {
    "270m": "google/gemma-3-270m",
    "1b": "google/gemma-3-1b-pt",
    "4b": "google/gemma-3-4b-pt",
}

DEFAULT_MODEL_KEY = "270m"
MODEL_ID = MODEL_MAP[DEFAULT_MODEL_KEY]
MODEL_ROOT = Path(__file__).resolve().parent / ".model"
MODEL_NAME = MODEL_ID.split("/")[-1]
MODEL_DIR = MODEL_ROOT / MODEL_NAME


def get_model_id(model_key):
    return MODEL_MAP.get(model_key, model_key)


def default_model_bin(model_id):
    return f"{model_id.split('/')[-1]}.bin"


def get_model_dir(model_id, model_root=MODEL_ROOT):
    return Path(model_root) / model_id.split("/")[-1]


def is_model_downloaded(model_dir):
    model_dir = Path(model_dir)
    return (
        model_dir.is_dir()
        and any(model_dir.glob("*.safetensors"))
        and any(model_dir.glob("*.json"))
    )


def download_model(model_id, model_dir=None):
    model_dir = Path(model_dir) if model_dir is not None else get_model_dir(model_id)
    if is_model_downloaded(model_dir):
        print(f"Model already exists in {model_dir}. Skipping download.")
        return model_dir

    print(f"Downloading {model_id} to {model_dir}...")
    snapshot_download(
        repo_id=model_id,
        local_dir=model_dir,
        allow_patterns=[
            "*.safetensors",
            "*.json",
            "tokenizer*",
            "*.model",
        ],
        ignore_patterns=[
            "*.bin",
            "*.h5",
            "*.msgpack",
            "*.onnx",
            "*.pt",
        ],
    )
    print(f"Download complete: {model_dir}")
    return model_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Gemma model")
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_KEY,
        help=f"Model key ({', '.join(MODEL_MAP.keys())}) or HuggingFace ID",
    )
    args = parser.parse_args()

    model_id = get_model_id(args.model)
    download_model(model_id)
