"""Shared helpers for loading the Hugging Face reference model.

Text-only Gemma3 checkpoints (270M, 1B) expose the decoder directly under
`model.model`, while multimodal ones (4B and up) nest it in
`model.model.language_model` and keep the decoder dimensions in
`config.text_config`.
"""

import torch
from transformers import AutoModelForCausalLM

from download_model import get_model_dir


def load_reference_model(model_id):
    model_dir = get_model_dir(model_id=model_id)
    print(f"Loading Python model from {model_dir} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        local_files_only=True,
    )
    model.eval()
    return model


def get_text_config(model):
    return getattr(model.config, "text_config", model.config)


def get_text_model(model):
    return getattr(model.model, "language_model", model.model)
