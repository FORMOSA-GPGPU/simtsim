# gemma opencl inference

Supported `--model` keys: `270m` (default), `1b`, `4b`.

Export model
```bash
python host_sw/opencl/gemma/export_model.py
```

Export voacb
```bash
python host_sw/opencl/gemma/export_vocab.py
```

Verification
```bash
python host_sw/opencl/gemma/verify_layer_breakdown.py
python host_sw/opencl/gemma/verify_layer_e2e.py
python host_sw/opencl/gemma/verify_full.py
```

The verification scripts take the same `--model` key and compare against the
matching HuggingFace reference, e.g. `verify_full.py --model 4b`.

Run Gemma3
```bash
# 270M (default)
./build/bin/gemma $(python host_sw/opencl/gemma/tokenize_prompt.py "TEXT")

# 1B
python host_sw/opencl/gemma/export_model.py --model 1b
./build/bin/gemma -m gemma-3-1b-pt.bin $(python host_sw/opencl/gemma/tokenize_prompt.py --model 1b "TEXT")

# 4B
python host_sw/opencl/gemma/export_model.py --model 4b
python host_sw/opencl/gemma/export_vocab.py --model 4b
SIMTSIM_MEM_SIZE=0x400000000 \
  ./build/bin/gemma -m gemma-3-4b-pt.bin $(python host_sw/opencl/gemma/tokenize_prompt.py --model 4b "TEXT")
```

## Model binary format

A fixed 32-byte header followed by fp32 weights in the order
`model_loader.cc` reads them:

| offset | type    | field |
| ------ | ------- | ----- |
| 0      | int32   | vocab_size |
| 4      | int32   | dim |
| 8      | int32   | hidden_dim |
| 12     | int32   | n_layers |
| 16     | int32   | n_heads |
| 20     | int32   | n_kv_heads |
| 24     | int32   | head_dim |
| 28     | float32 | rope_scale |

`rope_scale` is the linear RoPE scaling factor applied to the global-attention
layers (8.0 for 4B, 1.0 for 270M and 1B). Files exported before this field
existed hold 0 there and are read as 1.0.
