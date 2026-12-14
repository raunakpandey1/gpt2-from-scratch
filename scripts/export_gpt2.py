#!/usr/bin/env python3
"""Export GPT-2 weights + tokenizer files into the format the C++/CUDA engines read.

Real model (needs internet once):
    pip install numpy safetensors huggingface_hub
    python scripts/export_gpt2.py --out models
    -> models/gpt2_124M.bin, models/vocab.json, models/merges.txt, models/vocab.hex, models/merges.hex

Test model made by scripts/make_test_model.py:
    python scripts/export_gpt2.py --npz models/test_weights.npz --out models --name test_model.bin

What it does (run once, then the C++ never needs Python again):
  1. load GPT-2's weight tables from Hugging Face (names like "h.0.attn.c_attn.weight")
  2. FLIP (transpose) every layer's weight table: Hugging Face stores them as [in][out],
     our engines want [out][in], so each output's numbers sit side by side in memory
  3. write a 256-byte header, then every table as float32 in a fixed order, each padded
     with zeros to a multiple of 16 floats (64 bytes). The order MUST match find_weight_tables()
     in common/model_file_format.hpp, or the C++ would read the wrong numbers.

Hugging Face name  ->  C++ name (common/model_file_format.hpp)
  wte                   token_embedding_table          ln_1 / ln_2      norm1 / norm2 (scale = weight, shift = bias)
  wpe                   position_embedding_table       attn.c_attn      qkv_weight / qkv_bias
  ln_f                  final_norm_scale / shift       attn.c_proj      attn_output_weight / bias
                                                       mlp.c_fc         mlp_expand_weight / bias
                                                       mlp.c_proj       mlp_shrink_weight / bias
"""
import argparse, json, os, shutil, struct
from convert_tokenizer import convert   # tokenizer files -> plain hex bytes for the C++
import numpy as np

MAGIC_NUMBER = 0x32545047   # the bytes 'G','P','T','2'
FORMAT_VERSION = 1
HEADER_BYTES = 256
PAD_TO_FLOATS = 16          # every table is padded to a multiple of 16 floats (64 bytes)


def load_hugging_face_weights(npz_path=None, repo="gpt2"):
    """Get the weights as {name: numpy array}, plus the number of heads and the two tokenizer files.
    Either from a local test file (--npz) or downloaded from Hugging Face."""
    if npz_path:
        weights = dict(np.load(npz_path))
        num_heads = int(weights.pop("n_head"))
        folder = os.path.dirname(os.path.abspath(npz_path))
        return weights, num_heads, os.path.join(folder, "vocab.json"), os.path.join(folder, "merges.txt")

    from huggingface_hub import hf_hub_download   # downloads a file once, then reuses a local copy
    from safetensors.numpy import load_file       # reads Hugging Face's weight file format
    weights = load_file(hf_hub_download(repo, "model.safetensors"))
    hf_config = json.load(open(hf_hub_download(repo, "config.json")))
    # Some names start with "transformer."; drop that prefix so every name looks like "h.0.ln_1.weight".
    cleaned = {}
    for name, table in weights.items():
        if name.startswith("transformer."):
            name = name[len("transformer."):]
        cleaned[name] = table.astype(np.float32)
    return cleaned, int(hf_config["n_head"]), hf_hub_download(repo, "vocab.json"), hf_hub_download(repo, "merges.txt")


def sizes_from(weights, num_heads):
    """Work out the model's sizes (the C++ ModelSizes) by looking at the shapes of its tables."""
    layer_numbers = {name.split(".")[1] for name in weights if name.startswith("h.")}   # "h.7.ln_1.weight" -> "7"
    vocab_size, embedding_size = weights["wte.weight"].shape
    context_length = weights["wpe.weight"].shape[0]
    return dict(num_layers=len(layer_numbers), num_heads=num_heads, embedding_size=embedding_size,
                context_length=context_length, vocab_size=vocab_size)


def tables_in_file_order(weights, num_layers):
    """Hand out (name, table) one by one in EXACTLY the order of find_weight_tables() in
    common/model_file_format.hpp. .T means transpose (flip rows and columns): [in][out] -> [out][in]."""
    yield "wte", weights["wte.weight"]
    yield "wpe", weights["wpe.weight"]
    for layer in range(num_layers):
        prefix = f"h.{layer}."
        yield prefix + "ln_1.w", weights[prefix + "ln_1.weight"]
        yield prefix + "ln_1.b", weights[prefix + "ln_1.bias"]
        yield prefix + "c_attn.w", weights[prefix + "attn.c_attn.weight"].T   # [C,3C] -> [3C,C]
        yield prefix + "c_attn.b", weights[prefix + "attn.c_attn.bias"]
        yield prefix + "c_proj.w", weights[prefix + "attn.c_proj.weight"].T   # [C,C]  -> [C,C]
        yield prefix + "c_proj.b", weights[prefix + "attn.c_proj.bias"]
        yield prefix + "ln_2.w", weights[prefix + "ln_2.weight"]
        yield prefix + "ln_2.b", weights[prefix + "ln_2.bias"]
        yield prefix + "c_fc.w", weights[prefix + "mlp.c_fc.weight"].T        # [C,4C] -> [4C,C]
        yield prefix + "c_fc.b", weights[prefix + "mlp.c_fc.bias"]
        yield prefix + "mlp_proj.w", weights[prefix + "mlp.c_proj.weight"].T  # [4C,C] -> [C,4C]
        yield prefix + "mlp_proj.b", weights[prefix + "mlp.c_proj.bias"]
    yield "ln_f.w", weights["ln_f.weight"]
    yield "ln_f.b", weights["ln_f.bias"]


def write_model(weights, sizes, path):
    """Write the header, then every table.
    struct.pack("<II5i", ...) = turn 7 numbers into raw bytes: "<" little-endian, "II" two unsigned
    4-byte ints (magic, version), "5i" five signed 4-byte ints (the sizes). Same layout the C++ reads."""
    with open(path, "wb") as f:
        header = struct.pack("<II5i", MAGIC_NUMBER, FORMAT_VERSION, sizes["num_layers"], sizes["num_heads"],
                             sizes["embedding_size"], sizes["context_length"], sizes["vocab_size"])
        f.write(header + b"\0" * (HEADER_BYTES - len(header)))      # pad the header with zeros to 256 bytes
        for name, table in tables_in_file_order(weights, sizes["num_layers"]):
            flat = np.ascontiguousarray(table, dtype="<f4").reshape(-1)   # little-endian float32, one long row
            f.write(flat.tobytes())
            padding = (-flat.size) % PAD_TO_FLOATS                       # how many zeros to reach a multiple of 16
            f.write(b"\0" * (4 * padding))
    print(f"wrote {path}: {os.path.getsize(path) / 1e6:.1f} MB, sizes {sizes}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", help="test weights from make_test_model.py instead of downloading GPT-2")
    parser.add_argument("--repo", default="gpt2", help="Hugging Face repo id (gpt2 = 124M)")
    parser.add_argument("--out", default="models")
    parser.add_argument("--name", default="gpt2_124M.bin")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    weights, num_heads, vocab_path, merges_path = load_hugging_face_weights(args.npz, args.repo)
    sizes = sizes_from(weights, num_heads)
    write_model(weights, sizes, os.path.join(args.out, args.name))

    # Put the tokenizer files next to the model, then convert them to the plain-hex files the C++ reads.
    for source, file_name in ((vocab_path, "vocab.json"), (merges_path, "merges.txt")):
        if os.path.abspath(source) != os.path.abspath(os.path.join(args.out, file_name)):
            shutil.copy(source, os.path.join(args.out, file_name))
    convert(os.path.join(args.out, "vocab.json"), os.path.join(args.out, "merges.txt"), args.out)   # writes vocab.hex, merges.hex
