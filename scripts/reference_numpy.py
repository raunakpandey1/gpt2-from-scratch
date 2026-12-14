#!/usr/bin/env python3
"""A second, completely separate GPT-2, written in NumPy in about 40 lines, using Hugging Face's
own weight layout (no flipping) and float64 (extra precise). It is slow but easy to trust.
We use it to PROVE the C++/CUDA engines are right: same input, the scores must match.

    ./build/gpt2_cpu --ids 464,3616,286,1204,318 --dump-logits /tmp/cpu.bin
    python scripts/reference_numpy.py --ids 464,3616,286,1204,318 --logits /tmp/cpu.bin

Prints the max absolute difference and whether the predicted next token matches.

Each line below is labelled with the C++ function that does the same job, so you can read the two
side by side. In NumPy, `a @ b` is a matrix multiply, and one line works on all tokens at once.
"""
import argparse
import numpy as np
from export_gpt2 import load_hugging_face_weights, sizes_from


# The same pieces as common/cpu_math.hpp, written the short NumPy way.
def layer_norm(x, scale, shift, epsilon=1e-5):                  # cpu_math.hpp: layer_norm()
    mean = x.mean(-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(variance + epsilon) * scale + shift


def gelu(x):                                                    # cpu_math.hpp: gelu() (the tanh version)
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def forward(weights, sizes, ids):
    """The whole model for a list of token ids. Returns the scores for the token after the last one."""
    W = {name: table.astype(np.float64) for name, table in weights.items()}   # float64: extra precise
    num_tokens, C, num_heads = len(ids), sizes["embedding_size"], sizes["num_heads"]
    head_size = C // num_heads

    # STEP 1: embed_new_tokens(): token row + position row
    x = W["wte.weight"][ids] + W["wpe.weight"][np.arange(num_tokens)]
    future = np.triu(np.ones((num_tokens, num_tokens), dtype=bool), k=1)   # True above the diagonal = the future

    # STEP 2: the blocks
    for layer in range(sizes["num_layers"]):
        prefix = f"h.{layer}."
        # attention_part()
        h = layer_norm(x, W[prefix + "ln_1.weight"], W[prefix + "ln_1.bias"])
        qkv = h @ W[prefix + "attn.c_attn.weight"] + W[prefix + "attn.c_attn.bias"]      # linear() -> query|key|value
        q, k, v = np.split(qkv, 3, axis=-1)
        q, k, v = (t.reshape(num_tokens, num_heads, head_size).transpose(1, 0, 2) for t in (q, k, v))   # (heads, tokens, 64)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(head_size)                          # attention() step 1
        scores[:, future] = -np.inf                                                     # causal mask
        scores = np.exp(scores - scores.max(-1, keepdims=True))                         # attention() step 2: softmax
        scores /= scores.sum(-1, keepdims=True)
        blended = (scores @ v).transpose(1, 0, 2).reshape(num_tokens, C)               # attention() step 3
        x = x + blended @ W[prefix + "attn.c_proj.weight"] + W[prefix + "attn.c_proj.bias"]   # linear() + add_to()
        # mlp_part()
        h = layer_norm(x, W[prefix + "ln_2.weight"], W[prefix + "ln_2.bias"])
        hidden = gelu(h @ W[prefix + "mlp.c_fc.weight"] + W[prefix + "mlp.c_fc.bias"])   # expand + GELU
        x = x + hidden @ W[prefix + "mlp.c_proj.weight"] + W[prefix + "mlp.c_proj.bias"] # shrink + add_to()

    # STEP 3: score_last_token(): final LayerNorm on the last token, then weight tying
    last = layer_norm(x[-1], W["ln_f.weight"], W["ln_f.bias"])
    return last @ W["wte.weight"].T


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz")
    parser.add_argument("--repo", default="gpt2")
    parser.add_argument("--ids", required=True)
    parser.add_argument("--logits", help="float32 scores written by --dump-logits")
    args = parser.parse_args()
    weights, num_heads, _, _ = load_hugging_face_weights(args.npz, args.repo)
    sizes = sizes_from(weights, num_heads)
    ids = [int(t) for t in args.ids.split(",")]
    reference = forward(weights, sizes, ids)
    print(f"reference argmax = {int(reference.argmax())}, top logit = {reference.max():.4f}")
    if args.logits:
        engine = np.fromfile(args.logits, dtype=np.float32).astype(np.float64)
        diff = np.abs(engine - reference).max()
        ok = diff < 2e-3 * max(1.0, np.abs(reference).max()) and int(engine.argmax()) == int(reference.argmax())
        print(f"engine argmax    = {int(engine.argmax())}, max |diff| = {diff:.3g} -> {'PASS' if ok else 'FAIL'}")
        raise SystemExit(0 if ok else 1)
