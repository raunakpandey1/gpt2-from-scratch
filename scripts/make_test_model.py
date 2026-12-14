#!/usr/bin/env python3
"""Build a SMALL random GPT-2 (same architecture, tiny sizes) plus a real byte-level BPE
tokenizer trained on a paragraph of text. Lets you test the whole pipeline in seconds
without downloading GPT-2, and gives scripts/test_tokenizer.py a ground truth (the
Hugging Face `tokenizers` library) to compare our C++ tokenizer against.

    pip install numpy tokenizers
    python scripts/make_test_model.py --out models          # tiny: 2 layers, 128 wide
    python scripts/make_test_model.py --out models --full   # GPT-2 124M SHAPES, random values (speed tests)
"""
import argparse, os
import numpy as np
from convert_tokenizer import convert

TEXT = """The quick brown fox jumps over the lazy dog. GPT-2 is a transformer language model.
It predicts the next token, one token at a time, using attention over everything before it.
Seismic imaging turns echoes into pictures of the rocks underground. We'll test numbers like
1234 and 3.14159, contractions like don't, can't, it's, and spacing:   three spaces, a tab\there.
Unicode: café, naïve, résumé — “quotes” and emoji 🙂. 中文 字符. नमस्ते दुनिया.
"""


def train_tokenizer(out, vocab_size):
    """Learn a small BPE vocabulary (600 tokens) from TEXT, using GPT-2's exact splitting rules."""
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)   # GPT-2's exact regex
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator([TEXT] * 20, trainer)
    tok.model.save(out)                       # writes vocab.json + merges.txt
    tok.save(os.path.join(out, "tokenizer.json"))
    convert(os.path.join(out, "vocab.json"), os.path.join(out, "merges.txt"), out)   # the C++ reads these
    return tok.get_vocab_size()


def random_weights(vocab, n_layer, n_head, n_embd, n_ctx, seed=0):
    """Random tables with GPT-2's names and shapes (in Hugging Face's [in][out] layout).
    The text it writes is nonsense, but the math path is identical, which is all a test needs."""
    rng = np.random.default_rng(seed)
    C = n_embd
    g = lambda *s, std=0.02: (rng.standard_normal(s) * std).astype(np.float32)
    sd = {"wte.weight": g(vocab, C), "wpe.weight": g(n_ctx, C, std=0.01), "n_head": np.array(n_head)}
    for l in range(n_layer):
        p = f"h.{l}."
        sd[p + "ln_1.weight"] = (1 + g(C, std=0.1)); sd[p + "ln_1.bias"] = g(C)
        sd[p + "attn.c_attn.weight"] = g(C, 3 * C, std=0.2); sd[p + "attn.c_attn.bias"] = g(3 * C)
        sd[p + "attn.c_proj.weight"] = g(C, C); sd[p + "attn.c_proj.bias"] = g(C)
        sd[p + "ln_2.weight"] = (1 + g(C, std=0.1)); sd[p + "ln_2.bias"] = g(C)
        sd[p + "mlp.c_fc.weight"] = g(C, 4 * C, std=0.1); sd[p + "mlp.c_fc.bias"] = g(4 * C)
        sd[p + "mlp.c_proj.weight"] = g(4 * C, C); sd[p + "mlp.c_proj.bias"] = g(C)
    sd["ln_f.weight"] = (1 + g(C, std=0.1)); sd["ln_f.bias"] = g(C)
    return sd


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models")
    ap.add_argument("--full", action="store_true", help="GPT-2 124M shapes (12x768, vocab 50257)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vocab = train_tokenizer(a.out, 600)
    if a.full:
        sd = random_weights(50257, 12, 12, 768, 1024)
        name = "random_124M.npz"
    else:
        sd = random_weights(vocab, 2, 2, 128, 64)    # head_dim 64, like real GPT-2
        name = "test_weights.npz"
    np.savez(os.path.join(a.out, name), **sd)
    print(f"tokenizer vocab={vocab}; weights -> {os.path.join(a.out, name)}")
