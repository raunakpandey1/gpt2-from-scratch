#!/usr/bin/env python3
"""Compare our C++ tokenizer with Hugging Face `tokenizers` on tricky strings.
    python scripts/test_tokenizer.py --bin build/tokenize --dir models
(`tokenize` is a tiny helper built by CMake that prints the ids for stdin.)"""
import argparse, json, os, subprocess, sys
from tokenizers import Tokenizer

CASES = [
    "Hello world", "The quick brown fox jumps over the lazy dog.", "don't can't it's we'll they've I'm you'd",
    "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\n\nend", "numbers 1234 3.14159 and 2,000",
    "café naïve résumé", "em—dash “quotes” …", "emoji 🙂 here", "中文 字符", "नमस्ते दुनिया",
    "MixedCASE and CAPS", "a<|endoftext|>b", "'quoted' \"double\"", "x = y + z; // code!",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--dir", default="models")
    a = ap.parse_args()
    hf = Tokenizer.from_file(os.path.join(a.dir, "tokenizer.json")) if os.path.exists(os.path.join(a.dir, "tokenizer.json")) else None
    if hf is None:
        from tokenizers import models, pre_tokenizers, decoders
        hf = Tokenizer(models.BPE.from_file(os.path.join(a.dir, "vocab.json"), os.path.join(a.dir, "merges.txt")))
        hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        hf.decoder = decoders.ByteLevel()
        hf.add_special_tokens(["<|endoftext|>"])
    fails = 0
    for s in CASES:
        want = hf.encode(s).ids
        out = subprocess.run([a.bin, os.path.join(a.dir, "vocab.hex"), os.path.join(a.dir, "merges.hex")],
                             input=s.encode(), capture_output=True)
        got_ids, got_text = out.stdout.decode().split("\n", 1)
        got = [int(t) for t in got_ids.split()]
        ok = got == want and got_text == s
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {s!r}" + ("" if ok else f"\n   want {want}\n   got  {got}\n   decoded {got_text!r}"))
    print(f"{len(CASES) - fails}/{len(CASES)} passed")
    sys.exit(1 if fails else 0)
