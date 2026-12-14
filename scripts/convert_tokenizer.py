"""convert_tokenizer.py: turn GPT-2's tokenizer files into two plain hex files the C++ can read easily.

WHY
  GPT-2's vocab.json stores each token as text, but with a trick: bytes that aren't nice
  printable characters (like the space) are swapped for stand-in characters (space -> 'G with a dot', U+0120).
  Reading that in C++ would need a JSON reader AND the stand-in table. Doing it here, once,
  means the C++ only ever sees plain bytes.

OUTPUT
  vocab.hex  : line i = the bytes of token i, written as hex     (" dog" -> 20646f67)
  merges.hex : one merge per line, "hexA hexB", best merge first   (" " + "t" -> 20 74)

usage: python scripts/convert_tokenizer.py models/vocab.json models/merges.txt models/
"""
import json
import os
import sys


def bytes_to_unicode():
    """GPT-2's own table: byte value -> the stand-in character used in vocab.json."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:          # every other byte gets a character from 256 upward
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def convert(vocab_json, merges_txt, out_dir):
    back = {ch: b for b, ch in bytes_to_unicode().items()}           # stand-in char -> byte

    def to_bytes(tok):
        if tok == "<|endoftext|>":
            return tok.encode("utf-8")                              # the special token stays as text
        return bytes(back[ch] for ch in tok)

    vocab = json.load(open(vocab_json, encoding="utf-8"))           # {"token": id}
    by_id = [None] * len(vocab)
    for tok, i in vocab.items():
        by_id[i] = to_bytes(tok)
    with open(os.path.join(out_dir, "vocab.hex"), "w") as f:
        for b in by_id:
            f.write(b.hex() + "\n")

    with open(merges_txt, encoding="utf-8") as fin, open(os.path.join(out_dir, "merges.hex"), "w") as f:
        for line in fin:
            line = line.rstrip("\r\n")
            if not line or line.startswith("#version"):
                continue
            a, b = line.split(" ")
            f.write(to_bytes(a).hex() + " " + to_bytes(b).hex() + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    convert(*sys.argv[1:])
    print("wrote vocab.hex and merges.hex to", sys.argv[3])
