# Hands-on: build, run, test and measure the CPU engine yourself (Mac, Apple Silicon)

You type every command. Each step says **what it does**, **what you should see**, and **what to say** if an interviewer asks
"how did you do that?". Write your results in the table at the end; they go into BEHAVIORAL.md §7.

All commands run from the project folder:
```bash
cd ~/Desktop/hackathon2026/gpt2-from-scratch
```

---

## Step 1. Check your tools
```bash
xcode-select -p          # Apple's command-line tools (the clang++ compiler). Prints a path if installed.
clang++ --version        # the C++ compiler
python3 --version        # 3.8 or newer
brew --version           # Homebrew, the Mac package manager
```
If `xcode-select -p` fails, run `xcode-select --install` first.

## Step 2. Install CMake (and check libomp)
```bash
brew install cmake
cmake --version                 # needs 3.18 or newer
brew list --versions libomp     # already installed on this Mac; if not: brew install libomp
```
- **CMake** reads `CMakeLists.txt` (the build recipe) and writes the real compile commands for you.
- **libomp** is the OpenMP runtime. Apple's compiler has no OpenMP built in, so we point it at Homebrew's copy.
- **Say:** "CMake generates the build; OpenMP gives me multi-core loops. On macOS I link Homebrew's libomp because Apple clang doesn't ship it."

## Step 3. Configure and build
```bash
LIBOMP=$(brew --prefix libomp)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$LIBOMP/include" \
  -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=$LIBOMP/lib/libomp.dylib
cmake --build build -j
```
- `-S .` = the source is here; `-B build` = put everything generated in `build/`. `Release` = optimized (`-O3`).
- The OpenMP lines tell CMake where libomp lives. Look for `Found OpenMP` in the output, and `CUDA engine: OFF` (no NVIDIA GPU on a Mac: expected).
- `cmake --build build -j` compiles with all cores. You get `build/gpt2_cpu` and `build/tokenize`.
- **You should see** no warnings (the project compiles with `-Wall -Wextra`).

## Step 4. Run the automatic test
```bash
ctest --test-dir build
```
**You should see:** `100% tests passed, 0 tests failed out of 1`. That one test is `kv_cache_consistency`: it runs `--check` on the tiny model.
- **Say:** "Every build runs a KV-cache consistency test through ctest."

## Step 5. The tiny test model (no download)
```bash
M=(--model models/test/test_model.bin --vocab models/test/vocab.hex --merges models/test/merges.hex)
./build/gpt2_cpu "${M[@]}" --prompt "The quick brown fox" --steps 20 --bench
./build/gpt2_cpu "${M[@]}" --check
printf "I'm here" | ./build/tokenize models/test/vocab.hex models/test/merges.hex
```
`M=( … )` is a **list** of 6 words and `"${M[@]}"` pastes them in as 6 separate words. (Writing `M="…"` and `$M` works in
bash but NOT in zsh, the Mac's shell: zsh passes the whole string as one word and the engine says `unknown option`.)
**You should see:**
- The `[load]` line: `layers=2 heads=2 embd=128 … | scalar, 8 threads`. `scalar` = no AVX2 (Apple chip); `8 threads` = OpenMP works.
- Gibberish text. That's correct: the tiny model has **random** weights. It exists to test the plumbing in seconds.
- `[check] prefill vs token-by-token: max |diff| = 0, argmax 60 vs 60 -> PASS`
- `41 7 77 221 462` then `I'm here` (ids with the tiny 504-token vocabulary, then the text decoded back).

## Step 6. Python environment, then download and convert the real GPT-2
```bash
python3 -m venv .venv                 # a private Python just for this project (ignored by git)
source .venv/bin/activate             # use it in this terminal (your prompt shows "(.venv)")
python -m pip install numpy safetensors huggingface_hub tokenizers
python scripts/export_gpt2.py --out models
```
**You should see:** `wrote models/gpt2_124M.bin: 497.8 MB, sizes {'num_layers': 12, 'num_heads': 12, 'embedding_size': 768, 'context_length': 1024, 'vocab_size': 50257}`
and new files `models/vocab.hex`, `models/merges.hex`. (Next time you open a terminal, run `source .venv/bin/activate` again.)

What the exporter did (open `scripts/export_gpt2.py` while it runs):
1. downloaded `model.safetensors` from Hugging Face (`load_hugging_face_weights()`),
2. **transposed** the 4 layer matrices from `[in][out]` to `[out][in]` (`tables_in_file_order()`, the `.T`),
3. wrote a 256-byte header + every table in the order `find_weight_tables()` expects, padded to 64 bytes (`write_model()`),
4. converted the tokenizer to plain hex bytes (`convert_tokenizer.py`).
- **Say:** "A one-time Python step converts Hugging Face's safetensors into my own binary format; the C++ just mmaps it."

## Step 7. Real text
```bash
./build/gpt2_cpu --prompt "The meaning of life is" --steps 40                  # greedy: always the top token
./build/gpt2_cpu --prompt "Once upon a time" --steps 60 --temp 0.8 --top-k 40 # some randomness
./build/gpt2_cpu --prompt "Once upon a time" --steps 60 --temp 0.8 --seed 7   # different seed, different story
./build/gpt2_cpu -i --steps 40 --temp 0.8                                     # type prompts; empty line quits
```
**You should see** real English continuing your prompt. Greedy (`--temp 0`, the default) gives the same text every run; with
`--temp 0.8` the same seed repeats, a new seed changes it.
- **Say:** "Greedy is deterministic, which is what I test with. Temperature and top-k are in `sampler.hpp`."

## Step 8. Prove it's correct: C++ vs NumPy
```bash
./build/gpt2_cpu --ids 464,3616,286,1204,318 --dump-logits /tmp/cpu.bin
python scripts/reference_numpy.py --ids 464,3616,286,1204,318 --logits /tmp/cpu.bin
```
- The ids are "The meaning of life is". The C++ writes all 50,257 scores as raw floats; the NumPy model (float64, Hugging Face's
  own un-flipped layout) computes them independently.
- **You should see:** `engine argmax = … , max |diff| = …e-05 -> PASS` (a difference around 1e-4 or smaller; same top token).
- **Say:** "My C++ matches an independent float64 NumPy implementation to about 1e-4 on all 50,257 scores, with the same top token."

## Step 9. Prove the tokenizer matches Hugging Face
```bash
python scripts/test_tokenizer.py --bin build/tokenize --dir models
```
**You should see:** 16 `PASS` lines (emoji, Hindi, Chinese, tabs, double spaces, contractions, `<|endoftext|>`, code) and `16/16 passed`.

## Step 10. Measure speed, and find out what limits it
```bash
./build/gpt2_cpu --bench                 # run it TWICE: the first run also loads the file's pages from disk
./build/gpt2_cpu --bench
./build/gpt2_cpu --bench --no-kv-cache   # the same, recomputing the whole text for every token
```
For reference, the same code on this M1 with GPT-2-sized weights gave about **40 tokens/s with the cache** (about 30 on a cold first run)
and about **2.2 tokens/s without**. Yours will be close; quote your own.

**The thread-scaling experiment** (this is "profiling" you can explain in one breath):
```bash
for t in 1 2 4 8; do echo "threads=$t"; OMP_NUM_THREADS=$t ./build/gpt2_cpu --bench 2>&1 | grep "decode :"; done
```
`OMP_NUM_THREADS` tells OpenMP how many cores to use. On this M1 one thread gave about 10 tokens/s and 8 threads about 40.

**The arithmetic. Do it by hand:**
- bytes read per token ≈ 498 MB (every weight once); implied bandwidth = tokens/s × 0.498 GB.
  At 40 tokens/s that's about **20 GB/s**.
- An M1's memory can deliver about **68 GB/s**. 20 is far below 68, and adding threads still helps a lot.
  So **on this Mac, decode is limited by math, not memory**: without AVX2 the plain `dot_product()` loop can't keep up with memory.
- On an Intel/AMD CPU with AVX2 (8 multiply-adds per instruction) the math gets fast enough that memory becomes the wall:
  tokens/s × 498 MB lands at the machine's bandwidth, and more threads stop helping. That's the "memory-bandwidth bound at batch size 1"
  in the resume. Measure it in HANDS_ON_GPU.md step 11 on your GPU machine's CPU.
- **Say:** "I computed implied bandwidth from tokens per second and compared it to the hardware limit. On my M1 without SIMD it was
  compute-limited at ~20 of 68 GB/s; on x86 with AVX2 it hit the memory ceiling, so the next win is fewer bytes: 16-bit or 8-bit weights."

## Step 11. Step through `forward()` in a debugger (lldb, Apple's debugger)
```bash
cmake -S . -B build-dbg -DCMAKE_BUILD_TYPE=Debug && cmake --build build-dbg -j
lldb -- ./build-dbg/gpt2_cpu --model models/test/test_model.bin --vocab models/test/vocab.hex --merges models/test/merges.hex --steps 2
```
Inside lldb:
```
(lldb) breakpoint set --name gpt2::GPT2::forward
(lldb) run
(lldb) next                       # one line at a time; "step" goes INTO a function (try it on embed_new_tokens)
(lldb) print count
(lldb) print tokens_in_cache_
(lldb) continue                   # runs to the next forward(): now count is 1 (decode)
(lldb) quit
```
This build has no OpenMP flags, so it's single-threaded: easier to follow.

## Step 12. Memory-safety check (AddressSanitizer + UBSan)
```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON && cmake --build build-asan -j
./build-asan/gpt2_cpu --model models/test/test_model.bin --vocab models/test/vocab.hex --merges models/test/merges.hex --check
./build-asan/gpt2_cpu --prompt "Hello" --steps 10
```
**You should see** the normal output and **no** `ERROR: AddressSanitizer` report. ASan checks every memory access for out-of-bounds
reads and use-after-free; UBSan checks for undefined behaviour.

## Step 13. See the AVX2 code the compiler makes (even on a Mac)
```bash
/usr/bin/clang++ -arch x86_64 -std=c++17 -O3 -mavx2 -mfma -S cpu/main.cpp -o /tmp/main_x86.s && grep -c vfmadd /tmp/main_x86.s
```
This compiles for Intel (without running) and counts `vfmadd…ps` instructions: the 8-wide fused multiply-adds from `dot_product()`.

## Step 14. Count the lines (for "roughly N lines of C++")
```bash
cat common/*.hpp cpu/*.hpp cpu/*.cpp | grep -v '^\s*$' | grep -v '^\s*//' | wc -l    # C++ engine, code lines
cat cuda/* | grep -v '^\s*$' | grep -v '^\s*//' | wc -l                                # CUDA, code lines
cat cuda/* | grep -v '^\s*$' | wc -l                                                   # CUDA, including comments
```

---

## Your numbers (copy into BEHAVIORAL.md §7)

| Measurement | Command | Mac M1 (8 cores, scalar) |
|---|---|---|
| `[load]` time (mmap) | any run | ____ ms |
| Prefill speed | `--bench` | ____ tok/s |
| Decode, KV cache (warm run) | `--bench` | ____ tok/s |
| Decode, no KV cache | `--bench --no-kv-cache` | ____ tok/s |
| KV cache speed-up | divide the two | ____ × |
| Decode with 1 / 2 / 4 / 8 threads | Step 10 loop | ____ / ____ / ____ / ____ tok/s |
| Implied bandwidth | tok/s × 0.498 | ____ GB/s (of ~68 GB/s) |
| NumPy check | Step 8 | PASS, max diff ____ |
| Tokenizer | Step 9 | ____ / 16 |
| ASan | Step 12 | clean? ____ |
