# GPT-2 from scratch: a C++ inference engine (CPU) and CUDA kernels (GPU)

This project runs OpenAI's **GPT-2 small** (124 million numbers, "parameters") and makes it write text,
**without any machine-learning library**: no PyTorch, no TensorFlow, no ONNX. Every step is plain C++
(for the CPU) or CUDA C++ (for an NVIDIA GPU) that you can read line by line.

There are two parts. Learn them in this order:

| | Part 1: the inference engine (CPU) | Part 2: the CUDA kernels (GPU) |
|---|---|---|
| Program | `build/gpt2_cpu` | `build/gpt2_cuda` |
| Folders | `common/` + `cpu/` | `cuda/` (reuses `common/`) |
| Needs | any laptop | an NVIDIA GPU (or free Google Colab) |
| You learn | how a language model turns text into the next word, and how to make C++ fast | how to make the same math fast on thousands of GPU threads |

**Why the CPU part first?** Every idea in Part 2 is an idea from Part 1, done in parallel. The CPU code is
short, runs on any laptop, and you can step through it with a debugger. Once you understand
`cpu/gpt2_cpu.hpp`, the GPU file `cuda/gpt2_cuda.cuh` is the same steps, one kernel per step.

The other documents:
- **[BEGINNER_GUIDE.md](BEGINNER_GUIDE.md)**: start here if C++/CUDA codebases are new to you: a 2-day study plan, one prompt traced
  through the code with array sizes, every C++ and CUDA idea used (and where), and a glossary.
- **[HANDS_ON_CPU.md](HANDS_ON_CPU.md)** / **[HANDS_ON_GPU.md](HANDS_ON_GPU.md)**: every command to build, test, measure and profile,
  with what you should see and what to say about it (GPU guide includes Nsight Compute and Nsight Systems).
- **[RESUME_MAP.md](RESUME_MAP.md)**: every phrase of the resume bullets mapped to the code, with answers to the follow-up questions.
- **[JOURNEY.md](JOURNEY.md)**: how the project was built, step by step, the problems along the way, and why each decision was made.
- **[BEHAVIORAL.md](BEHAVIORAL.md)**: interview questions about this project, with answers you can say out loud and follow-up questions.

---

## 1. What "inference" means, in one paragraph

The model has already been trained: its 124 million numbers are fixed and stored in a file.
*Inference* means using those numbers to predict the next token (a word or a piece of a word).
We repeat this in a loop: turn the text into token ids, run them through 12 identical "blocks" of
multiply-and-add, get a score for each of the 50,257 possible next tokens, pick one, add it to the
text, and go again. The **KV cache** remembers the work for earlier tokens, so each new token only
costs one token's worth of work.

```
"The dog"  ->  tokenizer  ->  [464, 3290]  ->  embeddings  ->  12 blocks  ->  50,257 scores  ->  pick " is"  ->  repeat
```

---

## 2. Setup

### 2a. What you need
- **Linux, macOS, or Windows with WSL2** (on Windows, install WSL2 and use the Ubuntu terminal).
- A C++17 compiler: `g++` 9+ or `clang++` 10+.
- **CMake 3.18+**.
- Python 3.8+ (only for downloading and converting the weights, and for the tests).
- Optional: OpenMP for multi-core speed. Linux `g++` has it built in. macOS: `brew install libomp`.
  Without it, everything still works on one core.

Ubuntu / WSL2:
```bash
sudo apt update && sudo apt install -y build-essential cmake python3 python3-pip git
```
macOS:
```bash
xcode-select --install
brew install cmake libomp python
```

### 2b. Build and run the self-test (no downloads, about a minute)
```bash
unzip gpt2-from-scratch.zip && cd gpt2-from-scratch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build              # expect: 100% tests passed
```
No CMake? One line also works: `g++ -std=c++17 -O3 -march=native -fopenmp cpu/main.cpp -o gpt2_cpu`

### Mac with Apple Silicon (M1–M4)
Use Apple's own compiler, `/usr/bin/clang++` (Homebrew's `g++` doesn't work with the current macOS SDK).
Apple's compiler has no OpenMP built in, so add Homebrew's `libomp`.
```bash
brew install cmake libomp
cd ~/Downloads/gpt2-from-scratch            # wherever you unzipped it
LIBOMP=$(brew --prefix libomp)
cmake -S . -B build -DCMAKE_CXX_COMPILER=/usr/bin/clang++ \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I$LIBOMP/include" \
  -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_omp_LIBRARY=$LIBOMP/lib/libomp.dylib
cmake --build build -j
ctest --test-dir build                      # expect: 100% tests passed
```
No CMake? One command builds the CPU engine (drop the three OpenMP flags to build single-threaded):
```bash
/usr/bin/clang++ -std=c++17 -O3 -Wall -Wextra -Xpreprocessor -fopenmp -I"$LIBOMP/include" \
  -L"$LIBOMP/lib" -lomp cpu/main.cpp -o gpt2_cpu
```
Python steps on a Mac: write `python3 -m pip install ...` instead of `pip install ...`, and `python3` instead of `python`.

Check the `[load]` line when it runs: `8 threads` (or similar) means OpenMP worked; `1 threads` means it didn't.

**AVX2 on a Mac.** AVX2 is an Intel/AMD instruction set, and Apple chips are ARM, so on your Mac the `[load]`
line says `scalar`: `dot_product()` uses its plain loop. Same answers, slower prefill. Three ways to see the AVX2 code at work:
- **See the instructions:** `/usr/bin/clang++ -arch x86_64 -std=c++17 -O3 -mavx2 -mfma -S cpu/main.cpp -o main_x86.s && grep -c vfmadd main_x86.s`
  compiles for Intel and counts the 8-wide multiply-add instructions (`vfmadd231ps`) that `dot_product()` turns into.
- **Run it for real on Google Colab** (its CPUs are Intel/AMD with AVX2): build and run `./build/gpt2_cpu --bench` there; the `[load]` line says `AVX2+FMA`.
- **Run it under Rosetta (optional):** Apple says Rosetta on recent macOS translates AVX2. Build with
  `-arch x86_64 -mavx2 -mfma` and run it. If it stops with "illegal instruction", use Colab. Rosetta timings are emulated, so don't quote them.

The VS Code ▶ "Run Standalone C++ File" button works for small single files. For this project, use the terminal
from the project folder, because the program looks for `models/...` relative to where you run it.

### 2c. Try the tiny test model (included, no download)
```bash
M=(--model models/test/test_model.bin --vocab models/test/vocab.hex --merges models/test/merges.hex)
./build/gpt2_cpu "${M[@]}" --prompt "The quick brown fox" --steps 20 --bench
./build/gpt2_cpu "${M[@]}" --check
```
The tiny model has **random** weights, so its text is gibberish. That's expected: it exists so you
can test the whole pipeline in seconds.

### 2d. Get the real GPT-2 weights (once, about 500 MB)
```bash
pip install numpy safetensors huggingface_hub
python scripts/export_gpt2.py --out models
# -> models/gpt2_124M.bin, models/vocab.hex, models/merges.hex (+ the original vocab.json, merges.txt)
```
Now real text:
```bash
./build/gpt2_cpu --prompt "The meaning of life is" --steps 40                    # always the most likely word
./build/gpt2_cpu --prompt "Once upon a time" --steps 60 --temp 0.8 --top-k 40   # some randomness
./build/gpt2_cpu --bench                                                        # speed report
./build/gpt2_cpu --bench --no-kv-cache                                          # how slow it is without the cache
./build/gpt2_cpu -i --steps 40 --temp 0.8                                       # type prompts; empty line quits
```

### 2e. Prove it is correct
```bash
pip install tokenizers
# 1) our C++ model vs a separate NumPy model: the scores must match
./build/gpt2_cpu --ids 464,3616,286,1204,318 --dump-logits /tmp/cpu.bin
python scripts/reference_numpy.py --ids 464,3616,286,1204,318 --logits /tmp/cpu.bin      # expect PASS
# 2) our C++ tokenizer vs Hugging Face's tokenizer on 16 tricky strings
python scripts/test_tokenizer.py --bin build/tokenize --dir models/test                 # expect 16/16 passed
```

### 2f. The CUDA engine (Part 2)
You need an NVIDIA GPU and the CUDA Toolkit 11.8 or newer (`nvcc --version` should work).
CMake builds `gpt2_cuda` automatically when it finds `nvcc` (it prints `CUDA engine: ON`).
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/gpt2_cuda --info                                 # your GPU, and how "full" each kernel keeps it
./build/gpt2_cuda --test                                 # every GPU kernel vs the CPU version
./build/gpt2_cuda --test --model models/gpt2_124M.bin    # + the whole model: GPU vs CPU
./build/gpt2_cuda --prompt "The meaning of life is" --steps 40
./build/gpt2_cuda --bench                                # speed: my matmul vs cuBLAS, fast vs slow attention
```

**Profiling on your GPU (Nsight Compute, Nsight Systems).** [HANDS_ON_GPU.md](HANDS_ON_GPU.md) has the exact `ncu` and `nsys`
commands, which sections of each report to read, an occupancy comparison (32×32 vs 16×16 tiles), and an optional bank-conflict experiment.

**No NVIDIA GPU? Use Google Colab (free).** Runtime → Change runtime type → T4 GPU. Upload the zip
with the Files panel, then run these in a cell:
```
!unzip -q gpt2-from-scratch.zip
%cd gpt2-from-scratch
!cmake -S . -B build && cmake --build build -j
!pip install safetensors huggingface_hub && python scripts/export_gpt2.py --out models
!./build/gpt2_cuda --test --model models/gpt2_124M.bin && ./build/gpt2_cuda --bench
```
Write down the numbers `--bench` prints. They are YOUR numbers for interviews (see BEHAVIORAL.md).

### 2g. Debug builds
```bash
# AddressSanitizer + UBSan: catches out-of-bounds reads, use-after-free, undefined behavior
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON && cmake --build build-asan
./build-asan/gpt2_cpu --model models/test/test_model.bin --vocab models/test/vocab.hex --merges models/test/merges.hex --check
# gdb: step through the forward pass line by line
cmake -S . -B build-dbg -DCMAKE_BUILD_TYPE=Debug && cmake --build build-dbg
gdb --args ./build-dbg/gpt2_cpu --model models/test/test_model.bin --vocab models/test/vocab.hex --merges models/test/merges.hex --steps 2
#   (gdb) break gpt2::GPT2::forward     (gdb) run     (gdb) next     (gdb) print n
# GPU memory checker
compute-sanitizer ./build/gpt2_cuda --test
```

---

## 3. Where to start reading: a learning path

Every file starts with a plain-English box explaining **what problem it solves and why**, and every
function has a comment saying what it does and why it exists. Read in this order.

### Part 1: the inference engine (CPU). About 1 day.

| # | File | What you learn | Try this |
|---|---|---|---|
| 1 | `cpu/gpt2_cpu.hpp` | **The big picture.** The whole model in one `forward()` function: embeddings, 12 blocks, scores. Read it first even if some calls are unclear; each call is explained in the files below. | Find the three STEP comments. Say each step out loud in one sentence. |
| 2 | `cpu/main.cpp` | The loop around the model: prompt in, prefill, then one token at a time (decode). | Run with `--bench`, then with `--bench --no-kv-cache`. Explain the difference. |
| 3 | `common/cpu_math.hpp` | The math: `dot_product`, `linear`, `layer_norm`, `softmax`, `gelu`, `save_keys_and_values`, `attention`. Plus the speed tricks: SIMD, OpenMP, cache tiles. | In `attention()`, find the three numbered steps. Why does it divide by sqrt(64)? |
| 4 | `common/model_file_format.hpp` | How the 500 MB weights file is laid out (`ModelSizes`, `ModelWeights`), and how `find_weight_tables()` finds each table by "start + offset". | Work out where `position_embedding_table` starts in the real file (answer in JOURNEY.md). |
| 5 | `common/memory_mapped_file.hpp` | `MemoryMappedFile`: loading 500 MB "instantly" with `mmap`, cleaned up automatically (RAII). | Why can we close the file right after `mmap()`? |
| 6 | `common/memory_block.hpp` | `MemoryBlock` (an "arena"): getting all scratch memory once, so the hot loop never calls `new`. | Do the rounding by hand: `round_up_to_16_floats(100)` = ? |
| 7 | `common/tokenizer.hpp`, `common/utf8.hpp` | Text ↔ token ids: split into chunks, merge byte pairs (BPE), look up. `utf8.hpp` reads whole characters and says letter / digit / space. | Run `echo "I'm here" \| ./build/tokenize models/test/vocab.hex models/test/merges.hex` |
| 8 | `common/sampler.hpp` | Choosing the next token: greedy, temperature, top-k. | Same prompt with `--temp 0` twice, then `--temp 1.0` twice. What changes? |
| 9 | `scripts/export_gpt2.py`, `scripts/reference_numpy.py` | How the weights file is made, and the 40-line NumPy model we test against. | Compare `forward()` in the NumPy file with `forward()` in `gpt2_cpu.hpp`, step by step. |

### Part 2: the CUDA kernels (GPU). About 1 day.

| # | File | What you learn | Try this |
|---|---|---|---|
| 1 | `cuda/gpt2_cuda.cuh` | The same `forward()` as the CPU, one kernel launch per step. All data stays on the GPU. | Count the kernel launches per token (about 124). |
| 2 | `cuda/cuda_utils.cuh` | Error checking, GPU memory that frees itself, timing GPU work correctly. | Why can't a CPU clock time a kernel? |
| 3 | `cuda/kernels_basic.cuh` | Your first kernels: one thread per number. `blockIdx`, `threadIdx`, coalesced reads. | In `embedding_kernel`, which thread handles `c = 300`? |
| 4 | `cuda/reduce.cuh` | 32 threads adding up their numbers in 5 steps with warp shuffles. | Draw the butterfly for 8 lanes on paper. |
| 5 | `cuda/matmul.cuh` | Shared-memory tiles (prompt), one warp per row (single token), the `+1` padding trick. | Why is the tile `[TILE][TILE + 1]`? |
| 6 | `cuda/attention_naive.cuh` | Attention the simple way: 3 kernels, every score stored in memory. | How many MB of scores for 1024 tokens and 12 heads? (12 × 1024 × 1024 × 4 bytes ≈ 50 MB) |
| 7 | `cuda/attention.cuh` | FlashAttention-style: one kernel, online softmax, no score matrix. | Follow `running_max`, `running_sum`, `output_low` through two tiles with made-up numbers. |
| 8 | `cuda/main.cu` | Tests (every kernel vs the CPU) and benchmarks. | Run `--test`, then `--bench`, and write down your numbers. |

### If you only have one evening
Read `cpu/gpt2_cpu.hpp` → `cpu_math.hpp` (just `linear`, `softmax`, `attention`) → run `--bench` with and
without `--no-kv-cache` → read the first five answers in BEHAVIORAL.md.

---

## 4. Folder map
```
common/       shared C++ used by both engines
  model_file_format.hpp   the weights-file format (header + tables in a fixed order)
  memory_mapped_file.hpp  map the file into memory, no copy
  memory_block.hpp        one big scratch block, handed out piece by piece (an "arena")
  cpu_math.hpp            all the math on the CPU (SIMD + OpenMP)
  tokenizer.hpp           text <-> token ids (byte-level BPE)
  utf8.hpp                read text character by character; letter / digit / space tables
  sampler.hpp             pick the next token
  cli.hpp                 command-line options
cpu/          gpt2_cpu.hpp (the model), main.cpp (the program)
cuda/         cuda_utils, reduce, kernels_basic, matmul, attention, attention_naive, gpt2_cuda, main.cu
scripts/      export_gpt2.py, convert_tokenizer.py, reference_numpy.py, make_test_model.py, test_tokenizer.py
tests/        tokenize_main.cpp (small helper for the tokenizer test)
models/test/  tiny random model + tokenizer, for instant tests
```

## 5. Key numbers to remember

| Thing | Number | Where it comes from |
|---|---|---|
| Parameters | 124,439,808 | token table 38.6M + position table 0.8M + 12 blocks × 7.09M + final LayerNorm |
| Weights file | ~498 MB | 124.4M floats × 4 bytes |
| KV cache, full 1024 tokens | ~75.5 MB | 12 layers × 2 (K and V) × 1024 positions × 768 numbers × 4 bytes |
| Scratch memory / arena (buffers + KV cache) | ~110 MB | all buffers sized for 1024 tokens |
| GPU kernel launches per token | ~124 | 1 embedding + 12 × 10 + final LayerNorm + scores + argmax (confirmed with Nsight Systems) |

### Measured (real GPT-2 124M, greedy, 40 new tokens; all outputs identical across engines)

| | Apple M1 (8 cores, no AVX2) | Intel Xeon W-2145 (8 cores, AVX2) | NVIDIA RTX 2080 Ti |
|---|---|---|---|
| Decode with KV cache | ~43 tokens/s | 120 tokens/s | ~796 tokens/s |
| Decode without KV cache | 2.8 tokens/s | 22 tokens/s | 122 tokens/s |
| Memory speed decode uses (tokens/s × 498 MB) | 16–21 GB/s of ~60 measured: **compute-bound** | 59.7 GB/s of 68.1 measured: **memory-bound** | decode matmul at 497 GB/s of 616 peak |
| Scores vs NumPy reference (float64) | max diff 2.3e-4, same top token | max diff 4.7e-5, same top token | GPU vs CPU: max diff ~2e-4, same top token |

More GPU results (RTX 2080 Ti): every kernel test passes; compute-sanitizer memcheck and racecheck are clean; my one-token
`gemv_warp` is ~14× faster than cuBLAS for one token, cuBLAS is ~7× faster than my tiled matmul for long prompts; fused flash
attention is 7.4× faster than the 3-kernel version for a 1024-token prompt. Details and the stories behind them: JOURNEY.md, Stage 9.
CPU details: OpenMP dynamic scheduling +35% at 8 threads on the M1; cache blocking +51% for a 400-token prompt on the Xeon.

Your own laptop will give different speeds. Run `--bench` and use your numbers.
