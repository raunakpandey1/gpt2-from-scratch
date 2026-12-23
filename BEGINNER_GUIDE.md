# Beginner's guide to this codebase

For someone who knows basic C++ and the STL (`vector`, `string`, `unordered_map`) but hasn't worked in a bigger C++ or CUDA
codebase. Read it once top to bottom, then keep it open while you read the code.

1. [The 2-day study plan](#1-the-2-day-study-plan)
2. [Follow one prompt through the code](#2-follow-one-prompt-through-the-code) (the most useful section)
3. [The C++ you need, and where it's used](#3-the-c-you-need-and-where-its-used)
4. [The CUDA you need, and where it's used](#4-the-cuda-you-need-and-where-its-used)
5. [Glossary](#5-glossary)

---

## 1. The 2-day study plan

**Day 1: the CPU engine (Bullet 1)**
| When | Do | Goal |
|---|---|---|
| Morning | [HANDS_ON_CPU.md](HANDS_ON_CPU.md) steps 1–7 (install, build, test model, real weights, real text) | It runs on YOUR laptop, by YOUR hands |
| Late morning | Section 2 below, with `cpu/gpt2_cpu.hpp` open | You can trace a prompt through `forward()` |
| Afternoon | `common/cpu_math.hpp`, then `model_file_format.hpp`, `memory_mapped_file.hpp`, `memory_block.hpp` | Every resume keyword of Bullet 1 has a place |
| Late afternoon | HANDS_ON_CPU.md steps 8–12 (NumPy check, tokenizer test, bench + bandwidth arithmetic, debugger, ASan) | Your own numbers |
| Evening | Explain `forward()`, `linear()` and the KV cache out loud, without notes | Say it without reading |

**Day 2: the GPU engine (Bullet 2)**
| When | Do | Goal |
|---|---|---|
| Morning | Section 4 below; then `cuda/gpt2_cuda.cuh` (same steps as the CPU), `kernels_basic.cuh`, `reduce.cuh` | Threads, blocks, warps, shuffles |
| Late morning | `cuda/matmul.cuh` (tiling, `+1` padding, gemv) | Draw a 32×32 tile on paper |
| Afternoon | `cuda/attention_naive.cuh` then `cuda/attention.cuh`; follow `running_max` and `running_sum` through two tiles by hand | Online softmax clicks |
| Late afternoon | [HANDS_ON_GPU.md](HANDS_ON_GPU.md) on your GPU machine: `--test`, `--bench`, `--info`, Nsight Compute | Your GPU numbers, real Nsight screens |
| Evening | Explain tiling, the one-warp-per-row kernel and online softmax out loud, without notes | Ready for follow-up questions |

---

## 2. Follow one prompt through the code

Prompt: `"The meaning of life is"`, greedy, real GPT-2 (C = 768 numbers per token, 12 layers, 12 heads, vocab 50,257).

**Startup**, `cpu/main.cpp` `main()`:
1. `parse_args()` (`common/cli.hpp`) turns the command line into an `Options` struct.
2. `GPT2 model(options.model)` runs the constructor in `cpu/gpt2_cpu.hpp`:
   - `MemoryMappedFile` maps `models/gpt2_124M.bin` (498 MB) into memory, with no copy.
   - `read_and_check_header()` reads the first 28 bytes → `ModelSizes {12, 12, 768, 1024, 50257}` and checks them.
   - `MemoryBlock` allocates ~110 MB once (`memory_needed_in_floats()` adds up every buffer).
   - `find_weight_tables()` walks the file: each `const float*` in `ModelWeights` now points at its table.
   - `take_floats()` cuts every working buffer out of the MemoryBlock (sizes below are for 1024 tokens; we use the first rows).
3. `tokenizer.load()` reads `vocab.hex` and `merges.hex`; `encode()` gives **[464, 3616, 286, 1204, 318]** (5 tokens).

**Prefill**, `generate_text()` → `model.forward(ids, 5)`:

| Step (function) | What happens | Buffer : shape used |
|---|---|---|
| `check_new_tokens` | 0 + 5 ≤ 1024, every id < 50,257 | |
| `embed_new_tokens` | row 464 of the token table + row 0 of the position table, … row 318 + row 4 | `token_vectors_` : 5 × 768 |
| for each of 12 layers → `attention_part` | | |
| … `layer_norm` | normalize each of the 5 rows | `normalized_` : 5 × 768 |
| … `linear` (qkv) | 5 × 768 times 2304 weight rows | `query_key_value_` : 5 × 2304 (query \| key \| value) |
| … `save_keys_and_values` | keys/values of positions 0–4 into this layer's cache | `key_cache_`, `value_cache_` : rows 0–4 |
| … `attention` | per token and head: scores vs positions 0..itself, softmax, blend | `attention_output_` : 5 × 768 |
| … `linear` (attn output) + `add_to` | mix heads, add to the token vectors | `layer_output_` : 5 × 768 |
| → `mlp_part` | `layer_norm` → expand + GELU → shrink → `add_to` | `mlp_hidden_` : 5 × 3072 |
| `score_last_token` | LayerNorm on row 4 only; dot with all 50,257 token rows | `next_token_scores_` : 50,257 |
| | `tokens_in_cache_` becomes 5 | |

Then `sampler.pick_next_token()` (`common/sampler.hpp`) takes the highest score (greedy), and `tokenizer.decode()` prints it.

**Decode** (every following token), `model.forward(&next_token, 1)`: the same table with **1** row instead of 5.
`first_position` is 5, so the new token's key/value go to cache row 5, and `attention()` reads cache rows 0–5. Nothing
about the old 5 tokens is recomputed: that's the KV cache. Then `tokens_in_cache_` becomes 6, and so on.

**The GPU version** (`cuda/gpt2_cuda.cuh`) is the same table: each row becomes one kernel launch, the buffers are `DeviceBuffer`s
in GPU memory, and greedy picking happens on the GPU (`argmax()`), so only 4 bytes come back per token.

**Try it yourself in a debugger** (HANDS_ON_CPU.md step 11): break on `gpt2::GPT2::forward`, step into each function, `print num_new`.

---

## 3. The C++ you need, and where it's used

### Pointers and pointer arithmetic (the most important one)
All the model's numbers are plain `float` arrays. A 2-D table is stored as one long 1-D array, row after row, so
**row `i` of a table with `C` columns starts at `table + i * C`**. That one line appears everywhere:
```cpp
const float* meaning = weights_.token_embedding_table + token_id * C;   // gpt2_cpu.hpp, embed_new_tokens()
float* token_vector  = token_vectors_ + i * C;
```
- `float*` = "address of a float I may change". `const float*` = "address of a float I may only read" (all weights are `const float*`).
- `pointer + n` moves n **floats** forward (not n bytes).

### Header-only files, `#pragma once`, `inline`, `namespace`
- Every file in `common/` and `cuda/` is a header (`.hpp` / `.cuh`) included by the two `main` files. So there are only 2 programs to compile.
- `#pragma once` (first line of every header) means "include this file only once, even if several files include it".
- `inline` on functions in headers (`inline float gelu(...)`) means "this may appear in several places; that's fine".
- `namespace gpt2 { ... }` puts our names in a family, so `gpt2::Tokenizer` can't clash with someone else's `Tokenizer`.

### Classes: constructor, destructor, RAII
- **RAII** = "the constructor grabs the resource, the destructor gives it back". The destructor runs automatically at the end of the
  object's life, so clean-up can't be forgotten, even if an exception is thrown.
  Used by: `MemoryMappedFile` (mmap / munmap), `MemoryBlock` (aligned_alloc / free), `DeviceBuffer` (cudaMalloc / cudaFree), `GpuTimer`.
- **Constructor initializer list:** `GPT2(...) : weights_file_(path), sizes_(...), memory_(...) { ... }` builds members **in the order they're
  declared in the class**, not the order you write them. That's why `weights_file_` is declared before `sizes_` (gpt2_cpu.hpp comments this).
- **`= delete`** on the copy constructor (`MemoryMappedFile(const MemoryMappedFile&) = delete;`) forbids copies, because two copies would
  both free the same memory ("double free").
- **`explicit`** on one-argument constructors stops C++ from silently converting, e.g. a number into a `MemoryBlock`.
- **`const` member functions** (`int tokens_in_cache() const`) promise not to change the object.
- **`static` member functions** (`MemoryBlock::round_up_to_16_floats`, `GPT2::memory_needed_in_floats`) belong to the class, not to one
  object, so they can be called before the object exists (the constructor needs that).
- **Trailing underscore** (`tokens_in_cache_`) is just a naming habit: "this is a member variable".
- **`mutable`** (tokenizer's `chunk_cache_`) lets a `const` function still update a cache.

### References and `const T&`
- `const std::string& path` = "read the caller's string directly, don't copy it". Used for almost every string/vector parameter.
- `int& i` in `value_after()` (`cli.hpp`) = "change the caller's own `i`".

### Types and casts
- `size_t` = an unsigned whole number big enough for any memory size (64-bit). Used for sizes and offsets so 500 MB offsets can't overflow an `int`.
- `static_cast<size_t>(x)` = a normal, checked conversion. `reinterpret_cast<const float*>(bytes)` = "read these bytes as floats" (used in exactly
  two places: `weights_start()` and `gemv_warp`'s `float4` reads, both commented).
- `constexpr` = a constant known at compile time (`kHeaderBytes = 256`). `enum CharKind { kSpace, kLetter, ... }` = named small numbers (`utf8.hpp`).

### Errors: exceptions
- `throw std::runtime_error("model file too small");` stops the current work; `try { ... } catch (const std::exception& error)` at the bottom of
  `main()` prints one clear message. Used for bad files and bad input, never inside the hot math loops.

### The preprocessor (`#define`, `#if`)
Lines starting with `#` run before compiling. They pick code for the machine:
- `#if defined(__AVX2__) && defined(__FMA__)` → the 8-floats-at-once `dot_product()`; otherwise a plain loop (`cpu_math.hpp`).
- `#ifdef _OPENMP`, `#if defined(_WIN32)`, `#ifdef USE_CUBLAS` → optional features.
- `#define CUDA_CHECK(call) ...` → a macro pasted in wherever it's used (`cuda_utils.cuh`).

### Templates (only two, both simple)
- `DeviceBuffer<T>` (`cuda_utils.cuh`): exactly like `std::vector<T>`: `DeviceBuffer<float>` or `DeviceBuffer<int>`.
- `matmul_tiled<TILE, GELU>` (`matmul.cuh`): numbers/booleans fixed at compile time, so the compiler can unroll the loop and delete the GELU branch.

### The STL and standard library used
`std::vector` (growable array), `std::string`, `std::unordered_map` (dictionary: tokenizer), `std::ifstream` (read a file),
`std::mt19937` + `std::uniform_real_distribution` (random numbers: sampler), `std::chrono` (timing: `now_ms()`), `std::min/max`,
`std::memcpy` (copy raw bytes: reading the header), `std::exp/sqrt/tanh`.

### Speed features (CPU)
- **OpenMP:** `#pragma omp parallel for` above a loop splits it across all CPU cores (`linear()`, `attention()`). Ignored if OpenMP is off.
- **SIMD intrinsics:** `_mm256_loadu_ps` (load 8 floats), `_mm256_fmadd_ps` (8 multiply-adds at once) in `dot_product()`.

---

## 4. The CUDA you need, and where it's used

| Idea | In one sentence | Where |
|---|---|---|
| host / device | The CPU ("host") and GPU ("device") have separate memory; data moves only by `cudaMemcpy`. | `cuda_utils.cuh` `upload()` / `download()` |
| kernel | A function marked `__global__`, started from the CPU, run by thousands of GPU threads at once. | every `*_kernel` |
| `__device__` | A helper that runs on the GPU and is called from GPU code. | `warp_sum`, `gelu_on_gpu` |
| launch `<<<blocks, threads>>>` | "Start this many blocks of this many threads." Returns immediately (asynchronous). | `gpt2_cuda.cuh` |
| `blockIdx`, `threadIdx`, `blockDim`, `gridDim` | Each thread's id numbers; it uses them to pick its piece of work. | all kernels |
| warp, lane | 32 threads that run in lock-step; a thread's number inside its warp is its lane (0–31). | `reduce.cuh` |
| SM | A "streaming multiprocessor": one of the GPU's cores; blocks are scheduled onto SMs. | `--info` |
| global memory | The GPU's big main memory (GBs); slow-ish, best read "coalesced". | all pointers passed to kernels |
| shared memory (`__shared__`) | Small (KBs), very fast memory shared by one block. | `matmul_tiled`, `flash_attention_kernel`, `block_sum` |
| registers | Each thread's private, fastest variables. | `running_max[]` etc. in attention |
| `__syncthreads()` | Every thread of the block waits here until all arrive. | tiles, `block_sum` |
| shuffle `__shfl_xor_sync` | Read another lane's register directly, without shared memory. | `warp_sum`, `argmax_kernel` |
| coalescing | 32 lanes reading 32 neighbouring floats get merged into a few wide reads. | stride loops in `kernels_basic.cuh` |
| bank conflict | Shared memory has 32 banks; lanes hitting the same bank take turns. Fixed with `[TILE][TILE+1]`. | `matmul_tiled`, `key_tile` |
| occupancy | Active warps per SM ÷ the maximum; more warps hide memory waits. | `--info`, `print_occupancy()` |
| error checking | Every CUDA call is wrapped in `CUDA_CHECK`; every launch is followed by `CUDA_CHECK_LAUNCH()`. | `cuda_utils.cuh` |
| GPU timing | CUDA events (`GpuTimer`), because launches don't wait. | `bench_kernels()` |

**Reading order for the kernels:** `embedding_kernel` (one block per token, stride loop) → `residual_add_kernel` (grid-stride loop) →
`warp_sum` / `block_sum` → `layer_norm_kernel` (uses `block_sum` twice) → `gemv_warp` (one warp per output row) → `matmul_tiled`
(shared-memory tiles) → the 3 naive attention kernels → `flash_attention_kernel`.

---

## 5. Glossary

| Word | Meaning here |
|---|---|
| token / token id | A piece of text (word, part of a word, or byte) / its number, 0–50,256 |
| embedding | A token's vector of 768 numbers (token row + position row) |
| residual (stream) | The token vectors (`token_vectors_`) that every part adds onto |
| head | One of 12 independent attention "views", each on 64 of the 768 numbers |
| query / key / value | Per token: what I'm looking for / what I offer to be matched / what I hand over if matched |
| causal mask | A token may only attend to itself and earlier tokens |
| softmax | Turn scores into positive weights that add up to 1 |
| LayerNorm | Re-center and re-scale each token's 768 numbers, then a learned scale and shift |
| GELU | The smooth "bend" between the MLP's two layers |
| MLP | Two linear layers: 768 → 3072 (expand) → 768 (shrink) |
| logits / scores | One number per vocabulary token; higher = more likely next |
| LM head | The final step that turns the last vector into 50,257 logits (here: the token table again, "weight tying") |
| prefill / decode | Process the whole prompt at once / generate one new token at a time |
| KV cache | Saved keys and values of earlier tokens, so decode doesn't recompute them |
| BPE | Byte Pair Encoding: start from bytes, repeatedly merge the best-ranked pair |
| GEMM / GEMV | Matrix × matrix (prefill) / matrix × vector (decode) |
| FMA | Fused multiply-add: `a*b + c` in one instruction |
| SIMD / AVX2 | One instruction on 8 floats at once (Intel/AMD) |
| memory-bound / compute-bound | Speed limited by bytes moved / by math done |
| bandwidth | Bytes per second memory can deliver (GB/s) |
| cache line | The 64-byte chunk the CPU reads memory in |
| page / page fault | The 4 KB chunk the OS loads from disk / the first touch of a page not yet in RAM |
| mmap | Ask the OS to make a file look like memory |
| arena | One big allocation, handed out piece by piece (`MemoryBlock`) |
| RAII | Clean-up tied to an object's destructor |
| online softmax | Softmax computed in one pass with a running max and rescaling (FlashAttention) |
| kernel fusion | Doing two steps in one kernel so the data stays in registers |
| cuBLAS | NVIDIA's matrix library, used as the speed baseline |
| Nsight Compute / Systems | NVIDIA's per-kernel profiler (`ncu`) / timeline profiler (`nsys`) |
