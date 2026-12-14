# Resume → code map

Every phrase in the two resume bullets, mapped to **where it is in the code**, **how to say it in one breath**,
**how to show it**, and **what an interviewer will ask next**. Use it like flash cards: read a section, close the file,
say the answer out loud, then open the file it points to and find the lines.

Companion files: [BEGINNER_GUIDE.md](BEGINNER_GUIDE.md) (the C++/CUDA ideas used, and one prompt traced through the code),
[BEHAVIORAL.md](BEHAVIORAL.md) (pitches, 20 Q&As, STAR stories), [JOURNEY.md](JOURNEY.md) (build order and the numbered
"Problem N" stories), [HANDS_ON_CPU.md](HANDS_ON_CPU.md) / [HANDS_ON_GPU.md](HANDS_ON_GPU.md) (the commands you run yourself).

**The whole project in one picture** (draw this on the whiteboard first, then point at boxes):
```
 text ──tokenizer──> ids ──> [ embed ] ──> 12 x [ LayerNorm → QKV → save K,V → attention → proj → +x ]
  (tokenizer.hpp)            STEP 1             [ LayerNorm → expand+GELU → shrink → +x ]      STEP 2
                                         ──> [ final LayerNorm → scores for 50,257 tokens ] ──> sampler ──> next id
                                                       STEP 3 ("LM head")                     (sampler.hpp)
 weights: one 500 MB file, mmap'ed (CPU) or copied once to the GPU; scratch: one MemoryBlock; K,V: the KV cache
 CPU: cpu/gpt2_cpu.hpp + common/cpu_math.hpp          GPU: cuda/gpt2_cuda.cuh + cuda/*.cuh (same steps, one kernel each)
```

---

## Bullet 1: GPT-2 124M LLM inference engine, from scratch (CPU, C++17)

> Ran the complete GPT-2 124M transformer forward pass in roughly 800 lines of C++17 with no third-party libraries:
> byte-level BPE tokenizer, LayerNorm, GELU, causal multi-head self-attention, cache-blocked GEMM, over a custom arena
> allocator and memory-mapped weight loader.

### "complete GPT-2 124M transformer forward pass"
- **Where:** `cpu/gpt2_cpu.hpp`, `forward()`, which calls `embed_new_tokens()` → 12 × (`attention_part()`, `mlp_part()`) → `score_last_token()`.
- **One breath:** "Token ids go in; each becomes a 768-number vector (token row + position row); 12 identical blocks each run
  attention then an MLP and add their result back; the last token's vector is scored against all 50,257 tokens."
- **Show it:** `./build/gpt2_cpu --prompt "The meaning of life is" --steps 20`
- **They'll ask:** *What is "124M"?* "124 million learned numbers: token table 38.6M, position table 0.8M, 12 blocks × 7.1M. In float32 that's 498 MB."
  *What's the residual?* "Each part ADDS to the token vector instead of replacing it (`add_to()`), so information from earlier layers survives."

### "roughly 800 lines of C++17"
- **Facts (count them yourself with HANDS_ON_CPU.md step 14):** the engine (`common/` + `cpu/`) is about 1,020 lines of code
  (about 1,500 with comments) after the readability rewrite; the first version was about 780. See the wording check at the bottom.
- **C++17** is the standard set in `CMakeLists.txt` (`CMAKE_CXX_STANDARD 17`). One C++17 library function is used directly:
  `std::aligned_alloc` in `memory_block.hpp`. Everything else is plain C++ (classes, pointers, `std::vector`, `std::string`, `std::unordered_map`).

### "no third-party libraries"
- **Meaning:** only the C++ standard library and the operating system (`mmap`). OpenMP is a compiler feature (optional; without it, one core).
  Python + NumPy are used **offline only**: to convert the weights once and to check the answers. The running engine doesn't need them.
- **They'll ask:** *Then how do you read Hugging Face weights?* "A Python script converts them once into my own simple binary format
  (`scripts/export_gpt2.py`): header + tables in a fixed order. The C++ reads that format directly."

### "byte-level BPE tokenizer"
- **Where:** `common/tokenizer.hpp` (`encode()`, `split_into_chunks()`, `merge_pairs()`), `common/utf8.hpp`.
- **One breath:** "Split the text into chunks with GPT-2's rule, start each chunk as single bytes, repeatedly merge the best-ranked
  neighbouring pair from `merges.hex`, then look the pieces up in `vocab.hex`. Byte-level means every byte is a token, so no input is ever 'unknown'."
- **Show it:** `printf "I'm here" | ./build/tokenize models/test/vocab.hex models/test/merges.hex`, and `scripts/test_tokenizer.py` (16/16 vs Hugging Face).
- **Problems I hit:** JOURNEY Problems 4 (`std::regex` can't do `\p{L}`, so I wrote the split by hand), 5 (the space rule:
  `"a   dog"` → `"a"`, `"  "`, `" dog"`), 6 (merge the pair *everywhere*, left to right).

### "LayerNorm"
- **Where:** `common/cpu_math.hpp` `layer_norm()`; GPU `layer_norm_kernel` in `cuda/kernels_basic.cuh`.
- **One breath:** "For each token: subtract the mean, divide by the standard deviation, then multiply by a learned scale and add a learned
  shift. It keeps every layer's input in the same range the model saw in training."
- **They'll ask:** *Why epsilon?* "So we never divide by zero if all 768 numbers are equal." *Pre-norm or post-norm?* "Pre-norm: GPT-2 normalizes
  the input of each part, and the residual add bypasses the norm."

### "GELU"
- **Where:** `gelu()` in `cpu_math.hpp`, applied inside `linear()` (`apply_gelu = true`) for the MLP's expand layer. GPU: `gelu_on_gpu()`.
- **One breath:** "The non-linearity between the MLP's two layers; negatives get squashed toward zero. Without a bend, stacked layers collapse into one."
- **Problem I hit:** JOURNEY Problem 3: GPT-2 uses the *tanh approximation*, not the exact erf GELU. The textbook formula gives slightly different numbers.

### "causal multi-head self-attention"
- **Where:** `attention()` in `cpu_math.hpp` (3 numbered steps); called from `attention_part()`.
- **One breath:** "Each token makes a query, key and value. For each of 12 heads (64 numbers each), score = my query · each earlier key / √64,
  softmax the scores, then blend the earlier values with those weights. *Causal* means a token only looks at itself and earlier tokens."
- **They'll ask:** *Why √64?* "Dot products of 64 numbers grow with the length; dividing keeps softmax from becoming all-or-nothing."
  *Why multiple heads?* "Each head learns to look for a different pattern, on its own 64-number slice."
  *Where's the mask?* "In the loop bound: `t <= my_position`. Future tokens are never even scored."
- **Problems I hit:** Problem 2 (softmax overflow: subtract the max first), Problem 8 (threads sharing one score buffer = data race;
  each thread gets its own row via `current_thread_index()`).

### "cache-blocked GEMM"
- **Where:** `linear()` in `cpu_math.hpp`: `outputs_per_tile = 32`, `tokens_per_tile = 16`.
- **One breath:** "GEMM = matrix times matrix. Instead of streaming the whole weight table once per token, I take 32 weight rows (96 KB,
  fits in L2 cache) and reuse them for 16 tokens before moving on. It speeds up the prompt; for a single token nothing is reused."
- **They'll ask:** *Why 32 and 16?* "32 rows × 768 × 4 bytes = 96 KB fits in L2 next to the inputs; 16 tokens keeps the input tile small too.
  I'd tune them by measuring on the target CPU." *Does it help decode?* "No: one token uses each weight once."

### "custom arena allocator"
- **Where:** `common/memory_block.hpp` (`MemoryBlock::take_floats()`), used by the `GPT2` constructor.
- **One breath:** "At startup I allocate one ~110 MB block and hand out pieces by moving a bookmark forward, each rounded to 64 bytes.
  After the constructor, generating text never calls `new` or `malloc`."
- **They'll ask:** *Why 64-byte alignment?* "One cache line, and nicely aligned SIMD loads." *Downside?* "You can't free one piece alone;
  fine here because everything lives as long as the model." *How do you size it?* "`memory_needed_in_floats()` adds up every buffer
  with the same rounding."

### "memory-mapped weight loader"
- **Where:** `common/memory_mapped_file.hpp` (`MemoryMappedFile`), `common/model_file_format.hpp` (`read_and_check_header()`, `find_weight_tables()`).
- **One breath:** "mmap makes the 500 MB file look like an array; the OS loads 4 KB pages only when touched, so loading takes milliseconds
  and nothing is copied. Each weight table is then just a pointer: start of the weights + its offset, computed from the header sizes."
- **Show it:** the `[load]` line prints the load time in ms.
- **They'll ask:** *Page fault?* "First touch of a page that isn't in RAM; the OS loads it and continues." *Why close the file right after
  mmap?* "The mapping keeps its own reference." *What if the file is corrupt?* "The header is checked first: magic number, version,
  positive sizes, and the file must be as long as the header promises."
- **Problem I hit:** Problem 1, flipped weights: Hugging Face stores `[in][out]`; I want `[out][in]` so each output's row is contiguous.
  Forgetting to flip gives fluent nonsense, not a crash. The NumPy reference deliberately does not flip, so it catches it.

> Removed O(N²) attention recompute at decode by adding an incremental KV cache; profiling showed decode is memory-bandwidth
> bound at batch size 1, so weight layout plus AVX2 and OpenMP vectorization kept the load pipeline saturated.

### "incremental KV cache" / "removed O(N²) recompute"
- **Where:** `save_keys_and_values()` (writes), `attention()` (reads), `tokens_in_cache_`, `key_cache_`/`value_cache_` in `gpt2_cpu.hpp`.
- **One breath:** "A token's key and value never change, so I save them per layer at their position. A decode step then pushes only the
  ONE new token through the model and reads the old keys/values from the cache."
- **The O(N²), exactly:** without the cache, writing token t re-runs all t tokens through every layer, so N tokens cost 1+2+…+N ≈ N²/2
  token-passes. With the cache, each step is one token-pass (attention still reads t cached keys, which is cheap next to the matmuls at GPT-2 lengths).
- **Show it:** `--bench` vs `--bench --no-kv-cache` (`--no-kv-cache` really does recompute everything: see `generate_text()` in `cpu/main.cpp`).
- **Proof it's correct:** `--check` runs the prompt all at once and one token at a time; scores must match (difference 0). It's in `ctest`.
  JOURNEY Problem 7: position bugs are silent, which is why this check exists.
- **Cost:** 12 layers × 2 × 1024 positions × 768 × 4 bytes = 75.5 MB.

### "profiling showed decode is memory-bandwidth bound at batch size 1"
- **One breath:** "Per new token, the model reads every weight once (~498 MB) but does only ~1 multiply-add per weight. A CPU can do far more
  math than that per byte, so the speed limit is how fast memory delivers the weights: tokens/s × 498 MB ≈ the machine's memory bandwidth."
- **Batch size 1** = one conversation at a time. With 8 prompts at once, each weight read would serve 8 tokens, and it would become math-bound.
- **Show it:** `--bench` prints this calculation on its last line ("decode reads ~498 MB … → ~X GB/s"), and `tests/memory_bandwidth.cpp`
  measures what the machine can deliver.
- **Your measurements:** Intel Xeon W-2145 (AVX2): **120 tok/s = 59.7 GB/s, 88% of the measured 68.1 GB/s**, and decode scaling over
  1/2/4/8 threads (26/49/87/120 tok/s) follows the same curve as the bandwidth test (13/25/47/68 GB/s): **memory-bound.** Apple M1 (no AVX2):
  ~43 tok/s = ~21 of ~60 GB/s and still rising with cores: **compute-bound.** Saying both, with the reason (no SIMD on the M1), is the strongest answer.
- **They'll ask:** *And prefill?* "Each weight is reused for every prompt token, so prefill is compute-bound; SIMD and threads help it."
  *What would make decode faster?* "Fewer bytes: 16-bit or 8-bit weights."

### "weight layout"
- **Where:** `[out][in]` storage (the exporter's `.T`), 64-byte padding (`round_up_to_16`), `find_weight_tables()`.
- **One breath:** "Each output number is a dot product with ONE weight row, and that row sits contiguously in memory, so the CPU streams it
  with sequential reads and the hardware prefetcher keeps up. Every table starts on a 64-byte boundary."

### "AVX2 and OpenMP"
- **AVX2 (SIMD, the actual vectorization):** `dot_product()` in `cpu_math.hpp`: `_mm256_fmadd_ps` does 8 multiply-adds in one instruction;
  `#if defined(__AVX2__)` chooses it at compile time, with a plain loop otherwise. The `[load]` line prints `AVX2+FMA` or `scalar`.
- **OpenMP (multithreading, not vectorization):** `#pragma omp parallel for` in `linear()` (`schedule(dynamic)`: see the M1 story below) and `attention()`
  (`collapse(2) schedule(dynamic)`: later tokens have more work).
- **A tuning result you measured yourself (M1):** `linear()` used `schedule(static)`, equal shares per thread. Thread scaling showed 1→2→4
  threads nearly doubling each time, but 4→8 gave nothing (31.6 → 31.7 tok/s). The M1 has 4 fast and 4 slow efficiency cores, and with
  equal shares the fast cores waited for the slow ones. Switching to `schedule(dynamic)` (threads grab tiles as they finish) took 8 threads to
  **42.8 tok/s (+35%)**, with bit-identical output, because scheduling only changes which core computes a tile, not how.
- **Measured on an Intel Xeon W-2145:** the `[load]` line says `AVX2+FMA`; decode 120 tok/s (vs ~43 on the M1 without SIMD); cache blocking
  +51% on a 400-token prefill. Apple Silicon has no AVX2 and runs the scalar loop; an ARM NEON path would be the next improvement.
- **They'll ask:** *Why not multiple accumulators in the dot product?* "FMA latency would overlap better, but decode is memory-bound, so it barely matters; I kept it simple."

---

## Bullet 2: CUDA kernel stack for GPT-2 124M inference (GPU)

> Covered the full GPT-2 124M operator set (embedding, LayerNorm, GELU, QKV projection, causal attention, MLP projections,
> residual add, LM head) by hand-writing roughly 1,200 lines of CUDA using shared-memory tiling, warp-shuffle block
> reductions, and coalesced global memory access.

### "the full operator set": where each op lives
| Operator | Kernel | File | Launched from (`cuda/gpt2_cuda.cuh`) |
|---|---|---|---|
| embedding | `embedding_kernel` | `kernels_basic.cuh` | `embed_new_tokens()` |
| LayerNorm | `layer_norm_kernel` (uses `block_sum`) | `kernels_basic.cuh`, `reduce.cuh` | `attention_part()`, `mlp_part()`, `score_last_token()` |
| QKV projection | `matmul_tiled` (prompt) / `gemv_warp` (1 token) via `launch_linear()` | `matmul.cuh` | `attention_part()` |
| save K,V | `save_keys_and_values_kernel` | `kernels_basic.cuh` | `attention_part()` |
| causal attention | `flash_attention_kernel` (or the 3 naive kernels) | `attention.cuh` (`attention_naive.cuh`) | `attention_part()` |
| MLP projections + GELU | `matmul_tiled<…, GELU=true>` / `gemv_warp<true>` | `matmul.cuh` | `mlp_part()` |
| residual add | `residual_add_kernel` | `kernels_basic.cuh` | `attention_part()`, `mlp_part()` |
| LM head | `layer_norm_kernel` + `launch_linear()` with the token table (weight tying) | | `score_last_token()` |
| greedy pick | `argmax_kernel` (4 bytes back to the CPU) | `kernels_basic.cuh` | `argmax()` |

About **124 launches per token**: 1 embedding + 12 × 10 + final LayerNorm + scores + argmax.

### "roughly 1,200 lines of CUDA"
- **Facts:** `cuda/` is about 1,150 lines including comments (about 870 code lines): kernels ~320, model + utils ~240, tests/benchmarks ~315.
  If asked, describe it exactly that way.

### "shared-memory tiling"
- **Where:** `matmul_tiled` in `cuda/matmul.cuh` (`input_tile`, `weight_tile`).
- **One breath:** "A 32×32 block computes a 32×32 patch of the output. It copies a 32×32 tile of inputs and of weights into shared memory,
  syncs, and each thread does 32 multiply-adds from the fast copies, then slides to the next tile. Each value from global memory is reused 32 times."
- **They'll ask:** *Why two `__syncthreads()`?* "One so nobody reads a half-copied tile, one so nobody overwrites a tile someone is still reading."
  *What's `[TILE][TILE + 1]`?* JOURNEY Problem 9, bank conflicts: 32 threads reading one column of a 32-wide array all hit the same bank;
  one padding column spreads them across all 32 banks.

### "warp-shuffle block reductions"
- **Where:** `cuda/reduce.cuh`: `warp_sum`, `warp_max`, `block_sum`, `block_max`; also `argmax_kernel`.
- **One breath:** "`__shfl_xor_sync` reads another lane's register directly. Lanes add the value 16 away, then 8, 4, 2, 1: after 5 steps
  all 32 lanes hold the total. For a whole block, each warp reduces itself, lane 0 writes the warp total to shared memory, and one more warp reduction finishes."
- **They'll ask:** *Why the `__syncthreads()` at the START of `block_sum`?* "LayerNorm calls it twice in a row; without it a fast warp could
  overwrite `warp_totals[]` while a slow warp still reads the previous result." *Why XOR?* "It pairs lanes symmetrically, so every lane ends with the full answer, not just lane 0."

### "coalesced global memory access"
- **Where:** every stride loop `for (c = threadIdx.x; c < C; c += blockDim.x)` in `kernels_basic.cuh`; the tile copies in `matmul_tiled`;
  `gemv_warp` (32 lanes read one weight row side by side, as `float4`).
- **One breath:** "When the 32 threads of a warp read 32 neighbouring floats, the hardware merges them into a few wide transactions.
  I always put neighbouring threads on neighbouring addresses."

> Kept the full attention matrix out of global memory by implementing a FlashAttention-style fused attention kernel with online
> softmax, then tuned occupancy and kernel fusion against cuBLAS baselines under Nsight Compute.

### "FlashAttention-style fused attention" / "online softmax" / "kept the attention matrix out of global memory"
- **Where:** `flash_attention_kernel` in `cuda/attention.cuh`. The comparison version: `attention_naive.cuh` (3 kernels, stores every score).
- **One breath:** "Keys and values stream through shared memory 32 at a time. Each query keeps a running max, a running sum of
  exp(score − max), and a running weighted sum of values, all in registers. When a bigger score shows up, I multiply the old sums by
  exp(old_max − new_max). At the end, output = weighted sum / running sum. The tokens × tokens score matrix never exists."
- **Numbers:** naive at 1024 tokens × 12 heads stores 12 × 1024 × 1024 × 4 B ≈ 50 MB and moves it ~4 times. On an RTX 2080 Ti:
  **1.04 ms vs 7.7 ms (7.4× faster)** for a 1024-token prompt.
- **The honest twist (a great answer):** for **decode** at a 400-token context it was **32% slower** (433 vs 637 tok/s): one query →
  only 12 blocks on 68 SMs, 1 of 4 warps busy. Fix: split-KV (Flash-Decoding), spreading the keys over many blocks.
- **They'll ask:** *Why is rescaling correct?* "exp(s − old_max) × exp(old_max − new_max) = exp(s − new_max)."
  *How is work split?* "One block = 16 queries of one head; 4 warps × 4 queries; lane j scores key j; lane d owns outputs d and d+32."
  *Causal mask?* "`visible_keys` per query, and tiles entirely in the future are never loaded."
  *How did you test it?* "`--test`: against the CPU `attention()` and the naive kernels, for a fresh prompt, a chunk after cached tokens, and one decode token."

### "kernel fusion"
- **Where:** bias + GELU are applied inside `matmul_tiled`/`gemv_warp` right before the store; attention is one fused kernel.
- **One breath:** "Instead of a matmul kernel writing results and a second kernel reading them back to add bias and GELU, I do it while the
  value is still in a register. With cuBLAS I can't, so that path needs the extra `add_bias_and_gelu_kernel` pass. That's a fair comparison point."

### "tuned occupancy"
- **Where:** `--info` (`print_occupancy()` in `cuda/main.cu`) prints registers, shared memory, blocks per SM and occupancy per kernel;
  `-DMATMUL_TILE=16` rebuilds the matmul with 16×16 tiles; `__launch_bounds__(128)` on the attention kernel.
- **One breath:** "Occupancy = active warps per SM / maximum. More warps let the GPU hide memory waits. It's limited by registers and shared
  memory per block. I compared 32×32 vs 16×16 tiles and measured, because higher occupancy isn't automatically faster."
- **Your measurements (RTX 2080 Ti, `--info`):** matmul_tiled 100% (both tile sizes), gemv_warp 75% (70 registers), flash attention 38%
  (20 KB shared memory, 66 registers). Tiles: 32×32 was 11% faster for 1024 tokens; 16×16 was 1.8× faster for a 5-token prompt (32-row
  tiles waste 27 of 32 rows on 5 tokens). Same occupancy, very different speed: occupancy isn't the whole story.

### "against cuBLAS baselines"
- **Where:** `--matmul cublas` (whole model) and `bench_kernels()` in `cuda/main.cu` (single matmul, 1/64/256/1024 tokens).
- **One breath:** "cuBLAS is NVIDIA's tuned library. It stores matrices column-major and I store row-major, so I ask it for
  Yᵀ = W·Xᵀ, which is exactly my row-major Y, with no copies."
- **Your measurements (RTX 2080 Ti):** long prompts: mine ~1.5 vs cuBLAS ~11 TFLOP/s, **cuBLAS ~7× faster** (400-token prefill 50 vs 17 ms).
  One token: mine 0.019 vs cuBLAS 0.263 ms, **mine ~14× faster**; whole-model decode 795 vs 692 tok/s on my kernels.
- **Why cuBLAS wins on big matrices:** register tiling (each thread computes a block of outputs, reusing each shared-memory value many
  times), double buffering (loading the next tile while computing this one), and hand-tuned code. Not Tensor Cores: on this Turing GPU
  they only do 16-bit math, and this is float32. **Why mine wins for one token:** a general GEMM isn't tuned for matrix × vector, and
  cuBLAS needs a separate bias/GELU pass.

### "under Nsight Compute"
- **What it is:** NVIDIA's per-kernel profiler (`ncu`). It reports memory throughput (% of peak), achieved occupancy, and *why* warps stall.
- **Status: NOT run.** The GPU I used only lets administrators read the hardware performance counters (`ERR_NVGPUCTRPERM`), so `ncu`
  produced no data. Don't claim Nsight Compute results. What you DID measure: **Nsight Systems** (`nsys`, the timeline view): 124
  launches per token, one 4-byte copy each way per token, GPU busy 93% of each decode step, `gemv_warp` 77% of it. Plus your own
  bandwidth math: gemv at 497 GB/s = 81% of the 616 GB/s peak. If asked: "I profiled with Nsight Systems; Nsight Compute needs
  counter access, which the machine I had restricted to admins. From the timeline and bandwidth math, gemv is at 81–94% of peak."

---

## Wording check (your decision)

| Resume says | What the code supports today | Safer wording if you want it |
|---|---|---|
| roughly 800 lines of C++17 | ~1,020 code lines now (~780 before the readability rewrite) | "~1,000 lines of C++17" |
| roughly 1,200 lines of CUDA | ~1,150 lines incl. comments, ~870 code lines | "~1,100 lines of CUDA (kernels, engine, tests)" |
| AVX2 and OpenMP **vectorization** | AVX2 = vectorization, OpenMP = multithreading | "AVX2 vectorization and OpenMP multithreading" |
| tuned occupancy and fusion against cuBLAS **under Nsight Compute** | occupancy, tile sizes, fusion and cuBLAS are all measured; **Nsight Compute could not run** (admin-only counters); Nsight Systems did | "…against cuBLAS baselines, profiled with Nsight Systems" |
| profiling showed decode is memory-bound | **true on the AVX2 Xeon** (88% of measured bandwidth); compute-bound on the M1 | keep it; be ready to explain both machines |
