# The journey: how this project was built, step by step

This is the story of the project in the order it was built: what each step was for, the decisions,
how each step was checked, and what went wrong. Read it after the README's setup, and keep the
code open next to it: every step names the file it produced.

The one rule that shaped everything: **never trust a fast version until a slow, simple version agrees
with it.** Every speed-up below was checked against something simpler.

---

## Stage 0: Decide what "done" means

**Goal.** Run real GPT-2 small (124M) from a C++ program with no ML libraries, produce the same next
token as the official model, and then make it fast on a CPU and on a GPU.

**Why GPT-2 small?** It's the smallest real language model with the same design as today's big ones
(token table, attention, MLP, LayerNorm, residuals, KV cache). The weights are about 500 MB, so a laptop can hold them.
Anything learned here carries over to bigger models.

---

## Stage 1: A reference I could trust (`scripts/reference_numpy.py`)

**What.** Before any C++, a 40-line NumPy version of GPT-2, using float64 (extra precise) and the weights
exactly as Hugging Face stores them.

**Why first.** Later, when the C++ printed a wrong word, I needed to know if the bug was in my C++ or
in my understanding of GPT-2. A tiny NumPy model is easy to check by eye. It became the referee for
everything else.

**Checked by.** Its predicted next token matched what Hugging Face's GPT-2 predicts.

---

## Stage 2: One weights file with a fixed layout (`scripts/export_gpt2.py`, `common/model_file_format.hpp`)

**What.** A Python script writes all 148 weight tables into ONE binary file: a 256-byte header (magic
number "GPT2", version, sizes), then every table in a fixed order, each padded to a multiple of 16
floats (64 bytes).

**Decisions.**
- **One binary file, not one text file per table.** Text has to be parsed (slow, and it loses precision).
  Binary floats can be used exactly as they sit on disk.
- **A fixed order.** The C++ never searches for a table. `find_weight_tables()` in `model_file_format.hpp` works out every
  table's start from the sizes alone. The exporter writes in exactly that order.
- **Padding to 64 bytes.** Every table starts on a cache-line boundary. That's good for SIMD loads and GPU copies.
- **Check the header before trusting it.** `read_and_check_header()` checks the magic number, the version, that the sizes are
  positive, and that the file is as long as the header promises. A broken file gives a clear message
  instead of a crash.

**Problem 1: the flipped weights.** Hugging Face stores GPT-2's layer weights as `[in][out]` (a leftover
from the "Conv1D" class GPT-2 was written with). For `y = W·x`, I want each output's row of weights to sit
side by side in memory (`[out][in]`), so one output = one smooth dot product. Forgetting to flip doesn't
crash. It gives fluent-looking nonsense. **Fix:** the exporter transposes (`.T`) the four layer weights,
and the NumPy reference deliberately does NOT, so the two disagree loudly if the flip is ever wrong.

**Exercise (from the README).** Where does `position_embedding_table` (`wpe`) start? `token_embedding_table` (`wte`)
has 50,257 × 768 = 38,597,376 floats (already a multiple of 16), so `wpe` starts at float 38,597,376, which is byte 256 + 154,389,504 = **154,389,760**.

---

## Stage 3: Loading 500 MB instantly (`common/memory_mapped_file.hpp`)

**What.** `mmap()` makes the file look like an array in memory. Nothing is read until a page is touched.

**Why.** Reading 500 MB with `ifstream` copies every byte before anything can run. With `mmap`,
startup takes milliseconds, the OS loads pages as they're needed, and two programs share one copy.

**Decisions.**
- **RAII:** the constructor maps and the destructor unmaps, so it can't leak. Copying is deleted, so the memory can never be unmapped twice.
- **Weights are pointers into the mapping** (`find_weight_tables()`: start + offset). Zero copies.
- `madvise(MADV_WILLNEED)` hints to the OS to start reading ahead.
- A Windows fallback (plain read) keeps the project portable.

---

## Stage 4: The math, simple first (`common/cpu_math.hpp`)

**What.** One function per operation: `dot_product`, `linear`, `layer_norm`, `gelu`, `softmax`, `save_keys_and_values`, `attention`.

**First versions were plain loops**, one number at a time, so each could be compared line by line with NumPy.

**Problem 2: softmax overflow.** `exp(1000)` is infinity in float. Real attention scores can be big.
**Fix:** subtract the biggest score before `exp()`. The answer is mathematically identical, and `exp()`
now only ever sees numbers ≤ 0.

**Problem 3: the GELU formula.** GPT-2 was trained with the *tanh approximation* of GELU, not the exact
one. Using the "textbook" GELU gives slightly different numbers. **Fix:** copy GPT-2's exact formula (`gelu()`).

---

## Stage 5: The forward pass, no cache yet (`cpu/gpt2_cpu.hpp`)

**What.** `forward()`: embeddings → 12 blocks (LayerNorm → attention → add back; LayerNorm → MLP → add back) →
final LayerNorm → scores. Only the last token is scored, using the token table again ("weight tying").

**Checked by.** `--dump-logits` writes all 50,257 scores; `reference_numpy.py --logits` compares them.
Tiny test model: max difference 7e-7, same top token: **PASS**. Real GPT-2 124M, prompt "The meaning of life is":
max difference 2.3e-4 on an Apple M1 and 4.7e-5 on an Intel Xeon (float32 vs float64 rounding, on scores around 95 in size),
same top token (" not"): **PASS**.

**Why a random 124M-shaped model too?** It runs the exact same math at full size, so the speed numbers
and memory numbers are real, even though the text is nonsense.

---

## Stage 6: The tokenizer (`common/tokenizer.hpp`)

**What.** Text → ids in three steps: split into chunks, merge byte pairs (BPE) using `merges.hex`, look up ids
in `vocab.hex`. Decoding is just gluing each id's bytes together.

**Design decision: do the messy part once, in Python.** GPT-2's own files (`vocab.json`, `merges.txt`) store
tokens with stand-in characters for some bytes (a space is written as `Ġ`). Reading them in C++ needed a
hand-written JSON reader and a 256-entry stand-in table, about 100 tricky lines. Instead,
`scripts/convert_tokenizer.py` undoes the stand-ins once and writes plain bytes as hex, one token per line.
The C++ loader became about 20 lines, and the tokenizer still matches Hugging Face exactly.

**Problem 4: C++ regex can't do it.** GPT-2 splits text with a regex that uses `\p{L}` ("any letter in any
language"). `std::regex` doesn't support that. **Fix:** write the splitting rule by hand in `split_into_chunks()`,
with small tables saying which characters are letters, digits or spaces.

**Problem 5: the spaces rule.** `\s+(?!\S)` means "a run of spaces, but leave the last one for the next
word." So `"a   dog"` splits as `"a"`, `"  "`, `" dog"`. This matters because GPT-2 learned `" dog"`
(with its space) as one token. Getting it wrong gives different ids for text with double spaces.

**Problem 6: merging every match.** When the best pair is found, it must be merged *everywhere* in the
word, left to right, not just at the first place.

**Checked by.** `scripts/test_tokenizer.py` compares against Hugging Face's `tokenizers` on 16 tricky strings
(contractions, double spaces, tabs, newlines, accents, emoji, Chinese, Hindi, `<|endoftext|>`, code):
**16/16 pass.**

---

## Stage 7: The KV cache (`save_keys_and_values`, `attention`, `tokens_in_cache_`)

**The waste without it.** To write token 100, attention needs the keys and values of tokens 0..99. Without a
cache, you recompute all 100 tokens through all 12 layers for every new token. That's work that grows with the square of the length.

**What.** Each token's key and value are saved per layer (`key_cache_`, `value_cache_`) at its position. A decode
step runs only the new token and reads old keys and values from the cache. `tokens_in_cache_` tracks how many positions are filled.

**Cost.** 12 layers × 2 × 1024 positions × 768 numbers × 4 bytes = **75.5 MB** for a full context. Memory traded for speed.

**Problem 7: position bugs are silent.** An off-by-one in `tokens_in_cache_` or in the position-table row still produces
text. **Fix: `--check`** runs the prompt both ways: all at once (one `forward` call) and one token at a time
(every step uses the cache). The scores must match. Result: max difference **0**, **PASS**. It's in `ctest`,
so every build re-checks it.

**Measured** (`--bench` vs `--bench --no-kv-cache`, real GPT-2, 40 new tokens, identical text both ways):
Apple M1: **~35 tokens/s with the cache vs 2.8 without (~12×)**. Intel Xeon W-2145 (AVX2): **120 vs 22 (5.4×)**.
RTX 2080 Ti: **796 vs 122 (6.5×)**. Without the cache, those 40 tokens cost 975 token-passes instead of 39, and the gap grows
with the square of the length.

---

## Stage 8: Making the CPU fast

First, **measure where the time goes.** Almost all of it is in `linear()` → `dot_product()`. One function to optimize.

1. **SIMD (`dot_product`).** AVX2 + FMA does `acc += a*b` on 8 floats per instruction. The 8 partial
   totals are added up at the end. (Chips without AVX2, like Apple's, use the plain loop: same answer, slower.)
2. **OpenMP (`linear`, `attention`).** Output rows are independent, so `#pragma omp parallel for` splits them
   across cores. `schedule(dynamic)` for both: in `attention` because later tokens see more history, so they have more
   work; in `linear` because of Problem 12 below (cores of different speeds).
   **Problem 8: threads sharing one buffer.** If all threads wrote attention scores into the same row, they'd
   overwrite each other (a data race). **Fix:** each thread gets its own row: `score_rows + current_thread_index() * context_length`.
3. **Cache tiles (`linear`).** Take 32 weight rows (96 KB, fits in the L2 cache) and use them for up to 16 tokens
   before moving on. This helps the prompt (many tokens). For a single token it changes nothing, since each weight is used once.
4. **Arena allocator (`MemoryBlock`, `common/memory_block.hpp`).** Every scratch buffer and the KV cache come from one 64-byte-aligned
   block reserved at startup (~110 MB). The token loop never calls `new`/`malloc`.
5. **GELU inside `linear()`.** It's applied while the value is still in a register, not in a second pass over memory.

**The key insight: is decode limited by memory or by math? It depends on the CPU, and I measured both.** One new token needs
about 124 million multiply-adds (one per weight) and must read all ~498 MB of weights, so tokens/s × 0.498 GB is the
memory speed decode uses. `tests/memory_bandwidth.cpp` measures what the machine can actually deliver.
- **Intel Xeon W-2145 (AVX2, 8 cores): memory-bound.** 120 tokens/s × 0.498 GB = **59.7 GB/s, 88% of the 68.1 GB/s** the memory
  test measured. Decode scaling over 1/2/4/8 threads (26 → 49 → 87 → 120 tokens/s) has the same shape as the memory test's
  (13 → 25 → 47 → 68 GB/s). More math tricks can't help; only reading fewer bytes can (16-bit or 8-bit weights).
- **Apple M1 (no AVX2, so the plain loop): compute-bound.** ~35–43 tokens/s = only 16–21 of ~60 GB/s, and speed kept rising
  with cores. Without SIMD the math is too slow to reach the memory wall.
The prompt (prefill) is different again: each weight is reused for every prompt token, so it's limited by math, and SIMD,
threads and cache blocking help it directly (blocking: **+51% on the Xeon** for a 400-token prompt, 553 vs 366 tokens/s,
identical scores; about +10–25% on the M1, whose large shared L2 holds most of a weight table anyway).

**Safety net.** An AddressSanitizer + UBSan build (`-DENABLE_ASAN=ON`) runs clean: no out-of-bounds reads, no
use-after-free, no undefined behavior.

**Problem 12: on an Apple M1, 8 threads were no faster than 4.** `linear()` first used `schedule(static)`, since every row is the same
work. A thread-scaling run (`OMP_NUM_THREADS` = 1, 2, 4, 8) gave 9.2, 18.0, 31.6, 31.7 tokens/s: near-perfect scaling, then a flat line.
Memory wasn't the limit (~16 of ~68 GB/s). The M1 has 4 performance and 4 efficiency cores, and equal shares made the fast cores wait for the
slow ones. **Fix:** `schedule(dynamic)`, so threads take the next tile when they finish. Result: 9.5, 17.3, 31.5, **42.8** tokens/s (+35% at 8
threads), with bit-identical output.

---

## Stage 9: The GPU version (`cuda/`)

Same `forward()`, one kernel per step. **The big rule: don't move data between CPU and GPU.**
- All weights are uploaded to the GPU **once** (one big copy, not 148 small ones).
- Every buffer and the KV cache are allocated **once**, on the GPU.
- Per new token: the token id goes up, and with greedy decoding only the chosen id (4 bytes) comes back,
  because `argmax_kernel` picks the winner on the GPU.

The order the kernels were written, simplest first, each tested against `cpu_math.hpp` by `--test`:

1. **Small kernels (`kernels_basic.cuh`).** Embedding, residual add, KV store: one thread per number.
   Neighbouring threads read neighbouring floats, so the GPU merges their reads ("coalescing").
2. **Reductions (`reduce.cuh`).** LayerNorm and argmax need a sum or a max over 768 or 50,257 numbers.
   Inside a warp, `__shfl_xor_sync` adds up 32 values in 5 steps with no shared memory. Across warps,
   each warp's total goes through shared memory once.
3. **Matmul for the prompt (`matmul_tiled`).** A 32×32 block copies one tile of X and one of W into shared
   memory, then each thread reuses them 32 times. That's ~32× fewer reads from slow memory.
   **Problem 9: bank conflicts.** Thread `col_in_tile` reads `weight_tile[col_in_tile][k]`. With 32 columns, every row starts on the
   same shared-memory bank, so the 32 reads queue up one by one. **Fix:** `[TILE][TILE + 1]`: one padding column
   shifts each row by one bank, and all 32 reads happen at once.
4. **Matmul for one token (`gemv_warp`).** Tiles don't help when each weight is used once. One warp per output row,
   reading 4 floats per instruction (`float4`), then a warp sum. The only goal is to stream the weights at full memory speed.
5. **Attention, simple (`attention_naive.cuh`).** Three kernels: scores → softmax → blend. Easy to trust, but it
   writes every score to memory (about 50 MB for 1024 tokens × 12 heads) and reads it back twice.
6. **Attention, fused (`attention.cuh`).** FlashAttention-style: keys and values pass through shared memory 32 at a time.
   Each query keeps a running max `m`, running sum `l` and running output `o` (in the code: `running_max`, `running_sum`,
   `output_low`/`output_high`). When a bigger score appears, the old `l` and `o` are rescaled by `exp(m_old − m_new)` (`rescale`). The score matrix never exists. Tiles entirely in a query's
   future are never loaded (the causal mask). The same kernel handles the prompt and single tokens.
7. **cuBLAS comparison.** `--matmul cublas` swaps my matmul for NVIDIA's library, to see how close mine gets.
   cuBLAS reads matrices column by column, so I ask it for `Yᵀ = W·Xᵀ`, which is my row-by-row `Y`.

**Problem 10: no GPU while writing.** The laptop has no NVIDIA GPU. So: (a) every kernel was compile-checked for both the CPU
side and the GPU side, and (b) `--test` was written so that on a real GPU every kernel is checked against the CPU code in one
command, plus `scripts/run_gpu_suite.sh` to run every test, benchmark and profile in one go. **Result on an RTX 2080 Ti:
everything passed on the first run**: all 13 kernel tests (max difference ≤ 3e-6), the whole model GPU vs CPU with all three
attention/matmul variants (scores within ~2e-4, same top token), identical greedy text, and compute-sanitizer memcheck
(0 errors) and racecheck (0 hazards).

**Measured on the RTX 2080 Ti (616 GB/s memory, 68 SMs):**
| | Result |
|---|---|
| decode, whole model | ~796 tokens/s (6.5× faster than without the KV cache) |
| `gemv_warp` (decode matmul) | 497 GB/s = 81% of peak; the 154 MB vocabulary projection alone: 577 GB/s = 94% |
| my gemv vs cuBLAS, 1 token | 0.019 ms vs 0.263 ms: mine ~14× faster (cuBLAS's general GEMM isn't tuned for one token, and needs a separate bias pass); whole model 795 vs 692 tokens/s |
| my tiled matmul vs cuBLAS, 256–1024 tokens | ~1.5 vs ~11 TFLOP/s: cuBLAS ~7× faster (400-token prefill: 50 ms vs 17 ms) |
| flash vs naive attention, 1024-token prompt | 1.04 ms vs 7.7 ms (7.4× faster; naive stores a 50 MB score matrix) |
| occupancy (`--info`) | matmul_tiled 100%, gemv_warp 75%, flash_attention 38% |

**Problem 13: launch overhead was smaller than I expected.** ~124 small kernels per token sounded like launch overhead would
dominate. Nsight Systems showed exactly 124 launches per token and, per token, one 4-byte token id up and one 4-byte answer
back, but the GPU was **busy 93% of each decode step**: the gaps between kernels add up to only ~7%. `gemv_warp` is 77% of the
step. So the decode limit is the matmul's memory bandwidth, and CUDA Graphs (removing the gaps) could gain at most ~7%.

**Problem 14: my flash attention kernel was SLOWER for decode at long context.** 7.4× faster for a 1024-token prompt, but at a
400-token context, decode ran at 433 tokens/s with it versus 637 with the naive kernels (-32%). With one new token, the flash kernel
starts only 12 blocks (one per head) on a 68-SM GPU, only 1 of each block's 4 warps has a query, and it walks the 400 keys one
tile after another: most of the GPU sits idle. The naive scores kernel spreads the keys over 256 threads per block. The known fix
is to split the keys across many blocks and merge their partial results ("split-KV", as in Flash-Decoding).

**Problem 15: the best tile size depends on the prompt length.** 32×32 tiles were 11% faster for 1024 tokens (3.11 vs 3.48 ms),
but for a 5-token prompt 16×16 tiles made prefill 1.8× faster (4.6 vs 8.2 ms): with 32-row tiles and 5 tokens, 27 of every 32 rows
are empty work. Both have 100% occupancy; the difference is wasted threads, not occupancy.

**Not done: Nsight Compute.** The GPU I used only lets administrators read the hardware performance counters, so the `ncu`
steps in `scripts/run_gpu_suite.sh` (memory throughput %, stall reasons, measured bank conflicts) are still to be run on a GPU
where counters are enabled.

---

## Stage 10: Tools and polish

- **`ctest`** runs the KV-cache check on the tiny model after every build.
- **`--bench`** prints prefill speed, decode speed, and the memory speed that decode implies.
- **`-i`** (interactive mode) keeps the model loaded between prompts.
- **`--info`** (GPU) prints each kernel's registers, shared memory and occupancy.
- **Profiling commands** for Nsight Compute / Nsight Systems are in [HANDS_ON_GPU.md](HANDS_ON_GPU.md) (step by step, with what to read in each report).

---

## Stage 11: Rewriting for readability, and proving nothing changed

**What.** The first version was dense: buffers named `x`, `ln`, `qkv`, `att`, `tmp`; a template struct `Weights<P>` used with three
different pointer types; lambdas, `std::partial_sort`, `std::exchange`, move constructors. It worked, but a newcomer couldn't follow it.
The rewrite: names that say what a buffer holds (`token_vectors_`, `normalized_`, `query_key_value_`, `key_cache_`…), `ModelSizes`
instead of `Config`, one plain `ModelWeights` struct of `const float*` (it works for CPU pointers and GPU pointers alike, so the
template wasn't needed), `MemoryBlock` instead of `Arena`, `forward()` split into four named steps on both CPU and GPU, and plain loops
instead of STL algorithm tricks. UTF-8 handling moved out of the tokenizer into `common/utf8.hpp`.

**Problem 11: a refactor of numeric code can silently change answers.** A swapped argument or a changed loop order still
produces text. **Fix: prove equality before and after.**
- CPU: the old build's outputs were saved first (all 504 scores, greedy text, text with and without the KV cache, seeded random text,
  interactive mode, error messages, tokenizer ids), on three builds: plain, OpenMP, and AVX2 (run under Rosetta). After the rewrite:
  every output byte-identical.
- GPU (no NVIDIA card on the laptop): the kernels were compiled to LLVM IR (the compiler's intermediate code) before and after.
  All 17 GPU functions came out identical once names were normalized. The check itself was tested by planting a tiny math change,
  which it caught in all 4 affected functions.
- The Python exporter re-wrote the test model byte-identical, and the NumPy reference still agrees (7e-7, same top token).

---

## What I'd do next

1. **16-bit or 8-bit weights.** Decode is limited by memory (on the GPU and on the AVX2 CPU), so halving the bytes should nearly
   double tokens/s.
2. **Split-KV attention for decode** (Problem 14), so long contexts use the whole GPU.
3. **A faster prefill matmul:** register tiling (each thread computes several outputs), double buffering, and Tensor Cores with 16-bit data, to close
   the ~7× gap to cuBLAS; and pick the tile size by prompt length (Problem 15).
4. **Batching several prompts.** Each weight read would serve several users, turning decode from memory-bound into math-bound.
5. **An ARM NEON path for `dot_product()`**, so Apple Silicon gets SIMD too.
6. **CUDA Graphs.** Record the ~124 launches once and replay them. Measured ceiling: ~7% (Problem 13).
7. **Paged KV cache** (like vLLM) so many conversations can share GPU memory without reserving 1024 positions each.

---

## What this project shares with seismic visualization software

| In this project | In a seismic viewer |
|---|---|
| 500 MB weights, memory-mapped, pages loaded on demand | multi-GB SEG-Y volumes, mapped or bricked, loaded as the user scrolls |
| decode is limited by memory speed, so move fewer bytes | rendering huge volumes is limited by memory, so bricks, levels of detail, caches |
| upload once, keep data on the GPU, copy back 4 bytes | upload a 3D texture once; moving a slice changes one uniform, not the data |
| a simple version checks every fast version | a CPU reference image checks the GPU renderer |
| arena: allocate once, nothing in the hot loop | no allocation in `paintGL()` / per-frame code |
