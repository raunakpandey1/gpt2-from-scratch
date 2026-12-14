# Interview guide: talking about this project

How to use this file:
1. Learn the **pitches** (section 1) until you can say them without reading.
2. For each technical question, read the answer once, then **close the file and say it in your own words**.
   Interviewers notice memorized paragraphs. They trust someone who explains simply and draws a picture.
3. Every answer ends with likely **follow-ups**. Those are where interviews are won.
4. Fill in **your own numbers** (section 7) after running `--bench` and `--test` on your laptop and on a GPU (Colab is fine).

**Three honesty rules that protect you**
- It's a **personal project**, built to learn inference end to end. Say so. It isn't "production".
- Quote **numbers you measured yourself**, and say on what machine.
- If you don't know, say "I haven't measured that, but here's how I'd find out" and name the tool
  (`--bench`, `perf`, Nsight). That answer scores better than a guess.

---

## 1. The pitches

### 30 seconds
> "I wrote GPT-2 inference from scratch, in C++ for the CPU and in CUDA for the GPU, with no ML libraries.
> It loads the 500 MB of weights with mmap, runs the 12 transformer blocks with a KV cache, and has its own
> tokenizer that matches Hugging Face's. On the CPU I used AVX2, OpenMP and an arena allocator. On the GPU
> I wrote tiled matmul, warp-shuffle reductions and a FlashAttention-style fused attention kernel. The thing
> I'm proudest of is the testing: every fast version is checked against a simple one, down to the
> individual kernel, and the whole model matches a NumPy reference."

### 2 minutes (the walkthrough)
> "The goal was to understand inference properly, so I built every piece myself.
>
> **Loading.** A Python script converts Hugging Face's weights into one binary file: a header, then every
> table in a fixed order, padded to 64 bytes. The C++ maps that file with mmap, so 'loading' 500 MB takes
> milliseconds, and each weight table is just a pointer: file start plus an offset.
>
> **Tokens.** The tokenizer does GPT-2's byte-level BPE. C++ regex can't express GPT-2's split rule, so
> I wrote it by hand, and I tested it against Hugging Face on 16 tricky strings: emoji, Hindi, double spaces. All 16 match.
>
> **The model.** `forward()` does embeddings, 12 blocks of LayerNorm, attention and MLP with residual adds,
> then scores only the last token. Keys and values go into a KV cache, so each new token costs one token of work instead of the whole text again.
>
> **Speed.** I measured first: almost all the time is in one dot product. AVX2 does 8 multiply-adds per
> instruction, OpenMP spreads rows across cores, and all scratch memory comes from one arena allocated at startup.
> Then the key insight: one new token reads all 500 MB of weights but does little math with them, so decode is
> limited by memory bandwidth. My measured ~38 tokens/s on a 2-core machine is exactly 19 GB/s ÷ 500 MB.
>
> **GPU.** Same steps, one kernel each. Everything stays on the GPU, and per token only one id goes up and 4 bytes come back.
> Tiled shared-memory matmul for the prompt, one warp per row for single tokens, and a fused attention kernel
> with online softmax so the score matrix never touches main memory.
>
> **Correctness.** A self-test compares cached and uncached runs (difference: 0), the CPU model matches a NumPy
> model, and `--test` checks every GPU kernel against the CPU version."

### One sentence (if they just say "tell me about your projects")
> "A from-scratch GPT-2 inference engine in C++ and CUDA, where I learned that decode speed is about moving bytes, not doing math."

---

## 2. Part 1 questions: the CPU inference engine

### Q1. What happens, step by step, when I type a prompt?
**Answer.** "The tokenizer turns the text into ids. Prefill: all prompt tokens go through `forward()` in one
call. Each token gets its embedding (token row + position row), passes through 12 blocks, and every block saves
its keys and values in the KV cache. Only the last token's final vector is scored against all 50,257 tokens.
The sampler picks one, I print it, and feed just that one token back in (decode). The loop repeats until the step limit."
- *Follow-up: why only the last token's scores?* "Only it predicts the next token. Scoring the others would be 50,257 dot products each, for nothing."
- *Follow-up: what's 'weight tying'?* "The final scoring reuses the token-embedding table, so there's no second 154 MB table."

### Q2. What is the KV cache and why does it matter?
**Answer.** "In attention, every new token compares itself with the keys of all earlier tokens and blends their
values. Those keys and values never change once computed, so I store them per layer at their position. A new
token then only computes its own k and v and reads the rest. Without it, token 100 recomputes all 100 tokens through
all 12 layers. I measured ~38 tokens/s with the cache vs ~8 without, on a short prompt. The gap grows with length."
- *Follow-up: how much memory?* "12 layers × 2 × 1024 positions × 768 × 4 bytes ≈ 75 MB for a full context."
- *Follow-up: how did you know it was correct?* "`--check` runs the prompt all at once and then one token at a time
  through the cache. The scores must match. The difference is 0, and it runs in ctest on every build."
- *Follow-up: downside?* "Memory grows with length and with the number of users. That's why servers use paged KV caches."

### Q3. Why mmap instead of reading the file?
**Answer.** "Reading copies 500 MB into a buffer before anything runs. mmap makes the file look like memory; the
OS loads 4 KB pages the first time they're touched. Startup is milliseconds, nothing is copied, and the
weights are just pointers into the mapping. It's wrapped in an RAII class: map in the constructor, unmap in the destructor, copying deleted."
- *Follow-up: what's a page fault?* "Touching a page that isn't in RAM yet. The OS pauses the thread, loads it from disk, and continues. Normal, not an error."
- *Follow-up: downsides?* "The first pass is slower while pages load, and an I/O error shows up as a crash
  (SIGBUS) instead of an error code. For a read-only file that's a good trade."
- *Follow-up: can you close the file after mmap?* "Yes. The mapping keeps its own reference, so I close the descriptor immediately."

### Q4. Why an arena allocator?
**Answer.** "Every token needs the same scratch buffers. I reserve one 64-byte-aligned block at startup (~110 MB
including the KV cache) and hand out pieces by moving a bookmark forward. The token loop never calls `new`:
no allocator locks, no fragmentation, and memory use is known up front. 64-byte alignment = one cache line, which also suits AVX loads."
- *Follow-up: what's the catch?* "You can't free one piece alone. Fine here, because everything lives as long as the model."
- *Follow-up: how do you round up to 64?* "I count in floats, and 64 bytes is 16 floats, so `(n + 15) / 16 * 16`. The bit-trick version in bytes is `(used + 63) & ~63`: add 63, then clear the low 6 bits."

### Q5. How did you make the matrix math fast?
**Answer.** "I measured first: nearly all the time is `dot_product()`, inside `linear()`. Three things:
AVX2 + FMA multiplies-and-adds 8 floats per instruction;
OpenMP splits output rows across cores, since they're independent; and cache tiling uses 32 weight rows
(96 KB, fits in L2) for up to 16 tokens before moving on. GELU is applied inside the same loop instead of in a second pass."
- *Follow-up: could the dot product go faster?* "Yes: an FMA takes a few cycles to finish, and with one running total each FMA waits for the previous one. Two or four independent totals let them overlap. But decode is memory-bound, so I kept the simpler single-total version: the CPU is mostly waiting for memory anyway."
- *Follow-up: `schedule(static)` vs `dynamic`?* "Dynamic for both, for different reasons. In attention, later tokens see more history, so the jobs are uneven. In `linear` every row is the same work, so I started with static, but on my M1 thread scaling flattened from 4 to 8 threads: the 4 slow efficiency cores got equal shares and the fast cores waited for them. Dynamic scheduling took 8 threads from 31.7 to 42.8 tokens/s."
- *Follow-up: does tiling help decode?* "No. With one token each weight is used once, so there's nothing to reuse. It helps prefill."

### Q6. "Decode is memory-bound." Prove it.
**Answer.** "Per new token, the model reads every weight once, ~498 MB, and does about one multiply-add per weight.
That's under 1 operation per byte, and a CPU can do far more math per byte than that. So the speed limit is how
fast memory delivers bytes. My machine streams ~19 GB/s, and 19 GB/s ÷ 498 MB ≈ 38 tokens/s, which is exactly what
I measured. The code prints this calculation in `--bench`. So for decode the real fix is fewer bytes: 16-bit or 8-bit weights."
- *Follow-up: and prefill?* "Prefill reuses each weight for every prompt token, so it does much more math per byte. It's compute-bound, and SIMD and threads help it directly."
- *Follow-up: what's a roofline?* "A picture of exactly this: below a certain math-per-byte, memory speed limits you; above it, math speed does."

### Q7. Walk me through attention in your code.
**Answer.** "For each new token and each of 12 heads (64 numbers each): score every earlier token as query·key
divided by √64, softmax the scores into weights that add to 1, and output the weighted blend of their values.
Causal: a token only looks at positions up to its own. Each OpenMP thread has its own score row, so threads never write to the same memory."
- *Follow-up: why divide by √64?* "Dot products of 64 random-ish numbers grow with the length. Dividing keeps scores moderate so softmax doesn't become all-or-nothing."
- *Follow-up: why subtract the max in softmax?* "`exp()` of a big number overflows to infinity. Subtracting the max gives the same answer with every exponent ≤ 0."
- *Follow-up: what was the data race risk?* "If all threads shared one score buffer, they'd overwrite each other. Each thread uses `score_rows + current_thread_index() × context_length`."

### Q8. Why write your own tokenizer, and what was hard?
**Answer.** "To remove the last library dependency and to understand it. GPT-2 splits text with a regex using `\p{L}`
('any letter in any language'), which `std::regex` doesn't support, so I wrote the rule by hand. The tricky part is
spaces: a run of spaces leaves its last space for the next word, because GPT-2 learned words with their leading space.
Then the bytes of each chunk are merged pair by pair in rank order (`merges.hex`), and the result is looked up in `vocab.hex`. A small Python script converts GPT-2's original tokenizer files into plain bytes once, so the C++ needs no JSON reader.
I tested it against Hugging Face on 16 hard strings, including emoji, Hindi, Chinese, tabs and double spaces. All 16 match."
- *Follow-up: why byte-level?* "Any input can be encoded, even emoji or binary, because every byte has a token. Nothing is ever 'unknown'."
- *Follow-up: speed?* "Results are cached per chunk, because common words repeat."

### Q9. How do you know the whole model is correct?
**Answer.** "Three layers of checks. First, a separate 40-line NumPy model in float64 using Hugging Face's own weight layout.
My C++ scores match it to 3e-7 on the test model and about 1e-4 on a full-size model, with the same top token.
Second, `--check` compares cached and uncached runs (difference 0). Third, AddressSanitizer + UBSan runs are clean.
The NumPy model deliberately doesn't use my transposed layout, so if my exporter ever flipped a weight wrongly, the two would disagree."
- *Follow-up: why not just look at the text?* "A wrong transpose still produces fluent-looking text. Only number comparison catches it."

### Q10. What C++ features did you use, and why?
- **RAII** (`MemoryMappedFile`, `MemoryBlock`, `DeviceBuffer`): clean-up can't be forgotten, even when an exception is thrown.
- **Deleted copy constructors**: owners of memory can't be copied, which would cause a double free.
- **Templates** (`matmul_tiled<TILE, GELU>`): the tile size and the GELU on/off are fixed at compile time, so the compiler can unroll loops and remove the GELU branch. (The weight structs are deliberately NOT templates: `ModelWeights` holds plain `const float*` pointers, and the same struct works for the CPU, pointing into the mapped file, and for the GPU, pointing into GPU memory.)
- **Small named functions instead of clever code**: `forward()` reads like a table of contents (`embed_new_tokens`, `attention_part`, `mlp_part`, `score_last_token`); plain loops instead of STL algorithm tricks, so every line can be explained.
- **`std::memcpy`** to read the header safely (casting pointers to misaligned bytes is undefined behavior).
- **Exceptions** for bad files: one clear error message at the top of `main`.
- *Follow-up: where did you avoid exceptions?* "In the hot loop and in CUDA kernels. Errors there are checked with return codes (`CUDA_CHECK`)."

---

## 3. Part 2 questions: the CUDA kernels

### Q11. How is the GPU version organized?
**Answer.** "Same `forward()` as the CPU, but each step is a kernel. The rule is: don't move data. All weights are
uploaded once in one copy. Every buffer and the KV cache are allocated once on the GPU. Per token, one id goes up,
and for greedy decoding the argmax runs on the GPU, so only 4 bytes come back. That's about 124 launches per token."
- *Follow-up: why does the launch count matter?* "Every launch has a fixed cost of a few microseconds, and for a single token many
  kernels finish in microseconds too, so launch overhead is a real share of decode time. That's why nothing is allocated or copied per
  token beyond one id up and 4 bytes back, and why CUDA Graphs (record the launches once, replay them) is my next step."

### Q12. Explain threads, blocks, warps.
**Answer.** "A kernel runs on many threads. Threads are grouped into blocks, which can share fast 'shared memory'
and wait for each other with `__syncthreads()`. Inside a block, every 32 threads form a warp that runs the same
instruction at the same time. Each thread finds its own work from `blockIdx`, `blockDim` and `threadIdx`. For example,
in my embedding kernel, one block per token, and thread `t` handles numbers `t, t+256, t+512`."
- *Follow-up: what's coalescing?* "When the 32 threads of a warp read 32 neighbouring floats, the GPU merges them into a few big memory transactions. Scattered reads cost many transactions. All my kernels arrange neighbouring threads on neighbouring addresses."

### Q13. How does your warp reduction work?
**Answer.** "`__shfl_xor_sync` lets a thread read another lane's register directly. Each lane adds the value of the
lane 16 away, then 8, 4, 2, 1. After 5 steps all 32 lanes hold the total, with no shared memory and no syncs. For a
whole block, each warp reduces itself, lane 0 writes its total to shared memory, and one more warp reduction finishes it.
LayerNorm uses it twice (mean, variance), and argmax uses the same pattern on (value, index) pairs."
- *Follow-up: why the `__syncthreads()` at the start of `block_sum`?* "LayerNorm calls `block_sum` twice in a row. Without it, a fast warp could overwrite `warp_totals[]` while a slow warp is still reading the previous result."

### Q14. Explain your tiled matmul.
**Answer.** "Each block computes a 32×32 patch of the output. It slides along the input dimension: copy a 32×32 tile
of X and of W into shared memory, sync, and each thread does 32 multiply-adds from the fast copies, then sync again
before the next tile. Each value fetched from main memory is reused 32 times, so traffic drops about 32×. Bias and GELU
are applied right before the write."
- *Follow-up: what's the `+1` in `[TILE][TILE+1]`?* "Shared memory has 32 banks. Thread `col_in_tile` reads `weight_tile[col_in_tile][k]`. With rows 32 floats
  long, all 32 threads hit the same bank and wait in line. One padding column shifts each row by one bank, so the reads happen in parallel."
- *Follow-up: why two `__syncthreads()`?* "The first makes sure the tile is fully copied before anyone reads it. The second makes sure everyone is done before the next copy overwrites it."
- *Follow-up: how close to cuBLAS?* "[YOUR NUMBER from `--bench`]. cuBLAS adds register tiling, double buffering and Tensor Cores, which are my next steps."

### Q15. Why a different kernel for a single token?
**Answer.** "With one token, each weight is used exactly once, so tiles have nothing to reuse. The only job is to read
the weights as fast as memory allows. One warp per output row: the 32 lanes read the row side by side, 4 floats
per instruction (`float4`), then a warp sum. It's a memory-streaming kernel, and I judge it by GB/s, not GFLOP/s."
- *Follow-up: why does float4 help?* "Fewer, wider load instructions for the same bytes, so the memory system stays busier."

### Q16. Explain your FlashAttention-style kernel.
**Answer.** "The simple version writes all scores (tokens × tokens × heads) to memory, reads them for softmax, writes them,
and reads them again to blend values: about 50 MB for 1024 tokens. My kernel never stores them. Keys and values stream
through shared memory 32 at a time. Each query keeps a running max `m`, a running sum `l` of exp(score − m), and a
running output `o`. When a new tile has a bigger max, I rescale the old `l` and `o` by exp(m_old − m_new). At the end,
output = o / l. (In my code: `running_max`, `running_sum`, `output_low/high`, `rescale`.) It's mathematically the same as softmax, in one pass. Tiles entirely in a query's future are skipped."
- *Follow-up: why is rescaling correct?* "exp(s − m_old) × exp(m_old − m_new) = exp(s − m_new). The old partial sums get re-based on the new max."
- *Follow-up: how is work split?* "One block per 16 queries of one head. Each warp handles 4 queries. Lane j scores key j of the tile, and lane d owns output numbers d and d+32."
- *Follow-up: how did you test it?* "Against the CPU attention and the naive GPU version, for a fresh prompt, a chunk after cached tokens, and a single decode token."

### Q17. What is occupancy, and did it matter?
**Answer.** "Occupancy is how many warps are active on a multiprocessor compared with the maximum. More warps lets the GPU
hide memory waits by switching between them. It's limited by registers and shared memory per block. `--info` prints it
per kernel. The 32×32 tile uses 1024 threads per block. A 16×16 tile changes the balance, and I compare the two with
`-DMATMUL_TILE=16`. Higher occupancy isn't automatically faster, so I measure."

### Q18. How do you time GPU code?
**Answer.** "With CUDA events, not CPU clocks. Kernel launches return immediately, so a CPU timer only measures 'asking'.
Events are timestamps recorded by the GPU. I also do a warm-up run and average over 20 runs. For deeper analysis I'd use
Nsight Systems for the timeline (gaps between kernels, copies) and Nsight Compute for one kernel (memory throughput, stall reasons)."

### Q19. How do you catch GPU bugs?
**Answer.** "Every CUDA call goes through `CUDA_CHECK`, and every launch is followed by `cudaGetLastError()`. Otherwise a failure
silently leaves garbage and crashes much later. `--test` compares every kernel with the CPU version using random inputs and odd
sizes (37, 771) to hit the edge cases. `compute-sanitizer` finds out-of-bounds accesses and races."

### Q20. What would you do next for speed?
**Answer.** "16-bit or 8-bit weights first, since decode is memory-bound: fewer bytes per token means more tokens per second.
Then CUDA Graphs to replay the ~124 launches with no per-launch overhead, batching several prompts so each weight read
serves several users, and Tensor Cores for the prompt matmul."

---

## 4. Behavioral stories (STAR: Situation, Task, Action, Result)

Keep each story under 2 minutes. End with what you learned.

### Story A: "Tell me about a hard bug / how you made sure something was correct."
- **S:** My C++ GPT-2 could produce fluent text that was still wrong. For example, a flipped weight matrix doesn't crash.
- **T:** I needed proof it computes exactly what GPT-2 computes, not 'looks plausible'.
- **A:** I wrote a separate 40-line NumPy model in float64 that uses Hugging Face's own weight layout, so it shares none of my
  assumptions. Then I added `--dump-logits` to compare all 50,257 scores, plus `--check` for the KV cache, plus `--test` for every GPU kernel.
- **R:** Max difference 3e-7 on the test model, ~1e-4 at full size, same top token. The cache check difference is 0 and runs on every build.
- **Learned:** For numeric code, compare numbers, not output text. Build the simple referee first.

### Story B: "Tell me about a time you were wrong / changed your mind because of data."
- **S:** A common alternative is to store the KV cache per head ("head-major"), and it seemed like it should be friendlier to the CPU cache.
- **T:** Decide whether to change my layout.
- **A:** I implemented it and benchmarked both at a 700-token context, two runs each.
- **R:** No measurable difference (28.4 vs 28.4, 27.9 vs 29.1 tokens/s), so I kept the simpler layout.
- **Learned:** Measure before optimizing. The real limit was memory bandwidth for the weights, not the cache layout.

### Story C: "Tell me about learning something new quickly."
- **S:** I knew C++ but had never written GPU kernels or a tokenizer.
- **T:** Build a working CUDA engine and a tokenizer that matches the official one.
- **A:** I went simplest-first: one-thread-per-number kernels, then reductions, then tiled matmul, then fused attention. I tested each one against my CPU code before moving on. For the tokenizer, I used Hugging Face as the referee from day one.
- **R:** Every kernel passes `--test`, and the tokenizer matches on 16/16 tricky strings.
- **Learned:** Break new territory into steps you can check one at a time.

### Story D: "Tell me about a trade-off you made."
- Choose one: **KV cache** (75 MB of memory for about 4.5× faster decode on a short prompt, more on longer text), **arena** (can't free pieces, but no allocations in the loop),
  **mmap** (instant start, but an I/O error becomes a crash instead of an error code), or **my matmul vs cuBLAS** (mine is
  understandable and fuses bias/GELU; cuBLAS is faster on big matrices, and I kept it as a switch to compare).
- Structure: the options → what I measured or reasoned → what I chose → when I'd choose differently.

### Story E: "What would you do differently?"
- "I'd set up the automated tests even earlier, from the first kernel. And I'd profile with Nsight before writing the fused attention,
  to confirm it was the bottleneck at my sequence lengths. For short prompts, the matmuls dominate."

### Story F: "Tell me about working with others." (solo project, so bridge to real teamwork)
- "This was solo, so I treated the tests as my reviewer. Every change had to pass `ctest`, `--check` and the NumPy comparison. At TCS and
  Classavo I worked in teams with code reviews, and I wrote this project so another person could read it: every file has a short explanation at the top."

### Story G: "Tell me about a performance problem you diagnosed." (this one happened to you, with your own numbers)
- **S:** On my M1 MacBook Air, decode ran at about 32 tokens/s with 8 threads.
- **T:** Find out what limited it: memory or math?
- **A:** I ran a thread-scaling experiment with `OMP_NUM_THREADS` = 1, 2, 4, 8. Speed nearly doubled from 1 to 2 to 4 threads, so it was
  compute-bound (implied bandwidth only ~16 of ~68 GB/s). But 4 → 8 threads gave **nothing**. The M1 has 4 performance cores and 4 slower
  efficiency cores, and my matmul used `schedule(static)`, which gives every thread an equal share, so the fast cores sat idle waiting for
  the slow ones. I changed it to `schedule(dynamic)`, where threads grab the next tile when they finish.
- **R:** 8 threads went from 31.7 to **42.8 tokens/s, +35%**. The output stayed bit-identical (the KV-cache test, the NumPy check and a
  before/after comparison all agree), because scheduling changes which core computes a tile, not how it's computed.
- **Learned:** Measure scaling, not just speed. A flat line in a scaling curve tells you exactly where to look, and the
  "obvious" choice (equal work → static) depends on the hardware being uniform.

### Story H: "Tell me about improving code quality / a refactor."
- **S:** The engine worked, but it was written in dense, "clever" C++: single-letter buffers (`x`, `ln`, `qkv`, `att`), a template
  struct for the weights, lambdas, STL algorithm tricks. Someone new could not follow it, and neither could I explain every line quickly.
- **T:** Make it readable for a C++ beginner WITHOUT changing a single output number. In numeric code a refactor can silently change results.
- **A:** First I built a before/after harness: the old build's outputs (scores, greedy text, seeded random text, interactive mode,
  error messages, tokenizer ids) saved on three builds: plain, OpenMP and AVX2. Then I renamed everything for meaning
  (`token_vectors_`, `query_key_value_`, `key_cache_`…), replaced the `Weights<P>` template with one plain struct of pointers,
  split `forward()` into `embed_new_tokens`, `attention_part`, `mlp_part`, `score_last_token`, and swapped STL tricks for plain loops.
  For the GPU code, which I couldn't run on my laptop, I compiled the kernels to LLVM IR before and after and checked that all 17 GPU
  functions were identical, and I tested that check by planting a tiny change and watching it get caught.
- **R:** Every output byte-identical on all three builds, ASan clean, all 17 GPU kernels identical in IR. The code now reads top-down.
- **Learned:** Readability is a feature, and a refactor is only safe when you have a way to prove nothing changed.

---

## 5. Trap questions and safe answers

**"Have you used this in production?"**
> "No. It's a personal project to learn inference end to end. My production experience is Java at TCS and Python at Classavo.
> But the techniques here, like RAII, mmap, avoiding allocation in hot loops, measuring before optimizing, and testing against a reference, are the same ones I'd use in production C++."

**"What did you learn from? Did you follow a tutorial?"**
> Answer truthfully about what you learned from (papers, documentation, courses), then show what is yours: "The design and the code are
> mine: the binary weight format and mmap loader, the arena, the hand-written tokenizer that matches Hugging Face, the cache-blocked
> SIMD/OpenMP math, the fused attention kernel, and the test suite. Pick any function and I'll walk you through it."

**"Did you use AI tools (ChatGPT, Copilot, Claude) to build this?"**
> Answer truthfully. If you did: "Yes, as a pair programmer, the way I'd use it at work. But I designed the tests that prove each
> part right, I refactored it until I could explain every line, and I measured the numbers myself. Pick any function and I'll walk you through it."
> This answer survives 15 minutes of follow-ups; an answer that hides it usually doesn't.

**"What tokens per second do you get on a GPU?"
> Give YOUR measured number from section 7, the GPU name, and whether it's greedy. If you haven't run it: "I tested correctness
> kernel by kernel; I'd quote the throughput from `--bench` on the specific GPU, because it depends heavily on memory bandwidth."

**"Why not just use PyTorch / llama.cpp?"**
> "For a product I would. The point was to understand what those libraries do, so I could reason about performance, and this role needs that kind of low-level C++/GPU understanding."

**"Is it float16?"**
> "No, float32 everywhere, to keep it simple and exact. Going to 16-bit would be my first optimization, since decode is memory-bound."

**"What's the time complexity of generating N tokens?"**
> "With the KV cache, each new token's attention is linear in the current length, so roughly N² over the whole generation for attention,
> but the matmuls are constant per token and dominate at GPT-2's lengths. Without the cache, every token recomputes the whole text, which is about N² for the matmuls too."

---

## 6. Linking it to the Viridien role (graphical software, C++, Qt, OpenGL, seismic data)

Use one of these when they ask "why are you a fit?" or "how does this relate to our work?":
- **Big data, small memory:** "I memory-mapped 500 MB of weights and loaded pages on demand. Seismic volumes are the same problem at a bigger scale: map or brick the data, load what the user is looking at."
- **Bandwidth thinking:** "My decode speed was set by memory, not math. Rendering big volumes is the same: you win by moving fewer bytes (bricks, levels of detail, caching)."
- **Keep data on the GPU:** "I upload once and copy back 4 bytes per token. In a viewer, you upload a 3D texture once, and moving a slice changes a uniform, not the data."
- **Hot-loop discipline:** "No allocations per token. In Qt/OpenGL, that's no allocations in `paintGL()`."
- **Testing numeric code:** "A simple reference checks every fast version. For rendering, a CPU reference image checks the GPU shader."

---

## 7. Your numbers (fill in before the interview)

Run these and write the results here. Say the machine name when you quote them.

| Measurement | Command | My laptop (CPU: ____) | GPU (____ , e.g. Colab T4) |
|---|---|---|---|
| Prefill speed (tokens/s) | `--bench` | | |
| Decode speed with KV cache (tokens/s) | `--bench` | | |
| Decode speed without KV cache | `--bench --no-kv-cache` | | |
| Memory bandwidth implied (GB/s) | printed by `--bench` | | |
| My matmul vs cuBLAS (n = 1024) | `gpt2_cuda --bench` | — | |
| Flash vs naive attention (1024 tokens) | `gpt2_cuda --bench` | — | |
| All kernel tests pass? | `gpt2_cuda --test --model models/gpt2_124M.bin` | — | |
| NumPy comparison | `reference_numpy.py --logits` | PASS, max diff ____ | |

Reference values from a 2-core cloud machine (GPT-2 124M-shaped weights, 10-token prompt): ~38 tokens/s decode with the cache,
~8.4 without, ~19 GB/s implied. On this Mac (M1, 8 threads, scalar, 124M-shaped weights): ~40 tokens/s with the cache (~30 on a cold
first run), ~2.2 without, ~20 GB/s implied, far below the M1's ~68 GB/s, so compute-limited without AVX2. Yours will differ. Use yours.
The full step-by-step runs, with fill-in tables, are in [HANDS_ON_CPU.md](HANDS_ON_CPU.md) and [HANDS_ON_GPU.md](HANDS_ON_GPU.md).

---

## 8. Last-minute cheat sheet

- 124M parameters ≈ 498 MB in float32. 12 layers, 12 heads × 64 = 768 wide, 1024 max tokens, 50,257 tokens in the vocab.
- KV cache, full context: 75.5 MB. Arena: ~110 MB.
- Decode = memory-bound (≈ bandwidth ÷ 498 MB). Prefill = compute-bound.
- CPU: mmap, arena, AVX2 FMA (8 floats per instruction), OpenMP dynamic scheduling (+35% at 8 threads on M1's mixed cores), 32×16 cache tiles, GELU fused.
- GPU: upload once, ~124 launches per token, 4 bytes back; coalescing; warp shuffle (5 steps); tiled matmul with `+1` padding; warp-per-row GEMV with float4; online softmax (m, l, o, rescale by exp(m_old − m_new)).
- Tests: NumPy referee (3e-7), `--check` (0), tokenizer 16/16, ASan clean, `--test` every kernel.
- Next steps: fp16/int8 weights, CUDA Graphs, batching, Tensor Cores, paged KV cache.
