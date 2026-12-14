# Hands-on: build, test, measure and profile the GPU engine yourself (Linux + NVIDIA GPU)

Do [HANDS_ON_CPU.md](HANDS_ON_CPU.md) first: same ideas, simpler machine. Here every step again says **what it does**,
**what you should see**, and **what to say**. Results go in the table at the end (and BEHAVIORAL.md §7).
None of these commands has been run on a GPU yet; they follow the README's documented path.
If something differs, that's a real "problem I hit" story: write down what you saw and what you changed.

---

## The quick way: run everything with one script
```bash
bash scripts/run_gpu_suite.sh
```
It runs steps 2–11 below one after another (about 20–40 minutes) and saves every output in `gpu_results/`:
`SUMMARY.txt` (the key lines), `ALL_RESULTS.txt` (everything), and one file per step. A failing step is recorded and the
script carries on. Experiments that need a code change (no `+1` padding, no cache blocking) run on a temporary copy, so
the project itself is never modified. It also measures this machine's CPU memory bandwidth with `tests/memory_bandwidth.cpp`,
for the "memory-bandwidth bound" comparison. The steps below explain what each part does and how to read it.

---

## Step 1. Get the code onto the GPU machine
Either push the repo to a private GitHub repo and `git clone` it there, or copy it:
```bash
# on the Mac (skips the big generated folders listed in .gitignore):
cd ~/Desktop/hackathon2026 && zip -r gpt2-from-scratch.zip gpt2-from-scratch -x "*/build*" "*/.venv/*" "*/models/gpt2_124M.bin"
scp gpt2-from-scratch.zip you@gpu-machine:~/
# on the GPU machine:
unzip gpt2-from-scratch.zip && cd gpt2-from-scratch
```

## Step 2. Check the machine
```bash
nvidia-smi                                                   # GPU name, driver version, memory, current usage
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
nvcc --version                                               # CUDA compiler, needs 11.8 or newer
cmake --version                                              # 3.18+ (3.24+ lets CMake detect your GPU automatically)
lscpu | grep -i -E "model name|avx2|^CPU\(s\)"               # the CPU: does it have AVX2? how many cores?
```
Look up your GPU's **memory bandwidth** on its spec sheet (e.g. T4 ≈ 320 GB/s, RTX 3090 ≈ 936 GB/s, A100 ≈ 1,555 GB/s). You need it in step 8.

## Step 3. Build (CPU and GPU engines together)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```
- **You should see** `CUDA engine: ON (architectures: native)` (or `75 86` with CMake older than 3.24), then
  `build/gpt2_cpu`, `build/gpt2_cuda`, `build/tokenize`, and `100% tests passed`.
- Older CMake and a GPU that isn't Turing/Ampere? Add `-DCMAKE_CUDA_ARCHITECTURES=89` (use your `compute_cap` without the dot).
- No OpenMP warning on Linux: g++ has it built in.

## Step 4. Weights (same as on the Mac)
```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install numpy safetensors huggingface_hub tokenizers
python scripts/export_gpt2.py --out models
```

## Step 5. Test every kernel against the CPU code
```bash
./build/gpt2_cuda --test                                   # kernels only (random inputs, odd sizes)
./build/gpt2_cuda --test --model models/gpt2_124M.bin      # + the whole model, GPU vs CPU
./build/gpt2_cuda --test --model models/gpt2_124M.bin --attention naive
./build/gpt2_cuda --test --model models/gpt2_124M.bin --matmul cublas
compute-sanitizer ./build/gpt2_cuda --test                 # GPU memory checker: out-of-bounds, misaligned accesses
```
**You should see** a `PASS` line per kernel: `layer_norm (5 x 768)`, five `matmul_tiled` / `gemv_warp` cases (odd sizes 37, 771 test the edges),
`flash attention` and `naive attention` for a fresh prompt, a chunk after 30 cached tokens and a single decode token, `argmax (50257)`,
then the end-to-end lines, and `[test] ALL PASSED`. compute-sanitizer should end with `ERROR SUMMARY: 0 errors`.
- **Say:** "Every GPU kernel is tested against my CPU implementation with random inputs and awkward sizes, then the whole model
  GPU-vs-CPU, including one decode step through both KV caches. compute-sanitizer is clean."

## Step 6. Real text on the GPU
```bash
./build/gpt2_cuda --prompt "The meaning of life is" --steps 40
./build/gpt2_cpu  --prompt "The meaning of life is" --steps 40       # compare with the CPU
```
The greedy text should match the CPU's, at least for many tokens. (GPU math adds numbers in a different order; if two tokens have almost
equal scores, the choice can flip late in the text. The `--test` tolerances are what prove correctness.)

## Step 7. Occupancy (`--info`), and 32×32 vs 16×16 tiles
```bash
./build/gpt2_cuda --info
cmake -S . -B build16 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS="-DMATMUL_TILE=16" && cmake --build build16 -j
./build/gpt2_cuda   --bench 2>&1 | grep -A9 "linear layer"
./build16/gpt2_cuda --bench 2>&1 | grep -A9 "linear layer"
```
- `--info` prints, per kernel: threads per block, **registers** per thread, **shared memory** per block, how many blocks fit on one SM,
  and the resulting **occupancy** %.
- Compare the `tiled` lines (n = 64, 256, 1024) between the two builds.
- **Say:** "Occupancy is active warps over the maximum per SM, limited by registers and shared memory. I compared 32×32 and 16×16 tiles:
  [your result]. Higher occupancy isn't automatically faster, so I measured."

## Step 8. Speed: the whole model, my kernels vs cuBLAS, fused vs naive attention
```bash
./build/gpt2_cuda --bench                       # model decode speed, then single-kernel benchmarks
./build/gpt2_cuda --bench --matmul cublas       # the whole model on cuBLAS matmuls
./build/gpt2_cuda --bench --attention naive     # the whole model with 3-kernel attention
./build/gpt2_cuda --bench --no-kv-cache         # without the KV cache
```
- The first lines: prefill time, decode tokens/s, and the GB/s it implies (tokens/s × 498 MB).
- `[bench] linear layer`: for n = 1, 64, 256, 1024 tokens, my kernel (`gemv` / `tiled`) vs `cuBLAS`, in ms and GFLOP/s (GB/s for gemv).
- `[bench] attention for a 1024-token prompt`: `flash` vs `naive (50.3 MB score matrix)`.
- **Read it like this:**
  - `gemv` GB/s close to the spec-sheet bandwidth = the decode matmul is memory-bound and doing its job.
  - Whole-model decode GB/s below the gemv number: the small kernels (LayerNorm, attention, residual adds) and the short gaps between
    launches add time. Step 10 (Nsight Systems) measures how much: on an RTX 2080 Ti the GPU was busy 93% of each decode step, so the
    gaps cost only ~7%, and CUDA Graphs could gain at most that.
  - `tiled` vs `cuBLAS` at n = 1024: the gap is register tiling, double buffering and Tensor Cores, which cuBLAS has and mine doesn't.

## Step 9. Nsight Compute: why each kernel is as fast as it is
Nsight Compute (`ncu`) re-runs chosen kernels many times while reading the GPU's hardware counters.
```bash
ncu --version
ncu --set full -k regex:"gemv_warp|matmul_tiled|flash_attention_kernel" --launch-count 12 -o gpt2_kernels \
    ./build/gpt2_cuda --prompt "The meaning of life is" --steps 3
ncu --import gpt2_kernels.ncu-rep --page details > ncu_report.txt     # text version; or open the .ncu-rep in the Nsight Compute GUI
```
If it says `ERR_NVGPUCTRPERM`, the driver only lets admins read counters (the driver setting `RmProfilingAdminOnly: 1`): run the same
command with `sudo`, or ask the machine's admin to allow profiling for your user. Without that, `ncu` records nothing: use Nsight
Systems (step 10) and the bandwidth arithmetic instead.

**What to read, per kernel** (section names as they appear in the report):
| Section | Line to look at | What it tells you |
|---|---|---|
| GPU Speed Of Light Throughput | `Memory Throughput [%]`, `DRAM Throughput [%]`, `Compute (SM) Throughput [%]` | Which wall the kernel is near. `gemv_warp` should be high on memory, low on compute = memory-bound. |
| Occupancy | `Theoretical Occupancy`, `Achieved Occupancy`, `Block Limit Registers`, `Block Limit Shared Mem` | What limits how many warps run at once |
| Warp State Statistics | the top stall reasons | `Long Scoreboard` = waiting for global memory; `Barrier` = waiting at `__syncthreads()` |
| Memory Workload Analysis | L1/L2 hit rates, shared-memory bank conflicts | Whether tiling and the `+1` padding work |

Quick numbers only (faster than `--set full`):
```bash
ncu -k regex:"gemv_warp|matmul_tiled" --launch-count 6 --metrics \
dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
    ./build/gpt2_cuda --prompt "The meaning of life is" --steps 3
```
**Optional, but a great story: measure Problem 9 (bank conflicts) yourself.** In a copy of the repo, change
`weight_tile[TILE][TILE + 1]` to `weight_tile[TILE][TILE]` in `cuda/matmul.cuh`, rebuild, and run the metrics command on both builds:
the `bank_conflicts` count jumps without the padding. Then you can say "I measured it with Nsight Compute: X conflicts vs ~0".

**Say:** "In Nsight Compute, gemv_warp reached __% of DRAM throughput, so decode matmuls are memory-bound; matmul_tiled's top stall was
__; occupancy was limited by __."

## Step 10. Nsight Systems: the timeline (launch gaps, copies)
```bash
nsys profile -o gpt2_timeline --stats=true ./build/gpt2_cuda --prompt "The meaning of life is" --steps 20
```
- The printed `cuda_gpu_kern_sum` table: total GPU time per kernel. Which kernel dominates decode? (expect `gemv_warp`)
- `cuda_api_sum`: how many `cudaMemcpy` calls. Expect about 2 per token (token id up, chosen id back) plus the one big weight upload.
- Open `gpt2_timeline.nsys-rep` in the Nsight Systems GUI: zoom into one token and look at the gaps between kernels.
- **Say:** "Nsight Systems showed ~124 launches and only 2 tiny copies per token; the gaps between short kernels are why CUDA Graphs is next."

## Step 11. The CPU engine with AVX2 on this machine (finishes Bullet 1's bandwidth claim)
```bash
./build/gpt2_cpu --bench 2>&1 | grep -E "load|decode"           # [load] should say AVX2+FMA
for t in 1 2 4 8 16; do echo "threads=$t"; OMP_NUM_THREADS=$t ./build/gpt2_cpu --bench 2>&1 | grep "decode :"; done
```
- Look for the point where **more threads stop helping**: that's the memory wall. tokens/s × 0.498 GB at that point should be close to
  this machine's memory bandwidth (find it from the CPU's spec: channels × speed, e.g. dual-channel DDR4-3200 ≈ 51 GB/s).
- **Say:** "With AVX2, decode scaled until about N threads, then flattened at ~X GB/s, which is the memory bandwidth: memory-bound at batch size 1."

---

## Your GPU numbers (copy into BEHAVIORAL.md §7)

| Measurement | Command | Result (GPU: ________ , CPU: ________) |
|---|---|---|
| All kernel tests | step 5 | ALL PASSED? ____ |
| compute-sanitizer | step 5 | ____ errors |
| Decode tok/s (flash, my matmul) | `--bench` | ____ tok/s → ____ GB/s of ____ GB/s spec |
| Decode tok/s, cuBLAS / naive attention / no KV cache | step 8 | ____ / ____ / ____ |
| gemv (n=1) GB/s | `--bench` | ____ GB/s |
| tiled vs cuBLAS at n=1024 | `--bench` | ____ vs ____ GFLOP/s |
| flash vs naive attention, 1024 tokens | `--bench` | ____ ms vs ____ ms |
| Occupancy matmul_tiled<32> / <16>, flash | `--info` | ____ % / ____ % / ____ % |
| 32×32 vs 16×16 tiles at n=1024 | step 7 | ____ ms vs ____ ms |
| ncu: gemv_warp DRAM throughput | step 9 | ____ % |
| ncu: top stall reason, matmul_tiled | step 9 | ________ |
| Bank conflicts with / without padding (optional) | step 9 | ____ vs ____ |
| CPU AVX2: decode tok/s, threads where it flattens | step 11 | ____ tok/s, ____ threads, ____ GB/s |
