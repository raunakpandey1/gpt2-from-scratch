#!/usr/bin/env bash
# run_gpu_suite.sh: run EVERY build, test, benchmark and profile on a Linux machine with an NVIDIA GPU,
# and save all output in gpu_results/. Nothing in the project is modified (experiments that need a
# code change are done on a temporary copy).
#
#   bash scripts/run_gpu_suite.sh            # from the project folder; takes roughly 20-40 minutes
#
# Results:
#   gpu_results/SUMMARY.txt       the key lines only (short: paste this first)
#   gpu_results/ALL_RESULTS.txt   everything, step by step
#   gpu_results/NN_name.txt       one file per step
# A failing step is recorded and the script carries on with the next one.

set -u
cd "$(dirname "$0")/.."
PROJECT=$(pwd)
RESULTS="$PROJECT/gpu_results"
mkdir -p "$RESULTS"
rm -f "$RESULTS"/*.txt
ALL="$RESULTS/ALL_RESULTS.txt"
PROMPT="The meaning of life is"
TMPD=$(mktemp -d)   # private scratch folder for this run (so no leftover files from earlier runs are compared)

# CUDA tools are often installed in /usr/local/cuda but not on the PATH.
if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then export PATH="/usr/local/cuda/bin:$PATH"; fi
CPUS=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
have() { command -v "$1" >/dev/null 2>&1; }
TIMEOUT=""; if have timeout; then TIMEOUT="timeout"; fi

# step "NN_name" "description" "command"  -> runs the command, saves its output, records the exit code.
step() {
    local name=$1 description=$2 command=$3 file="$RESULTS/$1.txt"
    {
        echo "=================================================================="
        echo "== $name: $description"
        echo "== \$ $command"
        echo "=================================================================="
        echo "---- output ----"
    } | tee -a "$ALL" > "$file"
    local start=$(date +%s)
    bash -c "$command" >> "$file" 2>&1
    local code=$?
    echo "-- exit code $code, $(( $(date +%s) - start )) s" >> "$file"
    sed '1,/^---- output ----$/d' "$file" >> "$ALL"
    echo "" >> "$ALL"
    printf "%-34s exit %-3s %s\n" "$name" "$code" "$description"
}

echo "Writing results to $RESULTS"

# ---------------------------------------------------------------- 1. the machine
step 01_machine "OS, GPU, CUDA, compilers, CPU" "
uname -a; cat /etc/os-release 2>/dev/null | head -3
echo; nvidia-smi
echo; nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.memory,driver_version --format=csv
echo; nvcc --version; echo; cmake --version | head -1; g++ --version | head -1; python3 --version
echo; lscpu | grep -i -E 'model name|^cpu\\(s\\)|thread\\(s\\) per core|socket|l2 cache|l3 cache'
echo -n 'AVX2: '; grep -q -m1 avx2 /proc/cpuinfo && echo yes || echo NO
echo -n 'FMA:  '; grep -q -m1 ' fma' /proc/cpuinfo && echo yes || echo NO
echo; free -g
echo; for t in ncu nsys compute-sanitizer; do echo -n \"\$t: \"; command -v \$t || echo 'NOT FOUND'; done"

# ---------------------------------------------------------------- 2. build
step 02_build "configure + build CPU and CUDA engines" "
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j $CPUS
ls -la build/gpt2_* build/tokenize"
step 03_ctest "ctest (KV-cache consistency)" "ctest --test-dir build"

if [ ! -x build/gpt2_cuda ]; then
    echo "!! build/gpt2_cuda was not built (see gpu_results/02_build.txt). GPU steps will be skipped."
fi

# ---------------------------------------------------------------- 3. weights (download once)
step 04_weights "Python env + export real GPT-2 weights" "
if [ -f models/gpt2_124M.bin ]; then echo 'models/gpt2_124M.bin already exists'; ls -la models/gpt2_124M.bin; exit 0; fi
python3 -m venv .venv && . .venv/bin/activate && python -m pip install -q numpy safetensors huggingface_hub tokenizers &&
python scripts/export_gpt2.py --out models"
VENV=". .venv/bin/activate 2>/dev/null || true"

# ---------------------------------------------------------------- 4. CPU correctness on this machine
step 05_cpu_numpy_check "C++ scores vs NumPy reference" "
./build/gpt2_cpu --ids 464,3616,286,1204,318 --dump-logits $TMPD/cpu_logits.bin && $VENV && python scripts/reference_numpy.py --ids 464,3616,286,1204,318 --logits $TMPD/cpu_logits.bin"
step 06_tokenizer_test "C++ tokenizer vs Hugging Face" "$VENV && python scripts/test_tokenizer.py --bin build/tokenize --dir models"

# a 400-token prompt (random token ids), for the long-prefill measurements below
IDS=$(python3 -c "import random; random.seed(1); print(','.join(str(random.randrange(50000)) for _ in range(400)))")

# ---------------------------------------------------------------- 5. GPU correctness
if [ -x build/gpt2_cuda ]; then
step 07_gpu_test_kernels "every GPU kernel vs the CPU code" "./build/gpt2_cuda --test --model /nonexistent"
step 08_gpu_test_model "whole model GPU vs CPU (flash attention, my matmul)" "./build/gpt2_cuda --test --model models/gpt2_124M.bin"
step 09_gpu_test_naive "whole model GPU vs CPU (naive attention)" "./build/gpt2_cuda --test --model models/gpt2_124M.bin --attention naive"
step 10_gpu_test_cublas "whole model GPU vs CPU (cuBLAS matmul)" "./build/gpt2_cuda --test --model models/gpt2_124M.bin --matmul cublas"
step 11_sanitizer_memcheck "compute-sanitizer memcheck on the kernel tests" "$TIMEOUT ${TIMEOUT:+1800} compute-sanitizer --tool memcheck ./build/gpt2_cuda --test --model /nonexistent | tail -25"
step 12_sanitizer_racecheck "compute-sanitizer racecheck (shared-memory races)" "$TIMEOUT ${TIMEOUT:+1800} compute-sanitizer --tool racecheck ./build/gpt2_cuda --test --model /nonexistent | tail -25"
step 13_text_gpu_vs_cpu "greedy text: GPU vs CPU" "
./build/gpt2_cuda --prompt '$PROMPT' --steps 40 2>/dev/null > $TMPD/gpu_text.txt
./build/gpt2_cpu  --prompt '$PROMPT' --steps 40 2>/dev/null > $TMPD/cpu_text.txt
echo '--- GPU:'; cat $TMPD/gpu_text.txt; echo '--- CPU:'; cat $TMPD/cpu_text.txt
cmp -s $TMPD/gpu_text.txt $TMPD/cpu_text.txt && echo 'IDENTICAL TEXT' || echo 'TEXT DIFFERS (see above)'"

# ---------------------------------------------------------------- 6. GPU speed
step 14_gpu_bench "model + single-kernel benchmarks (warm-up run first)" "
./build/gpt2_cuda --prompt '$PROMPT' --steps 40 --bench > /dev/null 2>&1
./build/gpt2_cuda --prompt '$PROMPT' --steps 40 --bench"
step 15_gpu_bench_cublas "whole model on cuBLAS" "./build/gpt2_cuda --prompt '$PROMPT' --steps 40 --bench --matmul cublas 2>&1 | grep -E 'load|bench\\] (prefill|decode)'"
step 16_gpu_bench_naive "whole model with naive attention" "./build/gpt2_cuda --prompt '$PROMPT' --steps 40 --bench --attention naive 2>&1 | grep -E 'load|bench\\] (prefill|decode)'"
step 17_gpu_bench_nokv "whole model without KV cache" "./build/gpt2_cuda --prompt '$PROMPT' --steps 40 --bench --no-kv-cache 2>&1 | grep -E 'load|bench\\] (prefill|decode)'"
step 18_gpu_long_prefill "400-token prefill (tiled matmul + flash attention at size)" "
for m in mine cublas; do for a in flash naive; do echo \"matmul=\$m attention=\$a:\"; ./build/gpt2_cuda --ids $IDS --steps 40 --bench --matmul \$m --attention \$a 2>&1 | grep -E 'bench\\] (prefill|decode)'; done; done"

# ---------------------------------------------------------------- 7. occupancy, tile size
step 19_gpu_info "GPU facts + occupancy per kernel" "./build/gpt2_cuda --info"
step 20_tile16 "rebuild with 16x16 tiles: occupancy + matmul speed" "
cmake -S . -B build16 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-DMATMUL_TILE=16 > /dev/null && cmake --build build16 -j $CPUS --target gpt2_cuda > /dev/null && echo built &&
./build16/gpt2_cuda --info | grep -E 'matmul_tiled' &&
echo '--- TILE=32:' && ./build/gpt2_cuda --prompt '$PROMPT' --steps 5 --bench 2>&1 | grep -A9 'linear layer' &&
echo '--- TILE=16:' && ./build16/gpt2_cuda --prompt '$PROMPT' --steps 5 --bench 2>&1 | grep -A9 'linear layer'"

# ---------------------------------------------------------------- 8. Nsight Compute + Nsight Systems
NCU_SECTIONS="--section SpeedOfLight --section Occupancy --section LaunchStats --section WarpStateStats --section MemoryWorkloadAnalysis"
NCU_METRICS="gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
# ncu needs permission to read GPU counters; if it's refused, try again with sudo (no password prompt).
ncu_run() { local out; out=$(ncu "$@" 2>&1); if echo "$out" | grep -q ERR_NVGPUCTRPERM && sudo -n true 2>/dev/null; then out=$(sudo -n "$(command -v ncu)" "$@" 2>&1); fi; echo "$out"; }
export -f ncu_run
if have ncu; then
step 21_ncu_gemv "Nsight Compute: gemv_warp (decode matmul)" "ncu_run $NCU_SECTIONS -k regex:gemv_warp --launch-skip 4 --launch-count 3 ./build/gpt2_cuda --prompt '$PROMPT' --steps 3"
step 22_ncu_tiled "Nsight Compute: matmul_tiled (400-token prefill)" "ncu_run $NCU_SECTIONS -k regex:matmul_tiled --launch-count 4 ./build/gpt2_cuda --ids $IDS --steps 2"
step 23_ncu_flash "Nsight Compute: flash_attention_kernel (400-token prefill)" "ncu_run $NCU_SECTIONS -k regex:flash_attention --launch-count 2 ./build/gpt2_cuda --ids $IDS --steps 2"
step 24_ncu_metrics "Nsight Compute: key numbers for all 3 kernels" "
echo '--- decode (gemv_warp, flash 1 token):'; ncu_run --metrics $NCU_METRICS -k regex:'gemv_warp|flash_attention' --launch-skip 70 --launch-count 6 ./build/gpt2_cuda --prompt '$PROMPT' --steps 3
echo '--- prefill 400 tokens (matmul_tiled, flash):'; ncu_run --metrics $NCU_METRICS -k regex:'matmul_tiled|flash_attention' --launch-count 6 ./build/gpt2_cuda --ids $IDS --steps 2"
step 25_ncu_bank_conflicts "experiment: matmul_tiled WITHOUT the +1 padding (temporary copy)" "
rm -rf $TMPD/gpt2_nopad && cp -r '$PROJECT' $TMPD/gpt2_nopad && cd $TMPD/gpt2_nopad && rm -rf build build16 build-* &&
sed -i 's/__shared__ float weight_tile\\[TILE\\]\\[TILE + 1\\];/__shared__ float weight_tile[TILE][TILE];/; s/__shared__ float input_tile\\[TILE\\]\\[TILE + 1\\];/__shared__ float input_tile[TILE][TILE];/' cuda/matmul.cuh &&
grep -n '__shared__ float' cuda/matmul.cuh | head -2 &&
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build build -j $CPUS --target gpt2_cuda > /dev/null && echo built &&
echo '--- WITH padding (the real code):' && cd '$PROJECT' && ncu_run --metrics $NCU_METRICS -k regex:matmul_tiled --launch-count 3 ./build/gpt2_cuda --ids $IDS --steps 2 &&
echo '--- WITHOUT padding:' && cd $TMPD/gpt2_nopad && ncu_run --metrics $NCU_METRICS -k regex:matmul_tiled --launch-count 3 ./build/gpt2_cuda --ids $IDS --steps 2"
else
echo "!! ncu (Nsight Compute) not found: steps 21-25 skipped"
fi
if have nsys; then
step 26_nsys "Nsight Systems timeline: kernels, launches, copies" "
nsys profile -o '$RESULTS/nsys_timeline' --force-overwrite true --stats=true ./build/gpt2_cuda --prompt '$PROMPT' --steps 20 2>&1 | grep -v '^\\s*\$' | head -120"
else
echo "!! nsys (Nsight Systems) not found: step 26 skipped"
fi
fi   # end of GPU steps

# ---------------------------------------------------------------- 9. the CPU engine on this machine (AVX2)
step 27_cpu_bench "CPU engine: KV cache vs none (warm-up run first)" "
./build/gpt2_cpu --prompt '$PROMPT' --steps 40 --bench > /dev/null 2>&1
./build/gpt2_cpu --prompt '$PROMPT' --steps 40 --bench
./build/gpt2_cpu --prompt '$PROMPT' --steps 40 --bench --no-kv-cache 2>&1 | grep -E 'bench\\] decode'"
THREADS=""   # 1, 2, 4, 8, ... up to the number of CPUs, plus the exact CPU count
for t in 1 2 4 8 16 32 64 128 256; do [ $t -lt $CPUS ] && THREADS="$THREADS $t"; done; THREADS="$THREADS $CPUS"
step 28_cpu_thread_scaling "CPU decode speed vs number of threads" "
for t in $THREADS; do echo -n \"threads=\$t  \"; OMP_NUM_THREADS=\$t ./build/gpt2_cpu --prompt '$PROMPT' --steps 40 --bench 2>&1 | grep 'decode :'; done"
step 29_memory_bandwidth "this machine's CPU memory read bandwidth" "
g++ -O3 -march=native -fopenmp tests/memory_bandwidth.cpp -o $TMPD/memory_bandwidth &&
for t in $THREADS; do OMP_NUM_THREADS=\$t $TMPD/memory_bandwidth 1024; done"
step 30_cpu_blocking "experiment: cache-blocked vs unblocked GEMM, 400-token prefill (temporary copy)" "
rm -rf $TMPD/gpt2_noblock && mkdir -p $TMPD/gpt2_noblock && cp -r '$PROJECT/common' '$PROJECT/cpu' $TMPD/gpt2_noblock/ &&
python3 - <<'PY'
p = '$TMPD/gpt2_noblock/common/cpu_math.hpp'
s = open(p).read()
anchor = 'size_t num_tokens, size_t out_size, size_t in_size, bool apply_gelu = false) {\n'
assert s.count(anchor) == 1
block = '''#ifdef NO_CACHE_BLOCKING
    for (size_t token = 0; token < num_tokens; ++token) {
#pragma omp parallel for schedule(dynamic, 32)
        for (size_t out = 0; out < out_size; ++out) {
            float value = (bias != nullptr ? bias[out] : 0.0f) + dot_product(input + token * in_size, weight + out * in_size, in_size);
            output[token * out_size + out] = apply_gelu ? gelu(value) : value;
        }
    }
    return;
#endif
'''
open(p, 'w').write(s.replace(anchor, anchor + block))
PY
g++ -std=c++17 -O3 -march=native -fopenmp -DNO_CACHE_BLOCKING $TMPD/gpt2_noblock/cpu/main.cpp -o $TMPD/gpt2_noblock/gpt2_cpu_noblock &&
for i in 1 2 3 4 5; do
  echo -n 'blocked   '; ./build/gpt2_cpu --ids $IDS --steps 2 --bench 2>&1 | grep prefill
  echo -n 'unblocked '; $TMPD/gpt2_noblock/gpt2_cpu_noblock --ids $IDS --steps 2 --bench 2>&1 | grep prefill
done
./build/gpt2_cpu --ids 464,3616,286,1204,318 --dump-logits $TMPD/a.bin 2>/dev/null; $TMPD/gpt2_noblock/gpt2_cpu_noblock --ids 464,3616,286,1204,318 --dump-logits $TMPD/b.bin 2>/dev/null
cmp -s $TMPD/a.bin $TMPD/b.bin && echo 'scores IDENTICAL' || echo 'scores DIFFER'"

# ---------------------------------------------------------------- 10. the short summary
# output_of FILE...: the output part of each step file, each line prefixed with the step name
output_of() { for f in "$@"; do [ -f "$f" ] && sed '1,/^---- output ----$/d' "$f" | sed "s|^|$(basename "$f" .txt): |"; done; }
{
  echo "SUMMARY ($(date))"
  echo; echo "== machine";    output_of "$RESULTS/01_machine.txt" | grep -E "NVIDIA-SMI|name, compute_cap|, [0-9]+\.[0-9]+, |PRETTY_NAME|Model name|CPU\(s\):|AVX2|FMA|L2 cache|L3 cache|release [0-9]|NOT FOUND" | head -16
  echo; echo "== exit codes"; output_of "$RESULTS"/[0-9]*.txt | grep -- "-- exit code"
  echo; echo "== correctness"; output_of "$RESULTS"/0[3-9]*.txt "$RESULTS"/1[0-3]*.txt "$RESULTS"/30*.txt | grep -E "PASS|FAIL|passed|ALL PASSED|FAILED|ERROR SUMMARY|IDENTICAL|DIFFER|error"
  echo; echo "== speed";      output_of "$RESULTS"/1[4-9]*.txt "$RESULTS"/2[07-9]*.txt "$RESULTS"/30*.txt | grep -E "\[load\]|bench\] (prefill|decode)|n= *[0-9]+ |flash \(|naive \(|threads=|\[memory\]|blocked|occupancy|matmul=|TILE="
} > "$RESULTS/SUMMARY.txt" 2>&1
rm -rf "$TMPD"
echo
echo "Done. Short version: gpu_results/SUMMARY.txt   Everything: gpu_results/ALL_RESULTS.txt"
