// memory_bandwidth.cpp: how many GB per second can this machine's CPU cores READ from main memory?
//
// WHY: decode reads all 498 MB of weights once per token. If  tokens/s x 0.498 GB  comes close to the number
// this program prints, decode is limited by memory speed ("memory-bandwidth bound"). If it is far below,
// the limit is something else (usually the math).
//
// HOW: make a 1 GB array (far bigger than any CPU cache, so every read really goes to main memory), then let
// all cores add up all its numbers several times, and time it. bytes read / seconds = bandwidth.
// The numbers are 4-byte INTEGERS, not floats: integer adds can be reordered freely, so the compiler turns the
// loop into wide SIMD adds and the adding is never the bottleneck. (A float sum is one long chain of dependent
// adds and measures the adder, not the memory: on an M1 it showed 8 GB/s instead of ~60.)
//
//   g++ -O3 -march=native -fopenmp tests/memory_bandwidth.cpp -o memory_bandwidth && ./memory_bandwidth
//   ./memory_bandwidth 256      # optional: array size in MB (default 1024). Use less on a machine short of RAM,
//                               # but keep it far above the CPU's caches (256 MB is plenty).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
    const size_t megabytes = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 1024;
    const size_t count = megabytes * 1024u * 1024u / sizeof(uint32_t);   // default: 256 million x 4 bytes = 1 GiB
    std::vector<uint32_t> data(count);

    // Fill it in parallel, so each core's part of the array lives close to that core ("first touch").
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i) data[i] = 1;

    double best_gb_per_s = 0.0;
    uint64_t total = 0;   // printed at the end, so the compiler can't skip the work
    for (int run = 0; run < 5; ++run) {
        const auto start = std::chrono::steady_clock::now();
        uint64_t sum = 0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
        for (size_t i = 0; i < count; ++i) sum += data[i];
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const double gb_per_s = count * sizeof(uint32_t) / seconds / 1e9;
        if (gb_per_s > best_gb_per_s) best_gb_per_s = gb_per_s;
        total += sum;
    }
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    std::printf("[memory] read bandwidth: %.1f GB/s (best of 5 passes over %zu MB, %d threads, checksum %llu)\n",
                best_gb_per_s, megabytes, threads, static_cast<unsigned long long>(total));
    return 0;
}
