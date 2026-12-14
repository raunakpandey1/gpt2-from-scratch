// main.cu: the program you run for the CUDA (GPU) engine. Needs an NVIDIA GPU.
// Same flow as cpu/main.cpp, plus tests that compare every GPU kernel with the CPU version,
// plus benchmarks of single kernels.
//
//   ./build/gpt2_cuda --test                                # test each kernel vs the CPU (no model file needed)
//   ./build/gpt2_cuda --test --model models/gpt2_124M.bin   # + the whole model: GPU scores vs CPU scores
//   ./build/gpt2_cuda --prompt "The meaning of life is" --steps 40
//   ./build/gpt2_cuda --bench                               # speed of the model and of single kernels
//   ./build/gpt2_cuda --bench --attention naive             # same, with the slow 3-kernel attention
//   ./build/gpt2_cuda --bench --matmul cublas               # use NVIDIA's cuBLAS instead of my matmul
//   ./build/gpt2_cuda --info                                # facts about the GPU and each kernel (occupancy)
//   ./build/gpt2_cuda -i --steps 30                         # type prompts one after another
#include <algorithm>   // std::min, std::max
#include <cmath>       // std::fabs
#include <cstdio>
#include <fstream>     // std::ifstream (only to check whether the model file exists)
#include <iostream>
#include <random>      // std::mt19937, std::normal_distribution: random test inputs
#include <string>
#include <vector>

#include "../common/cli.hpp"
#include "../common/cpu_math.hpp"
#include "../common/sampler.hpp"
#include "../common/tokenizer.hpp"
#include "../cpu/gpt2_cpu.hpp"
#include "gpt2_cuda.cuh"

using namespace gpt2;

// ================================================================ helpers for the tests

// random_vector: `count` random numbers, bell-curve shaped around 0 (a "normal distribution").
// Random inputs make a good test: they hit every code path, and a bug can't hide behind "nice" numbers.
static std::vector<float> random_vector(size_t count, std::mt19937& random_generator, float spread = 1.f) {
    std::normal_distribution<float> bell_curve(0.f, spread);
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) values[i] = bell_curve(random_generator);
    return values;
}

// The biggest difference between two lists. Small (like 0.0001) = same answer, up to rounding.
static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float biggest = 0.f;
    for (size_t i = 0; i < a.size(); ++i) biggest = std::max(biggest, std::fabs(a[i] - b[i]));
    return biggest;
}

// Print one PASS/FAIL line. Returns 1 on failure, so the caller can count failures.
static int report(const std::string& name, float diff, float tolerance) {
    const bool ok = diff <= tolerance;
    std::printf("  %-44s max|diff| = %-10.3g %s\n", name.c_str(), diff, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ================================================================ kernel self-tests
// test_kernels: for each GPU kernel, run the same random input through the simple CPU version
// (cpu_math.hpp) and the GPU version, and check the answers match. GPU math adds numbers in a
// different order, so tiny differences are normal; we allow a small tolerance.
static int test_kernels() {
    std::mt19937 random_generator(7);
    int failures = 0;
    std::printf("[test] kernels vs CPU reference\n");

    // ---- LayerNorm ----
    {
        const int num_tokens = 5, C = 768;
        std::vector<float> input = random_vector(num_tokens * C, random_generator, 2.f);
        std::vector<float> scale = random_vector(C, random_generator);
        std::vector<float> shift = random_vector(C, random_generator);
        std::vector<float> cpu_answer(num_tokens * C);
        layer_norm(cpu_answer.data(), input.data(), scale.data(), shift.data(), num_tokens, C);

        DeviceBuffer<float> gpu_input, gpu_scale, gpu_shift, gpu_output(num_tokens * C);
        gpu_input.upload_vector(input);
        gpu_scale.upload_vector(scale);
        gpu_shift.upload_vector(shift);
        layer_norm_kernel<<<num_tokens, 256>>>(gpu_output.get(), gpu_input.get(), gpu_scale.get(), gpu_shift.get(), C);
        CUDA_CHECK_LAUNCH();
        failures += report("layer_norm (5 x 768)", max_abs_diff(cpu_answer, gpu_output.download_vector()), 1e-4f);
    }

    // ---- Linear layers ----
    // Odd sizes like 37 and 771 (not multiples of 32 or 4) test the edge handling;
    // num_tokens == 1 tests the one-token (gemv) kernel.
    struct LinearCase { int num_tokens, out_size, in_size; bool gelu; const char* name; };
    const LinearCase linear_cases[] = {{37, 100, 72, false, "matmul_tiled (37x72 * 72x100)"},
                                       {37, 100, 72, true, "matmul_tiled + fused GELU"},
                                       {64, 2304, 768, false, "matmul_tiled (64x768 * 768x2304)"},
                                       {1, 1000, 768, false, "gemv_warp float4 (1x768 * 768x1000)"},
                                       {1, 333, 771, true, "gemv_warp scalar + GELU (in_size=771)"}};
    for (const LinearCase& test : linear_cases) {
        std::vector<float> input = random_vector(size_t(test.num_tokens) * test.in_size, random_generator);
        std::vector<float> weight = random_vector(size_t(test.out_size) * test.in_size, random_generator, 0.05f);
        std::vector<float> bias = random_vector(test.out_size, random_generator);
        std::vector<float> cpu_answer(size_t(test.num_tokens) * test.out_size);
        linear(cpu_answer.data(), input.data(), weight.data(), bias.data(), test.num_tokens, test.out_size,
               test.in_size, test.gelu);

        DeviceBuffer<float> gpu_input, gpu_weight, gpu_bias, gpu_output(cpu_answer.size());
        gpu_input.upload_vector(input);
        gpu_weight.upload_vector(weight);
        gpu_bias.upload_vector(bias);
        launch_linear(gpu_output.get(), gpu_input.get(), gpu_weight.get(), gpu_bias.get(), test.num_tokens,
                      test.out_size, test.in_size, test.gelu);
        failures += report(test.name, max_abs_diff(cpu_answer, gpu_output.download_vector()), 2e-3f);
    }

    // ---- Attention, in three situations ----
    // a fresh prompt, more tokens added after 30 cached ones, and a single new token at position 77.
    struct AttentionCase { int num_new, first_position; const char* name; };
    const AttentionCase attention_cases[] = {{40, 0, "prefill n=40"},
                                             {20, 30, "chunk n=20 after 30 cached"},
                                             {1, 77, "decode n=1 at pos 77"}};
    const int C = 128, num_heads = 2, context_length = 128;
    for (const AttentionCase& test : attention_cases) {
        const int num_visible = test.first_position + test.num_new;
        std::vector<float> query_key_value = random_vector(size_t(test.num_new) * 3 * C, random_generator);
        std::vector<float> key_cache = random_vector(size_t(context_length) * C, random_generator);
        std::vector<float> value_cache = random_vector(size_t(context_length) * C, random_generator);
        // put the new tokens' keys/values in the cache, exactly like the model does
        save_keys_and_values(key_cache.data(), value_cache.data(), query_key_value.data(), test.num_new,
                             test.first_position, C);
        std::vector<float> cpu_answer(size_t(test.num_new) * C);
        std::vector<float> score_rows(size_t(num_threads()) * context_length);
        attention(cpu_answer.data(), query_key_value.data(), key_cache.data(), value_cache.data(), test.num_new,
                  test.first_position, C, num_heads, score_rows.data(), context_length);

        DeviceBuffer<float> gpu_qkv, gpu_keys, gpu_values;
        gpu_qkv.upload_vector(query_key_value);
        gpu_keys.upload_vector(key_cache);
        gpu_values.upload_vector(value_cache);
        DeviceBuffer<float> gpu_output(cpu_answer.size());
        DeviceBuffer<float> gpu_scores(size_t(num_heads) * test.num_new * num_visible);

        launch_flash_attention(gpu_output.get(), gpu_qkv.get(), gpu_keys.get(), gpu_values.get(), test.num_new,
                               test.first_position, C, num_heads);
        failures += report(std::string("flash attention, ") + test.name,
                           max_abs_diff(cpu_answer, gpu_output.download_vector()), 1e-3f);

        launch_naive_attention(gpu_output.get(), gpu_scores.get(), gpu_qkv.get(), gpu_keys.get(), gpu_values.get(),
                               test.num_new, test.first_position, C, num_heads);
        failures += report(std::string("naive attention, ") + test.name,
                           max_abs_diff(cpu_answer, gpu_output.download_vector()), 1e-3f);
    }

    // ---- argmax: hide a 100 at position 31337 among random numbers; the kernel must find it ----
    {
        std::vector<float> scores = random_vector(50257, random_generator);
        scores[31337] = 100.f;
        DeviceBuffer<float> gpu_scores;
        gpu_scores.upload_vector(scores);
        DeviceBuffer<int> gpu_best(1);
        argmax_kernel<<<1, 1024>>>(gpu_best.get(), gpu_scores.get(), 50257);
        CUDA_CHECK_LAUNCH();
        const int found = gpu_best.download_vector()[0];
        failures += report("argmax (50257)", std::fabs(float(found - 31337)), 0.f);
    }
    return failures;
}

// test_end_to_end: run the WHOLE model on both CPU and GPU with the same file and prompt.
// The final scores must agree, and so must the chosen token. Then one more token through both
// KV caches, to test the cache too.
static int test_end_to_end(const Options& options, const std::vector<int>& ids) {
    std::printf("[test] end-to-end GPU vs CPU on %zu tokens\n", ids.size());
    GPT2 cpu_model(options.model);
    GPT2Cuda gpu_model(options.model, options.attention == "naive", options.matmul == "cublas");
    const int vocab_size = cpu_model.sizes().vocab_size;

    const float* cpu_scores = cpu_model.forward(ids.data(), static_cast<int>(ids.size()));
    std::vector<float> cpu_answer(cpu_scores, cpu_scores + vocab_size), gpu_answer;
    gpu_model.forward(ids.data(), static_cast<int>(ids.size()));
    gpu_model.scores_to_host(gpu_answer);
    int failures = report("prefill logits", max_abs_diff(cpu_answer, gpu_answer), 2e-2f);
    const int cpu_best = index_of_largest(cpu_answer.data(), vocab_size);
    failures += report("prefill argmax matches", float(cpu_best != gpu_model.argmax()), 0.f);

    // one decode step through both KV caches
    int next_token = cpu_best;
    cpu_scores = cpu_model.forward(&next_token, 1);
    cpu_answer.assign(cpu_scores, cpu_scores + vocab_size);
    gpu_model.forward(&next_token, 1);
    gpu_model.scores_to_host(gpu_answer);
    failures += report("decode-step logits (KV cache)", max_abs_diff(cpu_answer, gpu_answer), 2e-2f);
    return failures;
}

// ================================================================ benchmarks
// bench_kernels: time single kernels with made-up data.
//   * the MLP's big matmul for 1, 64, 256, 1024 tokens (and cuBLAS, if built in)
//   * attention for a 1024-token prompt: the fused kernel vs the 3-kernel version
// GFLOP/s = billions of math operations per second (math speed); GB/s = memory speed.
static void bench_kernels() {
    std::mt19937 random_generator(1);
    GpuTimer timer;
    std::printf("[bench] linear layer: our tiled matmul (TILE=%d)%s\n", MATMUL_TILE,
#ifdef USE_CUBLAS
                " vs cuBLAS sgemm (bias/GELU applied separately)"
#else
                " (build with USE_CUBLAS for the cuBLAS baseline)"
#endif
    );
    const int token_counts[] = {1, 64, 256, 1024};
    for (int num_tokens : token_counts) {
        const int out_size = 3072, in_size = 768;   // the MLP's expand layer
        DeviceBuffer<float> gpu_input, gpu_weight, gpu_bias, gpu_output(size_t(num_tokens) * out_size);
        gpu_input.upload_vector(random_vector(size_t(num_tokens) * in_size, random_generator));
        gpu_weight.upload_vector(random_vector(size_t(out_size) * in_size, random_generator, 0.05f));
        gpu_bias.upload_vector(random_vector(out_size, random_generator));

        // warm-up: the first run is always slower (the GPU wakes up, code gets loaded)
        launch_linear(gpu_output.get(), gpu_input.get(), gpu_weight.get(), gpu_bias.get(), num_tokens, out_size, in_size, true);
        timer.start();
        for (int run = 0; run < 20; ++run)   // run 20 times and take the average
            launch_linear(gpu_output.get(), gpu_input.get(), gpu_weight.get(), gpu_bias.get(), num_tokens, out_size, in_size, true);
        const float ms = timer.stop_ms() / 20;
        // 2 operations (a multiply and an add) per weight per token; bytes = weights + inputs + outputs, 4 bytes each.
        const double gflops = 2.0 * num_tokens * out_size * in_size / (ms * 1e6);
        const double gb_per_s = 4.0 * (double(out_size) * in_size + double(num_tokens) * (in_size + out_size)) / (ms * 1e6);
        std::printf("  n=%4d  %-9s %8.3f ms  %7.1f GFLOP/s  %6.1f GB/s\n", num_tokens,
                    num_tokens == 1 ? "gemv" : "tiled", ms, gflops, gb_per_s);
#ifdef USE_CUBLAS
        cublasHandle_t handle;
        CUBLAS_CHECK(cublasCreate(&handle));
        const float one = 1.f, zero = 0.f;
        timer.start();
        for (int run = 0; run < 20; ++run) {
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out_size, num_tokens, in_size, &one,
                                     gpu_weight.get(), in_size, gpu_input.get(), in_size, &zero, gpu_output.get(), out_size));
            add_bias_and_gelu_kernel<<<256, 256>>>(gpu_output.get(), gpu_bias.get(), num_tokens, out_size, true);
        }
        const float cublas_ms = timer.stop_ms() / 20;
        std::printf("  n=%4d  %-9s %8.3f ms  %7.1f GFLOP/s\n", num_tokens, "cuBLAS", cublas_ms,
                    2.0 * num_tokens * out_size * in_size / (cublas_ms * 1e6));
        cublasDestroy(handle);
#endif
    }

    std::printf("[bench] attention for a %d-token prompt, 12 heads (fused vs 3-kernel)\n", 1024);
    {
        const int num_new = 1024, C = 768, num_heads = 12;
        DeviceBuffer<float> gpu_qkv, gpu_keys, gpu_values;
        gpu_qkv.upload_vector(random_vector(size_t(num_new) * 3 * C, random_generator));
        gpu_keys.upload_vector(random_vector(size_t(num_new) * C, random_generator));
        gpu_values.upload_vector(random_vector(size_t(num_new) * C, random_generator));
        DeviceBuffer<float> gpu_output(size_t(num_new) * C), gpu_scores(size_t(num_heads) * num_new * num_new);

        timer.start();
        for (int run = 0; run < 5; ++run)
            launch_flash_attention(gpu_output.get(), gpu_qkv.get(), gpu_keys.get(), gpu_values.get(), num_new, 0, C, num_heads);
        const float flash_ms = timer.stop_ms() / 5;
        timer.start();
        for (int run = 0; run < 5; ++run)
            launch_naive_attention(gpu_output.get(), gpu_scores.get(), gpu_qkv.get(), gpu_keys.get(), gpu_values.get(),
                                   num_new, 0, C, num_heads);
        const float naive_ms = timer.stop_ms() / 5;
        std::printf("  flash (no score matrix)       %8.3f ms\n  naive (%5.1f MB score matrix) %8.3f ms\n", flash_ms,
                    double(num_heads) * num_new * num_new * 4 / 1e6, naive_ms);
    }
}

// ================================================================ --info: the GPU and each kernel's occupancy
// Occupancy = how full the GPU's cores can be kept. Each multiprocessor (SM) can hold a limited number of
// threads, registers and shared memory. A kernel that needs many registers or much shared memory per block
// fits fewer blocks at once, which leaves fewer warps to switch between while others wait for memory.

// One line for one kernel. `kernel` is the kernel's address, passed as a plain "const void*" because CUDA's
// occupancy functions accept any kernel that way.
static void print_occupancy(const cudaDeviceProp& gpu, const char* name, const void* kernel, int threads_per_block) {
    int blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, threads_per_block, 0));
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    const double occupancy_percent = 100.0 * blocks_per_sm * threads_per_block / gpu.maxThreadsPerMultiProcessor;
    std::printf("  %-28s %4d thr/block  %3d regs  %5zu B smem  -> %d blocks/SM, occupancy %3.0f%%\n", name,
                threads_per_block, attributes.numRegs, attributes.sharedSizeBytes, blocks_per_sm, occupancy_percent);
}

static void print_info() {
    cudaDeviceProp gpu{};
    CUDA_CHECK(cudaGetDeviceProperties(&gpu, 0));
    std::printf("[info] %s | sm_%d%d | %d SMs | %.1f GB | %d KB shared/SM | max %d threads/SM | bus %d-bit\n",
                gpu.name, gpu.major, gpu.minor, gpu.multiProcessorCount, gpu.totalGlobalMem / 1e9,
                int(gpu.sharedMemPerMultiprocessor / 1024), gpu.maxThreadsPerMultiProcessor, gpu.memoryBusWidth);
    // (const void*)kernel<...> = "the address of this kernel, as a plain pointer"
    print_occupancy(gpu, "matmul_tiled<32>", (const void*)matmul_tiled<32, false>, 1024);
    print_occupancy(gpu, "matmul_tiled<16>", (const void*)matmul_tiled<16, false>, 256);
    print_occupancy(gpu, "gemv_warp", (const void*)gemv_warp<false>, 256);
    print_occupancy(gpu, "flash_attention_kernel", (const void*)flash_attention_kernel, flash::kWarpsPerBlock * 32);
    print_occupancy(gpu, "layer_norm_kernel", (const void*)layer_norm_kernel, 256);
}

// ================================================================ writing text

// Choose the next token. Greedy: argmax on the GPU, only 4 bytes come back.
// Random (temperature > 0): copy all the scores to the CPU and let the Sampler choose.
static int choose_next_token(GPT2Cuda& model, Sampler& sampler, const Options& options, std::vector<float>& cpu_scores) {
    if (options.temperature <= 0.f) return model.argmax();
    model.scores_to_host(cpu_scores);
    return sampler.pick_next_token(cpu_scores.data(), model.sizes().vocab_size);
}

// generate_text: one prompt. Prefill the whole prompt, then one new token per loop (decode).
static void generate_text(GPT2Cuda& model, const Tokenizer& tokenizer, Sampler& sampler, const Options& options,
                          const std::vector<int>& prompt_ids, const std::string& prompt_text) {
    std::vector<float> cpu_scores;   // only used for random sampling
    model.reset();
    std::cout << prompt_text << std::flush;
    std::vector<int> all_tokens = prompt_ids;

    GpuTimer timer;
    timer.start();
    model.forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
    int next_token = choose_next_token(model, sampler, options, cpu_scores);
    const float prefill_ms = timer.stop_ms();

    const int steps = std::min(options.steps, model.sizes().context_length - static_cast<int>(prompt_ids.size()));
    timer.start();
    for (int step = 0; step < steps; ++step) {
        all_tokens.push_back(next_token);
        std::cout << tokenizer.decode(next_token) << std::flush;
        if (step + 1 == steps) break;
        if (options.no_kv_cache) {
            model.reset();
            model.forward(all_tokens.data(), static_cast<int>(all_tokens.size()));
        } else {
            model.forward(&next_token, 1);
        }
        next_token = choose_next_token(model, sampler, options, cpu_scores);
    }
    const float decode_ms = timer.stop_ms();
    std::cout << std::endl;

    if ((options.bench || options.interactive) && steps > 1) {
        const double tokens_per_second = (steps - 1) / (decode_ms / 1000.0);
        std::fprintf(stderr, "[bench] prefill: %zu tokens in %.2f ms\n", prompt_ids.size(), prefill_ms);
        std::fprintf(stderr, "[bench] decode : %.1f tok/s %s -> ~%.0f GB/s of weights streamed\n", tokens_per_second,
                     options.no_kv_cache ? "(no KV cache)" : "(KV cache)",
                     tokens_per_second * model.weights_size_in_bytes() / 1e9);
    }
}

// ================================================================ main
int main(int argc, char** argv) {
    // --info is only for this program, so we take it out before the shared option parser sees it.
    bool info = false;
    std::vector<char*> other_args;
    for (int i = 0; i < argc; ++i) {
        if (std::string(argv[i]) == "--info") info = true;
        else other_args.push_back(argv[i]);
    }
    Options options = parse_args(static_cast<int>(other_args.size()), other_args.data());

    try {
        if (info) {
            print_info();
            return 0;
        }

        if (options.test) {
            int failures = test_kernels();
            if (std::ifstream(options.model).good()) {   // the model file exists: test the whole model too
                Tokenizer tokenizer(options.vocab, options.merges);
                std::vector<int> ids = options.ids.empty() ? tokenizer.encode(options.prompt) : parse_ids(options.ids);
                failures += test_end_to_end(options, ids);
            } else {
                std::printf("[test] (no model at %s: skipping end-to-end test)\n", options.model.c_str());
            }
            std::printf("[test] %s\n", failures ? "SOME TESTS FAILED" : "ALL PASSED");
            return failures ? 1 : 0;
        }

        // Normal mode: load the model to the GPU and write text.
        GPT2Cuda model(options.model, options.attention == "naive", options.matmul == "cublas");
        const ModelSizes& sizes = model.sizes();
        std::fprintf(stderr, "[load] layers=%d heads=%d embd=%d vocab=%d | %.1f MB on GPU | attention=%s matmul=%s\n",
                     sizes.num_layers, sizes.num_heads, sizes.embedding_size, sizes.vocab_size,
                     model.weights_size_in_bytes() / 1e6, options.attention.c_str(), options.matmul.c_str());
        Tokenizer tokenizer(options.vocab, options.merges);
        Sampler sampler(options.temperature, options.top_k, options.seed);

        if (options.interactive) {
            while (true) {
                std::cerr << "\nprompt> " << std::flush;
                std::string line;
                if (!std::getline(std::cin, line) || line.empty()) break;   // Ctrl-D or an empty line: stop
                std::vector<int> prompt_ids = tokenizer.encode(line);
                if (static_cast<int>(prompt_ids.size()) >= sizes.context_length) {
                    std::cerr << "prompt too long\n";
                    continue;
                }
                generate_text(model, tokenizer, sampler, options, prompt_ids, line);
            }
            return 0;
        }

        std::vector<int> ids = options.ids.empty() ? tokenizer.encode(options.prompt) : parse_ids(options.ids);
        if (ids.empty()) ids.push_back(tokenizer.end_of_text_id());
        generate_text(model, tokenizer, sampler, options, ids, options.ids.empty() ? options.prompt : "");
        if (options.bench) bench_kernels();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
