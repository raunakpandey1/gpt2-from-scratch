// main.cpp: the program you actually run for the CPU engine.
// It reads your options, loads the model, turns your prompt into tokens, and prints new text one
// token at a time.
//
//   ./build/gpt2_cpu --prompt "The meaning of life is" --steps 40     # write text (always the most likely token)
//   ./build/gpt2_cpu --prompt "Once upon a time" --temp 0.8 --top-k 40   # write text with some randomness
//   ./build/gpt2_cpu --bench                                         # measure speed
//   ./build/gpt2_cpu --bench --no-kv-cache                           # see how slow it is WITHOUT the KV cache
//   ./build/gpt2_cpu --check                                         # self-test of the KV cache
//   ./build/gpt2_cpu --ids 464,3616,286 --dump-logits out.bin        # save scores to compare with Python
//   ./build/gpt2_cpu -i                                              # keep chatting, prompt after prompt
#include <algorithm>   // std::min, std::max
#include <chrono>      // clocks, for timing
#include <cmath>       // std::fabs (absolute value of a float)
#include <cstdio>      // std::printf, std::fprintf, std::fopen, std::fwrite
#include <iostream>    // std::cout, std::cin, std::getline
#include <string>
#include <vector>

#include "../common/cli.hpp"
#include "../common/sampler.hpp"
#include "../common/tokenizer.hpp"
#include "gpt2_cpu.hpp"

using namespace gpt2;   // lets us write GPT2 instead of gpt2::GPT2

// The current time in milliseconds. To time something: start = now_ms(); ...; took = now_ms() - start.
// steady_clock never jumps (unlike the wall clock, which can be changed), so it's right for timing.
static double now_ms() {
    const auto since_start = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(since_start).count();
}

// run_check: a self-test for the KV cache.
//   Way A: feed all tokens in ONE forward() call.
//   Way B: feed them one at a time, so every step relies on the cache.
// If the cache or the positions had a bug, the two answers would differ. They must match (tiny
// float rounding differences are fine) and pick the same top token.
static int run_check(GPT2& model, const std::vector<int>& ids) {
    const int vocab_size = model.sizes().vocab_size;

    model.reset();
    const float* scores = model.forward(ids.data(), static_cast<int>(ids.size()));
    // forward() reuses its output buffer, so copy way A's answer before running way B.
    std::vector<float> all_at_once(scores, scores + vocab_size);

    model.reset();
    const float* one_at_a_time = nullptr;
    for (int id : ids) one_at_a_time = model.forward(&id, 1);

    float biggest_difference = 0.0f;
    for (int v = 0; v < vocab_size; ++v)
        biggest_difference = std::max(biggest_difference, std::fabs(all_at_once[v] - one_at_a_time[v]));
    const int best_a = index_of_largest(all_at_once.data(), vocab_size);
    const int best_b = index_of_largest(one_at_a_time, vocab_size);
    const bool passed = biggest_difference < 1e-3f && best_a == best_b;
    std::printf("[check] prefill vs token-by-token: max |diff| = %.3g, argmax %d vs %d -> %s\n",
                biggest_difference, best_a, best_b, passed ? "PASS" : "FAIL");
    return passed ? 0 : 1;
}

// Save the scores as raw floats (4 bytes each) so a Python script can compare them.
static void dump_scores(const std::string& path, const float* scores, int count) {
    std::FILE* file = std::fopen(path.c_str(), "wb");   // "wb" = write, binary
    if (file == nullptr) throw std::runtime_error("cannot write " + path);
    std::fwrite(scores, sizeof(float), count, file);    // write `count` items of 4 bytes each
    std::fclose(file);
}

// generate_text: write text for one prompt.
// First the whole prompt goes in at once (prefill), then one new token per loop (decode).
// If no tokenizer is loaded (--ids mode) we print token ids instead of text.
static void generate_text(GPT2& model, const Tokenizer& tokenizer, Sampler& sampler, const Options& options,
                          const std::vector<int>& prompt_ids, const std::string& prompt_text) {
    const ModelSizes& sizes = model.sizes();
    model.reset();   // new prompt: start with an empty KV cache
    if (tokenizer.is_loaded()) std::cout << prompt_text << std::flush;   // flush = show it now, don't wait
    std::vector<int> all_tokens = prompt_ids;   // the prompt plus everything we write

    // ---- prefill: the whole prompt in one forward pass (this fills the KV cache) ----
    const double prefill_start = now_ms();
    const float* scores = model.forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()));
    const double prefill_ms = now_ms() - prefill_start;

    // ---- decode: pick a token, print it, feed it back in, repeat ----
    const int room_left = sizes.context_length - static_cast<int>(prompt_ids.size());
    const int steps = std::min(options.steps, room_left);   // never go past 1024 tokens
    const double decode_start = now_ms();
    for (int step = 0; step < steps; ++step) {
        int next_token = sampler.pick_next_token(scores, sizes.vocab_size);
        all_tokens.push_back(next_token);
        if (tokenizer.is_loaded()) std::cout << tokenizer.decode(next_token) << std::flush;
        else std::cout << next_token << ' ' << std::flush;

        if (step + 1 == steps) break;   // last token printed: no need to run the model again
        if (options.no_kv_cache) {
            // The slow way: forget everything and re-read the whole text, every single step.
            model.reset();
            scores = model.forward(all_tokens.data(), static_cast<int>(all_tokens.size()));
        } else {
            // The KV-cache way: only feed the one new token.
            scores = model.forward(&next_token, 1);
        }
    }
    const double decode_ms = now_ms() - decode_start;
    std::cout << std::endl;   // finish the line before printing the speed report

    if ((options.bench || options.interactive) && steps > 1) {
        const double tokens_per_second = (steps - 1) / (decode_ms / 1000.0);
        // Each decode step reads (almost) all 500 MB of weights once, so
        // tokens per second x 500 MB = how many GB per second we pulled from memory.
        const double weights_mb = model.weights_size_in_bytes() / 1e6;
        const double gb_per_second = tokens_per_second * model.weights_size_in_bytes() / 1e9;
        std::fprintf(stderr, "[bench] prefill: %zu tokens in %.1f ms (%.1f tok/s)\n", prompt_ids.size(), prefill_ms,
                     prompt_ids.size() / (prefill_ms / 1000.0));
        std::fprintf(stderr, "[bench] decode : %d tokens in %.1f ms -> %.2f tok/s %s\n", steps - 1, decode_ms,
                     tokens_per_second,
                     options.no_kv_cache ? "(NO KV cache: recomputing the whole sequence each step)" : "(KV cache)");
        std::fprintf(stderr, "[bench] decode reads ~%.0f MB of weights per token -> ~%.1f GB/s effective memory bandwidth\n",
                     weights_mb, gb_per_second);
    }
}

int main(int argc, char** argv) {
    Options options = parse_args(argc, argv);
    // Any error inside (missing file, bad header...) is "thrown" as an exception and caught at the
    // bottom, so the user sees one clear message instead of a crash.
    try {
        // 1. Load the model and print what we loaded (to stderr, so it doesn't mix with the text).
        const double load_start = now_ms();
        GPT2 model(options.model);
        const ModelSizes& sizes = model.sizes();
        std::fprintf(stderr,
                     "[load] layers=%d heads=%d embd=%d ctx=%d vocab=%d | weights %.1f MB (mmap) | "
                     "scratch memory %.1f MB | %s, %d threads | %.1f ms\n",
                     sizes.num_layers, sizes.num_heads, sizes.embedding_size, sizes.context_length, sizes.vocab_size,
                     model.weights_size_in_bytes() / 1e6, model.memory_used_in_bytes() / 1e6, GPT2_SIMD,
                     num_threads(), now_ms() - load_start);

        // 2. Get the prompt as token ids: either typed directly with --ids, or made by the tokenizer.
        std::vector<int> ids;
        Tokenizer tokenizer;   // stays empty (not loaded) in --ids mode
        if (!options.ids.empty()) {
            ids = parse_ids(options.ids);
        } else {
            tokenizer.load(options.vocab, options.merges);
            ids = tokenizer.encode(options.prompt);
            if (ids.empty()) ids.push_back(tokenizer.end_of_text_id());   // empty prompt: start from "end of text"
        }

        // 3. Special modes that test instead of writing text.
        if (options.check) return run_check(model, ids);

        if (!options.dump_logits.empty()) {
            const float* scores = model.forward(ids.data(), static_cast<int>(ids.size()));
            dump_scores(options.dump_logits, scores, sizes.vocab_size);
            std::fprintf(stderr, "[dump] wrote %d logits to %s\n", sizes.vocab_size, options.dump_logits.c_str());
            return 0;
        }

        // 4. Write text.
        Sampler sampler(options.temperature, options.top_k, options.seed);
        if (!options.interactive) {
            generate_text(model, tokenizer, sampler, options, ids, options.prompt);
            return 0;
        }

        // Interactive mode: keep asking for prompts until an empty line or Ctrl-D (end of input).
        if (!tokenizer.is_loaded()) throw std::runtime_error("--interactive needs the tokenizer (don't combine with --ids)");
        while (true) {
            std::cerr << "\nprompt> " << std::flush;
            std::string line;
            if (!std::getline(std::cin, line)) break;   // Ctrl-D: no more input
            if (line.empty()) break;                    // empty line: the user is done
            std::vector<int> prompt_ids = tokenizer.encode(line);
            if (static_cast<int>(prompt_ids.size()) >= sizes.context_length) {
                std::cerr << "prompt too long for the context window\n";
                continue;
            }
            generate_text(model, tokenizer, sampler, options, prompt_ids, line);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
    return 0;
}
