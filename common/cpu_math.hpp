// cpu_math.hpp: every piece of math GPT-2 needs, done on the CPU.
//
// The CPU engine uses these to run the model. The CUDA engine also uses them in its self-tests:
// a slow but simple CPU answer to compare the GPU answer against.
//
// HOW THE NUMBERS ARE LAID OUT
//   Everything is a plain array of floats. "n tokens, each with `size` numbers" is stored as
//   token 0's numbers, then token 1's numbers, and so on. So token t's numbers start at
//   array + t * size. You'll see that "start of row t" calculation everywhere below.
//
// THREE SPEED TRICKS USED IN THIS FILE
//   1. SIMD ("single instruction, multiple data"): special CPU instructions that multiply and add
//      8 floats at once (AVX2, on Intel/AMD chips). Like a cashier scanning 8 items in one beep.
//      Other chips (and Apple's M-series) use the plain loop: same answer, just slower.
//   2. OpenMP: the line `#pragma omp parallel for` splits the loop right below it across all
//      CPU cores. Each core does some of the rows at the same time. Without OpenMP the line is
//      simply ignored and the loop runs on one core.
//   3. Cache blocking: the CPU has a small, very fast memory (its "cache"). We work on a small
//      piece of a weight table that fits in it, and use that piece for several tokens before
//      moving on, instead of re-reading it from slow main memory for every token.
#pragma once
#include <algorithm>   // std::min, std::max
#include <cmath>       // std::exp, std::sqrt, std::tanh
#include <cstddef>     // size_t

// Pick the fastest instructions this computer's compiler allows.
// -march=native (set in CMakeLists.txt) turns on __AVX2__ and __FMA__ on machines that have them.
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>          // Intel's SIMD functions, the ones named _mm256_...
#define GPT2_SIMD "AVX2+FMA"
#else
#define GPT2_SIMD "scalar"      // no SIMD: the plain one-at-a-time loops still work
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gpt2 {

// How many threads OpenMP will use (1 if OpenMP is off).
inline int num_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Which thread is running this code right now? 0, 1, 2, ... (always 0 without OpenMP).
// Used so each thread can have its own private scratch row.
inline int current_thread_index() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// dot_product(a, b, count) = a[0]*b[0] + a[1]*b[1] + ... + a[count-1]*b[count-1]
//
// WHY THIS MATTERS: almost all of the model's work is dot products (every output number of every
// layer is one). This is the hottest function in the whole engine, so it's the one worth making fast.
inline float dot_product(const float* a, const float* b, size_t count) {
    size_t i = 0;
    float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    // A __m256 is a CPU register that holds 8 floats side by side.
    //   _mm256_setzero_ps()          8 zeros
    //   _mm256_loadu_ps(p)           load the 8 floats p[0..7]
    //   _mm256_fmadd_ps(x, y, sums)  sums = sums + x * y, for all 8 slots at once ("fused multiply-add")
    // So each pass of this loop does 8 multiply-adds with one instruction. 768 numbers = 96 passes.
    __m256 eight_sums = _mm256_setzero_ps();
    for (; i + 8 <= count; i += 8)
        eight_sums = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), eight_sums);
    // Add the 8 running sums together: copy them into a normal array, then add them up.
    float eight_sums_array[8];
    _mm256_storeu_ps(eight_sums_array, eight_sums);
    for (int slot = 0; slot < 8; ++slot) sum += eight_sums_array[slot];
#endif
    for (; i < count; ++i) sum += a[i] * b[i];   // the last few numbers (or ALL of them, without SIMD)
    return sum;
}

// GELU: the "bend" in the MLP. Positive numbers pass through almost unchanged; negative numbers
// are squeezed toward 0. Without a bend like this, stacking layers would be no smarter than a
// single layer. This is the exact formula GPT-2 was trained with (the "tanh" version).
inline float gelu(float x) {
    const float sqrt_2_over_pi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

// linear(): one layer. For each of num_tokens tokens:  output = weight * input + bias  (then GELU, if asked).
//   input  : num_tokens rows of in_size numbers
//   weight : out_size rows of in_size numbers (one row per output number)
//   bias   : out_size numbers, or nullptr if this layer has no bias
//   output : num_tokens rows of out_size numbers
// Every single output number is just  dot_product(input row, weight row) + bias.
//
// WHY THE TILES (cache blocking): instead of reading the whole weight table once per token, we take
// 32 rows of it (32 x 768 x 4 bytes = 96 KB, small enough to stay in the cache) and use those rows
// for up to 16 tokens before moving on to the next 32 rows. During decode num_tokens is 1, so this
// is simply "matrix times vector".
inline void linear(float* output, const float* input, const float* weight, const float* bias,
                   size_t num_tokens, size_t out_size, size_t in_size, bool apply_gelu = false) {
    const size_t outputs_per_tile = 32;
    const size_t tokens_per_tile = 16;
    const size_t num_output_tiles = (out_size + outputs_per_tile - 1) / outputs_per_tile;   // rounded up

    // Split the output tiles between the CPU cores. schedule(dynamic) = each thread grabs the next tile when it
    // finishes, so faster cores do more tiles. (schedule(static), equal shares up front, made the 4 fast cores of an
    // Apple M1 wait for its 4 slow efficiency cores: 8 threads were no faster than 4. Dynamic: 31.7 -> 42.8 tok/s.)
    // The if(...) skips threading for tiny jobs, where starting the threads costs more than it saves.
#pragma omp parallel for schedule(dynamic) if (out_size * num_tokens * in_size > 200000)
    for (size_t tile = 0; tile < num_output_tiles; ++tile) {
        // This tile's outputs: first_output .. end_output - 1
        const size_t first_output = tile * outputs_per_tile;
        const size_t end_output = std::min(out_size, first_output + outputs_per_tile);

        for (size_t first_token = 0; first_token < num_tokens; first_token += tokens_per_tile) {
            // This tile's tokens: first_token .. end_token - 1
            const size_t end_token = std::min(num_tokens, first_token + tokens_per_tile);

            for (size_t out = first_output; out < end_output; ++out) {
                const float* weight_row = weight + out * in_size;
                const float bias_value = (bias != nullptr) ? bias[out] : 0.0f;
                for (size_t token = first_token; token < end_token; ++token) {
                    const float* input_row = input + token * in_size;
                    float value = bias_value + dot_product(input_row, weight_row, in_size);
                    // GELU is applied right here, while the number is still in a register, instead
                    // of in a separate pass over all the outputs later.
                    if (apply_gelu) value = gelu(value);
                    output[token * out_size + out] = value;
                }
            }
        }
    }
}

// layer_norm(): for each token, shift and stretch its `size` numbers so their average is 0 and their
// spread is 1, then multiply by a learned `scale` and add a learned `shift`.
// WHY: after many layers the numbers can drift very big or very small. LayerNorm keeps every
// layer's input in a steady range, the same range the model saw during training.
inline void layer_norm(float* output, const float* input, const float* scale, const float* shift,
                       size_t num_tokens, size_t size) {
    const float epsilon = 1e-5f;   // a tiny number that stops a divide-by-zero
    for (size_t token = 0; token < num_tokens; ++token) {
        const float* in_row = input + token * size;
        float* out_row = output + token * size;

        float mean = 0.0f;                                   // 1. the average
        for (size_t i = 0; i < size; ++i) mean += in_row[i];
        mean /= size;

        float variance = 0.0f;                               // 2. the spread (average squared distance from the mean)
        for (size_t i = 0; i < size; ++i) {
            const float distance = in_row[i] - mean;
            variance += distance * distance;
        }
        variance /= size;

        const float one_over_std = 1.0f / std::sqrt(variance + epsilon);   // std = standard deviation
        for (size_t i = 0; i < size; ++i)                    // 3. rescale
            out_row[i] = (in_row[i] - mean) * one_over_std * scale[i] + shift[i];
    }
}

// add_to(): target[i] += values[i], number by number.
// Used for the "residual" step: keep the token's old vector and ADD a layer's result to it,
// instead of replacing it.
inline void add_to(float* target, const float* values, size_t count) {
    for (size_t i = 0; i < count; ++i) target[i] += values[i];
}

// softmax(): turn `count` scores into `count` probabilities that are all positive and add up to 1.
//   probability[i] = exp(score[i]) / (the sum of all the exp(score) values)
// We subtract the biggest score first. The answer is exactly the same, but now exp() never sees a
// big number, so it can't overflow to "infinity". Works in place: the scores are overwritten.
inline void softmax(float* scores, size_t count) {
    float biggest = scores[0];
    for (size_t i = 1; i < count; ++i) biggest = std::max(biggest, scores[i]);
    float sum = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        scores[i] = std::exp(scores[i] - biggest);
        sum += scores[i];
    }
    const float one_over_sum = 1.0f / sum;   // one divide, then cheap multiplies
    for (size_t i = 0; i < count; ++i) scores[i] *= one_over_sum;
}

// save_keys_and_values(): copy each new token's key and value into the KV cache.
// Each token's row in query_key_value looks like  [ query (C numbers) | key (C) | value (C) ].
// We copy the key part into key_cache and the value part into value_cache, at the token's
// position in the text (first_position, first_position + 1, ...).
// WHY: an older token's key and value never change, so we work them out once, keep them here, and
// reuse them for every later token instead of recalculating them. That's the KV cache.
inline void save_keys_and_values(float* key_cache, float* value_cache, const float* query_key_value,
                                 size_t num_new_tokens, size_t first_position, size_t embedding_size) {
    const size_t C = embedding_size;
    for (size_t token = 0; token < num_new_tokens; ++token) {
        const float* row = query_key_value + token * 3 * C;
        const float* key = row + C;          // skip the query
        const float* value = row + 2 * C;    // skip the query and the key
        float* key_slot = key_cache + (first_position + token) * C;
        float* value_slot = value_cache + (first_position + token) * C;
        for (size_t i = 0; i < C; ++i) {
            key_slot[i] = key[i];
            value_slot[i] = value[i];
        }
    }
}

// attention(): let each new token "look back" at earlier tokens and collect information from the
// ones that matter to it.
//
// For each new token and each head:
//   1. score[t] = (my query) . (token t's key) / sqrt(64)    for every token t up to and including me
//   2. softmax the scores -> how much attention to pay to each token (they add up to 1)
//   3. my output = sum over t of  score[t] * (token t's value)   -> a weighted blend of values
// "Causal": a token may only look at itself and EARLIER tokens, never at future ones.
// The 12 heads each do this separately on their own slice of 64 numbers, so each head can look
// for a different kind of pattern.
//
// The new tokens sit at positions first_position, first_position + 1, ...; the keys and values of
// ALL positions (old and new) come from the cache. `score_rows` gives every thread its own row of
// context_length floats for its scores, so two threads never write to the same memory.
inline void attention(float* output, const float* query_key_value, const float* key_cache,
                      const float* value_cache, size_t num_new_tokens, size_t first_position,
                      size_t embedding_size, size_t num_heads, float* score_rows, size_t context_length) {
    const size_t C = embedding_size;
    const size_t head_size = C / num_heads;                          // 768 / 12 = 64
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));   // 1 / sqrt(64) = 1/8

    // collapse(2): treat every (token, head) pair as one job, and hand those jobs to the cores.
    // schedule(dynamic): hand them out one at a time, because later tokens look back further (more work).
#pragma omp parallel for collapse(2) schedule(dynamic) if (num_new_tokens * num_heads > 1)
    for (size_t token = 0; token < num_new_tokens; ++token) {
        for (size_t head = 0; head < num_heads; ++head) {
            float* my_scores = score_rows + current_thread_index() * context_length;   // this thread's private row
            const float* query = query_key_value + token * 3 * C + head * head_size;   // my query, this head's slice
            const size_t my_position = first_position + token;   // I can see positions 0 .. my_position

            // 1. one score per visible token
            for (size_t t = 0; t <= my_position; ++t) {
                const float* key = key_cache + t * C + head * head_size;
                my_scores[t] = dot_product(query, key, head_size) * scale;
            }

            // 2. scores -> weights that add up to 1
            softmax(my_scores, my_position + 1);

            // 3. blend the values
            float* head_output = output + token * C + head * head_size;
            for (size_t i = 0; i < head_size; ++i) head_output[i] = 0.0f;
            for (size_t t = 0; t <= my_position; ++t) {
                const float weight = my_scores[t];
                const float* value = value_cache + t * C + head * head_size;
                for (size_t i = 0; i < head_size; ++i) head_output[i] += weight * value[i];
            }
        }
    }
}

}  // namespace gpt2
