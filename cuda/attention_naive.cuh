// attention_naive.cuh: the simple, easy-to-check attention, in 3 kernels:
//   1) scores = (query . key) / sqrt(64) for every (new token, earlier token) pair; future tokens get
//      -infinity (the causal mask)                                          -> written to GPU memory
//   2) softmax across each row of scores                                    -> written to GPU memory again
//   3) output = scores x values  (blend the values using the weights)
// Why keep it when attention.cuh is faster?
//   * it's a second, independent answer to check the fast kernel against
//   * --bench runs both, so you can SEE how much storing the scores costs
// The scores buffer holds num_heads x num_new x num_visible floats ("the attention matrix").
#pragma once
#include "cuda_utils.cuh"
#include "reduce.cuh"

// Kernel 1. One block per (new token, head); its 256 threads share out the earlier tokens.
__global__ void attention_scores_kernel(float* scores, const float* query_key_value, const float* key_cache,
                                        int num_new, int first_position, int C, int num_visible) {
    const int token = blockIdx.x, head = blockIdx.y, head_size = 64;
    const float* query = query_key_value + static_cast<size_t>(token) * 3 * C + head * head_size;
    float* score_row = scores + (static_cast<size_t>(head) * num_new + token) * num_visible;
    for (int t = threadIdx.x; t < num_visible; t += blockDim.x) {
        if (t > first_position + token) { score_row[t] = -INFINITY; continue; }   // causal mask: no peeking ahead
        const float* key = key_cache + static_cast<size_t>(t) * C + head * head_size;
        float dot = 0.f;
        for (int d = 0; d < head_size; ++d) dot += query[d] * key[d];
        score_row[t] = dot * 0.125f;   // 1/sqrt(64)
    }
}

// Kernel 2. One block per row: find the biggest score, exp(score - biggest), add up, divide.
// (__expf is the GPU's fast exp.)
__global__ void softmax_rows_kernel(float* scores, int num_visible) {
    float* row = scores + static_cast<size_t>(blockIdx.x) * num_visible;
    float biggest = -INFINITY;
    for (int t = threadIdx.x; t < num_visible; t += blockDim.x) biggest = fmaxf(biggest, row[t]);
    biggest = block_max(biggest);
    float sum = 0.f;
    for (int t = threadIdx.x; t < num_visible; t += blockDim.x) { float e = __expf(row[t] - biggest); row[t] = e; sum += e; }
    const float one_over_sum = 1.f / block_sum(sum);
    for (int t = threadIdx.x; t < num_visible; t += blockDim.x) row[t] *= one_over_sum;
}

// Kernel 3. One block per (new token, head); thread d makes output number d (64 threads).
__global__ void attention_blend_kernel(float* output, const float* scores, const float* value_cache, int num_new,
                                       int first_position, int C, int num_visible) {
    const int token = blockIdx.x, head = blockIdx.y, d = threadIdx.x, head_size = 64;
    const float* score_row = scores + (static_cast<size_t>(head) * num_new + token) * num_visible;
    float blended = 0.f;
    for (int t = 0; t <= first_position + token; ++t)
        blended += score_row[t] * value_cache[static_cast<size_t>(t) * C + head * head_size + d];
    output[static_cast<size_t>(token) * C + head * head_size + d] = blended;
}

// Start the three kernels in order. `scores` must have room for num_heads * num_new * (first_position + num_new) floats.
// dim3(a, b) = a 2-D grid of a x b blocks: blockIdx.x goes 0..a-1 and blockIdx.y goes 0..b-1.
inline void launch_naive_attention(float* output, float* scores, const float* query_key_value, const float* key_cache,
                                   const float* value_cache, int num_new, int first_position, int C, int num_heads) {
    const int num_visible = first_position + num_new;
    attention_scores_kernel<<<dim3(num_new, num_heads), 256>>>(scores, query_key_value, key_cache, num_new,
                                                                first_position, C, num_visible);
    softmax_rows_kernel<<<num_heads * num_new, 256>>>(scores, num_visible);
    attention_blend_kernel<<<dim3(num_new, num_heads), 64>>>(output, scores, value_cache, num_new, first_position, C,
                                                             num_visible);
    CUDA_CHECK_LAUNCH();
}
