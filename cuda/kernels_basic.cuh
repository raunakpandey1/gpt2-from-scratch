// kernels_basic.cuh: the small GPU jobs: embedding, LayerNorm, residual add, saving to the KV cache,
// adding bias (+GELU), and finding the top token.
//
// WHAT A KERNEL IS
//   A kernel is a function that runs on the GPU, copied onto thousands of threads at once. Every
//   thread runs the SAME code; the only difference is its id numbers, which it uses to pick its own
//   piece of the work. Threads are grouped into BLOCKS, and all the blocks together are the GRID.
//     blockIdx.x   which block am I in?               gridDim.x   how many blocks are there?
//     threadIdx.x  which thread am I inside my block?  blockDim.x  how many threads per block?
//   __global__ marks a kernel: it is started from the CPU and runs on the GPU.
//   kernel<<<number_of_blocks, threads_per_block>>>(arguments) is how the CPU starts one.
//
// THE "STRIDE LOOP" PATTERN USED BELOW
//   for (int c = threadIdx.x; c < C; c += blockDim.x)
//   With 256 threads and C = 768: thread 0 does c = 0, 256, 512; thread 1 does c = 1, 257, 513; ...
//   Neighbouring threads read neighbouring floats at the same moment, so the GPU can merge the 32 reads
//   of a warp into a few big reads ("coalesced" memory access). That's the #1 rule of fast GPU memory.
//
// static_cast<size_t>(x) * C: turn the int into a 64-bit size_t BEFORE multiplying, so a big offset
// can't overflow a 32-bit int.
#pragma once
#include "reduce.cuh"

// GELU on the GPU: the same formula as gelu() in common/cpu_math.hpp.
__device__ __forceinline__ float gelu_on_gpu(float x) {
    const float sqrt_2_over_pi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

// Embedding: token_vectors[i] = token table row + position table row.  One block per token.
__global__ void embedding_kernel(float* token_vectors, const int* token_ids, const float* token_table,
                                 const float* position_table, int first_position, int C) {
    const int i = blockIdx.x;   // which new token this block handles
    const float* meaning = token_table + static_cast<size_t>(token_ids[i]) * C;
    const float* where = position_table + static_cast<size_t>(first_position + i) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
        token_vectors[static_cast<size_t>(i) * C + c] = meaning[c] + where[c];
}

// LayerNorm, one block per token: the threads add up the row together (block_sum) to get the
// average, then again to get the spread, then each thread rescales its own numbers.
__global__ void layer_norm_kernel(float* output, const float* input, const float* scale, const float* shift, int C) {
    const float* in_row = input + static_cast<size_t>(blockIdx.x) * C;
    float* out_row = output + static_cast<size_t>(blockIdx.x) * C;
    float my_sum = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) my_sum += in_row[c];
    const float mean = block_sum(my_sum) / C;
    float my_squares = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) { float distance = in_row[c] - mean; my_squares += distance * distance; }
    const float one_over_std = rsqrtf(block_sum(my_squares) / C + 1e-5f);   // rsqrtf(x) = 1 / sqrt(x), in one instruction
    for (int c = threadIdx.x; c < C; c += blockDim.x) out_row[c] = (in_row[c] - mean) * one_over_std * scale[c] + shift[c];
}

// target += values (the residual add). A "grid-stride loop": each thread handles element i, then jumps
// ahead by the total number of threads in the grid, so ANY size works with ANY number of blocks.
__global__ void residual_add_kernel(float* target, const float* values, size_t count) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < count;
         i += static_cast<size_t>(gridDim.x) * blockDim.x)
        target[i] += values[i];
}

// Save each new token's key and value (from its [query | key | value] row) into the KV cache.
// One block per new token.
__global__ void save_keys_and_values_kernel(float* key_cache, float* value_cache, const float* query_key_value,
                                            int first_position, int C) {
    const int i = blockIdx.x;
    const float* row = query_key_value + static_cast<size_t>(i) * 3 * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        key_cache[static_cast<size_t>(first_position + i) * C + c] = row[C + c];        // skip the query
        value_cache[static_cast<size_t>(first_position + i) * C + c] = row[2 * C + c];  // skip query and key
    }
}

// Add bias (and maybe GELU) as a separate pass. Only needed with cuBLAS (NVIDIA's library), which
// can't do our bias/GELU itself. My own matmul kernels do this step inside, for free ("fused").
__global__ void add_bias_and_gelu_kernel(float* output, const float* bias, int num_tokens, int out_size, bool gelu) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < static_cast<size_t>(num_tokens) * out_size;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float value = output[i] + (bias ? bias[i % out_size] : 0.f);
        output[i] = gelu ? gelu_on_gpu(value) : value;
    }
}

// Argmax: which token has the highest score? (greedy decoding, done on the GPU)
// Each thread scans every 1024th score and remembers its best (value, index). Then the 32 lanes of
// each warp compare their bests with shuffles, then the warp winners are compared. Ties go to the
// smaller index, so the answer matches the CPU's.
// WHY ON THE GPU: then only 4 bytes (one int) travel back to the CPU, not 50,257 scores.
__global__ void argmax_kernel(int* best_token_out, const float* scores, int count) {
    float best_value = -INFINITY;
    int best_index = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        if (scores[i] > best_value) { best_value = scores[i]; best_index = i; }

    // Step 1: the best inside each warp (butterfly, like warp_sum, but on (value, index) pairs).
    for (int distance = 16; distance > 0; distance /= 2) {
        float other_value = __shfl_xor_sync(kAllLanes, best_value, distance);
        int other_index = __shfl_xor_sync(kAllLanes, best_index, distance);
        if (other_value > best_value || (other_value == best_value && other_index < best_index)) {
            best_value = other_value;
            best_index = other_index;
        }
    }

    // Step 2: lane 0 of every warp writes its warp's winner to shared memory.
    __shared__ float warp_best_value[32];
    __shared__ int warp_best_index[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) { warp_best_value[warp] = best_value; warp_best_index[warp] = best_index; }
    __syncthreads();

    // Step 3: warp 0 compares the warp winners, the same way.
    if (warp == 0) {
        const int num_warps = blockDim.x / 32;
        best_value = lane < num_warps ? warp_best_value[lane] : -INFINITY;
        best_index = lane < num_warps ? warp_best_index[lane] : 0;
        for (int distance = 16; distance > 0; distance /= 2) {
            float other_value = __shfl_xor_sync(kAllLanes, best_value, distance);
            int other_index = __shfl_xor_sync(kAllLanes, best_index, distance);
            if (other_value > best_value || (other_value == best_value && other_index < best_index)) {
                best_value = other_value;
                best_index = other_index;
            }
        }
        if (lane == 0) *best_token_out = best_index;
    }
}
