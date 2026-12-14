// matmul.cuh: the linear layers on the GPU.   output = input x weight(transposed) + bias   (optionally GELU)
//   input  : num_tokens rows x in_size numbers
//   weight : out_size rows x in_size numbers   (one row per output number, [out][in] like the CPU)
//   output : num_tokens rows x out_size numbers
// Each output[t][o] is one dot product: row t of input with row o of weight. Same as linear() on the CPU.
//
// Two kernels, picked by how many tokens we have:
//
//  * matmul_tiled  (num_tokens > 1: the prompt, "prefill")
//    A block of 32 x 32 threads makes a 32 x 32 patch of the output. Reading from the GPU's big main
//    memory ("global memory") is slow. So the block first copies one 32 x 32 TILE of the input and one
//    of the weights into SHARED memory (small, fast, on the chip), waits for everyone, and then every
//    thread uses those tiles 32 times. Reads from main memory drop about 32x. Then it slides along to
//    the next tile. This is "shared-memory tiling".
//
//  * gemv_warp     (num_tokens == 1: one new token, "decode")
//    gemv = GEneral Matrix times Vector. Now each weight is used only ONCE, so tiles can't help. The only
//    goal is to read the weights as fast as memory allows. One warp (32 threads) handles one output row:
//    the 32 threads read the row side by side, 4 floats per read (float4), then add up with a shuffle.
//
// Both add the bias and GELU right before writing the answer ("kernel fusion"), so the result never
// makes an extra round trip through slow memory.
#pragma once
#include "cuda_utils.cuh"
#include "kernels_basic.cuh"

#ifndef MATMUL_TILE
#define MATMUL_TILE 32   // tile size. Build with -DMATMUL_TILE=16 to try 16x16 tiles (changes occupancy)
#endif

// template <int TILE, bool GELU>: TILE and GELU are fixed while COMPILING, like a constant, not passed at
// run time. So the compiler knows the inner loop runs exactly TILE times and can unroll it, and when
// GELU is false the GELU code disappears completely. We build 2 versions: GELU on, GELU off.
// __restrict__ promises these pointers don't overlap, which lets the compiler load more freely.
template <int TILE, bool GELU>
__global__ void matmul_tiled(float* __restrict__ output, const float* __restrict__ input, const float* __restrict__ weight,
                             const float* __restrict__ bias, int num_tokens, int out_size, int in_size) {
    // Why TILE + 1 columns? Shared memory is split into 32 "banks"; two threads reading the same bank at
    // once must take turns. Thread col_in_tile reads weight_tile[col_in_tile][k]: with exactly 32 columns,
    // rows are 32 floats apart, so all 32 threads would hit ONE bank and wait in line. One extra column
    // shifts each row by one bank, so all 32 reads happen at once. (The "bank conflict" fix.)
    __shared__ float input_tile[TILE][TILE + 1];
    __shared__ float weight_tile[TILE][TILE + 1];
    const int col_in_tile = threadIdx.x, row_in_tile = threadIdx.y;   // my position inside the 32 x 32 block
    const int token = blockIdx.y * TILE + row_in_tile;                // which token (output row) I compute
    const int out = blockIdx.x * TILE + col_in_tile;                  // which output number (column) I compute
    const int weight_row_to_copy = blockIdx.x * TILE + row_in_tile;  // which weight row I help COPY into the tile
    float sum = 0.f;                                                  // my running total for output[token][out]
    for (int tile_start = 0; tile_start < in_size; tile_start += TILE) {   // slide along the inputs, one tile at a time
        // Copy: neighbouring threads read neighbouring floats (coalesced). Anything past the edge of the
        // matrix becomes 0, so sizes that aren't multiples of 32 still work.
        input_tile[row_in_tile][col_in_tile] = (token < num_tokens && tile_start + col_in_tile < in_size)
            ? input[static_cast<size_t>(token) * in_size + tile_start + col_in_tile] : 0.f;
        weight_tile[row_in_tile][col_in_tile] = (weight_row_to_copy < out_size && tile_start + col_in_tile < in_size)
            ? weight[static_cast<size_t>(weight_row_to_copy) * in_size + tile_start + col_in_tile] : 0.f;
        __syncthreads();                          // wait until the whole tile is copied
#pragma unroll
        for (int k = 0; k < TILE; ++k) sum += input_tile[row_in_tile][k] * weight_tile[col_in_tile][k];   // use the fast copies
        __syncthreads();                          // wait until everyone is done before the next copy overwrites the tile
    }
    if (token < num_tokens && out < out_size) {   // threads past the edge just don't write
        float value = sum + (bias ? bias[out] : 0.f);
        output[static_cast<size_t>(token) * out_size + out] = GELU ? gelu_on_gpu(value) : value;
    }
}

// gemv_warp: one warp makes one output number (for a single token).
template <bool GELU>
__global__ void gemv_warp(float* __restrict__ output, const float* __restrict__ input, const float* __restrict__ weight,
                          const float* __restrict__ bias, int out_size, int in_size) {
    const int out = (blockIdx.x * blockDim.x + threadIdx.x) / 32;   // my warp's number = the output row I make
    const int lane = threadIdx.x % 32;
    if (out >= out_size) return;              // extra warps past the last row stop (the whole warp together)
    const float* weight_row = weight + static_cast<size_t>(out) * in_size;
    float sum = 0.f;
    if ((in_size & 3) == 0) {
        // in_size is a multiple of 4 (& 3 keeps the last 2 bits): read 4 floats per instruction.
        // A float4 is 4 floats side by side (.x .y .z .w); reinterpret_cast says "read this memory as float4s".
        const float4* weight_row4 = reinterpret_cast<const float4*>(weight_row);
        const float4* input4 = reinterpret_cast<const float4*>(input);
        for (int k = lane; k < in_size / 4; k += 32) {   // lane 0 reads group 0, lane 1 group 1, ... then jump 32
            float4 w = weight_row4[k], x = input4[k];
            sum += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    } else {
        for (int k = lane; k < in_size; k += 32) sum += weight_row[k] * input[k];
    }
    sum = warp_sum(sum);                      // add the 32 lanes' partial sums together
    if (lane == 0) {                          // one lane writes the answer
        float value = sum + (bias ? bias[out] : 0.f);
        output[out] = GELU ? gelu_on_gpu(value) : value;
    }
}

// launch_linear: called from the CPU. Picks the right kernel and how many blocks to start.
inline void launch_linear(float* output, const float* input, const float* weight, const float* bias,
                          int num_tokens, int out_size, int in_size, bool gelu) {
    if (num_tokens == 1) {
        const int threads = 256, rows_per_block = threads / 32;   // 8 warps = 8 output rows per block
        const int blocks = (out_size + rows_per_block - 1) / rows_per_block;
        if (gelu) gemv_warp<true><<<blocks, threads>>>(output, input, weight, bias, out_size, in_size);
        else gemv_warp<false><<<blocks, threads>>>(output, input, weight, bias, out_size, in_size);
    } else {
        constexpr int T = MATMUL_TILE;
        dim3 threads_per_block(T, T);                                       // 32 x 32 = 1024 threads (2-D)
        dim3 blocks((out_size + T - 1) / T, (num_tokens + T - 1) / T);      // enough blocks to cover the output
        if (gelu) matmul_tiled<T, true><<<blocks, threads_per_block>>>(output, input, weight, bias, num_tokens, out_size, in_size);
        else matmul_tiled<T, false><<<blocks, threads_per_block>>>(output, input, weight, bias, num_tokens, out_size, in_size);
    }
    CUDA_CHECK_LAUNCH();
}
