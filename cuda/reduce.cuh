// reduce.cuh: add up (or find the biggest of) many numbers, using many GPU threads together.
// ("Reduce" = turn many numbers into one.) LayerNorm, softmax and argmax all need this.
//
// WARP: the GPU runs threads in groups of 32 called a warp. All 32 do the same instruction at the
// same moment. A thread's position inside its warp is its "lane" (0..31):
//     lane = threadIdx.x % 32        warp number inside the block = threadIdx.x / 32
//
// SHUFFLE: __shfl_xor_sync(mask, value, distance) lets a thread read `value` straight out of
// another lane's register: the lane whose number is (my lane XOR distance). No shared memory, no waiting.
//
// THE BUTTERFLY (distance 16, 8, 4, 2, 1): in step 1 every lane adds the value of the lane 16 away;
// in step 2, the lane 8 away; and so on. After 5 steps EVERY lane holds the total of all 32.
// Like 32 people pairing up and swapping running totals.
//
//   step distance 16: lane 0 <-> 16, 1 <-> 17, ...   (each lane now has the sum of 2 values)
//   step distance  8: lane 0 <-> 8,  1 <-> 9,  ...   (sum of 4 values)
//   ...after distance 1: every lane has the sum of all 32.
//
// WORDS USED BELOW
//   __device__          runs on the GPU, and is called from GPU code (not from the CPU)
//   __forceinline__     paste the function body into the caller (no function-call cost)
//   #pragma unroll      write the loop out 5 times instead of looping (it's a tiny fixed loop)
//   __shared__          memory shared by all threads of ONE block; small (KBs) but very fast
//   __syncthreads()     "everyone in this block wait here until all threads have arrived"
#pragma once
#include <cuda_runtime.h>

constexpr unsigned kAllLanes = 0xffffffffu;   // a mask with all 32 bits set: "all 32 lanes take part"

// Sum of `value` over the 32 lanes of a warp; every lane gets the answer.
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int distance = 16; distance > 0; distance /= 2) value += __shfl_xor_sync(kAllLanes, value, distance);
    return value;
}

// Same butterfly, but keep the bigger value instead of adding.
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int distance = 16; distance > 0; distance /= 2) value = fmaxf(value, __shfl_xor_sync(kAllLanes, value, distance));
    return value;
}

// Sum over a whole BLOCK (up to 1024 threads = up to 32 warps). Every thread gets the result.
//   1) each warp adds up its own 32 values with shuffles
//   2) lane 0 of each warp writes its warp's total into shared memory
//   3) every warp reads those (at most 32) totals and adds them up with shuffles again
__device__ __forceinline__ float block_sum(float value) {
    __shared__ float warp_totals[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, num_warps = (blockDim.x + 31) / 32;
    value = warp_sum(value);
    __syncthreads();                      // wait, in case a previous block_sum is still reading warp_totals[]
    if (lane == 0) warp_totals[warp] = value;
    __syncthreads();                      // wait until every warp has written its total
    value = lane < num_warps ? warp_totals[lane] : 0.f;
    return warp_sum(value);
}

// Biggest value over a whole block. Same three steps as block_sum.
__device__ __forceinline__ float block_max(float value) {
    __shared__ float warp_maxes[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, num_warps = (blockDim.x + 31) / 32;
    value = warp_max(value);
    __syncthreads();
    if (lane == 0) warp_maxes[warp] = value;
    __syncthreads();
    value = lane < num_warps ? warp_maxes[lane] : -INFINITY;
    return warp_max(value);
}
