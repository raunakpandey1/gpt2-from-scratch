// attention.cuh: fast attention in ONE kernel, using "online softmax" (the FlashAttention idea).
//
// THE SLOW WAY (see attention_naive.cuh)
//   Kernel 1 writes every score (each new token vs each earlier token, per head) to the GPU's main
//   memory. Kernel 2 reads them back, does softmax, writes them again. Kernel 3 reads them again to
//   blend the values. For long texts, all this reading and writing is the slow part
//   (1024 tokens x 1024 tokens x 12 heads x 4 bytes = about 50 MB, moved 4 times).
//
// THE IDEA: NEVER STORE THE SCORES
//   Keys and values come into fast SHARED memory 32 at a time (a "tile"). Each query keeps just three
//   running numbers while the tiles stream past:
//       running_max  = the biggest score seen so far
//       running_sum  = the sum of exp(score - running_max) so far
//       output       = the sum of exp(score - running_max) * value so far   (64 numbers)
//   If a new tile contains a bigger score, the old running_sum and output were measured against the
//   OLD max, so we multiply them by rescale = exp(old_max - new_max) to "re-base" them on the new max.
//   (Why that works: exp(s - old_max) * exp(old_max - new_max) = exp(s - new_max).)
//   After the last tile: final output = output / running_sum. Exactly the same answer as softmax,
//   in ONE pass, with tiny memory.
//
// WHO DOES WHAT
//   grid  = (groups of 16 new tokens) x (12 heads),   block = 4 warps = 128 threads.
//   * one block handles 16 queries (new tokens) of ONE head; each warp handles 4 of those queries
//   * for each tile of 32 keys, lane j scores key j (a dot product of 64 numbers)
//   * then the warp combines: biggest score (warp_max), sum (warp_sum), and the blend
//     output += weight_j * value_j, where lane d looks after output numbers d and d + 32
// Causal mask: a query at position p only sees keys 0..p; tiles entirely in its future are never
// even loaded. The same code works for the prompt (many queries) and for one new token (1 query,
// keys from the KV cache).
#pragma once
#include "cuda_utils.cuh"
#include "reduce.cuh"

namespace flash {
constexpr int kHeadSize = 64;                                   // numbers per head (every GPT-2 size uses 64)
constexpr int kQueriesPerBlock = 16;                            // new tokens handled by one block
constexpr int kKeysPerTile = 32;                                // keys loaded at a time (= 32 lanes: one key per lane)
constexpr int kWarpsPerBlock = 4;
constexpr int kQueriesPerWarp = kQueriesPerBlock / kWarpsPerBlock;   // 4
}  // namespace flash

// __launch_bounds__(128) tells the compiler "never more than 128 threads per block", so it can give
// each thread more registers.
__global__ void __launch_bounds__(flash::kWarpsPerBlock * 32)
flash_attention_kernel(float* __restrict__ out, const float* __restrict__ query_key_value,
                       const float* __restrict__ key_cache, const float* __restrict__ value_cache,
                       int num_new, int first_position, int C) {
    using namespace flash;   // lets us write kHeadSize instead of flash::kHeadSize
    __shared__ float query_tile[kQueriesPerBlock][kHeadSize];
    __shared__ float key_tile[kKeysPerTile][kHeadSize + 1];   // +1 column: lane j reads row j; the shift avoids bank conflicts
    __shared__ float value_tile[kKeysPerTile][kHeadSize];     // read along a row by all lanes: no conflicts, no padding needed

    const int head = blockIdx.y, first_query = blockIdx.x * kQueriesPerBlock;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float scale = rsqrtf(static_cast<float>(kHeadSize));   // 1 / sqrt(64) = 0.125
    const int num_queries = min(kQueriesPerBlock, num_new - first_query);   // the last block may have fewer than 16

    // Copy this block's 16 queries into shared memory, already multiplied by 1/sqrt(64).
    for (int element = threadIdx.x; element < kQueriesPerBlock * kHeadSize; element += blockDim.x) {
        const int query = element / kHeadSize, d = element % kHeadSize;
        query_tile[query][d] = query < num_queries
            ? query_key_value[static_cast<size_t>(first_query + query) * 3 * C + head * kHeadSize + d] * scale : 0.f;
    }

    // The running numbers for each of this warp's 4 queries (kept in registers, the fastest memory).
    // output_low = output number `lane`, output_high = output number `lane + 32` (64 numbers, 32 lanes).
    float running_max[kQueriesPerWarp], running_sum[kQueriesPerWarp];
    float output_low[kQueriesPerWarp], output_high[kQueriesPerWarp];
#pragma unroll
    for (int slot = 0; slot < kQueriesPerWarp; ++slot) {
        running_max[slot] = -INFINITY; running_sum[slot] = 0.f; output_low[slot] = 0.f; output_high[slot] = 0.f;
    }

    const int last_visible_key = first_position + first_query + num_queries - 1;   // the newest position any query here may see
    for (int tile_start = 0; tile_start <= last_visible_key; tile_start += kKeysPerTile) {
        const int keys_in_tile = min(kKeysPerTile, last_visible_key + 1 - tile_start);
        __syncthreads();                                    // wait: everyone finished with the previous tile
        for (int element = threadIdx.x; element < kKeysPerTile * kHeadSize; element += blockDim.x) {   // copy 32 keys and values (coalesced)
            const int key_row = element / kHeadSize, d = element % kHeadSize;
            if (key_row < keys_in_tile) {
                key_tile[key_row][d] = key_cache[static_cast<size_t>(tile_start + key_row) * C + head * kHeadSize + d];
                value_tile[key_row][d] = value_cache[static_cast<size_t>(tile_start + key_row) * C + head * kHeadSize + d];
            }
        }
        __syncthreads();                                    // wait: the whole tile is copied

#pragma unroll
        for (int slot = 0; slot < kQueriesPerWarp; ++slot) {
            const int query = warp * kQueriesPerWarp + slot;
            if (query >= num_queries) continue;             // all 32 lanes skip together
            const int query_position = first_position + first_query + query;
            const int visible_keys = min(keys_in_tile, query_position - tile_start + 1);   // causal: keys in this tile I may see
            if (visible_keys <= 0) continue;

            float score = -INFINITY;                        // my lane's score (lane = which key in the tile)
            if (lane < visible_keys) {
                float dot = 0.f;
#pragma unroll 16
                for (int d = 0; d < kHeadSize; ++d) dot += query_tile[query][d] * key_tile[lane][d];
                score = dot;
            }
            const float new_max = fmaxf(running_max[slot], warp_max(score));        // new biggest score
            const float weight = lane < visible_keys ? __expf(score - new_max) : 0.f;   // my key's weight
            const float rescale = __expf(running_max[slot] - new_max);   // shrink factor for the old totals (1 if the max didn't change)
            running_sum[slot] = running_sum[slot] * rescale + warp_sum(weight);
            output_low[slot] *= rescale;
            output_high[slot] *= rescale;
            for (int key = 0; key < visible_keys; ++key) {
                const float key_weight = __shfl_sync(kAllLanes, weight, key);   // everyone reads key `key`'s weight from lane `key`
                output_low[slot] += key_weight * value_tile[key][lane];
                output_high[slot] += key_weight * value_tile[key][lane + 32];
            }
            running_max[slot] = new_max;
        }
    }

    // Finish: output = running output / running sum, for each query, written straight to main memory.
#pragma unroll
    for (int slot = 0; slot < kQueriesPerWarp; ++slot) {
        const int query = warp * kQueriesPerWarp + slot;
        if (query >= num_queries) continue;
        float* out_row = out + static_cast<size_t>(first_query + query) * C + head * kHeadSize;
        out_row[lane] = output_low[slot] / running_sum[slot];
        out_row[lane + 32] = output_high[slot] / running_sum[slot];
    }
}

// Start the kernel: one block per (group of 16 new tokens, head).
inline void launch_flash_attention(float* out, const float* query_key_value, const float* key_cache,
                                   const float* value_cache, int num_new, int first_position, int C, int num_heads) {
    dim3 blocks((num_new + flash::kQueriesPerBlock - 1) / flash::kQueriesPerBlock, num_heads);
    flash_attention_kernel<<<blocks, flash::kWarpsPerBlock * 32>>>(out, query_key_value, key_cache, value_cache,
                                                                   num_new, first_position, C);
    CUDA_CHECK_LAUNCH();
}
