// gpt2_cuda.cuh: the same GPT-2 model as cpu/gpt2_cpu.hpp, but running on an NVIDIA GPU.
// Read gpt2_cpu.hpp first: the steps and the buffer names are the same, only here each step is a
// GPU kernel launch instead of a CPU loop:
//   embedding -> 12 x [LayerNorm, QKV matmul, save K/V, attention, matmul, +residual,
//                      LayerNorm, matmul + GELU (in one kernel), matmul, +residual]
//             -> final LayerNorm -> scores (the "LM head")
// The big rule for GPU speed: DON'T MOVE DATA BACK AND FORTH between CPU and GPU.
//   * all 500 MB of weights are copied to the GPU ONCE, at startup, in one big copy
//   * every working buffer and the KV cache are reserved ONCE, on the GPU
//   * per new token, only the token id goes to the GPU, and (greedy mode) only the chosen id
//     (4 bytes) comes back
// Kernel launches are queued: the CPU fires them off without waiting, and the GPU runs them in order.
#pragma once
#include <stdexcept>
#include <string>
#include <vector>

#include "../common/memory_mapped_file.hpp"
#include "../common/model_file_format.hpp"
#include "attention.cuh"
#include "attention_naive.cuh"
#include "kernels_basic.cuh"
#include "matmul.cuh"

// cuBLAS (NVIDIA's own matrix library) is optional. CMake turns it on by default when CUDA is found
// (USE_CUBLAS=ON), so --matmul cublas can compare my kernels against it (a "baseline").
#ifdef USE_CUBLAS
#include <cublas_v2.h>
#define CUBLAS_CHECK(call)                                                                              \
    do {                                                                                                \
        cublasStatus_t status = (call);                                                                 \
        if (status != CUBLAS_STATUS_SUCCESS) {                                                          \
            std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", static_cast<int>(status), __FILE__, __LINE__); \
            std::exit(1);                                                                               \
        }                                                                                               \
    } while (0)
#endif

namespace gpt2 {

class GPT2Cuda {
public:
    // Setup, done once: read the file, copy all weights to the GPU, reserve every GPU buffer.
    explicit GPT2Cuda(const std::string& model_path, bool naive_attention = false, bool use_cublas = false)
        : naive_attention_(naive_attention), use_cublas_(use_cublas) {
        MemoryMappedFile file(model_path);   // mapped only during setup; un-mapped when the constructor ends
        sizes_ = read_and_check_header(file.bytes(), file.size_in_bytes());
        if (sizes_.head_size() != flash::kHeadSize)   // the fast attention kernel is written for 64 numbers per head
            throw std::runtime_error("CUDA engine expects head_size 64");

        // Weights: ONE big copy of everything after the header, then the same find_weight_tables() as the
        // CPU, but starting from the GPU address. So every pointer in weights_ points into GPU memory.
        const size_t total_floats = count_weight_floats(sizes_);
        all_weights_.allocate(total_floats);
        all_weights_.upload(weights_start(file.bytes()), total_floats);   // one copy, not 148 small ones
        weights_ = find_weight_tables(all_weights_.get(), sizes_);
        weights_size_in_bytes_ = total_floats * sizeof(float);

        // Same working buffers as the CPU engine (see gpt2_cpu.hpp for what each one holds), but in GPU memory.
        const size_t max_tokens = sizes_.context_length;
        const size_t C = sizes_.embedding_size;
        const size_t num_layers = sizes_.num_layers;
        token_vectors_.allocate(max_tokens * C);
        normalized_.allocate(max_tokens * C);
        query_key_value_.allocate(max_tokens * 3 * C);
        attention_output_.allocate(max_tokens * C);
        layer_output_.allocate(max_tokens * C);
        mlp_hidden_.allocate(max_tokens * 4 * C);
        next_token_scores_.allocate(sizes_.vocab_size);
        token_ids_.allocate(max_tokens);   // the token ids we send up
        chosen_token_.allocate(1);         // the chosen token id we send back
        key_cache_.allocate(num_layers * max_tokens * C);
        value_cache_.allocate(num_layers * max_tokens * C);
        if (naive_attention_)              // only the slow attention needs room for every score
            attention_scores_.allocate(static_cast<size_t>(sizes_.num_heads) * max_tokens * max_tokens);
#ifdef USE_CUBLAS
        if (use_cublas_) CUBLAS_CHECK(cublasCreate(&cublas_));
#else
        if (use_cublas_) throw std::runtime_error("rebuild with -DUSE_CUBLAS to use --matmul cublas");
#endif
    }

    // The DeviceBuffers free themselves; only the cuBLAS handle needs manual clean-up.
    ~GPT2Cuda() {
#ifdef USE_CUBLAS
        if (cublas_ != nullptr) cublasDestroy(cublas_);
#endif
    }
    GPT2Cuda(const GPT2Cuda&) = delete;
    GPT2Cuda& operator=(const GPT2Cuda&) = delete;

    const ModelSizes& sizes() const { return sizes_; }
    size_t weights_size_in_bytes() const { return weights_size_in_bytes_; }
    int tokens_in_cache() const { return tokens_in_cache_; }
    void reset() { tokens_in_cache_ = 0; }

    // forward(): same job as the CPU version, same steps. The scores stay on the GPU (no copy back),
    // because usually we only need the top token, which argmax() finds on the GPU.
    void forward(const int* cpu_token_ids, int count) {
        if (count <= 0 || tokens_in_cache_ + count > sizes_.context_length)
            throw std::runtime_error("context window exceeded");
        token_ids_.upload(cpu_token_ids, count);   // the only CPU -> GPU copy per step
        const int first_position = tokens_in_cache_;

        embed_new_tokens(count, first_position);                             // STEP 1
        for (size_t layer = 0; layer < weights_.layers.size(); ++layer) {   // STEP 2
            attention_part(layer, count, first_position);
            mlp_part(layer, count);
        }
        score_last_token(count);                                             // STEP 3

        CUDA_CHECK_LAUNCH();
        tokens_in_cache_ += count;
    }

    // Greedy choice: find the top token ON the GPU and copy back just its id (4 bytes).
    int argmax() {
        argmax_kernel<<<1, 1024>>>(chosen_token_.get(), next_token_scores_.get(), sizes_.vocab_size);
        CUDA_CHECK_LAUNCH();
        int id = 0;
        chosen_token_.download(&id, 1);
        return id;
    }

    // Copy all 50,257 scores to the CPU. Only used when sampling randomly, or for testing.
    void scores_to_host(std::vector<float>& out) {
        out.resize(sizes_.vocab_size);
        next_token_scores_.download(out.data(), sizes_.vocab_size);
    }

private:
    // ---- the steps of forward(), in order. <<<blocks, threads>>> = how many copies of the kernel to start ----

    // STEP 1: token row + position row, one block of 256 threads per new token.
    void embed_new_tokens(int count, int first_position) {
        embedding_kernel<<<count, 256>>>(token_vectors_.get(), token_ids_.get(), weights_.token_embedding_table,
                                         weights_.position_embedding_table, first_position, sizes_.embedding_size);
        CUDA_CHECK_LAUNCH();
    }

    // STEP 2a: the attention part of one block. Same 6 calls as attention_part() in gpt2_cpu.hpp.
    void attention_part(size_t layer, int count, int first_position) {
        const LayerWeights& block = weights_.layers[layer];
        const int C = sizes_.embedding_size;
        float* this_layer_keys = key_cache_.get() + layer * sizes_.context_length * C;
        float* this_layer_values = value_cache_.get() + layer * sizes_.context_length * C;

        layer_norm_kernel<<<count, 256>>>(normalized_.get(), token_vectors_.get(), block.norm1_scale, block.norm1_shift, C);
        linear(query_key_value_.get(), normalized_.get(), block.qkv_weight, block.qkv_bias, count, 3 * C, C, false);
        save_keys_and_values_kernel<<<count, 256>>>(this_layer_keys, this_layer_values, query_key_value_.get(),
                                                    first_position, C);
        if (naive_attention_)
            launch_naive_attention(attention_output_.get(), attention_scores_.get(), query_key_value_.get(),
                                   this_layer_keys, this_layer_values, count, first_position, C, sizes_.num_heads);
        else
            launch_flash_attention(attention_output_.get(), query_key_value_.get(), this_layer_keys,
                                   this_layer_values, count, first_position, C, sizes_.num_heads);
        linear(layer_output_.get(), attention_output_.get(), block.attn_output_weight, block.attn_output_bias, count, C, C,
               false);
        residual_add_kernel<<<256, 256>>>(token_vectors_.get(), layer_output_.get(), static_cast<size_t>(count) * C);
    }

    // STEP 2b: the MLP part of one block. GELU is fused into the first matmul (the last argument, true).
    void mlp_part(size_t layer, int count) {
        const LayerWeights& block = weights_.layers[layer];
        const int C = sizes_.embedding_size;
        layer_norm_kernel<<<count, 256>>>(normalized_.get(), token_vectors_.get(), block.norm2_scale, block.norm2_shift, C);
        linear(mlp_hidden_.get(), normalized_.get(), block.mlp_expand_weight, block.mlp_expand_bias, count, 4 * C, C,
               /*gelu=*/true);
        linear(layer_output_.get(), mlp_hidden_.get(), block.mlp_shrink_weight, block.mlp_shrink_bias, count, C, 4 * C,
               false);
        residual_add_kernel<<<256, 256>>>(token_vectors_.get(), layer_output_.get(), static_cast<size_t>(count) * C);
    }

    // STEP 3 (the LM head): final LayerNorm and scores, only for the last token: 50,257 dot products
    // with the token table (weight tying, like the CPU).
    void score_last_token(int count) {
        const int C = sizes_.embedding_size;
        const float* last_token_vector = token_vectors_.get() + static_cast<size_t>(count - 1) * C;
        layer_norm_kernel<<<1, 256>>>(normalized_.get(), last_token_vector, weights_.final_norm_scale,
                                      weights_.final_norm_shift, C);
        linear(next_token_scores_.get(), normalized_.get(), weights_.token_embedding_table, nullptr, 1,
               sizes_.vocab_size, C, false);
    }

    // linear(): use my kernels (matmul.cuh), or cuBLAS to compare speed.
    // cuBLAS stores matrices column by column (Fortran style); we store them row by row. A row-by-row
    // matrix read column by column is its transpose, so we ask cuBLAS for
    // output^T = weight x input^T, which is exactly our output laid out row by row. (CUBLAS_OP_T flips weight.)
    void linear(float* output, const float* input, const float* weight, const float* bias, int num_tokens,
                int out_size, int in_size, bool gelu) {
#ifdef USE_CUBLAS
        if (use_cublas_) {
            const float one = 1.f, zero = 0.f;
            CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, out_size, num_tokens, in_size, &one, weight,
                                     in_size, input, in_size, &zero, output, out_size));
            // cuBLAS can't add our bias or GELU, so that's a separate extra pass (my kernel does it for free).
            add_bias_and_gelu_kernel<<<256, 256>>>(output, bias, num_tokens, out_size, gelu);
            CUDA_CHECK_LAUNCH();
            return;
        }
#endif
        launch_linear(output, input, weight, bias, num_tokens, out_size, in_size, gelu);
    }

    // ---- set up once ----
    ModelSizes sizes_;
    bool naive_attention_, use_cublas_;
    DeviceBuffer<float> all_weights_;   // every weight table, in one big piece of GPU memory
    ModelWeights weights_;              // where each table starts inside all_weights_
    size_t weights_size_in_bytes_ = 0;

    // ---- changes as text is generated ----
    int tokens_in_cache_ = 0;

    // ---- working buffers on the GPU: same names and meanings as in gpt2_cpu.hpp ----
    DeviceBuffer<float> token_vectors_, normalized_, query_key_value_, attention_output_, layer_output_, mlp_hidden_;
    DeviceBuffer<float> next_token_scores_, key_cache_, value_cache_;
    DeviceBuffer<float> attention_scores_;   // only for --attention naive: every head's full score grid
    DeviceBuffer<int> token_ids_, chosen_token_;
#ifdef USE_CUBLAS
    cublasHandle_t cublas_ = nullptr;
#endif
};

}  // namespace gpt2
