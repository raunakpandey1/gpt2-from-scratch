// gpt2_cpu.hpp: the whole GPT-2 model running on the CPU. THE place to start reading.
//
// WHAT "INFERENCE" MEANS HERE
//   The model is already trained: its 124 million numbers ("weights") are fixed.
//   Inference = using those numbers to predict the next token. We repeat:
//   predict a token, add it to the text, predict again.
//
// HOW TO USE THIS CLASS
//   forward(tokens, count) feeds `count` NEW tokens that come right after everything fed so far,
//   and returns a score for every possible next token.
//     * prefill: forward(prompt, prompt_length)  - the whole prompt at once (lots of math)
//     * decode : forward(&next_token, 1)         - one new token at a time (lots of memory reading)
//   Every token's "key" and "value" are saved in the KV cache, so a decode step never redoes
//   work for old tokens. reset() empties the cache for a new prompt.
//
// THE HELPERS THIS FILE USES (each has its own file in common/, with a longer explanation)
//   MemoryMappedFile  opens the 500 MB weights file so it looks like one big array, without copying it.
//   ModelSizes        5 numbers read from the file: 12 layers, 12 heads, 768 numbers per token,
//                     1024 tokens max, 50,257 different tokens.
//   ModelWeights      one pointer per weight table, pointing straight into the mapped file.
//   MemoryBlock       one big piece of memory we cut all our working buffers from, once, at startup.
//   cpu_math.hpp      the actual math: linear, layer_norm, attention, softmax, gelu.
#pragma once
#include <stdexcept>   // std::runtime_error
#include <string>

#include "../common/cpu_math.hpp"
#include "../common/memory_block.hpp"
#include "../common/memory_mapped_file.hpp"
#include "../common/model_file_format.hpp"

namespace gpt2 {

class GPT2 {
public:
    // The constructor does all the setup ONCE: map the weights file, check it, and reserve every
    // working buffer. After this, generating text never asks the system for memory again.
    //
    // The part after the ':' builds the first three members, IN THE ORDER THEY ARE DECLARED at the
    // bottom of the class (weights_file_, then sizes_, then memory_). The order matters: sizes_ is
    // read from weights_file_, and memory_'s size depends on sizes_.
    explicit GPT2(const std::string& model_path)
        : weights_file_(model_path),
          sizes_(read_and_check_header(weights_file_.bytes(), weights_file_.size_in_bytes())),
          memory_(memory_needed_in_floats(sizes_)) {
        // Weights: every pointer points straight into the mapped file. Nothing is copied,
        // so "loading" 500 MB takes milliseconds.
        weights_ = find_weight_tables(weights_start(weights_file_.bytes()), sizes_);
        weights_size_in_bytes_ = count_weight_floats(sizes_) * sizeof(float);

        // Working buffers, sized for the longest possible text (1024 tokens), plus the KV cache.
        // All are cut from the one MemoryBlock and reused for every token.
        // (If you add or resize one here, do the same in memory_needed_in_floats() below.)
        const size_t max_tokens = sizes_.context_length;
        const size_t C = sizes_.embedding_size;   // 768 numbers per token
        const size_t num_layers = sizes_.num_layers;
        token_vectors_ = memory_.take_floats(max_tokens * C);
        normalized_ = memory_.take_floats(max_tokens * C);
        query_key_value_ = memory_.take_floats(max_tokens * 3 * C);
        attention_output_ = memory_.take_floats(max_tokens * C);
        layer_output_ = memory_.take_floats(max_tokens * C);
        mlp_hidden_ = memory_.take_floats(max_tokens * 4 * C);
        attention_scores_ = memory_.take_floats(num_threads() * max_tokens);
        next_token_scores_ = memory_.take_floats(sizes_.vocab_size);
        key_cache_ = memory_.take_floats(num_layers * max_tokens * C);
        value_cache_ = memory_.take_floats(num_layers * max_tokens * C);
    }

    // Small read-only helpers, used by main.cpp.
    const ModelSizes& sizes() const { return sizes_; }
    int tokens_in_cache() const { return tokens_in_cache_; }
    size_t weights_size_in_bytes() const { return weights_size_in_bytes_; }
    size_t memory_used_in_bytes() const { return memory_.bytes_used(); }

    // Start a new text. We don't need to wipe the cache: old entries will simply be overwritten.
    void reset() { tokens_in_cache_ = 0; }

    // forward(): push `count` new tokens through the whole model.
    // Returns 50,257 scores (one per token in the vocabulary): how likely each one is to come
    // right after the LAST of the new tokens. Higher score = more likely.
    //
    // This function is the table of contents of GPT-2. Each step is its own small function below.
    const float* forward(const int* new_tokens, int count) {
        check_new_tokens(new_tokens, count);
        const size_t num_new = count;
        const size_t first_position = tokens_in_cache_;   // where the first new token goes in the text

        // STEP 1: turn token ids into vectors of 768 numbers.
        embed_new_tokens(new_tokens, num_new, first_position);

        // STEP 2: the 12 transformer blocks. Each block = an attention part, then an MLP part.
        for (size_t layer = 0; layer < weights_.layers.size(); ++layer) {
            attention_part(layer, num_new, first_position);
            mlp_part(layer, num_new);
        }

        // STEP 3: score every vocabulary token as "the next token".
        score_last_token(num_new);

        tokens_in_cache_ += count;   // we've now seen `count` more tokens
        return next_token_scores_;
    }

private:
    // ---- the steps of forward(), in order ----

    // Safety checks: the text must fit in 1024 positions, and every id must be a real token.
    void check_new_tokens(const int* new_tokens, int count) const {
        if (count <= 0 || tokens_in_cache_ + count > sizes_.context_length)
            throw std::runtime_error("context window (context_length) exceeded");
        for (int i = 0; i < count; ++i)
            if (new_tokens[i] < 0 || new_tokens[i] >= sizes_.vocab_size)
                throw std::runtime_error("token id out of range");
    }

    // STEP 1, embeddings: each token's starting vector
    //   = its row in the token table (what the token MEANS)
    //   + the row for its position in the position table (WHERE it is in the text).
    void embed_new_tokens(const int* new_tokens, size_t num_new, size_t first_position) {
        const size_t C = sizes_.embedding_size;   // 768 numbers per token
        for (size_t i = 0; i < num_new; ++i) {
            const size_t token_id = new_tokens[i];
            const size_t position = first_position + i;
            const float* meaning = weights_.token_embedding_table + token_id * C;
            const float* where = weights_.position_embedding_table + position * C;
            float* token_vector = token_vectors_ + i * C;
            for (size_t j = 0; j < C; ++j) token_vector[j] = meaning[j] + where[j];
        }
    }

    // STEP 2a, attention part of one block: tokens look at earlier tokens.
    //   token_vectors += attn_output( attention( norm1(token_vectors) ) )
    // Like every part, it reads a LayerNorm-ed copy of the token vectors and ADDS its result back
    // onto them (the "residual" connection), instead of replacing them.
    void attention_part(size_t layer, size_t num_new, size_t first_position) {
        const LayerWeights& block = weights_.layers[layer];
        const size_t C = sizes_.embedding_size;
        const size_t max_tokens = sizes_.context_length;
        float* this_layer_keys = key_cache_ + layer * max_tokens * C;     // this layer's part of the KV cache
        float* this_layer_values = value_cache_ + layer * max_tokens * C;

        layer_norm(normalized_, token_vectors_, block.norm1_scale, block.norm1_shift, num_new, C);
        linear(query_key_value_, normalized_, block.qkv_weight, block.qkv_bias, num_new, 3 * C, C);
        save_keys_and_values(this_layer_keys, this_layer_values, query_key_value_, num_new, first_position, C);
        attention(attention_output_, query_key_value_, this_layer_keys, this_layer_values, num_new,
                  first_position, C, sizes_.num_heads, attention_scores_, max_tokens);
        linear(layer_output_, attention_output_, block.attn_output_weight, block.attn_output_bias, num_new, C, C);
        add_to(token_vectors_, layer_output_, num_new * C);
    }

    // STEP 2b, MLP part of one block: each token "thinks" on its own, without looking at other tokens.
    //   token_vectors += shrink( GELU( expand( norm2(token_vectors) ) ) )
    // (GELU is done inside the first linear() call: see its last argument, true.)
    void mlp_part(size_t layer, size_t num_new) {
        const LayerWeights& block = weights_.layers[layer];
        const size_t C = sizes_.embedding_size;

        layer_norm(normalized_, token_vectors_, block.norm2_scale, block.norm2_shift, num_new, C);
        linear(mlp_hidden_, normalized_, block.mlp_expand_weight, block.mlp_expand_bias, num_new, 4 * C, C,
               /*apply_gelu=*/true);
        linear(layer_output_, mlp_hidden_, block.mlp_shrink_weight, block.mlp_shrink_bias, num_new, C, 4 * C);
        add_to(token_vectors_, layer_output_, num_new * C);
    }

    // STEP 3, scores (the "LM head"): only the LAST token's vector predicts what comes next, so we
    // only score that one. Score of token v = dot product of (row v of the token table) and (the final
    // vector). Reusing the token table here is called "weight tying"; it saves a second 154 MB table.
    void score_last_token(size_t num_new) {
        const size_t C = sizes_.embedding_size;
        const float* last_token_vector = token_vectors_ + (num_new - 1) * C;
        layer_norm(normalized_, last_token_vector, weights_.final_norm_scale, weights_.final_norm_shift, 1, C);
        linear(next_token_scores_, normalized_, weights_.token_embedding_table, /*bias=*/nullptr, 1,
               sizes_.vocab_size, C);
    }

    // ---- setup helper ----

    // How big the MemoryBlock must be: add up every buffer the constructor takes from it.
    // Each buffer is rounded up to a multiple of 16 floats, exactly like take_floats() does.
    static size_t memory_needed_in_floats(const ModelSizes& sizes) {
        const size_t max_tokens = sizes.context_length;
        const size_t C = sizes.embedding_size;
        const size_t num_layers = sizes.num_layers;
        size_t total = 0;
        total += MemoryBlock::round_up_to_16_floats(max_tokens * C);              // token_vectors_
        total += MemoryBlock::round_up_to_16_floats(max_tokens * C);              // normalized_
        total += MemoryBlock::round_up_to_16_floats(max_tokens * 3 * C);          // query_key_value_
        total += MemoryBlock::round_up_to_16_floats(max_tokens * C);              // attention_output_
        total += MemoryBlock::round_up_to_16_floats(max_tokens * C);              // layer_output_
        total += MemoryBlock::round_up_to_16_floats(max_tokens * 4 * C);          // mlp_hidden_
        total += MemoryBlock::round_up_to_16_floats(num_threads() * max_tokens);  // attention_scores_
        total += MemoryBlock::round_up_to_16_floats(sizes.vocab_size);            // next_token_scores_
        total += MemoryBlock::round_up_to_16_floats(num_layers * max_tokens * C); // key_cache_
        total += MemoryBlock::round_up_to_16_floats(num_layers * max_tokens * C); // value_cache_
        return total;
    }

    // ---- set up once, in the constructor ----
    MemoryMappedFile weights_file_;      // the 500 MB weights file, mapped into memory (un-mapped automatically)
    ModelSizes sizes_;                   // layers, heads, embedding size, context length, vocab size
    MemoryBlock memory_;                 // the one big block all the buffers below are cut from
    ModelWeights weights_;               // where each weight table starts, inside weights_file_
    size_t weights_size_in_bytes_ = 0;   // about 500 MB for GPT-2 small

    // ---- changes as text is generated ----
    int tokens_in_cache_ = 0;            // how many tokens of the current text are already in the KV cache

    // ---- working buffers (all from memory_). "per token" means: max_tokens rows of this many floats ----
    float* token_vectors_ = nullptr;      // the main vector of each token, 768 per token. Each layer ADDS to it.
                                          //   (Often called "x" or "the residual stream".)
    float* normalized_ = nullptr;         // token_vectors_ after LayerNorm, 768 per token
    float* query_key_value_ = nullptr;    // each token's query | key | value side by side, 3 x 768 per token
    float* attention_output_ = nullptr;   // what attention collected for each token, 768 per token
    float* layer_output_ = nullptr;       // a part's result before it's added to token_vectors_, 768 per token
    float* mlp_hidden_ = nullptr;         // the MLP's wide middle layer, 3072 (4 x 768) per token
    float* attention_scores_ = nullptr;   // one row of up to 1024 scores per CPU thread (see attention())
    float* next_token_scores_ = nullptr;  // the final answer: one score per vocabulary token (50,257). Also called "logits".
    float* key_cache_ = nullptr;          // saved keys: every layer, every position, 768 each
    float* value_cache_ = nullptr;        // saved values: same shape as key_cache_
};

}  // namespace gpt2
