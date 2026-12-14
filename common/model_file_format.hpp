// model_file_format.hpp: what is inside our weights file (gpt2_124M.bin), and how we find each table in it.
// Both the CPU and the CUDA engine use this file. scripts/export_gpt2.py is what writes the weights file.
//
// THIS FILE GIVES YOU THREE THINGS
//   1. ModelSizes      the 5 numbers that describe the model's shape (12 layers, 768 numbers per token, ...)
//   2. ModelWeights    one pointer per weight table: "where in memory does table X start?"
//   3. Three functions that fill those in:
//        read_and_check_header()   reads ModelSizes from the start of the file
//        weights_start()           where the first weight sits (right after the header)
//        find_weight_tables()      walks through the file and fills in ModelWeights
//
// WHAT IS IN THE FILE, BYTE BY BYTE
//   bytes 0..255    the HEADER:
//                     bytes 0-3    a "magic number": the letters G P T 2. It proves this is our kind of file.
//                     bytes 4-7    the format version (1)
//                     bytes 8-27   five whole numbers: layers, heads, embedding size, context length, vocab size
//                     the rest     zeros (unused)
//   byte 256 on     the WEIGHTS: every table, one after another, in a FIXED order (see find_weight_tables()).
//                   A table is just a long list of floats (4 bytes each). After each table we add zeros
//                   so its length is a multiple of 16 floats (64 bytes). That way every table starts at a
//                   tidy address that is a multiple of 64.
//
// WHY A FIXED ORDER?
//   Then we never search for anything. Once we know the 5 sizes, we can work out exactly where every
//   table starts, so "loading" a table is just: start of the weights + how many floats come before it.
//
// HOW A 2-D TABLE IS STORED ("[O][I]" in the comments below)
//   A table written [3C][C] is a grid with 3C rows and C columns, stored row after row:
//   all of row 0, then all of row 1, and so on. A layer computes  output = W * input, and each output
//   number uses ONE row of W. Keeping each row's numbers next to each other lets the CPU read a row in
//   one smooth stream, which is fast. (Hugging Face stores these tables the other way round, [in][out];
//   our Python exporter flips them before writing.)
//
// LETTERS USED IN THE SHAPE COMMENTS: C = embedding_size (768), vocab = vocab_size (50,257),
// ctx = context_length (1024).
#pragma once
#include <cstdint>    // uint32_t, int32_t: whole numbers that are exactly 4 bytes long
#include <cstring>    // std::memcpy
#include <stdexcept>  // std::runtime_error
#include <vector>

namespace gpt2 {

constexpr uint32_t kMagicNumber = 0x32545047u;   // the 4 bytes 'G','P','T','2' read as one number
constexpr uint32_t kFormatVersion = 1;
constexpr size_t kHeaderBytes = 256;             // the weights start this many bytes into the file

// ---------------------------------------------------------------------------------------------
// 1. ModelSizes: the shape of the model. For GPT-2 small the values are in brackets.
//    (In other GPT-2 code you'll often see these called n_layer, n_head, n_embd, n_ctx, vocab.)
struct ModelSizes {
    int num_layers = 0;       // how many transformer blocks are stacked (12)
    int num_heads = 0;        // how many attention heads per block (12)
    int embedding_size = 0;   // how many numbers describe one token (768). Shape comments call this "C".
    int context_length = 0;   // the longest text the model can handle, in tokens (1024)
    int vocab_size = 0;       // how many different tokens exist (50,257)

    // Each head works on its own slice of a token's numbers: 768 / 12 = 64 numbers per head.
    int head_size() const { return embedding_size / num_heads; }
};

// ---------------------------------------------------------------------------------------------
// 2. The weight tables. Every member is a POINTER to the first float of one table.
//    On the CPU these point into the memory-mapped file; on the GPU, into GPU memory.
//    We never copy the tables, we only remember where they are.

// All the tables of ONE transformer block. GPT-2 small has 12 of these.
struct LayerWeights {
    // Part 1: attention
    const float* norm1_scale = nullptr;          // LayerNorm before attention: multiply by this...   [C]
    const float* norm1_shift = nullptr;          // ...then add this                                  [C]
    const float* qkv_weight = nullptr;           // turns a token into its query, key and value       [3C][C]
    const float* qkv_bias = nullptr;             //                                                   [3C]
    const float* attn_output_weight = nullptr;   // mixes the 12 heads' results back together         [C][C]
    const float* attn_output_bias = nullptr;     //                                                   [C]
    // Part 2: the MLP (two plain layers with a GELU "bend" in between)
    const float* norm2_scale = nullptr;          // LayerNorm before the MLP                          [C]
    const float* norm2_shift = nullptr;          //                                                   [C]
    const float* mlp_expand_weight = nullptr;    // MLP step 1: 768 numbers -> 3072 numbers           [4C][C]
    const float* mlp_expand_bias = nullptr;      //                                                   [4C]
    const float* mlp_shrink_weight = nullptr;    // MLP step 2: 3072 numbers -> back to 768           [C][4C]
    const float* mlp_shrink_bias = nullptr;      //                                                   [C]
};

// Every table of the whole model.
struct ModelWeights {
    const float* token_embedding_table = nullptr;     // one row of C numbers per token: its "meaning"  [vocab][C]
                                                      // (also reused at the very end to score every token,
                                                      //  which is called "weight tying")
    const float* position_embedding_table = nullptr;  // one row per position 0..1023: "where it is"     [ctx][C]
    std::vector<LayerWeights> layers;                 // the 12 transformer blocks
    const float* final_norm_scale = nullptr;          // the last LayerNorm, after all the blocks        [C]
    const float* final_norm_shift = nullptr;          //                                                 [C]
};

// ---------------------------------------------------------------------------------------------
// 3. Finding the tables.

// Each table is padded with zeros up to a multiple of 16 floats. Examples: 20 -> 32, 32 -> 32, 33 -> 48.
inline size_t round_up_to_16(size_t count) { return (count + 15) / 16 * 16; }

// How many floats the weights take up in the file, padding included.
// The ORDER of the tables doesn't matter for this sum, only their sizes.
inline size_t count_weight_floats(const ModelSizes& sizes) {
    const size_t C = sizes.embedding_size;
    size_t one_layer = 0;
    one_layer += round_up_to_16(C) * 4;                                  // norm1 and norm2: scale + shift
    one_layer += round_up_to_16(3 * C * C) + round_up_to_16(3 * C);      // qkv weight + bias
    one_layer += round_up_to_16(C * C) + round_up_to_16(C);              // attention output weight + bias
    one_layer += round_up_to_16(4 * C * C) + round_up_to_16(4 * C);      // MLP expand weight + bias
    one_layer += round_up_to_16(4 * C * C) + round_up_to_16(C);          // MLP shrink weight + bias

    size_t total = 0;
    total += round_up_to_16(static_cast<size_t>(sizes.vocab_size) * C);      // token table
    total += round_up_to_16(static_cast<size_t>(sizes.context_length) * C);  // position table
    total += one_layer * sizes.num_layers;                                   // all the blocks
    total += round_up_to_16(C) * 2;                                          // final LayerNorm
    return total;
}

// Read the header and CHECK it before trusting any number in it.
// If the file is broken, we want a clear error message, not a crash later from reading past
// the end of the file.
inline ModelSizes read_and_check_header(const char* file_bytes, size_t file_size) {
    if (file_size < kHeaderBytes) throw std::runtime_error("model file too small");

    // Copy the header's first 28 bytes into 7 whole-number variables.
    // std::memcpy(destination, source, how_many_bytes) copies raw bytes.
    // (Why not just treat the pointer as an int*? Some CPUs crash, and C++ doesn't promise
    //  anything, if you read an int from an address that isn't a multiple of 4. memcpy is always safe.)
    uint32_t magic_number = 0, version = 0;
    int32_t numbers[5];
    std::memcpy(&magic_number, file_bytes + 0, 4);
    std::memcpy(&version, file_bytes + 4, 4);
    std::memcpy(numbers, file_bytes + 8, 5 * 4);
    if (magic_number != kMagicNumber) throw std::runtime_error("bad magic number: not a GPT2 model file");
    if (version != kFormatVersion) throw std::runtime_error("unsupported model file version");

    ModelSizes sizes;
    sizes.num_layers = numbers[0];
    sizes.num_heads = numbers[1];
    sizes.embedding_size = numbers[2];
    sizes.context_length = numbers[3];
    sizes.vocab_size = numbers[4];

    // Every size must be positive, and the heads must split the token's numbers evenly.
    if (sizes.num_layers <= 0 || sizes.num_heads <= 0 || sizes.embedding_size <= 0 ||
        sizes.context_length <= 0 || sizes.vocab_size <= 0 || sizes.embedding_size % sizes.num_heads != 0)
        throw std::runtime_error("corrupt header values");

    // The file must really contain all the floats the header promises.
    if (kHeaderBytes + count_weight_floats(sizes) * sizeof(float) > file_size)
        throw std::runtime_error("model file is truncated (header promises more data)");
    return sizes;
}

// Where the first weight is: right after the 256-byte header.
// The file is just bytes (char). reinterpret_cast is C++'s way of saying "from here on, read these
// bytes 4 at a time, as floats". That's correct because the exporter wrote floats there, and 256
// is a multiple of 64, so the floats start at a nicely lined-up address.
inline const float* weights_start(const char* file_bytes) {
    return reinterpret_cast<const float*>(file_bytes + kHeaderBytes);
}

// TableWalker: walks through the weights one table at a time, like reading a book page by page.
// take(count) means: "the next table has `count` floats. Give me a pointer to its start, then
// move past it (and past its zero padding)."
struct TableWalker {
    const float* first_float = nullptr;   // where the very first table starts
    size_t floats_taken = 0;              // how far we have walked so far

    const float* take(size_t count) {
        const float* table_start = first_float + floats_taken;
        floats_taken += round_up_to_16(count);
        return table_start;
    }
};

// Fill in a pointer for every table.
// THIS ORDER IS THE FILE FORMAT. scripts/export_gpt2.py (tensors_in_order) writes the tables in
// exactly this order. Change one, and you must change the other.
// first_float can point into the mapped file (CPU engine) or into GPU memory (CUDA engine).
inline ModelWeights find_weight_tables(const float* first_float, const ModelSizes& sizes) {
    const size_t C = sizes.embedding_size;
    TableWalker walker;
    walker.first_float = first_float;

    ModelWeights weights;
    weights.token_embedding_table = walker.take(static_cast<size_t>(sizes.vocab_size) * C);
    weights.position_embedding_table = walker.take(static_cast<size_t>(sizes.context_length) * C);
    for (int layer = 0; layer < sizes.num_layers; ++layer) {
        LayerWeights block;
        block.norm1_scale = walker.take(C);
        block.norm1_shift = walker.take(C);
        block.qkv_weight = walker.take(3 * C * C);
        block.qkv_bias = walker.take(3 * C);
        block.attn_output_weight = walker.take(C * C);
        block.attn_output_bias = walker.take(C);
        block.norm2_scale = walker.take(C);
        block.norm2_shift = walker.take(C);
        block.mlp_expand_weight = walker.take(4 * C * C);
        block.mlp_expand_bias = walker.take(4 * C);
        block.mlp_shrink_weight = walker.take(4 * C * C);
        block.mlp_shrink_bias = walker.take(C);
        weights.layers.push_back(block);
    }
    weights.final_norm_scale = walker.take(C);
    weights.final_norm_shift = walker.take(C);

    // Safety net: the walk must end exactly where count_weight_floats() says the weights end.
    // If someone adds a table here but forgets it there (or the other way round), we stop loudly.
    if (walker.floats_taken != count_weight_floats(sizes))
        throw std::logic_error("find_weight_tables and count_weight_floats disagree about the file layout");
    return weights;
}

}  // namespace gpt2
