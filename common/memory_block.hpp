// memory_block.hpp: one big block of memory that we hand out piece by piece.
// (Programmers call this an "arena" or a "bump allocator". It's the same idea.)
//
// THE PROBLEM
//   Every time the model makes a new token, it needs the same scratch space: room for the
//   numbers it is working on, room for attention scores, and so on. If we asked the system for
//   fresh memory (new / malloc) every time, we would waste time asking, and our buffers would
//   end up scattered all over memory.
//
// THE IDEA
//   At startup, ask for ONE big block, just once.
//   When someone needs n floats, give them the next unused part of the block and move a
//   bookmark forward past it. That's all: one addition per request.
//
//        block:  [ buffer A | buffer B | buffer C |        unused        ]
//                                                 ^ bookmark (floats_used_)
//
//   We never give back single pieces. The whole block is freed at the end, when the
//   MemoryBlock object is destroyed.
//
// WHY LINE THINGS UP ON 64 BYTES?
//   The CPU reads memory in chunks of 64 bytes (one "cache line"). If every buffer starts at an
//   address that is a multiple of 64, no buffer begins halfway through a chunk, and the
//   8-floats-at-once SIMD instructions get nicely lined-up data. 64 bytes = 16 floats, so we
//   round every piece up to a multiple of 16 floats.
//
// THE CATCH
//   You can't free one buffer on its own. That's fine here: every buffer is needed for as long
//   as the model is loaded.
#pragma once
#include <cstddef>     // size_t
#include <cstdlib>     // std::aligned_alloc, std::free
#include <new>         // std::bad_alloc (the standard "out of memory" error)
#if defined(_WIN32)
#include <malloc.h>    // _aligned_malloc, _aligned_free (Windows' names for the same thing)
#endif

class MemoryBlock {
public:
    static constexpr size_t kAlignBytes = 64;    // one cache line
    static constexpr size_t kAlignFloats = 16;   // 16 floats x 4 bytes = 64 bytes

    // Ask the system for the whole block once.
    // `explicit` stops C++ from silently turning a plain number into a MemoryBlock.
    explicit MemoryBlock(size_t capacity_in_floats) {
        capacity_in_floats_ = round_up_to_16_floats(capacity_in_floats);
        const size_t capacity_in_bytes = capacity_in_floats_ * sizeof(float);
        // aligned_alloc(64, n) is like malloc(n), but the address it returns is a multiple of 64.
        // (It requires n to be a multiple of 64 too: that's why we rounded up above.)
        // It returns a "void*" (an address with no type); we will store floats there, so we say so.
#if defined(_WIN32)
        start_ = static_cast<float*>(_aligned_malloc(capacity_in_bytes, kAlignBytes));
#else
        start_ = static_cast<float*>(std::aligned_alloc(kAlignBytes, capacity_in_bytes));
#endif
        if (start_ == nullptr) throw std::bad_alloc();   // the system has no memory for us
    }

    // Give the whole block back. The destructor runs automatically when the MemoryBlock goes away,
    // so we can never forget to free it (this habit is called RAII).
    ~MemoryBlock() {
#if defined(_WIN32)
        _aligned_free(start_);
#else
        std::free(start_);
#endif
    }

    // Copying is forbidden ("= delete"). If two MemoryBlock objects pointed at the same block,
    // both destructors would free it: a "double free" crash.
    MemoryBlock(const MemoryBlock&) = delete;
    MemoryBlock& operator=(const MemoryBlock&) = delete;

    // Hand out room for `count` floats, all set to 0.
    float* take_floats(size_t count) {
        const size_t rounded_count = round_up_to_16_floats(count);   // so the NEXT piece starts on 64 bytes too
        if (floats_used_ + rounded_count > capacity_in_floats_) throw std::bad_alloc();   // block is full: stop loudly
        float* piece = start_ + floats_used_;      // the first unused float
        floats_used_ += rounded_count;             // move the bookmark past this piece
        for (size_t i = 0; i < count; ++i) piece[i] = 0.0f;   // start clean, never with leftover garbage
        return piece;
    }

    size_t bytes_used() const { return floats_used_ * sizeof(float); }           // handed out so far
    size_t capacity_in_bytes() const { return capacity_in_floats_ * sizeof(float); }   // total size

    // Round up to a multiple of 16 floats. Examples: 1 -> 16, 16 -> 16, 17 -> 32.
    static size_t round_up_to_16_floats(size_t count) { return (count + kAlignFloats - 1) / kAlignFloats * kAlignFloats; }

private:
    float* start_ = nullptr;          // where the block starts
    size_t capacity_in_floats_ = 0;   // how many floats fit in the block
    size_t floats_used_ = 0;          // the bookmark: floats handed out so far
};
