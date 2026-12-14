// memory_mapped_file.hpp: make a whole file look like one big array in memory, without copying it.
//
// THE PROBLEM
//   GPT-2's weights file is about 500 MB. Reading it the normal way (std::ifstream) copies every
//   byte from the disk into memory before we can start. That is slow, and needs 500 MB of extra RAM.
//
// THE IDEA: MEMORY MAPPING ("mmap")
//   We ask the operating system (macOS / Linux): "pretend this file IS memory, starting at some
//   address, and give me that address." Nothing is read yet. Later, the first time our code reads
//   a part of that memory, the OS quietly loads that small piece (a 4 KB "page") from the disk.
//   So:
//     * opening a 500 MB model takes about a millisecond, not seconds
//     * we only ever load the parts we actually touch
//     * if two programs map the same file, they share one copy in RAM
//   To our code it just looks like a normal array: bytes()[0], bytes()[1], ...
//
// HOW TO USE IT
//     MemoryMappedFile file("models/gpt2_124M.bin");
//     const char* all_bytes = file.bytes();       // byte 0 of the file
//     size_t      length    = file.size_in_bytes();
//   When `file` goes away (end of its { } block, or its owner is destroyed), the file is
//   un-mapped automatically. Tying clean-up to the end of an object's life like this is a
//   C++ habit called RAII ("Resource Acquisition Is Initialization"): you can't forget it.
#pragma once
#include <cstddef>     // size_t
#include <stdexcept>   // std::runtime_error
#include <string>
#include <vector>

#if defined(_WIN32)
#include <fstream>
#else
// These four come from the operating system (they are "POSIX" functions, not C++ ones).
#include <fcntl.h>      // open():  open a file, get back a number that stands for it
#include <sys/mman.h>   // mmap(), munmap(), madvise(): map / un-map / give hints
#include <sys/stat.h>   // fstat(): ask an open file for its size
#include <unistd.h>     // close(): close that number again
#endif

class MemoryMappedFile {
public:
    explicit MemoryMappedFile(const std::string& path) {
#if defined(_WIN32)
        // Windows has no mmap() under that name, so there we simply read the whole file into
        // a vector. Slower, but the project still works on Windows.
        std::ifstream in(path, std::ios::binary | std::ios::ate);   // ate = start at the end
        if (!in) throw std::runtime_error("cannot open " + path);
        size_in_bytes_ = static_cast<size_t>(in.tellg());           // position of the end = file size
        windows_copy_.resize(size_in_bytes_);
        in.seekg(0);                                                // jump back to the start
        in.read(windows_copy_.data(), static_cast<std::streamsize>(size_in_bytes_));
        bytes_ = windows_copy_.data();
#else
        // Step 1. Open the file, read-only. The OS gives back a small whole number that stands
        //         for the open file (a "file descriptor"), or -1 if it failed.
        int file_descriptor = ::open(path.c_str(), O_RDONLY);
        if (file_descriptor < 0) throw std::runtime_error("cannot open " + path);

        // Step 2. Ask how big the file is. An empty file can't be mapped, so that's an error too.
        struct stat file_info {};
        if (::fstat(file_descriptor, &file_info) != 0 || file_info.st_size == 0) {
            ::close(file_descriptor);
            throw std::runtime_error("cannot read the size of (or empty) " + path);
        }
        size_in_bytes_ = static_cast<size_t>(file_info.st_size);

        // Step 3. Map it. The arguments, in order:
        //   nullptr          "put it at any address you like"
        //   size_in_bytes_   how much of the file to map (all of it)
        //   PROT_READ        we will only READ this memory, never write to it
        //   MAP_PRIVATE      our view is our own (we never write, so this hardly matters)
        //   file_descriptor  which file
        //   0                start at byte 0 of the file
        void* mapped_address = ::mmap(nullptr, size_in_bytes_, PROT_READ, MAP_PRIVATE, file_descriptor, 0);

        // Step 4. Close the file descriptor straight away. The mapping stays valid without it.
        ::close(file_descriptor);
        if (mapped_address == MAP_FAILED) throw std::runtime_error("mmap failed for " + path);

        // Step 5. A polite hint to the OS: "I'll read all of this soon, start loading it now."
        ::madvise(mapped_address, size_in_bytes_, MADV_WILLNEED);

        // mmap hands back a "void*" (an address with no type). We read the file byte by byte,
        // so we store it as const char* (a char is exactly 1 byte).
        bytes_ = static_cast<const char*>(mapped_address);
#endif
    }

    // Destructor: runs automatically when the object goes away. Un-map the file.
    ~MemoryMappedFile() {
#if !defined(_WIN32)
        if (bytes_ != nullptr) ::munmap(const_cast<char*>(bytes_), size_in_bytes_);
#endif
    }

    // Copying is forbidden ("= delete"). If two objects shared one mapping, both destructors
    // would un-map the same memory: the second one would crash.
    MemoryMappedFile(const MemoryMappedFile&) = delete;
    MemoryMappedFile& operator=(const MemoryMappedFile&) = delete;

    const char* bytes() const { return bytes_; }                 // the file's first byte
    size_t size_in_bytes() const { return size_in_bytes_; }     // how many bytes the file has

private:
    const char* bytes_ = nullptr;
    size_t size_in_bytes_ = 0;
#if defined(_WIN32)
    std::vector<char> windows_copy_;   // only used by the Windows fallback
#endif
};
