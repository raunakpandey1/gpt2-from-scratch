// cli.hpp: reads the options you type after the program name ("command-line interface"), e.g.
//     ./build/gpt2_cpu --prompt "Hello" --steps 20 --bench
// Both programs (CPU and CUDA) share this file.
//
// When a program starts, C++ hands main() two things:
//   argc  how many words were typed (the program's own name counts as one)
//   argv  the words themselves:  argv[0] = "./build/gpt2_cpu", argv[1] = "--prompt", argv[2] = "Hello", ...
#pragma once
#include <cstdlib>    // std::exit: stop the program right now
#include <iostream>
#include <string>
#include <vector>

namespace gpt2 {

// Every setting, with a sensible default. Typing an option only changes that one setting.
struct Options {
    std::string model = "models/gpt2_124M.bin";   // the weights file
    std::string vocab = "models/vocab.hex";       // tokenizer: token bytes, one per line (line number = id)
    std::string merges = "models/merges.hex";     // tokenizer: which pairs to join, best first
    std::string prompt = "The meaning of life is";
    std::string ids;           // e.g. "15496,11,995": give token ids directly, skipping the tokenizer
    std::string dump_logits;   // save the final scores to this file (used to compare with Python)
    int steps = 40;            // how many new tokens to write
    float temperature = 0.0f;  // 0 = always pick the most likely token
    int top_k = 40;            // only choose among the 40 most likely tokens
    unsigned seed = 1234;      // starting point for random choices (same seed = same text)
    bool bench = false;        // print how fast it ran
    bool no_kv_cache = false;  // turn the KV cache OFF, to show how slow life is without it
    bool check = false;        // self-test: cached and uncached runs must agree
    bool test = false;         // (CUDA only) test each GPU kernel against a simple CPU version
    bool interactive = false;  // keep asking for prompts; an empty line or Ctrl-D stops
    std::string attention = "flash";   // (CUDA only) which attention kernel: flash or naive
    std::string matmul = "mine";       // (CUDA only) my matmul kernels or NVIDIA's cuBLAS
};

// Turn "15496,11,995" into the numbers {15496, 11, 995}.
// We collect characters until we hit a comma (or the end), then convert what we collected.
inline std::vector<int> parse_ids(const std::string& text) {
    std::vector<int> ids;
    std::string current;
    for (size_t i = 0; i <= text.size(); ++i) {
        const bool at_separator = (i == text.size() || text[i] == ',');
        if (!at_separator) {
            current += text[i];
            continue;
        }
        if (!current.empty()) ids.push_back(std::stoi(current));   // stoi = "string to int"
        current.clear();
    }
    return ids;
}

// Options like --steps need a value after them. This returns that next word and moves `i` past it,
// or stops the program with a message if the value is missing.
// (`int& i` means we get the caller's own i, not a copy, so moving it here moves it for them too.)
inline std::string value_after(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::cerr << "missing value for " << argv[i] << "\n";
        std::exit(2);
    }
    i = i + 1;
    return argv[i];
}

// Walk through argv and fill in Options.
inline Options parse_args(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {   // argv[0] is the program's own name, so start at 1
        const std::string word = argv[i];
        if (word == "--model") options.model = value_after(i, argc, argv);
        else if (word == "--vocab") options.vocab = value_after(i, argc, argv);
        else if (word == "--merges") options.merges = value_after(i, argc, argv);
        else if (word == "--prompt" || word == "-p") options.prompt = value_after(i, argc, argv);
        else if (word == "--ids") options.ids = value_after(i, argc, argv);
        else if (word == "--dump-logits") options.dump_logits = value_after(i, argc, argv);
        else if (word == "--steps" || word == "-n") options.steps = std::stoi(value_after(i, argc, argv));
        else if (word == "--temp") options.temperature = std::stof(value_after(i, argc, argv));   // stof = "string to float"
        else if (word == "--top-k") options.top_k = std::stoi(value_after(i, argc, argv));
        else if (word == "--seed") options.seed = static_cast<unsigned>(std::stoul(value_after(i, argc, argv)));
        else if (word == "--bench") options.bench = true;
        else if (word == "--no-kv-cache") options.no_kv_cache = true;
        else if (word == "--check") options.check = true;
        else if (word == "--test") options.test = true;
        else if (word == "--interactive" || word == "-i") options.interactive = true;
        else if (word == "--attention") options.attention = value_after(i, argc, argv);
        else if (word == "--matmul") options.matmul = value_after(i, argc, argv);
        else if (word == "--help" || word == "-h") {
            std::cout << "options: --model F --vocab F --merges F --prompt S | --ids 1,2,3\n"
                         "         --steps N --temp T --top-k K --seed S --bench --no-kv-cache\n"
                         "         --interactive (-i)  --check --dump-logits F   (CUDA: --test --attention flash|naive --matmul mine|cublas)\n";
            std::exit(0);
        } else {
            std::cerr << "unknown option " << word << " (try --help)\n";
            std::exit(2);
        }
    }
    return options;
}

}  // namespace gpt2
