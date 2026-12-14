// tokenize_main.cpp: reads text on stdin, prints token ids on line 1 and the decoded text after.
// Used by scripts/test_tokenizer.py to compare against Hugging Face.
//   ./build/tokenize models/vocab.hex models/merges.hex < some_text.txt
#include <iostream>
#include <string>
#include "../common/tokenizer.hpp"

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: tokenize vocab.hex merges.hex < text\n"; return 2; }
    gpt2::Tokenizer tokenizer(argv[1], argv[2]);

    // Read ALL of stdin, one character at a time, into `text` (keeping newlines and spaces exactly).
    std::string text;
    char c;
    while (std::cin.get(c)) text += c;

    std::vector<int> ids = tokenizer.encode(text);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) std::cout << " ";
        std::cout << ids[i];
    }
    std::cout << "\n" << tokenizer.decode(ids);
}
