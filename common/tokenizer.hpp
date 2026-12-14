// tokenizer.hpp: turns text into token ids (numbers) and back. No libraries.
//
// WHY WE NEED IT
//   The model can't read letters; it only works with numbers. GPT-2 knows 50,257 "tokens": whole
//   words (" dog"), pieces of words ("ing"), single characters, and even single bytes. The
//   tokenizer cuts text into these pieces and looks up each piece's id number.
//   Example: "The dog" -> [464, 3290].
//
// TEXT -> IDS IN THREE STEPS
//   1. SPLIT the text into chunks (roughly: words with their leading space, numbers, punctuation,
//      runs of spaces). GPT-2 uses this exact rule (a "regular expression"):
//        's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//      C++'s std::regex can't understand \p{L} ("any letter in any language"), so split_into_chunks()
//      below does the same job by hand.
//   2. MERGE (BPE, "byte pair encoding"): start with each BYTE of the chunk as its own piece, then
//      keep joining the neighbouring pair that merges.hex ranks highest, until no pair can be
//      joined. Common words end up as one piece; rare words as a few pieces. Every single byte is
//      a token too, so ANY input works.
//   3. LOOK UP each final piece in vocab.hex to get its id.
//   Turning ids back into text is just: look up each id's bytes and glue them together.
//
// THE FILES (made once by scripts/convert_tokenizer.py)
//   GPT-2's original files (vocab.json, merges.txt) store tokens with a trick that swaps some bytes
//   for printable stand-in characters (a space becomes 'Ġ'). The Python script undoes that trick
//   ONCE and writes plain bytes, as hex:
//     vocab.hex  : line i = the bytes of token i       e.g. "20646f67" = " dog"
//     merges.hex : one pair per line, best first        e.g. "20 74"    = " " + "t"
//   So the C++ needs no JSON reader and no stand-in table: it works on bytes only.
//
// A NOTE ON std::unordered_map
//   It's C++'s dictionary (a "hash map"): it stores key -> value pairs and finds a key quickly.
//     map[key] = value;                 store (or overwrite)
//     map.find(key) == map.end()        "key is not in the map"
//     map.find(key)->second             the value stored for key (when it IS there)
#pragma once
#include <climits>         // INT_MAX: the biggest int
#include <cstdint>         // uint32_t
#include <fstream>         // std::ifstream: read a file
#include <stdexcept>       // std::runtime_error
#include <string>
#include <unordered_map>
#include <vector>

#include "utf8.hpp"   // read_character, is_space, kind_of: reading text character by character

namespace gpt2 {

class Tokenizer {
public:
    // An empty tokenizer. Call load() before using it.
    Tokenizer() = default;

    // Make a tokenizer and load its two files straight away.
    Tokenizer(const std::string& vocab_path, const std::string& merges_path) { load(vocab_path, merges_path); }

    // Load the two hex files, and look up the id of the special "end of text" token.
    void load(const std::string& vocab_path, const std::string& merges_path) {
        load_vocab(vocab_path);
        load_merges(merges_path);
        if (id_of_bytes_.find(kEndOfText) != id_of_bytes_.end()) end_of_text_id_ = id_of_bytes_[kEndOfText];
        loaded_ = true;
    }

    bool is_loaded() const { return loaded_; }

    // <|endoftext|> is a special token (id 50256 in GPT-2) meaning "end of a document".
    int end_of_text_id() const { return end_of_text_id_; }
    size_t vocab_size() const { return bytes_of_id_.size(); }

    // encode: text -> token ids.
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids;
        // If the text literally contains "<|endoftext|>", that part becomes the single special token;
        // everything between such markers goes through the normal three steps.
        size_t start = 0;
        while (true) {
            // text.find(x, start) = where x first appears at or after `start`, or std::string::npos
            // (a special value meaning "not found").
            size_t marker = std::string::npos;
            if (end_of_text_id_ >= 0) marker = text.find(kEndOfText, start);
            if (marker == std::string::npos) {                    // no more markers: encode the rest
                encode_ordinary(text.substr(start), ids);
                break;
            }
            encode_ordinary(text.substr(start, marker - start), ids);   // the text before the marker
            ids.push_back(end_of_text_id_);                             // the marker itself
            start = marker + kEndOfText.size();                         // carry on after it
        }
        return ids;
    }

    // decode: one token id -> its text (as raw bytes).
    // One token can be HALF of a character (e.g. half of an emoji's 4 bytes). That's fine: we print
    // bytes as they come, and the terminal shows the character once all its bytes have arrived.
    std::string decode(int id) const {
        if (id < 0 || static_cast<size_t>(id) >= bytes_of_id_.size()) return "";
        return bytes_of_id_[id];
    }
    std::string decode(const std::vector<int>& ids) const {
        std::string text;
        for (int id : ids) text += decode(id);
        return text;
    }

    // split_into_chunks: STEP 1. Example: "I'm 25 now!" -> ["I", "'m", " 25", " now", "!"].
    // It's public so tests can check it on its own.
    std::vector<std::string> split_into_chunks(const std::string& text) const {
        std::vector<std::string> chunks;
        const size_t length = text.size();
        size_t pos = 0;   // where the next chunk starts
        uint32_t code_point = 0;
        while (pos < length) {
            const size_t chunk_start = pos;

            // (a) a short ending after an apostrophe: 's 't 're 've 'm 'll 'd (lower case only, like GPT-2)
            if (text[pos] == '\'') {
                static const std::string endings[] = {"s", "t", "re", "ve", "m", "ll", "d"};
                bool found_ending = false;
                for (const std::string& ending : endings) {
                    // text.compare(at, n, other) == 0 means "the n characters at `at` are exactly `other`"
                    if (text.compare(pos + 1, ending.size(), ending) == 0) {
                        chunks.push_back(text.substr(pos, ending.size() + 1));   // the apostrophe + the ending
                        pos += ending.size() + 1;
                        found_ending = true;
                        break;
                    }
                }
                if (found_ending) continue;
            }

            // (b,c,d) maybe ONE leading space, then a run of characters of the same kind:
            //         all letters, all digits, or all "other" (like !?.,;)
            size_t run_start = pos;
            if (text[run_start] == ' ' && run_start + 1 < length) ++run_start;   // step over the one space
            read_character(text, run_start, code_point);
            const CharKind run_kind = kind_of(code_point);
            if (run_kind != kSpace) {
                size_t run_end = run_start;
                while (run_end < length) {
                    const int char_length = read_character(text, run_end, code_point);
                    if (kind_of(code_point) != run_kind) break;
                    run_end += char_length;
                }
                chunks.push_back(text.substr(chunk_start, run_end - chunk_start));
                pos = run_end;
                continue;
            }

            // (e,f) a run of whitespace. Special rule: if a word follows, leave the LAST whitespace
            // character behind so it sticks to that word ("   dog" -> "  " + " dog"). GPT-2 learned
            // words WITH their leading space, so " dog" is one common token.
            size_t run_end = pos;
            size_t last_space_start = pos;   // where the last whitespace character of the run begins
            while (run_end < length) {
                const int char_length = read_character(text, run_end, code_point);
                if (!is_space(code_point)) break;
                last_space_start = run_end;
                run_end += char_length;
            }
            if (run_end < length && last_space_start > pos) run_end = last_space_start;   // give back the last one
            chunks.push_back(text.substr(chunk_start, run_end - chunk_start));
            pos = run_end;
        }
        return chunks;
    }

private:
    // encode_ordinary: steps 1-3 for normal text, adding the ids to the end of `ids`.
    // Answers are remembered per chunk (chunk_cache_), because the same words (" the", " and")
    // come up again and again, and merging is the slow part.
    void encode_ordinary(const std::string& text, std::vector<int>& ids) const {
        for (const std::string& chunk : split_into_chunks(text)) {
            if (chunk_cache_.find(chunk) == chunk_cache_.end()) {   // not seen before: work it out
                std::vector<int> chunk_ids;
                for (const std::string& piece : merge_pairs(chunk)) {
                    if (id_of_bytes_.find(piece) == id_of_bytes_.end())
                        throw std::runtime_error("token not in vocab: " + piece);
                    chunk_ids.push_back(id_of_bytes_.find(piece)->second);
                }
                chunk_cache_[chunk] = chunk_ids;
            }
            for (int id : chunk_cache_[chunk]) ids.push_back(id);
        }
    }

    // merge_pairs: STEP 2 (BPE) for one chunk.
    // Example for " lower": [" ",l,o,w,e,r] -> join the best pair -> [" ",lo,w,e,r] -> ... -> [" lower"]
    // Each round: look at every neighbouring pair, find the one with the best (smallest) rank in
    // merges.hex, and join it everywhere it appears. Stop when no pair is in the list.
    std::vector<std::string> merge_pairs(const std::string& chunk) const {
        std::vector<std::string> pieces;
        for (char byte : chunk) pieces.push_back(std::string(1, byte));   // start: one piece per byte

        while (pieces.size() > 1) {
            // Find the best-ranked neighbouring pair.
            int best_rank = INT_MAX;
            size_t best_pair_at = 0;
            for (size_t i = 0; i + 1 < pieces.size(); ++i) {
                const std::string key = pair_key(pieces[i], pieces[i + 1]);
                if (merge_rank_.find(key) == merge_rank_.end()) continue;   // this pair is never merged
                const int rank = merge_rank_.find(key)->second;
                if (rank < best_rank) {
                    best_rank = rank;
                    best_pair_at = i;
                }
            }
            if (best_rank == INT_MAX) break;   // no pair is in merges.hex: we're done

            // Join EVERY place where `left` is followed by `right`, going left to right.
            const std::string left = pieces[best_pair_at];
            const std::string right = pieces[best_pair_at + 1];
            std::vector<std::string> merged;
            size_t i = 0;
            while (i < pieces.size()) {
                if (i + 1 < pieces.size() && pieces[i] == left && pieces[i + 1] == right) {
                    merged.push_back(left + right);
                    i += 2;
                } else {
                    merged.push_back(pieces[i]);
                    i += 1;
                }
            }
            pieces = merged;
        }
        return pieces;
    }

    // pair_key: one string that stands for the pair (left, right), used as the key of merge_rank_.
    // We can't just write left + " " + right, because the pieces are raw bytes and may contain
    // spaces themselves (" the" starts with one). Putting left's length in front makes the key
    // unambiguous: ("ab","c") -> "2:abc" but ("a","bc") -> "1:abc".
    static std::string pair_key(const std::string& left, const std::string& right) {
        return std::to_string(left.size()) + ":" + left + right;
    }

    // hex_to_bytes: "20646f67" -> the 4 bytes " dog". Every two hex digits make one byte.
    static std::string hex_to_bytes(const std::string& hex) {
        std::string bytes;
        for (size_t i = 0; i + 1 < hex.size(); i += 2) {
            // std::stoi(text, nullptr, 16) = read `text` as a number written in base 16 (hex).
            const int byte_value = std::stoi(hex.substr(i, 2), nullptr, 16);
            bytes.push_back(static_cast<char>(byte_value));
        }
        return bytes;
    }

    // load_vocab: line i of vocab.hex holds the bytes of token i.
    // Fill both directions: bytes -> id (to encode) and id -> bytes (to decode).
    void load_vocab(const std::string& path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open " + path);
        std::string line;
        while (std::getline(file, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();   // Windows line endings
            const std::string bytes = hex_to_bytes(line);
            id_of_bytes_[bytes] = static_cast<int>(bytes_of_id_.size());   // id = line number
            bytes_of_id_.push_back(bytes);
        }
    }

    // load_merges: each line of merges.hex is a pair "hexLeft hexRight". The line number is its
    // rank: lines near the top are the most common pairs, so they get merged first.
    void load_merges(const std::string& path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open " + path);
        std::string left_hex, right_hex;
        int rank = 0;
        while (file >> left_hex >> right_hex) {   // read two words at a time, until the file ends
            merge_rank_[pair_key(hex_to_bytes(left_hex), hex_to_bytes(right_hex))] = rank;
            rank++;
        }
    }

    const std::string kEndOfText = "<|endoftext|>";
    std::unordered_map<std::string, int> id_of_bytes_;    // token bytes -> id   (for encoding)
    std::vector<std::string> bytes_of_id_;                // id -> token bytes   (for decoding)
    std::unordered_map<std::string, int> merge_rank_;     // pair_key(left, right) -> rank (smaller = merge first)
    // `mutable` lets encode() (a const function, which promises not to change the tokenizer) still
    // fill this cache. The cache doesn't change what the tokenizer means, it only remembers answers.
    mutable std::unordered_map<std::string, std::vector<int>> chunk_cache_;   // chunk text -> its ids
    int end_of_text_id_ = -1;
    bool loaded_ = false;
};

}  // namespace gpt2
