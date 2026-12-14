// utf8.hpp: reading text one CHARACTER at a time (not one byte at a time), and telling what kind of
// character it is: a letter, a digit, a space, or something else.
// The tokenizer (tokenizer.hpp) needs this for its first step, splitting text into chunks.
//
// WHY BYTES AND CHARACTERS ARE DIFFERENT
//   A std::string is a list of BYTES. Text is stored in it as UTF-8, where one character takes
//   1 to 4 bytes: "a" is 1 byte, "é" is 2, "न" (Hindi) is 3, "🙂" is 4.
//   So text[i] is a byte, not necessarily a whole character. read_character() below reads one
//   whole character and tells you how many bytes it used.
//
// WHAT'S IN HERE
//   read_character(text, start, code_point)   read one character, return its length in bytes
//   is_space / is_number / is_letter          what kind of character is this code point?
//   kind_of(code_point)                       the same answer as one value: kSpace, kLetter, kDigit, kOther
#pragma once
#include <cstddef>   // size_t
#include <cstdint>   // uint32_t: a whole number that is exactly 4 bytes, enough for any code point
#include <string>

namespace gpt2 {

// ---------- reading UTF-8 ----------
// UTF-8 stores one character (a "code point", a number for every character in every language) as
// 1 to 4 bytes. English letters take 1 byte; letters like 'é' take 2; Hindi or Chinese take 3;
// emoji take 4. split_into_chunks() needs whole characters to tell letters from digits and spaces.
//
// The first byte says how long the character is, by its top bits:
//   0xxxxxxx -> 1 byte      110xxxxx -> 2 bytes      1110xxxx -> 3 bytes      11110xxx -> 4 bytes
// and every following byte looks like 10xxxxxx. The x bits, glued together, are the code point.

// read_character: read ONE character starting at text[start]. Puts its code point in `code_point`
// and returns how many bytes it used (1-4). A broken byte counts as 1 byte, so we never crash.
inline int read_character(const std::string& text, size_t start, uint32_t& code_point) {
    const unsigned char first_byte = static_cast<unsigned char>(text[start]);
    int length = 1;
    if (first_byte < 0x80) length = 1;                    // 0xxxxxxx
    else if ((first_byte >> 5) == 0x6) length = 2;        // 110xxxxx
    else if ((first_byte >> 4) == 0xE) length = 3;        // 1110xxxx
    else if ((first_byte >> 3) == 0x1E) length = 4;       // 11110xxx
    if (start + length > text.size()) length = 1;         // cut off at the end of the text: treat as 1 byte
    if (length == 1) {
        code_point = first_byte;
        return 1;
    }
    // Keep the x bits of the first byte (2 bytes: 5 bits, 3 bytes: 4 bits, 4 bytes: 3 bits)...
    code_point = first_byte & (0xFF >> (length + 1));
    // ...then add 6 more bits from each following byte.
    for (int k = 1; k < length; ++k)
        code_point = (code_point << 6) | (static_cast<unsigned char>(text[start + k]) & 0x3F);
    return length;
}

// ---------- what kind of character is this? ----------
// Step 1 needs to know: is it a space, a digit, a letter, or something else?
// Each check is a list of code point ranges [low, high]. These lists cover the common alphabets
// (Latin, Greek, Cyrillic, Arabic, Hindi, Chinese, Japanese, Korean...).

struct CodePointRange {
    uint32_t low, high;
};

// true if code_point falls inside any of the ranges.
inline bool in_any_range(uint32_t code_point, const CodePointRange* ranges, size_t num_ranges) {
    for (size_t i = 0; i < num_ranges; ++i)
        if (code_point >= ranges[i].low && code_point <= ranges[i].high) return true;
    return false;
}

inline bool is_space(uint32_t code_point) {
    static const CodePointRange ranges[] = {{9, 13}, {32, 32}, {0x85, 0x85}, {0xA0, 0xA0}, {0x1680, 0x1680},
        {0x2000, 0x200A}, {0x2028, 0x2029}, {0x202F, 0x202F}, {0x205F, 0x205F}, {0x3000, 0x3000}};
    return in_any_range(code_point, ranges, sizeof(ranges) / sizeof(ranges[0]));   // sizeof/sizeof = how many entries
}

inline bool is_number(uint32_t code_point) {
    static const CodePointRange ranges[] = {{'0', '9'}, {0xB2, 0xB3}, {0xB9, 0xB9}, {0xBC, 0xBE}, {0x660, 0x669},
        {0x6F0, 0x6F9}, {0x966, 0x96F}, {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089},
        {0x2150, 0x2189}, {0x2460, 0x249B}, {0xFF10, 0xFF19}};
    return in_any_range(code_point, ranges, sizeof(ranges) / sizeof(ranges[0]));
}

inline bool is_letter(uint32_t code_point) {
    if (code_point < 0x80) {   // plain English letters: a-z or A-Z
        return (code_point >= 'a' && code_point <= 'z') || (code_point >= 'A' && code_point <= 'Z');
    }
    static const CodePointRange ranges[] = {{0xAA, 0xAA}, {0xB5, 0xB5}, {0xBA, 0xBA}, {0xC0, 0xD6}, {0xD8, 0xF6},
        {0xF8, 0x2C1}, {0x2C6, 0x2D1}, {0x2E0, 0x2E4}, {0x370, 0x374}, {0x376, 0x377}, {0x37A, 0x37D},
        {0x37F, 0x37F}, {0x386, 0x386}, {0x388, 0x3F5}, {0x3F7, 0x481}, {0x48A, 0x52F}, {0x531, 0x556},
        {0x561, 0x587}, {0x5D0, 0x5EA}, {0x620, 0x64A}, {0x671, 0x6D3}, {0x904, 0x939}, {0x93D, 0x93D},
        {0x950, 0x950}, {0x958, 0x961}, {0x972, 0x980}, {0x985, 0x9B9}, {0xE01, 0xE30}, {0x10A0, 0x10FF},
        {0x1100, 0x11FF}, {0x1E00, 0x1FBC}, {0x3041, 0x3096}, {0x30A1, 0x30FA}, {0x3105, 0x312F},
        {0x3131, 0x318E}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xA000, 0xA48C}, {0xAC00, 0xD7A3},
        {0xF900, 0xFAFF}, {0xFF21, 0xFF3A}, {0xFF41, 0xFF5A}, {0xFF66, 0xFFDC}, {0x20000, 0x2FA1F}};
    return in_any_range(code_point, ranges, sizeof(ranges) / sizeof(ranges[0]));
}

// The four kinds of character that step 1 cares about.
enum CharKind { kSpace = 0, kLetter = 1, kDigit = 2, kOther = 3 };

inline CharKind kind_of(uint32_t code_point) {
    if (is_letter(code_point)) return kLetter;
    if (is_number(code_point)) return kDigit;
    if (is_space(code_point)) return kSpace;
    return kOther;
}

}  // namespace gpt2
