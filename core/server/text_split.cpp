/* text_split.cpp -- sentence and clause units of text that arrives in pieces (text_split.h). */
#include "text_split.h"
#include "server/server_rust_ffi.h"

#include <cctype>
#include <cstdint>

namespace rad {
namespace server {

namespace {

uint32_t cp_at(const std::string& s, size_t i, size_t* len) {
    const unsigned char c = (unsigned char)s[i];
    auto cont = [&](size_t k) {
        return i + k < s.size() && ((unsigned char)s[i + k] & 0xC0) == 0x80;
    };
    if (c < 0x80) { *len = 1; return c; }
    if ((c & 0xE0) == 0xC0 && cont(1)) {
        *len = 2;
        return ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
    }
    if ((c & 0xF0) == 0xE0 && cont(1) && cont(2)) {
        *len = 3;
        return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
               ((unsigned char)s[i + 2] & 0x3F);
    }
    if ((c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
        *len = 4;
        return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
               ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | ((unsigned char)s[i + 3] & 0x3F);
    }
    *len = 1;
    return c;
}

bool ends_sentence(uint32_t c) {
    switch (c) {
        case '.': case '!': case '?':
        case 0x3002: case 0xFF01: case 0xFF1F:
        case 0x061F: case 0x0964: case 0x0965: case 0x2026:
            return true;
        default: return false;
    }
}

bool ends_clause(uint32_t c) {
    switch (c) {
        case ',': case ';': case ':': case 0x2014:
        case 0xFF0C: case 0x3001: case 0xFF1B: case 0xFF1A: case 0x060C:
            return true;
        default: return false;
    }
}

bool closes(uint32_t c) {
    switch (c) {
        case '"': case '\'': case ')': case ']': case '}':
        case 0x201D: case 0x2019: case 0x00BB:
        case 0x300D: case 0x300F: case 0x3011: case 0xFF09: case 0xFF3D: case 0xFF5D:
            return true;
        default: return false;
    }
}

bool space_cp(uint32_t c) {
    switch (c) {
        case ' ': case '\t': case '\n': case '\r': case '\f': case '\v':
        case 0x00A0: case 0x3000:
            return true;
        default: return false;
    }
}

bool latin_letter(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= 0xC0 && c <= 0xD6) ||
           (c >= 0xD8 && c <= 0xF6) || (c >= 0xF8 && c <= 0x24F) || (c >= 0x1E00 && c <= 0x1EFF);
}

bool cjk_word(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3041 && c <= 0x3096) ||
           (c >= 0x309D && c <= 0x309F) || (c >= 0x30A1 && c <= 0x30FA) ||
           (c >= 0x30FC && c <= 0x30FF) || (c >= 0xAC00 && c <= 0xD7A3);
}

}  /* namespace */

std::vector<std::string> take_text_units(std::string* pending, TextSplit mode, bool final) {
    std::vector<std::string> out;
    if (!pending) return out;
    auto cb = [](void* ctx, const uint8_t* p, size_t n) {
        static_cast<std::vector<std::string>*>(ctx)->emplace_back(
            reinterpret_cast<const char*>(p), n);
    };
    const size_t consumed = rad_rust_text_split_take(
        reinterpret_cast<const uint8_t*>(pending->data()),
        pending->size(),
        static_cast<int32_t>(mode),
        final,
        cb,
        &out);
    if (consumed >= pending->size()) {
        pending->clear();
    } else if (consumed > 0) {
        pending->erase(0, consumed);
    }
    return out;
}

int64_t text_words(const std::string& text) {
    int64_t n = 0;
    bool in_word = false;
    for (size_t i = 0; i < text.size();) {
        size_t len = 1;
        const uint32_t c = cp_at(text, i, &len);
        if (latin_letter(c)) {
            if (!in_word) ++n;
            in_word = true;
        } else if ((c == '\'' || c == 0x2019) && in_word) {
            /* Inside a word only when a letter follows ("don't"); a closing quote ends it. */
            size_t m = 1;
            in_word = i + len < text.size() && latin_letter(cp_at(text, i + len, &m));
        } else {
            in_word = false;
            if (cjk_word(c)) ++n;
        }
        i += len;
    }
    return n;
}

std::vector<std::string> pack_text_units(const std::vector<std::string>& units, int64_t budget) {
    std::vector<std::string> out;
    int64_t words = 0;
    for (const std::string& u : units) {
        const int64_t w = text_words(u);
        if (!out.empty() && budget > 0 && words + w <= budget) {
            if (!u.empty() && !out.back().empty() && out.back().back() != ' ') {
                size_t len = 1;
                const uint32_t cp = cp_at(u, 0, &len);
                const unsigned char c = (unsigned char)u[0];
                const bool need_space =
                    !space_cp(cp) && !cjk_word(cp) && !ends_sentence(cp) && !ends_clause(cp) &&
                    (std::isalnum(c) || c == '"' || c == '\'' || c == '(' || c == '[' || c == '{' ||
                     (cp >= 0x80 && !closes(cp)));
                if (need_space) out.back() += ' ';
            }
            out.back() += u;
            words += w;
            continue;
        }
        out.push_back(u);
        words = w;
    }
    return out;
}

}  /* namespace server */
}  /* namespace rad */
