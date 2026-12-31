// src/models/mistral5/draft_vocab.hpp - the --draft-vocab file: little-endian int32 token ids, strictly ascending.
#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace halo::models::mistral5 {

inline bool read_draft_vocab(const std::string& path, int64_t n_vocab, std::vector<int32_t>& ids, std::string& err) {
    ids.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    const std::streamoff size = f.tellg();
    if (size <= 0 || size % 4 != 0) {
        err = path + ": " + std::to_string((long long) size) + " bytes is not a list of int32 token ids";
        return false;
    }
    f.seekg(0);
    std::vector<int32_t> got((size_t) size / 4);
    if (!f.read(reinterpret_cast<char*>(got.data()), size)) {
        err = path + ": short read";
        return false;
    }
    if (got.size() > (size_t) n_vocab) {
        err = path + ": " + std::to_string((long long) got.size()) + " ids for a vocabulary of " + std::to_string((long long) n_vocab);
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const int32_t id = got[i];
        if (id < 0 || id >= n_vocab) {
            err = path + ": id " + std::to_string((long long) id) + " at row " + std::to_string((long long) i) +
                  " is outside [0, " + std::to_string((long long) n_vocab) + ")";
            return false;
        }
        if (i > 0 && id <= got[i - 1]) {
            err = path + ": row " + std::to_string((long long) i) + " (id " + std::to_string((long long) id) +
                  ") does not follow id " + std::to_string((long long) got[i - 1]) + ": the list must be strictly ascending";
            return false;
        }
    }
    ids = std::move(got);
    return true;
}

}  // namespace halo::models::mistral5
