#pragma once

#include <cstdint>

namespace fixture {

// MMQ reads full tiles at the widest expert's stride. Allow one row per token plus one tile beyond the last expert.
constexpr int64_t identity_entries(int64_t rows, int top_k) { return rows + rows / top_k + 128; }

}  // namespace fixture
