// tests/models/qwen4exp/qsa_stream_split_test.cpp - mode-1 streamed residency host contract:
// qsa_stream_rows (rows per attention pass in a streamed slot) and the segment-vs-pass split that
// stage_batch uploads at kVerifyMaxT + row offset.
#include "halo/models/qwen4exp/decode/layer.hpp"
#include "halo/models/qwen4exp/kernels/qsa_seg.hpp"
#include "halo/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>

using halo::core::QsaState;
using halo::core::qsa_kv_resident_min;
using halo::core::qsa_stream_rows;
using halo::kernels::kQsaSegMaxRows;
using halo::kernels::kVerifyMaxT;
using halo::kernels::QsaSeg;
using halo::kernels::QsaShapes;
using halo::kernels::qsa_real_shapes;
using halo::kernels::qsa_seg_pass_intersections;

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++bad;
        }
    };

    // A streamed layer keeps its K/V slots. Only the pooled index moves into the elastic arena.
    {
        using namespace halo::core;
        struct Reset {
            ~Reset() {
                qsa_set_kv_elastic(0);
                qsa_set_kv_resident(0);
            }
        } reset;
        const ModelGeometry g;
        constexpr int64_t cells = 32771;   // a partial last page
        constexpr int64_t extra = 32768;
        constexpr int64_t resident = 20480;
        constexpr int64_t more = 4096;
        const auto s = qsa_real_shapes();
        qsa_set_kv_resident(resident);
        const auto fixed = qsa_state_bytes(g, cells, false);
        const auto ring = qsa_state_bytes(g, cells, false, 4096);
        qsa_set_kv_elastic(4096);
        const auto backed = qsa_state_bytes(g, cells, false);
        const uint64_t rows = cells / s.idx_block + 2;   // two spare rows
        check(fixed == backed + rows * g.idx_key_dim * sizeof(float), "only the pooled index leaves fixed storage");
        check(qsa_state_bytes(g, cells, false, 4096) == ring, "the draft ring has no elastic index");
        check(qsa_state_bytes(g, cells + extra, false) == backed + extra / s.page_size * sizeof(int32_t),
              "only the page table grows with the logical context");
        qsa_set_kv_resident(resident + more);
        const uint64_t kv = 2 * more * g.n_head_kv * g.head_dim * sizeof(uint16_t);
        const uint64_t maps = 5 * (more / s.page_size) * sizeof(int32_t);
        check(qsa_state_bytes(g, cells, false) == backed + kv + maps, "the physical slots still own K/V and maps");
    }

    // ---- qsa_stream_rows: one page per indexer block, plus two partial pages. For the real shape
    // (idx_top_k 2048, idx_block 4) that is 2048 / 4 + 2 = 514 pages per attention pass.
    {
        const QsaShapes s = qsa_real_shapes();
        QsaState st;
        auto rows_for = [&](int64_t slots) {
            st.n_slots = slots;
            return qsa_stream_rows(st, s);
        };
        check(rows_for(0) == 0, "0 pages gives 0 rows");
        check(rows_for(1) == 0, "1 page gives 0 rows");
        check(rows_for(513) == 0, "513 pages is below one pass");
        check(rows_for(514) == 1, "514 pages is exactly one pass");
        check(rows_for(515) == 1, "515 pages still floors to one pass");
        check(rows_for(1027) == 1, "1027 pages is one page short of two passes");
        check(rows_for(1028) == 2, "1028 pages is exactly two passes");
        check(rows_for(1542) == 3, "1542 pages is exactly three passes");
        check(rows_for(4112) == 8, "4112 pages is eight passes");
        check(rows_for(4625) == 8, "4625 pages is one page short of nine passes");
        check(rows_for(4626) == 9, "4626 pages is nine passes");

        int prev = -1;
        for (int64_t n = 0; n <= 5000; ++n) {
            const int r = rows_for(n);
            check(r >= prev, "rows per pass is monotonic in pages");
            if (n > 0) {
                if (n % 514 == 0)
                    check(r == prev + 1, "rows per pass increases by one at each pass boundary");
                else
                    check(r == prev, "rows per pass is flat between pass boundaries");
            }
            prev = r;
        }

        // No saturation: the division floors and does not clamp.
        check(rows_for(514LL * 100000) == 100000, "a large pool scales without a clamp");

        // --kv-resident settings map to page counts through the minimum streamed pool (5120 cells,
        // rounded up to 4-cell pages); qsa_stream_rows itself only sees n_slots.
        const int64_t min_cells = qsa_kv_resident_min();
        check(min_cells > 0, "qsa_kv_resident_min is positive");
        const int64_t page = s.page_size;
        check(page > 0, "the page size is positive");
        const int64_t settings[] = {0, 1, 1024, min_cells - 1, min_cells, min_cells + 1,
                                    8192, 16384, 32768, 65536, 131072};
        int prev_rows = -1;
        const int64_t min_slots = (min_cells + page - 1) / page;
        for (int64_t cells : settings) {
            const int64_t budget = std::max(cells, min_cells);
            const int64_t slots = (budget + page - 1) / page;
            st.n_slots = slots;
            const int rows = qsa_stream_rows(st, s);
            check(rows >= prev_rows, "rows per pass is monotonic in the --kv-resident budget");
            if (cells <= min_cells)
                check(rows == rows_for(min_slots), "a budget below the minimum uses the minimum streamed pool");
            prev_rows = rows;
        }
        check(rows_for(min_slots) == 2, "the minimum streamed pool holds two passes");
        check(rows_for((131072 + page - 1) / page) == 63, "131072 resident cells holds 63 passes");

        // A different shape changes the per-pass page requirement.
        QsaShapes s2 = s;
        s2.idx_top_k = 512;
        s2.idx_block = 4;
        st.n_slots = 129;
        check(qsa_stream_rows(st, s2) == 0, "alternate shape: 129 pages is below its 130-page pass");
        st.n_slots = 130;
        check(qsa_stream_rows(st, s2) == 1, "alternate shape: 130 pages is exactly one pass");
    }

    // ---- qsa_seg_pass_intersections: split a segment into the KV-pass pieces stage_batch uploads.
    {
        static_assert(2 * kVerifyMaxT <= kQsaSegMaxRows, "the split table fits the QSA segment rows");
        constexpr int kSplitEntries = kQsaSegMaxRows - kVerifyMaxT;
        static_assert(kSplitEntries >= kVerifyMaxT, "a full verify window fits in the split table");

        std::array<QsaSeg, 2 * kQsaSegMaxRows> table;
        auto reset = [&]() {
            for (auto& e : table) e = QsaSeg{-1, 0, 0, 0};
        };
        QsaSeg* const out = table.data() + kVerifyMaxT;

        auto validate = [&](int slot, int r0, int n, int rows_per_pass, int expected) {
            reset();
            const int written =
                qsa_seg_pass_intersections(slot, r0, n, rows_per_pass, out, kSplitEntries);
            check(written == expected, "split returns the expected entry count");
            if (written < 0) return;
            int cursor = r0;
            int matched = 0;
            for (int t = 0; t < kSplitEntries; ++t) {
                if (out[t].slot != slot) {
                    check(out[t].slot == -1, "untouched split entries keep the negative slot");
                    continue;
                }
                check(out[t].first == t, "a split entry is stored at its row offset");
                check(out[t].pad == 0, "the split entry pad is zero");
                check(out[t].len > 0, "every split entry has a positive row count");
                check(out[t].first >= r0 && out[t].first + out[t].len <= r0 + n,
                      "a split entry stays inside the segment");
                check(out[t].len <= rows_per_pass, "a split entry fits one pass");
                check(out[t].first / rows_per_pass == (out[t].first + out[t].len - 1) / rows_per_pass,
                      "a split entry lies in one pass aligned to rows_per_pass");
                check(out[t].first == cursor, "the split entries cover the segment with no gap or overlap");
                cursor += out[t].len;
                ++matched;
            }
            check(matched == written, "the number of stored entries matches the return value");
            check(cursor == r0 + n, "the split entries cover exactly [r0, r0 + n)");
            // Unused table positions beyond max_entries remain untouched.
            for (size_t i = (size_t) (kVerifyMaxT + kSplitEntries); i < table.size(); ++i)
                check(table[i].slot == -1, "entries past max_entries are untouched");
        };

        // Inside one pass, with a null slot index: the slot value is copied as given.
        validate(0, 0, 3, 8, 1);
        // Crossing one pass boundary: [2,4) and [4,6).
        validate(42, 2, 4, 4, 2);
        {
            reset();
            const int w = qsa_seg_pass_intersections(42, 2, 4, 4, out, kSplitEntries);
            check(w == 2, "one boundary crossing writes two entries");
            check(out[2].slot == 42 && out[2].first == 2 && out[2].len == 2, "first crossing entry is [2,4)");
            check(out[4].slot == 42 && out[4].first == 4 && out[4].len == 2, "second crossing entry is [4,6)");
        }
        // Crossing three passes: [1,3), [3,6), [6,8).
        validate(7, 1, 7, 3, 3);
        {
            reset();
            const int w = qsa_seg_pass_intersections(7, 1, 7, 3, out, kSplitEntries);
            check(w == 3, "three pass intersections write three entries");
            check(out[1].slot == 7 && out[1].first == 1 && out[1].len == 2, "first three-pass entry is [1,3)");
            check(out[3].slot == 7 && out[3].first == 3 && out[3].len == 3, "second three-pass entry is [3,6)");
            check(out[6].slot == 7 && out[6].first == 6 && out[6].len == 2, "third three-pass entry is [6,8)");
        }
        // Ending exactly on a boundary writes no zero-length entry.
        validate(3, 4, 4, 4, 1);
        {
            reset();
            const int w = qsa_seg_pass_intersections(3, 4, 4, 4, out, kSplitEntries);
            check(w == 1, "a segment ending on a boundary writes one entry");
            check(out[4].slot == 3 && out[4].first == 4 && out[4].len == 4, "boundary-ending entry is [4,8)");
            check(out[8].slot == -1, "no zero-length entry is written on the boundary");
        }
        // A full eight-pass range with one row per pass fits in at most eight entries and the table.
        validate(5, 0, 8, 1, 8);
        {
            reset();
            const int w = qsa_seg_pass_intersections(5, 0, 8, 1, out, kSplitEntries);
            check(w == 8, "full eight-pass range writes eight entries");
            check(w <= kVerifyMaxT, "the verify window bounds the split entries");
            check(kVerifyMaxT + w <= kQsaSegMaxRows, "split entries fit kQsaSegMaxRows");
            for (int t = 0; t < 8; ++t)
                check(out[t].slot == 5 && out[t].first == t && out[t].len == 1, "one row per pass in the split");
        }
        // The last slot of the verify window is addressable.
        validate(9, 7, 1, 1, 1);

        // Exceeding max_entries returns -1 and leaves the table untouched.
        reset();
        const int over = qsa_seg_pass_intersections(9, 0, 8, 2, out, 6);
        check(over == -1, "a split past max_entries returns -1");
        for (int t = 0; t < kSplitEntries; ++t) check(out[t].slot == -1, "a refused split writes no entries");
        reset();
        const int fits = qsa_seg_pass_intersections(9, 0, 8, 2, out, 7);
        check(fits == 4, "the same split fits when max_entries covers the last entry offset");
    }

    if (bad == 0) std::printf("qsa_stream_split_test: ok\n");
    return bad == 0 ? 0 : 1;
}
