"""Exercise the production draft allocation with CPU-only device boundaries."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'src/models/qwen4exp/serve/batch.cpp'


def body(text, anchor):
    """Return the complete braced block following one unique anchor."""
    assert text.count(anchor) == 1, anchor
    start = text.index('{', text.index(anchor))
    depth = 0
    for end in range(start, len(text)):
        if text[end] == '{':
            depth += 1
        elif text[end] == '}':
            depth -= 1
            if depth == 0:
                return text[start:end + 1]
    raise AssertionError('Unclosed production block')


def main():
    source = SOURCE.read_text()
    marker = source.index("// the next windows' drafts")
    start = source.rfind('if (real)', 0, marker)
    block = body(source[start:], 'if (real)')
    sort_start = source.index('template <class Less>')
    sort_end = source.index('}  // namespace', sort_start)
    sorting = source[sort_start:sort_end]
    prefix = r'''
#include "program/serve/batch_plan.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>
using Clock = std::chrono::steady_clock;
struct Session {};
struct Cum { float th() const { return 0.5f; } };
struct Slot {
    float acc = 1;
    int since_draft = 0, n_dr = 0;
    int32_t dr[8] = {};
    float dprob[8] = {};
    Cum cum;
};
using BSlot = Slot;
void check(bool condition, const char* message);
constexpr int stride = 4 * 2048;
struct Mtp {
    int cap = 7;
    int snapshots = 0, offset[8] = {};
    float* original = nullptr;
    std::vector<float> saved = std::vector<float>(8 * stride);
    bool needs_snapshot = false, rows_ok = true, pending = false;
    bool fail = false, fail_flush = false;
    int queued[8] = {}, drained[8] = {};
    std::vector<int> flushed;
    std::vector<std::pair<int, int>> generated;
    std::vector<int> deferred;
    int max_drafts() const { return cap; }
    void set_max_drafts(int value) { cap = value; }
    void set_ple_session(Session*) {}
    void set_cum_th(float) {}
    const float* keep_rows(const float* rows, int n, std::string&) {
        ++snapshots;
        std::copy_n(rows, n * stride, saved.data());
        return saved.data();
    }
    void inspect(int id, const float* row) {
        const float* base = needs_snapshot ? saved.data() : original;
        rows_ok = rows_ok && row == base + offset[id] && row[0] == id + 1 && row[stride - 1] == id + 1;
    }
    bool pending_ready(int id, int first) const {
        return queued[id] == 32 || (first > 0 && queued[id] == first);
    }
    bool flush(int id, std::string& error) {
        if (!queued[id]) return true;
        flushed.push_back(id);
        drained[id] = queued[id];
        queued[id] = 0;
        if (fail_flush) error = "injected flush failure";
        return !fail_flush;
    }
    bool draft_seq(int id, const float* row, int, const int32_t*, int64_t, int,
                   int32_t*, std::string& error, float*, int* count) {
        if (!flush(id, error)) return false;
        inspect(id, row);
        std::fill_n(original, 8 * stride, -1.f);
        generated.emplace_back(id, cap);
        *count = cap;
        if (fail) error = "injected draft failure";
        return !fail;
    }
    bool defer_rows(int id, const float* row, const int32_t*, int64_t n, int64_t, std::string& error) {
        if (queued[id] + n > 32 && !flush(id, error)) return false;
        queued[id] += static_cast<int>(n);
        inspect(id, row);
        pending = true;
        deferred.push_back(id);
        return true;
    }
    bool idle(std::string&) { pending = false; return true; }
};
struct Verifier {
    std::vector<float> values = std::vector<float>(8 * stride);
    const float* final_R_all() const { return values.data(); }
};
struct Runtime {
    Mtp mtp;
    Verifier ver;
    struct Geometry { int hc = 4, n_embd = 2048; } g;
    std::vector<Slot> bs = std::vector<Slot>(8);
    std::vector<std::vector<std::shared_ptr<Session>>> bslot_ss;
    Session* rsp = nullptr;
    std::string err;
    double bt_draft = 0, bt_draft_last = 0;
    int rows[8] = {}, lens[8] = {}, n_keep[8] = {}, r0s[8] = {};
    int32_t outb[8] = {};
    int64_t p0s[8] = {};
    const char* fin_of[8] = {};
    int S = 0, R = 0;
    Runtime() : bslot_ss(1, std::vector<std::shared_ptr<Session>>(8)) {
        for (auto& session : bslot_ss[0]) session = std::make_shared<Session>();
    }
    bool step(const std::vector<int>& ids, int budget, const std::vector<int>& finished = {}) {
        constexpr int MR = 8;
        [[maybe_unused]] const int MB = budget;
        S = R = static_cast<int>(ids.size());
        mtp.generated.clear();
        mtp.deferred.clear();
        mtp.flushed.clear();
        mtp.snapshots = 0;
        mtp.original = ver.values.data();
        const int continuing = S - static_cast<int>(finished.size());
        mtp.needs_snapshot = continuing > 0 && continuing < budget;
        for (int i = 0; i < S; ++i) {
            rows[i] = ids[i];
            mtp.offset[ids[i]] = i * stride;
            std::fill_n(mtp.original + i * stride, stride, ids[i] + 1);
            lens[i] = n_keep[i] = 1;
            r0s[i] = i;
            fin_of[i] = std::find(finished.begin(), finished.end(), ids[i]) == finished.end() ? nullptr : "stop";
        }
        const auto w3 = Clock::now();
        const auto msd = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
'''
    suffix = r'''
        if (mtp.needs_snapshot) check(mtp.snapshots == 1, "drafts require one snapshot");
        else check(mtp.snapshots == 0, "no snapshot when no slot drafts");
        check(mtp.rows_ok, "each slot reads its own intact row from the expected buffer");
        check(!mtp.pending, "idle waits for the final deferred copy");
        return true;
    }
};
int failures = 0;
void check(bool condition, const char* message) {
    if (!condition) {
        if (failures < 4) std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}
std::vector<int> generated_counts(const Runtime& runtime) {
    std::vector<int> values;
    for (auto item : runtime.mtp.generated) values.push_back(item.second);
    return values;
}
int main() {
    Runtime runtime;
    check(runtime.step({0, 1, 2, 3}, 8), "four active slots complete");
    check(generated_counts(runtime) == std::vector<int>({1, 1, 1, 1}),
          "four active slots generate one draft each, not full chains");
    check(runtime.mtp.cap == 7, "the configured cap survives the batch");
    for (int budget = 1; budget <= 8; ++budget) {
        for (int active = 1; active <= budget; ++active) {
            for (int cap : {0, 1, 3, 7}) {
                Runtime sample;
                sample.mtp.cap = cap;
                std::vector<int> ids;
                for (int i = 0; i < active; ++i) ids.push_back(i);
                check(sample.step(ids, budget), "budgeted round completes");
                int total = 0;
                for (const auto& item : sample.mtp.generated) {
                    const int wanted = budget / active - 1 + (item.first < budget % active ? 1 : 0);
                    check(item.second == std::min(cap, wanted), "each selected slot respects its row share and configured cap");
                    total += item.second;
                }
                check(total + active <= budget, "drafts and base rows fit the verifier");
                check(sample.mtp.cap == cap, "explicit configured caps remain unchanged");
                check(sample.mtp.generated.size() + sample.mtp.deferred.size() == ids.size(),
                      "each continuing slot drafts or retains its rows");
            }
        }
    }
    Runtime sparse;
    check(sparse.step({1, 3, 5, 7}, 8), "sparse slot IDs complete");
    check(generated_counts(sparse) == std::vector<int>({1, 1, 1, 1}), "the budget depends on active count, not slot IDs");
    Runtime ranked;
    ranked.bs[7].since_draft = 20;
    ranked.bs[5].since_draft = 40;
    check(ranked.step({0, 1, 3, 4, 5, 7}, 8), "ranked selection completes");
    check(ranked.mtp.generated == std::vector<std::pair<int, int>>({{5, 1}, {7, 1}}),
          "the best ranked slots receive the remaining draft rows");
    Runtime finishing;
    check(finishing.step({0, 1, 2, 3}, 8, {0, 1}), "finishing requests complete");
    check(generated_counts(finishing) == std::vector<int>({3, 3}), "finished slots give their budget to continuing requests");
    Runtime mixed;
    check(mixed.step({7, 2, 4, 1, 3, 0, 6, 5}, 8, {2, 6}), "mixed completion preserves slot order");
    check(mixed.mtp.deferred == std::vector<int>({1, 3, 0, 5}), "deferred rows skip finished and drafting slots");
    Runtime empty;
    check(empty.step({0, 1}, 8, {0, 1}), "all requests can finish together");
    check(empty.mtp.generated.empty() && empty.mtp.deferred.empty(), "finished requests do no draft work");
    Runtime transition;
    for (int active : {6, 4, 2, 1, 4, 6}) {
        std::vector<int> ids;
        for (int i = 0; i < active; ++i) ids.push_back(i);
        check(transition.step(ids, 8), "occupancy transition completes");
        check(transition.mtp.cap == 7, "occupancy changes do not reduce later solo limits");
    }
    Runtime saturated;
    std::vector<int> ids = {7, 2, 4, 1, 3, 0, 6, 5};
    int pending[8] = {};
    for (int elapsed = 0; elapsed < 104; ++elapsed) {
        if (elapsed % 3 == 0) std::rotate(ids.begin(), ids.begin() + 1, ids.end());
        check(saturated.step(ids, 8), "saturated window completes");
        std::vector<int> expected;
        for (int id : ids) {
            const int first = 8 * (1 + id % 4);
            const int end = elapsed + (id >= 4);
            if (end >= first && (end - first) % 32 == 0) {
                expected.push_back(id);
                check(saturated.mtp.drained[id] == (end == first ? first : 32), "split flush preserves the row group");
                pending[id] = id < 4 ? 1 : 0;
            } else {
                ++pending[id];
            }
            check(saturated.mtp.queued[id] == pending[id], "queue depth on each side of the split");
            check(saturated.bs[id].since_draft == elapsed + 1, "catch-up does not reset draft priority");
        }
        check(expected.size() <= 1 && saturated.mtp.flushed == expected, "split catch-ups use adjacent windows by slot ID");
        check(saturated.mtp.generated.empty() && saturated.mtp.deferred.size() == 8, "saturation suppresses drafts");
    }
    Runtime skew;
    skew.bs[4].since_draft = 7;
    skew.mtp.queued[4] = 10;
    skew.mtp.queued[5] = 31;
    skew.mtp.queued[6] = 7;
    skew.mtp.queued[3] = 31;
    check(skew.step(ids, 8), "unequal queues enter saturation");
    check(skew.mtp.flushed == std::vector<int>({5}) && skew.mtp.drained[5] == 32 && skew.mtp.queued[5] == 0 &&
          skew.mtp.queued[4] == 11 && skew.mtp.queued[6] == 8 && skew.mtp.queued[3] == 32,
          "only a complete group moves earlier, regardless of window count");
    check(skew.step(ids, 8), "unequal queues continue");
    check(skew.mtp.drained[4] == 11 && skew.mtp.drained[3] == 32 && skew.mtp.queued[4] == 1 && skew.mtp.queued[3] == 1,
          "missed phase and normal overflow still drain before append");
    Runtime partial;
    partial.mtp.queued[7] = 31;
    partial.bs[7].acc = 0;
    check(partial.step(ids, 8, {4}) && partial.mtp.queued[7] == 32, "no early drain below saturation");
    check(saturated.step(ids, 8, {0, 2, 4, 6}), "four requests finish at a flush boundary");
    auto& resumed = saturated.mtp.flushed;
    std::sort(resumed.begin(), resumed.end());
    check(resumed == std::vector<int>({1, 3, 5, 7}), "only continuing slots flush for their drafts");
    check(generated_counts(saturated) == std::vector<int>({1, 1, 1, 1}), "drafts resume at lower occupancy");
    for (int elapsed : {7, 8, 31, 32}) {
        Runtime rejected;
        for (int i = 0; i < elapsed; ++i) check(rejected.step(ids, 8), "queue the first group");
        rejected.mtp.fail_flush = true;
        check(!rejected.step(ids, 8) && rejected.err == "injected flush failure", "early, staggered and overflow errors propagate");
    }
    Runtime failing;
    failing.mtp.fail = true;
    check(!failing.step({0, 1, 2, 3}, 8), "draft errors propagate");
    check(failing.mtp.cap == 7, "draft errors restore the configured cap");
    return failures ? 1 : 0;
}
'''
    # The extracted insertion sort needs its standard declarations first.
    program = prefix[:prefix.index('struct Session')] + sorting + prefix[prefix.index('struct Session'):] + block + suffix
    with tempfile.TemporaryDirectory(prefix='batch-draft-budget-') as directory:
        binary = str(Path(directory) / 'check')
        compiler = sys.argv[1] if len(sys.argv) > 1 else 'c++'
        subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror',
                        '-I', str(ROOT / 'src'), '-x', 'c++', '-', '-o', binary],
                       input=program, text=True, check=True)
        result = subprocess.run([binary], check=False)
        return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())
