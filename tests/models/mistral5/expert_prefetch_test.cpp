// tests/models/mistral5/expert_prefetch_test.cpp - the --prefetch-experts chunk walk and teardown, host only.
// prefetch_experts() against fake read functions: the exact offsets and counts it asks for, a read that answers
// false, and a stop requested from inside a read callback.  The last case runs the loader's teardown pattern: an
// owner holding a std::jthread that request_stop()s and joins, destroyed while the walk still has work.  No pack and
// no file: every call runs in this process, in this order, so every byte expectation below is exact.
#include "models/mistral5/expert_prefetch.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stop_token>
#include <thread>
#include <vector>

namespace {
using halo::models::mistral5::kPrefetchChunkBytes;
using halo::models::mistral5::prefetch_experts;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

constexpr uint64_t kMiB = 1024u * 1024u;

/// One read the walk asked for: its offset from the start of the span, and the count the walk asked for.
struct Call {
    uint64_t offset;
    size_t count;
};

/// The fake read function.  It records every call, answers true for the first `ok_calls` calls and false after
/// that, and requests a stop on the call of index `stop_at` before it answers.  Call indexes are 0-based, like the
/// recorded calls.  The walk takes the read function by value, so the record lives outside it, behind `calls`.
struct FakeRead {
    std::vector<Call>* calls;
    size_t ok_calls = ~static_cast<size_t>(0);  // every call answers true
    int stop_at = -1;                           // no call requests a stop
    std::stop_source* src = nullptr;            // the source a `stop_at` call requests the stop on

    bool operator()(uint64_t offset, size_t count) const {
        const size_t n = calls->size();
        calls->push_back(Call{offset, count});
        if (stop_at >= 0 && n == static_cast<size_t>(stop_at) && src != nullptr) src->request_stop();
        return n < ok_calls;
    }
};

/// The walk's shape over the reads it recorded: the first offset is 0, every later offset is where the previous
/// read ended, and every count is at least one byte and at most one chunk.
void check_shape(const std::vector<Call>& calls, const char* what) {
    bool shape = true;
    uint64_t next = 0;
    for (const Call& c : calls) {
        if (c.offset != next || c.count == 0 || c.count > kPrefetchChunkBytes) shape = false;
        next = c.offset + c.count;
    }
    check(shape, what);
}

/// A read function that is not a lambda and holds nothing.
bool always_true(uint64_t, size_t) { return true; }
}  // namespace

int main() {
    // the shared chunk size, which the caller sizes its scratch buffer with
    check(kPrefetchChunkBytes == 8u * kMiB, "the prefetch chunk is 8 MiB");

    // an empty span: nothing to do, and no read asked
    {
        std::vector<Call> calls;
        const FakeRead read{&calls};
        check(prefetch_experts(std::stop_token{}, 0, read) == 0, "an empty span covers nothing");
        check(calls.empty(), "an empty span asks for no read");
    }
    {
        std::stop_source src;
        src.request_stop();
        std::vector<Call> calls;
        const FakeRead read{&calls};
        check(prefetch_experts(src.get_token(), 0, read) == 0, "an empty span with a stop asked covers nothing");
        check(calls.empty(), "an empty span with a stop asked asks for no read");
    }

    // a span under one chunk: one read for the whole span, from offset 0
    {
        std::vector<Call> calls;
        const FakeRead read{&calls};
        const uint64_t span = 4096;
        check(prefetch_experts(std::stop_token{}, span, read) == span, "a span under one chunk is covered");
        check(calls.size() == 1, "a span under one chunk is one read");
        check(calls.size() == 1 && calls[0].offset == 0 && calls[0].count == span,
              "that read is the whole span from offset 0");
    }

    // an exact multiple of the chunk: one read per chunk, and no zero-count read at the end
    {
        std::vector<Call> calls;
        const FakeRead read{&calls};
        const uint64_t span = 3 * kPrefetchChunkBytes;
        check(prefetch_experts(std::stop_token{}, span, read) == span, "an exact chunk multiple is covered");
        check(calls.size() == 3, "an exact chunk multiple is three reads, not four");
        check_shape(calls, "the chunk walk has no gap and no read past one chunk");
        bool exact = calls.size() == 3;
        for (size_t i = 0; i < calls.size(); ++i) {
            if (calls[i].offset != i * kPrefetchChunkBytes || calls[i].count != kPrefetchChunkBytes) exact = false;
        }
        check(exact, "the three reads are at offsets 0, one chunk and two chunks, one chunk each");
    }

    // a remainder: the last read carries what is left, so the counts add up to the span
    {
        std::vector<Call> calls;
        const FakeRead read{&calls};
        const uint64_t span = 2 * kPrefetchChunkBytes + 12345;
        check(prefetch_experts(std::stop_token{}, span, read) == span, "a span with a remainder is covered");
        check(calls.size() == 3, "a span with a remainder is three reads");
        check_shape(calls, "the remainder walk has no gap and no read past one chunk");
        const uint64_t want_offset[3] = {0, kPrefetchChunkBytes, 2 * kPrefetchChunkBytes};
        const size_t want_count[3] = {kPrefetchChunkBytes, kPrefetchChunkBytes, 12345};
        bool exact = calls.size() == 3;
        for (size_t i = 0; i < 3 && i < calls.size(); ++i) {
            if (calls[i].offset != want_offset[i] || calls[i].count != want_count[i]) exact = false;
        }
        check(exact, "the three reads are one chunk, one chunk and 12345 bytes");
        uint64_t summed = 0;
        for (const Call& c : calls) summed += c.count;
        check(summed == span, "the counts of a complete walk add up to the span");
    }

    // a read that answers false: the walk returns what the reads before it covered, and asks for no more
    {
        std::vector<Call> calls;
        FakeRead read{&calls};
        read.ok_calls = 2;  // the reads at index 0 and 1 answer true; the one at index 2 answers false
        const uint64_t span = 10 * kPrefetchChunkBytes;
        check(prefetch_experts(std::stop_token{}, span, read) == 2 * kPrefetchChunkBytes,
              "a failed read returns the bytes covered before it");
        check(calls.size() == 3, "a failed read ends the walk: three reads asked, no fourth");
        check_shape(calls, "the failed walk has no gap up to the read that failed");
    }
    {
        std::vector<Call> calls;
        FakeRead read{&calls};
        read.ok_calls = 0;  // the very first read answers false
        check(prefetch_experts(std::stop_token{}, 5 * kPrefetchChunkBytes, read) == 0,
              "a first read that fails covers nothing");
        check(calls.size() == 1, "a first read that fails is the only read asked");
    }

    // a stop asked before the walk: no read at all
    {
        std::stop_source src;
        src.request_stop();
        std::vector<Call> calls;
        const FakeRead read{&calls};
        check(prefetch_experts(src.get_token(), 5 * kPrefetchChunkBytes, read) == 0,
              "a stop asked before the walk covers nothing");
        check(calls.empty(), "a stop asked before the walk asks for no read");
    }

    // a stop asked inside the first read callback: that read counts, the walk stops before the next one
    {
        std::stop_source src;
        std::vector<Call> calls;
        FakeRead read{&calls};
        read.stop_at = 0;
        read.src = &src;
        check(prefetch_experts(src.get_token(), 5 * kPrefetchChunkBytes, read) == kPrefetchChunkBytes,
              "a stop asked in the first read covers that read only");
        check(calls.size() == 1, "a stop asked in the first read asks for no second read");
    }

    // a stop asked inside the third read callback: all three reads that answered true are covered
    {
        std::stop_source src;
        std::vector<Call> calls;
        FakeRead read{&calls};
        read.stop_at = 2;
        read.src = &src;
        check(prefetch_experts(src.get_token(), 9 * kPrefetchChunkBytes, read) == 3 * kPrefetchChunkBytes,
              "a stop asked in the third read covers the three reads it reached");
        check(calls.size() == 3, "a stop asked in the third read asks for no fourth read");
        check_shape(calls, "the stopped walk has no gap");
    }

    // the walk takes any read function: a plain function and a capture-free lambda answer the same way
    {
        const uint64_t span = 4 * kPrefetchChunkBytes;
        check(prefetch_experts(std::stop_token{}, span, &always_true) == span, "a plain function covers the span");
        const auto noop = [](uint64_t, size_t) { return true; };
        check(prefetch_experts(std::stop_token{}, span, noop) == span, "a capture-free lambda covers the span");
    }

    // a span far past any scratch buffer: the walk asks chunk after chunk, and this test holds no byte of the span
    {
        std::vector<Call> calls;
        const FakeRead read{&calls};
        const uint64_t span = 1024 * static_cast<uint64_t>(kPrefetchChunkBytes);  // 8 GiB of span, no byte of it held
        check(prefetch_experts(std::stop_token{}, span, read) == span, "a span past the scratch buffer is covered");
        check(calls.size() == 1024, "an 8 GiB span is 1024 chunk reads");
        check_shape(calls, "the 8 GiB walk keeps every read inside the chunk size");
    }

    // the loader's teardown (model.cpp's ~Model): the owner request_stop()s its jthread, then join()s it, while the
    // walk is inside a read.  The read waits until the stop is asked, so the interleaving is pinned: main sees the
    // first read enter, asks for the stop (what ~Model does to the jthread it owns), then joins.  The walk covers
    // that one read, sees the stop at the top of the next turn and returns; the join gives main the final counts.
    {
        std::stop_source src;
        std::atomic<uint64_t> reads{0};
        uint64_t covered = 0;
        {
            std::jthread t([&src, &reads, &covered] {
                covered = prefetch_experts(src.get_token(), 8 * kPrefetchChunkBytes, [&](uint64_t, size_t) {
                    if (reads.fetch_add(1) == 0)
                        while (!src.stop_requested()) std::this_thread::yield();
                    return true;
                });
            });
            while (reads.load() == 0) std::this_thread::yield();
            src.request_stop();
            t.join();
        }
        check(reads.load() == 1, "the walk left its first read on the stop and entered no second one before joining");
        check(covered == kPrefetchChunkBytes, "the torn-down walk returned the bytes covered before the stop");
    }

    std::printf("%s expert prefetch walk: %d failures\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
