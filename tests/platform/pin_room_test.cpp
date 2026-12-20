// tests/platform/pin_room_test.cpp - the mlock room arithmetic, CUDA pin budget and log line (CPU, no GPU).
//
// RLIMIT_MEMLOCK bounds mlock and mlock2 only.  The pure part is its soft limit less a 1 GiB margin, capped by an
// optional explicit budget, less the bytes already locked: unlimited/unknown limit and no budget keeps no cap; a
// limit at or below the margin caps to zero; exactly the allowance and one byte more; a tiny limit; locked past the
// allowance; budget lower than the limit.  A low RLIMIT_MEMLOCK does not cap the CUDA pin budget or pin_budget_allows.
// Also the terse warning text, the live readers and lock_resident_bounded on an 8 MiB limit.
#include "halo/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

#include <sys/resource.h>

using halo::platform::MemlockLimit;
using halo::platform::PinRoom;
using halo::platform::kPinLimitMargin;
using halo::platform::pin_limit_line;
using halo::platform::pin_room;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-74s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
constexpr uint64_t kMib = 1ull << 20, kGib = 1ull << 30;
}  // namespace

int main() {
    std::printf("pin_room_test\n");
    check(kPinLimitMargin == 1ull << 30, "margin constant is 1 GiB");
    {
        const PinRoom r = pin_room(MemlockLimit{false, 0}, 3 * kGib);
        check(!r.capped && r.more == 0 && r.allowance == 0, "unknown/unlimited limit, no budget: no cap (as before)");
        check(pin_limit_line(MemlockLimit{false, 0}, 3 * kGib) == "RLIMIT_MEMLOCK unlimited, 3072 MiB locked",
              "unlimited line says no cap and the locked figure");
    }
    {
        const PinRoom r = pin_room(MemlockLimit{false, 0}, 3 * kGib, 8 * kGib);
        check(r.capped && r.allowance == 8 * kGib && r.more == 5 * kGib, "unlimited limit with a budget: budget less locked");
    }
    {
        const uint64_t limit = 8 * kGib;
        const PinRoom r = pin_room(MemlockLimit{true, limit}, 1 * kGib);
        check(r.capped && r.allowance == limit - kPinLimitMargin && r.more == limit - kPinLimitMargin - kGib,
              "8 GiB limit, 1 GiB locked: margin applied, room is limit - margin - locked");
    }
    {
        const PinRoom r = pin_room(MemlockLimit{true, kPinLimitMargin}, 0);
        check(r.capped && r.allowance == 0 && r.more == 0, "limit equal to the margin caps to zero");
        const PinRoom t = pin_room(MemlockLimit{true, 16 * kMib}, 0);
        check(t.capped && t.allowance == 0 && t.more == 0, "tiny 16 MiB limit caps to zero");
    }
    {
        const uint64_t allow = 8 * kGib - kPinLimitMargin;
        const PinRoom at = pin_room(MemlockLimit{true, 8 * kGib}, allow);
        const PinRoom over = pin_room(MemlockLimit{true, 8 * kGib}, allow + 1);
        const PinRoom past = pin_room(MemlockLimit{true, 8 * kGib}, 100 * kGib);
        check(at.more == 0, "locked exactly the allowance: room 0");
        check(over.more == 0 && over.allowance == allow, "locked one byte over: room saturates at 0, allowance kept");
        check(past.more == 0 && past.capped, "locked far past the allowance: room 0, capped");
        const PinRoom one = pin_room(MemlockLimit{true, 8 * kGib}, allow - 1);
        check(one.more == 1, "one byte below the allowance: room 1");
    }
    {
        const PinRoom r = pin_room(MemlockLimit{true, 12 * kGib}, 2 * kGib, 3 * kGib);
        check(r.capped && r.allowance == 3 * kGib && r.more == 1 * kGib, "budget below limit - margin: budget caps");
        check(pin_limit_line(MemlockLimit{true, 12 * kGib}, 2 * kGib, 3 * kGib) ==
                  "RLIMIT_MEMLOCK 12288 MiB, budget 3072 MiB, margin 1024 MiB, 2048 MiB locked, 1024 MiB more may be mlocked",
              "text names limit, budget, margin, locked bytes and room");
    }
    {
        const MemlockLimit l{true, 8 * kGib};
        check(pin_limit_line(l, 1 * kGib) ==
                  "RLIMIT_MEMLOCK 8192 MiB, margin 1024 MiB, 1024 MiB locked, 6144 MiB more may be mlocked",
              "text names RLIMIT_MEMLOCK, margin, locked bytes and room");
        check(pin_limit_line(MemlockLimit{true, 64 * kMib}, 0) ==
                  "RLIMIT_MEMLOCK 64 MiB, margin 1024 MiB, 0 MiB locked, 0 MiB more may be mlocked",
              "text for a tiny limit says zero room");
    }
    {
        // the live readers: memlock_limit agrees with a direct getrlimit; pinned_bytes_now is a plain figure
        struct rlimit rl {};
        const bool ok = getrlimit(RLIMIT_MEMLOCK, &rl) == 0;
        const MemlockLimit live = halo::platform::memlock_limit();
        check(!ok || (rl.rlim_cur == RLIM_INFINITY ? !live.known : (live.known && live.bytes == (uint64_t) rl.rlim_cur)),
              "memlock_limit() matches getrlimit(RLIMIT_MEMLOCK)");
        const uint64_t pinned = halo::platform::pinned_bytes_now();
        (void) pinned;
        check(true, "pinned_bytes_now() reads without failing");
    }
    {
        // an 8 MiB RLIMIT_MEMLOCK bounds mlock only; the CUDA host-registration budget stays unbounded
        struct rlimit old {};
        const bool have = getrlimit(RLIMIT_MEMLOCK, &old) == 0;
        const uint64_t low = 8 * kMib;
        bool lowered = false;
        if (have && (old.rlim_cur == RLIM_INFINITY || old.rlim_cur > low) &&
            (old.rlim_max == RLIM_INFINITY || low <= old.rlim_max)) {
            struct rlimit at = old;
            at.rlim_cur = low;
            lowered = setrlimit(RLIMIT_MEMLOCK, &at) == 0;
        }
        struct rlimit now {};
        (void) getrlimit(RLIMIT_MEMLOCK, &now);
        const bool at8 = have && now.rlim_cur == low;
        const PinRoom low_room = pin_room(MemlockLimit{true, low}, 0);
        check(low_room.capped && low_room.more == 0, "an 8 MiB limit leaves no mlock room under the 1 GiB margin");
        uint64_t budget = 7;
        std::string why = "old";
        const bool budgeted = halo::platform::pin_budget(budget, why);
        check(!budgeted, "RLIMIT_MEMLOCK does not cap the CUDA pin budget");
        uint64_t room = 7;
        why = "old";
        check(halo::platform::pin_budget_allows(64 * kMib, room, why) && room == 0 && why.empty(),
              "pin_budget_allows passes under an 8 MiB RLIMIT_MEMLOCK (the driver decides)");
        if (at8) {
            void* mem = std::malloc(64 * 1024);
            const auto lr = mem != nullptr ? halo::platform::lock_resident_bounded(mem, 64 * 1024, "pin_room_test mlock")
                                            : halo::platform::LockResult{};
            check(mem != nullptr && !lr.ok && lr.locked_bytes == 0 &&
                      lr.note.find("RLIMIT_MEMLOCK") != std::string::npos,
                  "lock_resident_bounded caps mlock to zero on an 8 MiB limit and names RLIMIT_MEMLOCK");
            std::free(mem);
        }
        if (lowered) (void) setrlimit(RLIMIT_MEMLOCK, &old);
    }
    {
        // the fallback decision and its warning text
        using halo::platform::PinBacking;
        const uint64_t mib1024 = 1024 * kMib, mib256 = 256 * kMib;
        const auto pinned = halo::platform::pin_verdict("token embedding", mib1024, mib1024, mib1024, "");
        check(pinned.backing == PinBacking::Pinned && pinned.line.empty(),
              "the whole buffer registered: pinned, no warning line");
        const auto sliced = halo::platform::pin_verdict("streamed K/V", mib1024, mib256, mib256, "driver refused");
        check(sliced.backing == PinBacking::Sliced &&
                  sliced.line == "streamed K/V: sliced pin 256 of 1024 MiB (driver refused)",
              "a partial registration is sliced and names the bytes");
        const auto page = halo::platform::pin_verdict("token embedding", mib1024, 0, 0, "page-lock budget allows 0 MiB");
        check(page.backing == PinBacking::Pageable &&
                  page.line == "token embedding: pageable fallback, 1024 MiB not pinned (room 0 MiB: page-lock budget allows 0 MiB)",
              "nothing registered: pageable fallback with the marker, bytes, room and reason");
        check(page.line.find("pageable fallback") != std::string::npos && page.line.find("token embedding") != std::string::npos,
              "pageable warning names the buffer and carries the marker");
        const auto refused = halo::platform::pin_verdict("staged copy buffers", 64 * kMib, 0, 0, "");
        check(refused.backing == PinBacking::Pageable &&
                  refused.line == "staged copy buffers: pageable fallback, 64 MiB not pinned (room 0 MiB: pin refused)",
              "an empty reason reads pin refused");
        const auto exact = halo::platform::pin_verdict("staged copy buffers", 64 * kMib, 64 * kMib, 0, "ignored");
        check(exact.backing == PinBacking::Pinned && exact.line.empty(), "registered == requested is pinned even with room 0");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
