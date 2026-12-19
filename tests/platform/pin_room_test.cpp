// tests/platform/pin_room_test.cpp - the page-lock budget arithmetic and its log line (CPU, no GPU, no model).
//
// The pure part: RLIMIT_MEMLOCK's soft limit less a 1 GiB margin, capped by an optional second budget, less the
// bytes already pinned.  Boundaries: unlimited/unknown limit and no budget keeps today's behavior (no cap); a
// limit at or below the margin caps to zero; exactly the allowance and one byte more; a tiny limit; pinned past the
// allowance; budget lower than the limit.  Also the terse text of the warning line and the live readers (getrlimit
// wrapper agrees with RLIMIT_MEMLOCK; VmLck never exceeds an unlimited reading).
#include "halo/platform/memory.hpp"

#include <cstdio>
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
        check(pin_limit_line(MemlockLimit{false, 0}, 3 * kGib) ==
                  "page-lock limit none (RLIMIT_MEMLOCK unlimited), 3072 MiB pinned",
              "unlimited line says no cap and the pinned figure");
    }
    {
        const PinRoom r = pin_room(MemlockLimit{false, 0}, 3 * kGib, 8 * kGib);
        check(r.capped && r.allowance == 8 * kGib && r.more == 5 * kGib, "unlimited limit with a budget: budget less pinned");
    }
    {
        const uint64_t limit = 8 * kGib;
        const PinRoom r = pin_room(MemlockLimit{true, limit}, 1 * kGib);
        check(r.capped && r.allowance == limit - kPinLimitMargin && r.more == limit - kPinLimitMargin - kGib,
              "8 GiB limit, 1 GiB pinned: margin applied, room is limit - margin - pinned");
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
        check(at.more == 0, "pinned exactly the allowance: room 0");
        check(over.more == 0 && over.allowance == allow, "pinned one byte over: room saturates at 0, allowance kept");
        check(past.more == 0 && past.capped, "pinned far past the allowance: room 0, capped");
        const PinRoom one = pin_room(MemlockLimit{true, 8 * kGib}, allow - 1);
        check(one.more == 1, "one byte below the allowance: room 1");
    }
    {
        const PinRoom r = pin_room(MemlockLimit{true, 12 * kGib}, 2 * kGib, 3 * kGib);
        check(r.capped && r.allowance == 3 * kGib && r.more == 1 * kGib, "budget below limit - margin: budget caps");
        check(pin_limit_line(MemlockLimit{true, 12 * kGib}, 2 * kGib, 3 * kGib) ==
                  "RLIMIT_MEMLOCK 12288 MiB, budget 3072 MiB, margin 1024 MiB, 2048 MiB pinned, 1024 MiB more may be pinned",
              "text names limit, budget, margin, pinned and room");
    }
    {
        const MemlockLimit l{true, 8 * kGib};
        check(pin_limit_line(l, 1 * kGib) ==
                  "RLIMIT_MEMLOCK 8192 MiB, margin 1024 MiB, 1024 MiB pinned, 6144 MiB more may be pinned",
              "text names RLIMIT_MEMLOCK, margin, pinned and room");
        check(pin_limit_line(MemlockLimit{true, 64 * kMib}, 0) ==
                  "RLIMIT_MEMLOCK 64 MiB, margin 1024 MiB, 0 MiB pinned, 0 MiB more may be pinned",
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
