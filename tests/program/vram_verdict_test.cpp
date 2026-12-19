// tests/program/vram_verdict_test.cpp - the serve start's READY VRAM verdict (CPU, no GPU).
//
// Boundary values: free equal to the floor and one MiB above are the ok INFO line; one MiB below and far below are
// the WARN line with the stable LOW-VRAM marker, the free figure, the floor and what it means.  The floor itself is
// the driver's page flag (256 MiB) or 128 MiB.
#include "program/serve/vram_budget.hpp"

#include <cstdio>
#include <string>

using halo::program::serve::VramVerdict;
using halo::program::serve::kVramFloorMib;
using halo::program::serve::kVramStallMib;
using halo::program::serve::vram_verdict;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-74s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    std::printf("vram_verdict_test\n");
    check(kVramFloorMib == 128 && kVramStallMib == 256, "floor constants: 128 MiB, 256 MiB when the driver pages");
    {
        const VramVerdict v = vram_verdict(128, 128);
        std::printf("  floor:    %s | %s\n", v.low ? "WARN" : "INFO", v.message.c_str());
        check(!v.low, "free == floor is INFO (not low)");
        check(has(v.message, "128 MiB free at READY") && has(v.message, "floor 128 MiB"), "ok line names free and floor");
        check(!has(v.message, "LOW-VRAM") && !has(v.message, "stall"), "ok line carries no LOW-VRAM marker or stall text");
    }
    {
        const VramVerdict v = vram_verdict(129, 128);
        std::printf("  floor+1:  %s | %s\n", v.low ? "WARN" : "INFO", v.message.c_str());
        check(!v.low && has(v.message, "129 MiB free at READY") && has(v.message, "floor 128 MiB"),
              "floor+1 is INFO with the free figure");
    }
    {
        const VramVerdict v = vram_verdict(127, 128);
        std::printf("  floor-1:  %s | %s\n", v.low ? "WARN" : "INFO", v.message.c_str());
        check(v.low, "floor-1 is WARN");
        check(has(v.message, "LOW-VRAM: ") && has(v.message, "127 MiB free at READY") && has(v.message, "below the 128 MiB floor"),
              "warn line carries LOW-VRAM, the free figure and the floor");
        check(has(v.message, "requests may stall"), "warn line says what it means");
    }
    {
        const VramVerdict v = vram_verdict(3, 256);
        std::printf("  far low:  %s | %s\n", v.low ? "WARN" : "INFO", v.message.c_str());
        check(v.low && has(v.message, "LOW-VRAM: 3 MiB free at READY, below the 256 MiB floor"),
              "far below the stall floor: WARN with the marker and figures");
    }
    {
        const VramVerdict z = vram_verdict(0, 128);
        check(z.low && has(z.message, "LOW-VRAM: 0 MiB free at READY"), "zero free is WARN, not treated as unknown");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
