// The decisions the startup PCIe probe makes with, on the figures one cold start of this engine logged.
//
// A PCIe link that has been quiet parks below the speed the device reports for itself, and traffic retrains it: the
// launch whose readings are quoted here sat at 2.5 GT/s x16 after three minutes of quiet, copied 11 bursts of 64 MiB
// at 3.4 GB/s, retrained through the 12th (18.8 GB/s) and copied the rest at 26.8 GB/s with the link now reporting
// 16.0 GT/s x16.  A probe that believes its first bursts sets the PCIe share of the missed experts from a parked
// link, so the probe drives to the speed the device reports and copies there.  These checks hold that drive's rules.
#include <cmath>
#include <cstdio>

#include "halo/core/pcie_probe.hpp"

using halo::core::pcie_frac_for_gbps;
using halo::core::pcie_link_at_maximum;
using halo::core::pcie_link_speed_gt;
using halo::core::pcie_num_for_frac;
using halo::core::pcie_share_misses;

static int fail(const char* what) {
    std::printf("pcie_probe_test: FAILED %s\n", what);
    return 1;
}

static bool near(double got, double want) { return std::fabs(got - want) < 1e-9; }

int main() {
    // sysfs writes the speed with its unit words after the number, and nothing when the file has no answer.
    if (!near(pcie_link_speed_gt("16.0 GT/s PCIe"), 16.0)) return fail("\"16.0 GT/s PCIe\" parses to 16.0");
    if (!near(pcie_link_speed_gt("5.0 GT/s PCIe"), 5.0)) return fail("\"5.0 GT/s PCIe\" parses to 5.0");
    if (!near(pcie_link_speed_gt("2.5 GT/s PCIe"), 2.5)) return fail("\"2.5 GT/s PCIe\" parses to 2.5");
    if (!(pcie_link_speed_gt("") < 0.0)) return fail("an empty line is not a speed");
    if (!(pcie_link_speed_gt(nullptr) < 0.0)) return fail("no line at all is not a speed");

    // This card's own report: 16.0 GT/s x16 maximum.  The same card quiet is a Gen1 x16 and serving is a Gen4 x16.
    constexpr double kMaxGt = 16.0;
    constexpr int kMaxWidth = 16;
    if (pcie_link_at_maximum(2.5, 16, kMaxGt, kMaxWidth)) return fail("a Gen1-parked link keeps the probe driving");
    if (pcie_link_at_maximum(5.0, 16, kMaxGt, kMaxWidth)) return fail("a Gen2-parked link keeps the probe driving");
    if (!pcie_link_at_maximum(16.0, 16, kMaxGt, kMaxWidth)) return fail("the trained Gen4 x16 ends the drive");
    // A link narrower than the card's own maximum never reaches it, however long the probe drives: its fastest burst
    // is that slot's real figure, and that is the reduced share it should get.
    if (pcie_link_at_maximum(16.0, 8, kMaxGt, kMaxWidth)) return fail("a x8 link does not end the drive early");
    // An unreadable sysfs is the same, so a probe that cannot see the link cannot stop early either.
    if (pcie_link_at_maximum(-1.0, 0, -1.0, 0)) return fail("no sysfs answer does not end the drive");
    if (pcie_link_at_maximum(16.0, 16, -1.0, 0)) return fail("an unknown maximum does not end the drive");

    // The share follows the figure: the trained burst of that launch keeps the native share, and the parked bursts
    // the same link gave on the way up cost most of it.  20 GB/s is where the native share already applies, so the
    // 26.8 GB/s of a trained Gen4 x16 is above it and the 3.4 GB/s of a parked Gen1 x16 is far below.
    constexpr double kBase = 0.55;
    if (!near(pcie_frac_for_gbps(26.8, kBase), kBase)) return fail("a trained Gen4 x16 keeps the native share");
    if (!near(pcie_frac_for_gbps(20.0, kBase), kBase)) return fail("20 GB/s is where the native share applies");
    if (!near(pcie_frac_for_gbps(6.8, kBase), kBase * 6.8 / 20.0)) return fail("a Gen2 x16 share follows its rate");
    if (!near(pcie_frac_for_gbps(3.4, kBase), kBase * 3.4 / 20.0)) return fail("a Gen1 x16 share follows its rate");
    if (!(pcie_frac_for_gbps(3.4, kBase) < 0.2 * kBase)) return fail("a parked reading costs most of the share");
    if (!near(pcie_frac_for_gbps(-1.0, kBase), kBase)) return fail("a probe that could not run keeps the default");

    // The figure the drive is meant to reach, from the train of that cold start.  The probe times only the bursts its
    // own rule accepts, so the trained figure is what the drive ends with; a probe that gave up on the parked link
    // would set the share from 3.4 GB/s and get 0.09 of the native share instead of the native share.
    const double bursts[] = {3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 3.4, 18.8,
                             26.8, 26.8, 26.8, 26.8, 26.8, 26.8, 26.8, 26.8, 26.8, 26.8, 26.8, 26.8};
    double best = bursts[0];
    for (const double b : bursts) best = b > best ? b : best;
    if (pcie_frac_for_gbps(best, kBase) != kBase) return fail("the driven train gives the native share");
    if (pcie_num_for_frac(-1.0) != 0 || pcie_num_for_frac(0.0) != 0 ||
        pcie_num_for_frac(kBase) != 141 || pcie_num_for_frac(1.0) != 256)
        return fail("the share converts to 0..256 units with saturation");
    if (pcie_share_misses(0, 141) != 0 || pcie_share_misses(10, 0) != 0 ||
        pcie_share_misses(10, 141) != 5 || pcie_share_misses(100, 256) != 100)
        return fail("the distinct-miss share uses the QFN floor rule");

    std::printf("pcie_probe_test: parked links keep driving, a trained one stops the drive, "
                "and the share follows the figure (24 bursts of one cold start)\n");
    return 0;
}
