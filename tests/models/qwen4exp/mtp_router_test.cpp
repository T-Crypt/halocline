// tests/models/qwen4exp/mtp_router_test.cpp - the draft layer's supported router pairs and its by-name refusal.
#include "halo/models/qwen4exp/mtp_router.hpp"

#include <cstdio>
#include <string>

int main() {
    using namespace halo::models::qwen4exp;
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::printf("FAIL %s\n", what); ++bad; }
    };
    check(mtp_router_supported(512, 10), "Flash-Next 512/top-10 is supported");
    check(mtp_router_supported(256, 8), "A3B 256/top-8 is supported");
    check(!mtp_router_supported(512, 8), "512/top-8 is refused");
    check(!mtp_router_supported(256, 10), "256/top-10 is refused");
    check(!mtp_router_supported(384, 10), "a pruned 384-expert draft layer is refused");
    check(!mtp_router_supported(512, 12), "512/top-12 is refused");
    check(mtp_router_refusal(512, 10).empty() && mtp_router_refusal(256, 8).empty(),
          "supported pairs have no refusal");
    check(mtp_router_refusal(0, 0).empty(), "a dense draft layer has no router to refuse");
    check(!mtp_router_refusal(0, 10).empty(), "0 experts with a top-k is refused");
    const std::string e = mtp_router_refusal(384, 12);
    check(e.find("384 experts") != std::string::npos && e.find("top-12") != std::string::npos &&
              e.find("512 experts with top-10") != std::string::npos &&
              e.find("256 experts with top-8") != std::string::npos,
          "the refusal names the pack's pair and the supported pairs");
    if (bad == 0) std::printf("mtp_router_test: ok\n");
    return bad == 0 ? 0 : 1;
}
