// tests/models/mistral5/mxfp8_pack_test.cpp - host-only loader geometry for MXFP8 trunk packs (GGUF type 44
// E4M3 codes with a companion type 24 UE8M0 scale tensor). Covers the derived GDP projections and the
// 262,144-row output head written by tools/convert/mistral5.py --trunk mxfp8, the 112 qscale pairs, and the
// refusals that keep a BF16 pack on the BF16 path.
#include "models/mistral5/mxfp8_pack.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

halo::TensorInfo tensor(const std::string& name, uint32_t type, std::vector<uint64_t> shape) {
    halo::TensorInfo t;
    t.name = name;
    t.type = type;
    t.shape = std::move(shape);
    return t;
}

// Safetensors [out, in] becomes GGUF shape [in, out] (dimension 0 fastest).
std::pair<halo::TensorInfo, halo::TensorInfo> derived_pair(const std::string& weight_name, uint64_t rows,
                                                           uint64_t cols) {
    return {tensor(weight_name, 44, {cols, rows}),
            tensor(weight_name.substr(0, weight_name.size() - 7) + ".qscale_weight", 24, {cols / 32, rows})};
}
}  // namespace

int main() {
    using namespace halo::models::mistral5;
    using halo::TensorInfo;
    using halo::tensor_payload_bytes;

    // Names: every .weight has a .qscale_weight sibling and the reverse mapping round-trips.
    {
        std::string q;
        check(mxfp8_qscale_name("output.weight", q) && q == "output.qscale_weight", "output.weight -> output.qscale_weight");
        check(mxfp8_qscale_name("layers.0.attention.wq.weight", q) &&
                  q == "layers.0.attention.wq.qscale_weight",
              "GDP wq weight name maps to its qscale name");
        check(mxfp8_qscale_name("mtp_layers.0.shared_experts.w1.weight", q) &&
                  q == "mtp_layers.0.shared_experts.w1.qscale_weight",
              "MTP pair weight name maps to its qscale name");
        check(!mxfp8_qscale_name("output.scale", q), "a non-.weight name has no qscale sibling");
        check(!mxfp8_qscale_name(".weight", q), "an empty prefix is refused");
        std::string w;
        check(mxfp8_weight_name("output.qscale_weight", w) && w == "output.weight",
              "output.qscale_weight -> output.weight");
        check(mxfp8_weight_name("layers.3.attention.wk.qscale_weight", w) &&
                  w == "layers.3.attention.wk.weight",
              "GDP wk qscale name maps to its weight name");
        check(!mxfp8_weight_name("output.weight", w), "a weight name is not a qscale name");
        check(!mxfp8_weight_name(".qscale_weight", w), "an empty prefix is refused in reverse");
    }

    // The five derived GDP projection shapes (params.json: dim 3072, 24 qk heads x 3 x 128, 24 v heads x 3 x 64).
    {
        const std::pair<const char*, std::pair<uint64_t, uint64_t>> gdp[] = {
            {"layers.0.attention.wq.weight", {3072, 3072}},
            {"layers.0.attention.wk.weight", {9216, 3072}},
            {"layers.0.attention.wv.weight", {4608, 3072}},
            {"layers.0.attention.wo_gate.weight", {1536, 3072}},
            {"layers.0.attention.wo.weight", {3072, 1536}},
        };
        for (const auto& g : gdp) {
            const auto [wt, qt] = derived_pair(g.first, g.second.first, g.second.second);
            check(mxfp8_pair_ok(wt, qt), std::string(g.first) + ": type 44/24 pair has valid block-32 geometry");
            check(tensor_payload_bytes(wt) == g.second.first * g.second.second,
                  std::string(g.first) + ": code payload is one byte per value");
            check(tensor_payload_bytes(qt) == g.second.first * g.second.second / 32,
                  std::string(g.first) + ": scale payload is one byte per 32 values");
        }
    }

    // The untied output head: 262,144 x 3,072.
    {
        const auto [wt, qt] = derived_pair("output.weight", 262144, 3072);
        check(mxfp8_pair_ok(wt, qt), "output head type 44/24 pair is valid");
        check(wt.elements() == 805306368ull, "output head has 262,144 * 3,072 values");
        check(tensor_payload_bytes(wt) == 805306368ull, "output head codes are 768 MiB");
        check(tensor_payload_bytes(qt) == 25165824ull, "output head scales are 24 MiB");
        // The BF16 head payload is twice the codes; the MXFP8 pair keeps the 2.5+ GiB saving.
        check(tensor_payload_bytes(wt) + tensor_payload_bytes(qt) < 2 * 805306368ull,
              "MXFP8 head payload is smaller than the BF16 tensor");
    }

    // The 112 existing qscale pairs keep the same pairing rule (dense FFN, sparse MQA, indexer, shared experts, MTP).
    {
        const std::pair<const char*, std::pair<uint64_t, uint64_t>> pairs[] = {
            {"layers.1.ffn.ffn.w1.weight", {12288, 3072}},
            {"layers.1.ffn.ffn.w2.weight", {3072, 12288}},
            {"layers.4.attention.wq.weight", {4096, 3072}},
            {"layers.4.attention.wo.weight", {3072, 4096}},
            {"layers.4.attention.indexer.wq_b.weight", {512, 3072}},
            {"layers.1.shared_experts.w1.weight", {4096, 3072}},
            {"mtp_linear.weight", {3072, 6144}},
            {"mtp_layers.0.shared_experts.w2.weight", {3072, 4096}},
        };
        for (const auto& p : pairs) {
            const auto [wt, qt] = derived_pair(p.first, p.second.first, p.second.second);
            check(mxfp8_pair_ok(wt, qt), std::string(p.first) + ": existing pair geometry stays valid");
        }
    }

    // A BF16 pack: type 30 tensors and no type 24 scale tensor. The loader keeps them on the BF16 path;
    // neither a BF16 weight nor a lone scale name pairs under the MXFP8 rule.
    {
        const TensorInfo bf16 = tensor("output.weight", 30, {3072, 262144});
        const TensorInfo arbitrary_q = tensor("output.qscale_weight", 0, {96, 262144});
        check(!mxfp8_pair_ok(bf16, arbitrary_q), "a BF16 weight is not an MXFP8 type 44 pair");
        check(tensor_payload_bytes(bf16) == 2 * 805306368ull, "BF16 head payload is unchanged (1.5 GiB)");
    }

    // Refusals: every malformed pair is rejected before the loader accepts it.
    {
        const auto good = derived_pair("layers.0.attention.wk.weight", 9216, 3072);
        TensorInfo bad = good.second;
        bad.type = 0;
        check(!mxfp8_pair_ok(good.first, bad), "a type 0 scale tensor is refused");
        bad = good.second;
        bad.type = 30;
        check(!mxfp8_pair_ok(good.first, bad), "a BF16 scale tensor is refused");
        bad = good.second;
        bad.shape = {96 * 9216};
        check(!mxfp8_pair_ok(good.first, bad), "a one-dimensional scale tensor is refused");
        bad = good.second;
        bad.shape = {96, 9215};
        check(!mxfp8_pair_ok(good.first, bad), "a scale tensor with the wrong element count is refused");
        TensorInfo badw = good.first;
        badw.shape = {3088};   // 3088 is not a multiple of 32
        check(!mxfp8_pair_ok(badw, good.second), "a weight whose elements are not a multiple of 32 is refused");
        badw = good.first;
        badw.shape = {3072, 9216, 1};
        check(!mxfp8_pair_ok(badw, good.second), "a three-dimensional weight is refused");
        badw = good.first;
        badw.type = 30;
        check(!mxfp8_pair_ok(badw, good.second), "a type 30 weight with a type 24 scale is refused");
        TensorInfo empty = good.second;
        empty.shape = {96, 0};
        check(!mxfp8_pair_ok(good.first, empty), "an empty scale tensor is refused");
    }

    if (failures != 0) {
        std::printf("mxfp8 pack test FAILED: %d\n", failures);
        return 1;
    }
    std::printf("mxfp8 pack test ok\n");
    return 0;
}
