// tests/program/grammar_guard_test.cpp - the pack vocabulary reader and the per-request window check (CPU only).
#include "tool_form_fixture.hpp"
#include "halo/program/grammar/guard.hpp"
#include "halo/program/mistral_forms.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace halo::program::grammar;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// ids: 0 { 1 } 2 "a" 3 : 4 1 5 True 6 <think> 7 </think> 8 <|im_end|> 9 " x" 10 "\n" 11 <tool_call> 12 hello
static const char* kVocab =
    "{\"{\": 0, \"}\": 1, \"\\\"a\\\"\": 2, \":\": 3, \"1\": 4, \"True\": 5, \"<think>\": 6, \"</think>\": 7, "
    "\"<|im_end|>\": 8, \"\xC4\xA0x\": 9, \"\xC4\x8A\": 10, \"<tool_call>\": 11, \"hello\": 12}";
static const char* kTypes = "[1, 1, 1, 1, 1, 1, 4, 4, 3, 1, 1, 4, 1]";
static const char* kTools =
    R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
    R"("properties":{"flag":{"type":"boolean"}},"required":["flag"]}}}],"tool_choice":"auto"})";

static PackVocab load() {
    PackVocab pv;
    std::string err;
    CHECK(vocab_from_pack(kVocab, kTypes, 14, {8}, pv, err));
    return pv;
}

int main() {
    set_test_tool_form();
    const PackVocab pv = load();
    CHECK(pv.vocab->bytes(0) == "{");
    CHECK(pv.vocab->bytes(2) == "\"a\"");
    CHECK(pv.vocab->bytes(9) == " x");
    CHECK(pv.vocab->bytes(10) == "\n");
    CHECK(pv.vocab->bytes(8) == "<|im_end|>");
    CHECK(pv.vocab->bytes(11) == "<tool_call>");
    CHECK(pv.vocab->bytes(13).empty());
    CHECK(pv.think_open == 6 && pv.think_close == 7);
    {
        PackVocab bad;
        std::string err;
        CHECK(!vocab_from_pack("[1]", kTypes, 14, {}, bad, err));
        CHECK(!vocab_from_pack(kVocab, "{}", 14, {}, bad, err));
    }

    const std::string jo = R"({"kind":"json_object"})";
    std::string err;
    {   // a valid object passes; a refused row is reported and its mask allows the object's opener only
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err) && g.on());
        const int32_t good[] = {0, 2, 3, 4, 1};
        CHECK(g.scan(good, 5) == -1);
    }
    {
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t bad[] = {12};
        CHECK(g.scan(bad, 1) == 0);
        std::vector<float> bias;
        g.mask_bias({}, bias);
        CHECK(bias.size() == pv.vocab->size());
        CHECK(bias[0] == 0.0f && std::isinf(bias[12]) && std::isinf(bias[8]));
        std::vector<float> user(pv.vocab->size(), 0.0f);
        user[0] = 5.0f;
        g.mask_bias(user, bias);
        CHECK(bias[0] == 5.0f);
        CHECK(g.take(0));
        const int32_t rest[] = {2, 3, 4, 1};
        CHECK(g.scan(rest, 4) == -1);
        CHECK(g.misses() == 1);
    }
    {   // an end token only where the object is complete
        Guard g(pv);
        CHECK(g.begin(jo, nullptr, 0, err));
        const int32_t early[] = {0, 8};
        CHECK(g.scan(early, 2) == 1);
        Guard h(pv);
        CHECK(h.begin(jo, nullptr, 0, err));
        const int32_t done[] = {0, 1, 8};
        CHECK(h.scan(done, 3) == -1);
    }
    {   // a prompt that ends inside a thinking block: free text until the block closes
        Guard g(pv);
        const int64_t prompt[] = {9, 10, 6, 10};
        CHECK(g.begin(jo, prompt, 4, err));
        const int32_t out[] = {12, 12, 7, 0, 1};
        CHECK(g.scan(out, 5) == -1);
        Guard h(pv);
        const int64_t closed[] = {6, 10, 7, 10};
        CHECK(h.begin(jo, closed, 4, err));
        const int32_t first[] = {12};
        CHECK(h.scan(first, 1) == 0);
    }
    {   // tools: free text passes, the opener starts the grammar, then the layout is enforced
        Guard g(pv);
        CHECK(g.begin(kTools, nullptr, 0, err) && g.on());
        const int32_t text[] = {12, 9, 12};
        CHECK(g.scan(text, 3) == -1);
        const int32_t call[] = {11, 12};
        CHECK(g.scan(call, 2) == 1);
        std::vector<float> bias;
        g.mask_bias({}, bias);
        CHECK(bias[10] == 0.0f && std::isinf(bias[12]));
    }
    {   // tool_choice none: no grammar, the guard stays off
        Guard g(pv);
        CHECK(g.begin(R"({"kind":"tools","tools":[{"name":"f","parameters":{}}],"tool_choice":"none"})", nullptr, 0, err));
        CHECK(!g.on());
    }
    {   // a slot's guard is its own: two interleaved windows, one refused row each, the states stay apart
        Guard a(pv), b(pv);
        CHECK(a.begin(jo, nullptr, 0, err) && b.begin(jo, nullptr, 0, err));
        const int32_t wa[] = {0, 2, 12, 4};   // refused at row 2
        const int32_t wb[] = {0, 2, 3, 4};
        CHECK(a.scan(wa, 4) == 2);
        CHECK(b.scan(wb, 4) == -1);
        std::vector<float> bias;
        a.mask_bias({}, bias);
        CHECK(bias[3] == 0.0f && std::isinf(bias[12]));
        CHECK(a.take(3));
        const int32_t na[] = {4, 1};
        CHECK(a.scan(na, 2) == -1);   // the corrected row 3 is what the slot continues from
        const int32_t nb[] = {1};
        CHECK(b.scan(nb, 1) == -1);
        CHECK(a.misses() == 1 && b.misses() == 0);
    }
    {
        Guard g(pv);
        CHECK(!g.begin("{", nullptr, 0, err));
    }
    {   // Mistral's control tokens carry their literal text: [TOOL_CALLS] starts the grammar and [ARGS] matches it
        static const char* mistral_vocab =
            "{\"[TOOL_CALLS]\": 0, \"[ARGS]\": 1, \"ping\": 2, \"{\": 3, \"}\": 4, \"\\\"on\\\"\": 5, \":\": 6, "
            "\"true\": 7, \",\": 8, \"\\\"xs\\\"\": 9, \"[\": 10, \"1\": 11, \"]\": 12, \"[THINK]\": 13, "
            "\"[/THINK]\": 14, \"hello\": 15}";
        static const char* mistral_types = "[3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 4, 1]";
        static const char* tools =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"on":{"type":"boolean"},"xs":{"type":"array","items":{"type":"integer"}}},"required":["on"]}}}]})";
        ToolForm saved = tool_form();
        set_tool_form(halo::program::mistral5_tool_form());
        PackVocab mpv;
        std::string merr;
        CHECK(vocab_from_pack(mistral_vocab, mistral_types, 16, {}, mpv, merr, "[THINK]", "[/THINK]"));
        PackVocab legacy;
        CHECK(vocab_from_pack(mistral_vocab, mistral_types, 16, {}, legacy, merr));
        CHECK(legacy.think_open == 13 && legacy.think_close == 14);
        CHECK(mpv.vocab->bytes(0) == "[TOOL_CALLS]" && mpv.vocab->bytes(1) == "[ARGS]");
        CHECK(mpv.think_open == 13 && mpv.think_close == 14);
        Guard g(mpv);
        CHECK(g.begin(tools, nullptr, 0, merr) && g.on());
        // Reasoning may mention the trigger, but it must not start the grammar until the thinking closes.
        const int32_t thought[] = {13, 0, 15, 14, 15};
        CHECK(g.scan(thought, 5) == -1);
        // The real call opens on the control token; arguments missing the closing ']' are refused at the '}' row.
        const int32_t malformed[] = {0, 2, 1, 3, 5, 6, 7, 8, 9, 6, 10, 11, 4};
        CHECK(g.scan(malformed, 13) == 12);
        std::vector<float> bias;
        g.mask_bias({}, bias);
        CHECK(bias[12] == 0.0f && std::isinf(bias[4]));
        CHECK(g.take(12));
        const int32_t close[] = {4};
        CHECK(g.scan(close, 1) == -1);
        Guard h(mpv);
        CHECK(h.begin(tools, nullptr, 0, merr) && h.on());
        const int32_t valid[] = {0, 2, 1, 3, 5, 6, 7, 8, 9, 6, 10, 11, 12, 4};
        CHECK(h.scan(valid, 14) == -1);
        set_tool_form(saved);
    }
    if (g_fail == 0) std::printf("grammar_guard_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
