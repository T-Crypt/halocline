// src/program/serve/request_image.cpp - what every model checks once the prompt's images are placed.
#include "halo/protocol.hpp"
#include "prefix_anchor.hpp"
#include "request.hpp"

namespace halo::program::serve {

Flow Request::begin_quality_gate(const std::string& base, const std::string& out, int most_rows) {
    ppl = nullptr;
    if (req_ppl < 0 && !req_score) return Flow::proceed;
    std::string pe2;
    PplGate::configure(base, out);
    ppl = &PplGate::get();
    if (req_score) {
        if (!ppl->begin_score(ids.data(), n, score_cont.data(), (int64_t) score_cont.size(),
                              runtime_.n_vocab, req_score_top, pe2)) {
            std::printf("ERR %s\n", pe2.c_str());
            return Flow::next;
        }
        req_temperature = 0.0f;
        req_ppl_t = std::clamp(3, 1, most_rows);
        return Flow::proceed;
    }
    if (geni || !ppl->begin(req_ppl, ids.data(), n, runtime_.n_vocab, pe2)) {
        std::printf("ERR %s\n", geni ? "ppl: text only" : pe2.c_str());
        return Flow::next;
    }
    req_temperature = 0.0f;
    req_ppl_t = std::clamp(req_ppl_t, 1, most_rows);
    return Flow::proceed;
}

Flow Request::prepare_prompt() {
    if (const Flow flow = prepare_image(); flow != Flow::proceed) return flow;
    slot_b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    context = slot_b >= 0 ? runtime_.slot_context(slot_b) : runtime_.o.max_context;
    // A cold start must still be valid. Do not commit to the canonical spelling's cap yet.
    if (!answer_capacity(n, request_max, context, req_clip)) {
        if (req_clip && slot_b < 0) halo::protocol::emit_text(halo::protocol::context_no_room_line(n, context));
        else halo::protocol::emit_text(halo::protocol::context_overflow_line(n, request_max, context, slot_b));
        runtime_.admit_slot = -1;
        return Flow::next;
    }
    bad = false;
    for (int64_t t : ids) bad = bad || t < 0 || t >= runtime_.n_vocab;
    if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); return Flow::next; }

    return Flow::proceed;
}

}  // namespace halo::program::serve
