// include/halo/program/nemotron_forms.hpp - what the Nemotron-H family shares at the text level: the `tekken`
// pre-tokenizer (the tokenizer.json BPE rule of Nemotron-Cascade 2/3) and its ChatML token names.
#pragma once

#include "halo/program/qwen_forms.hpp"

#include <cstddef>
#include <vector>

namespace halo::program::tokenizer {
/// The tekken pre-tokenizer of the Nemotron-Cascade tokenizer (llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN): `ends` gets
/// where each piece of the text ends.
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends);
}  // namespace halo::program::tokenizer

namespace halo::program {

/// Nemotron-Cascade's `<tool_call><function=...>` calls are the Qwen grammar.
inline grammar::ToolForm nemotron_tool_form() { return qwen_tool_form(); }

/// The end-of-turn tokens (`<|im_end|>` is the template's; `</s>` is generation_config.json's second eos), the ChatML
/// turn token, and the assistant role word. The model has no image or video pad token.
inline model::TokenNames nemotron_token_names() {
    return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant"};
}

}  // namespace halo::program
