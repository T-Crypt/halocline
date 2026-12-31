# Sampling and thinking

A request's sampling fields win. A field it leaves out takes the server option of the same name, then the model file's `sampling`
default, then the engine's. `/props` reports what is in effect. An out-of-range value is a 400 that names the field.

| Field | Type, values | What it does |
| --- | --- | --- |
| `temperature` | number >= 0 | `0` is greedy. Greedy requests stay exact under every other setting. |
| `top_p` | (0, 1] | Keep the smallest set reaching this probability. `1` is off. |
| `top_k` | integer >= 0 | Keep the K likeliest tokens. `0` or `-1` is off. |
| `min_p` | [0, 1] | Drop tokens below `min_p` times the top token's probability. |
| `repetition_penalty` | > 0 | Multiplicative penalty on tokens in the window. `1` is off. |
| `presence_penalty`, `frequency_penalty` | number | Flat, and count-based, penalties. `0` is off. |
| `penalty_last_n` | 0..4096 | Window for the penalties; `0` turns them off. |
| `seed` | integer | Fixes the random draw. Without one, each request is seeded from the clock. |
| `relaxed_drafting` | [0, 1] or `false` | This request's relaxed-drafting threshold. `false` or `0` forces exact sampling. |

Also read: `max_tokens` / `max_completion_tokens` (`0` or `-1` = the rest of the context), `stop`, `logit_bias`, `reasoning_effort`,
`enable_thinking`, `reasoning_budget_tokens` (`0` = no thinking budget). Anthropic's `thinking.budget_tokens` is the same budget.

Disabling calls keeps the tool declarations in the prompt for these JSON formats:

| Endpoint | `tool_choice` | Format |
| --- | --- | --- |
| Chat Completions | `"none"` | `response_format.type`: `json_schema` or `json_object` |
| Responses | `"none"` | `text.format.type`: `json_schema` or `json_object` |
| Messages | `{"type":"none"}` | `output_config.format.type`: `json_schema` |

This preserves the prefix when switching to JSON output. Both `count_tokens` endpoints include these declarations.
They leave less room for the answer. Omit `tools` to exclude them. With calls disabled, plain text prompts omit the declarations.

llama.cpp clients also work: `POST /tokenize` (`content`, `parse_special`) and `/detokenize` (`tokens`) use the model's tokenizer, `/props` reports `chat_template_caps` for the model (tool calls, parallel calls, reasoning effort,
system role, preserve reasoning), `chat_template_kwargs.preserve_reasoning` keeps earlier turns' thinking in the prompt, and
`reasoning_budget` is read on the chat endpoint: `0` is thinking off, `-1` is no cap at the highest effort, and N > 0 is an N-token
budget at the level it names (up to 2048 low, up to 8192 medium, else high). When fields disagree, off from any of them wins, then
`chat_template_kwargs.reasoning_effort`, then `reasoning_effort`, then the level a `reasoning_budget` implies, and last the entry's
`reasoning-effort` (unset: the template's default). For the token
cap, `reasoning_budget_tokens` wins over `thinking_budget_tokens`, then `reasoning_budget`, then `thinking.budget_tokens`.

2026-12-29: `POST /tokenize` also takes the vLLM and Hyperflare shape. Send exactly one of `prompt` (raw text),
`messages` (a Chat Completions array) or `content` (the llama.cpp form above). The reply has `tokens`, `count` and
`max_model_len` (the served context); `return_token_strs: true` adds `token_strs`, one vocabulary string per token. The
`content` form keeps its `parse_special` option. `messages` uses the same encoder as
`/v1/chat/completions/count_tokens`, so it honours `tools`, `tool_choice`, `response_format`, `reasoning_effort`,
`reasoning_budget` and `chat_template_kwargs`, and gives exactly the token ids a chat request submits. Media in
`messages` is priced as on the count routes: `count` adds `media_reserve` and the media is not read or encoded.

## Logprobs

A request can ask for each generated token's log probability and the likeliest tokens at its place. The engine computes them
on the GPU from the row's full head logits: the natural log of the token's probability under the model's own distribution,
before temperature, penalties, `logit_bias`, top-k/top-p and any grammar mask. The reply's tokens are the same with or
without them.

- **Chat Completions:** `logprobs: true` and `top_logprobs` (0 to 20). `choices[0].logprobs.content` has one entry per answer
  token, `{token, logprob, bytes, top_logprobs: [{token, logprob, bytes}]}`, likeliest first. Streaming: each chunk carries the
  entries of its tokens.
- **Thinking and tool calls:** Halocline adds `logprobs.reasoning_content` (the thinking's tokens) and `logprobs.tool_calls`
  (`[{index, content}]`, each call's tokens as the model wrote them, markup included): the least likely token of a call is where
  the model guessed.
- **Responses:** `include: ["message.output_text.logprobs"]` with `top_logprobs` fills `output_text.logprobs` and each
  `response.output_text.delta`; Halocline adds `logprobs` to reasoning and call items (and to `response.reasoning_text.delta` and
  `response.function_call_arguments.delta`).
- **Anthropic Messages** (a Halocline extension; the API has no such field): the same `logprobs` and `top_logprobs`. Each
  `content_block_delta` carries `logprobs`, the entries of its tokens; the message, or else `message_delta`, carries the
  `logprobs` object above.
- **Uses:** with `response_format` set to a schema whose field is an `enum`, the `top_logprobs` at the value's first
  token give each label's probability (a classifier); in an agent, a tool call whose least likely token sits far below
  its alternative is one the model was unsure of.
- Tokens the server writes itself (the close of a thinking budget) have none.
- 2026-12-06: every close the server writes is also named in the usage (`thinking_closed`, below), so a client need not
  infer it from a missing logprobs entry.

## Streaming usage and error bodies (2026-12-29)

- **`stream_options.include_usage`.** On `/v1/chat/completions` with `"stream": true` and
  `"stream_options": {"include_usage": true}`, every chunk carries `usage: null`, the finish chunk keeps its
  `finish_reason` with `usage: null`, and a final chunk with `choices: []` and the total `usage` comes before
  `[DONE]`, as OpenAI documents. `timings` rides that final usage chunk. Without the flag, or with it `false`, the
  finish chunk keeps the usage as before.
- **OpenAI-shaped error bodies.** Chat Completions and the other OpenAI-shaped routes return `type`, `message`,
  `param` and `code`; a context overflow sets `code: "context_length_exceeded"` and `param: null` beside its token
  counts. Responses errors already used this shape.

## Score a given text: `POST /v1/score`

Since 0.5.4. The server reads a prompt and returns the log-probability of each token of a `continuation` you supply. It
generates nothing, and it does not store the text in the conversation cache.

```json
{"apply_chat_template": true, "prompt": "What is the capital of France?", "enable_thinking": false,
 "continuation": "Paris", "top_k": 5}
```

| Field | Value |
| --- | --- |
| `apply_chat_template` | Required. `true` renders the prompt with the model's chat template; `false` reads `prompt` as raw text. |
| `prompt` or `messages` | Exactly one. `messages` needs `apply_chat_template: true` and holds text only. |
| `continuation` | Required. The text to score. |
| `top_k` | 0 to 256 likeliest tokens for each position. Default 0. |
| `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `chat_template_kwargs`, `tools` | As in Chat Completions. Only with `apply_chat_template: true`. |

An unknown field gets a 400. The answer has one entry in `positions` for each continuation token, `{token_id, token,
logprob, top_logprobs}`, and `usage` with `prompt_tokens` and `continuation_tokens`. On Flash-Next and the A3B the values
match the quality gate's to its last printed digit
([score-parity](../../evals/2026-12-22/score-parity/)). The 27B was not checked.

## Thinking

- **Mistral 5:** the v15 template has only low, high and max effort. A request that turns thinking off
  (`enable_thinking: false`, an effort of `none`, or `reasoning_budget: 0`) renders `reasoning_effort: "low"` and ends
  the prompt with an empty `[THINK][/THINK]` block. Assistant turns without thinking in that request's history
  get the same empty block.
- **Budget:** `answer-room` keeps output tokens for the close and the answer by limiting the thinking to the cap minus the reserve. A smaller
  budget (the request's, else the entry's `reasoning-budget-tokens`) still wins. Reserved space does not guarantee a complete answer.
  - `auto` (the default): the reserve is `min(max(512, cap // 4), cap // 2)`. An 8,192-token cap allows 6,144 thinking tokens and keeps
    2,048; a 700-token cap allows 350 and keeps 350. A cap under 32 tokens is left as it is.
  - A whole number `N`: a fixed reserve at any cap, larger or smaller than `auto`'s, so thinking is limited to `cap - N` (`1024` with a
    4,096-token cap leaves 3,072). `0` reserves nothing. An `N` of the cap or more leaves thinking one token.
  - In a config file the value is `"auto"` or a whole number, written `100` or `"100"`; on the command line, `--answer-room auto` or
    `--answer-room 100`. A negative number, `true`, `false` or any other text is refused at start.
  Examples: `"answer-room": "auto"`, `"answer-room": 2048` (think longer at large caps), `"answer-room": 0` (no reserve).
  - A request's explicit budget of 0 or less opts out in every mode.
  - 2026-12-06: **where the close lands.** When the answer room set the budget, the thinking runs on to its first line end
    within a grace of `min(128, reserve // 4)` tokens past the budget and closes there; with no line end in that span it
    closes where the grace ends. Before this the close landed on the budget's last token, mid-sentence or mid-number.
    A budget the request or the entry names is a hard cap: it closes where it runs out, with no grace. The server
    writes only the dialect's own close (`</think>`), never words in the model's voice (the invented wrap-up sentence
    went in 0.2.0).
- **The close is reported** (2026-12-06). When the server writes the thinking's close itself, the usage says so and
  why: `usage.thinking_closed` on `/v1/chat/completions` (with `usage.completion_tokens_details.reasoning_tokens`),
  the `message_delta` usage on `/v1/messages`, and `response.usage` on `/v1/responses`, streaming or not:
  `{"by": "budget" | "loop" | "answer_now" | "end_in_thinking", "after_tokens": N}`. `budget` is a thinking budget or
  the answer room, `loop` the thinking-loop guard, `answer_now` the client's `POST /v1/answer_now`, and
  `end_in_thinking` a turn the model ended inside its thinking. A reply whose thinking closed itself has no field.
- **Comparing with another engine.** llama.cpp and most servers do not cap thinking. Set `answer-room 0` (or send
  `reasoning_budget_tokens: 0`) for any run compared with another engine, or the two engines think to different lengths.

## Answer now

A client can end a reply's thinking while it runs: `POST /v1/answer_now` closes the thinking and the reply goes on to its answer
in the same response. The engine finishes the decode window under way, so a few more thinking tokens may arrive first; the close
then follows them, the way the budget closes, and the engine reads only the close, however long the thinking was. It works on
`/v1/chat/completions`, `/v1/messages` and `/v1/responses`, streaming or not, and with `--parallel` slots. A request nobody asks
runs exactly as before.

- **Naming the request:** every chat response carries `X-Request-Id`, the response's own id (`chatcmpl-...`, `msg_...`, `resp_...`,
  also the `id` of a stream's chunks). Send `{"request_id": "<id>"}`. A client that sends `x-client-request-id` with its request can
  use that value instead, before any reply arrives. Or name the session: `{"session_id": "<id>"}` or the request's
  [session header](../running.md#session-affinity) on the call, which picks the session's newest running request.
- **Reply:** `200 {"object": "answer_now", "request_id": "...", "state": "thinking"}`. A request still `queued` or reading its
  `prompt` takes it too, and closes its thinking at its first token.
- **Refusals:** `409` with `error.code` `not_thinking` and `error.state` `answering` or `finished`, or a message naming thinking off;
  `404` with `unknown_request` or `unknown_session`; `400` `no_target` without a request id or session.

```sh
curl -s 127.0.0.1:8080/v1/answer_now -H 'Content-Type: application/json' -d '{"request_id": "chatcmpl-..."}'
```

The call takes the API key like every `/v1` route. A page on another origin reads `X-Request-Id` through `--cors-origin`.

### Detecting Halocline

`/props` (llama.cpp's route, unchanged for its clients) carries one extra key, `halo`: `{"version": "...", "capabilities":
["answer_now", "logprobs", "documents"]}`. A client that finds `halo` there talks to Halocline; `"answer_now" in halo.capabilities` says the
endpoint above is served, `"logprobs"` that logprobs come back on all three APIs with the thinking's and tool calls' tokens
([logprobs](#logprobs)), `"documents"` that messages may carry PDF and text documents ([documents](documents.md)), and `"video"` (only
while video is on) that this model takes video parts now (image input on, a model that reads video, FFmpeg found:
[video](../running.md#video)). Later features add their names to the same list.

## Thinking loops

- **Loops:** when one token repeats 256 times inside the thinking, the server closes the thinking and the model answers
  (`thinking-loop-tokens`). Only the thinking is watched. `finish_reason` stays honest.
- **Line loops:** when the thinking's last 128 non-blank lines hold 24 or fewer distinct lines ("OK." / "Let me run." / "Go."
  over and over), the server closes the thinking the same way (`thinking-loop-lines`, the window; `0` turns it off). An
  earlier assistant turn sent back with such a loop in its `reasoning_content` is cut where the loop starts and marked
  `[repeated lines removed]`, so the loop is not read again on every later turn of a tool chain.

## Mistral 5 tool calls

The JSON grammar permits an end token after each complete call, including after up to 16 spaces, tabs or newlines.
Object alternatives inherit shared properties and required fields. A branch can exclude a field with `false`.

The server stops the reply on any of these conditions, even with `--no-grammar`:

- More than 32,768 generated tool tokens or 128 calls in one reply.
- Eight consecutive calls with the same name and arguments.
- A repeating sequence of up to 64 tokens across a 1,024-token argument window, checked every 512 tokens.
- 256 consecutive whitespace tokens between calls or after the last call.

These limits can reject intentional repetition or large batches. They do not limit reasoning or ordinary answers.
Split large requests into smaller batches. A lower request token limit still applies.
The server reports `length` for Chat Completions, `max_tokens` for Messages and `incomplete` for Responses.
These limits do not indicate an engine error. Do not execute tool calls from an incomplete reply.
All three APIs wait for a complete Mistral call before sending its arguments and token log probabilities.
This can delay the first tool event. Check the slot for progress while the call is in progress.

## The model file's defaults

The model's GGUF metadata keys `general.sampling.temp`, `top_p`, `top_k`, `min_p`, `penalty_repeat` and `penalty_last_n` are the defaults of
the matching fields. A bad value stops the start. The defaults in effect print on the model's line (`temp=1.0 top_p=0.95 ...`).

## Raw completions: `POST /v1/completions` (2026-12-29)

OpenAI-compatible raw text completions, without a chat template, a thinking budget or a parser. Eval tools such as
LocalBench call it with `echo: true` and `logprobs: 40` to read prompt-token log probabilities.

```json
{"model": "halo", "prompt": "The capital of France is", "max_tokens": 8, "logprobs": 5, "echo": true}
```

| Field | Value |
| --- | --- |
| `prompt` | Required. A string, an array of strings (one choice per prompt), a token-ID array, or an array of token-ID arrays. Empty text and empty token arrays get a 400. |
| `max_tokens` | Integer >= 0. Omitted is 16. `0` generates nothing; with `echo: true` it returns the prompt only. |
| `echo` | `true` returns the prompt text before the generated text. |
| `logprobs` | Integer 0..256. With `max_tokens` > 0 the limit is 20 (the engine's generated-token limit); up to 256 applies to prompt scoring with `max_tokens: 0`. Each choice gets `logprobs: {tokens, token_logprobs, top_logprobs, text_offset}`. Prompt token 0 has `null` logprob and `null` top_logprobs. |
| `stop`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty`, `penalty_last_n`, `seed`, `relaxed_drafting` | As in Chat Completions (see the table above). |
| `stream`, `stream_options` | Not supported. `stream: true` gets a 400 naming `stream`. |
| `n`, `best_of` | Only `1` is supported; any other value gets a 400 naming the field. |
| `suffix`, `tools`, `tool_choice`, `logit_bias` and any other field | A 400 naming the field. |

Generated tokens use the normal generation path. Prompt logprobs with `echo: true` come from the teacher-forced score
path (`POST /v1/score` with token 0 as the prompt prefix), so token 0 is `null` and the rest match `/v1/score` with the
same `top_k` (the request's `logprobs`). The answer has `object: "text_completion"`, `id`, `created`, `model`,
`choices`, and `usage` with `prompt_tokens`, `completion_tokens` and `total_tokens`.
