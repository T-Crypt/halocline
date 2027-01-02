> [!NOTE]
> 0.5.0 is Halocline's first release. The entries from 0.4.1 down are Basalt's, kept from the snapshot with the names
> changed: they record Basalt's releases, not Halocline's.

# Changelog

Releases, newest first. Versions are 0.x: a minor release adds a model or another large change; a patch release brings fixes and smaller features, and can rename or remove a flag (a removed or renamed flag breaks a config, as Basalt keeps no shims, so each entry's Upgrading section lists them). Each release is an annotated tag `vX.Y.Z` with a GitHub Release carrying its entry. From 0.5.0 each release carries a Linux x64 archive laid out as an install prefix, with its SHA-256; or build from source ([building](../building.md)).

| Release | Date | Summary |
| --- | --- | --- |
| [0.6.2](0.6.2.md) | 2027-01-02 | Mistral 5 adaptive expert swap reliability (#276, #287) and glass-box water column (#286, #288); server fixes (#279, #280, #281); GDP prefill vector (#285). |
| [0.6.1](0.6.1.md) | 2027-01-01 | Console patch: the glass-box water column survives a torn telemetry read or a skipped frame, and empty states name why no page is shown. |
| [0.6.0](0.6.0.md) | 2026-12-31 | Mistral 5 Nano joins `main` with its own adapter; a glass-box console telemetry page and Halocline column; exact speculative sampling and drawn drafts on the sparse path; prefill workspace sharing; the mixed mid-chain triple; A3B MoE tail at n_ff 512 including UD-IQ4_XS; the server batch (#260-#274). |
| [0.5.5](0.5.5.md) | 2026-12-29 | Repeated greedy requests give the same answer by default on the 27B; small tool schemas can no longer hold the engine; retries on the 27B reuse more of the conversation; less VRAM beside the experts on the sparse models. |
| [0.5.4](0.5.4.md) | 2026-12-22 | The API key is required from the network, by the engine and the console; reports mask keys; `/v1/score`; `--draft-costs fixed` for repeatable greedy output; tool tags in replayed turns stay text. |
| [0.5.3](0.5.3.md) | 2026-12-20 | Q5_0 expert dot offset fix, finite KV scales at no prefill cost, Day-0 Qwen4 readiness including 16 x 256 indexer kernels, a pack with no PLE and Basalt's 24k MTP draft vocabulary, decode work from Bacongineer, and server and tool fixes. |
| [0.5.2](0.5.2.md) | 2026-12-17 | API key on first start with a grace release, FP16 KV in Qwen4-35B-A3B batch slots, shared CPU Q8_0 expert weights, calibrated long-context gates and per-window KLD statistics, prompt-cache fixes and server fixes. |
| [0.5.1](0.5.1.md) | 2026-12-11 | UD-Q8_K_XL as the A3B default, Chat Completions token counts, media and overflow counts, the thinking close reported and placed at a line end, `--vision-weights on-demand`, the PCIe probe on a woken link; the A3B floor measured. |
| [0.5.0](0.5.0.md) | 2026-12-05 | Halocline's first release: `halocline` as an installed program, Qwen4-35B-A3B on UD-Q6_K_XL, the thinking-loop line guard, the last sm_90+ code and the in-engine router removed, WSL2 for Windows. |
| [0.4.1](0.4.1.md) | 2026-11-16 | Qwen3.8-27B on two cards (prompt line, layer split), YaRN past 262,144 and K/V streaming; Flash-Next's RAM plan leaves room again on 64 GB boxes; `--parallel` prompts tokenized in the engine; DeepSeek tiers on up to four cards. |
| [0.4.0](0.4.0.md) | 2026-11-14 | Qwen3.8-27B, the first dense model: QUASAR's NVFP4 checkpoint with an FP8 head, the DFlash 2 drafter in windows of up to 16 with exact speculative sampling, batched slots; one checkpoint transfer for every model. |
| [0.3.3](0.3.3.md) | 2026-11-12 | Answer now, logprobs, documents and video in messages, session-affinity slots, faster Flash-Next long prompts on one card, a DeepSeek NVFP4 pack, a container image, `--no-answer-room` becomes `--answer-room 0`. |
| [0.3.2](0.3.2.md) | 2026-11-08 | Faster DeepSeek decode on two cards, release archives for Linux and Windows x64, an install that finds its files beside `bin/`. |
| [0.3.1](0.3.1.md) | 2026-11-08 | DeepSeek FP8/FP4 attention caches, drafting in every slot, a shared peer-card prompt path, faster decode kernels, new packs, one RAM reserve for every model (`--ram-reserve-mib`). |
| [0.3.0](0.3.0.md) | 2026-11-05 | Two models on one engine: DeepSeek-Flash joins Qwen3.8-Flash-Next, a router swaps between them, and the config format changes. |
| [0.2.1](0.2.1.md) | 2026-11-03 | Image sources follow where a request comes from, quality measured against a BF16 reference, an NVFP4 pack with Q8_0 dense projections. |
| [0.2.0](0.2.0.md) | 2026-11-01 | `.basalt` format version 2, about 13% faster cold decode, opt-in lossy routing flags, a thinking-loop safeguard. |
| [0.1.0](0.1.0.md) | 2026-10-29 | First tagged release: the engine as it stands, and the changes since 2026-10-15. |
