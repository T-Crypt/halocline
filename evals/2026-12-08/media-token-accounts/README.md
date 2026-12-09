# What a media token count holds room for

Qwen3.8-Flash-Next UD-IQ3_XXS (`QFN-UD-IQ3_XXS-draft64.halo`) with its Qwen3-VL projector, RTX 4090 at 450 W, 62 GiB
host, Linux 7.3.8. The server is the served user unit on 127.0.0.1:9931 with `"vision": "dynamic"`, and the engine and
sidecar it answers with are the digests in `run-record.txt` (`bin/halocline` `1ebe7eaeb6b309f0...`, `bin/halocline-vision`
`1ac0d028a561aff2...`), loaded and answering since 19:19:43 with `NRestarts=0`. `steps.sh` produced every `.txt` here;
it starts nothing, installs nothing and reconfigures nothing, so a rerun is safe against a serving engine.

Two things had to be true at once: a count that reads no source and encodes nothing still cannot fall short of the
prompt its completion will hold, and the ceilings behind that price belong to the encoder, not to the server. The
figures below are the two halves: the count's price, and what the encoder really charged for the same picture.

## Which build answered

The three live probes ran against this host's served unit, so they did not run against this branch's build. The
`serve/` code that answered is this PR's three `serve/` commits, read from a working tree whose head was
`feat/vision-weights-on-demand` at `ac047a5`. That branch also carries the `--vision-weights` work of #56 (`b04599b`,
`64a0f3b`, `e664a14`, `c14697a`), none of which this PR touches, and `ac047a5` is not on this branch. `bin/halocline`
`1ebe7eaeb6b309f0...` and the sidecar it starts, `bin/halocline-vision` `1ac0d028a561aff2...`, are that working tree's
build, so those digests and not a commit are what the three probes were measured against. What they lean on from that
build is the start line's two ceilings and the 400's counts, and both of those this branch prints itself.

The two cpu legs and `tests-against-main.txt` ran on this branch's own tree instead: `ctest -L cpu` against a build
made from it in a scratch clone, and the test comparison against `ada2bcb`'s `serve/` with this branch's `serve/tests`.

## The price a count holds, `count-ceilings.txt`

The URLs in this probe are unreachable on purpose. A count reads nothing, so an image it will never fetch is priced
the same as one it has: `https://images.invalid/1.png`.

| request | `input_tokens` | delta |
| --- | --- | --- |
| text only | 53 | |
| one image | 4,151 | +4,098 |
| two images | 8,249 | +4,098 |
| three images | 12,347 | +4,098 |
| one video | 12,085 | +12,032 |
| two images and two videos | 32,260 | = 4,098 x 2 + 12,032 x 2 |

Linear and additive in what the encoder states: `media_max_tokens=4096` less the one pad `media_reserve` credits back
(4095), plus the three tokens the template renders around the picture (4098); and one video's reserve from
`media_max_frames=768` and the server's own `video-max-tokens`. The sidecar states both
figures on its own start line, in `run-record.txt`, and the server keeps no copy of either - which is the point of the
change: an encoder started with `--max-tokens` 8192 moves the counted price of every picture with it, and the server
has nothing left to fall out of step.

## What the encoder really charges, `ceiling-vs-completion.txt`

Same server, one real picture: 1632x1600, 11,687 bytes of PNG, sent as a `data:` URL (a count never reads it, and a
completion encodes it). Its pixels are a gradient, because `fit_size` scales by geometry: the token count follows the
size, not the content.

| what | tokens |
| --- | --- |
| counted, text only | 53 |
| counted, with the picture | 4,151 |
| the completion's `usage.input_tokens` | 2,605 |

The count is an upper bound and leaves 1,546 tokens of room, which is what a client sizing `max_tokens` from
`output_max` needs. What the change replaces is the first row: the old count priced a picture at the marker its
template leaves in the text and nothing else, so the same request answered 56 (the text's 53 plus the three tokens the
template renders for the picture) and then ran a 2,605-token prompt: the count was 2,549 short of the prompt its own
room figure was meant to size. That row is read off the old code rather
than measured against the pre-change binary, which this host no longer holds: at `ada2bcb`, this PR's base, both routes
counted `len(self.svc.encode_prompt(messages, tools, kw))` with no media term (`_count_chat_tokens` at 877,
`_count_tokens` at 908), and their own docstring said why the price was that low - "media is neither read nor encoded, so an image or a
video counts as the marker its template puts in the prompt, and a count costs no fetch and no encoder run". The change
keeps that cost property and moves the price.

The over-price is bounded by what the encoder states: the count holds `media_max_tokens` less the pad it credits, where
this picture cost 2,550 rows, so the room here is 1,546 tokens. The stated ceiling is what an encode aims at rather
than a bound it cannot pass: `fit_size` clamps a short side up after scaling, so a picture past an extreme aspect ratio
ends with more rows than it was given, and issue #60 tracks that clamp (`fit_video` refuses past 200:1 and `fit_size`
does not yet). Within that, the count is never the number to bill a user by; it is the number to refuse a request by,
and for that direction only an upper bound is safe.

## The 400's counts, `overflow-fields.txt`

A tiny prompt and a 400,000-token cap, so the budget overflows and nothing large is sent or prefilled. All three
frontends now answer with the same three fields, and they are the engine's own numbers, not the server's guess:

```
n_prompt_tokens=53, n_ctx=262144, output_max=262083
```

`output_max` is `262144 - 8 - 53`: the same figure `/v1/chat/completions/count_tokens` publishes under that name, so a
client that counted first reads back the field it already knows. Before this change all three read back absent.

## The cpu leg, with the engine up and down

`ctest -L cpu` against this tree, the engine serving, fails one test of 103 (`cpu-suite-engine-serving.txt`):

```
17 - file_expert_source_test (Failed)                  cpu
99% tests passed, 1 tests failed out of 103
```

It asks the driver for pinned memory (`cudaHostAlloc`) and gets `out of memory (2)` while the engine holds the card
with `resident-experts`. A standalone probe built with the same `nvcc` (`/opt/cuda/bin/nvcc`, which is not on `PATH`)
fails the same way at both 1000 B and 1 MiB, and raising the unit's `LimitMEMLOCK` does not change it, so it is the
allocation and not the limit. The same leg with the engine stopped passes (`cpu-suite-engine-down.txt`):

```
100% tests passed out of 103
```

The engine came back ready on the second health poll after that leg, with `NRestarts=0`. CI's copy of the leg runs with
no GPU visible and passes on `main`, which is what says this is the host and not the change. CI's run of this branch
(`.github/workflows/ci.yml`, leg "build (sm_89) and CPU suite") reports 102 of 102 rather than 103: `ffmpeg_abi_test` is
registered only when `find_path` finds `libavformat/avformat.h` (`CMakeLists.txt:586-590`), which this host has and the
runner does not. Every other registered name is common to the two, so the legs differ only by that one registration.

## The new tests against `main`, `tests-against-main.txt`

Every case this change adds is run twice: against `ada2bcb`'s `serve/` with these test files, then against this
branch's head, whose sha the file names. Twelve of the seventeen do not pass there; the five that do are each named in
the file with what they still pin. The file names the base tree too: a `--detach` worktree at `ada2bcb` with this
branch's `serve/tests` copied over, so the tests are the branch's and the code is the base's. The halves report 17 and
24 tests for one reason: `test_protocol_facts` does not import on the base, so it is one loader error there and eight
cases here.

```
Ran 17 tests in 5.287s
FAILED (failures=9, errors=5)      # ada2bcb's serve/
Ran 24 tests in 5.334s
OK                                 # this branch's head
```

The failures are the symptoms named in the change, not import noise. A 400 answers with `n_prompt_tokens`, `n_ctx` and
`output_max` all `None`, and the engine-counted route has no `n_ctx` key at all. Raising the picture ceiling the encoder
states by 1000 moves a counted image by exactly 1000 here; on `main` the count stays at 251, the marker alone, because
it never reads what the encoder states. A counted video's price follows its stated frame ceiling by one group's cost
per pair of frames; on `main` the same video counts at 251 where at least 8192 was asked. A stated frame bound of 100
refuses a 101-frame request; `main` bounds at the typed 768 and raises nothing. An encoder that states neither ceiling
answers 500 naming `media_max_tokens` here and 200 with a count there, and an engine that has not said READY answers
503 asking for the model to be loaded where `main` answers 200. A sidecar's `INFO` line stops being a start failure: on
`main` the reader walks onto it and calls the encoder broken, which is what the new `test_vision_start_lines` shows by
starting a real `Vision` over a fake sidecar.

The ceilings these cases state are unlike `main`'s typed 4096 tokens and 768 frames on purpose. A test that stated the
defaults would pass against the copy it is meant to catch.
