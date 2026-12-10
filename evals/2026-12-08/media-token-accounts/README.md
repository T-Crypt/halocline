# What a media token count holds room for

Qwen3.8-Flash-Next UD-IQ3_XXS (`QFN-UD-IQ3_XXS-draft64.halo`) with its Qwen3-VL projector, RTX 4090 at 450 W, 62 GiB
host, Linux 7.3.8. The server ran from this branch's own tree on 127.0.0.1:9931 with the model entry set to
`"vision": "dynamic"`, and the engine and sidecar that answered are the digests in `run-record.txt`. `steps.sh` produced
every `.txt` here; it starts nothing, installs nothing and reconfigures nothing, so a rerun is safe against a serving
engine.

Which encoder answers is the model entry's, not a path: `dynamic` encodes inside the engine and any other mode runs the
sidecar, and both state the same two ceilings on their start line from one place
(`include/halo/vision/video.hpp:media_words`), which is what a counted prompt prices from. The sidecar's path is
derived beside the engine binary (`serve/engine/modelfile.py:vision_config`), so a tree holding `bin/halocline` and
`bin/halocline-vision` together needs no path setting. Which mode to use is host configuration and is not in the repo:
this host's `halo_config.json` sets `"vision": "dynamic"` on the model entry, and `serve --config <file>` carries it or
`--vision dynamic` names it.

Two things had to be true at once: a count that reads no source and encodes nothing still cannot fall short of the
prompt its completion will hold, and the ceilings behind that price belong to the encoder, not to the server. The
figures below are the two halves: the count's price, and what the encoder really charged for the same picture.

## Which build answered

The probes answered from a build of this branch, not from this host's served engine. `cmake -G "Unix Makefiles"`
configured `/var/tmp/halo-review` with `CMAKE_BUILD_TYPE=Release`, `CMAKE_CUDA_ARCHITECTURES=89`,
`CMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc` and `HALO_MODELS='qwen4exp;qwen35'` at `4882652`, and
`bin/halocline` `54560bbeee3de4127c679497...` and `bin/halocline-vision` `86294073ff6f763f42cfee60...` came from that
build. `run-record.txt` carries both digests, the scratch server's own start timestamp, and the ceilings that sidecar
states on its start line. What has moved on the branch since that configure is eval text, docs and tests, with one
exception: every name in `git diff --name-only 4882652..HEAD` sits under this directory, under `docs/` or under
`serve/tests/`, except `serve/engine/vision.py` at `55c1ac7`, which is the readiness split this directory describes
below. No name sits under `src` or `include`, so no engine or sidecar byte moved and those two digests are the bytes
every later record here answers from. Every probe here ran against a server that had reached `READY`, which
`run-record.txt` shows, so that split answers a question these probes never asked and what they measured is the
arithmetic of the bytes above. The rebase left this tree's earlier id `d53ae42` reachable only in the PR's commit
history, so this page cites the branch's own id wherever it means that tree.

Serving it took one window with this host's engine down. `halocline.service` stopped; a server from that tree started
as the transient user unit `halo-scratch-server` under berth's `halocline` lease, with `TMPDIR`, `XDG_CACHE_HOME` and
`CUDA_CACHE_PATH` pointed inside that tree; the probes ran against it; then the unit was started again and proved ready
on `/health` and with a one-token completion before anything else ran. The config was this host's `halo_config.json`
with `vision-weights` dropped, because that key belongs to #56's engine and the server passes an unknown key to the
engine as typed.

`tests-against-main.txt` runs this branch's `serve/tests` against `ada2bcb`'s `serve/` in a detached worktree, and the
cpu legs below are `ctest -L cpu` on the build described here.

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

The cpu legs run on the tree's own in-tree `build/` (configured with `BUILD_TESTING=ON`, 103 tests registered), which is
where `tools/verify.sh` runs the leg too. `ctest -L cpu -j $(nproc) --output-on-failure` with this host's engine serving
fails one test in 23.56 s (`cpu-suite-engine-serving.txt`):

```
17 - file_expert_source_test (Failed)                  cpu
99% tests passed, 1 tests failed out of 103
```

What it prints is one line, `file_expert_source_test: cannot allocate pinned memory`: it asks the driver for pinned
memory while the engine holds the card with `resident-experts`. A standalone probe built with the same `nvcc`
(`/opt/cuda/bin/nvcc`, which is not on `PATH`) shows the call itself, `cudaHostAlloc` returning `out of memory (2)` at
both 1000 B and 1 MiB, and raising the unit's `LimitMEMLOCK` does not change it, so it is the allocation and not the
limit. The same leg with the engine stopped passes in 24.46 s (`cpu-suite-engine-down.txt`):

```
100% tests passed out of 103
```

The engine came back ready on the fifth health poll after that leg (about 25 s), with `NRestarts=0`, and a one-token
completion answered before anything else ran. CI's copy of the leg runs with no GPU visible and passes on `main`, which
is what says this is the host and not the change. CI's run of this branch (`.github/workflows/ci.yml`, leg "build
(sm_89) and CPU suite") reports 102 of 102 rather than 103: `ffmpeg_abi_test` is registered only when `find_path` finds
`libavformat/avformat.h` (`CMakeLists.txt:586-590`), which this host has and the runner does not. Every other registered
name is common to the two, so the legs differ only by that one registration.

Both legs come from an in-tree `build/` for a reason worth knowing before reproducing them. A build directory outside
the tree adds a second failure that has nothing to do with the change: `platform_system_test` asserts that
`install_root()` (`src/platform/file.cpp:221`, which walks two components up from the running executable and returns the
first candidate holding `serve/server.py`) is a prefix of its own path, and a test binary run from a build dir that is
not under the tree has no such root. Configured at `0fea5a6` (that tree's pre-rebase id is `8830353`) with only files in
this directory dirty, `build rc=0`, and `platform_system_test` passes in that layout while it fails outside it.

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

## The readiness answer against a real engine object, `media-readiness.txt`

The 503 above was reached through a route whose injected vision had `engine = None`, which is one of the states an
in-engine encoder is in and the only one that split was reaching. A server built the way `serve/server.py` builds every
one passes `--max-context` to the engine, and `ProcessEngine.__init__` copies that figure into `max_context` before a
model loads, so the split that asked `max_context <= 0` called such a server "up and silent" and answered a media count
with a 500. The case the second review round asked for builds that object for real, with `lazy=True`, so nothing starts
and the two facts under test are the ones the code writes: `max_context` 262144 from the arguments, `ended` still `True`
because no READY has been said. The split asks `ended` now. It is not the figure `Service._prepare_text` and
`Service._fit` ask, and they are right to ask theirs: they settle an answer cap against `max_context`, and the request
they plan is the one that starts the engine. A count starts nothing and cannot wait, so the only thing it can ask is
whether the encoder has stated its figures, which is readiness, not configuration.

```
Ran 4 tests in 0.001s
FAILED (failures=2)                # ca4d85f, the branch's own answer before the fix
Ran 4 tests in 0.001s
OK                                 # the tree this file ships in
```

Two of the four pass on both halves and are there to pin what must not move: an engine up and silent about its ceilings
keeps the 500 naming `media_max_tokens`, and an engine that does not exist yet keeps answering the load-the-model way.
A fifth answer the split can give, `starting` while `restart()` boots a new engine generation, was unreachable while the
arguments carried a context figure; it is one of the two that failed before the fix.

One more route reads the ceilings besides the counters, and reads them before the refusals a video request would
otherwise meet: `_check_videos` asks the encoder for the frame bound at `serve/service.py:940`, ahead of the refusal
that names an encoder reading no video at line 960, so a video request to a server that has not loaded yet moved from the
500 to the 503. `test_video` pins that with the same
lazy engine, and its failure against `ca4d85f` is in the file. The three files that hold these cases, `test_video`,
`test_vision_media_readiness` and `test_image_sources`, run 171 tests OK (2 skipped). The round's gates are
`server-suite.txt`: `Ran 1098 tests in 452.800s, OK (skipped=6)` against `55c1ac7`, the tool, converter, migration,
long-context and depth-KLD legs beside it, what the counts sit against, and what the run does not name.
