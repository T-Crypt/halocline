# unpack-active with MTP active

All three parity programs passed. All greedy replies matched. The profile remains open.
The prefill test reports nonfinite cases separately. The finite error bound does not cover those cases.

Release sm_89, RTX 4090, driver 620.85.02, 450 W. Mistral-5-Nano-MXFP4-mtp.halo, BF16 KV.
Each engine had 124 expert slots per layer. `halocline.service` stayed inactive during these Berth checks.
Last service activation: 2026-12-18 20:59:43 EST. NRestarts=0. These are correctness runs, not ABBA timings.

Set `PACK` to the model path. Build from the checkout root. Use an isolated GPU for the checks.
Repeat the configuration and engine command on the control revision below. Build only `bin/halocline` there.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
ninja -C build bin/halocline mistral5_mxfp4_decoder_test mistral5_prefill_parity_test narrow_bf16_parity
build/mistral5_mxfp4_decoder_test
build/mistral5_prefill_parity_test
build/narrow_bf16_parity
build/bin/halocline --model "$PACK" --serve --max-context 8192 --expert-cache 500 --spec 4
```

Use the comma-separated IDs in `data/bench`. A is `struct.ids`. B omits the first three IDs of `conv.ids`.
C omits the first four IDs of `prose.ids`. Send `GEN LIMIT temperature=0 seed=43 IDS` after `READY`.
Wait for each `DONE` before the next request. Send `QUIT` after the last reply.
Use A64, B48, C32 in each build. The control and candidate ran in separate allocations.
The digit suffix sets LIMIT. Compare all `T` lines including newlines. The `T` hashes below cover only those lines. All hashes use SHA256.
The two draft counts after `length` are accepted and offered. The next field counts reused tokens.

Use `draft` for `CASE`. Run the commands below from the checkout root. Use a fresh engine for each case.
Send the printed lines one at a time as described above. Do not pipe all requests at once.
Save the complete stdout and stderr streams as `OUT` and `ERR`. The second command checks these files.

```sh
python3 branches/halo-mistral/evals/2026-12-19/unpack-active/steps.py CASE
python3 branches/halo-mistral/evals/2026-12-19/unpack-active/steps.py CASE OUT ERR
```

```text
candidate 48706cd81003ccf5c951c81631a6c9a7e76bcabe
bin/halocline bf7c40fa21749a2d2ebaf420b7bcaef763807f2355a9cfcf586e122ecf32dfef
mistral5_mxfp4_decoder_test 8d12e53699593ad133674f49d0eaf6d73e78f89ffa1fcc4b719ab56b2dcb770e
mistral5_prefill_parity_test 559fd351ec28730747bea55f0df9a16dfc893b2c9d1725ca6ec46f394954c79a
narrow_bf16_parity 9e037513add1d965e16749b04f8a340fdad9eababc8897a67e366fcf95b7cec3
load averages before launch: 0.65 2.57 3.94
DONE 64 98 1685.8 1260.2 length 32 46 0 20135 22590 0 0 0.0 98 0
T 2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393
DONE 48 35 438.0 660.2 length 32 33 0 14301 15010 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
DONE 32 15 305.6 509.7 length 21 24 0 10034 10670 0 0 0.0 15 0
T 609a6f01c5fb1b21122b7a50052cd301928935b08094ce24a6f6b72c44c139b9
control 20d1888afd9c0c69c34e468a9e3f4bffd538ec54
bin/halocline 0380b89580aec6f8f591310949099532421184f8e7ffe86172fc992056243ab7
load averages before launch: 4.94 3.82 4.26
DONE 64 98 1925.7 1656.1 length 38 63 0 23559 26230 0 0 0.0 98 0
T 2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393
DONE 48 35 587.4 669.2 length 33 33 0 14061 14720 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
DONE 32 15 249.3 499.8 length 21 24 0 10067 10670 0 0 0.0 15 0
T 609a6f01c5fb1b21122b7a50052cd301928935b08094ce24a6f6b72c44c139b9
mistral5_mxfp4_decoder_test
OK: 0 failures
mistral5_prefill_parity_test
     gate3 random w2 vs double: checked 1536, inf/nan 768, max abs 0.009068, max rel(terms) 4.07e-08
all prefill parity tests passed
narrow_bf16_parity
OK (the 8.9 routes against the host's values): 0 failures
```
