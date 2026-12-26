# history-active with MTP active

The row parity test passed. All greedy replies matched. This does not establish bitwise projection parity.
The [ABBA check](../../2026-12-20/history-draft/) had a cold opening control. The frozen Mistral BF16 quality gate remains open.

Release sm_89, RTX 4090, driver 620.85.02, 450 W. Mistral-5-Nano-MXFP4-mtp.halo, BF16 KV.
Each engine had 124 expert slots per layer. `halocline.service` stayed inactive during these Berth checks.
Last service activation: 2026-12-18 20:59:43 EST. NRestarts=0. These are correctness runs, not ABBA timings.

Set `PACK` to the model path. Build from the checkout root. Use an isolated GPU for the checks.
Repeat the configuration and engine command on the control revision below. Build only `bin/halocline` there.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON
ninja -C build bin/halocline mistral5_mtp_history_rows_parity_test
build/mistral5_mtp_history_rows_parity_test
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
python3 branches/halo-mistral/evals/2026-12-19/history-active/steps.py CASE
python3 branches/halo-mistral/evals/2026-12-19/history-active/steps.py CASE OUT ERR
```

```text
candidate e6c7d51ef243c5cfd302ea774c11e89e1c9d44c7
bin/halocline 737dd48404570618d306c51e139313dccddf2fe6db1b70d130351e1e8654b3b3
mistral5_mtp_history_rows_parity_test 9a97803620f8d5290f1ea3f8e84079d7e62db6e2313efaad516e3ff8974af86d
load averages before launch: 0.44 3.00 4.17
DONE 64 98 1663.8 1250.1 length 33 44 0 19293 21710 0 0 0.0 98 0
T 2645056dfd547e8791c3cb6772edb60b158c1f4cb2a202d3ef7af0ec206bc393
DONE 48 35 448.5 634.9 length 29 30 0 13767 14450 0 0 0.0 35 0
T 5deda48bc98c4a8ecf235a67be4c3b78ac956a659e2fa90c1d078aeba5ce2d3e
DONE 32 15 208.1 468.1 length 20 22 0 9501 10100 0 0 0.0 15 0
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
mistral5_mtp_history_rows_parity_test
mtp_history_rows_parity_test: ok
```
