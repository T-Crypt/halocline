# Mixed NemoChonk GGUFs on main

The [host record](host.txt) compares this change with `31939a67385f172bc1b05f032a7dd65ba3ecefe3`.
The three new regression cases failed on that base. All 60 Mistral GGUF tests passed here.
The Q5_K embedding test matched the BF16 result from ggml for every value in three rows.
The AVX-512 test also checked MXFP4 up projections against a double-precision dot product.

The [Xylolabs input](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/4cbd4c25ac527ad3690c65b42f9c9e24bc73362f) has MXFP4 up projections with both IQ3_XXS and IQ2_XS down projections.
The converter streamed the sections from this GGUF and the [MTP and Pixtral inputs](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137).
Each payload digest and the decoded metadata matched a pack from the earlier converter in [#235](https://github.com/T-Crypt/halocline/pull/235).
The projector input specified the tanh GELU setting. This comparison did not load the model.

## Reproduction

Run from the checkout root with the test dependencies in `.venv`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel 4
.venv/bin/python -B -m unittest discover -s tools/convert -p test_mistral5_gguf.py -v
build/mistral5_embedding_test
CUDA_VISIBLE_DEVICES=-1 build/mistral5_colmajor_down_test --cpu-only
PYTHONDONTWRITEBYTECODE=1 PYTHON="$PWD/.venv/bin/python" tools/verify.sh build
```

The Release build and all 147 CPU cases passed. Four nested converter fixtures skipped outside the Mistral suite.
The verification script returned 1 only for the platform boundary. The base reported the same three telemetry paths.
The base also fails with `WERROR=ON` on the unused `n_expert` parameter in Qwen prefill sizing.

## Device instructions

The [SASS records](../../../gates/mistral5-mixed-gguf/) cover all CUDA objects in both builds, including shared header users.
Both builds used CUDA 13.5.79 and sm_89. The base object build also treated warnings as errors.
The shared activation quantizer needs the D4 layout for MXFP4. Its device instructions did not change.
Only the existing Mistral `mmvq_batch_kernel` functions changed. New kernels belong to `iq_native.cu` and `mmq_m5_mxfp4.cu`.
The separate compiler timings in the host record exclude linking. All function hashes matched the parallel build.

```sh
d=gates/mistral5-mixed-gguf
python3 tools/halocline/sass_gate.py compare "$d/before.sass.txt" "$d/after.sass.txt"
python3 tools/halocline/sass_gate.py compare-funcs "$d/before.functions.txt" "$d/after.functions.txt"
```

Both commands return 1 for differences. No function disappeared.
The [earlier device results](https://github.com/Bacongineer/halocline/tree/7e491bc7df18c5f1d6f7835fc13b46f50845bfc9/evals/2027-01-01/mistral5-mixed-gguf) apply only to the `halo-mistral` implementation.
The [device checks](../mistral5-mixed-device/) cover this port, including throughput, quality and sanitizer results.
