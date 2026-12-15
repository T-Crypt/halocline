# Model identity before GPU selection

Build `halocline` in Release mode for sm_89 at `4de8705fd41afe78f46cfb2faa240445eb1656ea`, then with the
`startup.cpp` change alone. Run the command below from the repository root after each build. Set `pack` to
`Qwen4-35B-A3B-UD-Q8_K_XL-vision.halo` on disk. Both runs exit 2 at device selection. The plan must still
name the model from the pack. The check covers metadata. It runs no inference and allocates no GPU memory.

```sh
CUDA_VISIBLE_DEVICES=-1 build/bin/halocline --serve --model "$pack" --gpu-plan
```

Executable SHA-256 and stdout, upstream then candidate (GCC 16.2.1, CUDA 13.5.79):

```text
24767448dba2cc305dc40010af227bb016761f35f6ca3ebb0a06b26cf4da2f96
{"arch":"qwen4exp","model":"Qwen3.8-Flash-Next","quality_flags":"--spec 5 --adapt-swaps 0 --resident-experts","quality_window":"0","lossy":"","spec":8,"max_context":8192,"devices":"","cards":[],"notes":[],"warning":"","error":"gpu: no GPU is visible"}
ff3b6a431306bfda687b6424d0e24448970aead3795021de63450e2be2fe223e
{"arch":"qwen4exp","model":"Qwen4-35B-A3B","quality_flags":"--spec 5 --adapt-swaps 0 --resident-experts","quality_window":"0","lossy":"","spec":8,"max_context":8192,"devices":"","cards":[],"notes":[],"warning":"","error":"gpu: no GPU is visible"}
```
