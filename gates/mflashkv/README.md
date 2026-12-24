# MFlashKV SASS gate

- Base: `622c4beb5759eeb61f489ea635533a021bcc6ece` (`upstream/main`)
- Candidate: `346f537468b97f8753490d9e6551d8dbe9354d64` (`qwen4exp/mflashkv`)
- Build: `build/`, Release, `CMAKE_CUDA_ARCHITECTURES=89`, nvcc 13.5 V13.5.79
- Tool: `tools/halocline/sass_gate.py` with `/opt/cuda/bin/cuobjdump`
- Objects: 103 identical, 4 differ, 0 gone, 2 new
- Functions: 2780 identical, 0 differ, 3 gone, 11 new

The four differing objects are `kv_q4.cu.o`, `kv_q8.cu.o`, `kv_stream.cu.o`, `qsa.cu.o`. The three removed and
three added function entries are `kv_append_q4_kernel`, `kv_append_q8_kernel` and `kv_append_kernel`, whose
signatures gained `bool single_block`. The other new functions are `issue`, `finish<false>`, `finish<true>`,
`prepare_read`, `prepare_range`, `prepare_append`, `copy_pages_kernel` and `pack_blocks_kernel`.
`ninja -C build -n <all .cu.o targets>` reports no work to do.
