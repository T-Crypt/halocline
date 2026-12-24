# MFlashKV

CUDA-local MFlashKV sources from `MiniMax-AI/MFlashKV` commit
`839b4521682330b5d88a4cdbbef593831fce250f`, with these local fixes:

- Support 128-entry NVMe queues.
- Cap a 128-entry queue wave at 96 requests; the Optane M10 stops after 102 completions without a CQ head update.
- Align local queue mmap length checks.
- Fix the DMA-BUF callback for the running kernel.
- Fence all SQ stores at system scope before the submission doorbell.
- Use the CUDA runtime IPC handle API for local HBM, so local-only binaries do not link libcuda.

The CUDA-local initiator headers and sources and the local target module sources
are included. See `LICENSE` for the MIT license.
