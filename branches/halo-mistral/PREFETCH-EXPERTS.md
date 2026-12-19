# Read Mistral experts during startup

Add `--prefetch-experts` to the Mistral command to test sequential reads during weight upload and inference. The option is off by default. Use `--spec 0` to exclude the draft layer from the read.

The reader uses a fixed buffer and does not pin memory. The operating system can evict pages at any time. Reading unused experts can increase disk traffic and displace useful pages. Compare total startup and generation time, not just the first prompt after loading.

The loader rejects this option with expert pinning. Startup fails if the reader cannot open the pack, seek to the section or start its thread. A subsequent read failure stops the reader and logs a warning. The normal mapping still serves inference. Model teardown requests cancellation and waits for the current read before releasing the mapping.

Build with tests and run the host suite: `cmake -S . -B build-89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DHALO_MODELS=mistral5 -DBUILD_TESTING=ON`, then `ctest --test-dir build-89 -R mistral5_expert_prefetch_test`. `BUILD_TESTING` is `OFF` by default (`CMakeLists.txt:16`), so without the flag the test target does not exist. The test checks the chunk walk, cancellation, a failed read and the teardown join on the CPU. It does not establish a speed gain or GPU output identity.
