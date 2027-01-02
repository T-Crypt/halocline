# Expert RAM reuse

A home holds a RAM copy of an expert displaced from the GPU.
On `107ff0c6954ec1885970a2fda50bfec1cc302f5d`, `home_release` adds free places to the spare list.
`homes_take` still allocates fresh storage for every request (`src/core/expert_source.cpp:1226-1305,1320-1329`).
Compaction copies even the full regions (`1355-1382`).

[Allocator replay](replay.txt) uses the built `FileExpertSource`, synthetic blobs of eight sizes and a pageable complement.
Only the CUDA synchronization call is a stub. There is no device work in this replay.
Each layer retains one survivor. Subsequent requests change expert IDs and alternate order. One request omits a layer.
The fixture compares every survivor and new home with its file bytes.

After 64 cycles, both base runs grew from 156,288 to 5,071,104 allocated home bytes.
Both patched runs stayed at 156,288 bytes. These counts exclude the base complement and the adaptive swap reserve.
They measure allocation in the fixture, not process memory or generation speed.

[Demand checks](demand.txt) compile the actual Mistral shrink method against a host fixture.
The fixture checks both size directions before any unmap. It also checks existing copies and sufficient spare capacity.
The device test `file_expert_homes_test` covers mixed reservations, abort, reserve refusal and compaction with a full region.

## Reproduce

Build both the base and the candidate with Ninja. Set `BASE` to the absolute path of the base checkout.
Run from the candidate root. The two base commands must fail with the diagnostics in the linked files.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_TESTING=ON -DWERROR=OFF
cmake --build build
E="$PWD/evals/2027-01-01/expert-ram-reuse"
(cd "$BASE" && python3 "$E/replay.py")
(cd "$BASE" && python3 "$E/demand.py")
python3 "$E/replay.py"
python3 "$E/demand.py"
ctest --test-dir build -R '^file_expert_homes_test$' --no-tests=error --output-on-failure
```

Use a free Ada GPU for CTest. See [build and device results](run-record.txt) for the other checks and skips.
