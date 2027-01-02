# GDP prefill instructions

The merge base is `107ff0c6954ec1885970a2fda50bfec1cc302f5d`. The candidate kernel is in `6a1ada7e256f2148702b3bde4b48764a174121d8`.
See the [run record](../../evals/2027-01-02/gdp-prefill-tail/run-record.txt) for the build inputs and engine digests.
Both builds used CUDA 13.5 for sm_89 in Release mode with `WERROR=OFF`.

The [comparison](compare.txt) covers the only changed CUDA object, `gdp_tc.cu.o`.
The two Stage A specializations changed. Stage B matched. No function appeared or disappeared.
The other 148 CUDA objects matched byte for byte.

Run from the repository root. Set `BASE` and `NEW` to the two build directories and put `cuobjdump` on `PATH`.
Both comparisons return 1 for the intended instruction differences.

```sh
obj=CMakeFiles/model_mistral5.dir/src/models/mistral5/kernels/gdp_tc.cu.o
for mode in hash funcs; do
    python3 tools/halocline/sass_gate.py "$mode" "$BASE" | grep -F "$obj"
    python3 tools/halocline/sass_gate.py "$mode" "$NEW" | grep -F "$obj"
done
dir=gates/gdp-prefill-tail
python3 tools/halocline/sass_gate.py compare "$dir/main.objects" "$dir/gdp.objects"
python3 tools/halocline/sass_gate.py compare-funcs "$dir/main.functions" "$dir/gdp.functions"
```
