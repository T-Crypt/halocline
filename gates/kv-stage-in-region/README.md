# CUDA instruction comparison

Base: `c5f0b5d3251d4f5c2d8e1525250738fc3aaeaca3`.
Candidate: `25d78e71d9bc380461770bb833c9d3dfc37e8322`.
Candidate tree: `17b26472c7cfdccd43fec5dbb7620fba61154190`.

Both Release builds used CUDA 13.5.79, sm_89 and `WERROR=OFF`.
The comparison covers CUDA objects whose Ninja dependencies include a changed source file or header.

Objects: 1 identical, 0 differ, 0 gone, 0 new.
Functions: 29 identical, 0 differ, 0 gone, 0 new.
All functions in the prefill object match.

Run these commands from this directory. Exit status 1 indicates differences.

```sh
python3 ../../tools/halocline/sass_gate.py compare sass-old.txt sass-new.txt
python3 ../../tools/halocline/sass_gate.py compare-funcs sass-old.funcs.txt sass-new.funcs.txt
```
