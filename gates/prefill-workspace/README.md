# CUDA instruction comparison

Base: `c5f0b5d3251d4f5c2d8e1525250738fc3aaeaca3`.
Candidate: `c474c1bd2c97e9996747ece63665ca55f5fd2471`.
Candidate tree: `c133022fdcf726ac0ac6db181d2c465c61bd76c1`.

Both Release builds used CUDA 13.5.79, sm_89 and `WERROR=OFF`.
The comparison covers CUDA objects whose Ninja dependencies include a changed source file or header.

Objects: 3 identical, 19 differ, 0 gone, 0 new.
Functions: 343 identical, 912 differ, 0 gone, 0 new.
Only MMQ tile and fixup kernels differ. The change affects 304 tile kernels and 608 fixup kernels.

Run these commands from this directory. Exit status 1 indicates differences.

```sh
python3 ../../tools/halocline/sass_gate.py compare sass-old.txt sass-new.txt
python3 ../../tools/halocline/sass_gate.py compare-funcs sass-old.funcs.txt sass-new.funcs.txt
```
