# CUDA instruction comparison

Base: `f0800af1cf630fe00b64333ba645db7a56ff484a`.
Candidate: `68eaf7616b2c44ec42dba23064cbda6d4ceec89a`.
Candidate tree: `68eaf7616b2c44ec42dba23064cbda6d4ceec89a`.

Both Release builds used CUDA 13.5.79, sm_89 and `WERROR=OFF`.
The comparison covers CUDA objects whose Ninja dependencies include a changed source file or header.

Objects: 7 identical, 3 differ, 0 gone, 0 new.
Functions: 274 identical, 0 differ, 3 gone, 3 new.
Two PLE window signatures changed. The new scatter kernel replaces the history segment kernel.

Run these commands from this directory. Exit status 1 indicates differences.

```sh
python3 ../../tools/halocline/sass_gate.py compare sass-old.txt sass-new.txt
python3 ../../tools/halocline/sass_gate.py compare-funcs sass-old.funcs.txt sass-new.funcs.txt
```
