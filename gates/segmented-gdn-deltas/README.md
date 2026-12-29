# Segmented GDN device code

The [record submission](https://github.com/T-Crypt/halocline/pull/192#issuecomment-7876383312) identifies the inputs:

- `sass-old*`: main `f0800af1cf630fe00b64333ba645db7a56ff484a`.
- `sass-new*`: branch `25745a164d3ce4edd832767459dfbee76338579e` (merged main).
- Earlier record: `e4ae677ce65db9bb3d950c78aca5a8d5895f9453`; refreshed against main `f0800af` after the merge.

`sass-object-compare.txt` identifies only `verify_kernels.cu.o` as different.
`sass-compare.txt` lists the replaced signatures for `gdn_step_norm_seg_kernel` and `gdn_commit_layers_seg_kernel`.
`mid_chain_ada.cu` includes `gdn_unfused.cuh`. Its object matches in `sass-old.txt` and `sass-new.txt`.
Compare lines 189 to 194 in `sass-old.funcs.txt` and `sass-new.funcs.txt` for its function hashes.
These records cover device instructions, not host dispatch or execution on the card.
