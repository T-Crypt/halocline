# Native output checks

The [hosted check](https://github.com/T-Crypt/halocline/runs/162981335435) flagged four output sites and one checkpoint copy.
All five lines already existed on `b9c031e0`.

Run `bash evals/2026-12-30/serve-outputs/steps.sh NEW_DIR` from the repository root after a test build in `build/`.
The tests run on Linux without a model.

- [Before](before.txt): the platform test with the new assertions failed on `fbf8c608` for `wb`, `a` and `ab` with umask zero.
- [After](host.txt): new files used mode 0600. Append preserved the initial bytes. Truncation removed the previous contents.
- [Stream failure](open_failure.cpp): an injected `fdopen` failure left the existing data intact and closed the descriptor.
- [Residual output](rows.py): the old CLI created an empty file. The host fixture exercises the CLI emission loop with a synchronous host copy instead of CUDA.
  Five emitted tokens through EOS produced 120 bytes. The four-token limit produced 96 bytes.
  Both checks compare all six floats per row. A missing directory and `/dev/full` produced failures.

The dense checkpoint header holds four 64-bit fields, not four bytes.
The old code advanced a byte pointer by the array size. The new code checks the size and copies the same bytes explicitly.
The scheduler measurements precede these changes. No GPU result here refers to the revised output code.
