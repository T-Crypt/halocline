# Support

Halocline serves one model family on one Ada card. Use the issue forms for a reproducible problem and the private advisory for a security report.

## Before you open an issue

- Read the page for your model under [`docs/models/`](docs/models/) and [`docs/running.md`](docs/running.md).
- Search the open and closed issues.
- Try the same command on the latest `main`.

## What to include

- The command, the model pack and the full output.
- The GPU, the driver, CUDA and the commit.
- `nvidia-smi`, and the GPU power limit under load.
- The console report. Open the console, choose Support, Report a problem, and download the bundle. It carries the versions, the engine log tail, crash exit codes and recent events. Review it before you post it.

## Security

Do not open a public issue. Use the private advisory link in the issue menu or [`SECURITY.md`](SECURITY.md).

## Triage

The issue form asks for an area. The triage workflow applies `area/engine`, `area/serve`, `area/console`, `area/site` or `area/tools` from that answer. A pull request gets its area labels from the changed paths.

An issue that waits for more information carries `needs-info`. It goes stale after 21 days and closes 14 days later. Comment with the detail and a maintainer reopens it.
