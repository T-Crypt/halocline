# Security policy

Halocline is a local inference engine and server for one NVIDIA Ada card. This policy covers the current release, `v0.5.x`, and the `main` branch.

## Report a vulnerability

Do not open a public issue. Use GitHub's private vulnerability reporting:

https://github.com/T-Crypt/halocline/security/advisories/new

Include:

- the version or commit, the OS, the GPU and driver, and the CUDA version;
- the pack, command or HTTP request that shows the problem;
- a working proof of concept and the result you expected;
- the impact, and a suggested fix if you have one.

I aim to acknowledge within 7 days and to fix or explain within 90 days. Halocline has one maintainer and is a best-effort project.

Reports that are only scanner output, with no working proof of concept, may be closed. Do not include real secrets, tokens or personal data in a report.

## Scope

In scope:

- `src/` and `include/`: pack parsing, memory handling, CUDA kernels and the engine's server mode.
- `serve/`: the HTTP API, the Host and Origin checks, the API key, image and document inputs, and the engine process control.
- `tools/`: the convert and pack tools.

Out of scope:

- model quality, hallucinations, prompt injection in model output, and model content;
- denial of service from a local user on a machine you control (case by case);
- the NVIDIA driver, the CUDA toolkit and PyPI packages (report upstream; Dependabot tracks the pins);
- the documentation site: it is static and has no server code. A content bug is an ordinary issue.

## Threat model

- The server binds `127.0.0.1` by default and makes an API key on its first start ([API key](docs/configuration/index.md#api-key)). Since 0.5.4 a request from the network needs that key. A program on the same machine still passes without it through 0.5.x, with a warning; pass `--api-key-file` to require the key there too. With `--host` and `--no-api-key` the server warns that it is open to the network. It has no TLS, so put a TLS proxy in front of it if you expose it. Read [the security section](docs/configuration/index.md) of the configuration docs.
- The Host and Origin checks live in `serve/security.py`. Do not pass `--allowed-host *` or `--cors-origin *` on a shared network without a key.
- A model pack is code-like input. Run packs from sources you trust. The engine is not a sandbox, so a crash or an out-of-bounds read from an untrusted pack is a security report.
- The engine and server run with your user's permissions and can read the files that user can read. Run an untrusted pack in a dedicated account, container or virtual machine.
- Image and document inputs are fetched or parsed with size, format and private-address limits. A bypass of those limits is in scope.

## Security updates

Dependabot alerts, Dependabot security updates, CodeQL, secret scanning and push protection run on this repository. Fixes land on `main` and in the next release. There is no backport branch for an older release.
