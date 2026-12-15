## What changed

## Why

## Linked issue

<!-- Fixes #123, or the issue this serves. -->

## Checks

- [ ] `python3 -m unittest discover -s serve/tests -t .`
- [ ] The CPU suite, and the GPU suite if the change touches the engine
- [ ] The KLD gate if the change touches numerics, precision or quantization; name the `evals/` run
- [ ] `python3 site/build.py` and `python3 -m unittest discover -s site/tests` if the site or docs changed
- [ ] The docs and links are updated
- [ ] No secrets, tokens or personal data
- [ ] No AI attribution or generated-by lines in the commits or this pull request

The full gate is in [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/testing.md](docs/testing.md). A number in this pull request names the run that produced it.
