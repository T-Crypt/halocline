# Reduce repeated work in prompt and stream accounting

At `107ff0c6`, `serve/engine/process.py:1378` split each batch line twice.
`serve/prompt.py:104` encoded both prefixes for every span. `serve/service.py:1265` sampled windows only on parser updates.
A final window containing only a stop token could escape that accounting.

The tests count operations on scripted requests. They do not measure latency or throughput.
The prompt fixture counts sliced characters, not UTF-8 bytes. It checks byte offsets separately against encoded prefixes.
The batch fixture checks the mean over windows after admission, including the last stop token.
Live draft length can lag. Request history reads the final counts. The HTTP test checks the exact status tail.

Run `bash evals/2027-01-01/serve-stream-overhead/steps.sh` from the repository root with the test dependencies installed.
The script runs the same tests on the base and the candidate. It omits server stdout and shortens traceback paths.
See [the assertions](tests-against-main.txt) and [the host checks](run-record.txt).
