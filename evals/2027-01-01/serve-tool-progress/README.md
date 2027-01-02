# Show buffered and streaming tool progress in /slots

At `107ff0c6`, `serve/service.py:1265` used tool events to report the writing phase.
A buffered call emits no argument events before completion. Its parser already counted the characters in `serve/models/mistral5.py:700`.

The tests read `GET /slots` over HTTP while the service processes scripted tokens.
They check a buffered Unicode argument, an idle neighbor, consecutive streaming calls and cleanup after disconnect.
The name and character count are visible to authorized readers. This endpoint does not include the argument text.

Run `bash evals/2027-01-01/serve-tool-progress/steps.sh` from the repository root with the test dependencies installed.
The script runs the same tests on the base and the candidate. It omits server stdout and shortens traceback paths.
See [the assertions](tests-against-main.txt) and [the host checks](run-record.txt).
