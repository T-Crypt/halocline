# Protect recently used session slots from requests without a session

At `107ff0c6`, `serve/engine/process.py:1550` allowed an anonymous request to reuse a session slot immediately.
`claim_slot` at line 1554 returned before removing that slot's owner.

The tests advance a controlled clock across the five-second boundary and check both ownership maps.
The admission fixture runs the real process client against a scripted child. It advances the idle age without sleeping.
The grace period protects recent slots at the cost of possible queueing, not a measured optimal delay.
The drain tests check when the grace period starts and reject stale updates from a previous engine.

Run `bash evals/2027-01-01/serve-session-grace/steps.sh` from the repository root with the test dependencies installed.
The script runs the same tests on the base and the candidate. It omits server stdout and shortens traceback paths.
See [the assertions](tests-against-main.txt) and [the host checks](run-record.txt).
