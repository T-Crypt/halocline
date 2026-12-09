"""Ask the live server for an answer cap the context cannot hold, and print what the 400 says.

Cheap on purpose: a tiny prompt and a huge budget overflow the budget, not the prompt, so no big body is sent and
nothing is prefilled. `output_max` is the room a prompt this size leaves, the figure the token counters publish.
"""
import json
import urllib.error
import urllib.request

P = "http://127.0.0.1:9931"
FIELDS = ("n_prompt_tokens", "n_ctx", "output_max")

model = json.load(urllib.request.urlopen(P + "/v1/models", timeout=15))["data"][0]["id"]
CASES = [
    ("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 400000}),
    ("/v1/responses", {"model": model, "input": "hi", "max_output_tokens": 400000}),
    ("/v1/messages", {"model": model, "max_tokens": 400000, "messages": [{"role": "user", "content": "hi"}]}),
]
for path, body in CASES:
    req = urllib.request.Request(P + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            print(f"{path}: {r.status} (no refusal) {r.read()[:120]!r}")
            continue
    except urllib.error.HTTPError as exc:
        code, raw = exc.code, exc.read().decode("utf-8", "replace")
    err = json.loads(raw).get("error", {})
    print(f"{path}: {code} fields={{{', '.join(f'{k}={err.get(k)!r}' for k in FIELDS)}}}")
    print(f"    message: {str(err.get('message'))[:160]}")


def count(parts):
    """Anthropic's count for one text turn, plus the parts given. A count reads and encodes nothing."""
    body = {"model": model, "max_tokens": 8,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}] + parts}]}
    req = urllib.request.Request(P + "/v1/messages/count_tokens", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["input_tokens"]


IMAGES = [{"type": "image", "source": {"type": "url", "url": f"https://images.invalid/{n}.png"}} for n in (1, 2)]
plain, twice = count([]), count(IMAGES)
per_image = (twice - plain) // 2
print(f"the count's price per image: {per_image} tokens (text {plain}, two images {twice}); that is the ceiling the "
      f"encoder states on its start line (its INFO line in run-record.txt), less the one pad the reserve credits, "
      f"plus the three tokens the template renders around the picture")
