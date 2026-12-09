"""What the running server holds room for: the media ceilings it reads from the encoder's start line.

A count reads and encodes nothing, so its price is the most the encoder can charge. Each image adds one picture's
ceiling less the marker pad the text already holds; each video adds its own reserve. The deltas are the measurement;
the encoder states both figures on its own start line, and the server keeps no copy."""
import json
import urllib.request

P, MODEL = "http://127.0.0.1:9931", "qwen3.8-flash-next"


def count(parts):
    body = {"model": MODEL, "max_tokens": 8,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "look"}] + parts}]}
    req = urllib.request.Request(P + "/v1/messages/count_tokens", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.load(r)["input_tokens"]


img = lambda n: {"type": "image", "source": {"type": "url", "url": f"https://images.invalid/{n}.png"}}
vid = {"type": "video", "source": {"type": "url", "url": "https://videos.invalid/a.mp4"}}

plain = count([])
one, two, three = count([img(1)]), count([img(1), img(2)]), count([img(1), img(2), img(3)])
video = count([vid])
print(f"text {plain}; image {one}; two {two}; three {three}")
print(f"per image: {two - one} (first adds {one - plain})  -> the picture ceiling the encoder states, less its marker")
print(f"one video adds {video - plain}")
wide = count([img(1), vid, img(2), vid])
print(f"two images and two videos: {wide - plain} = {two - one} x 2 + {video - plain} x 2 ?")
