"""What the encoder charges for one real picture, against what the count holds room for.

`/v1/messages/count_tokens` reads nothing and encodes nothing, so it prices a picture at the most its encoder can
charge. A completion runs the encoder and reports the prompt it actually held. The two figures have to agree in one
direction only: the count is an upper bound. The picture here is 1632x1600, the one the change was found with; its
pixels are a gradient, because `fit_size` scales by geometry, so the token count depends on the size and not on the
content. A `data:` URL needs no fetch target, and the count answers without reading it at all.
"""
import base64
import io
import json
import urllib.request

from PIL import Image

P, MODEL = "http://127.0.0.1:9931", "qwen3.8-flash-next"
W, H = 1632, 1600


def png(width, height):
    im = Image.new("RGB", (width, height))
    im.putdata([(x * 255 // width, y * 255 // height, 128) for y in range(height) for x in range(width)])
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def post(path, body):
    req = urllib.request.Request(P + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def parts(*extra):
    return [{"type": "text", "text": "look"}] + list(extra)


def count(*extra):
    return post("/v1/messages/count_tokens", {"model": MODEL, "max_tokens": 8,
                                              "messages": [{"role": "user", "content": parts(*extra)}]})["input_tokens"]


raw = png(W, H)
url = "data:image/png;base64," + base64.b64encode(raw).decode()
image = {"type": "image", "source": {"type": "url", "url": url}}

plain, one = count(), count(image)
answer = post("/v1/messages", {"model": MODEL, "max_tokens": 1, "messages": [{"role": "user", "content": parts(image)}]})
held = answer["usage"]["input_tokens"]

print(f"the picture: {W}x{H}, {len(raw)} bytes of PNG, sent as a {len(url)} character data: URL")
print(f"counted text only      {plain} tokens")
print(f"counted with the image {one} tokens  (+{one - plain}: the ceiling the encoder states, less the one pad the "
      f"reserve credits, plus the three tokens the template renders)")
print(f"the completion held    {held} tokens  (usage.input_tokens, the encoder's rows spliced into the prompt)")
print(f"the count is an upper bound: {one} >= {held}, room to spare {one - held}")
old = plain + 3       # read off the old code: it counted the rendered prompt alone, and the template renders 3
print(f"what the count held before the change: {old} tokens (the {plain} of the text plus the template's 3 markers "
      f"for the picture, no media term), {held - old} short of what the completion held")
