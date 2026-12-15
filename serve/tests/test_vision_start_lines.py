"""The sidecar's start lines, read by the real reader: they are the server's only source of the media ceilings, and
an encoder that states them is not guessed at. `test_image_sources` and `test_video` inject the ceilings into a fake
encoder; these cases run the lines through `Vision` itself, which is where the format is decided."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.errors import EngineError  # noqa: E402
from serve.engine.vision import Vision  # noqa: E402

# what a sidecar says before it serves: whether it reads video, the ceilings one encode can charge (media_words, in
# video.hpp), then READY. Numbers arrive as ints, the way a counted prompt prices them. It ends on `QUIT`, as the real
# sidecar does, so a test that closes it does not wait out the kill timeout.
SAYS_EVERYTHING = r'''
import sys
sys.stdout.reconfigure(line_buffering=True)
print("VIDEO on FFmpeg 8 (fake)")
print("INFO media_max_tokens=8192 media_max_frames=64")
print("READY 1536")
for line in sys.stdin:
    if line.strip() == "QUIT":
        break
'''

SAYS_NO_CEILINGS = SAYS_EVERYTHING.replace('print("INFO media_max_tokens=8192 media_max_frames=64")\n', "")

# a line the reader does not know is a start failure, not something to walk past: READY is the only thing that ends it
SAYS_SOMETHING_ODD = r'''
import sys
sys.stdout.reconfigure(line_buffering=True)
print("still warming up")
'''


class StartLines(unittest.TestCase):
    def sidecar(self, script: str) -> Vision:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        exe = Path(d.name) / "halocline-vision"
        exe.write_text("#!" + sys.executable + "\n" + script)
        exe.chmod(0o700)
        vision = Vision({"vision_bin": str(exe), "model": "t"})
        self.addCleanup(vision.unload)
        return vision

    def test_the_ceilings_come_from_the_info_line(self):
        vision = self.sidecar(SAYS_EVERYTHING)
        self.assertEqual(vision.stated(), {"media_max_tokens": 8192, "media_max_frames": 64})
        self.assertEqual(vision.media_caps(), (8192, 64))
        self.assertEqual(vision.video, "on FFmpeg 8 (fake)")       # whether it reads video, still its own line

    def test_an_encoder_that_states_no_ceilings_is_not_guessed_at(self):
        vision = self.sidecar(SAYS_NO_CEILINGS)
        self.assertEqual(vision.stated(), {})
        self.assertEqual(vision.video, "on FFmpeg 8 (fake)")       # it did start; it just says nothing about media
        with self.assertRaisesRegex(EngineError, "media_max_tokens"):
            vision.media_caps()

    def test_a_line_the_reader_does_not_know_is_a_failed_start(self):
        with self.assertRaisesRegex(RuntimeError, "the vision encoder did not start"):
            self.sidecar(SAYS_SOMETHING_ODD)


if __name__ == "__main__":
    unittest.main()
