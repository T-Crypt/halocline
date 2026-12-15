"""The in-engine encoder's two answers about its ceilings, driven by real `ProcessEngine` objects.

`test_image_sources` reaches the split through a route whose injected vision has `engine = None`, which is one of the
states an in-engine encoder is ever in. These cases build the engine the server builds, so the flag that writes
`max_context` and the READY line that clears `ended` are the real ones: an engine named `--max-context` in its args has
that figure before it has loaded anything, and readiness is what `ended` says, not whether the number is there.
`EngineVision.media_caps_error` is the split, and its classes are what the route turns into a status: not-ready answers
`EngineStarting` (a 503), an encoder that is up and states no ceilings answers `EngineError` (a 500, the server's
fault)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.errors import EngineError, EngineStarting  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import EngineVision  # noqa: E402


class MediaReadiness(unittest.TestCase):
    def engine(self, *args: str) -> ProcessEngine:
        """`lazy=True` records the spawn and returns without starting a process, which is how `serve/server.py`
        builds every engine: the state before the first request loads the model."""
        return ProcessEngine("halocline-under-test", ["--model", "t.gguf", *args], lazy=True)

    def vision(self, engine: ProcessEngine | None = None) -> EngineVision:
        vision = EngineVision({})
        self.addCleanup(vision.close)
        if engine is not None:
            vision.attach(engine)
        return vision

    def raise_for(self, vision: EngineVision) -> Exception:
        """The two answers belong to unrelated trees (`EngineError` is a `ValueError`, `EngineStarting` a
        `RuntimeError`), so the case catches whatever the count raises and asserts which one it was."""
        with self.assertRaises(Exception) as got:
            vision.media_caps()
        return got.exception

    def test_a_lazy_engine_that_names_its_context_has_not_loaded_yet(self):
        """`--max-context` is an engine argument, so `ProcessEngine.__init__` sets `max_context` from it before a
        model is loaded, and a media count against such a server is a request to a server that has not loaded its
        model. Its answer is the load-the-model 503, whatever its arguments name."""
        engine = self.engine("--max-context", "262144")
        self.assertEqual(engine.max_context, 262144, "the flag alone does write the figure the split used to read")
        self.assertTrue(engine.ended, "and `ended` is the state: no READY has been said")
        fault = self.raise_for(self.vision(engine))
        self.assertIsInstance(fault, EngineStarting,
                              f"a media count before the model loads answers {type(fault).__name__}, not not-ready")
        self.assertIn("load the model", str(fault))

    def test_an_engine_restarting_says_starting(self):
        """`restart()` sets `starting` while a new engine generation boots (`prepare()` answers 503 meanwhile), so the
        not-ready answer for that window is the one that names the wait."""
        engine = self.engine("--max-context", "262144")
        engine.starting = True
        fault = self.raise_for(self.vision(engine))
        self.assertIsInstance(fault, EngineStarting,
                              f"a media count during a restart answers {type(fault).__name__}, not not-ready")
        self.assertIn("the engine is starting", str(fault))

    def test_an_engine_up_and_silent_about_ceilings_stays_the_server_s_fault(self):
        """READY is what clears `ended`. An engine that is up and still states neither ceiling cannot price a counted
        prompt, and that stays a 500: the not-ready answer must not swallow it."""
        engine = self.engine("--max-context", "262144")
        engine.ended = False
        fault = self.raise_for(self.vision(engine))
        self.assertIsInstance(fault, EngineError,
                              f"an encoder up and silent answers {type(fault).__name__}, not a server fault")
        self.assertIn("media_max_tokens", str(fault))

    def test_no_engine_yet_answers_the_load_the_model_way(self):
        fault = self.raise_for(self.vision())
        self.assertIsInstance(fault, EngineStarting)
        self.assertIn("load the model", str(fault))


if __name__ == "__main__":
    unittest.main()
