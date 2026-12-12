"""Tests for the server: python -m unittest discover -s serve/tests -t ."""
import os
import tempfile

# a server started by a test makes its API key here, not in the real ~/.config/halo
os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="halo-test-config-")
os.environ.pop("HALOCLINE_API_KEY", None)
