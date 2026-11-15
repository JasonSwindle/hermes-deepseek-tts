#!/usr/bin/env python3
"""Property-based tests (Hypothesis) - the dev-only tier.

Run (from the repo root):

    .venv-dev/bin/python -m unittest discover -s tests -v

Skipped automatically when hypothesis is absent, so the stdlib tier still runs
under the Hermes venv with zero dependencies (see requirements-dev.txt). CI sets
REQUIRE_HYPOTHESIS=1 so a broken import fails instead of quietly reducing the
suite to the skip placeholder.

Why these exist: the clamp is the one piece of arithmetic whose failure is a
billed vendor 400 (or, worse, an undercount that lets a 10,001-character text
be sent and rejected after the user already waited). Examples prove the cases
somebody thought of; these invariants cover the Unicode space the vendor
actually bills differently - CJK at 2 characters, everything else at 1 - and the
JSON escaping that decides whether a body fits 64 KiB.
"""
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    HAVE_HYPOTHESIS = True
except ImportError:  # pragma: no cover - dev extra not installed
    HAVE_HYPOTHESIS = False

if os.environ.get("REQUIRE_HYPOTHESIS") and not HAVE_HYPOTHESIS:
    raise RuntimeError(
        "REQUIRE_HYPOTHESIS is set but hypothesis is not importable; "
        "install requirements-dev.txt in the dev venv"
    )

# Repo default: the plugin sits at the repo root, one level up from this tests/ dir.
PLUGIN = Path(os.environ.get("DEEPSEEK_PLUGIN_PATH")
              or Path(__file__).resolve().parent.parent / "__init__.py")
DUMMY_KEY = "property-test-key"


def install_stub() -> None:
    if "agent.tts_provider" in sys.modules:
        return
    pkg = types.ModuleType("agent")
    pkg.__path__ = []  # type: ignore[attr-defined]
    tts = types.ModuleType("agent.tts_provider")

    class TTSProvider:
        streams_pcm = False
        stream_sample_rate = None

        def list_voices(self):
            return []

        def default_voice(self):
            voices = self.list_voices()
            return voices[0].get("id") if voices else None

        def is_available(self) -> bool:
            return True

    web = types.ModuleType("agent.web_search_provider")

    def get_provider_env(key: str, default: str = "") -> str:
        return os.environ.get(key, default)

    tts.TTSProvider = TTSProvider
    web.get_provider_env = get_provider_env
    sys.modules["agent"] = pkg
    sys.modules["agent.tts_provider"] = tts
    sys.modules["agent.web_search_provider"] = web


def load():
    os.environ["DEEPSEEK_API_KEY"] = DUMMY_KEY
    os.environ.pop("DEEPSEEK_BASE_URL", None)
    install_stub()
    spec = importlib.util.spec_from_file_location("dstts_properties", PLUGIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = load()

if HAVE_HYPOTHESIS:
    # A spread that exercises every branch of the clamp: ASCII, CJK at 3 UTF-8
    # bytes and 2 billed characters, 4-byte emoji at 1 billed character, and the
    # two characters whose JSON escaping doubles the body (quote and backslash).
    ALPHABET = st.characters(
        whitelist_categories=("Ll", "Lu", "Nd", "Zs", "Po", "Lo", "So"),
        blacklist_characters='"\u0000',
    )
    FAST = settings(max_examples=200, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])

    class TestClampProperties(unittest.TestCase):
        """The clamp must keep both vendor caps for every input, without inventing text."""

        @FAST
        @given(st.text(alphabet=ALPHABET, max_size=15000))
        def test_clamp_never_exceeds_either_cap(self, text):
            if not text.strip():
                return
            prepared = MOD._prepare_text(text)
            body = MOD._encode(MOD._payload(prepared, "stella", MOD._VENDOR_FORMAT, True))
            self.assertLessEqual(MOD._billed_chars(prepared), MOD._MAX_BILLED_CHARS)
            self.assertLessEqual(len(body), MOD._MAX_BODY_BYTES)
            self.assertGreater(len(body), 0)

        @FAST
        @given(st.text(alphabet=ALPHABET, max_size=15000))
        def test_clamped_text_is_a_prefix_of_the_input(self, text):
            if not text.strip():
                return
            prepared = MOD._prepare_text(text)
            self.assertTrue(text.strip().startswith(prepared))

        @FAST
        @given(st.text(alphabet=ALPHABET, max_size=2000))
        def test_text_within_the_caps_is_never_rewritten(self, text):
            if not text.strip():
                return
            self.assertEqual(MOD._clamp_text(text), text)

        @FAST
        @given(st.text(alphabet=st.sampled_from(['"', "\\", "a"]), max_size=30000))
        def test_escaped_text_fits_the_sixty_four_kib_body(self, text):
            if not text.strip():
                return
            prepared = MOD._prepare_text(text)
            body = MOD._encode(MOD._payload(prepared, "stella", MOD._VENDOR_FORMAT, True))
            self.assertLessEqual(len(body), MOD._MAX_BODY_BYTES)

        @FAST
        @given(st.integers(min_value=0xD800, max_value=0xDFFF))
        def test_a_lone_surrogate_is_always_replaced(self, code):
            prepared = MOD._prepare_text("a" + chr(code) + "b")
            self.assertFalse(any(0xD800 <= ord(ch) <= 0xDFFF for ch in prepared))
            self.assertIn("\ufffd", prepared)

        @FAST
        @given(st.text(alphabet=st.sampled_from(["a", "中", "😀", " "]), max_size=12000))
        def test_billed_count_is_the_sum_of_the_per_character_costs(self, text):
            self.assertEqual(MOD._billed_chars(text), sum(MOD._char_cost(ch) for ch in text))

        @FAST
        @given(st.text(alphabet=ALPHABET, max_size=5000))
        def test_request_body_round_trips_the_prepared_text(self, text):
            if not text.strip():
                return
            prepared = MOD._prepare_text(text)
            body = MOD._encode(MOD._payload(prepared, "stella", MOD._VENDOR_FORMAT, True))
            self.assertEqual(json.loads(body.decode("utf-8"))["text"], prepared)

        @FAST
        @given(st.one_of(st.none(), st.text(max_size=20), st.integers(), st.floats(allow_nan=False)))
        def test_voice_always_resolves_to_a_supported_id(self, voice):
            self.assertIn(MOD._voice_id(voice), ("stella", "tide"))

        @FAST
        @given(st.text(alphabet="abc./_- 0123", min_size=1, max_size=40))
        def test_output_path_always_ends_in_wav(self, name):
            if name.endswith("/"):
                return
            self.assertTrue(MOD._wav_path(name).lower().endswith(".wav"))

    class TestUnicodeBoundaryProperties(unittest.TestCase):
        """The billed-character table's range edges, checked one code point at a time."""

        DOUBLED = (0x3400, 0x4DBF, 0x4E00, 0x9FFF, 0xF900, 0xFAFF,
                   0x20000, 0x2FA1F, 0x30000, 0x3134F)
        SINGLE = (0x33FF, 0x4DC0, 0xA000, 0xF8FF, 0xFB00, 0x1FFFF, 0x2FA20, 0x2FFFF, 0x31350)

        def test_chinese_edges_cost_two(self):
            for code in self.DOUBLED:
                self.assertEqual(MOD._char_cost(chr(code)), 2, hex(code))

        def test_everything_else_costs_one(self):
            for code in self.SINGLE:
                self.assertEqual(MOD._char_cost(chr(code)), 1, hex(code))

else:  # pragma: no cover - exercised under the Hermes venv, which has no hypothesis
    class TestClampProperties(unittest.TestCase):
        def test_property_tier_is_required_when_asked(self):
            if os.environ.get("REQUIRE_HYPOTHESIS") == "1":
                self.fail("hypothesis is required in this tier; install requirements-dev.txt")
            self.skipTest("hypothesis not installed - dev extra: requirements-dev.txt")


if __name__ == "__main__":
    unittest.main(verbosity=2)
