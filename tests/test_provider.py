#!/usr/bin/env python3
"""Unit tests for the deepseek-tts plugin - stdlib unittest, no Hermes install.

Run from this directory:

    python -m unittest discover -s tests -v

The plugin imports only httpx plus agent.tts_provider (the ABC) and
agent.web_search_provider.get_provider_env (the config-aware key helper), so
this suite installs minimal stubs for those two modules and exercises the
plugin's own logic: the base-URL guard, UTF-8 sanitising, the billed-character
clamp, request construction, WAV validation, truncation detection, retry counts,
error mapping and the PCM streaming contract. A local mock HTTP server stands in
for the vendor, so the suite is offline, deterministic, unbilled and needs no
API key.

What this tier deliberately does NOT prove: that the plugin matches the *real*
Hermes provider interface, and how text_to_speech dispatches to it. Those need
a Hermes install and live in the integration tier, dstts-integration.py at the
repo root - it installs the plugin into a throwaway HERMES_HOME and drives the
real text_to_speech tool against a loopback mock.
"""
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import threading
import types
import unittest
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Repo default: the plugin sits at the repo root, one level up from this tests/ dir.
PLUGIN = Path(os.environ.get("DEEPSEEK_PLUGIN_PATH")
              or Path(__file__).resolve().parent.parent / "__init__.py")
DEFAULT_BASE = "https://api.deepseek.com"
DUMMY_KEY = "unit-test-key"
_TTS = "/v1/tools/tts"

# The vendor's built-in TTS names (agent/tts_registry.py). A plugin whose name
# collides with one is silently ignored (built-ins always win), so the pin is
# worth a test even though it is a copy.
BUILTIN_TTS_PROVIDERS = frozenset({
    "edge", "elevenlabs", "openai", "minimax", "xai", "mistral", "gemini",
    "neutts", "kittentts", "piper", "deepinfra",
})


def install_stub() -> None:
    """Minimal Hermes modules so the plugin imports anywhere.

    Only the surfaces the plugin actually uses are stubbed: the ABC (with the
    default_voice() helper Hermes provides) and get_provider_env.
    """
    if "agent.tts_provider" in sys.modules:
        return
    pkg = types.ModuleType("agent")
    pkg.__path__ = []  # type: ignore[attr-defined]
    tts = types.ModuleType("agent.tts_provider")

    class TTSProvider:  # noqa: D401 - stub of the Hermes ABC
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


def load_plugin(name: str, base_url=None, api_key: str = DUMMY_KEY):
    """Import the plugin fresh, so module-level env reads happen per test."""
    if base_url is None:
        os.environ.pop("DEEPSEEK_BASE_URL", None)
    else:
        os.environ["DEEPSEEK_BASE_URL"] = base_url
    if api_key is None:
        os.environ.pop("DEEPSEEK_API_KEY", None)
    else:
        os.environ["DEEPSEEK_API_KEY"] = api_key
    install_stub()
    spec = importlib.util.spec_from_file_location(name, PLUGIN)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def wav_bytes(payload: bytes = b"\x00\x00" * 8) -> bytes:
    """A minimal but structurally valid 24 kHz mono 16-bit WAV."""
    header = (
        b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
        + b"data" + struct.pack("<I", len(payload))
    )
    return header + payload


def streaming_wav_bytes(payload: bytes = b"\x00\x00" * 8) -> bytes:
    """The vendor's shape: a streamed, unsized WAV with both sizes at the sentinel."""
    return (
        b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
        + b"data" + struct.pack("<I", 0xFFFFFFFF) + payload
    )


def no_jitter(mod):
    """Pin the retry schedule so a test can assert exact delays."""
    sleeps = []
    mod._uniform = lambda low, high: 0.0
    mod._sleep = lambda seconds: sleeps.append(seconds)
    return sleeps


# -- mock vendor --------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests: list = []
    wav: bytes = wav_bytes()
    pcm: bytes = b"\x01\x02\x03\x04" * 16

    def log_message(self, *args):  # silence the test log
        pass

    def _send_raw(self, status: int, body: bytes, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", (headers or {}).get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            if key != "Content-Type":
                self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)
            self.wfile.flush()

    def _send_chunked(self, status: int, chunks: list, content_type="audio/wav"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        type(self).requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        prefix = self.path.split("/v1/")[0]
        seen = sum(1 for row in type(self).requests if row["path"].split("/v1/")[0] == prefix)

        if prefix == "/once429":
            if seen == 1:
                return self._send_raw(429, b'{"error":{"message":"Rate limit reached"}}')
            return self._send_raw(200, type(self).wav, {"Content-Type": "audio/wav"})
        if prefix == "/once503":
            if seen == 1:
                return self._send_raw(503, b'{"error":{"message":"service busy"}}')
            return self._send_raw(200, type(self).wav, {"Content-Type": "audio/wav"})
        if prefix == "/always429":
            return self._send_raw(429, b'{"error":{"message":"Rate limit reached"}}')
        if prefix == "/pcm":
            return self._send_raw(200, type(self).pcm, {"Content-Type": "audio/pcm"})
        if prefix == "/chunked":
            return self._send_chunked(200, [b"RIFF", type(self).wav[4:20], type(self).wav[20:]])
        if prefix == "/truncated":
            # Declare more than is sent, then close: the vendor's "cut off after
            # the audio started" case.
            declared = len(type(self).wav) + 64
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(declared))
            self.end_headers()
            self.wfile.write(type(self).wav[: len(type(self).wav) // 2])
            self.wfile.flush()
            self.close_connection = True
            return
        if prefix == "/redirect":
            return self._send_raw(302, b"", {"Location": "http://evil.invalid/steal"})
        if prefix == "/html200":
            return self._send_raw(200, b"<html>proxy error</html>", {"Content-Type": "text/html"})
        if prefix == "/empty200":
            return self._send_raw(200, b"", {"Content-Type": "audio/wav"})
        if prefix == "/s400":
            return self._send_raw(400, b'{"error":{"message":"Content Exists Risk"}}')
        if prefix == "/s400plain":
            return self._send_raw(400, b"no readable text", {"Content-Type": "text/plain"})
        if prefix == "/s401":
            return self._send_raw(401, b'{"error":{"message":"invalid api key"}}')
        if prefix == "/s402":
            return self._send_raw(402, b'{"error":{"message":"insufficient balance"}}')
        if prefix == "/s500":
            return self._send_raw(500, b'{"error":{"message":"boom"}}')
        if prefix == "/s504":
            return self._send_raw(504, b'{"error":{"message":"synthesis timed out"}}')
        if prefix.startswith("/s") and prefix[2:].isdigit():
            return self._send_raw(int(prefix[2:]), b'{"error":{"message":"status"}}')
        return self._send_raw(200, type(self).wav, {"Content-Type": "audio/wav"})


class Serve:
    """A loopback vendor on a random port, one per test class invocation."""

    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class VendorCase(unittest.TestCase):
    """Base class: a running mock vendor and a per-test request log."""

    @classmethod
    def setUpClass(cls):
        cls._serve = Serve()
        cls.base = cls._serve.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._serve.__exit__(None, None, None)

    def setUp(self):
        Handler.requests.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def url(self, prefix=""):
        return self.base + prefix

    def out(self, name="speech.mp3"):
        return str(Path(self.tmp.name) / name)

    def module(self, prefix=""):
        return load_plugin(f"dstts_{self.id()}", self.url(prefix))

    def client(self, prefix="", get_setting=None):
        return self.module(prefix).DeepSeekTTS(get_setting)

    def posted(self, index=-1):
        return json.loads(Handler.requests[index]["body"].decode("utf-8"))


# -- manifest -----------------------------------------------------------------
class TestManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = (PLUGIN.parent / "plugin.yaml").read_text(encoding="utf-8")

    def line(self, key):
        for row in self.text.splitlines():
            if row.startswith(f"{key}:"):
                return row
        self.fail(f"plugin.yaml has no {key}:")

    def test_name_and_kind(self):
        self.assertIn("name: deepseek-tts", self.text)
        self.assertIn("kind: backend", self.text)

    def test_version_is_a_release_number(self):
        self.assertRegex(self.line("version"), r"^version: \d+\.\d+\.\d+$")

    def test_requires_hermes_is_a_floor_not_a_ceiling(self):
        # A ceiling would refuse to load the plugin on the next Hermes release
        # for no reason: the provider ABC is append-only, so compatibility must
        # be claimed by a floor and re-verified, never guessed by an upper bound.
        spec = self.line("requires_hermes")
        self.assertIn(">=", spec)
        self.assertNotIn("<", spec.replace(">=", ""))

    def test_declares_the_api_key_as_a_secret(self):
        self.assertIn("DEEPSEEK_API_KEY", self.text)
        self.assertIn("secret: true", self.text)
        self.assertIn("platform.deepseek.com/api_keys", self.text)

    def test_declares_the_filter_markdown_setting(self):
        self.assertIn("filter_markdown:", self.text)
        self.assertIn("type: bool", self.text)
        self.assertIn("default: true", self.text)

    def test_description_states_the_price_and_the_limits(self):
        for fact in ("$0.45", "$0.225", "10,000", "64 KiB", "30 minutes",
                     "not affiliated with DeepSeek"):
            self.assertIn(fact, self.text, fact)

    def test_homepage_points_at_this_repository(self):
        self.assertIn("homepage: https://github.com/JasonSwindle/hermes-deepseek-tts", self.text)


# -- identity -----------------------------------------------------------------
class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.mod = load_plugin("dstts_identity", None)
        self.tts = self.mod.DeepSeekTTS()

    def test_name_is_the_tts_provider_key(self):
        self.assertEqual(self.tts.name, "deepseek")

    def test_name_does_not_shadow_a_builtin(self):
        self.assertNotIn(self.tts.name, BUILTIN_TTS_PROVIDERS)

    def test_display_name_is_branded(self):
        self.assertEqual(self.tts.display_name, "DeepSeek TTS")

    def test_voices_are_stella_and_tide_with_stella_default(self):
        self.assertEqual([voice["id"] for voice in self.tts.list_voices()], ["stella", "tide"])
        self.assertEqual(self.tts.default_voice(), "stella")

    def test_voice_metadata_is_complete_enough_for_the_picker(self):
        for voice in self.tts.list_voices():
            self.assertIn(voice["id"], ("stella", "tide"))
            self.assertTrue(voice["display"])
            self.assertIn(voice["gender"], ("female", "male"))

    def test_streaming_contract(self):
        self.assertTrue(self.tts.streams_pcm)
        self.assertEqual(self.tts.stream_sample_rate, 24000)

    def test_voice_bubble_delivery_is_opted_into(self):
        self.assertTrue(self.tts.voice_compatible)

    def test_setup_schema_names_the_key_and_the_price(self):
        schema = self.tts.get_setup_schema()
        self.assertEqual(schema["name"], "DeepSeek TTS")
        self.assertIn("per-character", schema["badge"])
        self.assertEqual(schema["env_vars"][0]["key"], "DEEPSEEK_API_KEY")
        self.assertIn("platform.deepseek.com", schema["env_vars"][0]["url"])

    def test_list_voices_returns_copies(self):
        first = self.tts.list_voices()
        first[0]["display"] = "MUTATED"
        self.assertEqual(self.tts.list_voices()[0]["display"], "Stella")


# -- availability -------------------------------------------------------------
class TestAvailability(unittest.TestCase):
    def test_false_without_a_key(self):
        tts = load_plugin("dstts_nokey", None, api_key=None).DeepSeekTTS()
        self.assertFalse(tts.is_available())

    def test_true_with_a_key(self):
        tts = load_plugin("dstts_key", None, api_key="k").DeepSeekTTS()
        self.assertTrue(tts.is_available())

    def test_a_scoped_secret_refusal_is_unavailable_not_a_traceback(self):
        mod = load_plugin("dstts_scope", None, api_key="k")

        def raiser(name, default=""):
            raise RuntimeError("no profile scope")

        mod.get_provider_env = raiser
        self.assertFalse(mod.DeepSeekTTS().is_available())

    def test_availability_never_touches_the_network(self):
        mod = load_plugin("dstts_offline", "http://127.0.0.1:1", api_key="k")
        self.assertTrue(mod.DeepSeekTTS().is_available())
        self.assertEqual(Handler.requests, [])


# -- request contract ---------------------------------------------------------
class TestRequestContract(VendorCase):
    def test_posts_to_the_tts_endpoint_with_a_bearer_key(self):
        tts = self.client()
        tts.synthesize("Hello from DeepSeek.", self.out())
        self.assertEqual(Handler.requests[0]["path"], _TTS)
        headers = Handler.requests[0]["headers"]
        self.assertEqual(headers["Authorization"], f"Bearer {DUMMY_KEY}")
        self.assertIn("application/json", headers["Content-Type"])
        self.assertEqual(headers["Accept"], "audio/wav")

    def test_body_carries_text_voice_and_wav_format(self):
        tts = self.client()
        tts.synthesize("Hello.", self.out())
        body = self.posted()
        self.assertEqual(body["text"], "Hello.")
        self.assertEqual(body["voice_id"], "stella")
        self.assertEqual(body["format"], "wav")
        self.assertNotIn("filter_markdown", body)  # no reader -> vendor default (true)

    def test_text_is_surrounding_whitespace_stripped(self):
        tts = self.client()
        tts.synthesize("  Hello.  ", self.out())
        self.assertEqual(self.posted()["text"], "Hello.")

    def test_internal_newlines_are_kept(self):
        tts = self.client()
        tts.synthesize("first line\n\nsecond line", self.out())
        self.assertEqual(self.posted()["text"], "first line\n\nsecond line")

    def test_no_model_or_speed_is_sent(self):
        tts = self.client()
        tts.synthesize("Hello.", self.out(), model="any", speed=1.5)
        body = self.posted()
        self.assertNotIn("model", body)
        self.assertNotIn("speed", body)

    def test_unknown_extra_kwargs_are_ignored(self):
        tts = self.client()
        tts.synthesize("Hello.", self.out(), language="en", seed=7)
        self.assertEqual(self.posted()["text"], "Hello.")

    def test_unpaired_surrogate_becomes_replacement_character(self):
        tts = self.client()
        tts.synthesize("bad \ud800 text", self.out())
        self.assertEqual(self.posted()["text"], "bad \ufffd text")

    def test_body_is_utf8_and_round_trips_cjk(self):
        tts = self.client()
        tts.synthesize("你好，世界", self.out())
        raw = Handler.requests[0]["body"]
        self.assertEqual(json.loads(raw.decode("utf-8"))["text"], "你好，世界")


# -- formats and paths --------------------------------------------------------
class TestFormatsAndPaths(VendorCase):
    def test_mp3_request_lands_as_wav_and_returns_the_wav_path(self):
        tts = self.client()
        path = tts.synthesize("Hello.", self.out("speech.mp3"))
        self.assertTrue(path.endswith(".wav"), path)
        self.assertTrue(Path(path).is_file())
        self.assertEqual(Path(path).read_bytes(), Handler.wav)

    def test_wav_request_keeps_its_path(self):
        tts = self.client()
        path = tts.synthesize("Hello.", self.out("speech.wav"))
        self.assertEqual(path, self.out("speech.wav"))

    def test_a_path_without_an_extension_gets_one(self):
        tts = self.client()
        path = tts.synthesize("Hello.", self.out("speech"))
        self.assertEqual(path, self.out("speech.wav"))

    def test_flac_request_still_asks_the_vendor_for_wav(self):
        tts = self.client()
        path = tts.synthesize("Hello.", self.out("speech.flac"), format="flac")
        self.assertTrue(path.endswith(".wav"))
        self.assertEqual(self.posted()["format"], "wav")

    def test_parent_directory_is_created(self):
        tts = self.client()
        target = str(Path(self.tmp.name) / "nested" / "deeper" / "speech.mp3")
        path = tts.synthesize("Hello.", target)
        self.assertTrue(Path(path).is_file())

    def test_no_partial_file_is_left_behind(self):
        tts = self.client()
        tts.synthesize("Hello.", self.out())
        leftovers = [p.name for p in Path(self.tmp.name).iterdir() if ".part-" in p.name]
        self.assertEqual(leftovers, [])

    def test_success_replaces_an_existing_file(self):
        tts = self.client()
        target = self.out("speech.wav")
        Path(target).write_bytes(b"old")
        tts.synthesize("Hello.", target)
        self.assertEqual(Path(target).read_bytes(), Handler.wav)

    def test_streamed_wav_gets_its_sizes_backfilled(self):
        original = Handler.wav
        payload = b"\x00\x00" * 300
        Handler.wav = streaming_wav_bytes(payload)
        self.addCleanup(setattr, Handler, "wav", original)
        for prefix in ("", "/chunked"):
            with self.subTest(prefix=prefix or "plain"):
                name = f"streamed{prefix.replace('/', '_')}.wav"
                path = self.client(prefix).synthesize("Hello.", self.out(name))
                total = os.path.getsize(path)
                with open(path, "rb") as handle:
                    head = handle.read(64)
                    rest = handle.read()
                self.assertEqual(struct.unpack("<I", head[4:8])[0], total - 8, "RIFF size")
                self.assertEqual(struct.unpack("<I", head[40:44])[0], total - 44,
                                 "data chunk size")
                self.assertEqual(head[44:] + rest, payload, "payload is untouched")
                with wave.open(path, "rb") as wav:
                    self.assertEqual(wav.getnframes(), 300, "declared frame count")

    def test_well_formed_wav_is_not_rewritten(self):
        original = Handler.wav
        body = wav_bytes(b"\x00\x01" * 300)
        Handler.wav = body
        self.addCleanup(setattr, Handler, "wav", original)
        path = self.client().synthesize("Hello.", self.out("well-formed.wav"))
        self.assertEqual(Path(path).read_bytes(), body)


# -- voice selection ----------------------------------------------------------
class TestVoice(VendorCase):
    def test_tide_is_sent_when_configured(self):
        self.client().synthesize("Hello.", self.out(), voice="tide")
        self.assertEqual(self.posted()["voice_id"], "tide")

    def test_voice_is_case_insensitive(self):
        self.client().synthesize("Hello.", self.out(), voice="TIDE")
        self.assertEqual(self.posted()["voice_id"], "tide")

    def test_unknown_voice_falls_back_to_stella_with_one_warning(self):
        mod = self.module()
        with self.assertLogs(mod.logger, level="WARNING") as logs:
            mod.DeepSeekTTS().synthesize("Hello.", self.out(), voice="alloy")
        self.assertEqual(self.posted()["voice_id"], "stella")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("alloy", logs.output[0])

    def test_empty_voice_means_default(self):
        self.client().synthesize("Hello.", self.out(), voice="")
        self.assertEqual(self.posted()["voice_id"], "stella")

    def test_non_string_voice_means_default(self):
        self.client().synthesize("Hello.", self.out(), voice=123)
        self.assertEqual(self.posted()["voice_id"], "stella")


# -- settings -----------------------------------------------------------------
class TestSettings(VendorCase):
    def test_true_is_sent(self):
        self.client(get_setting=lambda key: True).synthesize("Hello.", self.out())
        self.assertIs(self.posted()["filter_markdown"], True)

    def test_false_is_sent(self):
        self.client(get_setting=lambda key: False).synthesize("Hello.", self.out())
        self.assertIs(self.posted()["filter_markdown"], False)

    def test_a_string_is_not_a_boolean(self):
        self.client(get_setting=lambda key: "true").synthesize("Hello.", self.out())
        self.assertNotIn("filter_markdown", self.posted())

    def test_a_failing_read_is_the_vendor_default(self):
        def boom(key):
            raise RuntimeError("config unavailable")

        self.client(get_setting=boom).synthesize("Hello.", self.out())
        self.assertNotIn("filter_markdown", self.posted())

    def test_the_setting_is_read_per_request(self):
        state = {"value": True}
        tts = self.client(get_setting=lambda key: state["value"])
        tts.synthesize("one", self.out("a.mp3"))
        state["value"] = False
        tts.synthesize("two", self.out("b.mp3"))
        self.assertIs(self.posted(0)["filter_markdown"], True)
        self.assertIs(self.posted(1)["filter_markdown"], False)


# -- text clamp ---------------------------------------------------------------
class TestTextClamp(VendorCase):
    def sent_text(self):
        return self.posted()["text"]

    def test_text_at_the_cap_is_sent_unchanged(self):
        text = "a" * 10000
        self.client().synthesize(text, self.out())
        self.assertEqual(self.sent_text(), text)

    def test_text_over_the_cap_is_clamped_to_a_prefix(self):
        text = "a" * 10001
        mod = self.module()
        with self.assertLogs(mod.logger, level="WARNING") as logs:
            mod.DeepSeekTTS().synthesize(text, self.out())
        sent = self.sent_text()
        self.assertLessEqual(len(sent), 10000)
        self.assertTrue(text.startswith(sent))
        self.assertEqual(len(logs.records), 1)
        self.assertIn("10001", logs.output[0])
        self.assertIn("10000", logs.output[0])

    def test_chinese_characters_count_double(self):
        text = "中" * 6000  # 12,000 billed characters
        self.client().synthesize(text, self.out())
        sent = self.sent_text()
        self.assertEqual(len(sent), 5000)
        self.assertTrue(set(sent) == {"中"})

    def test_mixed_text_clamps_on_the_billed_count(self):
        text = "a" * 4000 + "中" * 3100  # 4,000 + 6,200 = 10,200
        self.client().synthesize(text, self.out())
        sent = self.sent_text()
        self.assertEqual(sent, "a" * 4000 + "中" * 3000)

    def test_clamp_prefers_a_word_boundary(self):
        text = "word " * 2100  # 10,500 chars, spaces every 5
        self.client().synthesize(text, self.out())
        sent = self.sent_text()
        self.assertTrue(text.startswith(sent))
        self.assertFalse(sent.endswith(" "))
        self.assertTrue(sent.endswith("word"))
        self.assertGreaterEqual(len(sent), 7500)

    def test_a_single_long_word_is_hard_cut(self):
        text = "a" * 20000
        self.client().synthesize(text, self.out())
        self.assertEqual(self.sent_text(), "a" * 10000)

    def test_json_escaping_counts_against_the_64_kib_body(self):
        # 60,000 quotes are under 64 KiB raw but 120,000 bytes once escaped.
        text = '"' * 60000
        self.client().synthesize(text, self.out())
        raw = Handler.requests[0]["body"]
        self.assertLessEqual(len(raw), 64 * 1024)
        self.assertTrue(text.startswith(self.sent_text()))

    def test_an_emoji_is_one_billed_character(self):
        text = "😀" * 9999
        self.client().synthesize(text, self.out())
        self.assertEqual(self.sent_text(), text)

    def test_empty_text_raises_and_sends_nothing(self):
        tts = self.client()
        for text in ("", "   ", "\n\t"):
            with self.assertRaises(ValueError):
                tts.synthesize(text, self.out())
        self.assertEqual(Handler.requests, [])

    def test_non_string_text_raises(self):
        with self.assertRaises(ValueError):
            self.client().synthesize(None, self.out())
        self.assertEqual(Handler.requests, [])

    def test_clamp_uses_billed_characters_not_utf8_bytes(self):
        mod = self.module()
        self.assertEqual(mod._billed_chars("中"), 2)
        self.assertEqual(mod._billed_chars("é"), 1)
        self.assertEqual(mod._billed_chars("😀"), 1)
        self.assertEqual(mod._billed_chars("a中"), 3)


# -- error mapping ------------------------------------------------------------
class TestErrors(VendorCase):
    def test_missing_key_raises_before_any_request(self):
        tts = load_plugin("dstts_missing", self.url(), api_key=None).DeepSeekTTS()
        with self.assertRaises(RuntimeError) as caught:
            tts.synthesize("Hello.", self.out())
        self.assertIn("DEEPSEEK_API_KEY", str(caught.exception))
        self.assertIn("platform.deepseek.com", str(caught.exception))
        self.assertEqual(Handler.requests, [])

    def test_missing_key_error_names_the_provider_setting(self):
        tts = load_plugin("dstts_missing2", self.url(), api_key=None).DeepSeekTTS()
        with self.assertRaises(RuntimeError) as caught:
            tts.synthesize("Hello.", self.out())
        self.assertIn("tts.provider: deepseek", str(caught.exception))

    def test_400_explains_content_review(self):
        tts = self.client("/s400")
        with self.assertRaises(RuntimeError) as caught:
            tts.synthesize("Hello.", self.out())
        message = str(caught.exception)
        self.assertIn("HTTP 400", message)
        self.assertIn("content review", message)
        self.assertIn("Content Exists Risk", message)

    def test_400_plain_text_detail_is_reported(self):
        tts = self.client("/s400plain")
        with self.assertRaises(RuntimeError) as caught:
            tts.synthesize("Hello.", self.out())
        self.assertIn("no readable text", str(caught.exception))

    def test_401_names_the_key_setting(self):
        tts = self.client("/s401")
        with self.assertRaises(RuntimeError) as caught:
            tts.synthesize("Hello.", self.out())
        message = str(caught.exception)
        self.assertIn("authentication failed", message)
        self.assertIn("DEEPSEEK_API_KEY", message)

    def test_402_says_to_top_up(self):
        with self.assertRaises(RuntimeError) as caught:
            self.client("/s402").synthesize("Hello.", self.out())
        self.assertIn("top-up", str(caught.exception))

    def test_504_is_not_retried_and_says_timeout(self):
        with self.assertRaises(RuntimeError) as caught:
            self.client("/s504").synthesize("Hello.", self.out())
        self.assertIn("timed out", str(caught.exception))
        self.assertEqual(len(Handler.requests), 1)

    def test_500_is_not_retried(self):
        with self.assertRaises(RuntimeError):
            self.client("/s500").synthesize("Hello.", self.out())
        self.assertEqual(len(Handler.requests), 1)

    def test_redirect_is_refused_not_followed(self):
        with self.assertRaises(RuntimeError) as caught:
            self.client("/redirect").synthesize("Hello.", self.out())
        self.assertIn("HTTP 302", str(caught.exception))
        self.assertEqual(len(Handler.requests), 1)

    def test_html_200_is_rejected_and_leaves_no_file(self):
        target = self.out("speech.wav")
        with self.assertRaises(RuntimeError) as caught:
            self.client("/html200").synthesize("Hello.", target)
        self.assertIn("non-WAV", str(caught.exception))
        self.assertFalse(Path(target).exists())

    def test_empty_200_is_rejected(self):
        with self.assertRaises(RuntimeError) as caught:
            self.client("/empty200").synthesize("Hello.", self.out())
        self.assertIn("no audio", str(caught.exception))

    def test_truncated_response_is_a_failure_and_preserves_the_old_file(self):
        target = self.out("speech.wav")
        Path(target).write_bytes(b"previous audio")
        with self.assertRaises(RuntimeError) as caught:
            self.client("/truncated").synthesize("Hello.", target)
        self.assertIn("ended early", str(caught.exception))
        self.assertEqual(Path(target).read_bytes(), b"previous audio")

    def test_truncated_response_leaves_no_partial_file(self):
        target = self.out("speech.wav")
        with self.assertRaises(RuntimeError):
            self.client("/truncated").synthesize("Hello.", target)
        self.assertFalse(Path(target).exists())
        self.assertEqual([p.name for p in Path(self.tmp.name).iterdir() if ".part-" in p.name], [])

    def test_error_detail_strips_control_characters(self):
        mod = self.module()
        text = mod._status_message(400, "bad\nmessage\x00here")
        self.assertNotIn("\n", text)
        self.assertNotIn("\x00", text)
        self.assertIn("bad message here", text)


# -- retries ------------------------------------------------------------------
class TestRetries(VendorCase):
    def test_429_is_retried_then_succeeds(self):
        mod = self.module("/once429")
        sleeps = no_jitter(mod)
        path = mod.DeepSeekTTS().synthesize("Hello.", self.out())
        self.assertTrue(Path(path).is_file())
        self.assertEqual(len(Handler.requests), 2)
        self.assertEqual(sleeps, [1.0])

    def test_503_is_retried_then_succeeds(self):
        mod = self.module("/once503")
        sleeps = no_jitter(mod)
        mod.DeepSeekTTS().synthesize("Hello.", self.out())
        self.assertEqual(len(Handler.requests), 2)
        self.assertEqual(sleeps, [1.0])

    def test_429_exhausts_two_retries_then_raises(self):
        mod = self.module("/always429")
        sleeps = no_jitter(mod)
        with self.assertRaises(RuntimeError) as caught:
            mod.DeepSeekTTS().synthesize("Hello.", self.out())
        self.assertIn("rate-limited", str(caught.exception))
        self.assertEqual(len(Handler.requests), 3)
        self.assertEqual(sleeps, [1.0, 2.0])

    def test_retry_warning_names_the_status_and_attempt(self):
        mod = self.module("/once429")
        no_jitter(mod)
        with self.assertLogs(mod.logger, level="WARNING") as logs:
            mod.DeepSeekTTS().synthesize("Hello.", self.out())
        self.assertTrue(any("429" in line and "retry 1/2" in line for line in logs.output), logs.output)

    def test_a_retry_does_not_duplicate_audio(self):
        mod = self.module("/once429")
        no_jitter(mod)
        target = self.out("speech.wav")
        mod.DeepSeekTTS().synthesize("Hello.", target)
        self.assertEqual(Path(target).read_bytes(), Handler.wav)


# -- streaming ----------------------------------------------------------------
class TestStreaming(VendorCase):
    def test_pcm_stream_yields_the_vendor_bytes_verbatim(self):
        tts = self.client("/pcm")
        chunks = list(tts.stream("Hello.", format="pcm"))
        self.assertEqual(b"".join(chunks), Handler.pcm)

    def test_pcm_stream_requests_pcm_and_the_right_accept_header(self):
        tts = self.client("/pcm")
        list(tts.stream("Hello.", format="pcm"))
        self.assertEqual(self.posted()["format"], "pcm")
        self.assertEqual(Handler.requests[0]["headers"]["Accept"], "audio/pcm")

    def test_stream_rejects_an_opus_request(self):
        tts = self.client("/pcm")
        with self.assertRaises(NotImplementedError):
            list(tts.stream("Hello.", format="opus"))
        self.assertEqual(Handler.requests, [])

    def test_stream_without_a_key_sends_nothing(self):
        tts = load_plugin("dstts_stream_nokey", self.url("/pcm"), api_key=None).DeepSeekTTS()
        with self.assertRaises(RuntimeError):
            list(tts.stream("Hello.", format="pcm"))
        self.assertEqual(Handler.requests, [])

    def test_stream_is_clamped_like_synthesize(self):
        tts = self.client("/pcm")
        list(tts.stream("a" * 10001, format="pcm"))
        self.assertEqual(len(self.posted()["text"]), 10000)

    def test_two_streams_do_not_share_state(self):
        tts = self.client("/pcm")
        first = tts.stream("first", format="pcm")
        second = tts.stream("second", format="pcm")
        self.assertEqual(next(first), Handler.pcm)
        self.assertEqual(next(second), Handler.pcm)
        first.close()
        second.close()

    def test_chunked_response_has_no_declared_length(self):
        tts = self.client("/chunked")
        chunks = list(tts.stream("Hello.", format="pcm"))
        self.assertEqual(b"".join(chunks), Handler.wav)


# -- base URL guard -----------------------------------------------------------
class TestBaseUrlGuard(unittest.TestCase):
    def base(self, value):
        mod = load_plugin("dstts_base_" + str(abs(hash(value))), value, api_key=DUMMY_KEY)
        return mod._BASE

    def test_default_when_unset(self):
        self.assertEqual(self.base(None), DEFAULT_BASE)

    def test_loopback_http_is_accepted_for_tests(self):
        self.assertEqual(self.base("http://127.0.0.1:8080"), "http://127.0.0.1:8080")

    def test_exact_endpoint_is_normalised(self):
        self.assertEqual(self.base("https://api.deepseek.com/"), DEFAULT_BASE)

    def test_another_host_is_refused(self):
        self.assertEqual(self.base("https://evil.example"), DEFAULT_BASE)

    def test_userinfo_is_refused(self):
        self.assertEqual(self.base("https://user:pw@api.deepseek.com"), DEFAULT_BASE)

    def test_plain_http_to_the_endpoint_is_refused(self):
        self.assertEqual(self.base("http://api.deepseek.com"), DEFAULT_BASE)

    def test_path_on_the_endpoint_is_refused(self):
        self.assertEqual(self.base("https://api.deepseek.com/proxy"), DEFAULT_BASE)

    def test_a_rejected_override_is_not_echoed_in_the_log(self):
        mod = load_plugin("dstts_base_log", "https://user:secret@evil.example", api_key="k")
        with self.assertLogs(mod.logger, level="WARNING") as logs:
            mod._safe_base()
        self.assertNotIn("secret", "\n".join(logs.output))

    def test_malformed_value_is_refused(self):
        self.assertEqual(self.base("http://[::1"), DEFAULT_BASE)


# -- registration -------------------------------------------------------------
class TestRegister(unittest.TestCase):
    def test_registers_the_provider_with_the_context(self):
        mod = load_plugin("dstts_register", None)
        seen = []

        class Ctx:
            def register_tts_provider(self, instance):
                seen.append(instance)

            def get_config(self, key, default=None):
                return default

        mod.register(Ctx())
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].name, "deepseek")
        self.assertIsNone(seen[0]._get_setting("filter_markdown"))

    def test_register_tolerates_a_host_without_get_config(self):
        mod = load_plugin("dstts_register2", None)
        seen = []

        class Ctx:
            def register_tts_provider(self, instance):
                seen.append(instance)

        mod.register(Ctx())
        self.assertEqual(len(seen), 1)
        self.assertIsNone(seen[0]._get_setting)

    def test_register_passes_the_settings_reader_through(self):
        mod = load_plugin("dstts_register3", None)
        seen = []

        class Ctx:
            def register_tts_provider(self, instance):
                seen.append(instance)

            def get_config(self, key, default=None):
                return False if key == "filter_markdown" else default

        mod.register(Ctx())
        self.assertIs(seen[0]._get_setting("filter_markdown"), False)


# -- internal units -----------------------------------------------------------
class TestUnits(unittest.TestCase):
    def setUp(self):
        self.mod = load_plugin("dstts_units", None)
        self.tts = self.mod.DeepSeekTTS()

    def test_wav_path_replaces_the_extension(self):
        self.assertEqual(self.mod._wav_path("/tmp/a.mp3"), "/tmp/a.wav")
        self.assertEqual(self.mod._wav_path("/tmp/a.WAV"), "/tmp/a.WAV")
        self.assertEqual(self.mod._wav_path("/tmp/a"), "/tmp/a.wav")

    def test_wav_size_repair_walks_the_chunk_table(self):
        payload = b"\x00\x00" * 300
        fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
        extra = b"LIST" + struct.pack("<I", 10) + b"INFO" + b"xxxxxx"
        data_offset = 12 + len(fmt) + len(extra)
        body = (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + fmt + extra
                + b"data" + struct.pack("<I", 0xFFFFFFFF) + payload)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "walk.wav")
            Path(path).write_bytes(body)
            self.mod._repair_wav_sizes(path)
            raw = Path(path).read_bytes()
        self.assertEqual(struct.unpack("<I", raw[4:8])[0], len(body) - 8)
        self.assertEqual(struct.unpack("<I", raw[data_offset + 4:data_offset + 8])[0],
                         len(payload))
        with wave.open(io.BytesIO(raw), "rb") as wav:
            self.assertEqual(wav.getnframes(), 300)

    def test_wav_repair_preserves_a_sane_data_size(self):
        payload = b"\x00\x00" * 300
        body = (b"RIFF" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
                + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
                + b"data" + struct.pack("<I", len(payload)) + payload)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sane.wav")
            Path(path).write_bytes(body)
            self.mod._repair_wav_sizes(path)
            raw = Path(path).read_bytes()
        self.assertEqual(struct.unpack("<I", raw[4:8])[0], len(body) - 8)
        self.assertEqual(struct.unpack("<I", raw[40:44])[0], len(payload))

    def test_http_client_does_not_follow_redirects(self):
        # A 3xx must not be followed with the bearer key attached.
        self.assertFalse(self.mod.httpx.Client().follow_redirects)

    def test_billed_characters_match_the_billing_table(self):
        cases = {"a": 1, " ": 1, "中": 2, "：": 1, "é": 1, "😀": 1, "你好": 4}
        for text, expected in cases.items():
            self.assertEqual(self.mod._billed_chars(text), expected, text)

    def test_voice_ids_are_clamped_to_known_values(self):
        self.assertEqual(self.mod._voice_id("stella"), "stella")
        self.assertEqual(self.mod._voice_id("TIDE"), "tide")
        self.assertEqual(self.mod._voice_id("nope"), "stella")
        self.assertEqual(self.mod._voice_id(None), "stella")

    def test_fits_body_counts_json_escaping(self):
        self.assertTrue(self.mod._fits_body("hello"))
        self.assertFalse(self.mod._fits_body('"\\' * 40000))

    def test_control_characters_are_stripped_from_details(self):
        self.assertEqual(self.mod._CONTROL_RE.sub(" ", "a\nb\x00c"), "a b c")

    def test_retry_backoff_is_bounded_by_the_schedule(self):
        self.mod._uniform = None
        self.assertEqual([self.mod._backoff_seconds(i) for i in range(5)], [1.0, 2.0, 2.0, 2.0, 2.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
