#!/usr/bin/env python3
"""Integration tier: drive Hermes' real text_to_speech dispatcher against a mock vendor.

The unittest tiers prove the plugin's own logic; they cannot prove that Hermes
dispatches to it. This script imports the real tools.tts_tool and
tools.tts_streaming from a Hermes source checkout, registers the plugin through
a PluginContext-shaped object, and asserts what the dispatcher actually does:
provider resolution, the voice/format/settings the request carries, the success
envelope and MEDIA tag, chunk splitting, the PCM streaming route, and the error
envelope on a vendor 400 and a missing key.

Run it with a Python that has Hermes' dependencies installed (the Hermes venv):

    /path/to/hermes-venv/bin/python tests/dstts-integration.py \
        --hermes-source /path/to/hermes-agent

--hermes-source is auto-detected from $HERMES_SOURCE, ~/.hermes/hermes-agent,
/opt/hermes and ./.work/hermes-agent, so pass it only when the tree lives
elsewhere. The harness never touches api.deepseek.com: a loopback mock stands in
for the vendor and DEEPSEEK_BASE_URL points the plugin at it, exactly as the unit
suite does.

It registers through agent.tts_registry.register_provider rather than
hermes plugins install: this repository has no published install record yet,
and the install path (manifest validation, catalog pinning) is a separate gate
(hermes plugins validate . plus the catalog PR). Everything afterwards -
discovery, dispatch, chunking, streaming, envelopes - is the real code.
"""
import argparse
import importlib.util
import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WAV_PAYLOAD = b"\x00\x01" * 120
PCM_PAYLOAD = bytes(range(256)) * 8
KEY = "integration-test-key"
CHECKS = {"passed": 0, "failed": []}


def check(condition, label, detail=""):
    if condition:
        CHECKS["passed"] += 1
        print(f"PASS  {label}")
    else:
        CHECKS["failed"].append(f"{label}: {detail}")
        print(f"FAIL  {label}" + (f"  ({detail})" if detail else ""))


def wav_bytes(payload: bytes = WAV_PAYLOAD) -> bytes:
    header = (
        b"RIFF" + struct.pack("<I", 36 + len(payload)) + b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
        + b"data" + struct.pack("<I", len(payload))
    )
    return header + payload


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests = []

    def log_message(self, *args):
        pass

    def _send(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        type(self).requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            payload = {}
        if "FAIL" in str(payload.get("text", "")):
            return self._send(400, b'{"error":{"message":"Content Exists Risk"}}', "application/json")
        if payload.get("format") == "pcm":
            return self._send(200, PCM_PAYLOAD, "audio/pcm")
        return self._send(200, wav_bytes(), "audio/wav")


class Server:
    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def find_source(explicit):
    candidates = [
        explicit,
        os.environ.get("HERMES_SOURCE"),
        Path.home() / ".hermes" / "hermes-agent",
        Path("/opt/hermes"),
        Path.cwd() / ".work" / "hermes-agent",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "tools" / "tts_tool.py").is_file():
            return Path(candidate).resolve()
    sys.exit(
        "could not find a Hermes source checkout; pass --hermes-source or set HERMES_SOURCE "
        "(looked at $HERMES_SOURCE, ~/.hermes/hermes-agent, /opt/hermes, ./.work/hermes-agent)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hermes-source", help="Hermes checkout to import the dispatcher from")
    parser.add_argument("--plugin", default=str(Path(__file__).resolve().parent.parent / "__init__.py"),
                        help="plugin module to register (default: this repo's __init__.py)")
    parser.add_argument("--keep", action="store_true", help="keep the throwaway HERMES_HOME")
    args = parser.parse_args()

    source = find_source(args.hermes_source)
    print(f"hermes source: {source}")
    home = Path(tempfile.mkdtemp(prefix="dstts-it-"))
    server = Server()
    try:
        base = server.start()
        os.environ["HERMES_HOME"] = str(home)
        os.environ["DEEPSEEK_BASE_URL"] = base
        os.environ["DEEPSEEK_API_KEY"] = KEY
        (home / "config.yaml").write_text(
            "tts:\n  provider: deepseek\n  voice: tide\n", encoding="utf-8")

        sys.path.insert(0, str(source))
        try:
            import agent.tts_registry as registry
            import tools.tts_streaming as streaming
            import tools.tts_tool as tts_tool
        except ModuleNotFoundError as exc:
            sys.exit(
                f"this interpreter cannot import Hermes ({exc}); run the harness with the Hermes "
                f"venv python, e.g. ~/.hermes/installs/<id>/environments/<id>/venv/bin/python"
            )

        # Expected failures (a vendor 400, a missing key) are asserted below;
        # keep the dispatcher's error tracebacks out of the pass/fail report.
        import logging
        logging.getLogger("tools.tts_tool").setLevel(logging.CRITICAL)

        from hermes_cli.plugins import _ensure_plugins_discovered
        _ensure_plugins_discovered()  # cache discovery before we add the provider by hand

        spec = importlib.util.spec_from_file_location("dstts_plugin", args.plugin)
        plugin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)

        settings = {"filter_markdown": False}

        class Context:
            """The shape Hermes gives a plugin: settings reader + one registrar."""

            plugin_config = {}
            profile_name = "default"
            plugin_id = "deepseek-tts"

            def get_config(self, key, default=None):
                return settings.get(key, default)

            def register_tts_provider(self, instance):
                registry.register_provider(instance)

        plugin.register(Context())
        provider = registry.get_provider("deepseek")
        check(provider is not None, "discovery: registry resolves the deepseek provider")
        check(getattr(provider, "display_name", None) == "DeepSeek TTS",
              "discovery: display name", getattr(provider, "display_name", None))
        check(getattr(provider, "streams_pcm", False) and provider.stream_sample_rate == 24000,
              "discovery: PCM streaming contract (24 kHz)")
        check(getattr(provider, "voice_compatible", False) is True,
              "discovery: voice-bubble delivery is opted into")

        # 1. Sync dispatch: one sentence.
        Handler.requests.clear()
        envelope = json.loads(tts_tool.text_to_speech_tool("Hello from the integration harness."))
        print(f"      envelope: {json.dumps(envelope)[:220]}")
        check(envelope.get("success") is True, "dispatch: success envelope", envelope.get("error"))
        check(envelope.get("provider") == "deepseek", "dispatch: provider is deepseek",
              envelope.get("provider"))
        audio = envelope.get("file_path") or ""
        check(audio.endswith((".wav", ".ogg")), "dispatch: audio path has an audio container", audio)
        check(bool(audio) and os.path.isfile(audio) and os.path.getsize(audio) > 44,
              "dispatch: audio file written")
        check("MEDIA:" in (envelope.get("media_tag") or ""),
              "dispatch: MEDIA tag points at the audio", envelope.get("media_tag"))
        # Voice bubbles need Opus. With ffmpeg present the dispatcher converts
        # this WAV and marks the reply voice-compatible; without it the WAV is
        # delivered as a document, and the flag must say so. Either is correct.
        check(bool(envelope.get("voice_compatible")) == audio.endswith(".ogg"),
              "dispatch: voice_compatible matches the delivered container",
              (envelope.get("voice_compatible"), audio))
        check(len(Handler.requests) == 1, "dispatch: one request for one chunk",
              len(Handler.requests))
        body = json.loads(Handler.requests[0]["body"].decode("utf-8"))
        check(body.get("voice_id") == "tide", "config: tts.voice reaches the request", body.get("voice_id"))
        check(body.get("format") == "wav", "config: vendor format is wav", body.get("format"))
        check(body.get("filter_markdown") is False,
              "settings: filter_markdown false is read at call time", body.get("filter_markdown"))

        # 2. Settings are live: flip them and call again.
        settings["filter_markdown"] = True
        Handler.requests.clear()
        tts_tool.text_to_speech_tool("Settings are read per call.")
        body = json.loads(Handler.requests[0]["body"].decode("utf-8"))
        check(body.get("filter_markdown") is True,
              "settings: a change lands on the next call without a restart")

        # 3. Long text is split by Hermes, never silently truncated.
        Handler.requests.clear()
        long_text = "word " * 1400  # 7,000 characters -> two 4,000-char chunks
        envelope = json.loads(tts_tool.text_to_speech_tool(long_text))
        check(envelope.get("success") is True, "chunking: success envelope", envelope.get("error"))
        check(envelope.get("chunk_count", 0) >= 2, "chunking: text split into chunks",
              envelope.get("chunk_count"))
        check(len(Handler.requests) >= 2, "chunking: one vendor request per chunk",
              len(Handler.requests))
        chunks = [len(json.loads(row["body"]).get("text", "")) for row in Handler.requests]
        check(max(chunks) <= 4000, "chunking: no chunk exceeds Hermes' 4,000-character cap", chunks)
        check(sum(chunks) > 4000, "chunking: the whole text was sent, not truncated", chunks)
        check(all(os.path.isfile(path) for path in envelope.get("file_paths") or []),
              "chunking: every chunk file exists", envelope.get("file_paths"))

        # 4. Streaming path: resolve_streaming_provider wraps the plugin as PCM.
        tts_config = tts_tool._load_tts_config()
        streamer = streaming.resolve_streaming_provider(tts_config)
        check(streamer is not None, "streaming: a streamer resolves for the configured provider")
        check(getattr(streamer, "sample_rate", None) == 24000,
              "streaming: sample rate is 24 kHz", getattr(streamer, "sample_rate", None))
        Handler.requests.clear()
        streamed = b"".join(streamer.stream("Stream this sentence."))
        check(streamed == PCM_PAYLOAD, "streaming: PCM bytes arrive verbatim", len(streamed))
        body = json.loads(Handler.requests[0]["body"].decode("utf-8"))
        check(body.get("format") == "pcm", "streaming: request asks for pcm", body.get("format"))
        check(Handler.requests[0]["headers"].get("Accept") == "audio/pcm",
              "streaming: Accept is audio/pcm")

        # 5. Vendor 400 becomes the standard error envelope, not an exception.
        envelope = json.loads(tts_tool.text_to_speech_tool("FAIL this one."))
        check(envelope.get("success") is False, "errors: vendor 400 is a failed envelope")
        check("HTTP 400" in str(envelope.get("error", "")),
              "errors: envelope names the status", envelope.get("error"))
        check("content review" in str(envelope.get("error", "")),
              "errors: envelope explains content review")

        # 6. Missing key: the plugin refuses before any request is billed.
        os.environ.pop("DEEPSEEK_API_KEY", None)
        Handler.requests.clear()
        envelope = json.loads(tts_tool.text_to_speech_tool("No key here."))
        os.environ["DEEPSEEK_API_KEY"] = KEY
        check(envelope.get("success") is False, "errors: missing key is a failed envelope")
        check("DEEPSEEK_API_KEY" in str(envelope.get("error", "")),
              "errors: envelope names the missing key", envelope.get("error"))
        check(Handler.requests == [], "errors: no request is sent without a key")
    finally:
        server.stop()
        if args.keep:
            print(f"kept HERMES_HOME: {home}")
        else:
            shutil.rmtree(home, ignore_errors=True)

    total = CHECKS["passed"] + len(CHECKS["failed"])
    print(f"\n{CHECKS['passed']}/{total} checks passed")
    if CHECKS["failed"]:
        print("failures:")
        for failure in CHECKS["failed"]:
            print(f"  - {failure}")
        return 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(2)
