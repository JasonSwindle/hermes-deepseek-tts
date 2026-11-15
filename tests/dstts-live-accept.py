#!/usr/bin/env python3
"""Live acceptance: one real DeepSeek TTS call, the only run that spends money.

Never wired into CI and never run by the unittest tiers. It needs a real
DEEPSEEK_API_KEY, refuses to run without --spend, and refuses to run when
DEEPSEEK_BASE_URL points anywhere but the real API (a leftover loopback export
would make a "live" run silently fake).

    export DEEPSEEK_API_KEY=...
    python tests/dstts-live-accept.py --spend

    # no key, no network: check an existing WAV's header against its bytes
    python tests/dstts-live-accept.py --check-file speech.wav

Cost: the text is about 100 billed characters, so roughly 0.0045 USD at list
price (0.00225 USD at the limited-time price). It asserts what the mock cannot:
that the vendor accepts the exact body this plugin builds, that a real response
is a playable WAV, and that the streaming endpoint returns 24 kHz PCM. A WAV
can be well-formed and still lie about its length, so the frame count is also
compared with the bytes on disk; --check-file runs that comparison without
calling the API. It does not assert voice quality - listen to the file it keeps.
"""
import argparse
import importlib.util
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent / "__init__.py"
SAMPLE = (
    "Hello from the DeepSeek text to speech acceptance check. "
    "This sentence exists so a real WAV comes back and can be measured."
)
LIST_PRICE_PER_10K = 0.45
CHECKS = []


def check(condition, label, detail=""):
    CHECKS.append((bool(condition), label, detail))
    print(("PASS  " if condition else "FAIL  ") + label + (f"  ({detail})" if detail else ""))


def billed(text):
    total = 0
    for ch in text:
        code = ord(ch)
        total += 2 if (
            0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF or 0x20000 <= code <= 0x2FA1F
            or 0x30000 <= code <= 0x3134F
        ) else 1
    return total


def wav_layout(path):
    """(data_offset, declared_data_size) from the RIFF chunk table, or None."""
    total = os.path.getsize(path)
    with open(path, "rb") as handle:
        head = handle.read(min(total, 64 * 1024))
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    offset = 12
    while offset + 8 <= len(head):
        chunk_id = head[offset:offset + 4]
        size = struct.unpack("<I", head[offset + 4:offset + 8])[0]
        if chunk_id == b"data":
            return offset + 8, size
        offset += 8 + size + (size & 1)
    return None


def _check_wav_file(path):
    """Format checks plus header-versus-bytes agreement - the ones with teeth."""
    with open(path, "rb") as handle:
        head = handle.read(12)
    check(head[:4] == b"RIFF" and head[8:12] == b"WAVE", "file is a RIFF/WAVE file", head)
    total = os.path.getsize(path)
    layout = wav_layout(path)
    check(layout is not None, "file has a data chunk")
    if layout is None:
        return
    data_offset, declared_size = layout
    payload = total - data_offset
    check(declared_size == payload, "data chunk size matches the bytes on disk",
          f"declared {declared_size} vs {payload}")
    check(payload > 24000 * 2 * 0.5, "at least half a second of PCM",
          f"{payload / 48000:.2f}s")
    try:
        with wave.open(path, "rb") as wav:
            rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            frames = wav.getnframes()
        check(rate == 24000, "sample rate is 24 kHz", rate)
        check(channels == 1, "audio is mono", channels)
        check(width == 2, "samples are 16-bit", width)
        block = channels * width
        if block:
            check(frames * block == payload, "declared frame count matches the bytes on disk",
                  f"{frames} frames vs {payload // block}")
        else:
            check(False, "declared frame count matches the bytes on disk", "zero block size")
        duration = frames / rate if rate else 0
        check(duration > 0.5, "audio lasts more than half a second", f"{duration:.2f}s")
    except wave.Error as exc:
        check(False, "file parses as a standard WAV", exc)


def main():
    parser = argparse.ArgumentParser(description="Live DeepSeek TTS acceptance (spends money).")
    parser.add_argument("--spend", action="store_true", help="actually call api.deepseek.com")
    parser.add_argument("--voice", default="stella", choices=("stella", "tide"))
    parser.add_argument("--keep", action="store_true", help="keep the generated audio files")
    parser.add_argument("--check-file", metavar="PATH",
                        help="check an existing WAV's header against its bytes (no network)")
    args = parser.parse_args()

    if args.check_file:
        if args.spend:
            parser.error("--check-file and --spend are mutually exclusive")
        _check_wav_file(args.check_file)
        print(f"\n{sum(1 for ok, *_ in CHECKS if ok)}/{len(CHECKS)} checks passed")
        return 0 if all(ok for ok, *_ in CHECKS) else 1

    characters = billed(SAMPLE)
    estimate = characters / 10000 * LIST_PRICE_PER_10K
    print(f"text: {characters} billed characters, about {estimate:.5f} USD at list price")
    if not args.spend:
        print("dry run: nothing was sent. Re-run with --spend to make one real request.")
        return 0
    if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return "DEEPSEEK_API_KEY is not set; export it before a live run."
    if os.environ.get("DEEPSEEK_BASE_URL", "").strip():
        return ("DEEPSEEK_BASE_URL is set; unset it so the run cannot be pointed at a mock "
                "or a proxy instead of api.deepseek.com.")

    spec = importlib.util.spec_from_file_location("dstts_live", PLUGIN)
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    tts = plugin.DeepSeekTTS()

    check(tts.is_available(), "key is visible to the provider")
    check(plugin._BASE == "https://api.deepseek.com", "endpoint is the real API", plugin._BASE)

    directory = tempfile.mkdtemp(prefix="dstts-live-")
    wav_path = str(Path(directory) / "acceptance.wav")
    written = tts.synthesize(SAMPLE, wav_path, voice=args.voice)
    check(written.endswith(".wav"), "synthesize returns a .wav path", written)
    size = os.path.getsize(written)
    check(size > 44, "audio file has payload bytes", f"{size:,} bytes")
    _check_wav_file(written)

    pcm = b"".join(tts.stream("A short streaming sentence.", voice=args.voice, format="pcm"))
    check(len(pcm) > 0, "streaming returns PCM bytes", f"{len(pcm):,} bytes")
    check(len(pcm) % 2 == 0, "PCM is whole 16-bit samples", len(pcm))
    duration = len(pcm) / (24000 * 2)
    check(duration > 0.2, "streamed audio lasts more than 200 ms", f"{duration:.2f}s")

    print(f"\n{sum(1 for ok, *_ in CHECKS if ok)}/{len(CHECKS)} checks passed")
    print(f"audio: {written}")
    if not args.keep:
        import shutil
        shutil.rmtree(directory, ignore_errors=True)
    return 0 if all(ok for ok, *_ in CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
