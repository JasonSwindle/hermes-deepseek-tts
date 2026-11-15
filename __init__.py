"""DeepSeek Text to Speech provider for Hermes (native plugin).

Registers the ``deepseek`` TTS provider with Hermes, so ``text_to_speech`` (and
the streaming voice path) speak through DeepSeek's TTS API:
``POST https://api.deepseek.com/v1/tools/tts``.

Billing: $0.45 per 10,000 characters at list price ($0.225 at the limited-time
price); a Chinese character counts as 2 characters and any other character,
including a space, counts as 1. Limits: 10,000 billed characters and 64 KiB of
text per request, at most 30 minutes of audio per request, at most 50 requests
in progress per account (429 beyond). There is no language parameter — the
language is detected from the text (zh, yue, en, ja, ko, ms, ar, id, th, vi) —
and speed control, resuming an interrupted request and compressed audio formats
are not supported. Voices: ``stella`` (female, default) and ``tide`` (male).
Key: DEEPSEEK_API_KEY (declared in plugin.yaml requires_env).

Two requests per text would be billed twice, so the text never leaves this
module above the vendor's caps: a text longer than 10,000 billed characters (or
whose JSON body would pass 64 KiB) is clamped at a word boundary and logged.
Hermes' ``text_to_speech`` tool already splits long input into provider-safe
chunks, so the clamp is a guard for direct callers and for a home that raised
``tts.deepseek.max_text_length`` — not the normal path.

Self-contained on purpose: the plugin imports only the standard library, the
``httpx`` Hermes ships, and two public Hermes surfaces (``agent.tts_provider``
for the ABC, ``agent.web_search_provider`` for the config-aware key lookup that
plugin authors may use). No ``tools.*`` import, so ``hermes plugins validate``
reports no private-core coupling.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import struct
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Optional
from urllib.parse import urlsplit

import httpx

from agent.tts_provider import TTSProvider
from agent.web_search_provider import get_provider_env

logger = logging.getLogger(__name__)

# DEEPSEEK_BASE_URL exists so the test suite can point the provider at a local
# mock server. It is validated rather than trusted: an override may only be the
# exact endpoint over https (no path, query, fragment, non-443 port or
# userinfo), or a loopback test host. Anything else — including a value
# urlsplit cannot parse — is refused with a warning and the default endpoint is
# used. The warning never repeats the raw value: a rejected override can carry
# userinfo or a proxy credential, and logs are shared. A bearer key that an
# environment variable can redirect is a credential leak, so this guard is
# pinned by tests.
_DEFAULT_BASE = "https://api.deepseek.com"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_TTS_PATH = "/v1/tools/tts"


def _safe_base() -> str:
    raw = (os.environ.get("DEEPSEEK_BASE_URL") or "").strip().rstrip("/")
    if not raw:
        return _DEFAULT_BASE
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").lower()
    except (ValueError, UnicodeError):
        logger.warning("ignoring malformed DEEPSEEK_BASE_URL; using %s", _DEFAULT_BASE)
        return _DEFAULT_BASE
    no_userinfo = not (parsed.username or parsed.password)
    if no_userinfo and host == "api.deepseek.com" and parsed.scheme == "https":
        try:
            port = parsed.port
        except ValueError:
            port = -1
        if port in (None, 443) and parsed.path in ("", "/") and not parsed.query and not parsed.fragment:
            return _DEFAULT_BASE
    if no_userinfo and host in _LOOPBACK_HOSTS and parsed.scheme in {"http", "https"}:
        return raw
    logger.warning(
        "ignoring DEEPSEEK_BASE_URL (scheme=%r host=%r): only https://api.deepseek.com "
        "or a loopback test host is accepted; using %s",
        parsed.scheme or "", host or "", _DEFAULT_BASE,
    )
    return _DEFAULT_BASE


_BASE = _safe_base()
_TTS_URL = f"{_BASE}{_TTS_PATH}"

# The vendor caps one request at 10,000 billed characters and a 64 KiB body,
# and returns 30 minutes of audio at most. A request streams, so the read
# timeout bounds the gap between chunks (a stalled synthesis), not the whole
# call; 120s is far above any observed inter-chunk gap and still below the
# longest Hermes-side tool timeout.
_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
_MAX_BILLED_CHARS = 10_000
_MAX_BODY_BYTES = 64 * 1024
# Formats the API accepts for a full-text request. It has no compressed
# container, so synthesize() always asks for WAV — the lossless format every
# consumer can play — and the returned path carries .wav. Raw PCM exists only
# on the streaming path (Hermes asks for format="pcm" there).
_VENDOR_FORMAT = "wav"
_VENDOR_STREAM_FORMAT = "pcm"
_STREAM_SAMPLE_RATE = 24_000  # the API's fixed PCM spec: 16-bit mono at 24 kHz
_WAV_HEADER = 12
# DeepSeek streams an unsized WAV: the RIFF and data chunk sizes arrive as the
# sentinel because the vendor does not know the length when the response starts.
# ffmpeg rescans and copes; a player that trusts the header reports ~24.8 hours
# and cannot seek, so the real sizes are back-filled before the file is served.
_WAV_SENTINEL = 0xFFFFFFFF
_WAV_SCAN_BYTES = 64 * 1024
_CONTENT_LENGTH_MAX = 1 << 40

_DEFAULT_VOICE = "stella"
_VOICES = {
    "stella": {"id": "stella", "display": "Stella", "gender": "female"},
    "tide": {"id": "tide", "display": "Tide", "gender": "male"},
}

_FILTER_MARKDOWN_SETTING = "filter_markdown"
_DETAIL_CAP = 300
_ERROR_BODY_CAP = 4096

# Only the two statuses the vendor documents as "try again" are retried, and
# only before a single audio byte has been read: a retry after the stream began
# cannot resume it — the guide says a response that ends early is a failure —
# so a mid-stream failure is raised instead. A 504 (synthesis timed out) is not
# retried: the vendor may have billed the synthesis it timed out on, and a
# silent second charge is worse than one clear error.
_RETRYABLE_STATUS = frozenset({429, 503})
_RETRY_BACKOFF_S = (1.0, 2.0)
_RETRY_LIMIT = len(_RETRY_BACKOFF_S)
_RETRY_JITTER_S = 0.25

# Unpaired surrogates (U+D800-U+DFFF) are not encodable in UTF-8: httpx's JSON
# serialization raises before the request is sent. Replace them the way any
# UTF-8 transport would, so one bad code point cannot kill a call.
_SURROGATE_RE = re.compile("[\ud800-\udfff]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")

_sleep = time.sleep
# A module knob (not a constant) so the tests can zero the jitter and assert the
# exact backoff schedule instead of a range.
_uniform = random.uniform


def _utf8_safe(text: str) -> str:
    """Return *text* with unpaired surrogates replaced by U+FFFD."""
    return _SURROGATE_RE.sub("\ufffd", text)


def _char_cost(ch: str) -> int:
    """Billed characters for one code point: a Chinese character costs 2, everything else 1.

    The billing table is the only place the vendor distinguishes characters, and
    the same count is what the 10,000-per-request limit is expressed in, so the
    clamp uses it too. CJK extensions count as Chinese: over-counting shortens a
    request, while under-counting earns a billed 400.
    """
    code = ord(ch)
    if (
        0x3400 <= code <= 0x4DBF      # CJK Unified Ideographs Extension A
        or 0x4E00 <= code <= 0x9FFF   # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF   # CJK Compatibility Ideographs
        or 0x20000 <= code <= 0x2FA1F  # Extensions B-F
        or 0x30000 <= code <= 0x3134F  # Extension G
    ):
        return 2
    return 1


def _billed_chars(text: str) -> int:
    """Billed-character count for *text*, per the vendor's billing table."""
    return sum(_char_cost(ch) for ch in text)


def _fits_body(text: str) -> bool:
    """True when *text* fits a request body, measured on the bytes actually sent.

    The largest legal payload (``stella`` + ``filter_markdown: true``) is used as the
    yardstick, so a real payload with ``tide`` and the filter off is smaller still.
    JSON escaping is counted: a text of quotes or backslashes could otherwise
    pass the raw-UTF-8 check and still overflow the vendor's 64 KiB body.
    """
    payload = {"text": text, "voice_id": _DEFAULT_VOICE, "format": _VENDOR_FORMAT,
               "filter_markdown": True}
    return len(_encode(payload)) <= _MAX_BODY_BYTES


def _encode(payload: dict) -> bytes:
    """The exact request bytes: compact JSON, UTF-8, no ASCII escaping."""
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _billed_prefix(text: str, limit: int) -> str:
    """The longest prefix of *text* whose billed-character count is <= *limit*."""
    used = 0
    end = 0
    for index, ch in enumerate(text):
        cost = _char_cost(ch)
        if used + cost > limit:
            break
        used += cost
        end = index + 1
    return text[:end]


def _clamp_text(text: str) -> str:
    """Clamp *text* under both vendor caps, preferring a word boundary.

    A too-long request is never sent as-is, so it cannot earn the vendor's
    billed 400; the caller gets slightly less audio instead of an error. The
    word-boundary cut is taken only when it keeps at least three quarters of
    the window, so a single long word is not shortened to a stub.
    """
    if _billed_chars(text) <= _MAX_BILLED_CHARS and _fits_body(text):
        return text
    head = _billed_prefix(text, _MAX_BILLED_CHARS)
    if not _fits_body(head):
        low, high = 0, len(head)
        while low < high:
            mid = (low + high + 1) // 2
            if _fits_body(head[:mid]):
                low = mid
            else:
                high = mid - 1
        head = head[:low]
    cut = head.rfind(" ")
    if cut >= len(head) * 3 // 4:
        head = head[:cut]
    clamped = head.rstrip()
    logger.warning(
        "DeepSeek TTS text clamped %d to %d billed characters "
        "(vendor limit %d characters and %d KiB per request)",
        _billed_chars(text), _billed_chars(clamped), _MAX_BILLED_CHARS, _MAX_BODY_BYTES // 1024,
    )
    return clamped


def _prepare_text(text: Any) -> str:
    """Validate, sanitise and clamp one request's text. Raises ValueError on no text."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, not {type(text).__name__}")
    cleaned = _utf8_safe(text).strip()
    if not cleaned:
        raise ValueError("text is empty: there is nothing to read aloud")
    return _clamp_text(cleaned)


def _voice_id(voice: Any) -> str:
    """A valid vendor voice id. Unknown ids fall back to the default, with a warning.

    Hermes passes tts.voice through unchanged, and that value can outlive a
    provider switch; a typo must not become a billed request the vendor rejects.
    """
    requested = voice.strip().lower() if isinstance(voice, str) and voice.strip() else ""
    if not requested:
        return _DEFAULT_VOICE
    if requested in _VOICES:
        return requested
    logger.warning(
        "DeepSeek TTS has no voice %r; using %r (voices: %s)",
        requested[:40], _DEFAULT_VOICE, ", ".join(sorted(_VOICES)),
    )
    return _DEFAULT_VOICE


def _filter_markdown(get_setting=None) -> Optional[bool]:
    """The plugin setting, or None to let the vendor keep its own default (true).

    Only a real boolean counts: a hand-edited string in config.yaml is not a
    choice, and a failing read must not fail the synthesis. Read per request, so
    a settings change lands on the next call without restarting.
    """
    if get_setting is None:
        return None
    try:
        value = get_setting(_FILTER_MARKDOWN_SETTING)
    except Exception:  # never raise out of a settings read
        return None
    return value if isinstance(value, bool) else None


def _api_key() -> str:
    """The DeepSeek key through Hermes' config-aware, profile-scoped env helper."""
    return get_provider_env("DEEPSEEK_API_KEY")


def _missing_key_error() -> str:
    return (
        "DEEPSEEK_API_KEY is not set. Create a key at "
        "https://platform.deepseek.com/api_keys and add it to ~/.hermes/.env "
        "(or export it), then set tts.provider: deepseek and retry."
    )


def _headers(vendor_format: str) -> dict:
    key = _api_key()
    if not key:
        raise RuntimeError(_missing_key_error())
    return {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Accept": "audio/wav" if vendor_format == _VENDOR_FORMAT else "audio/pcm",
    }


def _payload(text: str, voice_id: str, vendor_format: str,
             filter_markdown: Optional[bool]) -> dict:
    payload: dict = {"text": text, "voice_id": voice_id, "format": vendor_format}
    if filter_markdown is not None:
        payload["filter_markdown"] = filter_markdown
    return payload


def _backoff_seconds(attempt: int) -> float:
    """Delay before attempt *attempt* + 1, with jitter so retries do not sync up."""
    base = _RETRY_BACKOFF_S[min(attempt, _RETRY_LIMIT - 1)]
    return base + (0.0 if _uniform is None else _uniform(0.0, _RETRY_JITTER_S))


def _content_length(response: httpx.Response) -> Optional[int]:
    """The declared body size, or None for a chunked response. Sanity-bounded."""
    raw = response.headers.get("content-length")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if 0 < value <= _CONTENT_LENGTH_MAX else None


def _error_detail(response: httpx.Response) -> str:
    """A short, single-line vendor message from an error body — never the key.

    The body is read through a hard 4 KiB window: an error response is not a
    trusted size, and a proxy serving a huge HTML page must not become a memory
    problem. JSON ``error.message`` is preferred; anything else is used
    verbatim, minus control characters.
    """
    raw = bytearray()
    try:
        for chunk in response.iter_bytes():
            raw.extend(chunk)
            if len(raw) >= _ERROR_BODY_CAP:
                break
    except Exception:  # a broken error body must not mask the status
        return ""
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        return ""
    message: Any = None
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            message = error.get("message")
        elif isinstance(error, str):
            message = error
        if not message:
            message = data.get("message")
    if not isinstance(message, str) or not message.strip():
        message = text
    return _CONTROL_RE.sub(" ", message).strip()[:_DETAIL_CAP]


def _status_message(status: int, detail: str) -> str:
    """Map a non-200 status to a message that says what to do about it."""
    if status == 400:
        base = ("DeepSeek TTS rejected the text (HTTP 400): the endpoint returns 400 when "
                "there is no readable text or the text did not pass content review.")
    elif status in (401, 403):
        base = ("DeepSeek TTS authentication failed (HTTP %s): check DEEPSEEK_API_KEY at "
                "https://platform.deepseek.com/api_keys." % status)
    elif status == 402:
        base = "DeepSeek TTS needs a top-up (HTTP 402): the DeepSeek account has no balance left."
    elif status == 429:
        base = ("DeepSeek TTS is rate-limited (HTTP 429): DeepSeek allows at most 50 requests "
                "in progress per account; retry shortly.")
    elif status == 503:
        base = "DeepSeek TTS is busy (HTTP 503): the service asked for a retry later."
    elif status == 504:
        base = ("DeepSeek TTS synthesis timed out (HTTP 504): retry, or send shorter text "
                "(a request may carry at most 10,000 characters).")
    else:
        base = "DeepSeek TTS failed (HTTP %s)." % status
    detail = _CONTROL_RE.sub(" ", detail).strip() if detail else ""
    return f"{base} {detail}".strip() if detail else base


class _AudioStream:
    """One open 200 response, plus the metadata a writer needs to spot a cutoff.

    ``content_length`` is the only reliable truncation signal: a chunked response
    (no Content-Length) can only be trusted to end cleanly, while a declared
    length that the body does not reach is exactly the vendor's "cut off after
    the audio started" case.
    """

    def __init__(self, client: httpx.Client, context: Any, response: httpx.Response):
        self._client = client
        self._context = context
        self._response = response
        self.content_length = _content_length(response)

    def iter_bytes(self) -> Iterator[bytes]:
        yield from self._response.iter_bytes(chunk_size=64 * 1024)

    def close(self) -> None:
        """Close the response and the client, swallowing cleanup failures."""
        try:
            self._context.__exit__(None, None, None)
        except Exception:  # cleanup must not mask the real error
            logger.debug("DeepSeek TTS response close failed", exc_info=True)
        finally:
            self._client.close()


@contextmanager
def _open_audio(text: str, voice_id: str, vendor_format: str,
                filter_markdown: Optional[bool]) -> Iterator[_AudioStream]:
    """POST the synthesis and yield the open 200 stream; retry 429/503 before audio.

    Retries happen only while no audio has been read (the request never
    returned 200), so a retry cannot duplicate part of a spoken reply. Every
    attempt uses its own client: a retry after a transport failure must not
    reuse a connection the failure left in an unknown state.
    """
    body = _encode(_payload(text, voice_id, vendor_format, filter_markdown))
    # Resolved once, before any client exists: a missing key raises here with no
    # connection to leak, and a retry reuses the same validated header set.
    headers = _headers(vendor_format)
    attempt = 0
    while True:
        client = httpx.Client(timeout=_TIMEOUT, follow_redirects=False)
        try:
            context = client.stream("POST", _TTS_URL, headers=headers, content=body)
            response = context.__enter__()
        except (httpx.HTTPError, OSError) as exc:
            client.close()
            if attempt < _RETRY_LIMIT:
                logger.warning("DeepSeek TTS connection error, retry %d/%d", attempt + 1, _RETRY_LIMIT)
                _sleep(_backoff_seconds(attempt))
                attempt += 1
                continue
            raise RuntimeError(f"DeepSeek TTS request failed: {exc}") from exc
        if response.status_code == 200:
            stream = _AudioStream(client, context, response)
            try:
                yield stream
            finally:
                stream.close()
            return
        detail = _error_detail(response)
        try:
            context.__exit__(None, None, None)
        finally:
            client.close()
        if response.status_code in _RETRYABLE_STATUS and attempt < _RETRY_LIMIT:
            logger.warning(
                "DeepSeek TTS HTTP %s, retry %d/%d",
                response.status_code, attempt + 1, _RETRY_LIMIT,
            )
            _sleep(_backoff_seconds(attempt))
            attempt += 1
            continue
        raise RuntimeError(_status_message(response.status_code, detail))


def _repair_wav_sizes(path: str) -> None:
    """Back-fill the sizes a streamed WAV leaves at 0xFFFFFFFF.

    A streamed response has no length when the headers are written, so the
    vendor sends the sentinel in both the RIFF and the data chunk size. The
    file itself is fine: the bytes are the real audio. Only the declarations
    are wrong. Patch each sentinel field to the bytes actually on disk and
    leave a well-formed header untouched - a future vendor fix must not be
    rewritten.

    The chunk table is walked rather than assuming the canonical 44-byte
    layout, so a LIST/fact chunk before data is handled. A header larger than
    _WAV_SCAN_BYTES is left alone rather than guessed at; this endpoint's
    header is 44 bytes.
    """
    total = os.path.getsize(path)
    with open(path, "r+b") as handle:
        head = handle.read(min(total, _WAV_SCAN_BYTES))
        if len(head) < _WAV_HEADER or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return
        offset = 12
        data_offset = None
        data_size = None
        while offset + 8 <= len(head):
            chunk_id = head[offset:offset + 4]
            size = struct.unpack("<I", head[offset + 4:offset + 8])[0]
            if chunk_id == b"data":
                data_offset, data_size = offset, size
                break
            offset += 8 + size + (size & 1)  # chunks are word-aligned
        if data_offset is None:
            return
        payload = total - (data_offset + 8)
        if payload <= 0:
            return
        riff_size = struct.unpack("<I", head[4:8])[0]
        if riff_size == _WAV_SENTINEL:
            handle.seek(4)
            handle.write(struct.pack("<I", total - 8))
        if data_size == _WAV_SENTINEL:
            handle.seek(data_offset + 4)
            handle.write(struct.pack("<I", payload))


def _write_wav(audio: _AudioStream, output_path: str) -> str:
    """Stream *audio* into *output_path* atomically, rejecting a truncated body.

    The destination is replaced only after the whole body arrived, so a failed
    attempt can neither truncate nor corrupt a file a previous call wrote. A WAV
    must start with RIFF/WAVE: a proxy's HTML error page or a vendor change
    would otherwise be delivered as a 0-second voice note.
    """
    directory = os.path.dirname(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    temporary = f"{output_path}.part-{uuid.uuid4().hex}"
    written = 0
    head = b""
    try:
        with open(temporary, "wb") as handle:
            chunks = audio.iter_bytes()
            while True:
                try:
                    chunk = next(chunks)
                except StopIteration:
                    break
                except (httpx.HTTPError, OSError) as exc:
                    raise RuntimeError(
                        f"DeepSeek TTS response ended early after {written:,} bytes: {exc}"
                    ) from exc
                if not chunk:
                    continue
                if len(head) < _WAV_HEADER:
                    head += chunk[:_WAV_HEADER - len(head)]
                handle.write(chunk)
                written += len(chunk)
        if written == 0:
            raise RuntimeError("DeepSeek TTS returned no audio")
        if audio.content_length is not None and written != audio.content_length:
            raise RuntimeError(
                f"DeepSeek TTS response ended early ({written:,} of "
                f"{audio.content_length:,} bytes); treat it as a failed synthesis"
            )
        if not (head[:4] == b"RIFF" and head[8:12] == b"WAVE"):
            raise RuntimeError(
                f"DeepSeek TTS returned non-WAV audio (first bytes {head[:12]!r})"
            )
        _repair_wav_sizes(temporary)
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError:
                logger.debug("could not remove %s", temporary, exc_info=True)
    return output_path


def _wav_path(output_path: str) -> str:
    """*output_path* with a .wav suffix (the format this provider always writes)."""
    root, extension = os.path.splitext(output_path)
    if extension.lower() == f".{_VENDOR_FORMAT}":
        return output_path
    return f"{root}.{_VENDOR_FORMAT}" if extension else f"{output_path}.{_VENDOR_FORMAT}"


class DeepSeekTTS(TTSProvider):
    """Hermes TTS backend for DeepSeek's Text to Speech API.

    Availability is the key alone (no network call: Hermes paints the picker on
    every ``hermes tools``). ``voice_compatible`` is on because a WAV is exactly
    what the gateway's ffmpeg step converts for a voice bubble; ``streams_pcm``
    is on because the API streams raw 16-bit mono PCM at 24 kHz, which lets
    voice mode start speaking on the first sentence.
    """

    streams_pcm = True
    stream_sample_rate = _STREAM_SAMPLE_RATE

    def __init__(self, get_setting=None):
        self._get_setting = get_setting

    @property
    def name(self) -> str:
        return "deepseek"

    @property
    def display_name(self) -> str:
        return "DeepSeek TTS"

    @property
    def voice_compatible(self) -> bool:
        return True

    def is_available(self) -> bool:
        """True when a key resolves. Never raises, never touches the network."""
        try:
            return bool(_api_key())
        except Exception:  # a scoped miss is "unavailable", not a traceback
            return False

    def list_voices(self) -> list:
        return [dict(voice) for voice in _VOICES.values()]

    def get_setup_schema(self) -> dict:
        return {
            "name": self.display_name,
            "badge": "paid · per-character",
            "tag": ("Text to Speech via DeepSeek, billed per 10,000 characters; "
                    "stella and tide, ten languages detected from the text."),
            "env_vars": [
                {
                    "key": "DEEPSEEK_API_KEY",
                    "prompt": "DeepSeek API key",
                    "url": "https://platform.deepseek.com/api_keys",
                }
            ],
        }

    def synthesize(
        self, text: str, output_path: str, *, voice: Optional[str] = None,
        model: Optional[str] = None, speed: Optional[float] = None,
        format: str = "mp3", **extra: Any,
    ) -> str:
        """Read *text* aloud into a WAV beside *output_path* and return that path.

        DeepSeek has no compressed container, so every requested *format* lands
        as WAV (the closest lossless equivalent) and the returned path carries
        .wav — Hermes uses the returned path, so the caller's .mp3 name is not
        left pointing at a WAV. *model* and *speed* are accepted and ignored:
        the API has no model selector and no speed control.
        """
        if not self.is_available():
            raise RuntimeError(_missing_key_error())
        prepared = _prepare_text(text)
        destination = _wav_path(os.fspath(output_path))
        with _open_audio(prepared, _voice_id(voice), _VENDOR_FORMAT,
                         _filter_markdown(self._get_setting)) as audio:
            return _write_wav(audio, destination)

    def stream(self, text: str, *, voice: Optional[str] = None,
               model: Optional[str] = None, format: str = "opus",
               **extra: Any) -> Iterator[bytes]:
        """Stream raw PCM for Hermes' voice path (``format="pcm"`` only).

        Yields what the vendor sends — signed 16-bit little-endian mono at
        ``stream_sample_rate`` — without buffering the response, so the first
        sentence is audible before synthesis finishes. Hermes may call this
        concurrently for up to three sentences, and nothing here is shared
        between calls, so that is safe. Any other *format* is refused rather
        than mislabelled: the sync ``synthesize()`` path writes WAV.
        """
        requested = str(format).strip().lower()
        if requested != _VENDOR_STREAM_FORMAT:
            raise NotImplementedError(
                f"DeepSeek TTS streams raw PCM only (format='pcm'); "
                f"asked for {requested!r}. Use synthesize() for audio files."
            )
        if not self.is_available():
            raise RuntimeError(_missing_key_error())
        prepared = _prepare_text(text)
        with _open_audio(prepared, _voice_id(voice), _VENDOR_STREAM_FORMAT,
                         _filter_markdown(self._get_setting)) as audio:
            yield from audio.iter_bytes()


def register(ctx) -> None:
    # The settings surface (plugins.entries.<id>.settings) is what makes
    # filter_markdown live: the reader is called per request, and Hermes' config
    # cache is file-signature keyed, so a change lands without a restart. The
    # manifest declares requires_hermes >=0.22.0, so a supported host has this
    # surface; the code still tolerates its absence for direct imports and the
    # validation probe.
    reader = getattr(ctx, "get_config", None)
    get_setting = (lambda key: reader(key, default=None)) if callable(reader) else None
    ctx.register_tts_provider(DeepSeekTTS(get_setting))
