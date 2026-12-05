# AGENTS.md

Hermes Agent plugin: registers the `deepseek` text-to-speech provider, so the
`text_to_speech` tool, the streaming voice path and read-aloud speak through
DeepSeek's TTS API (`POST api.deepseek.com/v1/tools/tts`). Single-file plugin.
Nothing here is loaded outside Hermes; the tests load it directly.

## Commands

```bash
# no-Hypothesis tier (stdlib unittest + httpx; no key, no network, no billing) - must pass
python -m unittest discover -s tests

# full tier, adding the Hypothesis property tests (CI sets REQUIRE_HYPOTHESIS=1
# so a broken import cannot silently reduce this to the zero-dep tier)
uv venv .venv-dev
uv pip install --python .venv-dev/bin/python -r requirements-dev.txt
.venv-dev/bin/python -m unittest discover -s tests
```

Run both before declaring any change done. The suite is offline by construction - a
loopback mock server stands in for the vendor and `DEEPSEEK_BASE_URL` is what points
at it. Never aim the tests at the real API; nothing in `tests/` should ever need a key.
The tier is "no Hypothesis", not "no dependencies": the plugin imports `httpx`, which
Hermes ships.

Then the tier that proves the plugin fits Hermes (neither unittest tier can):

```bash
# needs a Python with Hermes' dependencies - the Hermes venv, not the dev venv
<hermes-venv>/bin/python tests/dstts-integration.py --hermes-source <hermes-checkout>
```

`--hermes-source` is auto-detected from `$HERMES_SOURCE`, `~/.hermes/hermes-agent`,
`/opt/hermes` and `./.work/hermes-agent`. It imports the real `tools.tts_tool` and
`tools.tts_streaming`, registers the plugin through a PluginContext-shaped object, and
drives the real dispatcher against a loopback mock: provider resolution, the
`tts.voice` / format / setting each request carries, the success envelope and `MEDIA`
tag, chunk splitting, the PCM streaming route, and the error envelope on a vendor 400 and
a missing key. It registers through `agent.tts_registry.register_provider` rather than
`hermes plugins install` because this repository has no published install record: the
install path is a separate gate, below.

`hermes plugins validate .` on a working tree that carries `.venv-dev/` fails its
security scan on the virtualenv, not on the plugin. Validate a clean export
(`git archive HEAD | tar -x -C <dir>`) or the catalog install path. The capability probe
needs the Hermes source on `PYTHONPATH` (or `--install-deps`). On a machine where the
`hermes` launcher cannot write the install state, the same checks run through
`hermes_cli.plugin_validate.validate_plugin_dir(Path("."))` with the Hermes source on
`PYTHONPATH`.

And once, before a release pin - the only run that touches the vendor, and the only one
that costs money (about $0.0055 for the 123-character sample):
`python tests/dstts-live-accept.py --spend --keep`. It needs a real key and refuses to run
while `DEEPSEEK_BASE_URL` is set, so a leftover loopback export cannot make a "live" run
fake. Never wire it into CI.

## Invariants - these are pinned by tests

- The registered provider name is `deepseek`; it is **not** one of Hermes' built-in TTS
  names (`edge, elevenlabs, openai, minimax, xai, mistral, gemini, neutts, kittentts,
  piper, deepinfra`), because a collision makes the registry silently ignore the plugin.
  The plugin/package name is `deepseek-tts`; the two names are deliberate.
- `register(ctx)` calls `ctx.register_tts_provider(DeepSeekTTS(get_setting))` where
  `get_setting` is `ctx.get_config` when the host has it and `None` otherwise. A host
  without a settings surface, a failing read, and a non-boolean value all mean "let the
  vendor keep its default" - never an exception out of `synthesize()`. The reader is
  called per request, so a settings change lands on the next reply without a restart.
- `synthesize()` **always** requests `wav` and returns a path ending in `.wav`, even
  when Hermes asked for `mp3`/`ogg`/`opus`/`flac`: the vendor has no compressed
  container and Hermes uses the returned path. `model` and `speed` are accepted and
  ignored; unknown `**extra` kwargs are ignored.
- The destination is written to a `.part-<uuid>` beside it and `os.replace`d only after
  the whole body arrived, passed the `Content-Length` comparison when one was declared,
  and started with `RIFF`/`WAVE`. A failed attempt leaves an existing destination
  untouched and no `.part-` file behind. A 200 with zero bytes is a failure.
- `_write_wav` back-fills the two size fields a streamed WAV leaves at
  `0xFFFFFFFF`: the chunk table is walked (no hard-coded 44), each field is patched
  only when it is the sentinel (RIFF to `total - 8`, data to
  `total - (data_offset + 8)`), and a well-formed header is left byte-identical.
  A repair failure raises, and the `.part-` cleanup means no half-patched
  destination survives.
- The request body is compact UTF-8 JSON with exactly `{text, voice_id, format}` plus
  `filter_markdown` when the setting holds a real boolean. Text is stripped, internal
  newlines are preserved, and unpaired surrogates become U+FFFD before encoding.
- The clamp keeps both vendor caps: at most **10,000 billed characters** (a CJK character
  costs 2, everything else 1) and at most a **64 KiB** encoded body, measured after JSON
  escaping. It cuts a prefix, prefers a word boundary when that keeps at least three
  quarters of the window, and logs exactly one warning naming the original and clamped
  counts. Text inside the caps is never rewritten. Hermes' `text_to_speech` already
  chunks at 4,000 characters, so the clamp is a guard for direct callers and for a home
  that raised `tts.deepseek.max_text_length`.
- `tts.voice` is trimmed and lower-cased; `stella` and `tide` are the only accepted
  ids, and anything else falls back to `stella` with one warning instead of a billed 400.
  An empty, non-string or `None` voice means the default.
- Error mapping is part of the contract: 400 explains content review and includes the
  vendor's message; 401/403 name `DEEPSEEK_API_KEY` and its URL; 402 says top up; 429
  says 50 requests in progress per account; 503 says busy; 504 says timed out and suggests
  shorter text; any other status is generic. Detail is read through a 4 KiB window, has
  control characters replaced, and is capped at 300 characters. Redirects are refused,
  not followed.
- Only **429** and **503** are retried, exactly twice, 1 s then 2 s, each plus up to 0.25 s
  of jitter, and only before the response returned 200. A 504 is **not** retried (the
  vendor may have billed the synthesis it timed out on), and neither is a 500 or any other
  status. Retry log lines carry the status and the attempt number, never the key.
- `is_available()` is the key alone: no network (Hermes paints the picker on every
  `hermes tools`) and no raise; a profile-scoped secret refusal reads as unavailable.
  A missing key at call time raises before any request is sent, and the message names
  `DEEPSEEK_API_KEY`, its URL and `tts.provider: deepseek`.
- `streams_pcm = True` and `stream_sample_rate = 24000`; `stream(format="pcm")`
  yields the vendor's bytes verbatim, asks for `format: "pcm"` and `Accept: audio/pcm`,
  and holds no shared state (Hermes may stream three sentences concurrently). Any other
  format raises `NotImplementedError` without a request.
- `DEEPSEEK_BASE_URL` is accepted only as the **exact origin**
  `https://api.deepseek.com` (https, no userinfo, port 443/absent, no
  path/query/fragment) or a loopback test host. Everything else - including a value
  `urlsplit` cannot parse - is refused with a warning that names only the scheme/host
  (never the raw value) and the default is used. The guard must never raise at import; the
  bearer key must not be redirectable by an environment variable.
- The manifest declares `kind: backend`, `requires_hermes: ">=0.22.0"` as a **floor**
  (a regression test fails on any `"<"` clause), `DEEPSEEK_API_KEY` as `secret: true`,
  and `filter_markdown` as a `bool` defaulting to `true`. The description states the
  price, the caps and the non-affiliation.

## Vendor assumptions that no mock can pin

- **Language is detected from the text.** There is no language parameter, so the mock can
  only prove the plugin sends none. The live acceptance is one short English sentence;
  listening to it is the only check that the voice actually speaks.
- **Voices are `stella` and `tide`**, with `stella` the default. The ids are in the
  guide; a rename would surface as a vendor 400 on every call.
- **Audio spec** is WAV at 24 kHz mono 16-bit, and raw `pcm` is 16-bit little-endian mono
  at 24 kHz. The live acceptance parses the WAV with `wave` and asserts rate, channels
  and sample width - the mock cannot prove the vendor's container matches its docs.
- **A streamed WAV is unsized.** Both the RIFF and data sizes arrive as
  `0xFFFFFFFF` with no `Content-Length`; ffmpeg rescans and plays it, while a
  header-trusting player reports ~24.8 hours and cannot seek. `wave.getnframes()`
  reads 2147483647 on the raw stream, which is why the acceptance compares frames
  with the bytes on disk.
- **The 30-minute and 10,000-character caps and the 50-in-progress limit** are documented
  numbers, not testable offline. The plugin clamps the character/body caps locally so it
  cannot earn a billed 400 for the one it can control.
- **A response that ends early is a failure.** The guide says so explicitly. Detection
  relies on `Content-Length` when present; a chunked response can only be trusted to end
  cleanly, which is why the WAV magic check exists as a second net.
- **A 504 may or may not have been billed.** That uncertainty is why it is not retried.
- **The error-body shape is not documented.** The plugin prefers JSON `error.message` and
  falls back to the raw text, so both a JSON error and a proxy's HTML page become a
  readable detail rather than an exception.

## Falsification check

Do this when you touch the clamp, sanitiser, WAV validation, retry loop, key path, voice
resolution or base-URL guard. Copy the plugin, neuter one guard, run the suite against the
copy with `DEEPSEEK_PLUGIN_PATH=<copy>`, and confirm it goes **red**. A suite that stays
green against a broken copy proves nothing. Record which copy went red in the commit
message.

Neuterings that must turn the suite red:

- `_clamp_text` -> `return text` (the 10,000-character and 64 KiB tests)
- `_billed_chars` -> `return len(text)` (the Chinese-counts-double test)
- `_utf8_safe` -> `return text` (the lone-surrogate test)
- `_safe_base` -> `return raw` (every base-URL guard test)
- `_voice_id` -> `return str(voice)` (the unknown-voice fallback test)
- `_filter_markdown` -> `return None` (the setting tests)
- `synthesize` writing to `output_path` instead of `_wav_path(...)` (every path test)
- removing the `RIFF`/`WAVE` check (the HTML-200 test)
- `_repair_wav_sizes` -> `return` (the streamed-WAV and chunk-walk tests)
- `_RETRYABLE_STATUS` -> `frozenset()` (the 429/503 retry tests)

## Do not

- **No self-updater, no "check for updates", no remote code fetch.** The Hermes plugin
  catalog pins a full commit SHA so installed code cannot move; a listed plugin may not
  replace its own files. Updates ship as a SHA-bump PR to `NousResearch/hermes-agent`.
- **No new runtime dependency.** Runtime imports are the standard library, the `httpx`
  Hermes already ships, `agent.tts_provider` and `agent.web_search_provider` (both on
  the public allowlist). Test-only extras belong in `requirements-dev.txt` and must stay
  optional (the property tier skips itself when Hypothesis is absent; CI sets
  `REQUIRE_HYPOTHESIS=1` so a missing import fails instead of skipping).
- **No `tools.*` import in the plugin.** It would be flagged as private-core coupling by
  admission and could break on any release.
- **No `__pycache__`, `.pyc`, virtualenvs, audio files or binaries in the commit.**
- Don't weaken the base-URL guard, the caps, the retry policy, the WAV check or the error
  envelope without updating the pinned tests and this file.

## Layout and naming

- `__init__.py` - the entire plugin. `plugin.yaml` - manifest (`kind: backend`,
  `requires_hermes: ">=0.22.0"`, `config_schema.filter_markdown`). `README.md` -
  human-facing docs. `SECURITY.md` - the threat model and reporting route.
- `tests/test_provider.py` - stdlib unit + contract tests against a loopback mock.
  `tests/test_properties.py` - Hypothesis invariants (dev-only tier).
- `tests/dstts-integration.py` - drives the real Hermes dispatcher.
  `tests/dstts-live-accept.py` - the one paid probe. Neither is imported by the plugin.
- `docs/` - brand assets only (`logo.png` 512x512, `banner.png` 1200x600 for the
  catalog card's 2:1 `image` field, `social-preview.png` 1280x640 for GitHub's link
  card). The catalog pins those URLs to the entry's SHA.
- Consumers of the plugin's API: Hermes' `tools/tts_tool.py` (sync dispatch),
  `tools/tts_streaming.py` (PCM streaming) and `agent/tts_registry.py` (registration).
- Human-facing docs live in README.md; the catalog rules this repo must satisfy are in
  `NousResearch/hermes-agent` -> `plugin-catalog/README.md`. Read them before
  proposing a catalog change; review enforces them, not CI here.

## Releasing

Bump `version` in `plugin.yaml`, commit, tag the merged commit, then open a PR to
`NousResearch/hermes-agent` adding or updating `plugin-catalog/deepseek-tts.yaml` with
the new full 40-character commit SHA (tags, branches and short SHAs are rejected). Catalog
card images are pinned to the entry's SHA, so a changed `docs/banner.png` or
`docs/logo.png` needs a new SHA and re-pin too.

**Don't tag per edit.** Docs changes land on `main` and ride the next release; a release
is cut when something must be pinned (a code change or a catalog re-pin). Release titles
are the bare tag (`v1.0.0`), never `deepseek-tts v1.0.0`.
