# Security policy

## Reporting a vulnerability

Use GitHub's private reporting: **[Report a vulnerability](https://github.com/JasonSwindle/hermes-deepseek-tts/security/advisories/new)**.
Please do not open a public issue for a security problem.

Include what you need to make it reproducible: affected version, Hermes version, the
configuration involved, and the smallest steps that show the problem. **Never send your
API key** - if a secret appears in a log line you want to share, replace it with `***`.

Expect an acknowledgement within a few days; this is a single-maintainer, community project.

## Supported versions

Fixes land on the latest 1.0.x release. The plugin manifest declares
`requires_hermes: ">=0.22.0"`; older Hermes hosts refuse to load it rather than silently
losing the plugin's setting. The plugin is tested against Hermes v0.23.x (the release
current at the time of writing) and the public provider ABC on `main`.

## Scope

In scope for this repository:

- **The API key's handling.** It must be read only through Hermes' provider env helper
  (`agent.web_search_provider.get_provider_env`), never logged, and sent only as an
  `Authorization: Bearer` header to `api.deepseek.com` (or a loopback test host). A
  profile-scoped refusal must become an unavailable/error result, never another profile's
  key and never a traceback.
- **The base-URL override guard.** `DEEPSEEK_BASE_URL` may only name the exact origin
  `https://api.deepseek.com` over https or a loopback test host. Any way to redirect the
  bearer key through configuration is a vulnerability. The refusal warning must not repeat
  a raw value that can carry userinfo.
- **Redirect handling.** The plugin must never follow a 3xx while carrying the key.
- **Hostile responses.** A vendor or proxy response must not turn into code execution,
  file access, unbounded memory use, or a crash that outlives the call: the error body is
  read through a 4 KiB window, detail is control-stripped and capped, a WAV must carry
  `RIFF`/`WAVE`, a short body is a failure, and the destination is replaced atomically
  so a failed attempt cannot corrupt an existing file.
- **Malformed input.** An unpaired surrogate, a non-string text, an empty text or a
  100,000-character text must produce a clean `ValueError`/failure envelope or a clamped
  request - never an exception out of the vendor call and never a request above the caps.

Out of scope here (report to DeepSeek or Hermes instead):

- The vendor's content review, voice quality, or its handling of the text once the request
  is sent. This plugin sends the text you ask it to speak to `api.deepseek.com`; that is
  the point of the plugin, and it is disclosed in the README.
- Hermes' own plugin isolation model, gateway, platform adapters or credential store.
- Billing disputes. The README documents the price and the caps; the vendor's invoice is
  the authority.

## What the plugin does not do

No telemetry, no self-updater, no remote code fetch, no subprocesses, no dynamic imports,
no file I/O outside the output path Hermes hands over, and no write outside the destination
and its `.part-` temporary file.
