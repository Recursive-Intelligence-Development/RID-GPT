# RID-GPT client-side inference architecture

Status: implementation specification for `feat/client-side-browser-inference`.

## Product decision

RID-GPT inference runs entirely in the user's browser. The application must not require, configure, contact, or fall back to a hosted inference API. GitHub Pages serves only static application assets and public model artifacts. Model execution, prompt processing, tokenization, generation, and conversation state remain on the user's device.

This architecture removes the need for an always-on inference host and avoids provider-side inference quotas. It does not promise unlimited compute: generation speed, memory, battery use, and model size are bounded by the user's hardware and browser.

## Runtime

- First implementation milestone: a JavaScript float64 reference runtime, used to establish correctness and Python parity.
- Hybrid acceleration implementation: WebGPU compute shaders execute linear projections in float32; causal attention and layer normalization currently remain on the CPU reference path. The website runs load-time parity checks before selecting this backend and falls back to CPU on unsupported devices, initialization failures, or parity failures. This hybrid path is implemented but still requires real-browser/GPU hardware qualification and performance measurement.
- Compatibility backend: WebAssembly only when a concrete, tested implementation is available.
- No hidden remote inference fallback when a local runtime is unavailable.
- The user can see which local runtime is active and whether the model is loading, ready, generating, or unavailable.
- Model loading is explicit and cancellable; show artifact size and storage requirements before download.
- Cache public model artifacts locally using an appropriate browser cache/IndexedDB strategy. Provide a clear way to clear downloaded model data and local conversation data.
- Support offline inference after all required application and model assets have been cached, subject to browser storage eviction and runtime support.

## Model artifact and numerical compatibility

Do not attempt to execute Python or RIDPy directly in the browser. Export a versioned, documented RID-GPT inference artifact from a qualified Python checkpoint. The initial `.ridgpt` v1 artifact uses an eight-byte magic value, a little-endian header length, canonical UTF-8 JSON metadata, and contiguous little-endian float64 tensor payloads. Metadata records the architecture, model configuration, byte-tokenizer fingerprint, named tensor shapes, offsets, lengths, and SHA-256 checksums.

The artifact must contain:
- Model architecture/configuration and format version.
- All inference weights in a documented, deterministic tensor layout and numeric dtype.
- Tokenizer algorithm, vocabulary/merge data, special-token definitions, and fingerprint.
- Per-section sizes and SHA-256 checksums.
- Explicit context-length and generation limits.

The browser runtime must reject unsupported versions, invalid shapes, mismatched tokenizer/model vocabulary, truncated data, and checksum failures. Never silently reinterpret a checkpoint.

Implement the browser operators to match the actual RID-GPT/RIDPy architecture. The first CPU reference runtime supports the current byte-tokenizer Transformer only. Establish Python-vs-browser numerical parity using fixed token inputs and logits before enabling generation. Do not claim WebGPU acceleration or parity based only on plausible-looking text. The current CPU parity harness compares four deterministic token fixtures (including a single-token input, byte-boundary values, and a full-context input), checks every returned logit with a relative/absolute tolerance of `1e-8 * max(1, abs(reference))`, and checks three-step greedy generation. It also verifies deterministic byte-identical exports, UTF-8 round trips, invalid token rejection, malformed header rejection, and payload-checksum rejection. These tests establish the current CPU reference contract; they do not qualify WebGPU.

Keep the existing JSON V1/V2 checkpoints loadable by Python. Add an explicit export command for the browser artifact; do not replace or mutate source checkpoints. New tokenizer-aware checkpoints must include their tokenizer so the exported browser artifact is self-contained.

## Privacy and data handling

- User prompts and generated text are processed locally and are never sent to a RID-GPT inference server.
- Conversation history is local to the browser profile. Make persistence opt-in and provide a clear delete-conversation action.
- Do not add analytics, telemetry, remote logging, crash-report uploads, third-party AI APIs, or prompt-bearing network requests.
- Do not include prompt text in URLs, query strings, referrers, or diagnostics.
- Model and static-asset downloads are still network requests to the configured static host/CDN. The host may observe ordinary request metadata such as IP address and requested asset; do not describe the whole application as network-free before assets are cached.
- Use a restrictive Content Security Policy and avoid unnecessary third-party scripts. Prefer self-hosted fonts/assets so the page does not contact unrelated providers.
- Clearly document browser storage behavior and that browser extensions, compromised devices, shared profiles, and OS-level monitoring are outside the application's privacy guarantees.

## Interface changes

Replace API endpoint settings and health checks with:
- Local runtime capability status.
- Model download/load progress, cancellation, and retry.
- Model artifact identity, version, size, and checksum verification.
- Runtime selection/status (WebGPU hybrid or JavaScript float64 reference). WASM is not implemented.
- Local storage usage and clear-data controls.
- Offline/online indicator that does not imply an inference server is connected.

Preserve the existing RID-GPT visual identity, responsive behavior, accessibility, keyboard support, safe text rendering, and reduced-motion behavior. Never show an online/model-ready state until local model initialization succeeds.

## Optional personal endpoint connection

The default mode remains browser-local inference. A separate optional **Connect personal endpoint** mode may let a user connect the website to an endpoint they control or have been assigned.

- The website has one canonical public Pages URL; the optional connection screen accepts or preconfigures the user's endpoint URL. The browser keeps the endpoint bearer token in memory only and never persists it.
- A user-specific endpoint URL is not authentication. The endpoint must authenticate each user and authorize access to that user's model/session.
- Never place API keys, bearer tokens, passwords, or other credentials in URL paths, query strings, or fragments.
- Prefer an explicit authorization flow (OAuth Authorization Code with PKCE where available) or a credential entered by the user and held in memory. Persistent credential storage must be opt-in and clearly explained.
- Require HTTPS outside localhost, exact-origin CORS allowlisting, server-side authorization, request limits, and per-user isolation. The included personal API is single-user per endpoint: it requires a strong `RID_GPT_API_TOKEN` (at least 32 characters) on both `/health` and `/api/chat`; deployments must set `RID_GPT_ALLOWED_ORIGINS` to the exact website origin. A shared multi-user deployment needs a separate identity/session system and is not claimed here.
- Label this mode clearly as remote inference: prompts and responses are sent to the selected endpoint. Do not describe it as device-private.
- Do not silently switch from local mode to a personal endpoint when local inference fails.
- The endpoint must be available while the user uses this mode. This option does not remove the hosting/uptime requirement for that endpoint.

This optional mode is separate from the browser artifact exporter and local inference runtime. It must not be enabled by default.

## Security and reliability

- Treat model artifacts as untrusted input; validate metadata, lengths, tensor dimensions, checksums, and allocation budgets before creating GPU buffers.
- Bound prompt length, context, output tokens, and memory allocation.
- Avoid rendering model output as HTML.
- Handle GPU device loss, unsupported features, out-of-memory errors, corrupt cache entries, interrupted downloads, and browser storage eviction without losing the user's unsaved input.
- Do not require account creation or collect personal information.

## Acceptance criteria

1. No frontend request is made to `/health`, `/api/chat`, or any inference endpoint.
2. No inference server, tunnel, API key, or always-on host is needed.
3. Python checkpoint export is deterministic and produces a versioned, checksummed artifact.
4. Tokenizer and model vocabulary are validated as one unit.
5. Browser runtime matches Python logits within a documented tolerance on deterministic fixtures for every supported operator and model configuration.
6. Greedy generation matches Python for fixed fixtures when numerical tolerance does not change argmax; any unavoidable backend divergence is documented and tested.
7. The hybrid WebGPU backend is selected only after device initialization and load-time parity checks; unsupported or failed WebGPU initialization falls back to the CPU reference. Hardware-wide numerical qualification and performance benchmarks remain required. WASM is not implemented.
8. Prompts and responses are absent from network requests, telemetry, and remote logs.
9. A user can clear local conversations and cached model assets.
10. Offline generation works after the required assets are cached, on supported browsers.
11. CI tests artifact validation, runtime behavior, privacy/network boundaries, accessibility, and JavaScript syntax.
12. Existing Python CLI, training, checkpoint, and RIDPy dependency behavior remain intact.

## Non-goals

- No paid or free-tier cloud inference provider.
- No hosted Python API, serverless inference endpoint, or tunnel.
- No claim of unlimited device compute or universal browser compatibility.
- No fallback to an external model when local inference is unavailable.
- No migration that breaks legacy Python checkpoint compatibility.


## Current implementation status

The exporter and CPU reference are qualified by CI fixtures covering deterministic export, four token sequences, per-logit tolerance, greedy generation, Unicode byte round trips, invalid token IDs, invalid header lengths, and payload corruption. The tolerance is `1e-8 * max(1, abs(reference_logit))`.

The WebGPU backend is hybrid: GPU float32 linear projections with CPU float64 causal attention and layer normalization. The page compares CPU and GPU logits on three small inputs and checks the final-position argmax before selecting WebGPU. This is a defensive runtime gate, not a substitute for hardware-backed browser testing. GPU f32 may produce different results from the CPU f64 reference; the website falls back to CPU when the sampled gate fails.

The service worker caches only the static application shell. Public model artifacts are stored separately in the browser Cache API and can be cleared from the interface. Conversation history is kept in page memory only and is cleared by starting a new session or using the explicit clear-history control. Browser storage eviction may remove cached models; the UI must not imply guaranteed persistence.

For an optional single-user personal API, configure a strong bearer token and exact website origin before starting the server:

```bash
export RID_GPT_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export RID_GPT_ALLOWED_ORIGINS="https://recursive-intelligence-development.github.io"
export RID_GPT_CHECKPOINT="artifacts/model.json"
uvicorn rid_gpt_api:app --host 0.0.0.0 --port 8000
```

The endpoint requires the bearer token on health and chat requests. The browser asks for the token when switching to remote mode, keeps it in memory, and clears it when switching back to local mode or reloading the page. The endpoint operator must protect the token and serve the API over HTTPS. This single-token service is intended for one user's dedicated endpoint, not a shared multi-user service.
