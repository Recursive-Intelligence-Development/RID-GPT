# RID-GPT website

The website in `web/` is a static, responsive interface. **Local browser inference is the default**: the browser loads a public `.ridgpt` artifact and executes the model on-device. GitHub Pages serves only the static application and public model files; it does not host inference.

An optional **Connect personal endpoint** mode is available for a user's dedicated remote API. It is separate from local inference and requires server-side bearer-token authentication.

## Design and product principles

The interface follows the AVDC v2.0 design checklist:
- A clear RID-GPT identity, distinct from generic chat-product templates.
- Editorial hierarchy and restrained technical visual language.
- Project details that describe the actual implementation and its current status.
- No fabricated model capabilities, hosted inference, testimonials, or performance claims.
- Meaningful controls, visible local/remote mode state, and clear separation between local execution and remote inference.
- Keyboard access, visible focus, responsive layouts, and reduced-motion support.

The landing page identifies RID-GPT as an implementation in development, built with RIDPy. Suggested prompts are starting points only. Output quality depends on the selected checkpoint; the compact Alice baseline is not a general-purpose assistant.

## Local browser inference

The client provides:
- Loading a `.ridgpt` file from the user's device.
- Downloading a public model artifact over HTTPS with progress and cancellation.
- Artifact validation before model initialization.
- A Cache API model store with an explicit clear-model control.
- A service worker that caches only the static application shell for offline access.
- Local conversation state held in page memory, with an explicit clear-history action.
- A JavaScript float64 CPU reference runtime.
- A hybrid WebGPU runtime (float32 linear projections; CPU attention and layer normalization). WebGPU is selected only after load-time logit and two-step generation parity checks; failures fall back to CPU.
- No remote inference fallback in local mode and no prompt-bearing requests to the static host.

WebGPU hardware-wide qualification and performance benchmarking remain outstanding. WASM is not implemented. Browser cache persistence is subject to storage eviction. The first application/model downloads contact the static hosting provider and may expose ordinary request metadata.

## Optional personal endpoint mode

The client sends prompts and recent conversation history to the selected endpoint only after the user explicitly switches to remote mode. The browser keeps the bearer token in memory only; it stores the non-secret endpoint URL in local storage. Switching back to local mode clears the token, and reloading the page requires re-authentication.

The included FastAPI service is a **single-user dedicated endpoint**, not a shared multi-user service. It requires:
- `RID_GPT_API_TOKEN`: a strong bearer secret of at least 32 characters.
- `RID_GPT_ALLOWED_ORIGINS`: a comma-separated allowlist of exact website origins; wildcard CORS is not enabled by default.
- HTTPS at the public endpoint (HTTP is allowed only for localhost development).

The API requires the bearer token on both `GET /health` and `POST /api/chat`. A unique URL alone is never authentication. Do not place credentials in URLs. For shared multi-user hosting, add a real identity/session system and per-user data isolation rather than reusing one shared bearer token.

## Run the personal inference API

Install the API dependencies:

```bash
python -m pip install -r server/requirements.txt
```

Configure a dedicated endpoint:

```bash
export RID_GPT_CHECKPOINT="$PWD/artifacts/model.json"
export RID_GPT_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export RID_GPT_ALLOWED_ORIGINS="https://recursive-intelligence-development.github.io"
uvicorn server.rid_gpt_api:app --host 0.0.0.0 --port 8000
```

Keep the token secret and provide it to the intended user through a secure channel. The API does not persist conversation history. Put the API behind HTTPS and apply request limits at the hosting layer.

## GitHub Pages

The `Deploy RID-GPT website` workflow publishes the static contents of `web/`. The repository's Pages source must be set to **GitHub Actions**. Deployment triggers and allowed branches are controlled by `.github/workflows/pages.yml` and the `github-pages` environment's deployment-branch policy; a successful workflow run is required before treating a change as published.

## Website checks

The Python test suite validates unique page IDs, JavaScript-to-HTML element references, local asset paths, the absence of inline event handlers, safe text rendering, local-mode defaults, remote-token non-persistence, and model/history controls. CI checks syntax for the app, service worker, CPU runtime, WebGPU backend, and Node parity harness.
