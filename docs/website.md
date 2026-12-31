# RID-GPT website

The website in `web/` is a static, responsive interface for a separately hosted RID-GPT inference API. GitHub Pages serves the interface; it does not host or execute the language model.

## Design and product principles

The interface follows the AVDC v2.0 design checklist:
- A clear RID-GPT identity, distinct from generic chat-product templates.
- Editorial hierarchy and restrained technical visual language.
- Project details that describe the actual implementation and its current status.
- No fabricated model capabilities, hosted inference, testimonials, or performance claims.
- Meaningful controls, visible connection state, and clear separation between the interface and inference service.
- Keyboard access, visible focus, responsive layouts, and reduced-motion support.

The landing page identifies RID-GPT as an implementation in development, built with RIDPy. Suggested prompts are starting points only; generated responses depend on the checkpoint loaded by the configured API.

## Interface behavior

The client provides:
- A responsive landing screen and suggested prompt starters.
- A configurable RID-GPT API endpoint.
- A health indicator that distinguishes an unreachable API from an API with no loaded checkpoint.
- Conversation history sent with each request, bounded to the latest six turns.
- Keyboard-friendly message composition (Enter to send, Shift+Enter for a newline).
- Keyboard-submittable connection settings, Escape-to-close behavior, and announced connection status.
- Stale health-check protection so an older request cannot overwrite the latest connection state.
- Safe text rendering; model output is inserted as text, never interpreted as HTML.

The endpoint is saved in browser local storage. The interface accepts HTTPS URLs and HTTP only for localhost development. Do not place private API credentials in browser-side code. The client uses `textContent` for model output and does not interpret model responses as HTML.

## GitHub Pages

The `Deploy RID-GPT website` workflow publishes the static contents of `web/`. The repository's Pages source must be set to **GitHub Actions**. Deployment triggers and allowed branches are controlled by `.github/workflows/pages.yml` and the `github-pages` environment's deployment-branch policy; a successful workflow run is required before treating a change as published.

## Run the inference API

Install RID-GPT and the API dependencies:

```bash
python -m pip install .
python -m pip install -r server/requirements.txt
```

Set `RID_GPT_CHECKPOINT` to a trained checkpoint JSON file and configure CORS for the exact Pages origin:

```bash
export RID_GPT_CHECKPOINT="$PWD/artifacts/alice-baseline.json"
export RID_GPT_ALLOWED_ORIGINS="https://YOUR-ACCOUNT.github.io"
uvicorn server.rid_gpt_api:app --host 0.0.0.0 --port 8000
```

The API exposes `GET /health` and `POST /api/chat`. The browser sends recent conversation turns with each request; the API does not persist conversation history. CORS is deny-by-default until `RID_GPT_ALLOWED_ORIGINS` is explicitly configured. The API does not include authentication or rate limiting: keep it on localhost/private networking, or put it behind an authenticated reverse proxy with quotas before any public exposure. Use HTTPS and restrict CORS to the exact website origin.

## Model capability

The Alice-trained byte-level checkpoint is a training baseline, not a general-purpose assistant. The interface must not imply capabilities that have not been demonstrated. The API returns RID-GPT model output and does not silently substitute another model provider.

## Website checks

The Python test suite validates unique page IDs, JavaScript-to-HTML element references, local asset paths, the absence of inline event handlers, safe text rendering, and keyboard access to connection settings. CI also runs `node --check web/app.js`.
