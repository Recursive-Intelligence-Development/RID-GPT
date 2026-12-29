# RID-GPT website

The website in `web/` is a static, responsive chat client. GitHub Pages serves the HTML, CSS and JavaScript; it does not run the language model. A separate host must run the RID-GPT inference API and keep the checkpoint on the server.

## Interface

The dark responsive interface provides:
- A conversation landing screen with prompt starters.
- A configurable RID-GPT API endpoint.
- A health indicator that distinguishes an unreachable API from an API with no loaded checkpoint.
- Conversation history sent with each request, bounded to the latest six turns.
- Keyboard-friendly message composition (Enter to send, Shift+Enter for a newline).
- Keyboard-submittable connection settings, Escape-to-close behavior, and announced connection status.
- Stale health-check protection so an older request cannot overwrite the latest connection state.
- Safe text rendering; model output is inserted as text, never interpreted as HTML.

The endpoint is saved in browser local storage. The interface accepts HTTPS URLs and HTTP only for localhost development. Do not place private API credentials in browser-side code. The client uses `textContent` for model output; it does not interpret model responses as HTML.

## GitHub Pages

The `Deploy RID-GPT website` workflow publishes `web/` when changes reach `main`. In repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions**. The deployment workflow is restricted to the main branch; changes on feature branches do not publish the site.

## Run the inference API

Install the API dependencies:

```bash
python -m pip install -r server/requirements.txt
```

Set `RID_GPT_CHECKPOINT` to a trained checkpoint JSON file and configure CORS for the exact Pages origin:

```bash
export RID_GPT_CHECKPOINT="$PWD/artifacts/alice-baseline.json"
export RID_GPT_ALLOWED_ORIGINS="https://YOUR-ACCOUNT.github.io"
uvicorn server.rid_gpt_api:app --host 0.0.0.0 --port 8000
```

The API exposes `GET /health` and `POST /api/chat`. The browser sends recent conversation turns with each request; the API does not persist conversation history. Use HTTPS, restrict CORS to the actual website origin, and apply request limits at the hosting layer.

## Model capability

The Alice-trained byte-level checkpoint is a training baseline, not a general-purpose assistant. The interface must not imply that it has capabilities that have not been demonstrated. The API returns RID-GPT model output and does not silently substitute another model provider.

## Website checks

The Python test suite validates unique page IDs, JavaScript-to-HTML element references, local asset paths, the absence of inline event handlers, safe text rendering, and keyboard access to connection settings. CI also runs `node --check web/app.js`.
