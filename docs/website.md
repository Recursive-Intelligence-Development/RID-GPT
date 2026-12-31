# RID-GPT website

The website in `web/` is a static, responsive product and installation landing page. GitHub Pages serves the HTML, styles, logo, and project artwork only. It does not host the model, inference API, or an interactive browser chat client.

## Design and product principles

The page follows the AVDC v2.0 design checklist:
- A clear RID-GPT identity, distinct from generic chat-product templates.
- Editorial hierarchy and restrained technical visual language.
- Project details that describe the actual implementation and its current status.
- No fabricated model capabilities, hosted inference, testimonials, or performance claims.
- Clear installation instructions and an explicit first-release-pending state.
- Keyboard access, visible focus, responsive layouts, and reduced-motion support.

The site presents RID-GPT as a CLI-first language-model project. It does not imply that a hosted model or browser chat is available.

## Website behavior

The page provides:
- Project overview and accurate model capability limitations.
- Linux and Windows installer instructions for the first approved release.
- A visible first-release-pending state until release assets exist.
- Links to the source repository.
- A small external-event-listener script for page interactions and copy controls.

The site does not collect chat messages, store API credentials, or send user content to an inference service.

## GitHub Pages

The `Deploy RID-GPT website` workflow publishes the static contents of `web/`. The repository's Pages source must be set to **GitHub Actions**. Deployment triggers and allowed branches are controlled by `.github/workflows/pages.yml` and the `github-pages` environment's deployment-branch policy. A successful workflow run and a verified public URL are required before treating a change as published.

## Optional local inference API

A separate FastAPI service exists for users who want to run a trained checkpoint on their own machine or private server. It is not wired into the landing page and is not a hosted service.

Install the project and API dependencies:

```bash
python -m pip install .
python -m pip install -r server/requirements.txt
```

Set a trained checkpoint and explicitly allow the required browser origin only if you later build or use a separate client:

```bash
export RID_GPT_CHECKPOINT="$PWD/artifacts/alice-baseline.json"
export RID_GPT_ALLOWED_ORIGINS="https://YOUR-ACCOUNT.github.io"
uvicorn server.rid_gpt_api:app --host 127.0.0.1 --port 8000
```

The API exposes `GET /health` and `POST /api/chat`. It does not persist conversation history. CORS is deny-by-default until `RID_GPT_ALLOWED_ORIGINS` is explicitly configured. The API has no built-in authentication or rate limiting: keep it on localhost/private networking, or put it behind an authenticated reverse proxy with quotas before any public exposure. Use HTTPS for any remote deployment.

## Model capability

The Alice-trained byte-level checkpoint is a training baseline, not a general-purpose assistant. The landing page must not imply capabilities that have not been demonstrated. The API returns RID-GPT model output and does not silently substitute another model provider.

## Website checks

The Python test suite validates unique page IDs, local asset paths, the absence of inline event handlers, accurate first-run messaging, and the absence of the retired browser chat client.
