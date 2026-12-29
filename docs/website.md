# RID-GPT website

The website in `web/` is a static chat client and can be hosted on GitHub Pages. The language model does not run inside GitHub Pages: Pages serves HTML, CSS, and JavaScript only. A separate machine or Python hosting service must run the RID-GPT inference API.

## GitHub Pages

The `Deploy RID-GPT website` workflow publishes `web/` when changes reach `main`. In the repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions**. After the workflow succeeds, GitHub displays the published URL in the Pages settings and workflow deployment.

## Run the inference API

Install RID-GPT and RIDPy using the repository's normal installation instructions. Install API dependencies:

```bash
python -m pip install -r server/requirements.txt
```

Set `RID_GPT_CHECKPOINT` to a trained checkpoint JSON file. Then start the API from the repository root:

```bash
export RID_GPT_CHECKPOINT="$PWD/artifacts/alice-baseline.json"
export RID_GPT_ALLOWED_ORIGINS="https://YOUR-ACCOUNT.github.io"
uvicorn server.rid_gpt_api:app --host 0.0.0.0 --port 8000
```

The API exposes `GET /health` and `POST /api/chat`. The chat endpoint accepts a message and recent conversation turns. The frontend sends conversation history on each request; the API does not store user conversations.

Open the Pages site, choose Settings (gear), and enter the public HTTPS base URL of the API. Do not expose an API key or private checkpoint URL in the browser. For public deployment, use HTTPS, restrict CORS to the exact Pages origin, apply request limits/rate limiting at the hosting layer, and keep the checkpoint on the backend host.

## Model capability note

The current Alice-trained byte-level baseline is a real RID-GPT model and can generate text, but it is not yet a capable general-purpose assistant. The website must not imply otherwise. Better conversational quality requires substantially more suitable training data, tokenizer/model improvements, and measured training/evaluation. The API returns model-generated text and does not silently substitute another model provider.
