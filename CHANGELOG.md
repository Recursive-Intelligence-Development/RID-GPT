# Changelog

## 0.1.0 — release candidate

- Add a compact byte-level decoder-only Transformer implemented with RIDPy.
- Add deterministic training, resumable checkpoints with Adam state, and experiment metadata.
- Add fixed-prompt generation evaluation with diversity/repetition diagnostics and a human-review checklist.
- Add bounded Tavily-backed web search and explicit source attribution.
- Add local checkpoint chat that works without web credentials, plus `/help`, `/clear`, `/search`, and `/exit`; web access is user-triggered.
- Add a separate FastAPI inference service and responsive static website.
- Add Linux and Windows installers that verify the release archive using SHA-256 checksums.
- Add Python 3.10–3.14 CI, installer smoke tests, a generation-quality benchmark, and tag-driven GitHub Releases.

### Known limitations

- No pretrained model weights are bundled; users must train or supply a checkpoint.
- The byte-level model is a compact training baseline, not a general-purpose assistant.
- Web search currently uses a bounded Tavily adapter; autonomous model-selected tool calling is not implemented.
- GitHub Pages hosts only the static website. It does not host the model or inference API.
- The inference API has no built-in authentication or rate limiting. Keep it private or place it behind an authenticated, rate-limited reverse proxy before public exposure.
- The generation benchmark's quality gate must pass before making any claim that generated text is useful or reliable.
