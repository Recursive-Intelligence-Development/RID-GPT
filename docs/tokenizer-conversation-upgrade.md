# Tokenizer and conversation-training upgrade

Status: implementation plan for `feat/unicode-tokenizer-conversation-training`.

## Scope and branch isolation

This is a standalone RID-GPT change based on the current tip of
`feat/reproducible-training-evaluation`. It does not rewrite or retarget PR
#2, #3, #4, or #5. The website/API work remains on its existing branch chain.
The upgrade must be qualified independently before it is proposed for
integration.

## Goals

1. Add a deterministic Unicode-safe subword tokenizer while retaining the
   existing UTF-8 byte tokenizer as the compatibility default.
2. Make tokenizer identity and serialized state part of new checkpoints so a
   checkpoint can never be decoded with a different vocabulary by accident.
3. Add a structured conversation corpus format and supervised conversation
   training that learns assistant turns rather than treating all prompt and
   response text as equally desirable targets.
4. Keep training and evaluation reproducible, including tokenizer/corpus hashes,
   deterministic splits, optimizer resume state, and generation settings.
5. Preserve existing RID-GPT V1 inference and V2 resumable checkpoints.

## Tokenizer design

Implement a dependency-free byte-fallback BPE tokenizer:

- IDs 0–255 remain the individual UTF-8 byte fallback tokens.
- Learned merge tokens are assigned deterministically from ID 256 upward.
- Training counts adjacent token pairs and chooses the highest-frequency pair;
  ties are broken deterministically by token IDs.
- Encoding applies learned merges in recorded rank order.
- Decoding concatenates token byte payloads and decodes UTF-8 with replacement
  only for genuinely invalid byte sequences.
- The tokenizer serializes its algorithm/version, merge table, vocabulary size,
  and a stable SHA-256 fingerprint.
- Training the tokenizer uses only the training split, never held-out text.
- No mandatory third-party tokenizer dependency is introduced.

The initial experiment should compare a modest vocabulary (for example 1,024
tokens) against the existing 256-byte baseline. The vocabulary size is an
experiment setting, not a hard-coded universal optimum.

## Checkpoint compatibility

- Existing V1 and V2 checkpoint formats remain loadable and imply
  `ByteTokenizer` when no tokenizer payload is present.
- New BPE checkpoints use a new versioned format and embed the complete
  tokenizer payload and fingerprint.
- Model configuration vocabulary size must match the embedded tokenizer.
- Loading a checkpoint attaches its tokenizer to the restored model; generation,
  evaluation, and chat use that tokenizer rather than constructing a byte
  tokenizer unconditionally.
- Resume validation checks tokenizer fingerprint and training-data identity.
- Existing V1/V2 checkpoints are not rewritten or migrated in place.

## Conversation corpus and objective

Use UTF-8 JSONL. Each line is one conversation:

```json
{"messages":[
  {"role":"system","content":"You are RID-GPT."},
  {"role":"user","content":"Explain recursion."},
  {"role":"assistant","content":"Recursion is ..."}
]}
```

Supported roles are `system`, `user`, and `assistant`. Messages must be
non-empty, ordered, and structurally valid. A conversation must contain at
least one assistant response. Serialize turns with explicit, unambiguous role
markers and an end-of-turn marker.

Conversation training must compute next-token loss only for assistant response
tokens (including the assistant end-of-turn marker). System and user tokens
remain visible as conditioning context but are masked from the target loss.
The implementation must preserve this masking across context-window chunking
and must not leak validation conversations into tokenizer fitting.

Keep the existing plain-text next-token training path unchanged. Conversation
training is a separate explicit CLI mode, not an implicit reinterpretation of
existing corpus files.

## Inference-service decision

Use a standalone FastAPI application served by Uvicorn on Render for the first
website-connected deployment. The service should load a pinned checkpoint at
startup, expose `GET /health` and `POST /api/chat`, enforce request and
generation limits, return explicit model/checkpoint status, and allow CORS only
for the deployed RID-GPT Pages origin. Secrets belong in Render environment
variables, never in the repository.

The GitHub Pages frontend remains static and calls the configured API URL. Do
not connect it to an unqualified model checkpoint or claim model inference is
available before the service has a verified deployment and a real checkpoint.

## Required verification

- Unicode round-trip tests covering ASCII, Malayalam, emoji, combining marks,
  and mixed scripts.
- Deterministic BPE training/encoding and tokenizer save/load/fingerprint tests.
- Byte tokenizer behavior remains unchanged.
- V1 and V2 checkpoint fixtures load and generate with byte-tokenizer behavior.
- New checkpoint round-trip preserves BPE tokenizer and model vocabulary.
- Mismatched tokenizer/config and corrupted tokenizer payloads fail closed.
- Conversation JSONL validation, role formatting, assistant-only target masks,
  chunk boundaries, and deterministic split tests.
- Interrupted/resumed conversation training matches uninterrupted training
  under the same settings.
- Full Python 3.10–3.14 CI matrix, package install, checkpoint compatibility,
  and inference API tests.
- Compare the new tokenizer/conversation model against the recorded byte-level
  Alice baseline using matched held-out data and clearly reported settings.
  Diversity metrics are diagnostics, not a semantic-quality claim.

## Non-goals

- Do not remove the byte tokenizer.
- Do not change RIDPy or move RID-GPT code into the RIDPy repository.
- Do not merge existing PRs or retarget their branches as part of this work.
- Do not make the website appear live-connected before a deployed API and
  checkpoint are actually verified.
- Do not claim that a passing training run alone proves useful conversation
  ability.
