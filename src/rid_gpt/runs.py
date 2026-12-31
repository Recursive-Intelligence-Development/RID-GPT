"""Reproducible local training-run manifests and append-only metrics."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class TrainingRun:
    def __init__(self, root, *, corpus_bytes, config, hyperparameters, seed, resume=False):
        self.path = Path(root)
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.path / "run.json"
        self.metrics_path = self.path / "metrics.jsonl"
        identity = {
            "format": "rid-gpt-run-v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
            "config": config,
            "hyperparameters": hyperparameters,
            "seed": seed,
        }
        if resume:
            if not self.manifest_path.is_file():
                raise FileNotFoundError("cannot resume: run manifest is missing")
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for key in ("corpus_sha256", "config", "hyperparameters", "seed"):
                if existing.get(key) != identity[key]:
                    raise ValueError(f"resume metadata mismatch: {key}")
            self.manifest = existing
        else:
            if self.manifest_path.exists():
                raise FileExistsError(f"run already exists: {self.path}")
            self.manifest = identity
            self._atomic_json(self.manifest_path, self.manifest)
            self.metrics_path.touch(exist_ok=False)

    @staticmethod
    def _atomic_json(path, value):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(path)

    def log(self, step, **metrics):
        record = {"step": step, "timestamp_utc": datetime.now(timezone.utc).isoformat(), **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def finish(self, **summary):
        self.manifest["summary"] = summary
        self._atomic_json(self.manifest_path, self.manifest)
