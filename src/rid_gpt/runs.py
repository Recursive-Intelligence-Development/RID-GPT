"""Reproducible local training-run manifests and recoverable metrics."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class TrainingRun:
    def __init__(self, root, *, corpus_bytes, config, hyperparameters, seed, resume=False, details=None):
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
            "details": details or {},
        }
        if resume:
            if not self.manifest_path.is_file() or not self.metrics_path.is_file():
                raise FileNotFoundError("cannot resume: run manifest or metrics file is missing")
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for key in ("corpus_sha256", "config", "hyperparameters", "seed", "details"):
                if key == "details" and key not in existing:
                    existing[key] = identity[key]
                elif existing.get(key) != identity[key]:
                    raise ValueError(f"resume metadata mismatch: {key}")
            self.manifest = existing
        else:
            if self.manifest_path.exists() or self.metrics_path.exists():
                raise FileExistsError(f"run already exists: {self.path}")
            self.manifest = identity
            self._atomic_json(self.manifest_path, self.manifest)
            self.metrics_path.touch(exist_ok=False)

    @staticmethod
    def _atomic_json(path, value):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temp.replace(path)

    def reconcile_metrics(self, committed_step):
        """Discard metrics newer than the last durable checkpoint after interruption."""
        if type(committed_step) is not int or committed_step < 0:
            raise ValueError("committed_step must be a non-negative integer")
        retained = []
        previous = 0
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
                step = record["step"]
            except (json.JSONDecodeError, KeyError, TypeError):
                break
            if type(step) is not int or step <= previous:
                raise ValueError("metrics steps must be strictly increasing integers")
            if step > committed_step:
                break
            retained.append(json.dumps(record, sort_keys=True))
            previous = step
        self.metrics_path.write_text("".join(line + "\n" for line in retained), encoding="utf-8")

    def log(self, step, **metrics):
        if type(step) is not int or step <= 0:
            raise ValueError("metric step must be a positive integer")
        record = {"step": step, "timestamp_utc": datetime.now(timezone.utc).isoformat(), **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def finish(self, **summary):
        self.manifest["summary"] = summary
        self._atomic_json(self.manifest_path, self.manifest)
