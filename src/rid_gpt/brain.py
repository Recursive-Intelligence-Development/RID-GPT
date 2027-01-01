"""Evidence-gated model generation and promotion for RID Brain.

Training remains in the RIDPy-backed training pipeline. This module records
candidate identity and enforces human-review gates before a checkpoint can
become the champion. It never trains or promotes a model automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping, Sequence


QUALITY_AXES = ("relevance", "readability", "coherence", "task_fulfilment")
SHA256_LENGTH = 64


def _require_sha256(value: str, field: str) -> str:
    if not isinstance(value, str) or len(value) != SHA256_LENGTH:
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{field} must be a 64-character SHA-256 hex digest") from exc
    return value.lower()


@dataclass(frozen=True)
class CandidateManifest:
    """Immutable identity for one trained candidate and its evaluation."""

    candidate_id: str
    parent_id: str | None
    checkpoint_sha256: str
    corpus_sha256: str
    prompts_sha256: str
    samples_sha256: str
    software_revision: str
    seed: int
    decoding: Mapping[str, object]
    sample_ids: tuple[str, ...]

    def __post_init__(self):
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if self.parent_id is not None and (
            not isinstance(self.parent_id, str) or not self.parent_id.strip()
        ):
            raise ValueError("parent_id must be a non-empty string or None")
        for name in ("checkpoint_sha256", "corpus_sha256", "prompts_sha256", "samples_sha256"):
            _require_sha256(getattr(self, name), name)
        if not isinstance(self.software_revision, str) or not self.software_revision.strip():
            raise ValueError("software_revision must be a non-empty string")
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")
        if not isinstance(self.decoding, Mapping):
            raise TypeError("decoding must be a mapping")
        if not isinstance(self.sample_ids, tuple) or len(self.sample_ids) < 10:
            raise ValueError("at least ten sample IDs are required")
        if any(not isinstance(item, str) or not item.strip() for item in self.sample_ids):
            raise ValueError("sample IDs must be non-empty strings")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("sample IDs must be unique")


@dataclass(frozen=True)
class SampleScore:
    """One reviewer's scores for one generated sample."""

    sample_id: str
    scores: Mapping[str, int]
    critical_failures: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("sample_id must be a non-empty string")
        if not isinstance(self.scores, Mapping) or set(self.scores) != set(QUALITY_AXES):
            raise ValueError(f"scores must contain exactly: {', '.join(QUALITY_AXES)}")
        for axis, score in self.scores.items():
            if type(score) is not int or not 1 <= score <= 5:
                raise ValueError(f"{axis} score must be an integer from 1 to 5")
        if not isinstance(self.critical_failures, tuple):
            raise TypeError("critical_failures must be a tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.critical_failures):
            raise ValueError("critical failure descriptions must be non-empty strings")


@dataclass(frozen=True)
class ReviewerRecord:
    """A single independent reviewer's complete sample review."""

    reviewer_id: str
    reviews: tuple[SampleScore, ...]

    def __post_init__(self):
        if not isinstance(self.reviewer_id, str) or not self.reviewer_id.strip():
            raise ValueError("reviewer_id must be a non-empty string")
        if not isinstance(self.reviews, tuple):
            raise TypeError("reviews must be a tuple")
        ids = [item.sample_id for item in self.reviews]
        if len(ids) != len(set(ids)):
            raise ValueError("a reviewer may score each sample only once")


@dataclass(frozen=True)
class ReviewDecision:
    passed: bool
    reviewed_samples: int
    samples_at_or_above_threshold: int
    sample_threshold: int
    critical_failures: tuple[str, ...]
    reasons: tuple[str, ...]


def qualify_human_review(
    manifest: CandidateManifest,
    reviewers: Sequence[ReviewerRecord],
) -> ReviewDecision:
    """Apply the documented two-reviewer, ten-sample human acceptance gate."""
    if not isinstance(manifest, CandidateManifest):
        raise TypeError("manifest must be a CandidateManifest")
    if not isinstance(reviewers, (list, tuple)) or len(reviewers) != 2:
        raise ValueError("exactly two independent reviewer records are required")
    reviewer_ids = [item.reviewer_id for item in reviewers]
    if len(set(reviewer_ids)) != 2:
        raise ValueError("reviewers must have distinct IDs")

    expected = set(manifest.sample_ids)
    reasons = []
    all_failures = []
    scores_by_sample: dict[str, list[float]] = {sample_id: [] for sample_id in manifest.sample_ids}
    for reviewer in reviewers:
        if not isinstance(reviewer, ReviewerRecord):
            raise TypeError("reviewers must contain ReviewerRecord values")
        actual = {item.sample_id for item in reviewer.reviews}
        if actual != expected:
            raise ValueError("each reviewer must score every manifest sample exactly once")
        for review in reviewer.reviews:
            sample_average = sum(review.scores[axis] for axis in QUALITY_AXES) / len(QUALITY_AXES)
            scores_by_sample[review.sample_id].append(sample_average)
            all_failures.extend(
                f"{reviewer.reviewer_id}/{review.sample_id}: {failure}"
                for failure in review.critical_failures
            )

    passing_samples = sum(
        sum(scores) / len(scores) >= 4.0
        for scores in scores_by_sample.values()
    )
    threshold = (len(manifest.sample_ids) * 8 + 9) // 10
    if passing_samples < threshold:
        reasons.append(
            f"only {passing_samples}/{len(manifest.sample_ids)} samples reached the 4.0 average; "
            f"{threshold} are required"
        )
    if all_failures:
        reasons.append("one or more critical failures were recorded")
    if not reasons:
        reasons.append("both independent reviews satisfy the documented sample and score thresholds")
    return ReviewDecision(
        passed=not reasons or reasons[0].startswith("both independent"),
        reviewed_samples=len(manifest.sample_ids),
        samples_at_or_above_threshold=passing_samples,
        sample_threshold=threshold,
        critical_failures=tuple(all_failures),
        reasons=tuple(reasons),
    )


class BrainEvolutionRegistry:
    """Append-only candidate registry with explicit, review-gated promotion."""

    FORMAT = "rid-brain-registry-v1"

    def __init__(self):
        self._candidates: dict[str, CandidateManifest] = {}
        self._decisions: dict[str, ReviewDecision] = {}
        self._reviews: dict[str, tuple[ReviewerRecord, ...]] = {}
        self._champion_id: str | None = None

    @property
    def champion(self) -> CandidateManifest | None:
        return self._candidates.get(self._champion_id) if self._champion_id else None

    @property
    def candidates(self) -> tuple[CandidateManifest, ...]:
        return tuple(self._candidates.values())

    def register(self, manifest: CandidateManifest) -> None:
        if not isinstance(manifest, CandidateManifest):
            raise TypeError("manifest must be a CandidateManifest")
        if manifest.candidate_id in self._candidates:
            raise ValueError("candidate IDs are immutable and cannot be overwritten")
        if manifest.parent_id is not None and manifest.parent_id not in self._candidates:
            raise ValueError("parent candidate must be registered before its child")
        if self._champion_id is not None and manifest.parent_id is None:
            raise ValueError("new candidates must record their parent generation")
        self._candidates[manifest.candidate_id] = manifest

    def review(self, candidate_id: str, reviewers: Sequence[ReviewerRecord]) -> ReviewDecision:
        if candidate_id not in self._candidates:
            raise KeyError(f"unknown candidate: {candidate_id}")
        if candidate_id in self._decisions:
            raise ValueError("review decisions are immutable; register a new candidate to retry")
        decision = qualify_human_review(self._candidates[candidate_id], reviewers)
        self._decisions[candidate_id] = decision
        self._reviews[candidate_id] = tuple(reviewers)
        return decision

    def promote(self, candidate_id: str) -> CandidateManifest:
        if candidate_id not in self._candidates:
            raise KeyError(f"unknown candidate: {candidate_id}")
        decision = self._decisions.get(candidate_id)
        if decision is None:
            raise ValueError("candidate must receive a recorded human review before promotion")
        if not decision.passed:
            raise ValueError("candidate failed the human-review gate and cannot be promoted")
        self._champion_id = candidate_id
        return self._candidates[candidate_id]

    def save(self, path: str | Path) -> None:
        payload = {
            "format": self.FORMAT,
            "champion_id": self._champion_id,
            "candidates": [
                {
                    **asdict(manifest),
                    "sample_ids": list(manifest.sample_ids),
                    "decoding": dict(manifest.decoding),
                }
                for manifest in self._candidates.values()
            ],
            "decisions": {key: asdict(value) for key, value in self._decisions.items()},
            "reviews": {
                candidate_id: [
                    {
                        "reviewer_id": reviewer.reviewer_id,
                        "reviews": [
                            {
                                "sample_id": item.sample_id,
                                "scores": dict(item.scores),
                                "critical_failures": list(item.critical_failures),
                            }
                            for item in reviewer.reviews
                        ],
                    }
                    for reviewer in reviewer_records
                ]
                for candidate_id, reviewer_records in self._reviews.items()
            },
        }
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        temporary.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "BrainEvolutionRegistry":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported RID Brain registry format")
        registry = cls()
        for raw in payload.get("candidates", []):
            manifest = CandidateManifest(
                candidate_id=raw["candidate_id"],
                parent_id=raw.get("parent_id"),
                checkpoint_sha256=raw["checkpoint_sha256"],
                corpus_sha256=raw["corpus_sha256"],
                prompts_sha256=raw["prompts_sha256"],
                samples_sha256=raw["samples_sha256"],
                software_revision=raw["software_revision"],
                seed=raw["seed"],
                decoding=raw["decoding"],
                sample_ids=tuple(raw["sample_ids"]),
            )
            registry.register(manifest)
        for candidate_id, raw in payload.get("decisions", {}).items():
            if candidate_id not in registry._candidates:
                raise ValueError("registry decision references an unknown candidate")
            registry._decisions[candidate_id] = ReviewDecision(
                passed=raw["passed"],
                reviewed_samples=raw["reviewed_samples"],
                samples_at_or_above_threshold=raw["samples_at_or_above_threshold"],
                sample_threshold=raw["sample_threshold"],
                critical_failures=tuple(raw["critical_failures"]),
                reasons=tuple(raw["reasons"]),
            )
        for candidate_id, reviewer_records in payload.get("reviews", {}).items():
            if candidate_id not in registry._candidates:
                raise ValueError("registry reviews reference an unknown candidate")
            registry._reviews[candidate_id] = tuple(
                ReviewerRecord(
                    reviewer_id=item["reviewer_id"],
                    reviews=tuple(
                        SampleScore(
                            sample_id=score["sample_id"],
                            scores=score["scores"],
                            critical_failures=tuple(score.get("critical_failures", [])),
                        )
                        for score in item["reviews"]
                    ),
                )
                for item in reviewer_records
            )
            if candidate_id not in registry._decisions:
                raise ValueError("registry review evidence has no recorded decision")
            recomputed = qualify_human_review(
                registry._candidates[candidate_id], registry._reviews[candidate_id]
            )
            if asdict(recomputed) != asdict(registry._decisions[candidate_id]):
                raise ValueError("registry decision does not match its saved review evidence")
        if set(registry._decisions) != set(registry._reviews):
            raise ValueError("every recorded review decision must retain its reviewer evidence")
        champion_id = payload.get("champion_id")
        if champion_id is not None:
            if champion_id not in registry._candidates:
                raise ValueError("registry champion references an unknown candidate")
            decision = registry._decisions.get(champion_id)
            if decision is None or not decision.passed:
                raise ValueError("registry champion has no passing review decision")
            registry._champion_id = champion_id
        return registry


class RIDBrain:
    """Small facade for the Learn -> Improve -> Evolve model lifecycle.

    The class delegates tensor training/evaluation to RID-GPT's RIDPy-backed
    engine and delegates generation promotion to the evidence-gated registry.
    It does not claim intelligence or promote a candidate on loss alone.
    """

    def __init__(self, model, registry=None):
        if model is None or not callable(getattr(model, "parameters", None)):
            raise TypeError("model must expose model parameters")
        self.model = model
        self.registry = registry if registry is not None else BrainEvolutionRegistry()
        if not isinstance(self.registry, BrainEvolutionRegistry):
            raise TypeError("registry must be a BrainEvolutionRegistry")
        self.optimizer = None
        self.training_history: tuple[float, ...] = ()

    def learn(self, training_text: str, **training_options) -> dict:
        """Train the current model and retain its optimizer for later steps."""
        from .training import train

        training_options.setdefault(
            "start_step", self.optimizer.step_count if self.optimizer is not None else 0
        )
        history, optimizer = train(
            self.model, training_text, optimizer=self.optimizer, **training_options
        )
        self.training_history = tuple(float(value) for value in history)
        self.optimizer = optimizer
        return {
            "steps_completed": optimizer.step_count,
            "final_training_loss": self.training_history[-1],
            "loss_history": self.training_history,
        }

    def improve(self, validation_text: str, *, baseline_model=None, **evaluation_options) -> dict:
        """Measure held-out loss and optionally compare against a fixed baseline."""
        from .evaluation import evaluate, perplexity

        candidate_loss = evaluate(self.model, validation_text, **evaluation_options)
        result = {
            "candidate_loss": candidate_loss,
            "candidate_perplexity": perplexity(candidate_loss),
            "baseline_loss": None,
            "loss_delta": None,
            "improved": None,
        }
        if baseline_model is not None:
            baseline_loss = evaluate(
                baseline_model, validation_text, **evaluation_options
            )
            result.update({
                "baseline_loss": baseline_loss,
                "loss_delta": candidate_loss - baseline_loss,
                "improved": candidate_loss < baseline_loss,
            })
        return result

    def evolve(
        self,
        manifest: CandidateManifest,
        reviewers: Sequence[ReviewerRecord],
    ) -> ReviewDecision:
        """Record two independent reviews and promote only if all gates pass."""
        self.registry.register(manifest)
        decision = self.registry.review(manifest.candidate_id, reviewers)
        if decision.passed:
            self.registry.promote(manifest.candidate_id)
        return decision
