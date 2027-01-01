import pytest

from rid_gpt.brain import (
    BrainEvolutionRegistry,
    CandidateManifest,
    ReviewerRecord,
    SampleScore,
)


def manifest(candidate_id="generation-0", parent_id=None):
    return CandidateManifest(
        candidate_id=candidate_id,
        parent_id=parent_id,
        checkpoint_sha256="a" * 64,
        corpus_sha256="b" * 64,
        prompts_sha256="c" * 64,
        samples_sha256="d" * 64,
        software_revision="test-revision",
        seed=17,
        decoding={"temperature": 0, "max_new_tokens": 80},
        sample_ids=tuple(f"sample-{index}" for index in range(10)),
    )


def reviewers(*, critical=False, low_scores=False):
    records = []
    for reviewer_id in ("reviewer-a", "reviewer-b"):
        scores = {
            "relevance": 3 if low_scores else 5,
            "readability": 3 if low_scores else 5,
            "coherence": 3 if low_scores else 5,
            "task_fulfilment": 3 if low_scores else 5,
        }
        reviews = tuple(
            SampleScore(
                sample_id=f"sample-{index}",
                scores=scores,
                critical_failures=("gibberish",) if critical and index == 0 else (),
            )
            for index in range(10)
        )
        records.append(ReviewerRecord(reviewer_id, reviews))
    return tuple(records)


def test_candidate_cannot_be_promoted_without_two_human_reviews():
    registry = BrainEvolutionRegistry()
    registry.register(manifest())
    with pytest.raises(ValueError, match="human review"):
        registry.promote("generation-0")


def test_candidate_is_promoted_only_after_passing_review():
    registry = BrainEvolutionRegistry()
    candidate = manifest()
    registry.register(candidate)
    decision = registry.review(candidate.candidate_id, reviewers())
    assert decision.passed
    assert decision.reviewed_samples == 10
    assert decision.samples_at_or_above_threshold == 10
    assert registry.promote(candidate.candidate_id) == candidate
    assert registry.champion == candidate


def test_critical_failure_blocks_promotion_even_with_high_scores():
    registry = BrainEvolutionRegistry()
    registry.register(manifest())
    decision = registry.review("generation-0", reviewers(critical=True))
    assert not decision.passed
    with pytest.raises(ValueError, match="failed"):
        registry.promote("generation-0")


def test_low_human_scores_block_promotion():
    registry = BrainEvolutionRegistry()
    registry.register(manifest())
    decision = registry.review("generation-0", reviewers(low_scores=True))
    assert not decision.passed
    assert decision.samples_at_or_above_threshold == 0


def test_registry_round_trip_preserves_review_evidence_and_champion(tmp_path):
    registry = BrainEvolutionRegistry()
    registry.register(manifest())
    registry.review("generation-0", reviewers())
    registry.promote("generation-0")
    path = tmp_path / "brain-registry.json"
    registry.save(path)

    restored = BrainEvolutionRegistry.load(path)
    assert restored.champion == manifest()
    assert restored.candidates == (manifest(),)
    assert restored._reviews["generation-0"][0].reviewer_id == "reviewer-a"
    assert restored._decisions["generation-0"].passed


def test_candidate_identity_is_immutable():
    registry = BrainEvolutionRegistry()
    registry.register(manifest())
    with pytest.raises(ValueError, match="immutable"):
        registry.register(manifest())


def test_child_generation_requires_registered_parent():
    registry = BrainEvolutionRegistry()
    with pytest.raises(ValueError, match="parent"):
        registry.register(manifest("generation-1", "generation-0"))


def test_rid_brain_exposes_learn_improve_evolve():
    from rid_gpt.brain import RIDBrain
    from rid_gpt.config import GPTConfig
    from rid_gpt.model import GPTLanguageModel

    model = GPTLanguageModel(
        GPTConfig(context_length=8, model_dim=8, heads=2, layers=1, feedforward_dim=16)
    )
    brain = RIDBrain(model)
    training = "Learn improve evolve. " * 20
    learned = brain.learn(
        training, steps=1, batch_size=1, learning_rate=0.001, seed=17, log_every=1,
    )
    assert learned["steps_completed"] == 1
    assert learned["final_training_loss"] > 0
    continued = brain.learn(
        training, steps=1, batch_size=1, learning_rate=0.001, seed=18, log_every=1,
    )
    assert continued["steps_completed"] == 2

    measured = brain.improve(
        training, baseline_model=model, batch_size=1, batches=1, seed=23,
    )
    assert measured["candidate_loss"] >= 0
    assert measured["baseline_loss"] == measured["candidate_loss"]
    assert measured["improved"] is False

    decision = brain.evolve(manifest(), reviewers())
    assert decision.passed
    assert brain.registry.champion.candidate_id == "generation-0"
