from rid_gpt import GPTConfig, GPTLanguageModel
from rid_gpt.checkpoint import load_checkpoint, load_training_checkpoint, save_checkpoint
from rid_gpt.data import split_text
from rid_gpt.evaluation import evaluate, perplexity
from rid_gpt.training import train


def tiny_model():
    return GPTLanguageModel(GPTConfig(
        context_length=4, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=32 * 1024 * 1024,
    ))


def parameter_values(model):
    return [parameter.tensor.to_flat_list() for parameter in model.parameters()]


def test_forward_shape_and_causal_training_step():
    from rid_gpt.loss import next_token_cross_entropy
    from rid_v3.autograd import backward
    from rid_v3.dtype import DType
    model = tiny_model()
    x = model.engine.tensor([1, 2, 3, 4], (1, 4), dtype=DType.INT64)
    y = model.engine.tensor([2, 3, 4, 5], (1, 4), dtype=DType.INT64)
    logits = model(x)
    assert logits.shape == (1, 4, 256)
    backward(next_token_cross_entropy(logits, y))
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_training_changes_parameters():
    model = tiny_model()
    before = parameter_values(model)
    history, optimizer = train(model, "hello world! hello world! hello world!",
                               steps=2, batch_size=1, learning_rate=0.001, log_every=2)
    assert history[0] > 0 and len(history) == 2
    assert before != parameter_values(model)
    assert optimizer.step_count == 2


def test_resume_matches_uninterrupted_training(tmp_path):
    corpus = "A small but repeatable training corpus. " * 8
    uninterrupted = tiny_model()
    train(uninterrupted, corpus, steps=4, batch_size=1, seed=23, log_every=99)

    partial = tiny_model()
    _, optimizer = train(partial, corpus, steps=2, batch_size=1, seed=23, log_every=99)
    checkpoint = tmp_path / "resume.json"
    save_checkpoint(partial, checkpoint, optimizer=optimizer, training_state={"seed": 23})
    resumed, restored_optimizer, state = load_training_checkpoint(checkpoint)
    assert state == {"seed": 23} and restored_optimizer.step_count == 2
    train(resumed, corpus, steps=2, batch_size=1, seed=23, log_every=99,
          optimizer=restored_optimizer, start_step=2)
    assert parameter_values(resumed) == parameter_values(uninterrupted)


def test_v1_checkpoint_remains_loadable(tmp_path):
    model = tiny_model()
    checkpoint = tmp_path / "model.json"
    save_checkpoint(model, checkpoint)
    assert parameter_values(load_checkpoint(checkpoint)) == parameter_values(model)


def test_split_text_is_contiguous_and_deterministic():
    train_text, validation_text = split_text("abcdefghij" * 10, 0.2)
    assert train_text == "abcdefghij" * 8
    assert validation_text == "abcdefghij" * 2
    assert train_text + validation_text == "abcdefghij" * 10


def test_evaluation_is_deterministic_and_restores_training_mode():
    model = tiny_model()
    model.train(True)
    text = "validation corpus with enough bytes to sample batches repeatedly"
    first = evaluate(model, text, batch_size=1, batches=2, seed=91)
    second = evaluate(model, text, batch_size=1, batches=2, seed=91)
    assert first == second and first > 0
    assert model.training is True and perplexity(first) >= 1.0
