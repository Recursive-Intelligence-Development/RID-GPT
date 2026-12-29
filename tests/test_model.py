from rid_gpt import GPTConfig, GPTLanguageModel
from rid_gpt.loss import next_token_cross_entropy
from rid_gpt.training import train
from rid_v3.autograd import backward
from rid_v3.dtype import DType


def tiny_model():
    return GPTLanguageModel(GPTConfig(
        context_length=4, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=32 * 1024 * 1024,
    ))


def test_forward_shape_and_causal_training_step():
    model = tiny_model()
    x = model.engine.tensor([1, 2, 3, 4], (1, 4), dtype=DType.INT64)
    y = model.engine.tensor([2, 3, 4, 5], (1, 4), dtype=DType.INT64)
    logits = model(x)
    assert logits.shape == (1, 4, 256)
    loss = next_token_cross_entropy(logits, y)
    backward(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_training_changes_parameters():
    model = tiny_model()
    before = model.parameters()[0].tensor.to_flat_list()
    history = train(model, "hello world! hello world! hello world!", steps=2,
                    batch_size=1, learning_rate=0.001, log_every=2)
    after = model.parameters()[0].tensor.to_flat_list()
    assert history[0] > 0
    assert len(history) == 2
    assert before != after
