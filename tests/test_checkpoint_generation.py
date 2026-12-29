from rid_gpt import GPTConfig, GPTLanguageModel
from rid_gpt.checkpoint import load_checkpoint, save_checkpoint
from rid_gpt.generation import generate


def test_checkpoint_round_trip_and_generation(tmp_path):
    model = GPTLanguageModel(GPTConfig(
        context_length=4, model_dim=8, heads=2, layers=1,
        feedforward_dim=16, memory_limit_bytes=32 * 1024 * 1024,
    ))
    path = tmp_path / "model.json"
    save_checkpoint(model, path)
    restored = load_checkpoint(path)
    assert [p.tensor.to_flat_list() for p in model.parameters()] == [
        p.tensor.to_flat_list() for p in restored.parameters()
    ]
    output = generate(restored, [72, 105], max_new_tokens=2)
    assert len(output) == 4
    assert all(0 <= token < 256 for token in output)
