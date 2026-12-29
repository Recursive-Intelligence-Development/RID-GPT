import json
import shutil
import subprocess
from pathlib import Path

import pytest

from rid_v3.autograd import no_grad
from rid_v3.optim import Adam

from rid_gpt.browser_export import export_checkpoint
from rid_gpt.checkpoint import save_checkpoint
from rid_gpt.config import GPTConfig
from rid_gpt.model import GPTLanguageModel
from rid_gpt.generation import generate


def test_browser_export_is_deterministic_and_matches_python_reference(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for browser runtime parity tests")

    model = GPTLanguageModel(GPTConfig(
        vocab_size=256,
        context_length=8,
        model_dim=4,
        heads=2,
        layers=1,
        feedforward_dim=8,
        dropout=0.0,
        seed=23,
    ))
    model.eval()
    checkpoint = tmp_path / "model-v1.json"
    checkpoint_v2 = tmp_path / "model-v2.json"
    artifact = tmp_path / "model.ridgpt"
    artifact_v2 = tmp_path / "model-v2.ridgpt"
    repeated_artifact = tmp_path / "model-repeat.ridgpt"
    expected_path = tmp_path / "expected.json"
    save_checkpoint(model, checkpoint)
    save_checkpoint(model, checkpoint_v2, optimizer=Adam(model.parameters()))

    result = export_checkpoint(checkpoint, artifact)
    export_checkpoint(checkpoint_v2, artifact_v2)
    repeated_result = export_checkpoint(checkpoint, repeated_artifact)
    assert artifact.read_bytes() == artifact_v2.read_bytes()
    assert result["tensor_count"] == len(model.parameters())
    assert result["bytes"] == artifact.stat().st_size
    assert artifact.read_bytes() == repeated_artifact.read_bytes()
    assert result["sha256"] == repeated_result["sha256"]

    token_cases = [
        [72, 101, 108, 108],
        [0],
        [255, 0, 195, 169, 10],
        [82, 73, 68, 45, 71, 80, 84, 33],
    ]
    cases = []
    for tokens in token_cases:
        with no_grad():
            logits = model(model.token_tensor(tokens)).to_flat_list()
        cases.append({
            "tokens": tokens,
            "logits": logits,
            "generated": generate(model, tokens, max_new_tokens=3),
        })
    expected_path.write_text(json.dumps({"cases": cases}), encoding="utf-8")

    script = Path(__file__).with_name("browser_runtime_test.cjs")
    subprocess.run(
        [node, str(script), str(artifact), str(expected_path)],
        check=True,
        capture_output=True,
        text=True,
    )
