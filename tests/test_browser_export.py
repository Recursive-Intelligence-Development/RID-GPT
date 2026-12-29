import json
import shutil
import subprocess
from pathlib import Path

import pytest

from rid_v3.autograd import no_grad

from rid_gpt.browser_export import export_checkpoint
from rid_gpt.checkpoint import save_checkpoint
from rid_gpt.config import GPTConfig
from rid_gpt.model import GPTLanguageModel
from rid_gpt.generation import generate


def test_browser_export_matches_python_reference(tmp_path):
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
    checkpoint = tmp_path / "model.json"
    artifact = tmp_path / "model.ridgpt"
    expected_path = tmp_path / "expected.json"
    save_checkpoint(model, checkpoint)
    result = export_checkpoint(checkpoint, artifact)
    assert result["tensor_count"] == len(model.parameters())
    assert result["bytes"] == artifact.stat().st_size

    tokens = [72, 101, 108, 108]
    with no_grad():
        logits = model(model.token_tensor(tokens)).to_flat_list()
    generated = generate(model, tokens, max_new_tokens=3)
    expected_path.write_text(
        json.dumps({"tokens": tokens, "logits": logits, "generated": generated}),
        encoding="utf-8",
    )

    script = Path(__file__).with_name("browser_runtime_test.cjs")
    subprocess.run(
        [node, str(script), str(artifact), str(expected_path)],
        check=True,
        capture_output=True,
        text=True,
    )
