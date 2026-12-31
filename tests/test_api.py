from fastapi.testclient import TestClient

from rid_gpt import GPTConfig, GPTLanguageModel
from rid_gpt.checkpoint import save_checkpoint
from server import rid_gpt_api


def tiny_checkpoint(path):
    model = GPTLanguageModel(GPTConfig(
        context_length=8,
        model_dim=8,
        heads=2,
        layers=1,
        feedforward_dim=16,
        memory_limit_bytes=32 * 1024 * 1024,
    ))
    save_checkpoint(model, path)


def test_health_reports_loaded_model_and_chat_generates(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.json"
    tiny_checkpoint(checkpoint)
    monkeypatch.setattr(rid_gpt_api, "CHECKPOINT", checkpoint)

    with TestClient(rid_gpt_api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        response = client.post("/api/chat", json={
            "message": "Hello",
            "history": [{"role": "user", "content": "Earlier question"}],
            "max_new_tokens": 3,
        })
        assert response.status_code == 200
        payload = response.json()
        assert payload["model"] == "RID-GPT"
        assert payload["model_generated"] is True
        assert isinstance(payload["answer"], str)


def test_chat_returns_service_unavailable_without_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(rid_gpt_api, "CHECKPOINT", tmp_path / "missing.json")

    with TestClient(rid_gpt_api.app) as client:
        assert client.get("/health").json()["model_loaded"] is False
        response = client.post("/api/chat", json={"message": "Hello"})
        assert response.status_code == 503


def test_chat_rejects_invalid_generation_limits():
    with TestClient(rid_gpt_api.app) as client:
        response = client.post("/api/chat", json={
            "message": "Hello",
            "max_new_tokens": 10000,
        })
        assert response.status_code == 422


def test_cors_is_deny_by_default():
    with TestClient(rid_gpt_api.app) as client:
        response = client.options(
            "/api/chat",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert "access-control-allow-origin" not in response.headers
