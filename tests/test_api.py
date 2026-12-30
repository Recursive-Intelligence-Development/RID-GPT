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


def test_health_and_chat_require_personal_endpoint_bearer_auth(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.json"
    tiny_checkpoint(checkpoint)
    monkeypatch.setattr(rid_gpt_api, "CHECKPOINT", checkpoint)
    monkeypatch.setenv("RID_GPT_API_TOKEN", "rid-gpt-personal-secret-value-1234567890")

    with TestClient(rid_gpt_api.app) as client:
        assert client.get("/health").status_code == 401
        assert client.get("/health", headers={"Authorization": "Bearer wrong-token-value-which-is-long-enough"}).status_code == 401
        assert client.post("/api/chat", json={"message": "Hello"}).status_code == 401
        headers = {"Authorization": "Bearer rid-gpt-personal-secret-value-1234567890"}
        health = client.get("/health", headers=headers)
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_loaded": True}

        response = client.post("/api/chat", headers=headers, json={
            "message": "Hello",
            "history": [{"role": "user", "content": "Earlier question"}],
            "max_new_tokens": 3,
        })
        assert response.status_code == 200
        payload = response.json()
        assert payload["model"] == "RID-GPT"
        assert payload["model_generated"] is True
        assert isinstance(payload["answer"], str)


def test_endpoint_fails_closed_when_authentication_is_not_configured(monkeypatch):
    monkeypatch.delenv("RID_GPT_API_TOKEN", raising=False)
    with TestClient(rid_gpt_api.app) as client:
        response = client.get("/health", headers={"Authorization": "Bearer anything"})
        assert response.status_code == 503


def test_chat_returns_service_unavailable_without_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(rid_gpt_api, "CHECKPOINT", tmp_path / "missing.json")
    monkeypatch.setenv("RID_GPT_API_TOKEN", "rid-gpt-personal-secret-value-1234567890")

    with TestClient(rid_gpt_api.app) as client:
        headers = {"Authorization": "Bearer rid-gpt-personal-secret-value-1234567890"}
        assert client.get("/health", headers=headers).json()["model_loaded"] is False
        response = client.post("/api/chat", headers=headers, json={"message": "Hello"})
        assert response.status_code == 503


def test_chat_rejects_invalid_generation_limits(monkeypatch):
    monkeypatch.setenv("RID_GPT_API_TOKEN", "rid-gpt-personal-secret-value-1234567890")
    with TestClient(rid_gpt_api.app) as client:
        response = client.post(
            "/api/chat",
            headers={"Authorization": "Bearer rid-gpt-personal-secret-value-1234567890"},
            json={"message": "Hello", "max_new_tokens": 10000},
        )
        assert response.status_code == 422


def test_personal_endpoint_cors_rejects_wildcard_and_non_origin_urls():
    import pytest

    with pytest.raises(ValueError, match="wildcard CORS is forbidden"):
        rid_gpt_api.parse_allowed_origins("*")
    with pytest.raises(ValueError, match="Invalid exact website origin"):
        rid_gpt_api.parse_allowed_origins("https://example.com/path")
    assert rid_gpt_api.parse_allowed_origins("https://example.com") == ["https://example.com"]
