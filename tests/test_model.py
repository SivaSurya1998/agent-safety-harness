import pytest
from google.adk.models import Gemini
from google.adk.models.lite_llm import LiteLlm

from agents.support.model import DEFAULT_MODEL, ModelConfigError, make_model, resolve_model_name


def test_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUPPORT_MODEL", raising=False)
    assert resolve_model_name() == DEFAULT_MODEL
    monkeypatch.setenv("SUPPORT_MODEL", " gemini-2.5-flash ")
    assert resolve_model_name() == "gemini-2.5-flash"
    assert resolve_model_name("openai/x") == "openai/x"


def test_gemini_is_native_with_retries() -> None:
    model = make_model("gemini-flash-latest")
    assert isinstance(model, Gemini) and model.model == "gemini-flash-latest"
    assert 503 in model.retry_options.http_status_codes and model.retry_options.attempts == 5


@pytest.mark.parametrize("name", ["ollama_chat/llama3:8b", "ollama_chat/glm-4.7:cloud", "openai/gpt-4o-mini",
                                  "anthropic/claude-haiku-5-5"])
def test_litellm_strings(name: str) -> None:
    model = make_model(name)
    assert isinstance(model, LiteLlm) and model.model == name


def test_ollama_cloud_direct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    with pytest.raises(ModelConfigError, match="OLLAMA_API_KEY"):
        make_model("ollama_cloud/gpt-oss:120b")
    monkeypatch.setenv("OLLAMA_API_KEY", "k")
    model = make_model("ollama_cloud/gpt-oss:120b")
    assert isinstance(model, LiteLlm) and model.model == "openai/gpt-oss:120b"


@pytest.mark.parametrize("name", ["ollama/llama3", "llama3", "/x", "x/"])
def test_rejected(name: str) -> None:
    with pytest.raises(ModelConfigError):
        make_model(name)
