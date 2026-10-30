import pytest

from handoff import llm
from handoff.config import ModelConfig, load
from handoff.llm import make_llm


@pytest.fixture(autouse=True)
def no_real_env_file(tmp_path, monkeypatch):
    """Keep a developer's real .env and key out of these tests, and undo whatever load_dotenv sets."""
    monkeypatch.setattr(llm, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("GEMINI_API_KEY", "")  # records the original value so teardown restores it
    monkeypatch.delenv("GEMINI_API_KEY")


def test_vllm_client_uses_serve_job_url(monkeypatch):
    monkeypatch.setenv("HANDOFF_BASE_URL", "http://localhost:20001/v1")
    client = make_llm(load(ModelConfig, "models", "student_qwen")).client
    assert str(client.base_url).startswith("http://localhost:20001/v1")


def test_gemini_client_needs_key(monkeypatch):
    model = load(ModelConfig, "models", "teacher_flash_38")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        make_llm(model)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    client = make_llm(model).client
    assert "generativelanguage.googleapis.com" in str(client.base_url)
    assert client.api_key == "k"


def test_gemini_key_read_from_env_file(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm.ENV_FILE.write_text("GEMINI_API_KEY=from-file\n")
    assert make_llm(load(ModelConfig, "models", "teacher_flash_38")).client.api_key == "from-file"


def test_real_env_var_beats_env_file(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    llm.ENV_FILE.write_text("GEMINI_API_KEY=from-file\n")
    assert make_llm(load(ModelConfig, "models", "teacher_flash_38")).client.api_key == "from-shell"


class FakeCompletions:
    def __init__(self, usage):
        self.usage, self.kwargs = usage, None

    async def create(self, **kwargs):
        from openai.types.chat import ChatCompletion
        self.kwargs = kwargs
        return ChatCompletion.model_validate({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m", "usage": self.usage,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "391"}}],
        })


def fake_client(usage):
    from types import SimpleNamespace
    completions = FakeCompletions(usage)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


@pytest.mark.parametrize("model_name, usage, kwargs, out, reasoning", [
    # Gemini: thinking only shows up in total_tokens; no seed, called by model_id.
    ("teacher_flash_38", {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 97},
     {"model": "gemini-3.8-flash"}, 79, 76),
    # Gemini also reporting reasoning_tokens must not count the same thinking twice.
    ("teacher_flash_38", {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 97,
                          "completion_tokens_details": {"reasoning_tokens": 76}},
     {"model": "gemini-3.8-flash"}, 79, 76),
    # vLLM: thinking is inside completion_tokens; seed sent, called by HF id (shared by all configs of the weights).
    ("student_qwen", {"prompt_tokens": 18, "completion_tokens": 79, "total_tokens": 97,
                      "completion_tokens_details": {"reasoning_tokens": 76}},
     {"model": "Qwen/Qwen3.5-9B", "seed": 0}, 79, 76),
])
def test_chat_per_backend(model_name, usage, kwargs, out, reasoning, monkeypatch):
    import asyncio
    monkeypatch.setenv("HANDOFF_BASE_URL", "http://localhost:20001/v1")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    model = make_llm(load(ModelConfig, "models", model_name))
    model.client, completions = fake_client(usage)
    r = asyncio.run(model.chat([], seed=0))
    assert (r.out_tokens, r.reasoning_tokens) == (out, reasoning)
    assert kwargs.items() <= completions.kwargs.items()
    assert ("seed" in completions.kwargs) == ("seed" in kwargs)
