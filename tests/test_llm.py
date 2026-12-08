import pytest

from handoff import llm
from handoff.config import ModelConfig, load
from handoff.llm import LLM, make_client


@pytest.fixture(autouse=True)
def no_real_env_file(tmp_path, monkeypatch):
    """Keep a developer's real .env and key out of these tests, and undo whatever load_dotenv sets."""
    monkeypatch.setattr(llm, "ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("GEMINI_API_KEY", "")  # records the original value so teardown restores it
    monkeypatch.delenv("GEMINI_API_KEY")
    for name in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_vllm_client_finds_the_server_for_its_weights(monkeypatch):
    """serve_and_run.sbatch lists one server per model; thinking on and off share the Gemma server."""
    monkeypatch.setenv("HANDOFF_VLLM_URLS", "google/gemma-4-E4B-it=http://localhost:20001/v1 "
                                            "google/gemma-4-31B-it-qat-w4a16-ct=http://localhost:20002/v1")
    for name, url in [("student_gemma", "http://localhost:20001/v1"), ("student_gemma_think", "http://localhost:20001/v1"),
                      ("teacher_proxy", "http://localhost:20002/v1")]:
        assert str(make_client(load(ModelConfig, "models", name)).base_url).startswith(url)
    with pytest.raises(SystemExit, match="no vLLM server for Qwen/Qwen3.5-9B"):
        make_client(load(ModelConfig, "models", "student_qwen"))


def test_gemini_client_needs_key(monkeypatch):
    model = load(ModelConfig, "models", "teacher_flash_38")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GEMINI_API_KEY"):
        make_client(model)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    client = make_client(model)
    assert "generativelanguage.googleapis.com" in str(client.base_url)
    assert client.api_key == "k"


def test_gemini_key_read_from_env_file(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    llm.ENV_FILE.write_text("GEMINI_API_KEY=from-file\n")
    assert make_client(load(ModelConfig, "models", "teacher_flash_38")).api_key == "from-file"


def test_real_env_var_beats_env_file(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")
    llm.ENV_FILE.write_text("GEMINI_API_KEY=from-file\n")
    assert make_client(load(ModelConfig, "models", "teacher_flash_38")).api_key == "from-shell"


class FakeCredentials:
    """Application Default Credentials whose token expires whenever a test sets valid to False."""

    def __init__(self, quota_project_id=None):
        self.quota_project_id, self.token, self.valid, self.refreshes = quota_project_id, None, False, 0

    def refresh(self, request):
        self.refreshes += 1
        self.token, self.valid = f"token{self.refreshes}", True


def fake_adc(monkeypatch, credentials, project=None):
    """google.auth.default returns $GOOGLE_CLOUD_PROJECT (or gcloud's project) as `project` when set."""
    import google.auth
    monkeypatch.setattr(google.auth, "default", lambda scopes: (credentials, project))


def test_vertex_client_signs_in_with_adc(monkeypatch):
    fake_adc(monkeypatch, FakeCredentials(quota_project_id="my-project"))
    client = make_client(load(ModelConfig, "models", "teacher_flash_38_vertex"))
    assert str(client.base_url) == ("https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/"
                                    "endpoints/openapi/")
    assert client.default_headers["x-goog-user-project"] == "my-project"


def test_vertex_token_is_refreshed_when_expired(monkeypatch):
    import asyncio
    credentials = FakeCredentials(quota_project_id="my-project")
    fake_adc(monkeypatch, credentials)
    *_, token = llm.vertex_auth()
    assert [asyncio.run(token()), asyncio.run(token())] == ["token1", "token1"]  # reused while valid
    credentials.valid = False  # an hour later
    assert asyncio.run(token()) == "token2"


def test_vertex_project(monkeypatch):
    fake_adc(monkeypatch, FakeCredentials(quota_project_id="quota-project"), project="env-project")
    assert llm.vertex_auth()[:2] == ("env-project", {"x-goog-user-project": "quota-project"})
    fake_adc(monkeypatch, FakeCredentials(), project="key-file-project")  # a service account: no quota project, no header
    assert llm.vertex_auth()[:2] == ("key-file-project", {})
    fake_adc(monkeypatch, FakeCredentials())
    with pytest.raises(SystemExit, match="GOOGLE_CLOUD_PROJECT"):
        llm.vertex_auth()


def test_vertex_without_credentials(monkeypatch):
    import google.auth
    from google.auth.exceptions import DefaultCredentialsError

    def no_credentials(scopes):
        raise DefaultCredentialsError("not found")
    monkeypatch.setattr(google.auth, "default", no_credentials)
    with pytest.raises(SystemExit, match="Application Default Credentials"):
        make_client(load(ModelConfig, "models", "teacher_flash_38_vertex"))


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
    # Gemini: thinking only shows up in total_tokens; no seed.
    ("teacher_flash_38", {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 97},
     {"model": "gemini-3.8-flash"}, 79, 76),
    # Gemini also reporting reasoning_tokens must not count the same thinking twice.
    ("teacher_flash_38", {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 97,
                          "completion_tokens_details": {"reasoning_tokens": 76}},
     {"model": "gemini-3.8-flash"}, 79, 76),
    # Agent Platform: called as publisher/model; unlike the Gemini API, it takes a seed.
    ("teacher_flash_38_vertex", {"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 97},
     {"model": "google/gemini-3.8-flash", "seed": 0}, 79, 76),
    # vLLM: thinking is inside completion_tokens; seed sent, called by HF id (what the server registers).
    ("student_qwen", {"prompt_tokens": 18, "completion_tokens": 79, "total_tokens": 97,
                      "completion_tokens_details": {"reasoning_tokens": 76}},
     {"model": "Qwen/Qwen3.5-9B", "seed": 0}, 79, 76),
])
def test_chat_per_backend(model_name, usage, kwargs, out, reasoning):
    import asyncio
    client, completions = fake_client(usage)
    r = asyncio.run(LLM(load(ModelConfig, "models", model_name), client).chat([], seed=0))
    assert (r.out_tokens, r.reasoning_tokens) == (out, reasoning)
    assert kwargs.items() <= completions.kwargs.items()
    assert ("seed" in completions.kwargs) == ("seed" in kwargs)


def test_max_tokens_replaces_the_models_cap():
    import asyncio
    client, completions = fake_client({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})
    model = LLM(load(ModelConfig, "models", "student_gemma_think"), client)
    asyncio.run(model.chat([], seed=0))
    assert completions.kwargs["max_tokens"] == 30000
    asyncio.run(model.chat([], seed=0, max_tokens=16384))  # e.g. the ReasoningBank judge
    assert completions.kwargs["max_tokens"] == 16384


def test_chat_without_completion_tokens():
    """Agent Platform sometimes leaves completion_tokens out of the usage; the thinking in total_tokens still counts."""
    import asyncio
    from types import SimpleNamespace as NS

    async def create(**kwargs):
        usage = NS(prompt_tokens=18, completion_tokens=None, total_tokens=97, completion_tokens_details=None)
        return NS(usage=usage, choices=[NS(finish_reason="stop", message=NS(content=None))])

    client = NS(chat=NS(completions=NS(create=create)))
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=0))
    assert (r.text, r.out_tokens, r.reasoning_tokens) == ("", 79, 79)


def empty_then(replies):
    """A client whose replies are, in turn: None (a choice with no message, as Agent Platform sometimes sends) or a text."""
    from types import SimpleNamespace as NS
    seeds = []

    async def create(**kwargs):
        seeds.append(kwargs.get("seed"))
        text = replies[min(len(seeds), len(replies)) - 1]
        usage = NS(prompt_tokens=18, completion_tokens=3, total_tokens=97, completion_tokens_details=None)
        message = None if text is None else NS(content=text)
        return NS(usage=usage, choices=[NS(finish_reason="stop" if text else "other", message=message)])

    return NS(chat=NS(completions=NS(create=create))), seeds


def test_reply_without_message_is_asked_again_with_another_seed():
    import asyncio
    client, seeds = empty_then([None, "391"])
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=5))
    assert r.text == "391" and seeds == [5, 6]


def test_reply_that_stays_without_message_is_empty_text():
    import asyncio
    from handoff.llm import EMPTY_REPLY_TRIES
    client, seeds = empty_then([None])
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=0))
    assert (r.text, r.finish_reason, r.out_tokens) == ("", "other", 79)
    assert len(seeds) == EMPTY_REPLY_TRIES
