import asyncio
from types import SimpleNamespace as NS

import pytest

from handoff import llm
from handoff.config import ModelConfig, load
from handoff.llm import LLM, make_llm


@pytest.fixture(autouse=True)
def no_real_env_file(tmp_path, monkeypatch):
    """Keep a developer's real .env and Google credentials out of these tests, and undo whatever load_dotenv sets."""
    monkeypatch.setattr(llm, "ENV_FILE", tmp_path / ".env")
    for name in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"):
        monkeypatch.setenv(name, "")  # records the original value so teardown restores it
        monkeypatch.delenv(name)


def test_client_finds_the_server_for_its_weights(monkeypatch):
    """serve_and_run.sbatch lists one server per model."""
    monkeypatch.setenv("HANDOFF_VLLM_URLS", "google/gemma-4-E4B-it=http://localhost:20001/v1 "
                                            "google/gemma-4-31B-it-qat-w4a16-ct=http://localhost:20002/v1")
    for name, url in [("student_gemma_think", "http://localhost:20001/v1"), ("teacher_proxy", "http://localhost:20002/v1")]:
        assert str(make_llm(load(ModelConfig, "models", name)).client.base_url).startswith(url)
    monkeypatch.setenv("HANDOFF_VLLM_URLS", "google/gemma-4-E4B-it=http://localhost:20001/v1")
    with pytest.raises(SystemExit, match="no vLLM server for google/gemma-4-31B-it-qat-w4a16-ct"):
        make_llm(load(ModelConfig, "models", "teacher_proxy"))


def fake_client():
    """A server that answers 391 after thinking, and records what it was asked."""
    asked = []

    async def create(**kwargs):
        asked.append(kwargs)
        usage = NS(prompt_tokens=18, completion_tokens=79, total_tokens=97, completion_tokens_details=NS(reasoning_tokens=76))
        return NS(usage=usage, choices=[NS(finish_reason="stop", message=NS(content="391"))])

    return NS(chat=NS(completions=NS(create=create))), asked


def test_chat_sends_the_models_settings_and_counts_tokens():
    """The model is called by its HF id (what the server registers), with the seed and the config's sampling; thinking
    is inside the output tokens."""
    client, asked = fake_client()
    model = LLM(load(ModelConfig, "models", "student_gemma_think"), client)
    r = asyncio.run(model.chat([], seed=0))
    assert (r.text, r.in_tokens, r.out_tokens, r.reasoning_tokens) == ("391", 18, 79, 76)
    assert asked[0]["model"] == "google/gemma-4-E4B-it" and asked[0]["seed"] == 0 and asked[0]["max_tokens"] == 30000
    assert asked[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}
    asyncio.run(model.chat([], seed=0, max_tokens=16384))  # e.g. the ReasoningBank judge
    assert asked[1]["max_tokens"] == 16384


def empty_then(replies):
    """A client whose replies are, in turn: None (a choice with no message, as Agent Platform sometimes sends) or a text."""
    seeds = []

    async def create(**kwargs):
        seeds.append(kwargs.get("seed"))
        text = replies[min(len(seeds), len(replies)) - 1]
        usage = NS(prompt_tokens=18, completion_tokens=3, total_tokens=97, completion_tokens_details=None)
        message = None if text is None else NS(content=text)
        return NS(usage=usage, choices=[NS(finish_reason="stop" if text else "other", message=message)])

    return NS(chat=NS(completions=NS(create=create))), seeds


def test_reply_without_message_is_asked_again_with_another_seed():
    client, seeds = empty_then([None, "391"])
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=5))
    assert r.text == "391" and seeds == [5, 6]


def test_reply_that_stays_without_message_is_empty_text():
    client, seeds = empty_then([None])
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=0))
    assert (r.text, r.finish_reason, r.out_tokens) == ("", "other", 79)
    assert len(seeds) == llm.EMPTY_REPLY_TRIES


class FakeCredentials:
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
    client = make_llm(load(ModelConfig, "models", "teacher_flash_38_vertex")).client
    assert str(client.base_url) == ("https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/"
                                    "endpoints/openapi/")
    assert client.default_headers["x-goog-user-project"] == "my-project"


def test_vertex_project_read_from_env_file(monkeypatch):
    """$GOOGLE_CLOUD_PROJECT can come from .env; google.auth.default then returns it as the project."""
    import google.auth
    llm.ENV_FILE.write_text("GOOGLE_CLOUD_PROJECT=from-file\n")
    monkeypatch.setattr(google.auth, "default", lambda scopes: (FakeCredentials(), llm.os.environ.get("GOOGLE_CLOUD_PROJECT")))
    client = make_llm(load(ModelConfig, "models", "teacher_flash_38_vertex")).client
    assert "/projects/from-file/" in str(client.base_url)


def test_vertex_token_is_refreshed_when_expired(monkeypatch):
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
        make_llm(load(ModelConfig, "models", "teacher_flash_38_vertex"))


def gemini_reply(usage):
    """A client that answers 391 with Gemini's usage, and records what it was asked."""
    asked = []

    async def create(**kwargs):
        asked.append(kwargs)
        return NS(usage=NS(**usage), choices=[NS(finish_reason="stop", message=NS(content="391"))])

    return NS(chat=NS(completions=NS(create=create))), asked


@pytest.mark.parametrize("details", [None, NS(reasoning_tokens=76)])
def test_vertex_thinking_counts_from_total_tokens(details):
    """Gemini leaves thinking out of completion_tokens and counts it in total_tokens; reasoning_tokens, when it is
    reported too, must not count the same thinking twice. Agent Platform is called as publisher/model, with a seed."""
    client, asked = gemini_reply({"prompt_tokens": 18, "completion_tokens": 3, "total_tokens": 97,
                                  "completion_tokens_details": details})
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=0))
    assert (r.text, r.out_tokens, r.reasoning_tokens) == ("391", 79, 76)
    assert asked[0]["model"] == "google/gemini-3.8-flash" and asked[0]["seed"] == 0


def test_chat_without_completion_tokens():
    """Agent Platform sometimes leaves completion_tokens out of the usage; the thinking in total_tokens still counts."""
    async def create(**kwargs):
        usage = NS(prompt_tokens=18, completion_tokens=None, total_tokens=97, completion_tokens_details=None)
        return NS(usage=usage, choices=[NS(finish_reason="stop", message=NS(content=None))])

    client = NS(chat=NS(completions=NS(create=create)))
    r = asyncio.run(LLM(load(ModelConfig, "models", "teacher_flash_38_vertex"), client).chat([], seed=0))
    assert (r.text, r.out_tokens, r.reasoning_tokens) == ("", 79, 79)
