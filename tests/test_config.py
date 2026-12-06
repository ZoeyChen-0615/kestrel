from kestrel.config import Settings


def clear(monkeypatch):
    import os
    for name in list(os.environ):
        if name.startswith("KESTREL_"):
            monkeypatch.delenv(name)


def test_only_the_api_key_is_needed(monkeypatch, tmp_path):
    clear(monkeypatch)
    (tmp_path / ".env").write_text("KESTREL_API_KEY=sk-test\n")
    s = Settings.from_env(tmp_path / ".env")
    assert s.base_url == "https://api.openai.com/v1" and s.model == "gpt-4.1-mini"
    assert s.context_window == 128000 and s.approval == "ask"
    assert s.embedding_key == "sk-test"            # embeddings reuse the chat key on the same endpoint


def test_empty_values_fall_back_to_defaults(monkeypatch, tmp_path):
    clear(monkeypatch)
    (tmp_path / ".env").write_text("KESTREL_API_KEY=k\nKESTREL_MODEL=\nKESTREL_BASE_URL=\n")
    s = Settings.from_env(tmp_path / ".env")
    assert s.model == "gpt-4.1-mini" and s.base_url == "https://api.openai.com/v1"


def test_other_provider_does_not_leak_the_chat_key_to_the_embedding_endpoint():
    s = Settings(base_url="https://api.example.com/v1", api_key="chat-key")
    assert s.embedding_key == ""                   # different endpoint: offline fallback, key is not sent to OpenAI


def test_explicit_embedding_key_wins():
    s = Settings(api_key="chat-key", embed_api_key="embed-key")
    assert s.embedding_key == "embed-key"
