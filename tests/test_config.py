from memory_relay.config import Config


class TestConfig:
    def test_defaults(self):
        c = Config()
        assert c.model == "deepseek-chat"
        assert c.context_limit == 65536
        assert c.compress_threshold_1 == 0.6
        assert c.compress_threshold_2 == 0.8
        assert c.compress_threshold_3 == 0.9
        assert c.max_relay_prompt_tokens == 800
        assert c.emotion_lookback_rounds == 3

    def test_from_env(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-abc")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://custom.api/v1")
        c = Config()
        assert c.api_key == "sk-abc"
        assert c.base_url == "https://custom.api/v1"

    def test_context_limit_for_model(self):
        c = Config(model="deepseek-chat")
        assert c.context_limit == 65536
        c2 = Config(model="deepseek-reasoner")
        assert c2.context_limit == 65536
