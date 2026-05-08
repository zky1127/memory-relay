from memory_relay.relay import RelayLoop
from memory_relay.config import Config


class TestRelayLoop:
    def test_init_creates_modules(self):
        cfg = Config(api_key="sk-test", context_limit=12000)
        loop = RelayLoop(
            system_prompt="You are a helpful assistant.",
            config=cfg,
        )
        assert loop.agent is not None
        assert loop.overseer is not None
        assert loop.handoff is not None
        assert loop.emotion is not None
        assert loop.commitment_filter is not None
        assert loop.agent.system_prompt == "You are a helpful assistant."

    def test_lightweight_chat_no_relay_needed(self):
        cfg = Config(api_key="sk-test", context_limit=12000)
        loop = RelayLoop(
            system_prompt="Reply with exactly one word.",
            config=cfg,
        )
        loop.agent._client = None
        loop.agent._messages = [
            {"role": "system", "content": "Reply with exactly one word."},
            {"role": "user", "content": "Say hello"},
        ]
        loop.agent._messages.append(
            {"role": "assistant", "content": "Hello"}
        )

        emotion_result = loop.emotion.analyze("Good", loop.agent.messages)
        assert emotion_result["status"] == "stable"

        should_relay = loop._should_relay()
        assert should_relay is False

    def test_relay_triggers_when_threshold_hit(self):
        cfg = Config(api_key="sk-test", context_limit=1000)
        loop = RelayLoop(
            system_prompt="You are helpful.",
            config=cfg,
        )
        loop.agent._messages = [
            {"role": "system", "content": "You are helpful."},
        ]
        # Each ~8 chars ≈ 1 token for BPE encoding; need ~600 tokens for threshold
        # with context_limit=1000 and compress_threshold_1=0.6
        long_text = "x" * 5000
        loop.agent._messages.append({"role": "user", "content": long_text})
        loop.agent._messages.append({"role": "assistant", "content": long_text})

        assert loop._should_relay() is True

    def test_relay_preserves_original_system_prompt(self):
        cfg = Config(api_key="sk-test", context_limit=1000)
        loop = RelayLoop(
            system_prompt="You are Lin, a barista.",
            config=cfg,
        )
        assert loop.original_system_prompt == "You are Lin, a barista."


class TestRelayLoopEdgeCases:
    def test_empty_user_message(self):
        cfg = Config(api_key="sk-test")
        loop = RelayLoop(system_prompt="Test", config=cfg)
        emotion = loop.emotion.analyze("", [])
        assert emotion["status"] == "stable"
