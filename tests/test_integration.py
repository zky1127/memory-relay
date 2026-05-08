"""Smoke test: run the full pipeline with a real API key.

Requires DEEPSEEK_API_KEY env var. Skip otherwise.
"""

import os
import pytest

from memory_relay.config import Config
from memory_relay.relay import RelayLoop


@pytest.mark.integration
class TestFullPipeline:
    def test_end_to_end_short_conversation(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            pytest.skip("DEEPSEEK_API_KEY not set")

        config = Config(api_key=api_key, context_limit=8000)
        loop = RelayLoop(
            system_prompt="You are a helpful assistant. Reply in one sentence.",
            config=config,
        )

        r1 = loop.chat("Hello, my name is Alice.")
        assert len(r1) > 0
        assert loop.total_messages == 3  # system + user + assistant

        r2 = loop.chat("What is my name?")
        assert "Alice" in r2.lower() or "alice" in r2.lower()

        r3 = loop.chat("I use Python 3.12 for my project.")
        assert len(r3) > 0

        r4 = loop.chat("What Python version did I say I use?")
        assert "3.12" in r4

        assert loop.relay_count >= 0

    def test_emotion_monitor_integration(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            pytest.skip("DEEPSEEK_API_KEY not set")

        config = Config(api_key=api_key, context_limit=8000)
        loop = RelayLoop(
            system_prompt="You are a Python tutor.",
            config=config,
        )

        result = loop.emotion.analyze(
            "算了，跟你说不明白",
            [
                {"role": "assistant", "content": "你试试改一下变量名"},
                {"role": "user", "content": "我已经改了，还是不行"},
            ],
        )
        assert result["status"] == "negative"
        assert result["cause"] is not None
        assert result["fix"] is not None
