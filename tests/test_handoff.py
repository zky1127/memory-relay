from memory_relay.handoff import Handoff
from memory_relay.agent import Agent
from memory_relay.config import Config


class TestHandoff:
    def test_handoff_creates_new_agent(self):
        old = Agent(system_prompt="You are a Python tutor.", api_key="sk-test")
        old._messages.append({"role": "user", "content": "How to reverse list?"})
        old._messages.append({"role": "assistant", "content": "Use [::-1]"})

        handoff = Handoff(api_key="sk-test")
        relay_prompt = "## 你的身份\nPython tutor\n## 当前任务\n教列表操作"
        new_agent = handoff.execute(old, relay_prompt)

        assert new_agent is not old
        assert new_agent.system_prompt == relay_prompt
        assert len(new_agent.messages) == 1
        assert new_agent.messages[0]["role"] == "system"
        assert new_agent.messages[0]["content"] == relay_prompt

    def test_handoff_preserves_api_key(self):
        cfg = Config(api_key="sk-custom")
        old = Agent(system_prompt="Test", api_key="sk-custom", config=cfg)
        handoff = Handoff(api_key="sk-custom", config=cfg)
        new_agent = handoff.execute(old, "New system prompt")
        assert new_agent.config.api_key == "sk-custom"

    def test_handoff_clears_old_messages(self):
        old = Agent(system_prompt="Original", api_key="sk-test")
        old._messages = [
            {"role": "system", "content": "Original"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
        ]
        handoff = Handoff(api_key="sk-test")
        new_agent = handoff.execute(old, "Compressed context")
        assert len(new_agent.messages) == 1
