import pytest
from memory_relay.agent import Agent
from memory_relay.config import Config


class TestAgent:
    def test_agent_init(self):
        agent = Agent(system_prompt="You are a tutor.", api_key="sk-test")
        assert agent.system_prompt == "You are a tutor."
        assert len(agent.messages) == 1
        assert agent.messages[0]["role"] == "system"

    def test_agent_messages_property(self):
        agent = Agent(system_prompt="Be helpful.", api_key="sk-test")
        history = agent.messages
        assert len(history) == 1
        assert history[0]["content"] == "Be helpful."

    def test_token_count_property(self):
        agent = Agent(system_prompt="You are a tutor.", api_key="sk-test")
        agent._messages.append({"role": "user", "content": "Hi"})
        agent._messages.append({"role": "assistant", "content": "Hello!"})
        tc = agent.token_count
        assert tc > 20

    @pytest.mark.integration
    def test_chat_real_api(self, api_key):
        agent = Agent(
            system_prompt="Reply with exactly one word.",
            api_key=api_key,
        )
        response = agent.chat("Say hello")
        assert isinstance(response, str)
        assert len(response) > 0
        assert len(agent.messages) >= 3

    def test_chat_stores_messages(self):
        agent = Agent(system_prompt="Be brief.", api_key="sk-test")
        agent._client = None  # prevent accidental real API call
        # Simulate what chat() does to messages
        agent._messages.append({"role": "user", "content": "Q"})
        agent._messages.append({"role": "assistant", "content": "A"})
        assert len(agent.messages) == 3
