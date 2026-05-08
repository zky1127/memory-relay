from memory_relay.agent import Agent
from memory_relay.config import Config


class Handoff:
    def __init__(self, api_key: str, config: Config | None = None):
        self.config = config or Config(api_key=api_key)

    def execute(self, old_agent: Agent, relay_prompt: str) -> Agent:
        new_agent = Agent(
            system_prompt=relay_prompt,
            api_key=self.config.api_key,
            config=self.config,
        )
        return new_agent
