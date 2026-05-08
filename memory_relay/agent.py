from openai import OpenAI

from memory_relay.config import Config
from memory_relay.tokens import count_messages_tokens


class Agent:
    def __init__(self, system_prompt: str, api_key: str, config: Config | None = None):
        self.config = config or Config(api_key=api_key)
        self.system_prompt = system_prompt
        self._messages = [{"role": "system", "content": system_prompt}]
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
        )

    @property
    def messages(self) -> list[dict]:
        return list(self._messages)

    @property
    def token_count(self) -> int:
        return count_messages_tokens(self._messages)

    def chat(self, user_message: str) -> str:
        self._messages.append({"role": "user", "content": user_message})
        response = self._client.chat.completions.create(
            model=self.config.model,
            messages=self._messages,
        )
        reply = response.choices[0].message.content
        self._messages.append({"role": "assistant", "content": reply})
        return reply
