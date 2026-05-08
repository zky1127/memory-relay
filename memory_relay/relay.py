from memory_relay.agent import Agent
from memory_relay.overseer import MemoryOverseer
from memory_relay.handoff import Handoff
from memory_relay.emotion import EmotionMonitor
from memory_relay.commitment import CommitmentFilter
from memory_relay.config import Config


class RelayLoop:
    def __init__(self, system_prompt: str, config: Config | None = None):
        self.config = config or Config()
        self.original_system_prompt = system_prompt

        self.agent = Agent(
            system_prompt=system_prompt,
            api_key=self.config.api_key,
            config=self.config,
        )
        self.overseer = MemoryOverseer(
            api_key=self.config.api_key,
            config=self.config,
        )
        self.handoff = Handoff(
            api_key=self.config.api_key,
            config=self.config,
        )
        self.emotion = EmotionMonitor()
        self.commitment_filter = CommitmentFilter()

        self._relay_count = 0
        self._compression_cache: str | None = None

    def chat(self, user_message: str) -> str:
        emotion_result = self.emotion.analyze(
            user_message, self.agent.messages
        )

        if emotion_result["status"] == "negative" and emotion_result["fix"]:
            self._handle_emotion_fix(emotion_result)

        if self._should_relay():
            self._execute_relay()

        raw_response = self.agent.chat(user_message)

        filtered_response, new_commitments = self.commitment_filter.filter(
            raw_response, self.agent.messages
        )

        if self._compression_needs_update():
            self._update_compression()

        return filtered_response

    def _should_relay(self) -> bool:
        return self.overseer.should_compress(
            self.agent.token_count, self.config.context_limit
        )

    def _execute_relay(self):
        scene = self.overseer.detect_scene(self.agent.messages)
        relay_prompt = self.overseer.compress(self.agent.messages, scene)
        self.agent = self.handoff.execute(self.agent, relay_prompt)
        self._relay_count += 1
        self._compression_cache = None

    def _compression_needs_update(self) -> bool:
        if self.agent.token_count < self.config.context_limit * self.config.compress_threshold_1:
            return False
        if self._compression_cache is not None:
            return False
        return True

    def _update_compression(self):
        scene = self.overseer.detect_scene(self.agent.messages)
        self._compression_cache = self.overseer.compress(self.agent.messages, scene)

    def _handle_emotion_fix(self, emotion_result: dict):
        fix = emotion_result["fix"]
        if fix["action"] == "inject_memory":
            self._update_compression()
        elif fix["action"] == "reinforce_persona":
            scene = self.overseer.detect_scene(self.agent.messages)
            if scene in ("experiential", "mixed"):
                self._compression_cache = self.overseer.compress(
                    self.agent.messages, scene
                )

    @property
    def total_messages(self) -> int:
        return len(self.agent.messages)

    @property
    def relay_count(self) -> int:
        return self._relay_count
