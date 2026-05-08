import os
from dataclasses import dataclass, field


@dataclass
class Config:
    model: str = "deepseek-chat"
    api_key: str = field(default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY", ""))
    base_url: str = field(default_factory=lambda: os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    context_limit: int = 65536
    compress_threshold_1: float = 0.6
    compress_threshold_2: float = 0.8
    compress_threshold_3: float = 0.9
    max_relay_prompt_tokens: int = 800
    emotion_lookback_rounds: int = 3

    def __post_init__(self):
        if "deepseek" in self.model:
            # Only apply deepseek default if context_limit wasn't explicitly overridden
            if self.context_limit is None or self.context_limit > 65536:
                self.context_limit = 65536
