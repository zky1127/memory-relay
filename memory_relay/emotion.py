"""EmotionMonitor — outermost sentinel that analyzes user messages for emotional signals.

Status levels:
- stable: normal, no action
- mild: slight confusion/hesitation, observe
- negative: frustration/anger/disappointment, trigger root cause diagnosis

When negative emotion is detected, it diagnoses which break type occurred
and suggests a fix for the relay system.
"""

NEGATIVE_SIGNALS = [
    "算了",
    "跟你说不明白",
    "你又忘了",
    "你听不懂",
    "不跟你说了",
    "算了不指望",
    "你不行",
    "完全不对",
    "差远了",
    "你每次都",
    "你又来",
    "烦死了",
    "你能不能记住",
    "我不是说了",
    "我刚才说了",
    "我不是说过",
    "你怎么又",
]

MILD_SIGNALS = [
    "不太懂",
    "没明白",
    "啥意思",
    "什么意思",
    "不太确定",
    "嗯...",
    "额",
    "emmm",
    "等等",
]


class EmotionMonitor:
    """Analyze user messages for emotional signals and diagnose issues."""

    def analyze(self, user_message: str, recent_messages: list[dict]) -> dict:
        """Analyze a user message and return a status report.

        Args:
            user_message: The latest user message.
            recent_messages: Recent conversation history (list of message dicts).

        Returns:
            A dict with status, cause, and fix keys.
        """
        status = self._detect_status(user_message)

        if status == "stable":
            return {"status": "stable", "cause": None, "fix": None}

        if status == "mild":
            return {
                "status": "mild",
                "cause": None,
                "fix": None,
                "note": "观察中，暂不干预",
            }

        cause = self._diagnose(user_message, recent_messages)
        fix = self._suggest_fix(cause)
        return {"status": "negative", "cause": cause, "fix": fix}

    def _detect_status(self, user_message: str) -> str:
        """Detect overall emotional status based on signal keywords."""
        for signal in NEGATIVE_SIGNALS:
            if signal in user_message:
                return "negative"
        for signal in MILD_SIGNALS:
            if signal in user_message:
                return "mild"
        return "stable"

    def _diagnose(self, user_message: str, recent_messages: list[dict]) -> dict:
        """Diagnose the type of break when negative emotion is detected."""
        user_refs_previous = any(
            kw in user_message
            for kw in ["刚才", "之前", "上次", "我说了", "我说过", "你不是"]
        )
        if user_refs_previous:
            return {
                "type": "memory_break",
                "detail": "用户提到之前说过的内容没有被记住",
            }

        ai_last = ""
        for m in reversed(recent_messages):
            if m["role"] == "assistant":
                ai_last = m.get("content", "")
                break

        if _is_irrelevant_response(ai_last, user_message):
            return {
                "type": "attention_break",
                "detail": "AI 最后的回复和用户当前问题不匹配",
            }

        return {
            "type": "understanding_break",
            "detail": "用户认为 AI 没有理解自己的意思",
        }

    def _suggest_fix(self, cause: dict) -> dict:
        """Suggest a remediation action based on the diagnosed break type."""
        fixes = {
            "memory_break": {
                "action": "inject_memory",
                "detail": "通知 AI-B 在下次压缩时补注用户提到过但被遗忘的信息",
            },
            "attention_break": {
                "action": "mark_context",
                "detail": "标记当前轮次，下次接力时提高这段的权重",
            },
            "understanding_break": {
                "action": "clarify",
                "detail": "建议 AI-A 用更直接的方式确认用户意图",
            },
            "persona_break": {
                "action": "reinforce_persona",
                "detail": "通知 AI-B 在接力 prompt 中强化人设约束",
            },
        }
        return fixes.get(cause["type"], {"action": "observe", "detail": "继续观察"})


def _is_irrelevant_response(ai_reply: str, user_message: str) -> bool:
    """Check if the AI's last reply appears irrelevant to the user's message."""
    if not ai_reply:
        return False
    user_words = set(user_message[:50])
    ai_words = set(ai_reply[:100])
    overlap = user_words & ai_words
    return len(overlap) < 2
