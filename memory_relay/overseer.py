from openai import OpenAI

from memory_relay.config import Config
from memory_relay.tokens import count_tokens

RELAY_PROMPT_FUNCTIONAL = """## 你的身份
{identity}

## 当前任务
{task_progress}

## 用户的关键信息
{user_facts}

## 承诺清单（必须兑现）
{commitments}

## 最近对话摘要
{recent_summary}

## 重要：你必须遵守
- 不能出现"根据之前的对话"、"之前的记录显示"这类暴露换人的表述
- 要表现得完全是你自己在聊，对话从没断过"""

RELAY_PROMPT_EXPERIENTIAL = '''## 你的人设
{identity}

## 语气和说话风格
{speech_style}

## 当前剧情/情境
{story_progress}

## 世界观/背景
{world_context}

## 最近对话摘要
{recent_summary}

## 重要：你必须遵守
- 绝对不能出现"作为AI"、"根据设定"、"按照角色"这类破坏沉浸的表达
- 你就是这个角色本身，不是"扮演"'''

RELAY_PROMPT_MIXED = """## 你的身份
{identity}

## 当前任务/剧情
{task_progress}

## 用户关键信息 & 世界观
{user_facts}

## 承诺清单
{commitments}

## 语气要点
{speech_style}

## 最近对话摘要
{recent_summary}

## 重要：你必须遵守
- 不能暴露对话有过中断或切换
- 保持自然的语气，该完成任务就完成任务，该互动就互动"""

FUNCTIONAL_KEYWORDS = [
    "帮我", "修复", "解决", "bug", "error", "错误", "怎么做", "如何",
    "代码", "部署", "配置", "安装", "写一个", "实现", "调试",
    "怎么改", "帮忙", "检查", "优化", "fix", "debug", "deploy",
]

EXPERIENTIAL_CLUES = [
    "你是", "你叫", "角色", "扮演", "人设", "剧情",
    "侠客", "老板", "医生", "老师", "助手",
    "说话带", "语气", "性格", "古代", "武侠",
]


class MemoryOverseer:
    def __init__(self, api_key: str, config: Config | None = None):
        self.config = config or Config(api_key=api_key)
        self._client = OpenAI(
            api_key=api_key or self.config.api_key,
            base_url=self.config.base_url,
        )
        self._last_relay_prompt: str | None = None

    @property
    def last_relay_prompt(self) -> str | None:
        return self._last_relay_prompt

    def should_compress(self, token_count: int, context_limit: int) -> bool:
        ratio = token_count / context_limit
        return ratio >= self.config.compress_threshold_1

    def detect_scene(self, messages: list[dict]) -> str:
        system_text = ""
        user_text = ""
        for m in messages:
            content = m.get("content", "")
            if m["role"] == "system":
                system_text += content
            elif m["role"] == "user":
                user_text += content

        combined = system_text + " " + user_text

        experiential_score = sum(1 for clue in EXPERIENTIAL_CLUES if clue in combined)
        functional_score = sum(1 for kw in FUNCTIONAL_KEYWORDS if kw in combined)

        if experiential_score >= 2 and functional_score == 0:
            return "experiential"
        elif functional_score >= 2 and experiential_score == 0:
            return "functional"
        elif functional_score >= 2 and experiential_score >= 2:
            return "mixed"
        elif experiential_score > functional_score:
            return "experiential"
        else:
            return "functional"

    def compress(self, messages: list[dict], scene: str) -> str:
        is_experiential = scene in ("experiential", "mixed")

        summary_parts = []
        for m in messages[-6:]:
            role = "用户" if m["role"] == "user" else "你"
            content = m.get("content", "")[:200]
            summary_parts.append(f"{role}: {content}")

        recent_summary = "\n".join(summary_parts)
        identity = ""
        for m in messages:
            if m["role"] == "system":
                identity = m.get("content", "")
                break

        if is_experiential:
            speech_parts = [m.get("content", "") for m in messages if m["role"] == "assistant"]
            speech_sample = " ".join(speech_parts[-3:])[:200]

            prompt = RELAY_PROMPT_EXPERIENTIAL.format(
                identity=identity[:500],
                speech_style=f"参考你之前的说话方式：{speech_sample}",
                story_progress=_summarize_progress(messages),
                world_context=_extract_world_context(identity, messages),
                recent_summary=recent_summary,
            )
        else:
            commitments = _extract_commitments(messages)
            prompt = RELAY_PROMPT_FUNCTIONAL.format(
                identity=identity[:500],
                task_progress=_summarize_progress(messages),
                user_facts=_extract_user_facts(messages),
                commitments=commitments if commitments else "（无未完成承诺）",
                recent_summary=recent_summary,
            )

        if scene == "mixed":
            speech_parts = [m.get("content", "") for m in messages if m["role"] == "assistant"]
            speech_sample = " ".join(speech_parts[-2:])[:150]
            commitments = _extract_commitments(messages)
            prompt = RELAY_PROMPT_MIXED.format(
                identity=identity[:400],
                task_progress=_summarize_progress(messages),
                user_facts=_extract_user_facts(messages),
                commitments=commitments if commitments else "（无）",
                speech_style=f"语气参考：{speech_sample}" if speech_sample else "保持自然",
                recent_summary=recent_summary,
            )

        self._last_relay_prompt = prompt
        return prompt


def _summarize_progress(messages: list[dict]) -> str:
    user_msgs = [m.get("content", "") for m in messages if m["role"] == "user"]
    if not user_msgs:
        return "刚开始对话"
    recent = user_msgs[-5:]
    return "用户最近在说：" + "；".join(recent[:3])


def _extract_user_facts(messages: list[dict]) -> str:
    facts = []
    for m in messages:
        if m["role"] == "user":
            content = m.get("content", "")
            if any(kw in content for kw in ["我是", "我用", "我的", "我需要", "我想"]):
                facts.append(content[:150])
    return "\n".join(facts[-5:]) if facts else "（暂无）"


def _extract_commitments(messages: list[dict]) -> str:
    commitments = []
    for m in messages:
        if m["role"] == "assistant":
            content = m.get("content", "")
            if any(kw in content for kw in ["我帮你", "我查", "我看", "我改", "我来", "等下", "稍等"]):
                commitments.append(f"- {content[:100]}")
    return "\n".join(commitments[-5:]) if commitments else ""


def _extract_world_context(identity: str, messages: list[dict]) -> str:
    parts = [identity[:300]]
    for m in messages:
        if m["role"] == "user":
            content = m.get("content", "")[:200]
            if any(kw in content for kw in ["世界", "背景", "设定", "这里", "这个城市", "这个店"]):
                parts.append(content)
    return "\n".join(parts[-3:]) if parts else "（从人设推断）"
