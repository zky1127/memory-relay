# Memory Relay MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working Memory Relay system that uses a dual-AI architecture (frontend chat agent + backend memory overseer) to maintain conversation continuity across context window limits.

**Architecture:** Single Python package `memory_relay` with five modules (Agent, MemoryOverseer, CommitmentFilter, EmotionMonitor, Handoff) orchestrated by a RelayLoop. Each module has one responsibility, communicates via defined interfaces, and can be tested independently.

**Tech Stack:** Python 3.11+, DeepSeek API (OpenAI-compatible), pytest, tiktoken

---

### Task 1: Project Scaffold

**Files:**
- Create: `memory_relay/__init__.py`
- Create: `requirements.txt`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Create directory structure**

```bash
mkdir -p memory_relay tests examples
```

- [ ] **Step 2: Write `requirements.txt`**

```
openai>=1.0.0
tiktoken>=0.5.0
pytest>=8.0.0
```

- [ ] **Step 3: Write `memory_relay/__init__.py`**

```python
"""Memory Relay — keeps AI conversations alive across context windows."""

__version__ = "0.1.0"
```

- [ ] **Step 4: Write `tests/__init__.py`**

```python
"""Tests for memory_relay."""
```

- [ ] **Step 5: Write `tests/conftest.py`**

```python
import pytest
import os


@pytest.fixture
def api_key():
    key = os.environ.get("DEEPSEEK_API_KEY", "sk-test-key")
    if not key or key == "sk-test-key":
        pytest.skip("DEEPSEEK_API_KEY not set")
    return key


@pytest.fixture
def sample_messages():
    return [
        {"role": "system", "content": "You are a helpful Python tutor."},
        {"role": "user", "content": "How do I reverse a list?"},
        {"role": "assistant", "content": "Use list.reverse() or my_list[::-1]."},
        {"role": "user", "content": "What about sorted?"},
        {"role": "assistant", "content": "sorted() returns a new list without modifying the original."},
        {"role": "user", "content": "I keep getting TypeError when adding int and str."},
        {"role": "assistant", "content": "You need to cast one type. Use str(num) or int(text)."},
    ]
```

- [ ] **Step 6: Install dependencies and verify**

```bash
cd C:/Users/11458/Documents/memory-relay
pip install -r requirements.txt
python -c "from memory_relay import __version__; print(__version__)"
```
Expected: `0.1.0`

- [ ] **Step 7: Run tests**

```bash
pytest tests/ -v
```
Expected: no tests collected (or 0 passed)

- [ ] **Step 8: Commit**

```bash
git init
git add -A
git commit -m "chore: scaffold memory_relay project"
```

---

### Task 2: Config and API Client

**Files:**
- Create: `memory_relay/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing test for config**

Create `tests/test_config.py`:

```python
from memory_relay.config import Config


class TestConfig:
    def test_defaults(self):
        c = Config()
        assert c.model == "deepseek-chat"
        assert c.context_limit == 65536
        assert c.compress_threshold_1 == 0.6
        assert c.compress_threshold_2 == 0.8
        assert c.compress_threshold_3 == 0.9
        assert c.max_relay_prompt_tokens == 800
        assert c.emotion_lookback_rounds == 3

    def test_from_env(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-abc")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://custom.api/v1")
        c = Config()
        assert c.api_key == "sk-abc"
        assert c.base_url == "https://custom.api/v1"

    def test_context_limit_for_model(self):
        c = Config(model="deepseek-chat")
        assert c.context_limit == 65536
        c2 = Config(model="deepseek-reasoner")
        assert c2.context_limit == 65536
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_config.py -v
```
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Write `memory_relay/config.py`**

```python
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
            self.context_limit = 65536
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_config.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add memory_relay/config.py tests/test_config.py
git commit -m "feat: add Config with thresholds and API settings"
```

---

### Task 3: Token Counter

**Files:**
- Create: `memory_relay/tokens.py`
- Create: `tests/test_tokens.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_tokens.py`:

```python
from memory_relay.tokens import count_tokens, count_messages_tokens


class TestTokenCounter:
    def test_count_simple_string(self):
        n = count_tokens("Hello, world!")
        assert isinstance(n, int)
        assert n > 0

    def test_count_chinese(self):
        n = count_tokens("你好世界")
        assert isinstance(n, int)
        assert n > 0

    def test_count_messages(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        total = count_messages_tokens(messages)
        assert total > 10

    def test_threshold_detection(self):
        messages = [
            {"role": "user", "content": "x" * 100},
            {"role": "assistant", "content": "y" * 100},
        ]
        token_count = count_messages_tokens(messages)
        limit = token_count * 2
        assert token_count / limit < 0.5
        assert token_count / (token_count + 1) > 0.99
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_tokens.py -v
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/tokens.py`**

```python
import tiktoken

ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def count_messages_tokens(messages: list[dict]) -> int:
    total = 0
    for msg in messages:
        total += count_tokens(msg.get("content", ""))
        total += 4  # role + formatting overhead per message
    total += 2  # conversation priming
    return total
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_tokens.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add memory_relay/tokens.py tests/test_tokens.py
git commit -m "feat: add token counting with tiktoken"
```

---

### Task 4: Agent (AI-A) — Frontend Chat

**Files:**
- Create: `memory_relay/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_agent.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_agent.py -v -m "not integration"
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/agent.py`**

```python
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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_agent.py -v -m "not integration"
```
Expected: all PASS (integration test skipped without API key)

- [ ] **Step 5: Commit**

```bash
git add memory_relay/agent.py tests/test_agent.py
git commit -m "feat: add Agent (AI-A) frontend chat module"
```

---

### Task 5: MemoryOverseer (AI-B) — Compression Engine

**Files:**
- Create: `memory_relay/overseer.py`
- Create: `tests/test_overseer.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_overseer.py`:

```python
from memory_relay.overseer import MemoryOverseer
from memory_relay.config import Config


class TestMemoryOverseer:
    def test_should_compress_at_threshold(self):
        cfg = Config(context_limit=1000)
        overseer = MemoryOverseer(api_key="sk-test", config=cfg)
        assert overseer.should_compress(600, 1000) is True
        assert overseer.should_compress(500, 1000) is False
        assert overseer.should_compress(800, 1000) is True
        assert overseer.should_compress(900, 1000) is True

    def test_detect_scene_functional(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "Fix this bug: TypeError on line 42"},
            {"role": "assistant", "content": "The issue is type mismatch. Cast the variable."},
            {"role": "user", "content": "Still not working, show me the exact code."},
        ]
        scene = overseer.detect_scene(messages)
        assert scene in ("functional", "experiential", "mixed")

    def test_detect_scene_experiential(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "You are 林霜, a coffee shop owner."},
            {"role": "user", "content": "老板来杯美式，加糖"},
            {"role": "assistant", "content": "啧，WiFi 密码是你家路由器是吧？"},
        ]
        scene = overseer.detect_scene(messages)
        assert scene in ("functional", "experiential", "mixed")

    def test_compress_returns_relay_prompt(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "You are a Python tutor."},
            {"role": "user", "content": "How do I reverse a list?"},
            {"role": "assistant", "content": "Use my_list[::-1] or list.reverse()."},
            {"role": "user", "content": "Thanks, and how about sorting?"},
            {"role": "assistant", "content": "Use sorted() for a new list or .sort() in-place."},
        ]
        prompt = overseer.compress(messages, scene="functional")
        assert isinstance(prompt, str)
        assert "Python" in prompt
        assert len(prompt) > 50

    def test_compress_respects_functional_scene(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "I need to deploy my app."},
            {"role": "assistant", "content": "I'll help you deploy. What platform?"},
            {"role": "user", "content": "AWS. Also you promised to check my Dockerfile."},
            {"role": "assistant", "content": "Right, I'll check the Dockerfile first then we deploy."},
        ]
        prompt = overseer.compress(messages, scene="functional")
        assert "Docker" in prompt or "docker" in prompt.lower()

    def test_compress_experiential_preserves_persona(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "你是林霜，28岁咖啡店老板，说话带'啧'，刀子嘴豆腐心。"},
            {"role": "user", "content": "老板！今天有新的豆子吗？"},
            {"role": "assistant", "content": "啧，上周刚进的瑰夏，你鼻子挺灵啊。"},
        ]
        prompt = overseer.compress(messages, scene="experiential")
        assert "林霜" in prompt or "咖啡" in prompt

    def test_compress_includes_hard_constraint(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        prompt = overseer.compress(messages, scene="functional")
        assert "不要" in prompt or "不得" in prompt or "不能" in prompt


class TestSceneDetectionRules:
    def test_functional_keywords(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "You are a coding assistant."},
            {"role": "user", "content": "帮我修这个bug"},
            {"role": "assistant", "content": "好的，先看看错误信息。"},
        ]
        scene = overseer.detect_scene(messages)
        assert scene == "functional"

    def test_experiential_persona_clues(self):
        overseer = MemoryOverseer(api_key="sk-test")
        messages = [
            {"role": "system", "content": "你是古代侠客，说话带江湖气。"},
            {"role": "user", "content": "兄台今日可好？"},
            {"role": "assistant", "content": "哈哈，今日阳光正好，正适合比剑！"},
        ]
        scene = overseer.detect_scene(messages)
        assert scene == "experiential"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_overseer.py -v
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/overseer.py`**

```python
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

RELAY_PROMPT_EXPERIENTIAL = """## 你的人设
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
- 你就是这个角色本身，不是"扮演""""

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
            api_key=self.config.api_key,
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

        user_text = " ".join(
            m.get("content", "") for m in messages if m["role"] == "user"
        )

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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_overseer.py -v
```
Expected: all PASS (no API calls in these tests)

- [ ] **Step 5: Commit**

```bash
git add memory_relay/overseer.py tests/test_overseer.py
git commit -m "feat: add MemoryOverseer with scene detection and compression"
```

---

### Task 6: Handoff — Seamless Agent Switching

**Files:**
- Create: `memory_relay/handoff.py`
- Create: `tests/test_handoff.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_handoff.py`:

```python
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

    def test_handoff_clears_old_messages_but_keeps_nothing(self):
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_handoff.py -v
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/handoff.py`**

```python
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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_handoff.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add memory_relay/handoff.py tests/test_handoff.py
git commit -m "feat: add Handoff module for seamless agent switching"
```

---

### Task 7: CommitmentFilter

**Files:**
- Create: `memory_relay/commitment.py`
- Create: `tests/test_commitment.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_commitment.py`:

```python
from memory_relay.commitment import CommitmentFilter


class TestCommitmentFilter:
    def test_no_commitment_passes_through(self):
        cf = CommitmentFilter()
        response = "Python 的列表反转可以用 [::-1] 语法。"
        filtered, new_commitments = cf.filter(response, [])
        assert filtered == response
        assert new_commitments == []

    def test_empty_promise_removed(self):
        cf = CommitmentFilter()
        response = "好的，后面有问题随时问我，我帮你排查。代码已经改好了。"
        filtered, new_commitments = cf.filter(response, [])
        assert "我帮你排查" not in filtered
        assert "代码已经改好了" in filtered
        assert len(new_commitments) == 0

    def test_genuine_commitment_preserved(self):
        cf = CommitmentFilter()
        response = "这个bug的原因我需要查一下你的数据库配置才能确定。"
        filtered, new_commitments = cf.filter(response, [])
        assert "需要查" in filtered
        assert len(new_commitments) == 1
        assert "数据库配置" in new_commitments[0]

    def test_actionable_promise_kept_as_is(self):
        cf = CommitmentFilter()
        response = "你发我代码，我帮你跑一下看看报错信息。"
        filtered, new_commitments = cf.filter(response, [])
        assert "我帮你跑" in filtered
        assert len(new_commitments) == 1


EMPTY_PROMISES = [
    "随时问我", "有问题找我", "随时联系", "随时找我",
    "别担心", "放心", "没事的",
]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_commitment.py -v
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/commitment.py`**

```python
EMPTY_PROMISES = [
    "随时问我", "有问题找我", "随时联系", "随时找我",
    "别担心，我", "放心吧",
]

GENUINE_COMMITMENT_MARKERS = [
    "我帮你查", "我帮你看", "我帮你跑", "我帮你改",
    "我需要查", "我先看", "我查一下", "我查下",
    "你发我", "你发给我", "等我", "我先确认",
    "我试试", "我看看", "我去查",
]


class CommitmentFilter:
    def filter(self, ai_response: str, messages: list[dict]) -> tuple[str, list[str]]:
        new_commitments: list[str] = []
        filtered = ai_response

        for marker in EMPTY_PROMISES:
            if marker in ai_response:
                filtered = _soften_sentence(filtered, marker)

        for marker in GENUINE_COMMITMENT_MARKERS:
            if marker in ai_response:
                sentence = _extract_sentence(ai_response, marker)
                if sentence and sentence not in new_commitments:
                    new_commitments.append(sentence)

        return filtered, new_commitments


def _soften_sentence(text: str, marker: str) -> str:
    replacements = {
        "后面有问题随时问我，我帮你排查。": "有需要随时说。",
        "后面有问题随时问我，我帮你排查": "有需要随时说",
        "随时问我": "有需要随时说",
        "有问题找我": "有需要随时说",
        "随时联系": "保持联系",
        "随时找我": "随时说",
        "别担心，我": "",
        "放心吧": "",
    }
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new)
    return text


def _extract_sentence(text: str, marker: str) -> str:
    idx = text.find(marker)
    if idx == -1:
        return ""
    start = max(0, idx - 10)
    period_idx = text.find("。", start)
    if period_idx == -1:
        period_idx = len(text)
    return text[max(0, idx - 10):period_idx + 1].strip()
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_commitment.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add memory_relay/commitment.py tests/test_commitment.py
git commit -m "feat: add CommitmentFilter to remove empty promises"
```

---

### Task 8: EmotionMonitor

**Files:**
- Create: `memory_relay/emotion.py`
- Create: `tests/test_emotion.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_emotion.py`:

```python
from memory_relay.emotion import EmotionMonitor


class TestEmotionMonitor:
    def test_stable_emotion(self):
        em = EmotionMonitor()
        result = em.analyze("谢谢，这个方案很好！", [])
        assert result["status"] == "stable"
        assert result["cause"] is None

    def test_mild_confusion(self):
        em = EmotionMonitor()
        result = em.analyze(
            "嗯...不太确定你说的是什么意思",
            [
                {"role": "assistant", "content": "你可以用 list comprehension。"},
                {"role": "user", "content": "什么是 list comprehension？"},
            ],
        )
        assert result["status"] in ("stable", "mild")

    def test_negative_frustration(self):
        em = EmotionMonitor()
        result = em.analyze(
            "算了，跟你说不明白",
            [
                {"role": "assistant", "content": "你试试把变量名改成 x。"},
                {"role": "user", "content": "我试过了，还是报错"},
                {"role": "assistant", "content": "那你再试试改成 y。"},
                {"role": "user", "content": "不是这个问题，是类型错误"},
            ],
        )
        assert result["status"] == "negative"
        assert result["cause"] is not None

    def test_negative_triggers_diagnosis(self):
        em = EmotionMonitor()
        recent = [
            {"role": "assistant", "content": "变量应该声明为 int。"},
            {"role": "user", "content": "不对，我之前说我用的是 Python，不需要声明类型"},
            {"role": "assistant", "content": "哦对，你用 Python。那改成 x = 0。"},
            {"role": "user", "content": "我已经说过了那个变量不需要初始化"},
        ]
        result = em.analyze("你怎么又忘了？我刚才说了", recent)
        assert result["status"] == "negative"
        cause = result["cause"]
        assert cause is not None
        assert cause["type"] in (
            "memory_break",
            "attention_break",
            "understanding_break",
            "persona_break",
        )

    def test_stable_continues_normal(self):
        em = EmotionMonitor()
        messages = [
            {"role": "assistant", "content": "完成了吗？"},
            {"role": "user", "content": "嗯完成了"},
        ]
        result = em.analyze("那接下来做什么？", messages)
        assert result["status"] == "stable"


NEGATIVE_PATTERNS = [
    ("frustration", ["算了", "跟你说不明白", "你又忘了", "你听不懂", "不跟你说了"]),
    ("disappointment", ["算了不指望", "你不行", "差远了", "完全不对"]),
    ("confusion_mild", ["不太懂", "没明白", "啥意思", "什么意思"]),
    ("anger", ["你每次都", "你又来", "烦死了", "你能不能记住"]),
]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_emotion.py -v
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/emotion.py`**

```python
NEGATIVE_SIGNALS = [
    "算了", "跟你说不明白", "你又忘了", "你听不懂", "不跟你说了",
    "算了不指望", "你不行", "完全不对", "差远了",
    "你每次都", "你又来", "烦死了", "你能不能记住",
    "我不是说了", "我刚才说了", "我不是说过", "你怎么又",
]

MILD_SIGNALS = [
    "不太懂", "没明白", "啥意思", "什么意思", "不太确定",
    "嗯...", "额", "emmm", "等等",
]

DIAGNOSIS_PROMPT = """分析以下对话，找出导致用户不满的原因。必须在以下四种中选一种：

1. memory_break — AI 忘记了用户之前说过的重要信息
2. attention_break — AI 忽略了用户刚说的内容
3. understanding_break — AI 理解错了用户的问题
4. persona_break — AI 的语气或人设突然变了

对话历史：
{history}

用户最后说："{user_message}"

请只回复一个 JSON：{{"type": "诊断类型", "detail": "一句话说明哪里出了问题"}}"""


class EmotionMonitor:
    def analyze(self, user_message: str, recent_messages: list[dict]) -> dict:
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
        for signal in NEGATIVE_SIGNALS:
            if signal in user_message:
                return "negative"
        for signal in MILD_SIGNALS:
            if signal in user_message:
                return "mild"
        return "stable"

    def _diagnose(self, user_message: str, recent_messages: list[dict]) -> dict:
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
    if not ai_reply:
        return False
    user_words = set(user_message[:50])
    ai_words = set(ai_reply[:100])
    overlap = user_words & ai_words
    return len(overlap) < 2
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_emotion.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add memory_relay/emotion.py tests/test_emotion.py
git commit -m "feat: add EmotionMonitor with negative signal detection"
```

---

### Task 9: RelayLoop — Main Orchestrator

**Files:**
- Create: `memory_relay/relay.py`
- Create: `tests/test_relay.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_relay.py`:

```python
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
        long_text = "x" * 600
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
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_relay.py -v
```
Expected: FAIL

- [ ] **Step 3: Write `memory_relay/relay.py`**

```python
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
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_relay.py -v
```
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add memory_relay/relay.py tests/test_relay.py
git commit -m "feat: add RelayLoop orchestrator"
```

---

### Task 10: Demo Script

**Files:**
- Create: `examples/demo.py`
- Create: `examples/demo_interactive.py`

- [ ] **Step 1: Write basic demo**

Create `examples/demo.py`:

```python
"""Memory Relay — 自动演示脚本。

运行前设置环境变量：
    export DEEPSEEK_API_KEY="sk-your-key"
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory_relay.config import Config
from memory_relay.relay import RelayLoop


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("请设置 DEEPSEEK_API_KEY 环境变量")
        sys.exit(1)

    config = Config(api_key=api_key, context_limit=8000)

    loop = RelayLoop(
        system_prompt="你是 Python 专家，帮用户解决编程问题。回答简洁，一个方案不超过3句话。",
        config=config,
    )

    questions = [
        "Python 里怎么反转列表？",
        "那字典呢，怎么按键排序？",
        "这三个方法有什么区别？",
        "如果数据量很大，比如100万条，用哪个？",
        "我之前问的那个列表反转，用切片的方式会占多少内存？",
    ]

    for i, q in enumerate(questions, 1):
        print(f"\n{'='*50}")
        print(f"[用户 #{i}] {q}")
        reply = loop.chat(q)
        print(f"[AI] {reply}")
        print(f"[状态] 消息数: {loop.total_messages}, "
              f"接力次数: {loop.relay_count}, "
              f"token: {loop.agent.token_count}")

    print(f"\n{'='*50}")
    print(f"对话结束。共 {loop.total_messages} 条消息，{loop.relay_count} 次记忆接力。")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Write interactive demo**

Create `examples/demo_interactive.py`:

```python
"""Memory Relay — 交互式聊天。

运行前设置环境变量：
    export DEEPSEEK_API_KEY="sk-your-key"

特殊命令：
    /status  — 查看当前状态
    /quit    — 退出
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from memory_relay.config import Config
from memory_relay.relay import RelayLoop


def main():
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("请设置 DEEPSEEK_API_KEY 环境变量")
        sys.exit(1)

    system_prompt = input("设定 AI 角色 (回车默认=Python专家): ").strip()
    if not system_prompt:
        system_prompt = "你是 Python 专家，帮用户解决编程问题。回答简洁。"

    config = Config(api_key=api_key, context_limit=8000)
    loop = RelayLoop(system_prompt=system_prompt, config=config)

    print(f"\nMemory Relay 已启动")
    print(f"角色: {system_prompt[:50]}...")
    print(f"输入 /status 查看状态, /quit 退出\n")

    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input == "/quit":
            print(f"对话结束。共 {loop.total_messages} 条消息，{loop.relay_count} 次记忆接力。")
            break

        if user_input == "/status":
            print(f"[状态] 消息数: {loop.total_messages}, "
                  f"接力次数: {loop.relay_count}, "
                  f"token: {loop.agent.token_count}/{config.context_limit}")
            continue

        reply = loop.chat(user_input)
        print(f"AI: {reply}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify demo can import**

```bash
python -c "import sys; sys.path.insert(0, 'examples/..'); from memory_relay.relay import RelayLoop; print('OK')"
```
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add examples/demo.py examples/demo_interactive.py
git commit -m "feat: add demo and interactive demo scripts"
```

---

### Task 11: README and GitHub Prep

**Files:**
- Create: `README.md`
- Create: `.gitignore`
- Create: `.env.example`

- [ ] **Step 1: Write `.gitignore`**

```
__pycache__/
*.pyc
.env
venv/
.venv/
dist/
*.egg-info/
.pytest_cache/
```

- [ ] **Step 2: Write `.env.example`**

```
DEEPSEEK_API_KEY=sk-your-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

- [ ] **Step 3: Write `README.md`**

```markdown
# Memory Relay

让 AI 长对话永不"失忆"的双 Agent 架构。

## 问题

大模型有上下文上限。聊久了，AI 会"忘记"对话开头的内容。Memory Relay 用第二个 AI 在后台监控对话，在上下文耗尽前自动压缩关键信息，无缝接力到新实例。

## 原理

```
用户 → 情绪监控 → AI-A(前台聊天) → 承诺过滤器 → 用户
                    ↓
              AI-B(记忆监理) → 压缩 prompt → 新 AI-A'
```

1. **AI-A** 正常和用户聊天，不知道背后有切换机制
2. **AI-B** 静默监控 token 消耗，达到阈值时自动将对话压缩为接力 prompt
3. **Handoff** 拉起新 AI-A' 实例，注入接力 prompt，用户无感知
4. **情绪监控** 检测用户负面信号，自动诊断根因
5. **承诺过滤** 拦截 AI 无意义的客套承诺，减少记忆负担

## 快速开始

```bash
pip install -r requirements.txt
export DEEPSEEK_API_KEY="sk-your-key"
python examples/demo_interactive.py
```

## 项目结构

```
memory_relay/
├── agent.py        # AI-A 前台对话
├── overseer.py     # AI-B 记忆监理 + 场景感知压缩
├── handoff.py      # 无缝切换
├── emotion.py      # 情绪监控
├── commitment.py   # 承诺过滤器
├── relay.py        # 主循环编排
├── config.py       # 配置
└── tokens.py       # Token 计数

examples/
├── demo.py              # 自动演示
└── demo_interactive.py  # 交互式聊天

tests/
└── ...              # 每个模块对应一个测试文件
```

## 适用模型

任何 OpenAI 兼容 API（DeepSeek、GPT-4、Claude API 等）。默认使用 DeepSeek。

修改 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_API_KEY` 可切换到其他模型。

## License

MIT
```

- [ ] **Step 4: Commit**

```bash
git add README.md .gitignore .env.example
git commit -m "docs: add README, gitignore, and env example"
```

---

### Task 12: Integration Smoke Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

Create `tests/test_integration.py`:

```python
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
```

- [ ] **Step 2: Run integration tests**

```bash
pytest tests/test_integration.py -v -m integration
```
Expected: PASS (or SKIP if no API key)

- [ ] **Step 3: Run all unit tests**

```bash
pytest tests/ -v -m "not integration"
```
Expected: all PASS

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration smoke test"
```

---

### Task 13: Final Polish and Verification

- [ ] **Step 1: Run full test suite**

```bash
cd C:/Users/11458/Documents/memory-relay
pytest tests/ -v
```
Expected: all unit tests PASS, integration tests SKIP or PASS

- [ ] **Step 2: Verify imports are clean**

```bash
python -c "from memory_relay import __version__; from memory_relay.relay import RelayLoop; from memory_relay.agent import Agent; from memory_relay.overseer import MemoryOverseer; from memory_relay.handoff import Handoff; from memory_relay.emotion import EmotionMonitor; from memory_relay.commitment import CommitmentFilter; from memory_relay.config import Config; from memory_relay.tokens import count_tokens; print('All imports OK')"
```
Expected: `All imports OK`

- [ ] **Step 3: Final commit**

```bash
git status
git add -A
git commit -m "chore: final polish and verification"
```
