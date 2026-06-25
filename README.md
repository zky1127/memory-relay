<p align="center">
  <h1 align="center">Memory Relay</h1>
  <p align="center"><i>Dual-AI architecture for infinite conversation memory</i></p>

  <p align="center">
    <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
    <img src="https://img.shields.io/badge/status-alpha-orange" alt="Alpha">
  </p>

  <p align="center">
    <b>
      <a href="#-problem">Problem</a> ·
      <a href="#-architecture">Architecture</a> ·
      <a href="#-quick-start">Quick Start</a> ·
      <a href="#-how-it-works">How It Works</a> ·
      <a href="#-design-docs">Design Docs</a> ·
      <a href="#-中文版">中文版</a>
    </b>
  </p>
</p>

---

## 💡 Problem

Large language models have a fixed context window. In long conversations—therapy sessions, coding assistants, roleplay, research debates—the model inevitably **forgets what was said earlier**.

Existing solutions are crude:
- **Simple summarization** loses nuance and detail
- **Sliding window** drops information entirely
- **Manual context management** is impractical for end users

**Memory Relay** solves this with a second AI agent working silently in the background, compressing conversation history intelligently before the context window fills up—then handing off to a fresh instance seamlessly.

---

## 🏗 Architecture

```
User
  │
  ▼
EmotionMonitor ── detects frustration, confusion, escalation
  │
  ▼
AI-A (Front-end Agent) ── the only AI the user sees
  │                              ▲
  │                              │
  ▼                              │
CommitmentFilter ── tracks promises to reduce hallucination
  │                              │
  ▼                              │
User ◄───────────────────────────┘
  │
  │       ┌─── Background ──────────────────┐
  ├──────►│  AI-B (Memory Overseer)         │
  │       │  • monitors token usage         │
  │       │  • compresses at 60% / 80% / 90%│
  │       │  • produces optimized relay prompt │
  │       └──────────┬──────────────────────┘
  │                  │
  │                  ▼
  │       Handoff ──► launches AI-A' with compressed context
  │                  │  user notices nothing
  │                  ▼
  └────────────────► response continues
```

**Key insight:** The user never knows there are two AIs. From their perspective, the conversation just keeps going naturally.

---

## ✨ Features

| Feature | Description |
|---|---|
| **🔄 Seamless Handoff** | AI-A → AI-A' transition takes ~1-2 seconds. User perceives no interruption |
| **🧠 Smart Compression** | AI-B doesn't blindly summarize. It identifies conversation goals, preserves commitments, retains emotional context, and prunes irrelevance |
| **📊 3-Stage Pre-compression** | At 60% context → first compression. At 80% → refinement. At 90% → final readiness |
| **😠 Emotion Monitoring** | Detects user frustration, confusion, or escalation. Can trigger root-cause diagnosis |
| **📝 Commitment Tracking** | Filters and tracks promises the AI makes (e.g., "I'll remember that..."). Prevents hallucinated follow-through |
| **🔌 Model Agnostic** | Works with any OpenAI-compatible API: DeepSeek, GPT-4, Claude API, local models |

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your API key
export DEEPSEEK_API_KEY="sk-your-key"

# 3. Run interactive demo
python examples/demo_interactive.py
```

To switch models, override the environment variables:

```bash
export DEEPSEEK_API_KEY="sk-your-openai-key"
export DEEPSEEK_BASE_URL="https://api.openai.com/v1"
# Then modify config.py model from "deepseek-chat" to "gpt-4"
```

---

## 🔧 How It Works

### The Relay Cycle

```
AI-A responds normally
    │
    ├── Token usage hits 60% ──► AI-B starts background compression
    ├── Token usage hits 80% ──► AI-B refines compression
    ├── Token usage hits 90% ──► AI-B finalizes relay prompt
    │
    ▼
AI-A finishes current response
    │
    ├── Relay prompt ready? ──► Yes: Handoff to AI-A'
    ├──                        └── No: Continue with AI-A
    │
    ▼
User experiences ~1-2s latency, then conversation continues
```

### Compression Strategy

AI-B adapts its compression based on conversation type:

| Type | Detection Signal | Compression Priority |
|---|---|---|
| **Task-oriented** | Solvable problem | Commitments + Progress + Facts |
| **Exploratory** | Open-ended inquiry | Ideas + Context + Emotional arc |
| **Social / Casual** | Chit-chat | Commitments + Relationship context |

Each relay prompt is capped at ~800 tokens—dense enough to retain essentials, small enough to leave room for new conversation.

---

## 📁 Project Structure

```
memory_relay/
├── agent.py          # AI-A: front-end conversation agent
├── overseer.py       # AI-B: background memory overseer + compression
├── handoff.py        # Seamless instance handoff logic
├── emotion.py        # Emotion monitoring (frustration, confusion, escalation)
├── commitment.py     # Commitment filter (promise tracking)
├── relay.py          # Main relay loop orchestrator
├── config.py         # Configuration & thresholds
└── tokens.py         # Token counting utilities

examples/
├── demo.py              # Automated demo
└── demo_interactive.py  # Interactive chat demo

tests/                  # Pytest suite with module-level tests
├── test_agent.py
├── test_overseer.py
├── test_handoff.py
├── test_emotion.py
├── test_commitment.py
├── test_relay.py
├── test_tokens.py
├── test_config.py
└── test_integration.py

docs/
├── design.md           # Full design document (Chinese)
└── superpowers/        # Planning docs
```

---

## 📐 Design Philosophy

1. **Two-AI separation is invisible to the user** — the frontend agent has no knowledge of the backend compression. This keeps each component simple and testable.
2. **Compression is goal-aware** — unlike generic summarization, AI-B understands what matters for the current conversation type and preserves accordingly.
3. **Fail gracefully** — if the handoff fails or compression is interrupted, AI-A continues with its remaining context. No data loss, no crash.
4. **Promise integrity** — LLMs are prone to making casual promises ("I'll remember that forever"). CommitmentFilter catches these and either executes them, logs them, or discards them—reducing hallucinated follow-through.

---

## 🧪 Tests

```bash
pytest tests/ -v
```

The test suite covers each module independently plus an integration smoke test.

---

## 📚 Design Docs

Full design document (Chinese): [`docs/design.md`](docs/design.md)

---

## 📄 License

MIT

---

## 中文版

# Memory Relay

让 AI 长对话永不"失忆"的双 Agent 架构。

## 问题

大语言模型有上下文窗口限制。聊久了，AI 会"忘记"对话开头的内容。简单摘要会丢失细节，滑动窗口直接丢掉信息，手动管理对用户不现实。

**Memory Relay** 用第二个 AI 在后台静默监控对话，在上下文耗尽前自动压缩关键信息，无缝接力到新实例。

## 原理

```
用户 → 情绪监控 → AI-A(前台聊天) → 承诺过滤器 → 用户
                    ↓
              AI-B(记忆监理) → 压缩 prompt → 新 AI-A'
```

1. **AI-A** 正常聊天，不知道背后有切换
2. **AI-B** 静默监控 token，达到 60%/80%/90% 阈值时自动压缩
3. **Handoff** 拉起新实例，用户无感知（延迟约 1-2 秒）
4. **情绪监控** 检测用户负面信号
5. **承诺过滤** 拦截无效承诺，减少记忆负担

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
├── config.py       # 配置（阈值、模型等）
└── tokens.py       # Token 计数

examples/           # 演示脚本
tests/              # 测试套件
docs/design.md      # 完整设计文档
```

## 适用模型

任何 OpenAI 兼容 API。默认 DeepSeek，修改环境变量可切换 GPT-4、Claude 等。

## 技术亮点

- **双 AI 隔离**：前台 AI 不知道后台存在，各模块独立可测
- **目标感知压缩**：根据对话类型（任务/探索/社交）差异化压缩
- **三级预压缩**：60% → 80% → 90% 三级阈值，从容应对
- **承诺追踪**：拦截 AI 无效承诺，减少幻觉
- **情绪感知**：检测用户挫败感，主动诊断根因
