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
