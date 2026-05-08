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
