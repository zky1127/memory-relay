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
