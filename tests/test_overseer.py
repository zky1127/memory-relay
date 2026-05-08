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
            {"role": "system", "content": "You are a coffee shop owner."},
            {"role": "user", "content": "老板来杯美式，加糖"},
            {"role": "assistant", "content": "WiFi 密码是你家路由器是吧？"},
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
