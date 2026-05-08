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
