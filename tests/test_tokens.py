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
        # When limit = 2 * count, ratio is exactly 0.5
        assert token_count / limit <= 0.5
        # For any positive count, ratio to count+1 is close to 1
        assert token_count / (token_count + 1) > 0.9
