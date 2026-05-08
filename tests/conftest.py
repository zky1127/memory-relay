import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: mark test as integration smoke test (requires DEEPSEEK_API_KEY)")


@pytest.fixture
def api_key():
    """Skip tests that need a real API if DEEPSEEK_API_KEY is not set."""
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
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
