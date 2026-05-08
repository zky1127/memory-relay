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
    period_idx = text.find("。", idx)
    if period_idx == -1:
        period_idx = len(text)
    start = max(0, idx - 10)
    return text[start:period_idx + 1].strip()
